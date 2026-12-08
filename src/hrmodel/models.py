"""Heart-rate models: the contract the fit engine relies on, and the two built-in models.

Both built-ins share one dynamics:

    dHR/dt = (HR_eq - HR) / (tau_dn if HR > HR_eq else tau),   HR_eq = h + k * P + d * W,
    dW/dt = max(0, P - p_d) - W / tau_w

with h a per-session (or per-segment) baseline and P the effort: grade-adjusted speed for runs, power plus a
cadence term for rides. W is a slow stage that makes HR creep up through a sustained effort and linger after it.
Falling HR has its own time constant tau_dn in the ride model; in the run model tau_dn = tau. The joint road +
trail run model gives each surface its own grade curve and, optionally, trail an offset delta_t added to HR_eq.

With the option tau_hr, the fast time constant depends on HR instead: tau * exp(beta_tau (HR - 145) / 10) both ways,
tau being its value at 145 bpm. beta_tau is the last parameter, and a ride model with it has no tau_dn.

The run models' grade factor is quadratic on each side of flat (grade_form "quad"), or with grade_form
"quad_linear" the same quadratic inside +-25 % and its tangent line beyond (grade_f).
"""

import importlib.util
import itertools
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit


@dataclass(frozen=True)
class Param:
    name: str
    x0: float
    lo: float
    hi: float
    starts: tuple[float, ...] = ()  # multistart values; the engine takes the product over parameters
    free: bool = True  # False: held at x0


class HRModel:
    """A model maps shared parameters theta and a session's channels to HR. The engine never looks inside.

    Required:
        name, version        stored with every result; prediction refuses on a version mismatch
        channels             Session.channels keys that predict reads
        params               tuple of Param, the order of theta
        predict(theta, h, s) modeled HR per sample; h is a per-sample baseline array. The state starts at
                             the first measured HR and resets to the measured HR after a pause.
    Optional (define the method to opt in):
        grade_factor(theta, grade_pct)  the fit then yields a grade-adjustment curve
        derived(theta, h_typ) -> dict   reported quantities that are less correlated than theta
        jac(theta, h, s) -> (J_theta, J_h)  exact derivatives of predict: (n, len(params)) and
                             (n, s.n_seg), the latter with respect to each segment's baseline
        absent(sessions) -> {name: value}  parameters no data in sessions determine, and where to hold them;
                             cross-validation holds them in a fold whose training lacks those data
        guess(sessions) -> {name: value}  starting values computed from the sessions, used in place of Param.x0;
                             a tuple of values is a multistart grid, used in place of Param.starts
    """

    name = ""
    version = 0
    channels: tuple[str, ...] = ()
    params: tuple[Param, ...] = ()
    baseline = Param("h", 100.0, 40.0, 220.0)
    options: dict = {}  # constructor arguments, stored with results

    @property
    def names(self):
        return tuple(p.name for p in self.params)

    def x0(self):
        return np.array([p.x0 for p in self.params], float)

    def predict(self, theta, h, s):
        raise NotImplementedError("a model must define predict(theta, h, s)")


TAU_HR_REF = 145.0  # bpm; with tau_hr, tau is the fast time constant at this HR


def simulate(dt, gap, reset, hr_obs, P, h, k, tau, d, p_d, tau_w, tau_dn=None, *, beta_tau=0.0):
    """HR and slow-stage state W, stepped exactly for piecewise-constant P. h is per sample. tau_dn (default
    tau) is the time constant while HR is above its equilibrium. beta_tau scales the time constant by
    exp(beta_tau (HR - TAU_HR_REF) / 10), with HR held at its value at the start of each step."""
    tau_dn = tau if tau_dn is None else tau_dn
    return _simulate(dt, gap, reset, hr_obs, P, h, k, tau, tau_dn, d, p_d, tau_w, float(beta_tau))


@njit(cache=True)
def _rate_of_hr(ra, beta_tau, x):
    """1 / tau(HR) = ra exp(-beta_tau (HR - TAU_HR_REF) / 10), ra being 1 / tau at TAU_HR_REF, and its derivatives
    (d/dra, d/dHR, d/dbeta_tau). The form of tau(HR) lives here alone. exp is evaluated by its [6/6] Pade form
    for |argument| <= 1 (relative error < 2e-13), by libm beyond."""
    u = -beta_tau * (x - TAU_HR_REF) / 10.0
    if abs(u) <= 1.0:
        u2 = u * u
        u4 = u2 * u2
        ev = (1.0 + u2 * (5.0 / 44.0)) + u4 * (1.0 / 792.0 + u2 / 665280.0)
        od = u * ((0.5 + u2 / 66.0) + u4 / 15840.0)
        f = (ev + od) / (ev - od)
    else:
        f = np.exp(u)
    r = ra * f
    return r, f, -r * beta_tau / 10.0, -r * (x - TAU_HR_REF) / 10.0


@njit(cache=True)
def _relax(y):
    """1 - exp(-y), the share of the way to equilibrium a step of y time constants covers, and its derivative
    exp(-y). For y < 0.1 by its series to the 9th power (relative error < 3e-16), by libm beyond."""
    if y < 0.1:  # Estrin's scheme: the terms in parallel, as this sits on HR's step-to-step dependency
        y2 = y * y
        y4 = y2 * y2
        a = (1.0 - y / 2.0) + y2 * (1.0 / 6.0 - y / 24.0)
        b = (1.0 / 120.0 - y / 720.0) + y2 * (1.0 / 5040.0 - y / 40320.0)
        g = y * (a + y4 * (b + y4 / 362880.0))
    else:
        g = 1.0 - np.exp(-y)
    return g, 1.0 - g


@njit(cache=True)
def _simulate(dt, gap, reset, hr_obs, P, h, k, tau, tau_dn, d, p_d, tau_w, beta_tau):
    # HR_eq is constant over a step, so HR cannot cross it within one: the side it starts on picks the time
    # constant exactly. A time constant that depends on HR is frozen at the start of the step.
    # The exponentials of a step length are kept while it repeats (records are mostly 1 s apart), bit for bit.
    # With tau(HR) the exponentials change every step and are evaluated by a Pade form and a series instead.
    n = len(dt)
    hr = np.empty(n)
    W = np.empty(n)
    x, w = np.nan, 0.0
    for i in range(n):  # start from the first valid HR
        if not np.isnan(hr_obs[i]):
            x = hr_obs[i]
            break
    dt_w = dt_up = dt_dn = np.nan
    e = a_up = a_dn = 0.0
    ra_up, ra_dn = 1.0 / tau, 1.0 / tau_dn
    for i in range(n):
        if reset[i]:
            w *= np.exp(-gap[i] / tau_w)
            if not np.isnan(hr_obs[i]):
                x = hr_obs[i]
        else:
            if dt[i] != dt_w:
                dt_w, e = dt[i], np.exp(-dt[i] / tau_w)
            w = w * e + max(0.0, P[i] - p_d) * tau_w * (1.0 - e)
            eq = h[i] + k * P[i] + d * w
            down = eq < x
            if beta_tau != 0.0:
                a = _relax(dt[i] * _rate_of_hr(ra_dn if down else ra_up, beta_tau, x)[0])[0]
            elif down:
                if dt[i] != dt_dn:
                    dt_dn, a_dn = dt[i], 1.0 - np.exp(-dt[i] / tau_dn)
                a = a_dn
            else:
                if dt[i] != dt_up:
                    dt_up, a_up = dt[i], 1.0 - np.exp(-dt[i] / tau)
                a = a_up
            x += (eq - x) * a
        hr[i] = x
        W[i] = w
    return hr, W


# columns of _sensitivities' J ahead of the effort columns
J_K, J_TAU, J_TAU_DN, J_D, J_PD, J_TW, J_BETA = range(7)
N_CORE = 7


@njit(cache=True)
def _sensitivities(dt, gap, reset, hr_obs, P, dP, dH, h, seg, nseg, k, tau, tau_dn, d, p_d, tau_w, beta_tau):
    """_simulate's HR and its exact derivatives, propagated along the recursion. J's columns: the N_CORE
    dynamics parameters (J_K ... J_BETA), then one per column of dP (dP[:, j] = dP/dtheta_j per sample), then one
    per column of dH (dH[:, j] = dh/dtheta_j per sample, for parameters added to the baseline), then one per
    segment baseline."""
    n = len(dt)
    m = dP.shape[1]
    nb = dH.shape[1]
    nc = N_CORE + m + nb + nseg
    hr = np.empty(n)
    J = np.empty((n, nc))
    Sx = np.zeros(nc)  # dx/dcolumn
    Sw = np.zeros(nc)  # dw/dcolumn
    x, w = np.nan, 0.0
    for i in range(n):
        if not np.isnan(hr_obs[i]):
            x = hr_obs[i]
            break
    dt_w = dt_up = dt_dn = np.nan
    e = A_up = A_dn = 0.0
    ra_up, ra_dn = 1.0 / tau, 1.0 / tau_dn
    for i in range(n):
        if reset[i]:
            eg = np.exp(-gap[i] / tau_w)
            for j in range(nc):
                Sw[j] *= eg
            Sw[J_TW] += w * eg * gap[i] / (tau_w * tau_w)
            w *= eg
            if not np.isnan(hr_obs[i]):
                x = hr_obs[i]
                for j in range(nc):
                    Sx[j] = 0.0
        else:
            if dt[i] != dt_w:
                dt_w, e = dt[i], np.exp(-dt[i] / tau_w)
            on = P[i] > p_d
            drive = max(0.0, P[i] - p_d)
            gain = tau_w * (1.0 - e) if on else 0.0
            dw_tw = w * e * dt[i] / (tau_w * tau_w) + drive * ((1.0 - e) - e * dt[i] / tau_w)
            w = w * e + drive * tau_w * (1.0 - e)
            eq = h[i] + k * P[i] + d * w
            down = eq < x
            ra = ra_dn if down else ra_up
            r, d_ra, d_x, d_beta = _rate_of_hr(ra, beta_tau, x)  # r is ra at beta_tau = 0
            if beta_tau != 0.0:
                A, dA = _relax(dt[i] * r)
            elif down:  # as _simulate
                if dt[i] != dt_dn:
                    dt_dn, A_dn = dt[i], 1.0 - np.exp(-dt[i] / tau_dn)
                A, dA = A_dn, 1.0 - A_dn
            else:
                if dt[i] != dt_up:
                    dt_up, A_up = dt[i], 1.0 - np.exp(-dt[i] / tau)
                A, dA = A_up, 1.0 - A_up
            G = (eq - x) * dt[i] * dA  # dx_new/dr
            keep = 1.0 - A + G * d_x  # dx_new/dx through the step's decay and its tau(HR)
            # dynamics parameters
            Sw[J_TW] = Sw[J_TW] * e + dw_tw
            Sw[J_PD] = Sw[J_PD] * e - gain
            for j in range(N_CORE):
                if j != J_TW and j != J_PD:
                    Sw[j] *= e
            for j in range(N_CORE):
                seq = d * Sw[j]
                if j == J_K:
                    seq += P[i]
                elif j == J_D:
                    seq += w
                Sx[j] = Sx[j] * keep + seq * A
            Sx[J_TAU_DN if down else J_TAU] -= G * d_ra * ra * ra  # dra/dtau = -ra^2
            Sx[J_BETA] += G * d_beta
            # effort parameters
            for j in range(m):
                q = N_CORE + j
                Sw[q] = Sw[q] * e + gain * dP[i, j]
                Sx[q] = Sx[q] * keep + (k * dP[i, j] + d * Sw[q]) * A
            # parameters added to the baseline, which the slow stage never sees
            for j in range(nb):
                c = N_CORE + m + j
                Sx[c] = Sx[c] * keep + dH[i, j] * A
            # baselines
            for j in range(N_CORE + m + nb, nc):
                Sw[j] *= e
                Sx[j] = Sx[j] * keep + d * Sw[j] * A
            Sx[N_CORE + m + nb + seg[i]] += A
            x += (eq - x) * A
        hr[i] = x
        for j in range(nc):
            J[i, j] = Sx[j]
    return hr, J


def quad_f(a, b, c, grade_pct):
    """1 + a x + (b uphill, c downhill) x^2 with x = grade / 100, floored at 0.1."""
    g = np.asarray(grade_pct, float)
    return np.maximum(1 + a * (g / 100) + np.where(g < 0, c, b) * (g / 100) ** 2, 0.1)


GRADE_FLOOR = 0.1
GRADE_FORMS = ("quad", "quad_linear")
GRADE_KNEE = 0.25  # |x| past which quad_linear is straight


def steep_term(x):
    """quad_linear's term in place of x^2: x^2 for |x| < GRADE_KNEE, beyond that its tangent there,
    K (2 |x| - K) with K = GRADE_KNEE, so value and slope are continuous."""
    ax = np.abs(x)
    return np.where(ax < GRADE_KNEE, x * x, GRADE_KNEE * (2 * ax - GRADE_KNEE))


def grade_f(a, b, c, grade_pct, form="quad", floor=GRADE_FLOOR):
    """The grade factor of a grade form, floored: "quad" is quad_f, 1 + a x + (b uphill, c downhill) x^2;
    "quad_linear" puts steep_term(x) in place of x^2, so it is quad_f inside +-25 % and straight beyond. a, b, c
    may be arrays that broadcast against grade_pct."""
    g = np.asarray(grade_pct, float)
    if form == "quad":
        return np.maximum(1 + a * (g / 100) + np.where(g < 0, c, b) * (g / 100) ** 2, floor)
    if form == "quad_linear":
        return np.maximum(1 + a * (g / 100) + np.where(g < 0, c, b) * steep_term(g / 100), floor)
    raise ValueError(f"grade form must be one of {GRADE_FORMS}, not {form!r}")


def grade_slopes(a, b, c, form="quad"):
    """(uphill, downhill) slope of the unfloored grade factor per unit |x| on steep grades: for quad_linear past
    the knee, a + 2 b K and 2 c K - a; unbounded for quad."""
    if form == "quad":
        return np.inf, np.inf
    return a + 2 * b * GRADE_KNEE, 2 * c * GRADE_KNEE - a


def _check_form(form):
    if form not in GRADE_FORMS:
        raise ValueError(f"grade_form must be one of {GRADE_FORMS}, not {form!r}")
    return form


PACE_10, PACE_8 = 1609.344 / 600, 1609.344 / 480  # 10:00 and 8:00 per mile, m/s


def beta_tau_param():
    """The HR dependence of the fast time constant, per 10 bpm (option tau_hr)."""
    return Param("beta_tau", 0.15, -0.5, 1.0)


def _beta(model, theta):
    return theta[-1] if getattr(model, "tau_hr", False) else 0.0


P_D_PERCENTILES = (5, 50, 95)  # of the effort above zero: where a fitted threshold p_d starts


def spread(x):
    """The 10-90 % range of x's finite values; 0 when it has none."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 90) - np.percentile(x, 10)) if len(x) else 0.0


def scale_guess(model, sessions, effort):
    """Starting values that carry the sessions' own HR and effort scales, so that a fit does not depend on the
    level or units of either. effort(s) is a session's effort per sample at the model's start parameters.

    k: the median over sessions of HR spread over effort spread (spread()). d: that k over tau_w's start, the
    slow stage then matching the fast one at steady state. p_d: the P_D_PERCENTILES of the effort above zero, as
    its multistart grid. beta_tau: 4 over the median HR spread, tau changing 1.5-fold across it. Each is kept within
    its parameter's bounds; one the sessions do not give is left out, and Param.x0 stands."""
    by = {p.name: p for p in model.params}
    P = [np.asarray(effort(s), float) for s in sessions]
    hr, ef = np.array([spread(s.hr) for s in sessions]), np.array([spread(x) for x in P])
    ok = (hr > 0) & (ef > 0)
    out = {}
    if ok.any():
        out["k"] = float(np.median(hr[ok] / ef[ok]))
        out["d"] = out["k"] / by["tau_w"].x0
        out["beta_tau"] = 4.0 / float(np.median(hr[ok]))
    above = np.concatenate(P) if P else np.zeros(0)
    above = above[above > 0]
    if len(above):
        out["p_d"] = tuple(float(q) for q in np.percentile(above, P_D_PERCENTILES))

    def inside(name, v):
        return float(np.clip(v, by[name].lo, by[name].hi))

    return {
        n: tuple(inside(n, x) for x in v) if isinstance(v, tuple) else inside(n, v) for n, v in out.items() if n in by
    }


def _grade_f_grad(a, b, c, grade_pct, form="quad", floor=GRADE_FLOOR):
    """(d/da, d/db, d/dc) of grade_f, 0 where the floor holds it."""
    g = np.asarray(grade_pct, float)
    x = g / 100
    t = x * x if form == "quad" else steep_term(x)
    up = g >= 0
    on = 1 + a * x + np.where(up, b, c) * t > floor
    return x * on, t * (up & on), t * (~up & on)


def _kernel_jac(model, theta, h, s, P, dP, tau_dn, cols, dH=None):
    """(J_theta, J_h) from _sensitivities: J_theta's column j is the sum of the kernel columns cols[j]. dH: the
    per-sample derivatives of the baseline term (none by default).

    Only models with tau_hr opt in (as jac): finite differences there cost a simulation per parameter, each with
    exponentials per step that cannot be reused. Without tau_hr, fits keep finite differences, which reproduce
    the legacy scripts' fits; exact derivatives move the optimizer's stopping point by about 1e-5."""
    k, tau, d, p_d, tau_w = theta[:5]
    dH = np.zeros((len(P), 0)) if dH is None else dH
    _, J = _sensitivities(s.dt, s.gap, s.reset, s.hr, P, dP, dH, h, s.seg, s.n_seg, k, tau, tau_dn, d, p_d, tau_w,
                          float(_beta(model, theta)))  # fmt: skip
    nk = N_CORE + dP.shape[1] + dH.shape[1]
    pick = np.zeros((nk, len(cols)))
    for j, cs in enumerate(cols):
        pick[list(cs), j] = 1.0
    return J[:, :nk] @ pick, J[:, nk:]


def _run_cols(n_effort, tau_hr, n_base=0):
    """Kernel columns of run_gap's theta: tau acts both ways, then the effort parameters, then those added to the
    baseline, then beta_tau."""
    core = [(J_K,), (J_TAU, J_TAU_DN), (J_D,), (J_PD,), (J_TW,)]
    extra = [(N_CORE + j,) for j in range(n_effort + n_base)]
    return core + extra + ([(J_BETA,)] if tau_hr else [])


class RunGapModel(HRModel):
    """Runs: P = v * f(g) with f the grade factor (a, b, c) of grade_form (grade_f), or a fixed curve f(grade_pct)
    when given (for comparing against published curves). To switch off the slow stage, fix d = 0 together with p_d
    and tau_w, which are then unidentified. Fitted, p_d is at least 1 m/s; to have the slow stage build from any
    speed, fix p_d = 0, as the CLI does without --threshold. tau_hr: the fast time constant depends on HR (beta_tau,
    last)."""

    version = 1
    channels = ("v", "g")

    def __init__(self, curve=None, tau_hr=False, grade_form="quad"):
        self.curve = curve
        self.tau_hr = bool(tau_hr)
        self.grade_form = _check_form(grade_form)
        if curve is not None and grade_form != "quad":
            raise ValueError("a fixed curve has no grade form")
        self.name = "run_gap" if curve is None else "run_gap_fixed_curve"
        self.options = {} if curve is None else {"curve": getattr(curve, "__name__", repr(curve))}
        if self.tau_hr:  # off: as fits made before the option
            self.options["tau_hr"] = True
        if grade_form != "quad":  # quad: as fits made before the option
            self.options["grade_form"] = grade_form
        p = [
            Param("k", 12.0, 0.0, 100.0),
            Param("tau", 45.0, 5.0, 300.0),
            Param("d", 0.02, 0.0, 0.5),
            Param("p_d", 2.5, 1.0, 6.0, starts=(2.0, 2.6, 3.3)),
            Param("tau_w", 600.0, 60.0, 14400.0, starts=(300.0, 1800.0, 5400.0)),
        ]
        if curve is None:
            p += [Param("a", 3.0, -50.0, 50.0), Param("b", 12.0, -200.0, 200.0), Param("c", 12.0, -200.0, 200.0)]
        if self.tau_hr:
            p.append(beta_tau_param())
            self.jac = self._jac  # see _kernel_jac
        self.params = tuple(p)

    def grade_factor(self, theta, grade_pct):
        if self.curve is not None:
            return np.asarray(self.curve(np.asarray(grade_pct, float)), float)
        if self.grade_form == "quad":
            return quad_f(theta[5], theta[6], theta[7], grade_pct)
        return grade_f(theta[5], theta[6], theta[7], grade_pct, self.grade_form)

    def guess(self, sessions):
        th = self.x0()
        return scale_guess(self, sessions, lambda s: s.channels["v"] * self.grade_factor(th, s.channels["g"]))

    def predict(self, theta, h, s):
        k, tau, d, p_d, tau_w = theta[:5]
        P = s.channels["v"] * self.grade_factor(theta, s.channels["g"])
        return simulate(s.dt, s.gap, s.reset, s.hr, P, h, k, tau, d, p_d, tau_w, beta_tau=_beta(self, theta))[0]

    def _jac(self, theta, h, s):
        v, g = s.channels["v"], s.channels["g"]
        P = v * self.grade_factor(theta, g)
        if self.curve is None:
            dP = np.column_stack([v * df for df in _grade_f_grad(*theta[5:8], g, self.grade_form)])
        else:
            dP = np.zeros((len(v), 0))
        return _kernel_jac(self, theta, h, s, P, dP, theta[1], _run_cols(dP.shape[1], self.tau_hr))

    def derived(self, theta, h_typ):
        """Steady-state HR at 10:00 and 8:00/mi GAP, their difference, the fraction of it on the fast timescale,
        and f at +-5 and +-10 %."""
        return _gap_derived(theta, h_typ, lambda g: self.grade_factor(theta, g))


def _gap_derived(theta, h_typ, grade_factor):
    k, tau, d, p_d, tau_w = theta[:5]

    def ss(P):
        return h_typ + k * P + d * tau_w * max(0.0, P - p_d)

    rise = ss(PACE_8) - ss(PACE_10)
    f = {f"f_{'up' if g > 0 else 'dn'}{abs(g)}": float(grade_factor(float(g))) for g in (5, -5, 10, -10)}
    fast = k * (PACE_8 - PACE_10) / rise
    return dict(HR_10=ss(PACE_10), HR_8=ss(PACE_8), rise=rise, fast=fast, **f)


class RunGapSurfacesModel(HRModel):
    """Road and trail in one fit: run_gap's dynamics and parameters, its grade curve (a, b, c) on road and a second
    one (a_t, b_t, c_t) on trail. The channel "trail" is 1 on trail samples and 0 on road ones, per sample, so a run
    may switch between them. Baselines stay per session, so trail runs' higher baselines are reported
    (surface_derived), not fitted.

    With trail_delta, HR_eq gains delta_t (bpm) on trail samples: the offset of trail over road at the same
    grade-adjusted effort, fitted from the runs that switch surface, the only ones that separate it from a day's
    baseline. Without such a run no data determine it, and absent() holds it at 0. tau_hr and grade_form (both
    curves) as in run_gap."""

    name = "run_gap_surfaces"
    version = 1
    channels = ("v", "g", "trail")
    CURVE = {"road": 5, "trail": 8}  # index of each surface's a in theta
    DELTA = 11  # index of delta_t, with trail_delta

    def __init__(self, *, tau_hr=False, grade_form="quad", trail_delta=False):
        self.tau_hr, self.trail_delta = bool(tau_hr), bool(trail_delta)
        self.grade_form = _check_form(grade_form)
        # each option off: as fits made before it
        self.options = {"tau_hr": True} if self.tau_hr else {}
        if grade_form != "quad":
            self.options["grade_form"] = grade_form
        if self.trail_delta:
            self.options["trail_delta"] = True
        curve = (Param("a_t", 3.0, -50.0, 50.0), Param("b_t", 12.0, -200.0, 200.0), Param("c_t", 12.0, -200.0, 200.0))
        delta = (Param("delta_t", 0.0, -30.0, 30.0),) if self.trail_delta else ()
        self.params = RunGapModel().params + curve + delta + ((beta_tau_param(),) if self.tau_hr else ())
        if self.tau_hr:
            self.jac = self._jac  # see _kernel_jac

    def grade_factor(self, theta, grade_pct, surface="road"):
        if surface not in self.CURVE:
            raise ValueError(f"surface must be one of {tuple(self.CURVE)}, not {surface!r}")
        j = self.CURVE[surface]
        if self.grade_form == "quad":
            return quad_f(theta[j], theta[j + 1], theta[j + 2], grade_pct)
        return grade_f(theta[j], theta[j + 1], theta[j + 2], grade_pct, self.grade_form)

    def guess(self, sessions):
        th = self.x0()  # both surfaces start on the same curve
        return scale_guess(self, sessions, lambda s: s.channels["v"] * self.grade_factor(th, s.channels["g"]))

    def delta(self, theta, surface="trail"):
        """What HR_eq gains on a surface: delta_t on trail with trail_delta, else 0."""
        return float(theta[self.DELTA]) if self.trail_delta and surface == "trail" else 0.0

    def predict(self, theta, h, s):
        k, tau, d, p_d, tau_w = theta[:5]
        g = s.channels["g"]
        on = s.channels["trail"] > 0.5
        f = np.where(on, self.grade_factor(theta, g, "trail"), self.grade_factor(theta, g))
        P = s.channels["v"] * f
        if self.trail_delta:
            h = h + self.delta(theta) * on
        return simulate(s.dt, s.gap, s.reset, s.hr, P, h, k, tau, d, p_d, tau_w, beta_tau=_beta(self, theta))[0]

    def _jac(self, theta, h, s):
        v, g = s.channels["v"], s.channels["g"]
        on = s.channels["trail"] > 0.5
        P = v * np.where(on, self.grade_factor(theta, g, "trail"), self.grade_factor(theta, g))
        road = [v * ~on * df for df in _grade_f_grad(*theta[5:8], g, self.grade_form)]
        trail = [v * on * df for df in _grade_f_grad(*theta[8:11], g, self.grade_form)]
        dP = np.column_stack(road + trail)
        dH = None
        if self.trail_delta:
            h = h + self.delta(theta) * on
            dH = on.astype(float)[:, None]
        cols = _run_cols(dP.shape[1], self.tau_hr, n_base=int(self.trail_delta))
        return _kernel_jac(self, theta, h, s, P, dP, theta[1], cols, dH)

    def absent(self, sessions):
        """{name: value} of the parameters no data in the sessions determine, to be held there (fit's fix): a
        surface's curve when no sample is on it, at its start; delta_t at 0 when no session has samples on both."""
        on, both = set(), False
        for s in sessions:
            tr = np.asarray(s.channels["trail"]) > 0.5
            has = {"trail"} if tr.any() else set()
            has |= {"road"} if not tr.all() else set()
            on |= has
            both |= len(has) == 2
        own = {"road": self.params[5:8], "trail": self.params[8:11]}
        out = {p.name: p.x0 for surface, ps in own.items() if surface not in on for p in ps}
        if self.trail_delta and not both:
            out["delta_t"] = 0.0
        return out

    def derived(self, theta, h_typ, surface="road"):
        """run_gap's derived quantities with this surface's grade curve, at baseline h_typ; on trail, delta_t
        included."""
        return _gap_derived(theta, h_typ + self.delta(theta, surface), lambda g: self.grade_factor(theta, g, surface))

    def surface_derived(self, theta, h_road, h_trail):
        """derived on each surface at its own typical baseline (trail's keys end in _trail), and the trail offset
        h_trail - h_road: with trail_delta, the part of trail runs' difference beyond delta_t, which sits in their
        baselines."""
        trail = {f"{k}_trail": v for k, v in self.derived(theta, h_trail, "trail").items()}
        return {**self.derived(theta, h_road), **trail, "trail_offset": h_trail - h_road}


CAD_REF = 80.0  # rpm, about the median pedaling cadence
CAD_FORMS = ("linear", "quad", "cubic")


def cadence_watts(c_cad, c_cad2, cad, form):
    """Watts-equivalent of pedaling at cad rather than CAD_REF; c_cad is the slope at CAD_REF (W per rpm).
    quad adds c_cad2 (W per rpm^2); cubic is internal work growing as cadence^3. Coasting adds nothing."""
    x = np.asarray(cad, float) - CAD_REF
    if form == "cubic":
        out = c_cad * CAD_REF / 3 * ((x / CAD_REF + 1) ** 3 - 1)
    else:
        out = c_cad * x + (c_cad2 * x**2 if form == "quad" else 0.0)
    return np.where(np.asarray(cad) > 0, out, 0.0)


class RidePowerModel(HRModel):
    """Rides: P = (power + cadence term) / 100 W. cad_form None drops the cadence term. Without threshold the
    slow stage builds from zero power (p_d = 0); held-out error has not supported freeing it. With slow_fall,
    HR falls with its own time constant tau_dn, which held-out error supports; without it tau_dn is held and
    tau applies both ways. tau_hr replaces tau_dn: the fast time constant depends on HR, both ways, with
    beta_tau in tau_dn's place; slow_fall then defaults to, and must be, False."""

    name = "ride_power"
    version = 2
    channels = ("w", "cad")

    def __init__(self, cad_form="linear", threshold=False, slow_fall=None, tau_hr=False):
        if cad_form is not None and cad_form not in CAD_FORMS:
            raise ValueError(f"cad_form must be one of {CAD_FORMS} or None")
        self.tau_hr = bool(tau_hr)
        slow_fall = not self.tau_hr if slow_fall is None else bool(slow_fall)
        if slow_fall and self.tau_hr:
            raise ValueError("slow_fall and tau_hr exclude each other: with tau_hr, tau(HR) applies to falling HR")
        self.options = dict(cad_form=cad_form, threshold=threshold, slow_fall=slow_fall)
        if self.tau_hr:  # off: as fits made before the option
            self.options["tau_hr"] = True
            self.jac = self._jac  # see _kernel_jac
        self.cad_form = cad_form or "linear"  # with c_cad held at 0 the linear term is exactly zero
        self.params = (
            Param("k", 15.0, 0.0, 100.0),
            Param("tau", 40.0, 5.0, 300.0),
            Param("d", 0.02, 0.0, 0.5),
            Param("p_d", 1.5 if threshold else 0.0, 0.5, 5.0, starts=(1.5, 2.0, 2.5), free=threshold),
            Param("tau_w", 600.0, 60.0, 14400.0, starts=(300.0, 1800.0, 5400.0)),
            Param("c_cad", 0.0, -10.0, 10.0, free=cad_form is not None),
            Param("c_cad2", 0.0, -1.0, 1.0, free=cad_form == "quad"),
            beta_tau_param() if self.tau_hr else Param("tau_dn", 40.0, 5.0, 600.0, free=slow_fall),
        )

    def power(self, theta, s):
        return (s.channels["w"] + cadence_watts(theta[5], theta[6], s.channels["cad"], self.cad_form)) / 100.0

    def guess(self, sessions):
        th = self.x0()
        return scale_guess(self, sessions, lambda s: self.power(th, s))

    def predict(self, theta, h, s):
        k, tau, d, p_d, tau_w = theta[:5]
        tau_dn = theta[7] if self.options["slow_fall"] else tau
        P = self.power(theta, s)
        return simulate(s.dt, s.gap, s.reset, s.hr, P, h, k, tau, d, p_d, tau_w, tau_dn, beta_tau=_beta(self, theta))[0]

    def _jac(self, theta, h, s):
        cad = s.channels["cad"]
        x = np.where(cad > 0, cad - CAD_REF, 0.0)
        if self.cad_form == "cubic":
            dP = np.column_stack([CAD_REF / 3 * ((x / CAD_REF + 1) ** 3 - 1) * (cad > 0), np.zeros(len(x))])
        else:
            dP = np.column_stack([x, x**2 if self.cad_form == "quad" else np.zeros(len(x))])
        slow = self.options["slow_fall"]
        cols = [(J_K,), (J_TAU,) if slow else (J_TAU, J_TAU_DN), (J_D,), (J_PD,), (J_TW,), (N_CORE,), (N_CORE + 1,)]
        cols.append((J_TAU_DN,) if slow else (J_BETA,) if self.tau_hr else ())
        return _kernel_jac(self, theta, h, s, self.power(theta, s), dP / 100.0, theta[7] if slow else theta[1], cols)

    def derived(self, theta, h_typ):
        """Steady-state HR at 150, 200 and 250 W (cadence at CAD_REF), the 200-250 W rise, and the fraction of
        it on the fast timescale."""
        k, tau, d, p_d, tau_w = theta[:5]
        hr = {w: h_typ + k * w / 100 + d * tau_w * max(0.0, w / 100 - p_d) for w in (150, 200, 250)}
        rise = hr[250] - hr[200]
        return {**{f"HR_{w}": v for w, v in hr.items()}, "rise": rise, "fast": k * 0.5 / rise if rise else np.nan}


def load_model(path):
    """The MODEL object defined by a .py file."""
    path = Path(path)
    spec = importlib.util.spec_from_file_location(f"hrmodel_user_model_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "MODEL"):
        raise AttributeError(f"{path} defines no MODEL")
    model = mod.MODEL
    model.source_path = str(path)  # lets worker processes reload it
    return model


# --- checking a model ---------------------------------------------------------------------------------------

_TEST_CHANNELS = {"v": (3.0, 0.6), "g": (0.0, 8.0), "w": (200.0, 60.0), "cad": (85.0, 10.0)}


def _test_session(channels, planned=False):
    from .sessions import make_session

    n = 1800
    t = np.arange(n, dtype=float)
    t[900:] += 120  # one pause, so the reset path runs
    ch = {}
    for j, c in enumerate(channels):
        mid, amp = _TEST_CHANNELS.get(c, (1.0, 0.5))
        ch[c] = mid + amp * np.sin(2 * np.pi * t / (300 + 70 * j))
    hr = np.full(n, np.nan)
    hr[0] = 110.0
    if not planned:
        hr = 110 + 30 * (1 - np.exp(-t / 120)) + 3 * np.sin(t / 37)
    return make_session(t, hr, ch, id="check")


def check_model(model):
    """Problems a plug-in author has to fix, as messages; an empty list means the model satisfies the
    contract."""
    if not isinstance(model, HRModel):
        return ["MODEL must be an instance of a subclass of hrmodel.models.HRModel"]
    out = []
    for attr, typ in (("name", str), ("version", int), ("channels", tuple), ("params", tuple)):
        if not isinstance(getattr(model, attr, None), typ):
            out.append(f"{attr} must be a {typ.__name__}")
    if out:
        return out
    if not all(isinstance(c, str) for c in model.channels):
        out.append("channels must be strings (Session.channels keys)")
    if not all(isinstance(p, Param) for p in (*model.params, model.baseline)):
        return out + ["params and baseline must be Param instances"]
    names = [p.name for p in model.params]
    if len(set(names)) != len(names):
        out.append(f"parameter names repeat: {names}")
    if model.baseline.name in names:
        out.append(f"a parameter may not be named {model.baseline.name!r} (the baseline)")
    for p in model.params:
        if not p.lo < p.hi:
            out.append(f"{p.name}: lo {p.lo} must be below hi {p.hi}")
        if p.free and not p.lo <= p.x0 <= p.hi:
            out.append(f"{p.name}: x0 {p.x0} is outside [{p.lo}, {p.hi}]")
        bad = [v for v in p.starts if not p.lo <= v <= p.hi]
        if p.free and bad:
            out.append(f"{p.name}: starts {bad} are outside [{p.lo}, {p.hi}]")
    theta = np.array([p.x0 for p in model.params], float)
    for planned in (False, True):
        s = _test_session(model.channels, planned)
        what = "a planned session (hr = [hr0, nan, ...])" if planned else "a test session"
        h = np.full(len(s.t), model.baseline.x0)
        before = [a.copy() for a in (s.hr, *s.channels.values())]
        try:
            y = np.asarray(model.predict(theta, h, s))
        except Exception as e:  # report any failure to the author
            out.append(f"predict raised {type(e).__name__}: {e} on {what}")
            continue
        if y.shape != s.t.shape:
            out.append(f"predict returned shape {y.shape} on {what}; expected one value per sample {s.t.shape}")
            continue
        if not np.all(np.isfinite(y)):
            out.append(f"predict returned {np.sum(~np.isfinite(y))} non-finite values on {what}")
        if not all(np.array_equal(a, b, equal_nan=True) for a, b in zip(before, (s.hr, *s.channels.values()))):
            out.append(f"predict modified its input session on {what}")
        if not planned:
            y2 = np.asarray(model.predict(theta, h + 5.0, s))
            if np.allclose(y2, y):
                out.append("predict does not depend on the baseline h")
            if not np.array_equal(y, np.asarray(model.predict(theta, h, s))):
                out.append("predict is not deterministic")
    if hasattr(model, "grade_factor"):
        g = np.linspace(-20, 20, 41)
        try:
            f = np.asarray(model.grade_factor(theta, g))
            if f.shape != g.shape or not np.all(np.isfinite(f)):
                out.append("grade_factor must return a finite value per grade")
        except Exception as e:
            out.append(f"grade_factor raised {type(e).__name__}: {e}")
    if hasattr(model, "derived"):
        try:
            d = model.derived(theta, model.baseline.x0)
            if not isinstance(d, dict) or not all(isinstance(k, str) and np.isscalar(v) for k, v in d.items()):
                out.append("derived must return a dict of str -> number")
        except Exception as e:
            out.append(f"derived raised {type(e).__name__}: {e}")
    if hasattr(model, "jac"):
        out += _check_jac(model, theta)
    try:
        pickle.dumps(model)
    except Exception as e:
        if not hasattr(model, "source_path"):
            out.append(f"model cannot be pickled ({e}), so it cannot run in worker processes")
    return out


def _check_jac(model, theta):
    s = _test_session(model.channels)
    h = np.full(len(s.t), model.baseline.x0)
    try:
        Jt, Jh = (np.asarray(a) for a in model.jac(theta, h, s))
    except Exception as e:
        return [f"jac raised {type(e).__name__}: {e}"]
    if Jt.shape != (len(s.t), len(model.params)) or Jh.shape != (len(s.t), s.n_seg):
        return [f"jac must return arrays of shape {(len(s.t), len(model.params))} and {(len(s.t), s.n_seg)}"]
    out = []
    for j, p in itertools.chain(enumerate(model.params), [(None, model.baseline)]):
        step = 1e-6 * max(1.0, abs(p.x0))
        if j is None:
            num = (model.predict(theta, h + step, s) - model.predict(theta, h - step, s)) / (2 * step)
            ana = Jh[:, 0]
        else:
            tp, tm = theta.copy(), theta.copy()
            tp[j] += step
            tm[j] -= step
            num = (model.predict(tp, h, s) - model.predict(tm, h, s)) / (2 * step)
            ana = Jt[:, j]
        if not np.allclose(ana, num, rtol=1e-4, atol=1e-6 * max(1.0, np.abs(num).max())):
            out.append(f"jac column for {p.name} disagrees with finite differences")
    return out
