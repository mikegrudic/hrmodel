import pickle

import numpy as np
import pytest
from numba import njit

from hrmodel.models import (
    CAD_FORMS,
    GRADE_FORMS,
    GRADE_KNEE,
    HRModel,
    Param,
    RidePowerModel,
    RunGapModel,
    RunGapSurfacesModel,
    cadence_watts,
    check_model,
    grade_f,
    grade_slopes,
    load_model,
    quad_f,
    simulate,
)
from hrmodel.sessions import make_session

RUN_THETA = np.array([12.0, 45.0, 0.02, 2.3, 700.0, 4.0, 15.0, 14.0])
RIDE_THETA = np.array([15.0, 40.0, 0.02, 0.0, 600.0, 0.3, 0.0, 80.0])
JOINT_THETA = np.r_[RUN_THETA, 2.5, 10.0, 8.0]


def planned(channels, n=1200, hr0=110.0):
    hr = np.full(n, np.nan)
    hr[0] = hr0
    return make_session(np.arange(n, dtype=float), hr, channels)


@pytest.mark.parametrize(
    "model, theta, channels",
    [
        (RunGapModel(), RUN_THETA, {"v": np.full(1200, 3.0), "g": np.linspace(-10, 10, 1200)}),
        (RidePowerModel(), RIDE_THETA, {"w": np.full(1200, 200.0), "cad": np.full(1200, 90.0)}),
    ],
)
def test_planned_session_predicts(model, theta, channels):
    s = planned(channels)
    y = model.predict(theta, np.full(s.t.shape, 100.0), s)
    assert y.shape == s.t.shape and np.all(np.isfinite(y))
    assert y[0] == 110.0
    # a steady effort approaches its equilibrium
    assert y[-1] > y[0]


def test_steady_state_matches_derived():
    """Run at constant flat-equivalent speed for many tau_w: HR reaches h + k P + d tau_w (P - p_d)."""
    m = RunGapModel()
    n = 20000
    s = planned({"v": np.full(n, 1609.344 / 600), "g": np.zeros(n)}, n=n)
    y = m.predict(RUN_THETA, np.full(n, 100.0), s)
    assert y[-1] == pytest.approx(m.derived(RUN_THETA, 100.0)["HR_10"], abs=1e-6)


def test_ride_steady_state_matches_derived():
    """Constant power at the reference cadence, from above the steady state: HR settles where derived says."""
    m = RidePowerModel()
    n = 20000
    s = planned({"w": np.full(n, 200.0), "cad": np.full(n, 80.0)}, n=n, hr0=190.0)
    y = m.predict(RIDE_THETA, np.full(n, 100.0), s)
    assert y[-1] == pytest.approx(m.derived(RIDE_THETA, 100.0)["HR_200"], abs=1e-6)


def test_ride_hr_falls_with_tau_dn_and_rises_with_tau():
    """No effort and no slow stage: HR relaxes to h = 100 with tau_dn from above and tau from below."""
    m = RidePowerModel()
    theta = RIDE_THETA.copy()
    theta[2] = 0.0
    n = 600
    ch = {"w": np.zeros(n), "cad": np.zeros(n)}
    t = np.arange(n, dtype=float)
    down = m.predict(theta, np.full(n, 100.0), planned(ch, n, hr0=150.0))
    up = m.predict(theta, np.full(n, 100.0), planned(ch, n, hr0=80.0))
    assert np.allclose(down, 100 + 50 * np.exp(-t / theta[7]), rtol=0, atol=1e-9)
    assert np.allclose(up, 100 - 20 * np.exp(-t / theta[1]), rtol=0, atol=1e-9)
    one = RidePowerModel(slow_fall=False).predict(theta, np.full(n, 100.0), planned(ch, n, hr0=150.0))
    assert np.allclose(one, 100 + 50 * np.exp(-t / theta[1]), rtol=0, atol=1e-9)


def mixed_session(n=1800, seed=0):
    """Effort changing every 30 to 240 s, a pause and HR dropouts, so HR rises, falls and restarts."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    t[n // 2 :] += 120
    P = np.repeat(rng.uniform(0.5, 4.0, n), rng.integers(30, 240, n))[:n]
    hr = 120 + 25 * np.sin(t / 300) + rng.normal(0, 2, n)
    hr[rng.integers(0, n, 30)] = np.nan
    s = make_session(t, hr, {"v": P, "g": 6 * np.sin(t / 200)})
    return s, P


def test_simulate_tau_dn_defaults_to_tau():
    s, P = mixed_session()
    h = np.full(len(s.t), 100.0)
    a = simulate(s.dt, s.gap, s.reset, s.hr, P, h, 12.0, 45.0, 0.02, 2.0, 700.0)
    b = simulate(s.dt, s.gap, s.reset, s.hr, P, h, 12.0, 45.0, 0.02, 2.0, 700.0, tau_dn=45.0)
    c = simulate(s.dt, s.gap, s.reset, s.hr, P, h, 12.0, 45.0, 0.02, 2.0, 700.0, tau_dn=90.0)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.allclose(a[0], c[0]) and np.array_equal(a[1], c[1])  # tau_dn acts on HR, not on W


@njit
def _simulate_one_tau(dt, gap, reset, hr_obs, P, h, k, tau, d, p_d, tau_w):
    """The kernel before tau_dn (hrmodel f7034e2), with its arithmetic unchanged."""
    n = len(dt)
    hr = np.empty(n)
    W = np.empty(n)
    x, w = np.nan, 0.0
    for i in range(n):
        if not np.isnan(hr_obs[i]):
            x = hr_obs[i]
            break
    for i in range(n):
        if reset[i]:
            w *= np.exp(-gap[i] / tau_w)
            if not np.isnan(hr_obs[i]):
                x = hr_obs[i]
        else:
            e = np.exp(-dt[i] / tau_w)
            w = w * e + max(0.0, P[i] - p_d) * tau_w * (1.0 - e)
            eq = h[i] + k * P[i] + d * w
            x += (eq - x) * (1.0 - np.exp(-dt[i] / tau))
        hr[i] = x
        W[i] = w
    return hr, W


def test_run_predictions_unchanged_bit_for_bit():
    s, _ = mixed_session(seed=1)
    m = RunGapModel()
    h = np.full(len(s.t), 95.0)
    P = s.channels["v"] * m.grade_factor(RUN_THETA, s.channels["g"])
    old = _simulate_one_tau(s.dt, s.gap, s.reset, s.hr, P, h, *RUN_THETA[:5])[0]
    assert np.array_equal(m.predict(RUN_THETA, h, s), old)


@njit
def _simulate_two_tau(dt, gap, reset, hr_obs, P, h, k, tau, tau_dn, d, p_d, tau_w):
    """The kernel before tau_hr (hrmodel a9d3751), with its arithmetic unchanged."""
    n = len(dt)
    hr = np.empty(n)
    W = np.empty(n)
    x, w = np.nan, 0.0
    for i in range(n):
        if not np.isnan(hr_obs[i]):
            x = hr_obs[i]
            break
    for i in range(n):
        if reset[i]:
            w *= np.exp(-gap[i] / tau_w)
            if not np.isnan(hr_obs[i]):
                x = hr_obs[i]
        else:
            e = np.exp(-dt[i] / tau_w)
            w = w * e + max(0.0, P[i] - p_d) * tau_w * (1.0 - e)
            eq = h[i] + k * P[i] + d * w
            x += (eq - x) * (1.0 - np.exp(-dt[i] / (tau_dn if eq < x else tau)))
        hr[i] = x
        W[i] = w
    return hr, W


def ride_session(seed):
    s, P = mixed_session(seed=seed)
    return make_session(s.t, s.hr, {"w": 60 * P, "cad": 85 + 10 * np.sin(s.t / 50)}), P


def test_tau_hr_off_predictions_unchanged_bit_for_bit():
    """Without tau_hr, the ride model (tau_dn) and simulate predict as before the option existed."""
    s, _ = ride_session(2)
    m = RidePowerModel()
    h = np.full(len(s.t), 95.0)
    P = m.power(RIDE_THETA, s)
    k, tau, d, p_d, tau_w = RIDE_THETA[:5]
    old = _simulate_two_tau(s.dt, s.gap, s.reset, s.hr, P, h, k, tau, RIDE_THETA[7], d, p_d, tau_w)
    assert np.array_equal(m.predict(RIDE_THETA, h, s), old[0])
    new = simulate(s.dt, s.gap, s.reset, s.hr, P, h, k, tau, d, p_d, tau_w, RIDE_THETA[7])
    assert np.array_equal(new[0], old[0]) and np.array_equal(new[1], old[1])


@pytest.mark.parametrize(
    "on, off, theta",
    [
        (RunGapModel(tau_hr=True), RunGapModel(), RUN_THETA),
        (RunGapSurfacesModel(tau_hr=True), RunGapSurfacesModel(), JOINT_THETA),
        (RidePowerModel(tau_hr=True), RidePowerModel(slow_fall=False), RIDE_THETA),
    ],
)
def test_tau_hr_at_zero_is_one_tau(on, off, theta):
    """At beta_tau = 0 the option-on model is the one-tau model bit for bit; beta_tau changes it."""
    s, _ = ride_session(3) if "w" in on.channels else mixed_session(seed=3)
    s.channels["trail"] = np.ones(len(s.t))
    h = np.full(len(s.t), 95.0)
    th = np.r_[theta[: len(on.names) - 1], 0.0]
    assert np.array_equal(on.predict(th, h, s), off.predict(theta, h, s))
    th[-1] = 0.3
    assert np.max(np.abs(on.predict(th, h, s) - off.predict(theta, h, s))) > 1.0


def test_tau_hr_is_frozen_at_the_start_of_each_step():
    """One 5 s step relaxes with tau exp(beta_tau (HR - 145) / 10) at the HR it starts from, falling or rising."""
    k, tau, beta = 15.0, 40.0, 0.3
    for hr0, P, eq in ((155.0, 0.0, 100.0), (145.0, 0.0, 100.0), (125.0, 4.0, 160.0)):
        s = make_session(np.array([0.0, 5.0]), np.array([hr0, np.nan]), {})
        y = simulate(s.dt, s.gap, s.reset, s.hr, np.full(2, P), np.full(2, 100.0), k, tau, 0.0, 0.0, 600.0,
                     beta_tau=beta)[0]  # fmt: skip
        tc = tau * np.exp(beta * (hr0 - 145) / 10)
        assert y[1] == pytest.approx(eq + (hr0 - eq) * np.exp(-5 / tc), rel=0, abs=1e-12)


def test_tau_hr_option():
    """Off (the default), each model is the one fits were made with before the option: its parameters, options and
    version. On, beta_tau comes last; on rides it takes tau_dn's place, and slow_fall cannot be on with it."""
    run, joint, ride = RunGapModel(tau_hr=True), RunGapSurfacesModel(tau_hr=True), RidePowerModel(tau_hr=True)
    assert RunGapModel().names == ("k", "tau", "d", "p_d", "tau_w", "a", "b", "c") and RunGapModel().options == {}
    assert run.names == (*RunGapModel().names, "beta_tau") and run.options == {"tau_hr": True}
    assert joint.names == (*RunGapSurfacesModel().names, "beta_tau") and joint.options == {"tau_hr": True}
    assert RidePowerModel().names[-1] == "tau_dn"
    assert ride.names == (*RidePowerModel().names[:7], "beta_tau") and "tau_dn" not in ride.names
    assert ride.options == {"cad_form": "linear", "threshold": False, "slow_fall": False, "tau_hr": True}
    assert [m.version for m in (run, joint, ride)] == [RunGapModel.version, 1, 2]
    for m in (run, joint, ride):
        assert type(m)(**m.options).names == m.names
    assert RunGapModel(curve=lambda g: g * 0 + 1, tau_hr=True).names[-1] == "beta_tau"
    with pytest.raises(ValueError, match="exclude"):
        RidePowerModel(slow_fall=True, tau_hr=True)


@pytest.mark.parametrize(
    "cls, stored",
    [
        (RunGapModel, {}),
        (RunGapSurfacesModel, {}),
        (RidePowerModel, {"cad_form": "linear", "threshold": False, "slow_fall": True}),
        (RidePowerModel, {"cad_form": None, "threshold": True, "slow_fall": False}),
    ],
)
def test_old_options_rebuild_the_model_without_tau_hr(cls, stored):
    """Options stored by fits made before tau_hr or grade_form rebuild the option-off model, with the options they
    had: one tau, the quadratic grade factor."""
    m = cls(**stored)
    assert not m.tau_hr and "beta_tau" not in m.names and m.options == stored
    assert getattr(m, "grade_form", "quad") == "quad"


def test_joint_tau_hr_is_not_held_with_a_surface():
    j = RunGapSurfacesModel(tau_hr=True)
    road = planned({"v": np.full(10, 3.0), "g": np.zeros(10), "trail": np.zeros(10)}, n=10)
    trail = planned({"v": np.full(10, 3.0), "g": np.zeros(10), "trail": np.ones(10)}, n=10)
    assert j.absent([road]) == {"a_t": 3.0, "b_t": 12.0, "c_t": 12.0}
    assert j.absent([trail]) == {"a": 3.0, "b": 12.0, "c": 12.0}


def test_joint_model_runs_each_surface_on_its_curve():
    """trail 0 is run_gap with (a, b, c), trail 1 run_gap with (a_t, b_t, c_t), bit for bit; a session can mix."""
    s, _ = mixed_session(seed=1)
    j, m = RunGapSurfacesModel(), RunGapModel()
    h = np.full(len(s.t), 95.0)
    road = m.predict(RUN_THETA, h, s)
    trail = m.predict(np.r_[RUN_THETA[:5], JOINT_THETA[8:]], h, s)
    for flag, want in ((0.0, road), (1.0, trail)):
        s.channels["trail"] = np.full(len(s.t), flag)
        assert np.array_equal(j.predict(JOINT_THETA, h, s), want)
    assert np.array_equal(j.grade_factor(JOINT_THETA, s.channels["g"]), m.grade_factor(RUN_THETA, s.channels["g"]))
    with pytest.raises(ValueError, match="surface"):
        j.grade_factor(JOINT_THETA, 5.0, "gravel")


def test_joint_derived_per_surface():
    j, m = RunGapSurfacesModel(), RunGapModel()
    trail_theta = np.r_[RUN_THETA[:5], JOINT_THETA[8:]]
    assert j.derived(JOINT_THETA, 100.0) == m.derived(RUN_THETA, 100.0)
    assert j.derived(JOINT_THETA, 104.0, "trail") == m.derived(trail_theta, 104.0)
    d = j.surface_derived(JOINT_THETA, 100.0, 104.5)
    assert d["trail_offset"] == 4.5
    assert d["HR_10_trail"] - d["HR_10"] == pytest.approx(4.5)  # same dynamics, so the offset carries over
    assert d["f_up10_trail"] == j.grade_factor(JOINT_THETA, 10.0, "trail") != d["f_up10"]


def test_joint_model_holds_the_curve_of_an_absent_surface():
    j = RunGapSurfacesModel()
    s = planned({"v": np.full(10, 3.0), "g": np.zeros(10), "trail": np.zeros(10)}, n=10)
    assert j.absent([s]) == {"a_t": 3.0, "b_t": 12.0, "c_t": 12.0}
    t = planned({"v": np.full(10, 3.0), "g": np.zeros(10), "trail": np.ones(10)}, n=10)
    assert j.absent([t]) == {"a": 3.0, "b": 12.0, "c": 12.0} and j.absent([s, t]) == {}


def test_trail_delta_adds_to_the_baseline_on_trail_samples():
    """delta_t is HR_eq's baseline raised on trail samples, bit for bit; the option is recorded with the model, which
    without it is the model fits made before it used."""
    s, _ = mixed_session(seed=2)
    s.channels["trail"] = (np.sin(s.t / 250) > 0).astype(float)
    plain, j = RunGapSurfacesModel(tau_hr=True), RunGapSurfacesModel(tau_hr=True, trail_delta=True)
    assert j.names == (*plain.names[:-1], "delta_t", "beta_tau") and j.options == {"tau_hr": True, "trail_delta": True}
    assert "delta_t" not in RunGapSurfacesModel().names and RunGapSurfacesModel().options == {}
    theta = np.r_[JOINT_THETA, 6.0, 0.2]
    h = np.full(len(s.t), 97.0)
    want = plain.predict(np.r_[JOINT_THETA, 0.2], h + 6.0 * s.channels["trail"], s)
    assert np.array_equal(j.predict(theta, h, s), want)
    assert np.array_equal(j.predict(np.r_[JOINT_THETA, 0.0, 0.2], h, s), plain.predict(np.r_[JOINT_THETA, 0.2], h, s))


def test_trail_derived_quantities_include_delta():
    j, plain = RunGapSurfacesModel(trail_delta=True), RunGapSurfacesModel()
    theta = np.r_[JOINT_THETA, 6.0]
    assert j.derived(theta, 100.0) == plain.derived(JOINT_THETA, 100.0)
    assert j.derived(theta, 100.0, "trail") == plain.derived(JOINT_THETA, 106.0, "trail")
    d = j.surface_derived(theta, 100.0, 101.5)
    assert d["trail_offset"] == 1.5  # what trail runs' baselines add beyond delta_t
    assert d["HR_10_trail"] - d["HR_10"] == pytest.approx(7.5)


def test_absent_reads_every_sample():
    """A run that starts on road and goes on trail is on both surfaces: neither curve is held, nor delta_t. delta_t
    is held at 0 when no session has both, however many have each."""
    n = 10
    flat = {"v": np.full(n, 3.0), "g": np.zeros(n)}
    road = planned({**flat, "trail": np.zeros(n)}, n=n)
    trail = planned({**flat, "trail": np.ones(n)}, n=n)
    both = planned({**flat, "trail": (np.arange(n) >= 3).astype(float)}, n=n)
    j, plain = RunGapSurfacesModel(trail_delta=True), RunGapSurfacesModel()
    assert plain.absent([both]) == {} and j.absent([both]) == {} and j.absent([road, both]) == {}
    assert j.absent([road, trail]) == {"delta_t": 0.0} and plain.absent([road, trail]) == {}
    assert j.absent([road]) == {"a_t": 3.0, "b_t": 12.0, "c_t": 12.0, "delta_t": 0.0}
    assert j.absent([trail]) == {"a": 3.0, "b": 12.0, "c": 12.0, "delta_t": 0.0}


def test_joint_model_has_no_trail_scale():
    """The trail effort factor s_t was dropped. The options are keyword-only, so a positional trail_scale cannot turn
    into another option."""
    for bad in ((True,), ()):
        with pytest.raises(TypeError):
            RunGapSurfacesModel(*bad, **({} if bad else {"trail_scale": True}))
    assert RunGapSurfacesModel().names == (*RunGapModel().names, "a_t", "b_t", "c_t")
    assert not hasattr(RunGapSurfacesModel(), "scale")


def test_long_steps_match_substeps():
    """HR_eq is constant over a step, so 20 s steps with effort alternating up and down agree with 200 substeps
    each, the time constant picked afresh in every substep."""
    k, tau, tau_dn, h0 = 15.0, 40.0, 80.0, 100.0
    P = np.tile([3.0, 3.0, 0.5, 2.0, 0.5, 0.5], 10)
    t = 20.0 * np.arange(len(P))
    hr = np.full(len(P), np.nan)
    hr[0] = 120.0
    s = make_session(t, hr, {})
    y = simulate(s.dt, s.gap, s.reset, s.hr, P, np.full(len(P), h0), k, tau, 0.0, 0.0, 600.0, tau_dn)[0]
    ref = [120.0]
    x = 120.0
    for p in P[1:]:
        eq = h0 + k * p
        for _ in range(200):
            x = eq + (x - eq) * np.exp(-0.1 / (tau_dn if x > eq else tau))
        ref.append(x)
    assert np.allclose(y, ref, rtol=0, atol=1e-9)


@njit
def _simulate_every_exp(dt, gap, reset, hr_obs, P, h, k, tau, tau_dn, d, p_d, tau_w, beta_tau):
    """The kernel before it kept the exponentials of a repeated step length (hrmodel 8da0345), arithmetic
    unchanged."""
    n = len(dt)
    hr = np.empty(n)
    W = np.empty(n)
    x, w = np.nan, 0.0
    for i in range(n):
        if not np.isnan(hr_obs[i]):
            x = hr_obs[i]
            break
    for i in range(n):
        if reset[i]:
            w *= np.exp(-gap[i] / tau_w)
            if not np.isnan(hr_obs[i]):
                x = hr_obs[i]
        else:
            e = np.exp(-dt[i] / tau_w)
            w = w * e + max(0.0, P[i] - p_d) * tau_w * (1.0 - e)
            eq = h[i] + k * P[i] + d * w
            tc = tau_dn if eq < x else tau
            if beta_tau != 0.0:
                tc *= np.exp(beta_tau * (x - 145.0) / 10.0)
            x += (eq - x) * (1.0 - np.exp(-dt[i] / tc))
        hr[i] = x
        W[i] = w
    return hr, W


@pytest.mark.parametrize("tau_dn, beta", [(45.0, 0.0), (90.0, 0.0)])
def test_kept_exponentials_unchanged_bit_for_bit(tau_dn, beta):
    """Records 1 s apart with runs of other step lengths and pauses: HR and W as before, bit for bit."""
    rng = np.random.default_rng(4)
    n = 3000
    t = np.cumsum(np.where(rng.random(n) < 0.7, 1.0, rng.choice([2.0, 3.0, 7.0, 45.0], n)))
    s, P = mixed_session(n)
    s = make_session(t, s.hr, s.channels)
    h = np.full(n, 95.0)
    assert s.reset.sum() > 5 and len(np.unique(s.dt)) > 3
    old = _simulate_every_exp(s.dt, s.gap, s.reset, s.hr, P, h, 12.0, 45.0, tau_dn, 0.02, 2.0, 700.0, beta)
    new = simulate(s.dt, s.gap, s.reset, s.hr, P, h, 12.0, 45.0, 0.02, 2.0, 700.0, tau_dn, beta_tau=beta)
    assert np.array_equal(old[0], new[0]) and np.array_equal(old[1], new[1])


@pytest.mark.parametrize("tau_dn, beta", [(45.0, 0.15), (45.0, 0.3), (90.0, -0.3), (45.0, 1.0), (45.0, -0.5)])
def test_tau_hr_exponentials_match_libm(tau_dn, beta):
    """With tau(HR), the Pade form and the series in place of exp give HR within 1e-9 bpm of libm's, the slow
    stage bit for bit, over HR from about 70 to 195 bpm with pauses and steps of 1 to 7 s, so that both
    approximations and their libm fallbacks are used."""
    rng = np.random.default_rng(6)
    n = 6000
    t = np.cumsum(np.where(rng.random(n) < 0.8, 1.0, rng.choice([2.0, 3.0, 7.0, 45.0], n)))
    P = np.repeat(rng.uniform(0.3, 4.5, n), rng.integers(60, 400, n))[:n]
    hr = np.full(n, np.nan)
    hr[0] = 70.0
    s = make_session(t, hr, {})
    s.hr[s.reset] = rng.uniform(70, 190, s.reset.sum())
    h = np.full(n, 60.0)
    old = _simulate_every_exp(s.dt, s.gap, s.reset, s.hr, P, h, 30.0, 45.0, tau_dn, 0.01, 2.0, 700.0, beta)
    new = simulate(s.dt, s.gap, s.reset, s.hr, P, h, 30.0, 45.0, 0.01, 2.0, 700.0, tau_dn, beta_tau=beta)
    assert np.max(np.abs(new[0] - old[0])) <= 1e-9 and np.array_equal(new[1], old[1])
    x, step = old[0][:-1], ~s.reset[1:]  # HR at the start of each step
    u = -beta * (x - 145.0) / 10.0
    y = s.dt[1:] / (np.where(np.r_[old[0][1:]] < x, tau_dn, 45.0) * np.exp(-u))
    assert old[0].min() < 75 and old[0].max() > 185
    assert np.any(np.abs(u[step]) <= 1) and np.any(np.abs(u[step]) > 1)  # Pade form and libm
    assert np.any(y[step] < 0.1) and np.any(y[step] >= 0.1)  # series and libm


def _steady_curve(g):
    return 1 + 0.03 * g


JAC_THETA = {"run": RUN_THETA, "joint": JOINT_THETA, "ride": np.r_[RIDE_THETA[:3], 1.2, RIDE_THETA[4:]]}
JAC_MODELS = [
    *[(RunGapModel(tau_hr=th, grade_form=f), "run") for th in (False, True) for f in GRADE_FORMS],
    *[(RunGapSurfacesModel(tau_hr=th, grade_form=f), "joint") for th in (False, True) for f in GRADE_FORMS],
    *[(RunGapSurfacesModel(tau_hr=th, grade_form=f, trail_delta=True), "joint") for th in (False, True)
      for f in GRADE_FORMS],
    *[(RunGapModel(curve=_steady_curve, tau_hr=th), "run") for th in (False, True)],
    *[(RidePowerModel(cad, **o), "ride")
      for cad in (*CAD_FORMS, None) for o in ({"threshold": True}, {"slow_fall": False}, {"tau_hr": True})],
]  # fmt: skip


def jac_session():
    """mixed_session with three baseline segments, grades past the knee and the floor, trail and road, and
    some coasting."""
    s, P = mixed_session(n=4000, seed=5)
    t = s.t
    ch = {"v": P, "g": 35 * np.sin(t / 200), "trail": (np.sin(t / 500) > 0).astype(float), "w": 60 * P,
          "cad": np.where(np.sin(t / 7) > 0.9, 0.0, 85 + 10 * np.sin(t / 50))}  # fmt: skip
    from hrmodel.sessions import split_segments

    return split_segments(make_session(t, s.hr, ch), 1500.0)


@pytest.mark.parametrize("model, kind", JAC_MODELS, ids=lambda x: str(getattr(x, "options", x)))
def test_exact_jacobian_matches_finite_differences(model, kind):
    """The sensitivities propagated along the recursion against central differences of predict, every
    parameter and segment baseline; tau_hr models also pass check_model's own test of jac."""
    s = jac_session()
    extra = {"beta_tau": 0.25, "delta_t": 4.0}
    theta = np.array([extra[n] if n in extra else JAC_THETA[kind][i] for i, n in enumerate(model.names)])
    h = 95.0 + 5.0 * s.seg
    Jt, Jh = model._jac(theta, h, s)
    assert Jt.shape == (len(s.t), len(theta)) and Jh.shape == (len(s.t), s.n_seg) == (4000, 3)
    for j in range(len(theta) + s.n_seg):
        if j < len(theta):
            step = 1e-6 * max(1.0, abs(theta[j]))
            up, dn = theta.copy(), theta.copy()
            up[j] += step
            dn[j] -= step
            num = (model.predict(up, h, s) - model.predict(dn, h, s)) / (2 * step)
            ana = Jt[:, j]
        else:
            bump = 1e-4 * (s.seg == j - len(theta))
            num = (model.predict(theta, h + bump, s) - model.predict(theta, h - bump, s)) / 2e-4
            ana = Jh[:, j - len(theta)]
        ok = np.isfinite(num)
        assert np.abs(ana[ok] - num[ok]).max() <= 1e-6 * max(np.abs(num[ok]).max(), 1e-9), j
    assert hasattr(model, "jac") == model.tau_hr
    if model.tau_hr:
        assert check_model(model) == []


def test_jacobian_survives_pickling():
    """Worker processes get the model pickled, its jac with it."""
    m = pickle.loads(pickle.dumps(RunGapModel(tau_hr=True, grade_form=NEW)))
    s = jac_session()
    theta = np.r_[RUN_THETA, 0.25]
    h = np.full(len(s.t), 95.0)
    assert all(np.array_equal(a, b) for a, b in zip(m.jac(theta, h, s), m._jac(theta, h, s)))
    assert not hasattr(pickle.loads(pickle.dumps(RunGapModel())), "jac")


def test_baseline_per_sample():
    m = RunGapModel()
    s = planned({"v": np.full(4000, 3.0), "g": np.zeros(4000)}, n=4000)
    h = np.where(s.t < 2000, 100.0, 110.0)
    y = m.predict(RUN_THETA, h, s)
    y0 = m.predict(RUN_THETA, np.full(4000, 100.0), s)
    assert np.array_equal(y[:2000], y0[:2000])
    assert y[-1] - y0[-1] == pytest.approx(10.0, abs=1e-6)


def test_grade_factor():
    m = RunGapModel()
    assert m.grade_factor(RUN_THETA, 0.0) == 1.0
    assert m.grade_factor(RUN_THETA, 10.0) == pytest.approx(1 + 0.4 + 15 * 0.01)
    assert m.grade_factor(RUN_THETA, -10.0) == pytest.approx(1 - 0.4 + 14 * 0.01)
    assert np.all(quad_f(-20.0, 0.0, 0.0, np.array([50.0])) == 0.1)  # floor
    fixed = RunGapModel(curve=lambda g: 1 + 0.03 * g)
    assert fixed.names == ("k", "tau", "d", "p_d", "tau_w")
    assert fixed.grade_factor(RUN_THETA[:5], 10.0) == pytest.approx(1.3)


# --- grade forms ----------------------------------------------------------------------------------------------

NEW = GRADE_FORMS[1]
GRID = np.r_[np.linspace(-150.0, 150.0, 6001), -0.0, 1e-9, -1e-9, -25.0, 25.0]


def _quad_before(a, b, c, grade_pct):
    """quad_f before grade forms (hrmodel 17b20b5), with its arithmetic unchanged."""
    g = np.asarray(grade_pct, float)
    return np.maximum(1 + a * (g / 100) + np.where(g < 0, c, b) * (g / 100) ** 2, 0.1)


def test_quad_form_unchanged_bit_for_bit():
    """grade_form "quad", the default, is the grade factor and prediction of fits made before the option."""
    a, b, c = RUN_THETA[5:8]
    old = _quad_before(a, b, c, GRID)
    for f in (RunGapModel().grade_factor(RUN_THETA, GRID), RunGapModel(grade_form="quad").grade_factor(RUN_THETA, GRID),
              RunGapSurfacesModel().grade_factor(JOINT_THETA, GRID), quad_f(a, b, c, GRID), grade_f(a, b, c, GRID)):  # fmt: skip
        assert np.array_equal(f, old)
    assert np.array_equal(RunGapSurfacesModel().grade_factor(JOINT_THETA, GRID, "trail"),
                          _quad_before(*JOINT_THETA[8:11], GRID))  # fmt: skip
    assert np.array_equal(quad_f(-20.0, 0.0, 0.0, GRID), _quad_before(-20.0, 0.0, 0.0, GRID))  # the floor
    s, _ = mixed_session(seed=2)
    s.channels["g"] = 40 * np.sin(s.t / 150)
    h = np.full(len(s.t), 95.0)
    P = s.channels["v"] * _quad_before(a, b, c, s.channels["g"])
    want = simulate(s.dt, s.gap, s.reset, s.hr, P, h, *RUN_THETA[:5])[0]
    assert np.array_equal(RunGapModel(grade_form="quad").predict(RUN_THETA, h, s), want)


@pytest.mark.parametrize("abc", [(4.0, 15.0, 14.0), (3.2, 20.0, 16.0), (-1.0, 8.0, 30.0)])
def test_new_form_is_the_quadratic_at_flat(abc):
    """Value 1, slope a and curvature 2b uphill, 2c downhill at g = 0, as the quadratic, from one-sided
    differences; bit for bit the quadratic inside the knee."""
    a, b, c = abc
    e = 1e-3  # % grade
    for side, q in ((1, b), (-1, c)):
        f0, f1, f2 = (grade_f(a, b, c, side * k * e, NEW) for k in range(3))
        x = e / 100
        assert f0 == 1.0
        assert side * (f1 - f0) / x == pytest.approx(a + side * q * x, rel=1e-9)
        assert (f2 - 2 * f1 + f0) / x**2 == pytest.approx(2 * q, rel=1e-5)
    g = GRID[np.abs(GRID) < 100 * GRADE_KNEE]
    assert np.array_equal(grade_f(a, b, c, g, NEW), quad_f(a, b, c, g))  # the same quadratic up to the knee


@pytest.mark.parametrize("abc", [(4.0, 15.0, 14.0), (3.2, 20.0, 16.0)])
def test_new_form_is_linear_far_from_flat(abc):
    """Its slope per unit grade is a + 2 b GRADE_KNEE uphill and 2 c GRADE_KNEE - a per unit |grade| downhill past
    the knee, as grade_slopes says, and continuous there; it never curves the other way (convex on each side)."""
    a, b, c = abc
    up, dn = grade_slopes(a, b, c, NEW)
    assert (up, dn) == (a + 2 * b * GRADE_KNEE, 2 * c * GRADE_KNEE - a)
    assert grade_slopes(a, b, c) == (np.inf, np.inf)
    for g, want in ((2000.0, up), (-2000.0, dn), (26.0, up), (-26.0, dn), (25.0 + 1e-6, up), (-25.0 - 1e-6, dn)):
        f = grade_f(a, b, c, np.array([g - 1e-6, g + 1e-6]), NEW, floor=-np.inf)
        assert abs(f[1] - f[0]) / 2e-8 == pytest.approx(want, rel=1e-5)
    k = 100 * GRADE_KNEE  # the quadratic's own slope where it hands over
    for g, side, q in ((k - 1e-6, 1, b), (-k + 1e-6, -1, c)):
        f = grade_f(a, b, c, np.array([g - 1e-6, g + 1e-6]), NEW, floor=-np.inf)
        assert side * (f[1] - f[0]) / 2e-8 == pytest.approx(side * a + 2 * q * GRADE_KNEE, rel=1e-5)
    g = np.linspace(-150, 150, 3001)
    term = grade_f(0.0, 1.0, 1.0, g, NEW, floor=-np.inf) - 1  # the curvature term alone
    assert np.all(np.diff(term, 2)[g[1:-1] != 0] >= -1e-12)
    assert np.all(term <= (g / 100) ** 2 + 1e-15)  # never above the quadratic


def test_grade_form_option():
    """quad, the default, stores no option, so fits made before it rebuild unchanged; the other form is stored and
    rebuilt, alone or with the other options; the parameters are the same either way."""
    assert RunGapModel().grade_form == "quad" and RunGapModel(grade_form="quad").options == {}
    m = RunGapModel(grade_form=NEW, tau_hr=True)
    assert m.options == {"tau_hr": True, "grade_form": NEW} and m.names == RunGapModel(tau_hr=True).names
    assert RunGapModel(**m.options).grade_form == NEW and m.version == RunGapModel.version
    j = RunGapSurfacesModel(grade_form=NEW)
    assert j.options == {"grade_form": NEW} and RunGapSurfacesModel(**j.options).grade_form == NEW
    assert j.names == RunGapSurfacesModel().names
    theta = JOINT_THETA
    for surface, i in (("road", 5), ("trail", 8)):
        assert np.array_equal(j.grade_factor(theta, GRID, surface), grade_f(*theta[i : i + 3], GRID, NEW))
    with pytest.raises(ValueError, match="grade_form"):
        RunGapModel(grade_form="cubic")
    with pytest.raises(ValueError, match="fixed curve"):
        RunGapModel(curve=lambda g: g * 0 + 1, grade_form=NEW)
    with pytest.raises(ValueError, match="grade form"):
        grade_f(1.0, 1.0, 1.0, 5.0, "cubic")


def test_new_form_predicts_with_its_grade_factor():
    s, _ = mixed_session(seed=3)
    s.channels["g"] = 45 * np.sin(s.t / 150)
    h = np.full(len(s.t), 95.0)
    m = RunGapModel(grade_form=NEW)
    P = s.channels["v"] * grade_f(*RUN_THETA[5:8], s.channels["g"], NEW)
    assert np.array_equal(m.predict(RUN_THETA, h, s), simulate(s.dt, s.gap, s.reset, s.hr, P, h, *RUN_THETA[:5])[0])
    assert not np.allclose(m.predict(RUN_THETA, h, s), RunGapModel().predict(RUN_THETA, h, s))
    assert check_model(m) == [] and check_model(RunGapSurfacesModel(grade_form=NEW)) == []


def test_cadence_term():
    assert cadence_watts(0.5, 0.0, 90.0, "linear") == pytest.approx(5.0)
    assert cadence_watts(0.5, 0.01, 90.0, "quad") == pytest.approx(6.0)
    assert cadence_watts(0.5, 0.0, 0.0, "linear") == 0.0  # coasting
    # the cubic form has slope c_cad at the reference cadence
    e = 1e-4
    assert (cadence_watts(0.5, 0.0, 80 + e, "cubic") - cadence_watts(0.5, 0.0, 80 - e, "cubic")) / (
        2 * e
    ) == pytest.approx(0.5)


def test_ride_options_set_free_parameters():
    def free(m):
        return [p.name for p in m.params if p.free]

    assert free(RidePowerModel()) == ["k", "tau", "d", "tau_w", "c_cad", "tau_dn"]
    assert free(RidePowerModel(None)) == ["k", "tau", "d", "tau_w", "tau_dn"]
    every = ["k", "tau", "d", "p_d", "tau_w", "c_cad", "c_cad2", "tau_dn"]
    assert free(RidePowerModel("quad", threshold=True)) == every
    assert free(RidePowerModel(slow_fall=False)) == ["k", "tau", "d", "tau_w", "c_cad"]
    assert RidePowerModel().names[-1] == "tau_dn" and RidePowerModel().options["slow_fall"]
    with pytest.raises(ValueError):
        RidePowerModel("sqrt")


@pytest.mark.parametrize(
    "model",
    [RunGapModel(), RunGapSurfacesModel(), RidePowerModel(), RidePowerModel("cubic", threshold=True),
     RidePowerModel(slow_fall=False), RunGapModel(tau_hr=True), RunGapSurfacesModel(tau_hr=True),
     RidePowerModel(tau_hr=True)],
)
def test_check_model_passes_builtins(model):
    assert check_model(model) == []


class Broken(HRModel):
    name = "broken"
    version = 1
    channels = ("v",)
    params = (Param("k", 500.0, 0.0, 100.0), Param("k", 1.0, 0.0, 2.0))

    def predict(self, theta, h, s):
        return np.full(len(s.t) - 1, np.nan)


class NaNOnPlanned(HRModel):
    name = "nan_on_planned"
    version = 1
    channels = ("v",)
    params = (Param("k", 10.0, 0.0, 100.0),)

    def predict(self, theta, h, s):
        return s.hr + theta[0] * s.channels["v"] + h  # passes NaN HR straight through


class NoPredict(HRModel):
    name, version, channels, params = "x", 1, ("v",), (Param("k", 1.0, 0.0, 2.0),)


def test_check_model_reports_problems():
    msgs = check_model(Broken())
    text = "\n".join(msgs)
    assert "repeat" in text
    assert "x0 500.0 is outside" in text
    assert "shape" in text

    msgs = check_model(NaNOnPlanned())
    assert len(msgs) == 1 and "non-finite" in msgs[0] and "planned" in msgs[0]

    msgs = check_model(NoPredict())
    assert len(msgs) == 2 and all("NotImplementedError" in m for m in msgs)
    assert "subclass" in check_model(object())[0]


def test_load_model(tmp_path):
    p = tmp_path / "my_model.py"
    p.write_text("from hrmodel.models import RunGapModel\nclass Mine(RunGapModel):\n    version = 7\nMODEL = Mine()\n")
    m = load_model(p)
    assert m.version == 7 and m.source_path == str(p)
    assert check_model(m) == []
    (tmp_path / "none.py").write_text("x = 1\n")
    with pytest.raises(AttributeError, match="no MODEL"):
        load_model(tmp_path / "none.py")
