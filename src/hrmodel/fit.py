"""Fitting an HR model to sessions, and the uncertainty of the fit.

Every fit is weighted least squares over sessions: shared parameters theta plus one baseline per session (or
per segment). Kernels in time, bootstrap counts and cross-validation folds are all session weights. A weight
multiplies the session's loss, so integer weights equal duplicated sessions and the robust scale stays in bpm.
"""

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix, issparse

from .models import load_model
from .sessions import atomic_write, to_seconds

EXP_CUT = 5.0  # the exponential kernel gives sessions older than this many time constants weight 0
SCORE_AFTER_S = 120.0  # errors are scored after the first 2 min, which the initial HR sets


def kernel_weights(dates, at, kind="boxcar", bandwidth_days=91.0):
    """Trailing session weights ending at `at`: sessions with at - bandwidth <= date < at get 1 (boxcar), or
    exp(-age / bandwidth) for 0 < age <= EXP_CUT * bandwidth (exp)."""
    age = (to_seconds(at)[0] - to_seconds(dates)) / 86400.0
    if kind == "boxcar":
        return ((age > 0) & (age <= bandwidth_days)).astype(float)
    if kind == "exp":
        return np.where((age > 0) & (age <= EXP_CUT * bandwidth_days), np.exp(-age / bandwidth_days), 0.0)
    raise ValueError(f"kind must be 'boxcar' or 'exp', not {kind!r}")


def weighted_median(x, w):
    """Median with weights; with integer weights it equals np.median of x repeated w times."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    o = np.argsort(x, kind="stable")
    x, cw = x[o], np.cumsum(w[o])
    half = cw[-1] / 2
    return (x[np.searchsorted(cw, half, "left")] + x[np.searchsorted(cw, half, "right")]) / 2


def typical_by(h, w, groups, labels=None):
    """{label: weighted median of the baselines (every segment) of the sessions in that group}, h and w one per
    session and groups one label per session; nan for a label no session has. labels: the labels to report
    (default those in groups, sorted)."""
    groups = np.asarray(groups)
    labels = sorted(set(groups.tolist())) if labels is None else labels
    nseg = np.array([len(x) for x in h])
    hs, ws, gs = np.concatenate(h), np.repeat(np.asarray(w, float), nseg), np.repeat(groups, nseg)
    return {g: float(weighted_median(hs[gs == g], ws[gs == g])) if np.any(gs == g) else np.nan for g in labels}


def scored(s, pred):
    """Model minus measured HR where HR was measured, after the first SCORE_AFTER_S seconds."""
    ok = np.isfinite(s.hr) & (s.t > SCORE_AFTER_S)
    return pred[ok] - s.hr[ok]


def _rms(e):
    return float(np.sqrt(np.mean(e**2))) if len(e) else np.nan


# --- the least-squares problem ------------------------------------------------------------------------------


class _Problem:
    """x = (free theta, then each session's segment baselines in order). Residuals are model minus measured
    HR at every stride-th record, 0 where HR is missing."""

    def __init__(self, model, sessions, w, stride, robust, f_scale, fix):
        unknown = set(fix) - set(model.names)
        if unknown:
            raise ValueError(f"fix names unknown parameters {sorted(unknown)}; the model has {model.names}")
        self.model, self.sessions, self.w, self.fix = model, sessions, np.asarray(w, float), dict(fix)
        self.stride, self.robust, self.f_scale = stride, robust, f_scale
        self.theta0 = np.array([fix.get(p.name, p.x0) for p in model.params], float)
        self.free = [j for j, p in enumerate(model.params) if p.free and p.name not in fix]
        self.nf = len(self.free)
        self.nseg = np.array([s.n_seg for s in sessions])
        self.hoff = self.nf + np.r_[0, np.cumsum(self.nseg)]
        self.roff = np.r_[0, np.cumsum([len(s.hr[::stride]) for s in sessions])]
        self.w_row = np.repeat(self.w, np.diff(self.roff))
        self.unit = bool(np.all(self.w == 1.0))

    def theta(self, x):
        t = self.theta0.copy()
        t[self.free] = x[: self.nf]
        return t

    def h(self, x, i):
        return x[self.hoff[i] : self.hoff[i + 1]][self.sessions[i].seg]

    def centred(self, x, passes=2):
        """x with each segment's baseline moved to where its median residual is zero (within the baseline's
        bounds), so a start follows the sessions' own HR level. A segment with no measured HR keeps its value.
        The second pass takes up what the first leaves: HR does not shift with its baseline while it relaxes from
        the first measured value."""
        x = x.copy()
        theta, b = self.theta(x), self.model.baseline
        for _ in range(passes):
            for i, s in enumerate(self.sessions):
                res = self.model.predict(theta, self.h(x, i), s) - s.hr
                for k in range(self.nseg[i]):
                    r = res[(s.seg == k) & np.isfinite(res)]
                    if len(r):
                        j = self.hoff[i] + k
                        x[j] = np.clip(x[j] - np.median(r), b.lo, b.hi)
        return x

    def residuals(self, x):
        theta = self.theta(x)
        out = []
        for i, s in enumerate(self.sessions):
            res = (self.model.predict(theta, self.h(x, i), s) - s.hr)[:: self.stride]
            out.append(np.where(np.isnan(res), 0.0, res))
        r = np.concatenate(out)
        # a linear loss takes the weight on the residual; a robust one takes it in the loss itself
        return r if self.unit or self.robust else r * np.sqrt(self.w_row)

    def _blocks(self):
        """(rows, columns) of each session's block of the Jacobian. A segment baseline reaches every later
        record of its session."""
        for i, s in enumerate(self.sessions):
            seg = s.seg[:: self.stride]
            rows = self.roff[i] + np.arange(len(seg))
            yield i, rows, seg

    def sparsity(self):
        r, c = [], []
        m = self.roff[-1]
        for j in range(self.nf):
            r.append(np.arange(m))
            c.append(np.full(m, j))
        for i, rows, seg in self._blocks():
            for k in range(self.nseg[i]):
                on = rows[seg >= k]
                r.append(on)
                c.append(np.full(len(on), self.hoff[i] + k))
        r, c = np.concatenate(r), np.concatenate(c)
        return csr_matrix((np.ones(len(r), bool), (r, c)), shape=(m, self.hoff[-1]))

    def _csr_structure(self):
        """CSR indices and indptr of the model Jacobian: each row holds the free theta columns, then its
        session's baseline columns, so the row-major blocks are its data in order."""
        if not hasattr(self, "_csr"):
            idx, lens = [], []
            for i, rows, _ in self._blocks():
                cols = np.r_[np.arange(self.nf), self.hoff[i] + np.arange(self.nseg[i])]
                idx.append(np.tile(cols, len(rows)))
                lens.append(np.full(len(rows), len(cols)))
            self._csr = np.concatenate(idx), np.r_[0, np.cumsum(np.concatenate(lens))]
        return self._csr

    def jacobian(self, x):
        """From the model's own jac."""
        theta = self.theta(x)
        v = []
        for i, s in enumerate(self.sessions):
            Jt, Jh = self.model.jac(theta, self.h(x, i), s)
            blk = np.hstack([np.asarray(Jt)[:: self.stride, self.free], np.asarray(Jh)[:: self.stride]])
            blk[np.isnan(s.hr[:: self.stride])] = 0.0
            if not (self.unit or self.robust):
                blk *= np.sqrt(self.w[i])
            v.append(blk.ravel())
        return csr_matrix((np.concatenate(v), *self._csr_structure()), shape=(self.roff[-1], self.hoff[-1]))

    def soft_l1(self, z):
        """Weighted soft-L1 loss (scipy's loss callable)."""
        t = 1 + z
        return self.w_row * np.vstack([2 * (t**0.5 - 1), t**-0.5, -0.5 * t**-1.5])

    def solve(self, x0):
        m = self.model
        lo = [m.params[j].lo for j in self.free] + [m.baseline.lo] * int(self.nseg.sum())
        hi = [m.params[j].hi for j in self.free] + [m.baseline.hi] * int(self.nseg.sum())
        kw = {}
        if hasattr(m, "jac"):
            kw["jac"] = self.jacobian
        elif len(x0) > 1:  # scipy's sparse path fails for a single unknown
            kw["jac_sparsity"] = self.sparsity()
        loss = "linear" if not self.robust else "soft_l1" if self.unit else self.soft_l1
        return least_squares(self.residuals, x0, bounds=(lo, hi), x_scale="jac", loss=loss, f_scale=self.f_scale, **kw)


# --- results ------------------------------------------------------------------------------------------------


@dataclass
class Ensemble:
    """Parameter draws standing for the fit's uncertainty. Downstream code maps a function over the draws and
    takes percentiles. h_typ is the typical (median) baseline under each draw; h_typ_by the same over each group
    of sessions, when the ensemble was made with groups."""

    theta_hat: np.ndarray  # (P,)
    draws: np.ndarray  # (K, P)
    names: tuple[str, ...]
    method: str  # "bootstrap", "jackknife" or "block jackknife"
    n_sessions: int
    h_typ_hat: float = np.nan
    h_typ: np.ndarray | None = None  # (K,)
    h_typ_by_hat: dict | None = None  # {label: float}
    h_typ_by: dict | None = None  # {label: (K,)}

    def map(self, fn):
        """fn(theta) for every draw, stacked along axis 0."""
        return np.array([fn(th) for th in self.draws])

    def derived(self, model):
        """model.derived for every draw, as name -> (K,) array."""
        rows = [model.derived(th, hb) for th, hb in zip(self.draws, self.h_typ)]
        return {k: np.array([r[k] for r in rows]) for k in rows[0]}

    def band(self, samples, level=0.68):
        """(lo, hi) percentiles of samples (K, ...) along the draws. Refuses a level that leaves fewer than 5
        draws in a tail."""
        samples = np.asarray(samples)
        tail = (1 - level) / 2
        if len(samples) * tail < 5:
            raise ValueError(f"{len(samples)} draws leave {len(samples) * tail:.1f} in each tail of a {level:.0%} band")
        return np.percentile(samples, [100 * tail, 100 * (1 - tail)], axis=0)


@dataclass
class Fit:
    model_name: str
    model_version: int
    model_options: dict
    names: tuple[str, ...]  # all parameters, in theta order
    theta: np.ndarray
    free: tuple[str, ...]  # the parameters that were optimized
    session_ids: list[str]  # sessions with positive weight, in the order given
    dates: list[datetime | None]
    w: np.ndarray
    h: list[np.ndarray]  # baselines per session, one per segment
    rms: np.ndarray  # per session, scored as in cross-validation
    cost: float
    h_typ: float  # weighted median baseline
    derived: dict
    options: dict
    index: np.ndarray | None = None  # positions of these sessions in the list passed to fit()
    pred: list[np.ndarray] | None = None  # modeled HR per session
    ensemble: Ensemble | None = None
    _prob: _Problem | None = field(default=None, repr=False)
    _sol: object = field(default=None, repr=False)

    @property
    def n_sessions(self):
        return len(self.session_ids)

    @property
    def ess(self):
        """Effective number of sessions, (sum w)^2 / sum w^2."""
        return float(self.w.sum() ** 2 / (self.w**2).sum())

    def save(self, directory):
        """result.json (self-describing) and samples.npz (modeled HR, ensemble draws)."""
        d = Path(directory)
        res = dict(
            model=dict(name=self.model_name, version=self.model_version, options=self.model_options),
            params=dict(names=list(self.names), values=self.theta.tolist(), free=list(self.free)),
            derived=self.derived,
            h_typ=self.h_typ,
            cost=self.cost,
            ess=self.ess,
            options=self.options,
            sessions=[
                dict(id=i, date=dt.isoformat() if dt else None, weight=w, baseline=h.tolist(), rms=r)
                for i, dt, w, h, r in zip(self.session_ids, self.dates, self.w.tolist(), self.h, self.rms.tolist())
            ],
            ensemble=None
            if self.ensemble is None
            else dict(
                method=self.ensemble.method, n_draws=len(self.ensemble.draws), n_sessions=self.ensemble.n_sessions
            ),
        )
        text = json.dumps(_jsonable(res), indent=1, allow_nan=False)
        atomic_write(d / "result.json", lambda fh: fh.write(text.encode()))
        arrays = {}
        if self.pred is not None:
            arrays["pred"] = np.concatenate(self.pred)
            arrays["offsets"] = np.r_[0, np.cumsum([len(p) for p in self.pred])]
        if self.ensemble is not None:
            arrays["draws"] = self.ensemble.draws
            arrays["h_typ_draws"] = self.ensemble.h_typ
        atomic_write(d / "samples.npz", lambda fh: np.savez(fh, **arrays))

    @classmethod
    def load(cls, directory):
        d = Path(directory)
        res = json.loads((d / "result.json").read_text())
        ss = res["sessions"]
        names = tuple(res["params"]["names"])
        theta = np.array(res["params"]["values"], float)
        pred = ens = None
        with np.load(d / "samples.npz") as z:
            if "pred" in z:
                o = z["offsets"]
                pred = [z["pred"][o[i] : o[i + 1]] for i in range(len(o) - 1)]
            if res["ensemble"]:
                e = res["ensemble"]
                ens = Ensemble(
                    theta, z["draws"], names, e["method"], e["n_sessions"], _num(res["h_typ"]), z["h_typ_draws"]
                )
        return cls(
            model_name=res["model"]["name"],
            model_version=res["model"]["version"],
            model_options=res["model"]["options"],
            names=names,
            theta=theta,
            free=tuple(res["params"]["free"]),
            session_ids=[s["id"] for s in ss],
            dates=[datetime.fromisoformat(s["date"]) if s["date"] else None for s in ss],
            w=np.array([s["weight"] for s in ss], float),
            h=[np.array(s["baseline"], float) for s in ss],
            rms=np.array([_num(s["rms"]) for s in ss], float),
            cost=res["cost"],
            h_typ=_num(res["h_typ"]),
            derived={k: _num(v) for k, v in res["derived"].items()},
            options=res["options"],
            pred=pred,
            ensemble=ens,
        )


def _num(v):
    return np.nan if v is None else v


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer, np.bool_)):
        return o.item()
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


# --- fitting ------------------------------------------------------------------------------------------------


def fit(
    model,
    sessions,
    w=None,
    *,
    robust=False,
    f_scale=4.0,
    stride=5,
    fix=None,
    start=None,
    multistart=True,
    workers=1,
    executor=None,
):
    """Least squares (TRF, bounds, x_scale="jac", block-sparse finite differences or the model's jac) over the
    sessions with positive weight.

    robust: soft-L1 loss with scale f_scale (bpm). fix: {name: value} held fixed. start: {name: value}
    initial values; a free parameter not named starts at the model's guess(sessions) for it, else its Param.x0.
    multistart: also start from every combination of the multistart values (guess's, else Param.starts) of free
    parameters not named in start, keeping the lowest cost. Baselines start where each segment's median residual
    is zero. workers: processes for the starts; the fit is the same with any number. executor: a SessionPool of
    these sessions to run the starts on instead of a pool of the call's own (workers is then ignored).
    """
    _check_pool(executor, sessions)
    index, prob, x0s = _prepare(model, sessions, w, robust, f_scale, stride, fix, start, multistart)
    if executor is None:  # a pool of its own holds only the sessions with weight
        ss, pos = [sessions[i] for i in index], np.arange(len(index))
    else:
        ss, pos = sessions, index
    (sols,) = _solve_starts(model, ss, [(pos, prob, x0s)], workers, executor)
    options = dict(robust=robust, f_scale=f_scale, stride=stride, fix=prob.fix, multistart=multistart)
    return _result(prob, _lowest(sols), index, options)


def _prepare(model, sessions, w, robust, f_scale, stride, fix, start, multistart):
    """(positions of the sessions with weight, the problem over them, its start vectors in multistart order)."""
    w = np.ones(len(sessions)) if w is None else np.asarray(w, float)
    if w.shape != (len(sessions),) or np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("w must hold one finite, non-negative weight per session")
    index = np.flatnonzero(w > 0)
    if not len(index):
        raise ValueError("no session has positive weight")
    fix, start = dict(fix or {}), dict(start or {})
    prob = _Problem(model, [sessions[i] for i in index], w[index], stride, robust, f_scale, fix)
    guess = model.guess(prob.sessions) if hasattr(model, "guess") else {}
    base, grid = prob.theta0.copy(), []
    for j in prob.free:
        p = model.params[j]
        g = guess.get(p.name, p.x0)
        many = g if isinstance(g, tuple) else p.starts
        base[j] = start.get(p.name, g[len(g) // 2] if isinstance(g, tuple) else g)
        if multistart and many and p.name not in start:
            grid.append((j, many))
    nh = int(prob.nseg.sum())
    x0s = []
    for combo in itertools.product(*[s for _, s in grid]):
        th = base.copy()
        for (j, _), v in zip(grid, combo):
            th[j] = v
        x0s.append(prob.centred(np.r_[th[prob.free], np.full(nh, model.baseline.x0)]))
    return index, prob, x0s


def _lowest(sols):
    """The first solution of lowest cost."""
    best = None
    for sol in sols:
        if best is None or sol.cost < best.cost:
            best = sol
    return best


def _solve_starts(model, sessions, problems, workers, executor=None):
    """Solutions of [(positions in sessions, problem, start vectors)], as lists in the same order. On executor (a
    SessionPool of sessions), or with workers > 1 on a pool of its own, every start of every problem is a task."""
    tasks = [(idx, prob, x0) for idx, prob, x0s in problems for x0 in x0s]
    if len(tasks) <= 1 or (executor is None and workers <= 1):
        flat = [prob.solve(x0) for _, prob, x0 in tasks]
    else:
        ref = getattr(model, "source_path", model)
        args = [(ref, idx, p.w, p.stride, p.robust, p.f_scale, p.fix, x0) for idx, p, x0 in tasks]
        own = executor is None
        with SessionPool(sessions, min(workers, len(tasks))) if own else nullcontext(executor) as ex:
            flat = list(ex.map(_pool_solve, args))
    out, k = [], 0
    for _, _, x0s in problems:
        out.append(flat[k : k + len(x0s)])
        k += len(x0s)
    return out


def _result(prob, sol, index, options):
    m = prob.model
    theta = prob.theta(sol.x)
    h = [sol.x[prob.hoff[i] : prob.hoff[i + 1]].copy() for i in range(len(prob.sessions))]
    pred = [m.predict(theta, hi[s.seg], s) for hi, s in zip(h, prob.sessions)]
    h_typ = weighted_median(np.concatenate(h), np.repeat(prob.w, prob.nseg))
    return Fit(
        model_name=m.name,
        model_version=m.version,
        model_options=dict(getattr(m, "options", {})),
        names=m.names,
        theta=theta,
        free=tuple(m.params[j].name for j in prob.free),
        session_ids=[s.id for s in prob.sessions],
        dates=[s.start for s in prob.sessions],
        w=prob.w,
        h=h,
        rms=np.array([_rms(scored(s, p)) for s, p in zip(prob.sessions, pred)]),
        cost=float(sol.cost),
        h_typ=float(h_typ),
        derived={k: float(v) for k, v in m.derived(theta, h_typ).items()} if hasattr(m, "derived") else {},
        options=options,
        index=index,
        pred=pred,
        _prob=prob,
        _sol=sol,
    )


def baselines(model, theta, sessions, *, robust=False, f_scale=4.0, stride=5):
    """Each session's baselines (one per segment) with theta held fixed."""
    f = fit(
        model,
        sessions,
        fix=dict(zip(model.names, theta)),
        robust=robust,
        f_scale=f_scale,
        stride=stride,
        multistart=False,
    )
    return f.h


def cross_validate(
    model, sessions, w=None, *, n_folds=3, robust=False, f_scale=4.0, stride=5, fix=None, workers=1, executor=None
):
    """Held-out errors and predictions. Fold k holds out sessions i with i % n_folds == k: everything is refit
    on the others, then only the held-out sessions' baselines. Returns (errors scored as in scored(),
    concatenated in session order; modeled HR per session). workers: processes for the folds' starts, all at
    once; the result is the same with any number. executor: as for fit().

    A model's absent() parameters, those no session of a fold's training determines, are held at their start
    values in that fold (fix still wins). A held-out session that needs them is predicted and scored with
    those values: a trail run in a fold trained on road alone, with the default trail curve."""
    _check_pool(executor, sessions)
    w = np.ones(len(sessions)) if w is None else np.asarray(w, float)
    loss = dict(robust=robust, f_scale=f_scale, stride=stride)
    folds = []
    for k in range(n_folds):
        test = [i for i in range(len(sessions)) if i % n_folds == k]
        wk = w.copy()
        wk[test] = 0.0
        held = model.absent([s for s, x in zip(sessions, wk) if x > 0]) if hasattr(model, "absent") else {}
        fk = {**held, **(fix or {})}
        folds.append((test, *_prepare(model, sessions, wk, robust, f_scale, stride, fk, None, True)))
    sols = _solve_starts(model, sessions, [(index, prob, x0s) for _, index, prob, x0s in folds], workers, executor)
    preds = [None] * len(sessions)
    for (test, index, prob, _), fold_sols in zip(folds, sols):
        theta = prob.theta(_lowest(fold_sols).x)
        for i, h in zip(test, baselines(model, theta, [sessions[i] for i in test], **loss)):
            preds[i] = model.predict(theta, h[sessions[i].seg], sessions[i])
    err = np.concatenate([scored(s, p) for s, p in zip(sessions, preds)])
    return err, preds


def rolling(
    model, sessions, grid, kind="boxcar", bandwidth_days=91.0, *, robust=False, f_scale=4.0, stride=5, fix=None
):
    """A fit at each grid date with trailing kernel weights; None where no session has weight. Multistart at
    the newest date, then march back in time from two starts (the previous grid point and that newest fit),
    keeping the lower cost. Each Fit reports its effective sample size, Fit.ess."""
    dates = [s.start for s in sessions]
    kw = dict(robust=robust, f_scale=f_scale, stride=stride, fix=fix)
    out = [None] * len(grid)
    first = prev = None
    for g in np.argsort(to_seconds(grid))[::-1]:
        w = kernel_weights(dates, grid[g], kind, bandwidth_days)
        if not np.any(w > 0):
            continue
        if first is None:
            f = first = fit(model, sessions, w, **kw)
        else:
            cands = [fit(model, sessions, w, start=dict(zip(model.names, prev.theta)), multistart=False, **kw)]
            if prev is not first:
                cands.append(fit(model, sessions, w, start=dict(zip(model.names, first.theta)), multistart=False, **kw))
            f = min(cands, key=lambda c: c.cost)
        out[g] = prev = f
    return out


# --- uncertainty --------------------------------------------------------------------------------------------


class SessionPool(ProcessPoolExecutor):
    """Worker processes holding a list of sessions, for the executor of fit, cross_validate and bootstrap when
    they are given that same list. Each worker starts as a fresh interpreter importing the engine, so several
    calls on one list are quicker on one pool than on a pool each."""

    def __init__(self, sessions, workers):
        super().__init__(workers, initializer=_pool_init, initargs=(sessions,))
        self.sessions = sessions


def _check_pool(executor, sessions):
    if executor is not None and getattr(executor, "sessions", None) is not sessions:
        raise ValueError("executor must be a SessionPool of the same sessions list")


_POOL = {}


def _pool_init(sessions):
    _POOL.clear()
    _POOL["sessions"] = sessions


def _pool_model(ref):
    """A task's model: the model itself, or a plug-in model's path, loaded once per worker."""
    if not isinstance(ref, str):
        return ref
    models = _POOL.setdefault("models", {})
    if ref not in models:
        models[ref] = load_model(ref)
    return models[ref]


def _replicate(model, sessions, w, kw, groups=None, labels=None):
    f = fit(model, sessions, w, **kw)
    by = None if groups is None else typical_by(f.h, f.w, groups, labels)
    return f.theta, f.h_typ, by


def _pool_replicate(args):
    ref, pos, w, kw, groups, labels = args
    return _replicate(_pool_model(ref), [_POOL["sessions"][i] for i in pos], w, kw, groups, labels)


def _pool_solve(args):
    ref, idx, w, stride, robust, f_scale, fix, x0 = args
    ss = [_POOL["sessions"][i] for i in idx]
    return _Problem(_pool_model(ref), ss, w, stride, robust, f_scale, fix).solve(x0)


def bootstrap(model, sessions, fitted, n=200, seed=0, workers=1, progress=None, groups=None, executor=None):
    """Refits to the fit's sessions resampled with replacement, each keeping its weight. Each replicate starts
    from the fit's values of the parameters that have multistart values, the rest at x0. Seconds within a
    session are strongly correlated, so sessions are the independent unit.

    A resampled session appears as many times as drawn, each copy with its own baseline. Count weights are the
    same objective, but the optimizer stops at measurably different points along poorly determined directions
    (p_d, tau_w), so duplicating keeps replicates identical to refitting the resampled list itself.

    sessions: the list that was passed to fit(). progress(k) is called after each replicate with the number
    done; if it returns True the remaining replicates are skipped and the ensemble holds those done so far.
    groups: a label for each of the fit's sessions (Fit.session_ids order), for each group's typical baseline
    (Ensemble.h_typ_by; nan in a replicate that drew none of the group). executor: as for fit()."""
    _check_pool(executor, sessions)
    index = np.arange(len(sessions)) if fitted.index is None else fitted.index
    act = [sessions[i] for i in index]
    rng = np.random.default_rng(seed)
    N = len(act)
    draws = [rng.choice(N, N) for _ in range(n)]
    o = fitted.options
    start = {p.name: t for p, t in zip(model.params, fitted.theta) if p.starts and p.name in fitted.free}
    kw = dict(robust=o["robust"], f_scale=o["f_scale"], stride=o["stride"], fix=o["fix"], start=start, multistart=False)
    grp = None if groups is None else np.asarray(groups)
    labels = None if grp is None else sorted(set(grp.tolist()))

    def rest(idx):  # a replicate's arguments after its sessions
        return fitted.w[idx], kw, None if grp is None else grp[idx], labels

    rows = []
    if executor is None and workers <= 1:
        for idx in draws:
            rows.append(_replicate(model, [act[i] for i in idx], *rest(idx)))
            if progress is not None and progress(len(rows)):
                break
    else:
        ref = getattr(model, "source_path", model)
        own = executor is None  # a pool of its own holds only the fit's sessions
        ss, pos = (act, np.arange(N)) if own else (sessions, index)
        with SessionPool(ss, workers) if own else nullcontext(executor) as ex:
            futs = [ex.submit(_pool_replicate, (ref, pos[idx], *rest(idx))) for idx in draws]
            try:
                for fu in futs:
                    rows.append(fu.result())
                    if progress is not None and progress(len(rows)):
                        break
            finally:
                for fu in futs:
                    fu.cancel()
    by_hat = by = None
    if grp is not None:
        by_hat = typical_by(fitted.h, fitted.w, grp)
        by = {g: np.array([r[2][g] for r in rows]) for g in by_hat}
    return Ensemble(
        theta_hat=fitted.theta.copy(),
        draws=np.array([r[0] for r in rows]),
        names=fitted.names,
        method="bootstrap",
        n_sessions=N,
        h_typ_hat=fitted.h_typ,
        h_typ=np.array([r[1] for r in rows]),
        h_typ_by_hat=by_hat,
        h_typ_by=by,
    )


def _median_drop(h, w, owner, n, m):
    """First-order change of the weighted median m of h when each session's values are deleted. The exact
    delete-one median jumps between neighbouring values, which makes its jackknife variance unreliable; this
    uses the median's influence function with a Gaussian kernel density at m."""
    W = w.sum()
    sd = np.sqrt(np.average((h - np.average(h, weights=w)) ** 2, weights=w))
    if sd == 0:
        return np.zeros(n)
    bw = 1.06 * sd * (W**2 / (w**2).sum()) ** -0.2
    dens = np.sum(w * np.exp(-0.5 * ((h - m) / bw) ** 2)) / (W * bw * np.sqrt(2 * np.pi))
    return -np.bincount(owner, w * np.sign(h - m), minlength=n) / (2 * dens * W)


def _linearized(prob, sol):
    """(Jacobian, residuals) of a solved problem as a linear least-squares problem around the solution."""
    J = sol.jac.toarray() if issparse(sol.jac) else np.asarray(sol.jac)
    r = np.array(sol.fun, float)
    if prob.robust:  # scipy returns the Jacobian already scaled for the loss; scale the residuals to match
        z = (r / prob.f_scale) ** 2
        w = prob.w_row if not prob.unit else 1.0
        rho1 = w * (1 + z) ** -0.5
        rho2 = w * -0.5 * (1 + z) ** -1.5 / prob.f_scale**2
        js = np.maximum(rho1 + 2 * rho2 * r**2, np.finfo(float).eps)
        r = rho1 / np.sqrt(js) * r
    return J, r


BLOCK_S = 300.0  # block_jackknife's blocks: long against the minute or so a session's residuals stay correlated


def block_jackknife(fitted, block_s=BLOCK_S, n_draws=200, seed=0):
    """Linearized delete-one-block jackknife within a session, from the fit's Jacobian and residuals; no refits.
    The uncertainty of a fit of one session, where jackknife() has no session to delete.

    The session is cut into equal blocks of about block_s seconds (at least two), and each block with a measured
    heart rate is deleted in turn; the baselines are parameters like the others. The covariance of (theta,
    baselines) is represented by n_draws Gaussian draws, clipped to the bounds; Ensemble.h_typ is the session's
    baseline (the mean over its segments) under each draw. Parameters held fixed or sitting on a bound get no
    spread. Residuals correlated over longer than a block make the spread too small, and with B blocks it is
    itself uncertain by about 1 / sqrt(2 (B - 1))."""
    prob, sol = fitted._prob, fitted._sol
    if sol is None:
        raise ValueError("block_jackknife needs a fit made in this process; the Jacobian is not saved")
    if len(prob.sessions) != 1:
        raise ValueError(f"block_jackknife takes a fit of one session, not {len(prob.sessions)}; see jackknife()")
    if not block_s > 0:
        raise ValueError(f"block_s must be positive, not {block_s!r}")
    J, r = _linearized(prob, sol)
    t = prob.sessions[0].t[:: prob.stride]
    span = float(t[-1] - t[0])
    n_blocks = max(2, round(span / block_s))
    blk = np.minimum((n_blocks * (t - t[0]) / max(span, 1e-9)).astype(int), n_blocks - 1)
    cols = [c for c in range(J.shape[1]) if sol.active_mask[c] == 0]
    A = J[:, cols]
    H = A.T @ A
    U = []
    for b in range(n_blocks):
        Ab = A[blk == b]
        if np.any(Ab):  # else no measured heart rate in the block: nothing to delete
            U.append(np.linalg.lstsq(H - Ab.T @ Ab, Ab.T @ r[blk == b], rcond=None)[0])
    n = len(U)
    if n < 2:
        raise ValueError("block_jackknife needs measured heart rate in at least two blocks")
    U = np.array(U)
    D = np.zeros((n_draws, J.shape[1]))
    D[:, cols] = np.sqrt((n - 1) / n) * np.random.default_rng(seed).standard_normal((n_draws, n)) @ (U - U.mean(0))
    model = prob.model
    draws = np.tile(fitted.theta, (n_draws, 1))
    for c in range(prob.nf):
        if c in cols:
            p = model.params[prob.free[c]]
            draws[:, prob.free[c]] = np.clip(fitted.theta[prob.free[c]] + D[:, c], p.lo, p.hi)
    h = np.clip(fitted.h[0] + D[:, prob.nf :], model.baseline.lo, model.baseline.hi)
    return Ensemble(
        fitted.theta.copy(), draws, fitted.names, "block jackknife", 1, float(np.mean(fitted.h[0])), h.mean(1)
    )


def jackknife(fitted, n_draws=200, seed=0, groups=None):
    """Linearized delete-one-session jackknife from the fit's Jacobian and residuals; no refits.

    Each session's baseline columns are projected out, so deleting a session also re-optimizes the others'
    baselines (to first order). The jackknife covariance of (theta, h_typ) is represented by n_draws Gaussian
    draws, clipped to the parameter bounds. Parameters held fixed or sitting on a bound get no spread. groups: a
    label for each of the fit's sessions, for each group's typical baseline (Ensemble.h_typ_by); the other draws
    are the same with or without."""
    prob, sol = fitted._prob, fitted._sol
    if sol is None:
        raise ValueError("jackknife needs a fit made in this process; the Jacobian is not saved")
    n = len(prob.sessions)
    if n < 2:
        raise ValueError("jackknife needs at least two sessions; block_jackknife() takes a fit of one")
    J, r = _linearized(prob, sol)
    cols = [c for c in range(prob.nf) if sol.active_mask[c] == 0]
    H = np.zeros((len(cols), len(cols)))
    blocks = []
    for i in range(n):
        rows = slice(prob.roff[i], prob.roff[i + 1])
        A = J[rows][:, cols]
        B = J[rows, prob.hoff[i] : prob.hoff[i + 1]]
        Q = np.linalg.qr(B)[0]
        At = A - Q @ (Q.T @ A)
        rt = r[rows] - Q @ (Q.T @ r[rows])
        Hi = At.T @ At
        blocks.append((Hi, At.T @ rt, np.linalg.lstsq(B, A, rcond=None)[0]))
        H += Hi
    P = len(fitted.names)
    h_all = np.concatenate(fitted.h)
    w_seg = np.repeat(prob.w, prob.nseg)
    owner = np.repeat(np.arange(n), prob.nseg)
    drop = _median_drop(h_all, w_seg, owner, n, fitted.h_typ)
    by_hat, sel = {}, []  # each group's typical baseline and its segments
    if groups is not None:
        g_seg = np.repeat(np.asarray(groups), prob.nseg)
        by_hat = typical_by(fitted.h, prob.w, groups)
        sel = [(g_seg == g, _median_drop(h_all[g_seg == g], w_seg[g_seg == g], owner[g_seg == g], n, m))
               for g, m in by_hat.items()]  # fmt: skip
    U = np.zeros((n, P + 1))
    Ug = np.zeros((n, len(sel)))
    for i, (Hi, gi, _) in enumerate(blocks):
        dth = np.linalg.lstsq(H - Hi, gi, rcond=None)[0]
        dh = np.concatenate([-(C @ dth) for _, _, C in blocks])
        U[i, [prob.free[c] for c in cols]] = dth
        U[i, P] = weighted_median(h_all + dh, w_seg) - fitted.h_typ + drop[i]
        for j, ((s, dr), m) in enumerate(zip(sel, by_hat.values())):
            Ug[i, j] = weighted_median((h_all + dh)[s], w_seg[s]) - m + dr[i]
    Uc = U - U.mean(0)
    Z = np.random.default_rng(seed).standard_normal((n_draws, n))
    D = np.sqrt((n - 1) / n) * Z @ Uc
    Dg = np.sqrt((n - 1) / n) * Z @ (Ug - Ug.mean(0))
    lo = np.array([p.lo for p in prob.model.params])
    hi = np.array([p.hi for p in prob.model.params])
    draws = fitted.theta + D[:, :P]
    vary = np.zeros(P, bool)
    vary[[prob.free[c] for c in cols]] = True
    draws[:, vary] = np.clip(draws[:, vary], lo[vary], hi[vary])
    ens = Ensemble(fitted.theta.copy(), draws, fitted.names, "jackknife", n, fitted.h_typ, fitted.h_typ + D[:, P])
    if groups is not None:
        ens.h_typ_by_hat = by_hat
        ens.h_typ_by = {g: m + Dg[:, j] for j, (g, m) in enumerate(by_hat.items())}
    return ens


def grade_curve_table(
    model,
    ens,
    sessions,
    w=None,
    *,
    grades=np.arange(-30, 31),
    min_minutes=20.0,
    window_pct=2.0,
    surface=None,
    min_speed=1.0,
):
    """The fitted grade-adjustment curve on a grade grid, for storing.

    Rows are the contiguous block of grades around 0 that each have at least min_minutes of moving time
    (v > min_speed m/s, weighted by w) within +-window_pct. Returns grade_pct, f (best fit), f_sd (sd over draws),
    minutes (the same moving time, in the 1 % bin centered on each grade) and draws (K, rows). The support test
    pools +-window_pct so that a sparse 1 % bin inside well-covered grades does not cut the block; minutes is
    per bin, for display. surface: the curve of a model with one per surface; only the samples on that surface count
    (by the sessions' "trail" channel, where they have one)."""
    if not hasattr(model, "grade_factor"):
        raise ValueError(f"model {model.name} has no grade_factor")

    def gf(theta, g):
        return model.grade_factor(theta, g) if surface is None else model.grade_factor(theta, g, surface)

    w = np.ones(len(sessions)) if w is None else np.asarray(w, float)
    G, T = [], []
    for s, ws in zip(sessions, w):
        moving = s.channels["v"] > min_speed
        if surface is not None and "trail" in s.channels:
            moving &= (s.channels["trail"] > 0.5) == (surface == "trail")
        G.append(s.channels["g"][moving])
        T.append(np.where(s.dt > 0, s.dt, 0.0)[moving] * ws)
    G, T = np.concatenate(G), np.concatenate(T)
    grades = np.asarray(grades, float)
    minutes = np.array([T[np.floor(G + 0.5) == k].sum() / 60 for k in grades])
    ok = np.array([T[np.abs(G - k) < window_pct].sum() / 60 >= min_minutes for k in grades])
    i0 = int(np.argmin(np.abs(grades)))
    lo = hi = i0
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(grades) - 1 and ok[hi + 1]:
        hi += 1
    sel = slice(lo, hi + 1) if ok[i0] else slice(0, 0)
    g = grades[sel]
    draws = ens.map(lambda th: gf(th, g)).reshape(len(ens.draws), len(g))
    return dict(
        grade_pct=g,
        f=np.asarray(gf(ens.theta_hat, g), float),
        f_sd=draws.std(0),
        minutes=minutes[sel],
        draws=draws,
    )
