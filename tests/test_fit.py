import dataclasses
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from hrmodel.fit import (
    Ensemble,
    Fit,
    SessionPool,
    _prepare,
    _rms,
    baselines,
    block_jackknife,
    bootstrap,
    cross_validate,
    fit,
    grade_curve_table,
    jackknife,
    kernel_weights,
    rolling,
    typical_by,
    weighted_median,
)
from hrmodel.models import HRModel, Param, RidePowerModel, RunGapModel, RunGapSurfacesModel, load_model, quad_f
from hrmodel.sessions import load_ride, load_run, make_session, split_segments

LOCAL = Path(__file__).resolve().parent / "local"
RUN = RunGapModel()
TRUE = np.array([12.0, 45.0, 0.02, 2.3, 700.0, 4.0, 15.0, 14.0])
T0 = datetime(2026, 1, 1, 7, tzinfo=UTC)
NO_SLOW = {"d": 0.0, "p_d": 2.5, "tau_w": 600.0}
TRUE_SLOW = {"d": TRUE[2], "p_d": TRUE[3], "tau_w": TRUE[4]}  # fewer free parameters, no multistart
RIDE = RidePowerModel()
RIDE_TRUE = np.array([15.0, 40.0, 0.02, 0.0, 600.0, 0.4, 0.0, 80.0])  # HR falls more slowly than it rises
RIDE_LEGACY = RidePowerModel(slow_fall=False)  # the legacy script's ride model: one fast time constant


def synth_runs(n, seed, minutes=45, noise=0.5, scatter_a=0.0, scatter_k=0.0, phi=0.0, step_s=None):
    """Runs simulated from the model at TRUE: piecewise-constant speed over rolling hills, baselines ~ N(100, 5),
    noise AR(1) with coefficient phi and sd noise. scatter_*: per-session sd of a and k. step_s: the baseline
    rises 10 bpm at this time. Returns (sessions, true baselines)."""
    rng = np.random.default_rng(seed)
    out, hs = [], []
    for i in range(n):
        t = np.arange(minutes * 60, dtype=float)
        ph = rng.uniform(0, 2 * np.pi, 2)
        g = 7 * np.sin(2 * np.pi * t / 900 + ph[0]) + 3 * np.sin(2 * np.pi * t / 240 + ph[1])
        v = np.empty_like(t)
        j = 0
        while j < len(t):
            L = rng.integers(120, 420)
            v[j : j + L] = rng.uniform(2.0, 3.8)
            j += L
        h = rng.normal(100, 5)
        th = TRUE.copy()
        th[0] += scatter_k * rng.standard_normal()
        th[5] += scatter_a * rng.standard_normal()
        hr = np.full(len(t), np.nan)
        hr[0] = 120.0
        s = make_session(t, hr, {"v": v, "g": g}, id=f"r{i}", start=T0 + timedelta(days=i))
        hb = np.full(len(t), h) if step_s is None else np.where(t < step_s, h, h + 10)
        e = np.empty(len(t))
        e[0] = rng.standard_normal()
        xi = rng.standard_normal(len(t))
        for k in range(1, len(t)):
            e[k] = phi * e[k - 1] + np.sqrt(1 - phi**2) * xi[k]
        s.hr = RUN.predict(th, hb, s) + noise * e
        s.hr[0] = 120.0
        s.hr[rng.integers(0, len(t), 20)] = np.nan  # dropouts
        out.append(s)
        hs.append(h)
    return out, np.array(hs)


@pytest.fixture(scope="module")
def data():
    return synth_runs(8, 0)


@pytest.fixture(scope="module")
def base(data):
    return fit(RUN, data[0])


def test_parameter_recovery(data, base):
    assert np.allclose(base.theta, TRUE, rtol=0.08)
    assert np.allclose(np.concatenate(base.h), data[1], atol=0.3)
    assert base.free == RUN.names and base.n_sessions == 8 and base.ess == 8
    assert np.all(base.rms < 1.0)  # noise sd 0.5


def rescaled(sessions, hr=(1.0, 0.0), speed=1.0):
    """Copies with HR -> hr[0] HR + hr[1] and v -> speed v: the same runs by an athlete with other heart rates and
    paces."""
    return [
        dataclasses.replace(s, hr=hr[0] * s.hr + hr[1], channels={**s.channels, "v": speed * s.channels["v"]})
        for s in sessions
    ]


@pytest.mark.parametrize(
    "hr, speed",
    [((0.5, 0.0), 1.0), ((1.0, -45.0), 1.0), ((1.0, 60.0), 1.0), ((1.3, 0.0), 3.6), ((0.5, 20.0), 0.3)],
)
def test_fit_follows_a_rescaling_of_heart_rate_and_speed(data, hr, speed):
    """HR -> s HR + c and v -> q v leave the fit as good and the grade curve and time constants as they were, with
    k and d times s / q, p_d times q and the baselines s h + c."""
    ss, _ = data
    (s, c), q = hr, speed
    f0 = fit(RUN, ss, fix={"p_d": TRUE[3]})
    f = fit(RUN, rescaled(ss, hr, speed), fix={"p_d": q * TRUE[3]})
    want = f0.theta * np.array([s / q, 1, s / q, q, 1, 1, 1, 1])
    assert np.allclose(f.theta, want, rtol=1e-3), dict(zip(RUN.names, f.theta / want))
    assert np.allclose(np.concatenate(f.h), s * np.concatenate(f0.h) + c, atol=0.02 * s)
    assert np.allclose(f.rms, s * f0.rms, rtol=1e-3)


def test_starts_come_from_the_data(data):
    """No start carries a heart rate or a pace of its own: under HR -> s HR + c and v -> q v the starting k and d
    go to s / q times theirs, the p_d grid to q times its own, and the baselines to s h + c."""
    ss, _ = data
    (s, c), q = (0.5, 20.0), 1.2  # q keeps the p_d grid inside p_d's bounds
    _, prob, x0s = _prepare(RUN, ss, None, False, 4.0, 5, {}, None, True)
    _, _, y0s = _prepare(RUN, rescaled(ss, (s, c), q), None, False, 4.0, 5, {}, None, True)
    assert len(x0s) == len(y0s) == 9  # p_d by tau_w
    scale = np.array([s / q, 1, s / q, q, 1, 1, 1, 1])
    for x, y in zip(x0s, y0s):
        assert np.allclose(y[:8], scale * x[:8], rtol=1e-9)
        assert np.allclose(y[8:], s * x[8:] + c, atol=0.1)
    P = np.concatenate([t.channels["v"] * RUN.grade_factor(RUN.x0(), t.channels["g"]) for t in ss])
    assert sorted({x[3] for x in x0s}) == pytest.approx(np.percentile(P, [5, 50, 95]))
    res = RUN.predict(prob.theta(x0s[0]), prob.h(x0s[0], 0), ss[0]) - ss[0].hr
    assert abs(np.nanmedian(res)) < 0.1  # each baseline starts where its session's residuals are centred


def test_a_start_given_or_a_model_without_guess_keeps_its_own_values(data):
    ss, _ = data
    _, _, x0s = _prepare(RUN, ss, None, False, 4.0, 5, {}, {"k": 3.0, "p_d": 2.0}, True)
    assert len(x0s) == 3 and all(x[0] == 3.0 and x[3] == 2.0 for x in x0s)  # only tau_w's grid is left

    class Plain(HRModel):
        name, version, channels = "plain", 1, ("v",)
        params = (Param("k", 7.0, 0.0, 100.0, starts=(5.0, 9.0)),)

        def predict(self, theta, h, s):
            return h + theta[0] * s.channels["v"]

    _, _, x0s = _prepare(Plain(), ss, None, False, 4.0, 5, {}, None, True)
    assert [x[0] for x in x0s] == [5.0, 9.0]


def test_zero_one_weights_equal_subset(data):
    ss = data[0][:5]
    w = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    a = fit(RUN, ss, w, fix=NO_SLOW)
    b = fit(RUN, [ss[0], ss[2], ss[3]], fix=NO_SLOW)
    assert np.array_equal(a.theta, b.theta) and a.cost == b.cost
    assert a.session_ids == ["r0", "r2", "r3"] and list(a.index) == [0, 2, 3]


@pytest.mark.parametrize("robust", [False, True])
def test_integer_weights_equal_duplicates_objective(data, robust):
    """At fixed theta the objective is convex in the baselines and is solved exactly, so this compares the
    weighted and duplicated objectives themselves."""
    ss = data[0][:3]
    fix = dict(zip(RUN.names, TRUE * 1.05))  # off the truth, so robust residuals are not all small
    a = fit(RUN, ss, [2.0, 1.0, 3.0], fix=fix, robust=robust)
    b = fit(RUN, [ss[0], ss[0], ss[1], ss[2], ss[2], ss[2]], fix=fix, robust=robust)
    assert a.cost == pytest.approx(b.cost, rel=1e-9)
    assert np.allclose(np.concatenate(a.h), np.concatenate(b.h)[[0, 2, 3]], atol=1e-6)


def test_integer_weights_equal_duplicates_fit(data):
    ss = data[0][:3]
    a = fit(RUN, ss, [2.0, 1.0, 3.0], fix=NO_SLOW)
    b = fit(RUN, [ss[0], ss[0], ss[1], ss[2], ss[2], ss[2]], fix=NO_SLOW)
    assert np.allclose(a.theta, b.theta, rtol=1e-3)
    assert a.h_typ == np.median(np.repeat(np.concatenate(a.h), [2, 1, 3]))


def test_weighted_median_matches_repeats():
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = rng.normal(size=7)
        w = rng.integers(1, 4, 7)
        assert weighted_median(x, w) == np.median(np.repeat(x, w))


def test_fix_pins_parameters(data):
    f = fit(RUN, data[0][:3], fix=NO_SLOW)
    assert f.theta[2] == 0.0 and f.theta[3] == 2.5 and f.theta[4] == 600.0
    assert f.free == ("k", "tau", "a", "b", "c")
    with pytest.raises(ValueError, match="unknown"):
        fit(RUN, data[0][:3], fix={"q": 1.0})


def test_fix_outside_bounds(data):
    """p_d = 0, below its bound when fitted: held there through the fit, its multistart starts dropped, and through
    the jackknife, bootstrap and cross-validation."""
    ss = data[0][:4]
    zero = {"p_d": 0.0}
    _, prob, x0s = _prepare(RUN, ss, None, False, 4.0, 5, zero, None, True)
    assert len(x0s) == len(RUN.params[4].starts) and "p_d" not in [RUN.params[j].name for j in prob.free]
    f = fit(RUN, ss, fix=zero)
    assert f.theta[3] == 0.0 and "p_d" not in f.free and f.options["fix"] == zero
    assert np.all(jackknife(f).draws[:, 3] == 0.0)
    assert np.all(bootstrap(RUN, ss, f, n=2).draws[:, 3] == 0.0)
    err, _ = cross_validate(RUN, ss, fix=zero)
    assert np.all(np.isfinite(err))


def test_baselines_reproduce_fit(data, base):
    h = baselines(RUN, base.theta, data[0])
    assert np.allclose(np.concatenate(h), np.concatenate(base.h), atol=0.01)


def test_segment_baselines_recover_a_step():
    (s,), (h,) = synth_runs(1, 5, minutes=180, step_s=5400.0)
    s = split_segments(s, 5400.0)
    (hs,) = baselines(RUN, TRUE, [s])
    assert np.allclose(hs, [h, h + 10], atol=0.3)
    # the step also comes out of a joint fit next to unsplit sessions
    others, _ = synth_runs(3, 6)
    f = fit(RUN, [s, *others], fix=TRUE_SLOW)
    assert f.h[0][1] - f.h[0][0] == pytest.approx(10.0, abs=0.3)


def test_cross_validate(data):
    err, preds = cross_validate(RUN, data[0][:6], fix=TRUE_SLOW)
    assert len(preds) == 6 and all(np.all(np.isfinite(p)) for p in preds)
    assert np.sqrt(np.mean(err**2)) < 1.0


def test_kernel_weights():
    at = T0 + timedelta(days=10)
    dates = [T0 + timedelta(days=d) for d in (-1, 0, 5, 9.5, 10, 11)]
    assert list(kernel_weights(dates, at, "boxcar", 10)) == [0, 1, 1, 1, 0, 0]  # [at - 10 d, at)
    w = kernel_weights(dates, at, "exp", 2)
    assert w[3] == pytest.approx(np.exp(-0.5 / 2)) and w[4] == 0 and w[5] == 0
    assert w[0] == 0  # beyond 5 time constants
    with pytest.raises(ValueError):
        kernel_weights(dates, at, "gauss", 2)


def test_rolling(data):
    ss = data[0]
    grid = [T0 - timedelta(days=5), T0 + timedelta(days=4), T0 + timedelta(days=8)]
    fix = TRUE_SLOW
    out = rolling(RUN, ss, grid, "boxcar", 4.0, fix=fix)
    assert out[0] is None
    assert out[1].session_ids == ["r0", "r1", "r2", "r3"] and out[2].session_ids == ["r4", "r5", "r6", "r7"]
    assert out[1].ess == 4
    direct = fit(RUN, ss, kernel_weights([s.start for s in ss], grid[1], "boxcar", 4.0), fix=fix)
    assert out[1].cost <= direct.cost * (1 + 1e-6)
    ex = rolling(RUN, ss, grid[1:], "exp", 3.0, fix=fix)
    assert 1 < ex[1].ess < 8


class StaticFD(HRModel):
    """HR = h + k v + c g."""

    name = "static"
    version = 1
    channels = ("v", "g")
    params = (Param("k", 5.0, 0.0, 50.0), Param("c", 0.0, -5.0, 5.0))

    def predict(self, theta, h, s):
        return h + theta[0] * s.channels["v"] + theta[1] * s.channels["g"]


class Static(StaticFD):
    """The same, with exact derivatives."""

    calls = 0

    def jac(self, theta, h, s):
        self.calls += 1
        Jh = (s.seg[:, None] == np.arange(s.n_seg)).astype(float)
        return np.column_stack([s.channels["v"], s.channels["g"]]), Jh


def test_model_jacobian_is_used(data):
    ss = [split_segments(data[0][0], 900.0), *data[0][1:3]]
    m = Static()
    a = fit(m, ss, [1.0, 2.0, 1.0])
    b = fit(StaticFD(), ss, [1.0, 2.0, 1.0])
    assert m.calls > 0
    assert np.allclose(a.theta, b.theta, rtol=1e-6)
    assert np.allclose(np.concatenate(a.h), np.concatenate(b.h), atol=1e-6)


def test_ensemble_band_and_derived(base):
    rng = np.random.default_rng(0)
    draws = base.theta * (1 + 0.01 * rng.standard_normal((40, 8)))
    ens = Ensemble(base.theta, draws, base.names, "bootstrap", 8, base.h_typ, base.h_typ + rng.normal(0, 1, 40))
    lo, hi = ens.band(ens.map(lambda th: th[0]), 0.68)
    assert lo < base.theta[0] < hi
    with pytest.raises(ValueError, match="tail"):
        ens.band(ens.map(lambda th: th[0]), 0.95)  # 40 draws leave 1 per tail
    d = ens.derived(RUN)
    assert d["HR_10"].shape == (40,)


def test_jackknife_runs(base):
    ens = jackknife(base, n_draws=300, seed=1)
    assert ens.draws.shape == (300, 8) and ens.method == "jackknife" and ens.n_sessions == 8
    sd = ens.draws.std(0)
    assert np.all(sd > 0) and np.all(np.isfinite(ens.h_typ))
    # white noise, correct model: spread comparable to the actual estimation error
    assert np.all(np.abs(base.theta - TRUE) < 6 * sd)


def test_bootstrap_workers_agree(data):
    ss = data[0][:4]
    f = fit(RUN, ss, fix=NO_SLOW)
    a = bootstrap(RUN, ss, f, n=3, seed=2, workers=1)
    b = bootstrap(RUN, ss, f, n=3, seed=2, workers=2)
    assert np.array_equal(a.draws, b.draws) and np.array_equal(a.h_typ, b.h_typ)
    assert a.method == "bootstrap" and a.n_sessions == 4


def test_fit_and_cross_validate_workers_agree(data):
    """Starts and folds solved in worker processes give the serial results bit for bit, Jacobian included."""
    ss = data[0][:4]
    a, b = fit(RUN, ss), fit(RUN, ss, workers=2)
    assert np.array_equal(a.theta, b.theta) and a.cost == b.cost
    assert all(np.array_equal(x, y) for x, y in zip(a.h, b.h))
    assert np.array_equal(jackknife(a).draws, jackknife(b).draws)
    m = RunGapModel(tau_hr=True, grade_form="quad_linear")
    (e1, p1), (e2, p2) = cross_validate(m, ss), cross_validate(m, ss, workers=2)
    assert np.array_equal(e1, e2) and all(np.array_equal(x, y) for x, y in zip(p1, p2))


def test_one_session_pool_for_several_calls(data, tmp_path):
    """fit, cross_validate (a built-in and a plug-in model) and bootstrap on one SessionPool give the serial
    results bit for bit; a bootstrap stopped early leaves the pool usable; a pool of another list is refused."""
    ss = data[0][:4]
    w = np.array([1.0, 0.0, 2.0, 1.0])  # the fit's positions differ from the pool's
    (tmp_path / "plug.py").write_text("from hrmodel.models import RunGapModel\nMODEL = RunGapModel(tau_hr=True)\n")
    models = (RUN, load_model(tmp_path / "plug.py"))
    a = fit(RUN, ss, w)
    cv = [cross_validate(m, ss, fix=NO_SLOW) for m in models]
    boot = bootstrap(RUN, ss, a, n=3, seed=2)
    with SessionPool(ss, 2) as pool:
        b = fit(RUN, ss, w, executor=pool)
        cv_pool = [cross_validate(m, ss, fix=NO_SLOW, executor=pool) for m in models]
        assert len(bootstrap(RUN, ss, b, n=6, seed=2, executor=pool, progress=lambda k: k >= 1).draws) == 1
        boot_pool = bootstrap(RUN, ss, b, n=3, seed=2, executor=pool)
        with pytest.raises(ValueError, match="SessionPool"):
            fit(RUN, list(ss), executor=pool)
    assert np.array_equal(a.theta, b.theta) and a.cost == b.cost and np.array_equal(a.index, b.index)
    assert all(np.array_equal(x, y) for x, y in zip(a.h, b.h, strict=True))
    for (e1, p1), (e2, p2) in zip(cv, cv_pool):
        assert np.array_equal(e1, e2) and all(np.array_equal(x, y) for x, y in zip(p1, p2, strict=True))
    assert np.array_equal(boot.draws, boot_pool.draws) and np.array_equal(boot.h_typ, boot_pool.h_typ)


def test_bootstrap_progress_hook_and_early_stop(data):
    ss = data[0][:4]
    f = fit(RUN, ss, fix=NO_SLOW)
    seen = []
    full = bootstrap(RUN, ss, f, n=5, seed=1, progress=lambda k: seen.append(k))
    assert seen == [1, 2, 3, 4, 5] and len(full.draws) == 5
    stop = lambda k: k >= 2  # noqa: E731
    serial = bootstrap(RUN, ss, f, n=5, seed=1, progress=stop)
    assert np.array_equal(serial.draws, full.draws[:2]) and np.array_equal(serial.h_typ, full.h_typ[:2])
    pooled = bootstrap(RUN, ss, f, n=5, seed=1, workers=2, progress=stop)
    assert len(pooled.draws) == 2 and np.allclose(pooled.draws, full.draws[:2])


def test_grade_curve_table(data, base):
    ens = jackknife(base, n_draws=50)
    tab = grade_curve_table(RUN, ens, data[0], min_minutes=20.0)
    g = tab["grade_pct"]
    assert np.all(np.diff(g) == 1) and g[0] < 0 < g[-1]
    assert np.allclose(tab["f"], RUN.grade_factor(base.theta, g))
    assert tab["draws"].shape == (50, len(g)) and np.allclose(tab["f_sd"], tab["draws"].std(0))
    assert tab["minutes"].sum() > 0 and np.all(tab["minutes"] >= 0)
    # hills reach about +-10 %: no support beyond
    assert g[-1] <= 11 and g[0] >= -11
    none = grade_curve_table(RUN, ens, data[0], min_minutes=1e6)
    assert len(none["grade_pct"]) == 0


def test_grade_curve_table_counts_slow_hiking_above_min_speed(base):
    """Steep grades hiked at 0.7 m/s: the default min_speed (1 m/s) leaves them out of the support and the
    minutes; a lower one counts them, both in the support test and in the minutes column."""
    ens = jackknife(base, n_draws=20)
    t = np.arange(0.0, 4 * 3600.0, 2.0)
    g = 40 * (2 * np.abs((t / 1800) % 2 - 1) - 1)  # sweeps -40..40 % evenly, an hour a cycle
    v = np.where(np.abs(g) > 12, 0.7, 3.0)
    ss = [make_session(t, np.full(len(t), np.nan), {"v": v, "g": g}, id=f"h{k}") for k in range(3)]
    grid = np.arange(-60, 61)
    fast = grade_curve_table(RUN, ens, ss, grades=grid)
    slow = grade_curve_table(RUN, ens, ss, grades=grid, min_speed=0.2)
    assert -12 <= fast["grade_pct"][0] and fast["grade_pct"][-1] <= 12
    assert slow["grade_pct"][0] == -39 and slow["grade_pct"][-1] == 39  # 20 min within +-2 % of each grade
    assert np.allclose(slow["f"], RUN.grade_factor(base.theta, slow["grade_pct"]))
    # minutes holds the same moving time per 1 % bin
    k = np.floor(g + 0.5)
    for tab, moving in ((fast, v > 1.0), (slow, v > 0.2)):
        expect = [3 * np.sum(np.where(moving & (k == x), 2.0, 0.0)) / 60 for x in tab["grade_pct"]]
        assert np.allclose(tab["minutes"], expect)
    assert np.all(slow["minutes"] > 0)


def test_save_load_roundtrip(tmp_path, base):
    base.ensemble = jackknife(base, n_draws=40)
    try:
        base.save(tmp_path / "fit")
    finally:
        ens, base.ensemble = base.ensemble, None
    g = Fit.load(tmp_path / "fit")
    assert g.model_name == "run_gap" and g.names == RUN.names and np.array_equal(g.theta, base.theta)
    assert g.session_ids == base.session_ids and g.dates == base.dates
    assert all(np.array_equal(a, b) for a, b in zip(g.h, base.h))
    assert all(np.array_equal(a, b) for a, b in zip(g.pred, base.pred))
    assert g.derived == pytest.approx(base.derived) and g.options == base.options
    assert np.array_equal(g.ensemble.draws, ens.draws) and g.ensemble.method == "jackknife"
    import json

    res = json.loads((tmp_path / "fit" / "result.json").read_text())
    assert res["model"] == {"name": "run_gap", "version": 1, "options": {}}
    assert set(res["sessions"][0]) == {"id", "date", "weight", "baseline", "rms"}


def synth_rides(n, seed):
    """Rides simulated from the ride model at RIDE_TRUE: power and cadence steps every 200 s, noise sd 0.5."""
    rng = np.random.default_rng(seed)
    ss = []
    for i in range(n):
        t = np.arange(2400.0)
        w = np.repeat(rng.uniform(120, 280, 12), 200)
        cad = np.repeat(rng.uniform(70, 100, 12), 200)
        hr = np.full(len(t), np.nan)
        hr[0] = 110.0
        s = make_session(t, hr, {"w": w, "cad": cad}, id=f"b{i}", start=T0 + timedelta(days=i))
        s.hr = RIDE.predict(RIDE_TRUE, np.full(len(t), 90.0 + i), s) + 0.5 * rng.standard_normal(len(t))
        ss.append(s)
    return ss


@pytest.fixture(scope="module")
def rides():
    return synth_rides(4, 4)


def test_ride_model_fits(rides):
    f = fit(RIDE, rides)
    assert f.free == ("k", "tau", "d", "tau_w", "c_cad", "tau_dn")
    assert np.allclose(f.theta[[0, 1, 5, 7]], RIDE_TRUE[[0, 1, 5, 7]], rtol=0.05)
    assert set(f.derived) == {"HR_150", "HR_200", "HR_250", "rise", "fast"}
    # both time constants are recovered within their bootstrap spread, which is far smaller than their difference
    sd = bootstrap(RIDE, rides, f, n=20, seed=0).draws.std(0)
    for j in (1, 7):
        assert abs(f.theta[j] - RIDE_TRUE[j]) < 2 * sd[j], RIDE.names[j]
    assert RIDE_TRUE[7] - RIDE_TRUE[1] > 10 * (sd[1] + sd[7])


def test_warm_start_from_a_version_1_ride_fit(tmp_path, rides):
    """A stored fit of the ride model before tau_dn loads, and its parameters start a fit of today's model."""
    import json

    fit(RIDE_LEGACY, rides).save(tmp_path / "v1")
    p = tmp_path / "v1" / "result.json"
    res = json.loads(p.read_text())  # rewritten as version 1 stored it: no tau_dn, no slow_fall option
    res["model"]["version"] = 1
    del res["model"]["options"]["slow_fall"]
    for k in ("names", "values"):
        res["params"][k] = res["params"][k][:7]
    p.write_text(json.dumps(res))

    v1 = Fit.load(tmp_path / "v1")
    assert (v1.model_name, v1.model_version) == ("ride_power", 1) and v1.names == RIDE.names[:7]
    warm = fit(RIDE, rides, start=dict(zip(v1.names, v1.theta)), multistart=False)
    cold = fit(RIDE, rides)
    assert warm.model_version == 2 and warm.names == RIDE.names
    assert warm.cost <= cold.cost * (1 + 1e-6)
    assert np.allclose(warm.theta, cold.theta, rtol=1e-3)


# --- the fast time constant as a function of HR (tau_hr) -------------------------------------------------------


def hr_tau_hr(t, P, h, hr0, k, tau, beta, d, p_d, tau_w, sub=20):
    """HR with time constant tau exp(beta (HR - 145) / 10), recomputed every 1/sub of a step: written apart from
    hrmodel's kernel, which holds it over each step, so the data do not come from the code under test."""
    x, w = hr0, 0.0
    out = [x]
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        e = math.exp(-dt / tau_w)
        w = w * e + max(0.0, P[i] - p_d) * tau_w * (1.0 - e)
        eq = h + k * P[i] + d * w
        for _ in range(sub):
            x = eq + (x - eq) * math.exp(-dt / sub / (tau * math.exp(beta * (x - 145.0) / 10.0)))
        out.append(x)
    return np.array(out)


def synth_tau_hr(kind, n, seed, beta):
    """Sessions whose HR spans about 120 to 175 bpm, from hr_tau_hr at the run model's TRUE (runs) or RIDE_TRUE
    (rides) with tau taken at 145 bpm, noise sd 0.5. Returns (sessions, theta of the tau_hr model)."""
    rng = np.random.default_rng(seed)
    out = []
    th = np.r_[TRUE, beta] if kind == "run" else np.r_[RIDE_TRUE[:7], beta]
    for i in range(n):
        t = np.arange(2400.0)
        effort = np.repeat(rng.uniform(0.3, 1.0, 12), 200)
        hr = np.full(len(t), np.nan)
        if kind == "run":
            ch = {"v": 1.5 + 2.5 * effort, "g": 6 * np.sin(2 * np.pi * t / 600 + rng.uniform(0, 6))}
            P = ch["v"] * quad_f(*TRUE[5:8], ch["g"])
        else:
            ch = {"w": 330 * effort, "cad": np.repeat(rng.uniform(70, 100, 12), 200)}
            P = (ch["w"] + th[5] * (ch["cad"] - 80)) / 100
        s = make_session(t, hr, ch, id=f"t{i}", start=T0 + timedelta(days=i))
        s.hr = hr_tau_hr(t, P, 95.0 + 2 * i, 110.0, th[0], th[1], beta, *th[2:5]) + 0.5 * rng.standard_normal(len(t))
        out.append(s)
    return out, th


@pytest.mark.parametrize("kind", ["run", "ride"])
def test_tau_hr_recovery(kind):
    """A known beta_tau is recovered with its sign, and tau at 145 bpm with it; the model without the option, or
    with beta_tau ignored, fits these data measurably worse."""
    model = RunGapModel(tau_hr=True) if kind == "run" else RidePowerModel(tau_hr=True)
    ss, th = synth_tau_hr(kind, 4, 7, 0.3)
    fix = TRUE_SLOW if kind == "run" else {}
    f = fit(model, ss, fix=fix)
    got = dict(zip(f.names, f.theta))
    assert got["beta_tau"] == pytest.approx(0.3, abs=0.03)
    assert got["tau"] == pytest.approx(th[1], rel=0.05)
    assert np.all(f.rms < 0.6)
    one = fit(RunGapModel() if kind == "run" else RidePowerModel(slow_fall=False), ss, fix=fix)
    assert np.median(one.rms) > 1.5 * np.median(f.rms)


@pytest.mark.parametrize("kind", ["run", "ride"])
def test_tau_hr_fits_with_its_jacobian_as_with_finite_differences(kind):
    """A tau_hr model fits with its exact Jacobian; the same model without it (finite differences) reaches the
    same fit, to within the optimizer's stopping tolerance."""

    def model():
        return RunGapModel(tau_hr=True, grade_form="quad_linear") if kind == "run" else RidePowerModel(tau_hr=True)

    ss, _ = synth_tau_hr(kind, 4, 7, 0.3)
    fix = TRUE_SLOW if kind == "run" else {}
    exact, fd = model(), model()
    calls = []
    exact.jac = lambda *a: calls.append(1) or exact._jac(*a)
    del fd.jac
    a, b = fit(exact, ss, fix=fix), fit(fd, ss, fix=fix)
    assert calls and a.free == b.free
    assert np.allclose(a.theta, b.theta, rtol=1e-4, atol=0)
    assert a.cost == pytest.approx(b.cost, rel=1e-9)
    assert np.allclose(np.concatenate(a.h), np.concatenate(b.h), rtol=0, atol=1e-3)


def test_tau_hr_fits_round_trip_and_old_fits_rebuild(tmp_path, rides):
    """A fit's stored options rebuild its model: one made before tau_hr existed the option-off model, predicting
    as the fit did bit for bit; one made with it, the tau_hr model."""
    import json

    old = fit(RIDE, rides)
    old.save(tmp_path / "old")
    res = json.loads((tmp_path / "old" / "result.json").read_text())
    assert res["model"]["options"] == {"cad_form": "linear", "threshold": False, "slow_fall": True}
    g = Fit.load(tmp_path / "old")
    m = RidePowerModel(**g.model_options)
    assert m.names == g.names and not m.tau_hr
    assert all(np.array_equal(m.predict(g.theta, h[s.seg], s), p) for h, s, p in zip(g.h, rides, old.pred))

    new = fit(RidePowerModel(tau_hr=True), rides, start=dict(zip(g.names, g.theta)), multistart=False)
    new.save(tmp_path / "new")
    g = Fit.load(tmp_path / "new")
    assert g.model_options["tau_hr"] and RidePowerModel(**g.model_options).names == g.names
    assert g.names[-1] == "beta_tau" and g.model_version == 2


def test_grade_form_fits_round_trip(tmp_path, data, base):
    """A fit with the new grade form stores it and rebuilds its model, predicting as the fit did bit for bit; the
    grade-curve table follows the form."""
    import json

    from hrmodel.models import GRADE_FORMS

    ss = data[0]
    new = fit(RunGapModel(grade_form=GRADE_FORMS[1]), ss, start=dict(zip(base.names, base.theta)), multistart=False)
    new.save(tmp_path / "new")
    res = json.loads((tmp_path / "new" / "result.json").read_text())
    assert res["model"] == {"name": "run_gap", "version": 1, "options": {"grade_form": GRADE_FORMS[1]}}
    g = Fit.load(tmp_path / "new")
    m = RunGapModel(**g.model_options)
    assert m.grade_form == GRADE_FORMS[1] and m.names == g.names
    assert all(np.array_equal(m.predict(g.theta, h[s.seg], s), p) for h, s, p in zip(g.h, ss, new.pred))
    tab = grade_curve_table(m, jackknife(new), ss, min_minutes=1.0)
    assert np.array_equal(tab["f"], m.grade_factor(new.theta, tab["grade_pct"]))


@pytest.mark.slow
def test_jackknife_and_bootstrap_spreads_agree():
    ss, _ = synth_runs(30, 11, minutes=40, noise=1.5, phi=0.95, scatter_a=0.6, scatter_k=1.0)
    f = fit(RUN, ss)
    boot = bootstrap(RUN, ss, f, n=200, seed=0, workers=4)
    jk = jackknife(f, n_draws=4000, seed=0)
    db, dj = boot.derived(RUN), jk.derived(RUN)
    ratios = {k: np.std(dj[k]) / np.std(db[k]) for k in ("f_up5", "f_dn5", "f_up10", "f_dn10", "HR_10", "HR_8")}
    print("\njackknife sd / bootstrap sd:", {k: round(float(v), 3) for k, v in ratios.items()})
    for k in ("f_up5", "f_dn5", "f_up10", "f_dn10"):
        assert 0.7 <= ratios[k] <= 1.3, k


# --- the joint road + trail model ---------------------------------------------------------------------------

JOINT = RunGapSurfacesModel()
TRUE_J = np.r_[TRUE, 2.0, 9.0, 8.0]  # a flatter trail curve


def synth_joint(n_road, n_trail, seed, offset=5.0):
    """synth_runs re-simulated under TRUE_J, the last n_trail on trail with baselines offset higher. Returns
    (sessions, true baselines, surface of each)."""
    ss, hs = synth_runs(n_road + n_trail, seed)
    rng = np.random.default_rng(seed + 100)
    groups = ["road"] * n_road + ["trail"] * n_trail
    for s, g, i in zip(ss, groups, range(len(ss))):
        s.channels["trail"] = np.full(len(s.t), float(g == "trail"))
        hs[i] += offset if g == "trail" else 0.0
        gone = np.isnan(s.hr)
        s.hr = JOINT.predict(TRUE_J, np.full(len(s.t), hs[i]), s) + 0.5 * rng.standard_normal(len(s.t))
        s.hr[gone] = np.nan
    return ss, hs, groups


@pytest.fixture(scope="module")
def joint():
    ss, hs, groups = synth_joint(5, 5, 0)
    return ss, hs, groups, fit(JOINT, ss)


def test_joint_parameter_recovery(joint):
    _, hs, groups, f = joint
    assert f.model_name == "run_gap_surfaces" and f.free == JOINT.names
    assert np.allclose(f.theta, TRUE_J, rtol=0.08)
    assert np.allclose(np.concatenate(f.h), hs, atol=0.3)
    g = np.array(groups)
    by = typical_by(f.h, f.w, groups)
    assert by["road"] == pytest.approx(np.median(hs[g == "road"]), abs=0.3)
    assert by["trail"] == pytest.approx(np.median(hs[g == "trail"]), abs=0.3)
    # the two curves differ where the data are: the trail one is flatter uphill
    assert JOINT.grade_factor(f.theta, 8.0, "trail") < JOINT.grade_factor(f.theta, 8.0, "road") - 0.05


def test_joint_fit_on_one_surface_is_run_gap(joint):
    """Road sessions only: the trail curve is held where it starts, and the rest is the run_gap fit."""
    ss, _, groups, _ = joint
    road = [s for s, g in zip(ss, groups) if g == "road"]
    held = JOINT.absent(road)
    f = fit(JOINT, road, fix=held)
    g = fit(RUN, road)
    assert set(f.free) == set(RUN.names) and f.theta[8:].tolist() == [3.0, 12.0, 12.0]
    assert np.allclose(f.theta[:8], g.theta, rtol=1e-4)
    assert np.allclose(np.concatenate(f.h), np.concatenate(g.h), atol=1e-3)
    ens = jackknife(f)
    assert np.all(ens.draws[:, 8:] == f.theta[8:]) and np.all(ens.draws[:, :8].std(0) > 0)


def test_jackknife_groups(joint):
    _, _, groups, f = joint
    plain = jackknife(f, n_draws=400, seed=3)
    ens = jackknife(f, n_draws=400, seed=3, groups=groups)
    assert np.array_equal(ens.draws, plain.draws) and np.array_equal(ens.h_typ, plain.h_typ)
    assert plain.h_typ_by is None and ens.h_typ_by_hat == typical_by(f.h, f.w, groups)
    one = jackknife(f, n_draws=400, seed=3, groups=["all"] * len(groups))
    assert np.allclose(one.h_typ_by["all"], plain.h_typ, rtol=0, atol=1e-9)


def test_jackknife_groups_match_delete_one_refits():
    """Road run faster than trail, so a change in k moves the two surfaces' baselines differently, and baselines
    barely scatter: each surface's typical baseline then has a spread of its own, which exact delete-one-session
    refits measure."""
    ss, _, groups = synth_joint(6, 6, 0)
    rng = np.random.default_rng(0)
    for s, g in zip(ss, groups):
        s.channels["v"] = s.channels["v"] * (1.3 if g == "road" else 0.6)
        gone = np.isnan(s.hr)
        e, x = np.zeros(len(s.t)), rng.standard_normal(len(s.t))
        for k in range(1, len(s.t)):
            e[k] = 0.97 * e[k - 1] + np.sqrt(1 - 0.97**2) * x[k]
        h = 100.0 + 0.3 * rng.standard_normal() + (5.0 if g == "trail" else 0.0)
        s.hr = JOINT.predict(TRUE_J, np.full(len(s.t), h), s) + 3.0 * e
        s.hr[gone] = np.nan
    f = fit(JOINT, ss, fix=TRUE_SLOW)
    ens = jackknife(f, n_draws=4000, groups=groups)
    n = len(ss)
    exact = {"road": [], "trail": []}
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        fi = fit(JOINT, [ss[j] for j in keep], fix=TRUE_SLOW, start=dict(zip(JOINT.names, f.theta)), multistart=False)
        for g, v in typical_by(fi.h, fi.w, [groups[j] for j in keep]).items():
            exact[g].append(v)
    for g, x in exact.items():
        sd = np.sqrt((n - 1) / n * np.sum((np.array(x) - np.mean(x)) ** 2))
        assert ens.h_typ_by[g].std() == pytest.approx(sd, rel=0.15), g


@pytest.mark.parametrize("model", [JOINT, RunGapSurfacesModel(tau_hr=True, grade_form="quad_linear")])
def test_cross_validation_holds_a_surface_absent_from_a_fold(model):
    """One trail run among road runs: the fold that holds it out trains on road alone, so it holds the trail
    parameters at their start, and the trail run is predicted with them after refitting its baseline."""
    ss, _, groups = synth_joint(5, 1, 3)
    i = groups.index("trail")
    _, preds = cross_validate(model, ss, fix=TRUE_SLOW)
    w = np.array([float(j % 3 != i % 3) for j in range(len(ss))])
    held = model.absent([s for s, x in zip(ss, w) if x > 0])
    assert set(held) == {"a_t", "b_t", "c_t"}
    f = fit(model, ss, w, fix={**held, **TRUE_SLOW})
    assert not set(held) & set(f.free)
    out = [j for j in range(len(ss)) if w[j] == 0]  # the fold's held-out sessions, their baselines refit together
    h = baselines(model, f.theta, [ss[j] for j in out])[out.index(i)]
    assert np.array_equal(preds[i], model.predict(f.theta, h[ss[i].seg], ss[i]))


def test_bootstrap_groups(joint):
    ss, _, groups, f = joint
    plain = bootstrap(JOINT, ss, f, n=3, seed=1)
    a = bootstrap(JOINT, ss, f, n=3, seed=1, groups=groups)
    b = bootstrap(JOINT, ss, f, n=3, seed=1, groups=groups, workers=2)
    assert np.array_equal(a.draws, plain.draws) and plain.h_typ_by is None
    assert a.h_typ_by_hat == typical_by(f.h, f.w, groups)
    for g in ("road", "trail"):
        assert np.array_equal(a.h_typ_by[g], b.h_typ_by[g]) and a.h_typ_by[g].shape == (3,)
    # each replicate's value is the median of its own refit's baselines on that surface
    rng = np.random.default_rng(1)
    idx = rng.choice(len(ss), len(ss))
    start = {p.name: t for p, t in zip(JOINT.params, f.theta) if p.starts}
    r = fit(JOINT, [ss[i] for i in idx], start=start, multistart=False)
    assert a.h_typ_by["trail"][0] == typical_by(r.h, r.w, np.array(groups)[idx], ["road", "trail"])["trail"]


def test_grade_curve_table_per_surface(joint):
    ss, _, groups, f = joint
    ens = jackknife(f, n_draws=50)
    trail = [s for s, g in zip(ss, groups) if g == "trail"]
    tab = grade_curve_table(JOINT, ens, trail, min_minutes=5.0, surface="trail")
    g = tab["grade_pct"]
    assert len(g) > 5 and np.allclose(tab["f"], JOINT.grade_factor(f.theta, g, "trail"))
    assert np.allclose(tab["draws"], [JOINT.grade_factor(th, g, "trail") for th in ens.draws])
    road = grade_curve_table(JOINT, ens, ss, min_minutes=5.0)
    assert np.allclose(road["f"], JOINT.grade_factor(f.theta, road["grade_pct"]))


JOINT_D = RunGapSurfacesModel(trail_delta=True)


def synth_mixed(n_road, n_trail, n_mixed, seed, delta=6.0, offset=2.0):
    """synth_joint's runs under TRUE_J with delta_t = ``delta``, the last n_mixed switching between road and trail
    every 10 minutes; trail and mixed runs' baselines ``offset`` higher. Returns (sessions, true baselines)."""
    ss, hs = synth_runs(n_road + n_trail + n_mixed, seed)
    rng = np.random.default_rng(seed + 200)
    theta = np.r_[TRUE_J, delta]
    for i, s in enumerate(ss):
        kind = "road" if i < n_road else "trail" if i < n_road + n_trail else "mixed"
        tr = {"road": np.zeros(len(s.t)), "trail": np.ones(len(s.t))}.get(kind)
        s.channels["trail"] = ((s.t // 600) % 2 == 1).astype(float) if tr is None else tr
        hs[i] += 0.0 if kind == "road" else offset
        gone = np.isnan(s.hr)
        s.hr = JOINT_D.predict(theta, np.full(len(s.t), hs[i]), s) + 0.5 * rng.standard_normal(len(s.t))
        s.hr[gone] = np.nan
    return ss, hs


def test_trail_delta_is_recovered_from_runs_that_switch_surface():
    ss, hs = synth_mixed(3, 3, 4, 0)
    f = fit(JOINT_D, ss, fix={**TRUE_SLOW, **JOINT_D.absent(ss)})
    assert "delta_t" in f.free
    th = dict(zip(f.names, f.theta))
    assert th["delta_t"] == pytest.approx(6.0, abs=0.3)
    assert np.allclose(np.concatenate(f.h), hs, atol=0.4)  # the baselines keep the day-level offset alone


def test_trail_delta_is_held_at_zero_without_a_run_on_both_surfaces():
    ss, _ = synth_mixed(4, 4, 0, 1)
    held = JOINT_D.absent(ss)
    assert held == {"delta_t": 0.0}
    f = fit(JOINT_D, ss, fix={**TRUE_SLOW, **held})
    assert "delta_t" not in f.free and f.theta[JOINT_D.names.index("delta_t")] == 0.0
    g = fit(JOINT, ss, fix=TRUE_SLOW)  # the model without the option, as fits made before it
    assert np.allclose(f.theta[:11], g.theta, rtol=1e-4)


def test_grade_curve_table_counts_each_surface_by_sample():
    """A run that switches surface lends each table its own stretches."""
    ss, _ = synth_mixed(0, 0, 3, 2)
    f = fit(JOINT_D, ss, fix=TRUE_SLOW)
    ens = jackknife(f, n_draws=20)
    mins = {g: grade_curve_table(JOINT_D, ens, ss, min_minutes=1.0, surface=g)["minutes"].sum() for g in ("road", "trail")}
    on = np.concatenate([s.channels["trail"][s.channels["v"] > 1.0] for s in ss])
    assert mins["trail"] == pytest.approx(on.sum() / 60, rel=0.02) and mins["road"] == pytest.approx((1 - on).sum() / 60, rel=0.02)


# --- against the legacy scripts (private data) --------------------------------------------------------------


def golden(sport):
    p = LOCAL / f"model_goldens_{sport}.npz"
    if not p.exists():
        pytest.skip(f"{p.name} not present; see tests/tools/make_model_goldens.py")
    z = np.load(p)
    load = load_run if sport == "run" else load_ride
    return z, [load(LOCAL / "model_fit" / str(n)) for n in z["files"]]


@pytest.fixture(scope="module")
def run_golden():
    return golden("run")


@pytest.fixture(scope="module")
def ride_golden():
    return golden("ride")


@pytest.fixture(scope="module")
def run_fit(run_golden):
    return fit(RUN, run_golden[1])


@pytest.fixture(scope="module")
def ride_fit(ride_golden):
    return fit(RIDE_LEGACY, ride_golden[1])


@pytest.mark.local
def test_run_fit_matches_legacy(run_golden, run_fit):
    z, _ = run_golden
    assert np.allclose(run_fit.theta, z["theta"], rtol=1e-4, atol=0)
    assert np.allclose(np.concatenate(run_fit.h), z["h"], rtol=1e-4, atol=0)
    assert run_fit.cost == pytest.approx(float(z["cost"]), rel=1e-6)


@pytest.mark.local
def test_run_robust_fit_matches_legacy(run_golden):
    z, ss = run_golden
    f = fit(RUN, ss, robust=True)
    assert np.allclose(f.theta, z["theta_robust"], rtol=1e-3, atol=0)


@pytest.mark.local
def test_ride_fit_matches_legacy(ride_golden, ride_fit):
    z, _ = ride_golden
    assert ride_fit.names[7] == "tau_dn" and "tau_dn" not in ride_fit.free
    assert np.allclose(ride_fit.theta[:7], z["theta"], rtol=1e-4, atol=0)
    assert np.allclose(np.concatenate(ride_fit.h), z["h"], rtol=1e-4, atol=0)
    assert ride_fit.cost == pytest.approx(float(z["cost"]), rel=1e-6)


@pytest.mark.local
def test_bootstrap_matches_legacy(run_golden, run_fit, ride_golden, ride_fit):
    for (z, ss), f, model in ((run_golden, run_fit, RUN), (ride_golden, ride_fit, RIDE_LEGACY)):
        ens = bootstrap(model, ss, f, n=len(z["boot"]), seed=0)
        rows = np.column_stack([ens.draws[:, : z["boot"].shape[1] - 1], ens.h_typ])  # the legacy ride has no tau_dn
        assert np.allclose(rows, z["boot"], rtol=1e-3, atol=0), model.name


@pytest.mark.local
def test_cross_validation_matches_legacy(run_golden, ride_golden):
    z, ss = run_golden

    def same(err, ref):  # each held-out residual (bpm; many are near zero), and their rms
        return np.allclose(err, ref, rtol=1e-4, atol=0.01) and _rms(err) == pytest.approx(_rms(ref), rel=1e-4)

    assert same(cross_validate(RUN, ss)[0], z["cv_err"])
    assert same(cross_validate(RunGapModel(curve=lambda g: np.ones_like(g)), ss)[0], z["cv_err_flat"])
    z, ss = ride_golden
    assert same(cross_validate(RIDE_LEGACY, ss)[0], z["cv_err"])


@pytest.mark.local
def test_grade_table_matches_legacy(run_golden):
    z, ss = run_golden
    if "table_full" not in z:
        pytest.skip("goldens predate table_full; rerun make_model_goldens.py")
    ens = Ensemble(
        z["theta"], z["boot"][:, :8], RUN.names, "bootstrap", len(ss), float(np.median(z["h"])), z["boot"][:, 8]
    )
    tab = grade_curve_table(RUN, ens, ss, grades=np.arange(-12, 17), min_minutes=0.0)
    mine = np.column_stack([tab["grade_pct"], tab["f"], tab["f_sd"]])
    assert np.allclose(mine, z["table_full"], rtol=1e-6, atol=0)
    # the file write_table produced, at its printed precision
    assert np.all(np.abs(mine - z["table"][:, :3]) <= 0.5e-4 + 1e-12)


def one_run(seed=0, minutes=60, phi=0.97, noise=2.0):
    """A run with noise correlated over about half a minute, to fit alone."""
    (s,), _ = synth_runs(1, seed, minutes=minutes, noise=noise, phi=phi)
    return s


OWN = {n: v for n, v in zip(RUN.names, TRUE) if n not in ("k", "d")}  # a run's own gain and slow stage


def test_block_jackknife_matches_delete_one_block_refits():
    s = one_run()
    f = fit(RUN, [s], fix=OWN)
    ens = block_jackknife(f, block_s=300.0, n_draws=4000)
    assert ens.method == "block jackknife" and ens.n_sessions == 1 and ens.h_typ_hat == pytest.approx(f.h[0][0])
    n = 12  # an hour in blocks of 5 minutes
    exact = []
    for b in range(n):
        gone = dataclasses.replace(s, hr=np.where((s.t >= 300 * b) & (s.t < 300 * (b + 1)), np.nan, s.hr))
        gone.hr[0] = s.hr[0]  # the state still starts where it did
        fb = fit(RUN, [gone], fix=OWN, start=dict(zip(RUN.names, f.theta)), multistart=False)
        exact.append([fb.theta[0], fb.theta[2], fb.h[0][0]])
    sd = np.sqrt((n - 1) / n * np.sum((np.array(exact) - np.mean(exact, 0)) ** 2, 0))
    got = np.array([ens.draws[:, 0].std(), ens.draws[:, 2].std(), ens.h_typ.std()])
    assert np.allclose(got, sd, rtol=0.12)
    held = [j for j, name in enumerate(RUN.names) if name in OWN]
    assert np.all(ens.draws[:, held] == f.theta[held])  # held parameters carry no spread
    assert abs(np.mean(ens.draws[:, 0]) - f.theta[0]) < 0.1 * got[0]


def test_block_jackknife_covers_the_truth_under_correlated_noise():
    """Over simulated copies of a run, the estimates' real scatter against the spread the block jackknife gives:
    blocks of 5 minutes hold noise correlated over half a minute, where the least-squares covariance is far too
    small."""
    est, sds = [], []
    for seed in range(24):
        f = fit(RUN, [one_run(seed, minutes=75)], fix=OWN, start={"k": TRUE[0], "d": TRUE[2]}, multistart=False)
        ens = block_jackknife(f)
        est.append([f.theta[0], f.theta[2]])
        sds.append([ens.draws[:, 0].std(), ens.draws[:, 2].std()])
    ratio = np.median(sds, 0) / np.std(est, 0)
    assert np.all((ratio > 0.6) & (ratio < 1.5)), ratio


def test_block_jackknife_refusals_and_bounds(data):
    with pytest.raises(ValueError, match="one session"):
        block_jackknife(fit(RUN, data[0][:2], fix=NO_SLOW, multistart=False))
    s = one_run(minutes=30)
    f = fit(RUN, [s], fix=OWN)
    with pytest.raises(ValueError, match="block_s must be positive"):
        block_jackknife(f, block_s=0)
    assert block_jackknife(f, block_s=1e6).draws[:, 0].std() > 0  # never fewer than two blocks
    quiet = dataclasses.replace(s, hr=np.where(s.t < 800, s.hr, np.nan))  # heart rate in the first of two blocks
    with pytest.raises(ValueError, match="at least two blocks"):
        block_jackknife(fit(RUN, [quiet], fix=OWN), block_s=900.0)
    with pytest.raises(ValueError, match="made in this process"):
        block_jackknife(dataclasses.replace(f, _sol=None))  # as a fit loaded from disk
    # a parameter on its bound gets no spread: here heart rate that sags with effort, which d >= 0 cannot follow
    sag = dataclasses.replace(s, hr=RUN.predict(np.r_[TRUE[:2], -0.01, TRUE[3:]], np.full(len(s.t), 100.0), s))
    fz = fit(RUN, [sag], fix=OWN)
    ens = block_jackknife(fz)
    assert fz.theta[2] < 1e-9 and np.ptp(ens.draws[:, 2]) == 0.0 and ens.draws[:, 0].std() > 0

