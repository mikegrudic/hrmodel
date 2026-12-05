import numpy as np
import pytest

from hrmodel.models import (
    HRModel,
    Param,
    RidePowerModel,
    RunGapModel,
    cadence_watts,
    check_model,
    load_model,
    quad_f,
)
from hrmodel.sessions import make_session

RUN_THETA = np.array([12.0, 45.0, 0.02, 2.3, 700.0, 4.0, 15.0, 14.0])
RIDE_THETA = np.array([15.0, 40.0, 0.02, 0.0, 600.0, 0.3, 0.0])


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

    assert free(RidePowerModel()) == ["k", "tau", "d", "tau_w", "c_cad"]
    assert free(RidePowerModel(None)) == ["k", "tau", "d", "tau_w"]
    assert free(RidePowerModel("quad", threshold=True)) == ["k", "tau", "d", "p_d", "tau_w", "c_cad", "c_cad2"]
    with pytest.raises(ValueError):
        RidePowerModel("sqrt")


@pytest.mark.parametrize("model", [RunGapModel(), RidePowerModel(), RidePowerModel("cubic", threshold=True)])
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
    p.write_text(
        "from hrmodel.models import RunGapModel\nclass Mine(RunGapModel):\n    version = 7\nMODEL = Mine()\n"
    )
    m = load_model(p)
    assert m.version == 7 and m.source_path == str(p)
    assert check_model(m) == []
    (tmp_path / "none.py").write_text("x = 1\n")
    with pytest.raises(AttributeError, match="no MODEL"):
        load_model(tmp_path / "none.py")
