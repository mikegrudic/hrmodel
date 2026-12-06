import csv
import json
from pathlib import Path

import numpy as np
import pytest
from test_fit import JOINT, JOINT_S, RUN, TRUE_SLOW, synth_joint, synth_runs, synth_scaled, synth_tau_hr

from hrmodel import report
from hrmodel.cli import main, parse
from hrmodel.fit import bootstrap, fit, grade_curve_table, jackknife
from hrmodel.models import RunGapModel

LOCAL = Path(__file__).resolve().parent / "local"


@pytest.fixture(scope="module")
def fitted():
    sessions, _ = synth_runs(8, seed=3)
    f = fit(RUN, sessions, fix=TRUE_SLOW)
    f.ensemble = bootstrap(RUN, sessions, f, n=10, seed=0)
    return sessions, f


def test_report_files(fitted, tmp_path):
    sessions, f = fitted
    q = report.quantities(RUN, f)
    header = dict(title="t", facts={"Sessions": "8"})
    report.write_markdown(tmp_path / "x.md", RUN, f, q, header, cv_rmse=1.23)
    report.write_draws(tmp_path / "x_draws.csv", q)
    report.write_sessions(tmp_path / "x_sessions.csv", f)
    table = grade_curve_table(RUN, f.ensemble, sessions, min_minutes=1.0)
    report.write_gapcurve(tmp_path / "x_gapcurve.dat", table, {"surface": "road"})

    md = (tmp_path / "x.md").read_text()
    for name in [*RUN.names, "slow_gain", "h_typ", "HR_10", "f_dn10"]:
        assert f"| {name} |" in md
    assert "| d | 0.02 | held |" in md  # fixed parameters are marked, not given a spread
    assert "1.23 bpm" in md

    with open(tmp_path / "x_draws.csv") as fh:
        rows = list(csv.reader(fh))
    free = [n for n in RUN.names if n in f.free]
    assert rows[0][: len(free)] == free and "d" not in rows[0]
    assert len(rows) == 1 + 10

    with open(tmp_path / "x_sessions.csv") as fh:
        assert len(list(csv.reader(fh))) == 1 + len(sessions)

    lines = (tmp_path / "x_gapcurve.dat").read_text().splitlines()
    assert lines[0] == "# gapcurve 1"
    assert json.loads(lines[1][len("# meta: ") :]) == {"surface": "road"}
    data = np.loadtxt(tmp_path / "x_gapcurve.dat", ndmin=2)
    assert np.all(np.diff(data[:, 0]) > 0)
    assert np.allclose(data[:, 1], RUN.grade_factor(f.theta, data[:, 0]))
    assert data.shape[1] == 4 + 10  # grade, f, f_sd, minutes, then one column per draw


def test_joint_report(tmp_path):
    sessions, _, groups = synth_joint(4, 4, seed=5)
    f = fit(JOINT, sessions, fix=TRUE_SLOW)
    f.ensemble = bootstrap(JOINT, sessions, f, n=10, seed=0, groups=groups)
    q = report.quantities(JOINT, f)
    by = f.ensemble.h_typ_by_hat
    assert q["trail_offset"][0] == pytest.approx(by["trail"] - by["road"])
    assert np.allclose(q["trail_offset"][1], f.ensemble.h_typ_by["trail"] - f.ensemble.h_typ_by["road"])
    assert q["HR_10"][0] == pytest.approx(JOINT.derived(f.theta, by["road"])["HR_10"])
    assert q["f_up5_trail"][0] == pytest.approx(JOINT.grade_factor(f.theta, 5.0, "trail"))
    report.write_markdown(tmp_path / "j.md", JOINT, f, q, dict(title="t", facts={}))
    md = (tmp_path / "j.md").read_text()
    assert "| a_t |" in md and "trail grade curve, linear term" in md and "road grade curve, uphill" in md
    assert "| trail_offset |" in md and "| HR_10_trail |" in md and "(trail curve, trail baseline)" in md


def test_joint_report_with_trail_scale(tmp_path):
    """s_t is reported with its meaning, and trail's steady-state HR includes it."""
    sessions, _, groups = synth_scaled(4, 4, 5, 1.1)
    f = fit(JOINT_S, sessions, fix=TRUE_SLOW)
    f.ensemble = jackknife(f, groups=groups)
    q = report.quantities(JOINT_S, f)
    h = f.ensemble.h_typ_by_hat["trail"]
    assert q["HR_10_trail"][0] == pytest.approx(JOINT_S.derived(f.theta, h, "trail")["HR_10"])
    assert q["HR_10_trail"][0] != pytest.approx(JOINT.derived(f.theta[:-1], h, "trail")["HR_10"])
    report.write_markdown(tmp_path / "j.md", JOINT_S, f, q, dict(title="t", facts={}))
    md = (tmp_path / "j.md").read_text()
    assert "| s_t |" in md and "Road-equivalent effort of trail running is s_t x" in md


def test_tau_hr_report(tmp_path, fitted):
    """With tau_hr, the report gives beta_tau's meaning and tau's as the value at 145 bpm; without, neither."""
    model = RunGapModel(tau_hr=True)
    ss, _ = synth_tau_hr("run", 4, 7, 0.3)
    f = fit(model, ss, fix=TRUE_SLOW)
    f.ensemble = jackknife(f)
    report.write_markdown(tmp_path / "t.md", model, f, report.quantities(model, f), dict(title="t", facts={}))
    md = (tmp_path / "t.md").read_text()
    assert "| beta_tau |" in md and "tau(HR) = tau exp(beta_tau (HR - 145) / 10)" in md
    assert "fast response at HR 145 bpm" in md
    _, plain = fitted
    report.write_markdown(tmp_path / "p.md", RUN, plain, report.quantities(RUN, plain), dict(title="t", facts={}))
    assert "145" not in (tmp_path / "p.md").read_text()


def test_tau_hr_flag():
    assert parse(["run", "--data", "x", "--tau-hr"]).tau_hr and parse(["ride", "--data", "x", "--tau-hr"]).tau_hr
    assert not parse(["ride", "--data", "x"]).tau_hr


def test_trail_scale_needs_joint(tmp_path):
    with pytest.raises(SystemExit, match="--surface joint"):
        main(["run", "--data", str(tmp_path), "--trail-scale", "--out", str(tmp_path / "x")])


def test_window_options_are_exclusive():
    with pytest.raises(SystemExit):
        parse(["run", "--data", "x", "--window", "30", "--exp", "10"])


def test_too_few_sessions_exits(tmp_path):
    with pytest.raises(SystemExit, match="usable run"):
        main(["run", "--data", str(tmp_path), "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "x")])


@pytest.mark.local
@pytest.mark.parametrize("kind, tau_hr", [("run", False), ("ride", False), ("ride", True)])
def test_cli_end_to_end(kind, tau_hr, tmp_path):
    data = LOCAL / "model_fit"
    if not data.exists():
        pytest.skip("model_fit/ not present; see tests/tools/make_model_goldens.py")
    out = tmp_path / "out" / kind
    main([kind, "--data", str(data), "--until", "2026-12-01", "--boot", "5", "--workers", "1", "--no-cv",
          "--cache", str(tmp_path / "cache"), "--out", str(out)] + ["--tau-hr"] * tau_hr)  # fmt: skip
    md = Path(f"{out}.md").read_text()
    assert "| k |" in md and "| h_typ |" in md
    assert ("| beta_tau |" in md) == tau_hr and ("| tau_dn |" in md) == (kind == "ride" and not tau_hr)
    assert Path(f"{out}_draws.csv").exists() and Path(f"{out}_sessions.csv").exists()
    assert Path(f"{out}_gapcurve.dat").exists() == (kind == "run")


@pytest.mark.local
@pytest.mark.parametrize("scale", [False, True])
def test_cli_joint_on_road_runs(tmp_path, scale):
    """The private runs are all road: the trail curve (and s_t) is held and only the road curve is written."""
    data = LOCAL / "model_fit"
    if not data.exists():
        pytest.skip("model_fit/ not present; see tests/tools/make_model_goldens.py")
    out = tmp_path / "joint"
    main(["run", "--surface", "joint", "--data", str(data), "--until", "2026-12-01", "--boot", "5", "--workers", "1",
          "--cache", str(tmp_path / "cache"), "--out", str(out)] + ["--trail-scale"] * scale)  # fmt: skip
    md = Path(f"{out}.md").read_text()
    assert "| a_t | 3 | held |" in md and "| HR_10 |" in md and "Held-out HR error by surface: road" in md
    assert ("| s_t | 1 | held |" in md) == scale
    assert Path(f"{out}_road_gapcurve.dat").exists() and not Path(f"{out}_trail_gapcurve.dat").exists()
