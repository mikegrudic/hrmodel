"""Regression goldens for hrmodel.{sessions,models,fit}, written by the legacy model scripts.

Run from the legacy repo, whose scripts import each other and read data by relative path:

    cd ~/code/myg_training_2025 && ~/code/hrmodel/.venv/bin/python ~/code/hrmodel/tests/tools/make_model_goldens.py

Sessions are frozen by a fixed date, never "now": the last N_SESSIONS road runs of the 91 days before UNTIL,
and the last N_SESSIONS rides of the 120 days before it. Writes into tests/local/ (private data, gitignored):
model_goldens_run.npz, model_goldens_ride.npz, model_run_table.dat, and copies of the FIT files in model_fit/.
"""

import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

LEGACY = Path.cwd()
OUT = Path(__file__).resolve().parents[1] / "local"
UNTIL = datetime(2026, 12, 1)  # naive UTC, as the legacy scripts compare FIT start times
N_SESSIONS = 9
N_BOOT = 3

if not (LEGACY / "running_hr_gap_model.py").exists():
    sys.exit("run this from the myg_training_2025 repo")
sys.path.insert(0, str(LEGACY))
import cycling_hr_power_model as cyc
import running_hr_gap_model as run


def session_arrays(sessions):
    return {f"s{i}_{k}": v for i, s in enumerate(sessions) for k, v in s.items()}


def copy_fit(paths):
    dst = OUT / "model_fit"
    dst.mkdir(parents=True, exist_ok=True)
    for p in paths:
        shutil.copy2(p, dst / Path(p).name)


def runs():
    sel = [(p, d) for p, d in run.road_runs("runs", until=UNTIL) if run.has_altitude(p)]
    use = sel[-N_SESSIONS:]
    paths = [p for p, _ in use]
    rs = [run.load(p) for p in paths]
    print(f"runs: {len(sel)} selected, fitting {len(rs)} from {use[0][1]:%Y-%m-%d}", flush=True)

    run.Model.robust = False
    m = run.Model(rs)
    m.fit()
    x = m.sol.x
    n_shared = len(run.GLOBALS) + 3
    boot = run.bootstrap(rs, x, N_BOOT, seed=0)
    err_p, _ = run.cross_validate(rs, None)
    err_flat, _ = run.cross_validate(rs, lambda gr: np.ones_like(gr))
    table = OUT / "model_run_table.dat"
    a, b, c = x[len(run.GLOBALS) : n_shared]
    run.write_table(str(table), a, b, c, boot, len(rs))
    # write_table prints 4 decimals; these are its first three columns at full precision, computed as it does
    gr = np.arange(run.GRADE_RANGE[0], run.GRADE_RANGE[1] + 1, 1.0)
    sd = np.std([run.quad_f(*abc)(gr) for abc in boot[:, 5:8]], axis=0)
    table_full = np.column_stack([gr, run.quad_f(a, b, c)(gr), sd])

    run.Model.robust = True
    mr = run.Model(rs)
    mr.fit()
    run.Model.robust = False
    print("runs: fits done", flush=True)

    copy_fit(paths)
    np.savez(
        OUT / "model_goldens_run.npz",
        files=np.array([Path(p).name for p in paths]),
        sel_files=np.array([Path(p).name for p, _ in sel]),
        sel_dates=np.array([d.isoformat() for _, d in sel]),
        exclude=np.array(sorted(run.EXCLUDE)),
        until=np.array(UNTIL.isoformat()),
        theta=x[:n_shared],
        h=x[n_shared:],
        cost=m.sol.cost,
        theta_robust=mr.sol.x[:n_shared],
        cost_robust=mr.sol.cost,
        boot=boot,
        cv_err=err_p,
        cv_err_flat=err_flat,
        table=np.loadtxt(table),
        table_full=table_full,
        **session_arrays(rs),
    )


class FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return UNTIL


def rides():
    cyc.datetime = FrozenDatetime  # recent_rides() counts back from now()
    sel = cyc.recent_rides("rides")
    use = sel[-N_SESSIONS:]
    paths = [p for p, _ in use]
    dates = [d for _, d in use]
    rs = [cyc.load(p) for p in paths]
    print(f"rides: {len(sel)} selected, fitting {len(rs)} from {dates[0]:%Y-%m-%d}", flush=True)

    # the script's defaults: linear cadence term, no threshold
    free = [n for n in cyc.GLOBALS if n not in ("c_cad2", "p_d")]
    cyc.Model.cad_form = "linear"
    m = cyc.Model(rs, free)
    m.fit()
    g, h = m.full(m.sol.x)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(N_BOOT):
        mb = cyc.Model([rs[i] for i in rng.choice(len(rs), len(rs))], free)
        mb.fit(starts=[(g["p_d"], g["tau_w"])])
        gb, hb = mb.full(mb.sol.x)
        boot.append([gb[n] for n in cyc.GLOBALS] + [np.median(hb)])
    fit_pred, _ = cyc.cross_validate(rs, dates, free)
    err = np.concatenate([run.scored(rs[i], fit_pred[i]) for i in range(len(rs))])
    print("rides: fits done", flush=True)

    copy_fit(paths)
    np.savez(
        OUT / "model_goldens_ride.npz",
        files=np.array([Path(p).name for p in paths]),
        sel_files=np.array([Path(p).name for p, _ in sel]),
        sel_dates=np.array([d.isoformat() for _, d in sel]),
        until=np.array(UNTIL.isoformat()),
        theta=np.array([g[n] for n in cyc.GLOBALS]),
        h=h,
        cost=m.sol.cost,
        boot=np.array(boot),
        cv_err=err,
        **session_arrays(rs),
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    which = sys.argv[1:] or ["runs", "rides"]
    if "runs" in which:
        runs()
    if "rides" in which:
        rides()
