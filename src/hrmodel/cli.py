"""hrmodel run|ride: fit a heart-rate model to a folder of FIT files and report bootstrapped parameters.

    hrmodel run  --data runs  [--surface road|trail|both] [--window 91 | --exp 30] [--until 2026-12-01]
    hrmodel ride --data rides [--window 120 | --exp 30] [--cad-form linear|quad|cubic|none] [--threshold]
                 [--no-slow-fall]

Add --garmin to download new activities into --data first. Writes <out>.md (parameter table), <out>_draws.csv
(one row per bootstrap draw), <out>_sessions.csv (weight and baseline per session) and, for runs,
<out>_gapcurve.dat (the personal grade curve; vertmaxxer and the pacing planner read it).
"""

import argparse
import os
import sys
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import report
from .fit import EXP_CUT, bootstrap, cross_validate, fit, grade_curve_table, kernel_weights, scored
from .models import RidePowerModel, RunGapModel
from .sessions import GRADE_HALF_M, ROAD, RUN_ALL, SPEED_HALF_S, SPEEDS, load_ride, load_run, select, summarize

SURFACES = {"road": ROAD, "trail": tuple(s for s in RUN_ALL if s not in ROAD), "both": RUN_ALL}
DEFAULT_WINDOW = {"run": 91.0, "ride": 120.0}
MIN_SESSIONS = 5
CACHE = Path("~/.cache/hrmodel/decode").expanduser()  # keyed by file name, size and mtime


def _date(text):
    d = datetime.fromisoformat(text)
    return d if d.tzinfo else d.replace(tzinfo=UTC)


def parse(argv=None):
    ap = argparse.ArgumentParser(prog="hrmodel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    for kind in ("run", "ride"):
        p = sub.add_parser(kind, help=f"fit the {kind} model")
        p.add_argument("--data", required=True, help="folder of .fit files (searched recursively)")
        p.add_argument("--garmin", action="store_true", help="first download new activities in the window into --data")
        p.add_argument("--key-file", help="Garmin Personal API key file (default: GARMIN_PERSONAL_API_KEY, then the library's file)")
        p.add_argument("--until", type=_date, help="end of the window, YYYY-MM-DD[THH:MM] UTC (default now)")
        win = p.add_mutually_exclusive_group()
        win.add_argument("--window", type=float, metavar="DAYS", help=f"equal weights over the DAYS before --until (default {DEFAULT_WINDOW[kind]:.0f})")
        win.add_argument("--exp", type=float, metavar="TAU_DAYS", help=f"weights exp(-age / TAU_DAYS), sessions up to {EXP_CUT:.0f} TAU_DAYS old")
        p.add_argument("--exclude", nargs="+", default=[], metavar="ID", help="activity IDs to leave out")
        p.add_argument("--boot", type=int, default=200, help="bootstrap resamples of sessions (default 200)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="processes for the bootstrap")
        p.add_argument("--robust", action="store_true", help="soft-L1 loss (4 bpm scale), for wrist HR with glitches")
        p.add_argument("--no-slow", action="store_true", help="switch off the slow stage")
        p.add_argument("--no-cv", action="store_true", help="skip the held-out error estimate")
        p.add_argument("--cache", default=str(CACHE), help=f"decoded-FIT cache (default {CACHE})")
        p.add_argument("--out", help="output prefix (default hrmodel_<kind>[_<surface>]_<until date>)")
        if kind == "run":
            p.add_argument("--surface", choices=SURFACES, default="road", help="road, trail (trail and ultra) or both")
            p.add_argument("--grade-half-m", type=float, default=GRADE_HALF_M, metavar="M",
                           help=f"grade is the altitude slope over +-M meters (default {GRADE_HALF_M:g})")
            p.add_argument("--speed", choices=SPEEDS, default="distance",
                           help=f"distance (default): distance over +-{SPEED_HALF_S:g} s; watch: the recorded speed, which lags grade")
        else:
            p.add_argument("--cad-form", choices=["linear", "quad", "cubic", "none"], default="linear")
            p.add_argument("--threshold", action="store_true", help="fit p_d, the power below which the slow stage doesn't build")
            p.add_argument("--no-slow-fall", action="store_true",
                           help="one fast time constant tau for falling HR as for rising, instead of fitting tau_dn")
    return ap.parse_args(argv)


def _select(args, until, since):
    cache = Path(args.cache)
    paths = sorted(Path(args.data).rglob("*.fit"))
    sums = []
    for p in paths:
        try:
            sums.append(summarize(p, cache))
        except Exception as e:  # a corrupt or non-activity FIT file shouldn't stop the fit
            print(f"skipping {p.name}: {e}", file=sys.stderr)
    if args.kind == "run":
        return select(sums, since=since, until=until, sports=("running",), sub_sports=SURFACES[args.surface],
                      need_hr=True, need_altitude=True, exclude=set(args.exclude))
    return select(sums, since=since, until=until, sports=("cycling",), need_hr=True, exclude=set(args.exclude))


def main(argv=None):
    args = parse(argv)
    until = args.until or datetime.now(UTC)
    if args.exp:
        kernel, bw, span = "exp", args.exp, EXP_CUT * args.exp
    else:
        kernel, bw = "boxcar", args.window or DEFAULT_WINDOW[args.kind]
        span = bw
    since = until - timedelta(days=span)

    if args.garmin:
        from .garmin import download

        n = download(args.kind, args.data, since.date(), key_file=args.key_file)
        print(f"downloaded {n} new {args.kind}(s) into {args.data}")

    chosen = _select(args, until, since)
    if args.kind == "run":
        sessions = [load_run(s.path, Path(args.cache), args.grade_half_m, args.speed) for s in chosen]
    else:
        sessions = [load_ride(s.path, Path(args.cache)) for s in chosen]
    w = kernel_weights([s.start for s in sessions], until, kernel, bw)
    keep = w > 0
    sessions, w = [s for s, k in zip(sessions, keep) if k], w[keep]
    if len(sessions) < MIN_SESSIONS:
        sys.exit(f"only {len(sessions)} usable {args.kind}s in the window; need at least {MIN_SESSIONS}")

    model = RunGapModel() if args.kind == "run" else RidePowerModel(
        cad_form=None if args.cad_form == "none" else args.cad_form, threshold=args.threshold,
        slow_fall=not args.no_slow_fall)
    fix = {"d": 0.0, "p_d": model.params[3].x0, "tau_w": model.params[4].x0} if args.no_slow else None
    loss = dict(robust=args.robust)
    surface = f"_{args.surface}" if args.kind == "run" else ""
    out = args.out or f"hrmodel_{args.kind}{surface}_{until:%Y-%m-%d}"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    span_txt = f"{sessions[0].start:%Y-%m-%d} to {sessions[-1].start:%Y-%m-%d}"
    print(f"fitting {len(sessions)} {args.kind}s from {span_txt}", flush=True)

    f = fit(model, sessions, w, fix=fix, **loss)
    print(f"bootstrap: {args.boot} resamples on {args.workers} worker(s)", flush=True)
    f.ensemble = bootstrap(model, sessions, f, n=args.boot, seed=args.seed, workers=args.workers)
    cv = None
    if not args.no_cv:
        print("cross-validation", flush=True)
        _, preds = cross_validate(model, sessions, w, fix=fix, **loss)
        err2 = np.array([np.mean(scored(s, p) ** 2) for s, p in zip(sessions, preds)])
        cv = float(np.sqrt(np.sum(w * err2) / np.sum(w)))

    q = report.quantities(model, f)
    window = f"exponential, tau = {bw:g} days" if kernel == "exp" else f"equal weights over {bw:g} days"
    what = f"running ({args.surface})" if args.kind == "run" else "cycling"
    header = dict(
        title=f"hrmodel {version('hrmodel')}: {what}, fit up to {until:%Y-%m-%d %H:%M} UTC",
        facts={
            "Sessions": f"{len(sessions)} {args.kind}s, {span_txt}",
            "Weighting": f"{window}; effective number of sessions {f.ess:.1f}",
            "Loss": "soft-L1, 4 bpm scale" if args.robust else "least squares",
            **({"Grade": f"altitude slope over +-{args.grade_half_m:g} m", "Speed": args.speed} if args.kind == "run" else {}),
            "Slow stage": "off" if args.no_slow else "on",
            "Uncertainty": f"{args.boot} bootstrap resamples of sessions (seed {args.seed})",
        },
    )
    report.write_markdown(f"{out}.md", model, f, q, header, cv)
    report.write_draws(f"{out}_draws.csv", q)
    report.write_sessions(f"{out}_sessions.csv", f)
    files = [f"{out}.md", f"{out}_draws.csv", f"{out}_sessions.csv"]
    if args.kind == "run":
        table = grade_curve_table(model, f.ensemble, sessions, w)
        meta = dict(name=Path(out).name, source=f"hrmodel {version('hrmodel')}", surface=args.surface,
                    until=until.isoformat(), weighting=window, grade_half_m=args.grade_half_m, speed=args.speed,
                    n_sessions=len(sessions), ess=round(f.ess, 2), a=f.theta[5], b=f.theta[6], c=f.theta[7])
        report.write_gapcurve(f"{out}_gapcurve.dat", table, meta)
        files.append(f"{out}_gapcurve.dat")
    print(Path(f"{out}.md").read_text())
    print("wrote " + ", ".join(files))


if __name__ == "__main__":
    main()
