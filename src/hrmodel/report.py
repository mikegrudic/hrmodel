"""Output files: a markdown summary, bootstrap draws, per-session baselines, and the grade curve."""

import csv
import json
from pathlib import Path

import numpy as np

from .models import CAD_REF

MEANING = {
    "run_gap": {
        "k": "bpm per m/s of grade-adjusted speed; fast response",
        "tau": "s; time constant of the fast response",
        "d": "bpm per (m/s s); slow-stage gain",
        "p_d": "m/s; grade-adjusted speed above which the slow stage builds",
        "tau_w": "s; time constant of the slow stage",
        "a": "grade curve, linear term",
        "b": "grade curve, uphill curvature",
        "c": "grade curve, downhill curvature",
    },
    "ride_power": {
        "k": "bpm per 100 W; fast response",
        "tau": "s; time constant of the fast response while HR rises (both ways without slow_fall)",
        "d": "bpm per (100 W s); slow-stage gain",
        "p_d": "100 W; power above which the slow stage builds",
        "tau_w": "s; time constant of the slow stage",
        "c_cad": f"W per rpm above {CAD_REF:.0f} rpm; cost of pedaling faster",
        "c_cad2": "W per rpm^2; curvature of the cadence cost",
        "tau_dn": "s; time constant of the fast response while HR falls (unused without slow_fall)",
    },
}
DERIVED = {
    "slow_gain": "d * tau_w: steady-state HR added by the slow stage per unit of effort above p_d",
    "h_typ": "bpm; typical (weighted median) per-session baseline",
    "HR_10": "bpm; steady-state HR at 10:00/mi grade-adjusted pace",
    "HR_8": "bpm; steady-state HR at 8:00/mi grade-adjusted pace",
    "rise": "bpm; difference between the two steady states above",
    "fast": "fraction of that rise from the fast response",
    "f_up5": "grade factor at +5 %",
    "f_dn5": "grade factor at -5 %",
    "f_up10": "grade factor at +10 %",
    "f_dn10": "grade factor at -10 %",
    "h_typ_road": "bpm; typical baseline of the road sessions",
    "h_typ_trail": "bpm; typical baseline of the trail sessions",
    "trail_offset": "bpm; h_typ_trail - h_typ_road",
    "HR_150": f"bpm; steady-state HR at 150 W, {CAD_REF:.0f} rpm",
    "HR_200": f"bpm; steady-state HR at 200 W, {CAD_REF:.0f} rpm",
    "HR_250": f"bpm; steady-state HR at 250 W, {CAD_REF:.0f} rpm",
}
# in place of the model's own, under the option tau_hr
TAU_HR = {
    "tau": "s; time constant of the fast response at HR 145 bpm, rising and falling",
    "beta_tau": "per 10 bpm; HR dependence of the fast time constant, tau(HR) = tau exp(beta_tau (HR - 145) / 10)",
}
# the grade factor as the summary states it, and b and c under quad_linear
GRADE_FORM_TEXT = {
    "quad": "quadratic, f = 1 + a x + (b uphill, c downhill) x^2 with x = grade / 100",
    "quad_linear": "quadratic inside +-25 % grade, its tangent line beyond: f = 1 + a x + (b uphill, c downhill) q(x), "
    "q = x^2 for |x| < 0.25, 0.5 |x| - 0.0625 beyond",
}
STEEP = {
    "b": "grade curve, uphill curvature up to +25 %; beyond, f is straight with slope a + 0.5 b",
    "c": "grade curve, downhill curvature down to -25 %; beyond, f is straight, rising by 0.5 c - a per unit of descent",
}
MEANING["run_gap_surfaces"] = {
    **MEANING["run_gap"],
    **{k: MEANING["run_gap"][k].replace("grade curve", "road grade curve") for k in ("a", "b", "c")},
    **{f"{k}_t": MEANING["run_gap"][k].replace("grade curve", "trail grade curve") for k in ("a", "b", "c")},
    "s_t": "x road; trail effort at flat, P = s_t v f_t(g) on trail (1: as road). Road-equivalent effort of trail "
    "running is s_t x its trail GAP effort; s_t is the multiplicative part of trail's difference, trail_offset the "
    "additive part",
}


def meaning(name):
    """A derived quantity's meaning; a joint fit's trail quantities are the road ones on the trail curve and
    baseline."""
    if name.endswith("_trail") and name not in DERIVED:
        return DERIVED.get(name[: -len("_trail")], "") + " (trail curve, trail baseline)"
    return DERIVED.get(name, "")


def quantities(model, fit):
    """Name -> (estimate, draws) for every parameter and derived quantity; draws is None for held parameters.
    A joint road + trail fit whose ensemble has both surfaces' typical baselines reports the derived quantities
    per surface (model.surface_derived) instead of at the overall typical baseline."""
    ens = fit.ensemble
    out = {}
    for j, name in enumerate(fit.names):
        out[name] = (float(fit.theta[j]), ens.draws[:, j] if name in fit.free else None)
    i = {n: j for j, n in enumerate(fit.names)}
    out["slow_gain"] = (
        float(fit.theta[i["d"]] * fit.theta[i["tau_w"]]),
        ens.draws[:, i["d"]] * ens.draws[:, i["tau_w"]],
    )
    out["h_typ"] = (fit.h_typ, ens.h_typ)
    by = ens.h_typ_by or {}
    if hasattr(model, "surface_derived") and {"road", "trail"} <= set(by):
        hat = ens.h_typ_by_hat
        out["h_typ_road"] = (hat["road"], by["road"])
        out["h_typ_trail"] = (hat["trail"], by["trail"])
        rows = [model.surface_derived(th, r, t) for th, r, t in zip(ens.draws, by["road"], by["trail"])]
        for k, v in model.surface_derived(fit.theta, hat["road"], hat["trail"]).items():
            out[k] = (float(v), np.array([r[k] for r in rows]))
        return out
    der = ens.derived(model)
    for k, v in fit.derived.items():
        out[k] = (float(v), der[k])
    return out


def _g(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.4g}"


def write_markdown(path, model, fit, q, header, cv_rmse=None):
    lines = [f"# {header['title']}", ""]
    lines += [f"- {k}: {v}" for k, v in header["facts"].items()]
    if cv_rmse is not None:
        lines.append(f"- Held-out HR error (3-fold cross-validation over sessions): {cv_rmse:.2f} bpm RMS")
    lines += ["", "Estimates are the fit to all sessions; spread is over the bootstrap draws.", ""]

    def table(names, meanings):
        rows = ["| Quantity | Estimate | SD | 16th-84th pct | Meaning |", "|---|---|---|---|---|"]
        for n in names:
            est, draws = q[n]
            if draws is None:
                rows.append(f"| {n} | {_g(est)} | held | | {meanings(n)} |")
            else:
                lo, hi = np.percentile(draws, [16, 84])
                rows.append(f"| {n} | {_g(est)} | {_g(np.std(draws))} | {_g(lo)} to {_g(hi)} | {meanings(n)} |")
        return rows

    means = {**MEANING.get(model.name, {}), **(TAU_HR if getattr(model, "tau_hr", False) else {})}
    if getattr(model, "grade_form", "quad") != "quad":
        means.update(STEEP)
        if model.name == "run_gap_surfaces":
            means.update({f"{k}_t": v.replace("grade curve", "trail grade curve") for k, v in STEEP.items()})
            means.update({k: v.replace("grade curve", "road grade curve") for k, v in STEEP.items()})
    lines += ["## Parameters", ""] + table(fit.names, lambda n: means.get(n, "")) + [""]
    lines += ["## Derived quantities (less correlated)", ""]
    lines += table([n for n in q if n not in fit.names], meaning) + [""]
    Path(path).write_text("\n".join(lines))


def write_draws(path, q):
    names = [n for n, (_, d) in q.items() if d is not None]
    cols = np.column_stack([q[n][1] for n in names])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(names)
        w.writerows([[f"{x:.8g}" for x in row] for row in cols])


def write_sessions(path, fit):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "start_utc", "weight", "baseline_bpm", "fit_rms_bpm"])
        for i, d, wt, h, r in zip(fit.session_ids, fit.dates, fit.w, fit.h, fit.rms):
            w.writerow([i, d.isoformat() if d else "", f"{wt:.6g}", f"{float(np.mean(h)):.2f}", f"{r:.2f}"])


def write_gapcurve(path, table, meta):
    """The "gapcurve 1" format shared with the pacing app; vertmaxxer reads the first two columns."""
    g = table["grade_pct"]
    cols = [g, table["f"], table["f_sd"], table["minutes"], *table["draws"]]
    names = ["grade_pct", "f", "f_sd", "minutes"] + [f"s{k:03d}" for k in range(len(table["draws"]))]
    head = ["# gapcurve 1", "# meta: " + json.dumps(meta), "# columns: " + " ".join(names)]
    rows = [" ".join(repr(float(c[i])) for c in cols) for i in range(len(g))]
    Path(path).write_text("\n".join(head + rows) + "\n")
