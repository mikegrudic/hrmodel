# hrmodel

Personal heart-rate models fit to your own activities:

- **run**: HR from grade-adjusted speed, with a personal grade-adjustment curve fit from heart rate.
- **ride**: HR from power, plus the extra cost of pedaling faster.

Both share one set of dynamics:

    dHR/dt = (HR_eq - HR) / tau        (tau_dn instead while HR > HR_eq, rides; tau(HR) with --tau-hr)
    HR_eq  = h + k * P + d * W
    dW/dt  = max(0, P - p_d) - W / tau_w

P is the effort. For runs it is grade-adjusted speed v * f(grade), with
f = 1 + a x + (b uphill, c downhill) x^2 and x = grade / 100 (straight past
±25 % with `--grade-form quad_linear`, below). For rides it is
(power + c_cad * (cadence - 80)) / 100 W. h is a baseline fitted to each
session, and W is a slow stage that makes HR creep up through a sustained effort.

A joint fit of road and trail runs (`--surface joint`) shares the dynamics and
gives each surface its own grade curve: (a, b, c) on road and (a_t, b_t, c_t)
on trail. Baselines stay per session, so trail's typically higher baseline is
reported as the trail offset (median trail baseline minus median road
baseline), not fitted. On 135 of the author's runs, with 5 fewer parameters
than separate road and trail fits, its held-out error was 5.26 bpm RMS on trail
(trail-only fit 5.32) and 3.24 on road (road-only fit 3.28).

A trail effort factor s_t (trail effort P = s_t * v * f_t(grade)) was an
option and has been dropped: it measured how runs were labelled, not trail. A
within-run analysis of the author's runs put it at about 0.85 (trail cheaper
than road) with whole runs labelled trail, because the road stretches of trail
runs were fitted as trail, and at 1.11 with each stretch labelled from a map,
where held out it could not be told apart from the additive trail offset.

In Python, `RunGapSurfacesModel(trail_delta=True)` reads the session channel
"trail" per sample, so a run can switch surface, and adds a fitted offset
delta_t (bpm) to HR_eq on trail samples. Only sessions with samples on both
surfaces identify it; `absent()` holds it at 0 without one. With trail runs'
stretches labelled from a map (their road stretches on the road curve), it
lowered the held-out error of trail runs that switch surface by 0.21 bpm per run
(95 % from 0.11 to 0.33; chest-strap runs, 5-fold cross-validation) and left
road runs unchanged; delta_t came out at +5.6 bpm. The CLI labels whole runs, so
it does not offer the option.

On rides, HR falls with its own time constant tau_dn. On 18 rides of the
author's it came out at 84 ± 6 s against 58 ± 6 s for tau, and held-out error
fell from 2.88 to 2.74 bpm (better on 10 of the 18); the slow stage stayed as
well determined. Runs keep one tau: their falls are mostly stops, and tau_dn
gained nothing on road runs and was unstable on trail runs.

The slow stage builds from any effort: p_d is held at 0 unless `--threshold`
fits it (from 1 m/s up on runs). On the author's chest-strap runs, held out
(three-fold cross-validation by session, with paired session-bootstrap
intervals), holding it at 0 instead of fitting it changed the error by -0.10 bpm
RMS (-0.19 to -0.02) on road over the whole history (66 runs) and by -0.17
(-0.32 to -0.06) on trail (70 runs); over 91 days, by -0.02 on road and +0.004
on trail, within noise. A fitted p_d wanders between folds (jackknife sd 0.4 to
0.8 m/s), and over the whole history it runs to 0 when its bound allows; a
lower bound added nothing reliable. With p_d = 0, d and tau_w stay identified
and d is about three times tighter. d * tau_w comes out lower (road 8.3 to 5.6
bpm per m/s), and steady-state HR moves by under 1 bpm at 10:00/mi GAP and 1
to 2 bpm at 8:00/mi. On rides, held-out error has not supported freeing it
either.

With `--tau-hr` the fast time constant depends on heart rate, rising and
falling alike:

    tau(HR) = tau * exp(beta_tau * (HR - 145) / 10)

tau is then its value at 145 bpm, and beta_tau its change per 10 bpm on a log
scale. HR is taken at the start of each step (substeps changed nothing that
mattered). On rides it replaces tau_dn. On four sets of the author's (131
rides; 18 rides over 120 days; 65 road runs; 24 road runs over 91 days),
held-out error fell by 0.09 to 0.23 bpm RMS against the model with tau_dn and
by 0.12 to 0.31 against one tau. beta_tau came out 0.20 to 0.24 on rides and
0.12 to 0.16 on runs: from 120 to 150 bpm, tau about doubles on rides and grows
1.5-fold on runs. A separate tau_dn on top of it came within 25 % of tau and
gained nothing on all the rides or on the runs (0.10 bpm on the 18 rides). k
came out 9 to 23 % higher and the typical baseline 4 to 9 bpm lower. On the author's trail runs it
helped too, by 0.08 to 0.12 bpm. The dependence is on absolute HR, so check it
on your own data (the summary's held-out error) before relying on it.

With `--grade-form quad_linear` the grade factor is the same quadratic inside
±25 % grade and its tangent line beyond:

    f = 1 + a x + (b uphill, c downhill) q(x),
    q(x) = x^2 for |x| < 0.25, 0.5 |x| - 0.0625 beyond

Inside ±25 % it is the quadratic exactly, so road runs, which seldom get that
steep, fit as before; a, b and c keep their meaning (slope and half the
curvature at flat). Past ±25 % f rises at a constant rate, a + 0.5 b per unit
of grade uphill and 0.5 c - a per unit of descent, instead of ever faster. The
quadratic overshoots there: it over-predicted heart rate on the author's
descents steeper than -35 % (60 s average grade) by 3 to 6 bpm, and it climbs
without limit when extrapolated. Minetti et al. (2002) measured the cost of
running rise about linearly past ±20 %, by 11.8 per unit grade uphill and 2.6
downhill relative to flat running; fitted to the author's trail runs, the
straight parts came out at 11 to 12.5 uphill and about 4 downhill.

Held out (three-fold cross-validation by session) on five sets of the author's
runs, it lowered the error on the three trail sets by 0.02 to 0.04 bpm RMS
(clearly on the largest, within noise on the two smaller), by 0.07 to 0.24 bpm
in the stretches steeper than ±25 %, and changed the two road sets by +0.001
and +0.005 bpm, within noise. Smooth forms with the same slopes on steep grades
(log-cosh, hyperbolic, and a generalized hyperbolic with a sharper knee) did as
well or slightly better on trail, but cost road runs 0.003 to 0.008 bpm more,
at or beyond the edge of noise, because they leave the quadratic before 25 %.

Uncertainties come from refitting to sessions resampled with replacement. The
seconds within one session are too strongly correlated to count as independent.

## Install

    pip install -e .              # or: pip install "hrmodel @ git+<repo url>"
    pip install -e ".[garmin]"    # to download activities from Garmin

## Use

    hrmodel run  --data runs  --surface road            # 91 days before now, equal weights
    hrmodel run  --data runs  --surface both --exp 30   # weights exp(-age / 30 days)
    hrmodel run  --data runs  --surface joint           # road and trail, one grade curve each
    hrmodel ride --data rides --window 120 --until 2026-12-01
    hrmodel run  --data runs  --garmin                  # download new runs in the window first

`--data` is a folder of `.fit` files, searched recursively.

**Garmin download** (`--garmin`) uses the read-only Personal API. Create a key at
https://connect.garmin.com/app/settings/personalApiToken. The key is read from
`--key-file`, else from `GARMIN_PERSONAL_API_KEY`, else from the library's
default key file.

**Run selection**:
- `--surface road` uses runs with sub-sport generic.
- `--surface trail` uses trail and ultra runs.
- `--surface both` uses all three, with one grade curve.
- `--surface joint` uses all three, with a road curve for generic runs and a trail curve for the others.

Runs without altitude are skipped.

**Ride selection**: any cycling activity with HR.

**Other options**:

| Option | Effect |
|---|---|
| `--robust` | Soft-L1 loss, for wrist HR with glitches |
| `--grade-half-m M` | Grade is the altitude slope over ±M meters (default 20; runs) |
| `--speed watch` | Speed from the watch's recorded speed, which lags grade by a few seconds, instead of from distance over ±2 s (runs) |
| `--no-slow` | Switches off the slow stage |
| `--cad-form quad\|cubic\|none` | Cadence term shape (rides) |
| `--threshold` | Fits p_d, the effort below which the slow stage doesn't build; otherwise p_d = 0 |
| `--no-slow-fall` | One tau for falling HR as for rising, instead of fitting tau_dn (rides) |
| `--tau-hr` | The fast time constant depends on HR, tau(HR) = tau exp(beta_tau (HR - 145) / 10); on rides in place of tau_dn |
| `--grade-form quad_linear` | The grade factor is the quadratic inside ±25 % and its tangent line beyond (runs) |
| `--boot N` | Number of bootstrap resamples (default 200) |
| `--workers N` | Processes for the multistart, cross-validation and bootstrap |
| `--no-cv` | Skips held-out error |

## Output

`--out PREFIX` sets the file prefix (default `hrmodel_<kind>[_<surface>]_<date>`).

- **`PREFIX.md`** is the summary. It lists:
  - the sessions used, the weighting and its effective number of sessions (`(sum w)^2 / sum w^2`)
  - held-out HR error from 3-fold cross-validation over sessions
  - each parameter's estimate, standard deviation and 16th–84th percentile range
  - the derived quantities, which are less correlated than the raw parameters: steady-state HR at set paces or powers, the grade factor at ±5 and ±10 %, and the typical baseline
- **`PREFIX_draws.csv`** has one row per bootstrap draw and holds every free parameter and derived quantity.
- **`PREFIX_sessions.csv`** has each session's weight, fitted baseline and fit error.
- **`PREFIX_gapcurve.dat`** (runs only) is the grade curve over the grades with enough data. Its columns are:
  - `grade_pct`
  - `f`
  - `f_sd`
  - `minutes`
  - one column per draw

  The header is `# gapcurve 1` followed by a `# meta:` JSON line. vertmaxxer
  reads the first two columns, so it can be used as `~/.config/vertmaxxer/road_gap_table.dat`.
  A joint fit writes **`PREFIX_road_gapcurve.dat`** and **`PREFIX_trail_gapcurve.dat`** instead, each over its
  surface's runs.

A joint fit's derived quantities are given per surface at that surface's typical baseline (trail's end in
`_trail`), with `h_typ_road`, `h_typ_trail` and `trail_offset`. The summary adds the held-out error by
surface.

Decoded FIT files are cached in `~/.cache/hrmodel/decode` (`--cache`).

## Python

The engine is importable on its own:
- `hrmodel.sessions`: loading, cleaning and selecting activities.
- `hrmodel.models`: the model contract plus `RunGapModel`, `RunGapSurfacesModel` (joint road + trail; reads a
  session channel `trail`, 1 on trail and 0 on road) and `RidePowerModel`. Each
  takes `tau_hr=True` for tau(HR), which appends beta_tau (and, on rides, drops tau_dn). The run models take
  `grade_form="quad_linear"`, stored in the fit's model options; `grade_f` evaluates either form.
- `hrmodel.fit`: weighted fits, bootstrap and jackknife ensembles (with `groups`, each group's typical
  baseline too), cross-validation, rolling fits and grade-curve tables. `fit`, `cross_validate` and `bootstrap`
  take `workers`, processes that give the same result as one, or `executor`, a `SessionPool` of the same
  sessions list that several calls share instead of each starting its own processes.

## Tests

    pytest                          # synthetic data only
    pytest -m "local or not local"  # also checks against the original scripts, on private data

Tests marked `local` need data generated by `tests/tools/make_model_goldens.py`
into the gitignored `tests/local/`. Never commit anything from there.
