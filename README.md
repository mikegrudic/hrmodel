# hrmodel

Personal heart-rate models fit to your own activities:

- **run**: HR from grade-adjusted speed, with a personal grade-adjustment curve fit from heart rate.
- **ride**: HR from power, plus the extra cost of pedaling faster.

Both share one set of dynamics:

    dHR/dt = (HR_eq - HR) / tau        (tau_dn instead while HR > HR_eq, rides; tau(HR) with --tau-hr)
    HR_eq  = h + k * P + d * W
    dW/dt  = max(0, P - p_d) - W / tau_w

P is the effort. For runs it is grade-adjusted speed v * f(grade), with
f = 1 + a x + (b uphill, c downhill) x^2 and x = grade / 100. For rides it is
(power + c_cad * (cadence - 80)) / 100 W. h is a baseline fitted to each
session, and W is a slow stage that makes HR creep up through a sustained effort.

A joint fit of road and trail runs (`--surface joint`) shares the dynamics and
gives each surface its own grade curve: (a, b, c) on road and (a_t, b_t, c_t)
on trail. Baselines stay per session, so trail's typically higher baseline is
reported as the trail offset (median trail baseline minus median road
baseline), not fitted. On 135 of the author's runs, with 5 fewer parameters
than separate road and trail fits, its held-out error was 5.26 bpm RMS on trail
(trail-only fit 5.32) and 3.24 on road (road-only fit 3.28).

With `--trail-scale` the joint fit also has s_t, trail's effort at flat
relative to road: trail effort is P = s_t * v * f_t(grade), with f_t still 1 on
the flat. s_t = 1 means trail costs the same as road per unit of
grade-adjusted speed. The road-equivalent effort of trail running is s_t times
its trail GAP effort: s_t is the multiplicative part of trail's difference, the
trail offset the additive part. The grade curves, and so GAP, stay grade-only.
On the author's 135 chest-strap runs it came out at 0.96 (95 % from 0.84 to
1.13), consistent with 1, and held-out error did not improve: +0.00 bpm RMS on
road and +0.02 on trail against the joint fit without it.

On rides, HR falls with its own time constant tau_dn. On 18 rides of the
author's it came out at 84 ± 6 s against 58 ± 6 s for tau, and held-out error
fell from 2.88 to 2.74 bpm (better on 10 of the 18); the slow stage stayed as
well determined. Runs keep one tau: their falls are mostly stops, and tau_dn
gained nothing on road runs and was unstable on trail runs.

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
| `--trail-scale` | Fits s_t, trail's effort at flat relative to road (`--surface joint`) |
| `--cad-form quad\|cubic\|none` | Cadence term shape (rides) |
| `--threshold` | Fits p_d (rides) |
| `--no-slow-fall` | One tau for falling HR as for rising, instead of fitting tau_dn (rides) |
| `--tau-hr` | The fast time constant depends on HR, tau(HR) = tau exp(beta_tau (HR - 145) / 10); on rides in place of tau_dn |
| `--boot N` | Number of bootstrap resamples (default 200) |
| `--workers N` | Processes for the bootstrap |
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
`_trail`), with `h_typ_road`, `h_typ_trail` and `trail_offset`; with `--trail-scale`, trail's steady-state HR
includes s_t. The summary adds the held-out error by surface.

Decoded FIT files are cached in `~/.cache/hrmodel/decode` (`--cache`).

## Python

The engine is importable on its own:
- `hrmodel.sessions`: loading, cleaning and selecting activities.
- `hrmodel.models`: the model contract plus `RunGapModel`, `RunGapSurfacesModel` (joint road + trail; reads a
  session channel `trail`, 1 on trail and 0 on road; `trail_scale=True` adds s_t) and `RidePowerModel`. Each
  takes `tau_hr=True` for tau(HR), which appends beta_tau (and, on rides, drops tau_dn).
- `hrmodel.fit`: weighted fits, bootstrap and jackknife ensembles (with `groups`, each group's typical
  baseline too), cross-validation, rolling fits and grade-curve tables.

## Tests

    pytest                          # synthetic data only
    pytest -m "local or not local"  # also checks against the original scripts, on private data

Tests marked `local` need data generated by `tests/tools/make_model_goldens.py`
into the gitignored `tests/local/`. Never commit anything from there.
