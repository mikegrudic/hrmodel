# hrmodel

Personal heart-rate models, fit to your own activities (FIT files):

- **run**: HR from grade-adjusted speed. The fit yields a personal grade-adjustment (GAP) curve.
- **ride**: HR from power, plus the extra cost of pedaling faster.

A fit also gives a baseline HR for each session, uncertainties from a bootstrap over sessions, and a
held-out error from cross-validation.

[Model](#model) · [Evidence for the options](#evidence-for-the-options) · [Install](#install) ·
[Use](#use) · [Output](#output) · [Python](#python) · [Tests](#tests)

## Model

A session is one activity: records $i = 0, \dots, n-1$ at times $t_i$ (s), each with the model's inputs
and, usually, a measured heart rate $\mathrm{HR^{obs}}$. All models share one dynamics and differ in the
effort $P$ that drives it.

| Model | CLI | Inputs | Effort $P$ |
|---|---|---|---|
| `run_gap` | `hrmodel run` | speed, grade | grade-adjusted speed, m/s |
| `run_gap_surfaces` | `hrmodel run --surface joint` | speed, grade, surface | the same, with a grade curve per surface |
| `ride_power` | `hrmodel ride` | power, cadence | power plus a cadence term, in units of 100 W |

### Dynamics

Modeled HR relaxes toward an equilibrium set by the effort and by a slow stage $W$:

$$
\frac{d}{dt} \mathrm{HR} = \frac{\mathrm{HR_{eq}} - \mathrm{HR}}{\tau_\mathrm{eff}}
$$

$$
\mathrm{HR_{eq}} = h + k P + d \cdot W
$$

$$
\frac{d}{dt} W = \max(0, P - p_d) - \frac{W}{\tau_w}
$$

| Symbol | Meaning |
|---|---|
| $\mathrm{HR}$ | modeled heart rate, bpm |
| $\mathrm{HR_{eq}}$ | equilibrium HR at the current effort and slow-stage level, bpm |
| $P$ | effort: grade-adjusted speed in m/s (runs), or power plus a cadence term in units of 100 W (rides) |
| $W$ | slow stage, in effort × s. It integrates the effort above $p_d$ and leaks with time constant $\tau_w$, so HR creeps up through a sustained effort and lingers after it |
| $h$ | baseline, bpm: HR at zero effort with the slow stage empty. One per session, fitted |
| $k$ | gain of the fast response, bpm per unit of effort |
| $d$ | gain of the slow stage, bpm per unit of $W$ (a parameter, not a differential) |
| $p_d$ | effort above which the slow stage builds |
| $\tau_w$ | time constant of the slow stage, s |
| $\tau_\mathrm{eff}$ | fast time constant, s (below) |

By default $p_d$ is held at 0 (the CLI without `--threshold`), and the slow stage is a plain leaky integral
of the effort:

$$
\frac{d}{dt} W = P - \frac{W}{\tau_w}
$$

The $\max$ then has nothing to do: a run's effort is never negative, and a ride's only for moments of slow
pedaling at almost no power, where the cadence term takes $P$ below zero and the clip still applies. With
one fast time constant, HR is then linear in the effort: $P$ passed through two exponential filters. The
$\max$ matters when the threshold is fitted, where it keeps effort below $p_d$ from draining the slow stage.

Under a constant effort, $W$ settles at $\tau_w \max(0, P - p_d)$ and HR at

$$
\mathrm{HR_{ss}}(P) = h + k P + d \tau_w \max(0, P - p_d)
$$

The fast time constant comes in three variants:

| Variant | $\tau_\mathrm{eff}$ | Used by |
|---|---|---|
| One time constant | $\tau$ | runs; rides with `--no-slow-fall` |
| Slow fall | $\tau$ while $\mathrm{HR} \le \mathrm{HR_{eq}}$, $\tau_\mathrm{dn}$ while $\mathrm{HR} \gt \mathrm{HR_{eq}}$ | rides (default) |
| HR-dependent | $\tau \exp\left(\beta_\tau (\mathrm{HR} - 145) / 10\right)$ with HR in bpm, rising and falling alike | `--tau-hr`; on rides it replaces $\tau_\mathrm{dn}$ |

With `--tau-hr`, $\tau$ is the time constant at 145 bpm and $\beta_\tau$ its change per 10 bpm on a log
scale.

### Effort: runs

$$
P = v f(g)
$$

$v$ is the speed (m/s) and $g$ the grade (%). $f$ is the grade factor, with $f(0) = 1$, so $P$ is the flat
speed that costs the same heart rate. With $x = g / 100$:

$$
f(g) = \max\left(1 + a x + \kappa q(x),\ 0.1\right)
$$

where $\kappa = b$ uphill ($x \ge 0$) and $\kappa = c$ downhill ($x \lt 0$), and `--grade-form` sets $q$:

| `--grade-form` | $q(x)$ |
|---|---|
| `quad` (default) | $x^2$ |
| `quad_linear` | $x^2$ for $\lvert x \rvert \lt K$, and its tangent line $K (2 \lvert x \rvert - K)$ beyond, with $K = 0.25$ |

- $a$ is the slope of $f$ at flat, and $b$ and $c$ are half its curvature uphill and downhill. Value and
  slope are continuous at flat and at the knee $K$.
- Past the knee (±25 % grade), `quad_linear` has $0.5 \lvert x \rvert - 0.0625$ in place of $x^2$: $f$ rises
  by $a + 0.5 b$ per unit of $x$ uphill and by $0.5 c - a$ per unit of descent.
- The floor of 0.1 keeps the factor positive.

Variants:

- **Joint road and trail** (`run_gap_surfaces`, `--surface joint`). Each record is labelled road or trail.
  Road records use $f$ with $(a, b, c)$ and trail records with $(a_t, b_t, c_t)$, both in the same form.
  Everything else is shared. The CLI labels whole runs by sub-sport; in Python the label is per record
  (channel `trail`, 1 on trail and 0 on road).
- **Trail offset** (`trail_delta=True`, Python only). $\mathrm{HR_{eq}}$ gains $\delta_t$ (bpm) on trail
  records. It does not enter $W$. Only runs with records on both surfaces determine it; without one, hold
  it at 0.
- **Fixed curve** (`RunGapModel(curve=fn)`, Python only). $f(g)$ is `fn(g)`, with no $a$, $b$, $c$ and no
  floor, for comparing against a published curve.

### Effort: rides

$$
P = \frac{p + C(\omega)}{100\ \mathrm{W}}
$$

$p$ is the power (W), $\omega$ the cadence (rpm), and $C$ the watts-equivalent of pedaling at $\omega$
rather than at $\omega_0 = 80$ rpm:

| `--cad-form` | $C(\omega)$, W |
|---|---|
| `linear` (default) | $c_\mathrm{cad} (\omega - \omega_0)$ |
| `quad` | $c_\mathrm{cad} (\omega - \omega_0) + c_\mathrm{cad2} (\omega - \omega_0)^2$ |
| `cubic` | $c_\mathrm{cad} \frac{\omega_0}{3} \left( (\omega / \omega_0)^3 - 1 \right)$ |
| `none` | 0 |

In every form $c_\mathrm{cad}$ is the slope at $\omega_0$, and $C = 0$ while coasting ($\omega = 0$). The
cubic form is internal work growing as cadence cubed.

### Inputs from the FIT file

Runs:

- **HR**: `heart_rate`, as recorded.
- **Distance** $D_i$ (m): `distance`, made non-decreasing.
- **Altitude** $z_i$ (m): `enhanced_altitude`, interpolated linearly over records that lack it.
- **Grade** $g_i$ (%): 100 times the least-squares slope of $z$ against $D$ over the records within
  $\pm M$ of $D_i$ in distance, with $M$ = 20 m (`--grade-half-m`). It is 0 where the window holds fewer
  than 3 records or no spread in distance (standing still).
- **Speed** $v_i$ (m/s): by default the centred difference of distance,
  $(D_{i+m} - D_{i-m}) / (t_{i+m} - t_{i-m})$, with $m$ the number of records in 2 s ($m = 2$ at 1 s
  recording; the window is clipped at the ends of the run). Where the window spans a recording gap (it is
  longer than $2m$ record spacings plus 4 s), the watch's `enhanced_speed` stands in. `--speed watch` uses
  `enhanced_speed` throughout (0 where missing); it lags grade by a few seconds.

Rides:

- **Power** $p_i$ (W) and **cadence** $\omega_i$ (rpm): `power` and `cadence`, 0 where missing.
- **HR**: `heart_rate`, without readings below 40 bpm and without stretches where it stays identical for
  more than 90 s (a stuck strap).
- The ride ends at the last record where the mean power over the surrounding 30 records exceeds 50 W.

A record without a measured HR still drives the model; it adds no residual to the fit.

### Time stepping

The model steps from record to record at whatever spacing the file has (mostly 1 s), carrying HR and $W$.
The effort $P_i$ of record $i$ is held over the step $\Delta t_i = t_i - t_{i-1}$ that ends there.

**Start.** At the first record, $W = 0$ and HR is the first measured HR of the session.

**Step** ($\Delta t_i \le 30$ s), in this order:

$$
W \leftarrow W e^{-\Delta t_i / \tau_w} + \max(0, P_i - p_d) \tau_w \left(1 - e^{-\Delta t_i / \tau_w}\right)
$$

$$
\mathrm{HR_{eq}} = h_i + k P_i + d \cdot W
$$

$$
\mathrm{HR} \leftarrow \mathrm{HR} + \left(\mathrm{HR_{eq}} - \mathrm{HR}\right) \left(1 - e^{-\Delta t_i / \tau_\mathrm{eff}}\right)
$$

$\tau_\mathrm{eff}$ is evaluated before HR is updated: at the HR the step starts from and, for the slow
fall, by which side of the new $\mathrm{HR_{eq}}$ that HR is on. The modeled HR of record $i$ is the HR
after the step.

**Pause** ($\Delta t_i \gt 30$ s). No step is taken. The slow stage decays over the pause,
$W \leftarrow W e^{-\Delta t_i / \tau_w}$, and HR restarts from the record's measured HR. If the record has
none, HR is unchanged.

**Baseline.** $h_i$ is the baseline of the session that record $i$ belongs to, plus $\delta_t$ on trail
records with the trail offset. In Python, `split_segments(session, segment_s)` gives each `segment_s`
seconds of a session its own baseline, which absorbs drift over one long event; $h_i$ is then the baseline
of the record's segment.

How exact the step is:

- $W$ is exact for an effort that is constant over the step.
- HR is exact for an equilibrium that is constant over the step, at its value at the end of the step. HR
  then cannot cross its equilibrium within a step, so the side it starts on picks between $\tau$ and
  $\tau_\mathrm{dn}$ exactly.
- With `--tau-hr`, the time constant is frozen at the HR the step starts from. Substeps changed nothing
  that mattered. The code evaluates this variant's exponentials by a Padé form and a series, to a relative
  error below 2e-13; `exp` will do in a reimplementation.

### Parameters

Names are as they appear in the code, the summary and the draws file, in the order of the parameter
vector.

Runs (`run_gap`; `run_gap_surfaces` adds the trail curve):

| Name | Symbol | Units | Start | Bounds | Notes |
|---|---|---|---|---|---|
| `k` | $k$ | bpm per m/s | data | 0 to 100 | |
| `tau` | $\tau$ | s | 45 | 5 to 300 | at 145 bpm with `--tau-hr` |
| `d` | $d$ | bpm per (m/s · s) | data | 0 to 0.5 | |
| `p_d` | $p_d$ | m/s | data | 1 to 6 | held at 0 unless `--threshold` |
| `tau_w` | $\tau_w$ | s | 600 | 60 to 14400 | |
| `a` | $a$ | – | 3 | -50 to 50 | `a`, `b`, `c`: the road curve in a joint fit |
| `b` | $b$ | – | 12 | -200 to 200 | |
| `c` | $c$ | – | 12 | -200 to 200 | |
| `a_t`, `b_t`, `c_t` | $a_t, b_t, c_t$ | – | 3, 12, 12 | as `a`, `b`, `c` | joint fit: the trail curve |
| `delta_t` | $\delta_t$ | bpm | 0 | -30 to 30 | with `trail_delta` (Python) |
| `beta_tau` | $\beta_\tau$ | per 10 bpm | data | -0.5 to 1 | with `--tau-hr`; always last |

Rides (`ride_power`):

| Name | Symbol | Units | Start | Bounds | Notes |
|---|---|---|---|---|---|
| `k` | $k$ | bpm per 100 W | data | 0 to 100 | |
| `tau` | $\tau$ | s | 40 | 5 to 300 | rising HR; both ways with `--no-slow-fall`; at 145 bpm with `--tau-hr` |
| `d` | $d$ | bpm per (100 W · s) | data | 0 to 0.5 | |
| `p_d` | $p_d$ | 100 W | data | 0.5 to 5 | held at 0 unless `--threshold` |
| `tau_w` | $\tau_w$ | s | 600 | 60 to 14400 | |
| `c_cad` | $c_\mathrm{cad}$ | W per rpm | 0 | -10 to 10 | held at 0 with `--cad-form none` |
| `c_cad2` | $c_\mathrm{cad2}$ | W per rpm² | 0 | -1 to 1 | fitted only with `--cad-form quad` |
| `tau_dn` | $\tau_\mathrm{dn}$ | s | 40 | 5 to 600 | falling HR; held and unused with `--no-slow-fall` |
| `beta_tau` | $\beta_\tau$ | per 10 bpm | data | -0.5 to 1 | with `--tau-hr`, in place of `tau_dn` |

Both:

- No start carries a heart rate or a pace of its own. Those marked "data" are computed from the sessions being
  fitted, with a session's spread its 10th-to-90th-percentile range and its effort $P$ taken at the start
  parameters:
  - `k`: the median over sessions of HR spread over effort spread;
  - `d`: that `k` over `tau_w`'s start, so the slow stage starts equal to the fast one at steady state;
  - `p_d`, when fitted: the 5th, 50th and 95th percentiles of the effort above zero (see Multistart);
  - `beta_tau`: 4 over the median HR spread, a 1.5-fold change of $\tau$ across it.
- The baseline `h` is bounded to 40 to 220 bpm. Each one starts where its session's (or segment's) median
  residual is zero at the starting parameters.
- A fit therefore comes out the same for heart rates shifted or rescaled and for speeds or powers rescaled,
  as far as the bounds allow: `k` and `d` rescale, the baselines shift, and the time constants and the grade
  curve stay.
- `--no-slow` holds `d` at 0. `p_d` and `tau_w` then have no effect and are held too, `tau_w` at 600 s.
- In a joint fit, a surface with no runs keeps its curve at the start values.
- A held parameter may sit outside its bounds, as `p_d` = 0 does.

### Fit

The free parameters $\theta$, shared by all sessions, and every session's baseline are fitted together:

$$
\min_{\theta, h}\ \frac{1}{2} \sum_s w_s \sum_{i \in I_s} \rho(r_{s,i})
$$

**Residuals.** $r_{s,i}$ is the modeled minus the measured HR at record $i$ of session $s$. $I_s$ is every
fifth record of the session (records 0, 5, 10, …) that has a measured HR. The opening minutes count.

**Loss.** $\rho(r) = r^2$. With `--robust` it is soft-L1 with a fixed scale $C$ = 4 bpm, which is $r^2$ for
small residuals and grows as $2 C \lvert r \rvert$ for large ones:

$$
\rho(r) = 2 C^2 \left( \sqrt{1 + r^2 / C^2} - 1 \right)
$$

**Weights.** With $A_s$ the age of session $s$ in days, from its start to `--until`:

| Option | $w_s$ | Sessions |
|---|---|---|
| `--window D` | 1 | $0 \lt A_s \le D$ |
| `--exp T` | $e^{-A_s / T}$ | $0 \lt A_s \le 5 T$ |

A weight multiplies its session's whole loss, so an integer weight is that many copies of the session.
Within a session every record counts the same, so long sessions carry more of the fit. The summary gives
the effective number of sessions, $(\sum_s w_s)^2 / \sum_s w_s^2$.

**Solver.** `scipy.optimize.least_squares`: trust-region reflective with the bounds above, `x_scale="jac"`
and default tolerances. Models with `--tau-hr` supply exact derivatives, propagated along the recursion;
the others use finite differences.

**Multistart.** The fit starts from every combination of `tau_w` in (300, 1800, 5400) s and, when `p_d` is
fitted, `p_d` at the 5th, 50th and 95th percentiles of the sessions' effort above zero. The lowest cost wins.

### Reported quantities

The summary reports the parameters and these derived quantities, which are less correlated: $h$, $k$ and $d$
trade off against one another (the baseline is an extrapolation to zero effort), as do $a$, $b$ and $c$.

| Name | Definition |
|---|---|
| `slow_gain` | $d \tau_w$: steady-state HR added by the slow stage per unit of effort above $p_d$ |
| `h_typ` | typical baseline: the weighted median of the baselines, with weights $w_s$ |
| `HR_10`, `HR_8` (runs) | $\mathrm{HR_{ss}}$ at 10:00 and 8:00 per mile of grade-adjusted pace ($P$ = 2.68224 and 3.3528 m/s), at $h$ = `h_typ` |
| `HR_150`, `HR_200`, `HR_250` (rides) | $\mathrm{HR_{ss}}$ at 150, 200 and 250 W and 80 rpm, at $h$ = `h_typ` |
| `rise` | `HR_8 - HR_10` (runs), `HR_250 - HR_200` (rides) |
| `fast` | the fraction of `rise` that comes from the fast response: $k \Delta P$ / `rise`, with $\Delta P$ the step in effort (0.67056 m/s; 0.5 × 100 W) |
| `f_up5`, `f_dn5`, `f_up10`, `f_dn10` (runs) | the grade factor at +5, -5, +10 and -10 % |

A joint fit reports the run quantities for each surface, with that surface's curve and typical baseline
(`h_typ_road`, `h_typ_trail`). Trail's names end in `_trail`, and its HR includes $\delta_t$ when that is
fitted. `trail_offset` is `h_typ_trail - h_typ_road`: baselines stay per session, so trail's typically
higher baseline is reported, not fitted.

### Uncertainty

The seconds within one session are too strongly correlated to count as independent, so sessions are the
unit of resampling.

**Bootstrap** (the CLI). The model is refitted to the sessions resampled with replacement, `--boot` times
(default 200). A session drawn several times appears as that many copies, each with its weight and its own
baseline. A refit starts from the fit's `tau_w` (and `p_d`, when fitted) and from the start values above
for the rest, without multistart.

The summary gives each quantity's standard deviation and 16th–84th percentile range over the draws.
Estimates are the fit to all sessions. Derived quantities are evaluated draw by draw, each with that draw's
typical baseline.

**Jackknife** (Python, `hrmodel.fit.jackknife`). A linearized delete-one-session jackknife from the fit's
Jacobian and residuals at the optimum (as scaled for the loss), with no refits. Of session $s$'s rows,
$A_s$ is the columns of the free parameters that are off their bounds, $B_s$ those of its baselines, and
$r_s$ the residuals. An orthonormal basis $Q_s$ of $B_s$ projects the baselines out:
$\tilde A_s = (I - Q_s Q_s^\top) A_s$ and $\tilde r_s = (I - Q_s Q_s^\top) r_s$. Deleting the session then
moves the parameters by $\delta\theta_s$, and the scatter of these over the $n$ sessions gives the
covariance:

$$
\delta\theta_s = \Big( \sum_{u \ne s} \tilde A_u^\top \tilde A_u \Big)^{-1} \tilde A_s^\top \tilde r_s
$$

$$
\mathrm{Cov}(\theta) = \frac{n-1}{n} \sum_s \left(\delta\theta_s - \overline{\delta\theta}\right) \left(\delta\theta_s - \overline{\delta\theta}\right)^\top
$$

It is returned as Gaussian draws, clipped to the bounds. The typical baseline gets the same treatment,
through the median's influence function.

**Block jackknife** (Python, `hrmodel.fit.block_jackknife`). The same for a fit of one session, where there
is no session to delete: the session is cut into equal blocks of about 5 minutes, and each block with a
measured heart rate is deleted in turn. The baselines are parameters like the others, so $A_b$ is the block's
rows of every free column that is off its bound:

$$
\delta x_b = \Big( \sum_{c \ne b} A_c^\top A_c \Big)^{-1} A_b^\top r_b,
\qquad
\mathrm{Cov}(x) = \frac{B-1}{B} \sum_b \left(\delta x_b - \overline{\delta x}\right) \left(\delta x_b - \overline{\delta x}\right)^\top
$$

Blocks have to be long against the time a session's residuals stay correlated, about a minute in real
runs; shorter blocks make the spread too small. With $B$ blocks the spread is itself uncertain by about
$1 / \sqrt{2 (B - 1)}$. It is for fits that free only what one session determines, such as its gain and
baseline with the time constants and the grade curve held.

### Held-out error

Three-fold cross-validation over sessions, ordered oldest first:

1. Fold $j$ holds out the sessions with index $s \bmod 3 = j$.
2. Everything is refitted on the other sessions, with the same weights, loss, held parameters and
   multistart.
3. For each held-out session only its baseline is fitted, to that session's own HR, with $\theta$ fixed. The
   error therefore measures how well the model predicts the shape of a new session's HR, not its level.
4. The errors $e_{s,i}$ are modeled minus measured HR at every record with a measured HR later than 120 s
   into the session; the first measured HR sets the start.
5. The summary reports the weighted RMS over sessions below, with $\overline{e_s^2}$ the mean of
   $e_{s,i}^2$ over session $s$. A joint fit also reports it per surface.

$$
\sqrt{ \frac{\sum_s w_s \overline{e_s^2}}{\sum_s w_s} }
$$

The per-session fit error in the sessions file is the RMS of the fit's own errors, scored the same way.

## Evidence for the options

Each default and option below was judged on held-out error: cross-validation by session on the author's
runs and rides. They are one athlete's data, so check an option on your own data (the summary's held-out
error) before relying on it.

### Joint road and trail fit (`--surface joint`)

The joint fit does at least as well as separate road and trail fits, with 5 fewer parameters. On 135 of
the author's runs:

| Held-out error, bpm RMS | Joint fit | Separate fit |
|---|---|---|
| Trail | 5.26 | 5.32 |
| Road | 3.24 | 3.28 |

### Trail offset within a run (`trail_delta`, Python only)

A fitted offset on trail records helps runs that switch surface. With trail runs' stretches labelled from a
map, their road stretches on the road curve (chest-strap runs, 5-fold cross-validation):

- The held-out error of trail runs that switch surface fell by 0.21 bpm per run (95 % from 0.11 to 0.33).
- Road runs were unchanged.
- $\delta_t$ came out at +5.6 bpm.

The CLI labels whole runs, so it does not offer the option.

### Dropped: a trail effort factor

A factor $s_t$ on trail effort, $P = s_t v f_t(g)$, was an option and has been dropped: it measured how
runs were labelled, not trail. In a within-run analysis of the author's runs:

| Labelling | $s_t$ | Reading |
|---|---|---|
| Whole runs labelled trail | about 0.85 (trail cheaper than road) | the road stretches of trail runs were fitted as trail |
| Each stretch labelled from a map | 1.11 | held out, it could not be told apart from the additive trail offset |

### Falling HR on rides (`tau_dn`; `--no-slow-fall` switches it off)

On rides, HR falls more slowly than it rises. On 18 of the author's rides:

- `tau_dn` came out at 84 ± 6 s against 58 ± 6 s for `tau`.
- Held-out error fell from 2.88 to 2.74 bpm (better on 10 of the 18).
- The slow stage stayed as well determined.

Runs keep one `tau`. Their falls are mostly stops, and `tau_dn` gained nothing on road runs and was
unstable on trail runs.

### Slow-stage threshold (`p_d`; `--threshold` fits it)

By default `p_d` = 0, so the slow stage builds from any effort: fitting it did not help held out. Fitted,
it is at least 1 m/s on runs.

Change in held-out error from holding `p_d` at 0 instead of fitting it, on the author's chest-strap runs
(three-fold cross-validation by session, paired session-bootstrap intervals):

| Runs | Road | Trail |
|---|---|---|
| Whole history | -0.10 bpm RMS (-0.19 to -0.02), 66 runs | -0.17 (-0.32 to -0.06), 70 runs |
| 91 days | -0.02, within noise | +0.004, within noise |

- A fitted `p_d` wanders between folds (jackknife sd 0.4 to 0.8 m/s). Over the whole history it runs to 0
  when its bound allows, and a lower bound added nothing reliable.
- With `p_d` = 0, `d` and `tau_w` stay identified and `d` is about three times tighter.
- `d * tau_w` comes out lower (road: 8.3 to 5.6 bpm per m/s). Steady-state HR moves by under 1 bpm at
  10:00/mi GAP and by 1 to 2 bpm at 8:00/mi.
- On rides, held-out error has not supported freeing it either.

### HR-dependent time constant (`--tau-hr`)

HR responds more slowly at higher HR. On four sets of the author's (131 rides; 18 rides over 120 days; 65
road runs; 24 road runs over 91 days):

| Against | Held-out error fell by, bpm RMS |
|---|---|
| The model with `tau_dn` | 0.09 to 0.23 |
| One `tau` | 0.12 to 0.31 |

- It helped on the author's trail runs too, by 0.08 to 0.12 bpm.
- `beta_tau` came out at 0.20 to 0.24 on rides and 0.12 to 0.16 on runs: from 120 to 150 bpm, `tau` about
  doubles on rides and grows 1.5-fold on runs.
- A separate `tau_dn` on top of it came within 25 % of `tau` and gained nothing on all the rides or on the
  runs (0.10 bpm on the 18 rides).
- Other parameters shift: `k` came out 9 to 23 % higher and the typical baseline 4 to 9 bpm lower.
- The dependence is on absolute HR, so this option most needs the check on your own data.

### Steep grades (`--grade-form quad_linear`)

The quadratic overshoots on steep grades:

- It over-predicted heart rate on the author's descents steeper than -35 % (60 s average grade) by 3 to 6
  bpm.
- Extrapolated, it climbs without limit.

`quad_linear` is the same quadratic inside ±25 %, so road runs, which seldom get that steep, fit as before,
and `a`, `b` and `c` keep their meaning. Beyond, $f$ rises at a constant rate instead of ever faster.
Minetti et al. (2002) measured the cost of running to rise about linearly past ±20 %:

| Slope of the straight part, per unit grade, relative to flat running | Uphill | Downhill |
|---|---|---|
| Minetti et al. (2002) | 11.8 | 2.6 |
| Fitted to the author's trail runs | 11 to 12.5 | about 4 |

Change in held-out error against `quad`, on five sets of the author's runs (three-fold cross-validation by
session):

| Runs | Change, bpm RMS |
|---|---|
| Three trail sets | -0.02 to -0.04 (clear on the largest, within noise on the two smaller) |
| Their stretches steeper than ±25 % | -0.07 to -0.24 |
| Two road sets | +0.001 and +0.005, within noise |

Smooth forms with the same slopes on steep grades (log-cosh, hyperbolic, and a generalized hyperbolic with
a sharper knee) did as well or slightly better on trail. They cost road runs 0.003 to 0.008 bpm more, at or
beyond the edge of noise, because they leave the quadratic before 25 %.

Minetti, Moia, Roi, Susta and Ferretti (2002), Energy cost of walking and running at extreme uphill and
downhill slopes, J. Appl. Physiol. 93, 1039.

## Install

    pip install -e .              # or: pip install "hrmodel @ git+<repo url>"
    pip install -e ".[garmin]"    # to download activities from Garmin
    pip install -e ".[test]"      # to run the tests

Python 3.11 or later. Depends on numpy, scipy, numba and fitparse.

## Use

    hrmodel run  --data runs  --surface road            # 91 days before now, equal weights
    hrmodel run  --data runs  --surface both --exp 30   # weights exp(-age / 30 days)
    hrmodel run  --data runs  --surface joint           # road and trail, one grade curve each
    hrmodel ride --data rides --window 120 --until 2026-12-01
    hrmodel run  --data runs  --garmin                  # download new runs in the window first

`--data` is a folder of `.fit` files, searched recursively. A fit needs at least 5 usable sessions in the
window. `hrmodel run --help` and `hrmodel ride --help` list every option.

### Which sessions

Every session needs at least 15 minutes of timer time and an average HR.

| Command | Sessions used |
|---|---|
| `hrmodel run --surface road` (default) | runs with sub-sport generic |
| `hrmodel run --surface trail` | trail and ultra runs |
| `hrmodel run --surface both` | all three, with one grade curve |
| `hrmodel run --surface joint` | all three, with a road curve for generic runs and a trail curve for the others |
| `hrmodel ride` | cycling activities with power |

Runs without altitude are skipped. A ride without power is not: it stops the fit with an error, so keep
such rides out of `--data` or `--exclude` them.

The window and its weights:

| Option | Effect |
|---|---|
| `--until DATE` | End of the window, `YYYY-MM-DD[THH:MM]` UTC (default now) |
| `--window DAYS` | Equal weights over the DAYS before `--until` (default 91 for runs, 120 for rides) |
| `--exp TAU_DAYS` | Weights exp(-age / TAU_DAYS) over sessions up to 5 TAU_DAYS old, instead of `--window` |
| `--exclude ID ...` | Activity IDs to leave out. The ID is the file name up to its first underscore: `12345678901` for `12345678901_ACTIVITY.fit` |

### Garmin download

`--garmin` first downloads the activities since the start of the window that `--data` lacks, as
`<id>_ACTIVITY.fit`. For rides it takes virtual rides only.

It uses the read-only Personal API. Create a key at
https://connect.garmin.com/app/settings/personalApiToken. The key is read from `--key-file`, else from
`GARMIN_PERSONAL_API_KEY`, else from the library's default key file.

### Model options

| Option | Effect |
|---|---|
| `--grade-form quad\|quad_linear` | Grade factor: quadratic (default), or the quadratic inside ±25 % grade and its tangent line beyond (runs) |
| `--grade-half-m M` | Grade is the altitude slope over ±M meters (default 20; runs) |
| `--speed distance\|watch` | Speed from distance over ±2 s (default), or the watch's recorded speed, which lags grade by a few seconds (runs) |
| `--cad-form linear\|quad\|cubic\|none` | Shape of the cadence term (default linear; rides) |
| `--no-slow-fall` | One `tau` for falling HR as for rising, instead of fitting `tau_dn` (rides) |
| `--tau-hr` | The fast time constant depends on HR; on rides in place of `tau_dn` |
| `--threshold` | Fits `p_d`, the effort below which the slow stage doesn't build; otherwise `p_d` = 0 |
| `--no-slow` | Switches off the slow stage |

### Fit options

| Option | Effect |
|---|---|
| `--robust` | Soft-L1 loss with a 4 bpm scale, for wrist HR with glitches |
| `--boot N` | Number of bootstrap resamples (default 200) |
| `--seed N` | Seed of the bootstrap (default 0) |
| `--no-cv` | Skips the held-out error |
| `--workers N` | Processes for the multistart, cross-validation and bootstrap (default half the CPUs); the results do not depend on it |
| `--cache DIR` | Cache of decoded FIT files (default `~/.cache/hrmodel/decode`) |
| `--out PREFIX` | Prefix of the output files |

## Output

`--out PREFIX` sets the file prefix (default `hrmodel_<kind>[_<surface>]_<until date>`).

| File | Contents |
|---|---|
| `PREFIX.md` | The summary, also printed to the terminal |
| `PREFIX_draws.csv` | One row per bootstrap draw, with every free parameter and derived quantity |
| `PREFIX_sessions.csv` | Each session's weight, fitted baseline and fit error |
| `PREFIX_gapcurve.dat` | The grade curve (runs only) |

The summary lists:

- the sessions used, the weighting and its effective number of sessions
- the model options and the loss
- the held-out HR error
- each parameter's estimate, standard deviation and 16th–84th percentile range; a held parameter is marked
  `held`
- the [derived quantities](#reported-quantities), likewise

The grade curve file:

- It covers the grades with enough data: the unbroken range of whole-percent grades around flat, within
  ±30 %, that each have 20 minutes of weighted moving time (faster than 1 m/s) within ±2 %.
- Its header is `# gapcurve 1`, a `# meta:` JSON line and a `# columns:` line.
- Its columns are `grade_pct`, `f`, `f_sd` (the standard deviation over the draws), `minutes` (moving time
  in that 1 % bin), then one column per draw.
- vertmaxxer reads the first two columns, so it can be used as `~/.config/vertmaxxer/road_gap_table.dat`.
- A joint fit writes `PREFIX_road_gapcurve.dat` and `PREFIX_trail_gapcurve.dat` instead, each over its
  surface's runs.

## Python

The engine is importable on its own.

| Module | Contents |
|---|---|
| `hrmodel.sessions` | Loading and cleaning (`load_run`, `load_ride`), selecting (`summarize`, `select`), sessions from arrays (`make_session`), segment baselines (`split_segments`) |
| `hrmodel.models` | `RunGapModel`, `RunGapSurfacesModel`, `RidePowerModel`; the grade factor (`grade_f`); the stepping kernel (`simulate`); the contract for a model of your own (`HRModel`, `check_model`, `load_model`) |
| `hrmodel.fit` | Weighted fits (`fit`, `baselines`, `kernel_weights`), ensembles (`bootstrap`, `jackknife`, `block_jackknife`), `cross_validate`, `rolling` fits over a grid of dates, `grade_curve_table`, and `Fit.save` / `Fit.load` |

    from pathlib import Path

    from hrmodel.fit import bootstrap, cross_validate, fit
    from hrmodel.models import RunGapModel
    from hrmodel.sessions import ROAD, load_run, select, summarize

    summaries = [summarize(p) for p in Path("runs").rglob("*.fit")]
    chosen = select(summaries, sports=("running",), sub_sports=ROAD, need_hr=True, need_altitude=True)
    sessions = [load_run(s.path) for s in chosen]

    model = RunGapModel(grade_form="quad_linear")
    hold = {"p_d": 0.0}  # as the CLI does without --threshold
    f = fit(model, sessions, fix=hold)
    f.ensemble = bootstrap(model, sessions, f, n=200)
    errors, predictions = cross_validate(model, sessions, fix=hold)

    print(dict(zip(f.names, f.theta)), f.h_typ, f.derived)
    print(model.grade_factor(f.theta, [-10, 0, 10]))

Notes:

- **Model options.** Every model takes `tau_hr=True`, which appends `beta_tau` (on rides, in place of
  `tau_dn`). The run models take `grade_form="quad_linear"`. Options are stored with the fit.
- **`p_d`.** The run models fit `p_d` unless it is held with `fix={"p_d": 0.0}`. `RidePowerModel` holds it
  at 0 unless `threshold=True`.
- **Loss.** `fit`, `cross_validate` and `baselines` take `robust`, `f_scale` (the scale $C$) and `stride`
  (5: which records enter the residuals).
- **Joint model.** `RunGapSurfacesModel` reads a session channel `trail`, 1 on trail and 0 on road, per
  record, so a run can switch surface. `absent(sessions)` names the parameters that no data determine, to
  pass as `fix`; cross-validation holds them in a fold that lacks those data. With `groups`, `bootstrap`
  and `jackknife` also give each group's typical baseline.
- **Starts.** `fit` takes `start={name: value}`. Otherwise a free parameter starts at the model's
  `guess(sessions)` for it, computed from the sessions as under Parameters, or at its `Param.x0` in a model
  without one.
- **Processes.** `fit`, `cross_validate` and `bootstrap` take `workers`, which gives the same result as one
  process, or `executor`, a `SessionPool` of the same sessions list that several calls share instead of
  each starting its own processes.

## Tests

    pytest                               # all but the slow test
    pytest -m "not local and not slow"   # synthetic data only
    pytest -m "slow or not slow"         # everything

Tests marked `local` check against the original scripts on private data, and skip without it. The data
are generated by `tests/tools/make_model_goldens.py` into the gitignored `tests/local/`. Never commit
anything from there.

## License

GPL-3.0-only. See `LICENSE`.
