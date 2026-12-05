"""Activity sessions: FIT loading and cleaning, the decode cache, selection, segments."""

import dataclasses
import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .fit_decode import decode

GAP_S = 30.0  # a timestamp gap longer than this restarts the HR state (smart recording leaves 3-15 s gaps)
GRADE_HALF_M = 20.0  # grade is the altitude-vs-distance slope over +-this distance
SPEED_HALF_S = 2.0  # speed="distance": centred difference of distance over +-this many seconds
SPEEDS = ("watch", "distance")
# Garmin record fields with no fitparse name. heart_rate is whichever HR source the watch used.
STRAP_HR = "unknown_144"  # chest-strap HR, bpm
WRIST_HR = "unknown_136"  # wrist (optical) HR, bpm
BREATHING = "unknown_108"  # breathing rate from the strap, breaths/min x 100
FLAT_HR_S = 90.0  # identical HR for longer than this is a stuck strap
ROAD = ("generic",)
RUN_ALL = ("generic", "trail", "ultra", "67")  # 67: ultra in newer FIT profiles


@dataclass(eq=False)
class Session:
    """One activity, cleaned. Arrays are per record; t is seconds from the first record.

    dt is the step from the previous record (0 at a reset), gap the length of the pause before a reset
    (0 elsewhere). channels holds the model inputs: v, g (m/s, grade %) for runs; w, cad (W, rpm) for rides.
    seg numbers the segments that get their own baseline (all zeros unless split). For runs loaded from FIT
    files, grade_half_m is the half-width (m) of the window g was computed over and speed the source of v.
    """

    id: str
    start: datetime | None
    sport: str | None
    sub_sport: str | None
    t: np.ndarray
    dt: np.ndarray
    gap: np.ndarray
    reset: np.ndarray
    hr: np.ndarray
    channels: dict[str, np.ndarray]
    seg: np.ndarray = field(default=None)
    grade_half_m: float | None = None
    speed: str | None = None

    def __post_init__(self):
        if self.seg is None:
            self.seg = np.zeros(len(self.t), np.int64)

    @property
    def n_seg(self):
        return int(self.seg[-1]) + 1 if len(self.seg) else 1


def make_session(t, hr, channels, *, id="", start=None, sport=None, sub_sport=None, gap_s=GAP_S):
    """Session from absolute times t (s). A pause longer than gap_s resets the HR state.

    A planned workout is hr = [hr0, nan, nan, ...]."""
    t = np.asarray(t, float)
    dt = np.diff(t, prepend=t[0])
    reset = (dt > gap_s) | (np.arange(len(t)) == 0)
    return Session(
        id=id,
        start=start,
        sport=sport,
        sub_sport=sub_sport,
        t=t - t[0],
        dt=np.where(reset, 0.0, dt),
        gap=np.where(reset, dt, 0.0),
        reset=reset,
        hr=np.asarray(hr, float),
        channels={k: np.asarray(v, float) for k, v in channels.items()},
    )


def session_id(path):
    """Activity ID from a Garmin export name such as 12345678901_ACTIVITY.fit."""
    return Path(path).stem.split("_")[0]


def to_seconds(dates):
    """Seconds since the Unix epoch, from datetimes (naive ones taken as UTC), numpy datetime64, or numbers
    taken as days since the epoch."""
    out = []
    for d in np.atleast_1d(np.asarray(dates, dtype=object)):
        if isinstance(d, datetime):
            d = d if d.tzinfo else d.replace(tzinfo=UTC)
            out.append(d.timestamp())
        elif isinstance(d, np.datetime64):
            out.append(d.astype("datetime64[us]").astype(np.int64) / 1e6)
        else:
            out.append(float(d) * 86400.0)
    return np.array(out)


def to_days(dates):
    return to_seconds(dates) / 86400.0


# --- decode cache -------------------------------------------------------------------------------------------


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        write(fh)
    os.replace(tmp, path)


def decode_cached(path, cache_dir=None):
    """decode(), cached as <cache_dir>/<file stem>.npz. The cache is valid while the source's mtime and size
    are unchanged."""
    if cache_dir is None:
        return decode(path)
    st = os.stat(path)
    key = np.array([st.st_mtime_ns, st.st_size], np.int64)
    cp = Path(cache_dir) / (Path(path).stem + ".npz")
    try:
        with np.load(cp) as z:
            if np.array_equal(z["_key"], key):
                summary = json.loads(str(z["_summary"]))
                if summary["start_time"]:
                    summary["start_time"] = datetime.fromisoformat(summary["start_time"])
                return summary, {k[2:]: z[k] for k in z.files if k.startswith("c_")}
    except (OSError, KeyError, ValueError):
        pass
    summary, cols = decode(path)
    s = dict(summary, start_time=summary["start_time"].isoformat() if summary["start_time"] else None)
    arrays = {"_key": key, "_summary": np.array(json.dumps(s)), **{"c_" + k: v for k, v in cols.items()}}
    atomic_write(cp, lambda fh: np.savez(fh, **arrays))
    return summary, cols


# --- loading and cleaning -----------------------------------------------------------------------------------


def centered_slope(d, a, half):
    """Least-squares slope of a against d (in %) over a window of +-half around each point."""

    def c(x):
        return np.concatenate([[0], np.cumsum(x)])

    S1, Sd, Sa, Sdd, Sda = c(np.ones_like(d)), c(d), c(a), c(d * d), c(d * a)
    i0 = np.searchsorted(d, d - half, "left")
    i1 = np.searchsorted(d, d + half, "right")
    n, sd, sa = S1[i1] - S1[i0], Sd[i1] - Sd[i0], Sa[i1] - Sa[i0]
    sdd, sda = Sdd[i1] - Sdd[i0], Sda[i1] - Sda[i0]
    den = n * sdd - sd * sd
    with np.errstate(divide="ignore", invalid="ignore"):
        g = 100 * (n * sda - sd * sa) / den
    return np.where((n >= 3) & (den > 1e-6), g, 0.0)


def _meta(path, summary):
    return dict(
        id=session_id(path), start=summary["start_time"], sport=summary["sport"], sub_sport=summary["sub_sport"]
    )


def _col(cols, k):
    n = len(cols["timestamp"])
    return cols[k].copy() if k in cols else np.full(n, np.nan)


def distance_speed(t, d, half_s=SPEED_HALF_S):
    """Centred difference of cumulative distance d over +-half_s seconds; nan across recording gaps.

    Unlike the watch's smoothed speed it doesn't lag, so it stays in step with a centred grade."""
    t, d = np.asarray(t, float), np.asarray(d, float)
    if len(t) < 2:
        return np.full(len(t), np.nan)
    step = np.median(np.diff(t))
    n = max(1, round(half_s / step)) if step > 0 else 1
    i = np.arange(len(t))
    lo, hi = np.maximum(i - n, 0), np.minimum(i + n, len(t) - 1)
    span = t[hi] - t[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (d[hi] - d[lo]) / span
    return np.where((span > 0) & (span <= 2 * n * step + 4), v, np.nan)


def load_run(path, cache_dir=None, grade_half_m=GRADE_HALF_M, speed="distance"):
    """Run with speed v (m/s) and grade g (%): the least-squares slope of barometric altitude against
    distance over +-grade_half_m meters. The cache holds decoded records only, so any window can reuse it.

    speed="distance" takes v from distance_speed(), keeping the watch's value across recording gaps;
    "watch" takes the watch's recorded speed, which lags grade by a few seconds."""
    if not grade_half_m > 0:
        raise ValueError(f"grade_half_m must be positive, not {grade_half_m!r}")
    if speed not in SPEEDS:
        raise ValueError(f"speed must be one of {SPEEDS}, not {speed!r}")
    summary, cols = decode_cached(path, cache_dir)
    hr = _col(cols, "heart_rate")
    v = np.nan_to_num(_col(cols, "enhanced_speed"))
    d = np.maximum.accumulate(np.nan_to_num(_col(cols, "distance")))
    a = _col(cols, "enhanced_altitude")
    ok = np.isfinite(a)
    if not ok.any():
        raise ValueError(f"{path}: no altitude, so no grade")
    a = np.interp(np.arange(len(a)), np.flatnonzero(ok), a[ok])
    g = centered_slope(d, a, grade_half_m)
    if speed == "distance":
        vd = distance_speed(cols["timestamp"], d)
        v = np.where(np.isfinite(vd), vd, v)
    s = make_session(cols["timestamp"], hr, {"v": v, "g": g}, **_meta(path, summary))
    s.grade_half_m, s.speed = float(grade_half_m), speed
    return s


def load_ride(path, cache_dir=None):
    """Ride with power w (W) and cadence cad (rpm). Drops strap dropouts (HR < 40) and stuck-strap stretches,
    and trims the tail after the last 30 s averaging over 50 W."""
    summary, cols = decode_cached(path, cache_dir)
    t = cols["timestamp"]
    hr = _col(cols, "heart_rate")
    w, cad = np.nan_to_num(_col(cols, "power")), np.nan_to_num(_col(cols, "cadence"))
    hr[hr < 40] = np.nan
    flat = np.r_[0, np.cumsum(np.diff(hr) != 0)]  # label runs of identical HR
    run_len = np.bincount(flat)[flat]
    hr[run_len * np.median(np.diff(t)) > FLAT_HR_S] = np.nan
    riding = np.flatnonzero(np.convolve(w, np.ones(30) / 30, "same") > 50)
    if not len(riding):
        raise ValueError(f"{path}: no power above 50 W")
    end = riding[-1] + 1
    return make_session(t[:end], hr[:end], {"w": w[:end], "cad": cad[:end]}, **_meta(path, summary))


# --- selection ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Summary:
    path: str
    id: str
    start: datetime | None
    sport: str | None
    sub_sport: str | None
    timer_s: float
    avg_hr: float | None
    has_altitude: bool
    strap_frac: float | None = None  # share of HR records with a chest-strap reading; None: source not recorded


def strap_fraction(cols):
    """Share of the records with a heart rate that also carry a chest-strap reading. None when the file
    records neither the strap nor the wrist HR, as in older and non-Garmin files."""
    if STRAP_HR not in cols and WRIST_HR not in cols:
        return None
    has_hr = np.isfinite(cols.get("heart_rate", np.full(len(cols["timestamp"]), np.nan)))
    if not has_hr.any():
        return None
    strap = cols.get(STRAP_HR)
    return 0.0 if strap is None else float(np.isfinite(strap[has_hr]).mean())


def summarize(path, cache_dir=None):
    summary, cols = decode_cached(path, cache_dir)
    alt = cols.get("enhanced_altitude")
    return Summary(
        path=str(path),
        id=session_id(path),
        start=summary["start_time"],
        sport=summary["sport"],
        sub_sport=summary["sub_sport"],
        timer_s=float(summary["total_timer_time"] or 0.0),
        avg_hr=summary["avg_heart_rate"],
        has_altitude=bool(alt is not None and np.isfinite(alt).any()),
        strap_frac=strap_fraction(cols),
    )


def select(
    summaries,
    *,
    since=None,
    until=None,
    sports=None,
    sub_sports=None,
    min_minutes=15.0,
    need_hr=False,
    need_altitude=False,
    min_strap_frac=None,
    exclude=(),
):
    """Summaries with since <= start < until (either may be None), sport and sub_sport in the given sets
    (None: any), at least min_minutes of timer time, and optionally an average HR and altitude; oldest first.
    min_strap_frac keeps only sessions with at least that share of chest-strap HR, leaving out unknown ones.

    Road runs for a GAP fit: sub_sports=ROAD, need_hr=True, need_altitude=True."""
    since = None if since is None else to_seconds(since)[0]
    until = None if until is None else to_seconds(until)[0]
    out = []
    for s in summaries:
        if s.id in exclude or s.start is None:
            continue
        day = to_seconds(s.start)[0]
        if (since is not None and day < since) or (until is not None and day >= until):
            continue
        if (sports is not None and s.sport not in sports) or (sub_sports is not None and s.sub_sport not in sub_sports):
            continue
        if s.timer_s < 60 * min_minutes or (need_hr and not s.avg_hr) or (need_altitude and not s.has_altitude):
            continue
        if min_strap_frac is not None and (s.strap_frac is None or s.strap_frac < min_strap_frac):
            continue
        out.append(s)
    return sorted(out, key=lambda s: s.start)


# --- segments -----------------------------------------------------------------------------------------------


def split_segments(session, segment_s):
    """Copy of session with seg numbering consecutive segment_s-long stretches of elapsed time. A final
    stretch shorter than half a segment joins the one before it."""
    seg = np.floor(session.t / segment_s).astype(np.int64)
    if len(seg) and seg[-1] > 0 and session.t[-1] - seg[-1] * segment_s < segment_s / 2:
        seg[seg == seg[-1]] -= 1
    _, seg = np.unique(seg, return_inverse=True)  # renumber over segments that have records
    return dataclasses.replace(session, seg=seg.astype(np.int64))
