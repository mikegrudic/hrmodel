import os
from functools import partial
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from hrmodel import sessions as S

LOCAL = Path(__file__).resolve().parent / "local"
LEGACY = Path("~/code/myg_training_2025").expanduser()
T0 = datetime(2026, 6, 1, 12, tzinfo=UTC)


def test_make_session_resets_at_pauses():
    t = np.array([100.0, 101, 102, 140, 141, 143])
    s = S.make_session(t, np.arange(6.0), {"v": np.ones(6)})
    assert np.array_equal(s.t, t - 100)
    assert np.array_equal(s.reset, [True, False, False, True, False, False])
    assert np.array_equal(s.dt, [0, 1, 1, 0, 1, 2])
    assert np.array_equal(s.gap, [0, 0, 0, 38, 0, 0])
    assert np.array_equal(s.seg, np.zeros(6)) and s.n_seg == 1


def test_centered_slope_of_a_straight_climb():
    d = np.arange(0, 1000.0, 3.0)
    g = S.centered_slope(d, 0.05 * d + 200, 20.0)
    assert np.allclose(g, 5.0)
    assert np.all(S.centered_slope(np.zeros(5), np.arange(5.0), 20.0) == 0.0)  # standing still: no grade


def test_split_segments():
    s = S.make_session(np.arange(0, 3.3 * 3600), np.zeros(int(3.3 * 3600)), {})
    a = S.split_segments(s, 3600)
    assert a.n_seg == 3 and a.seg[-1] == 2  # the 0.3 h tail joins the third hour
    assert np.array_equal(np.bincount(a.seg)[:2], [3600, 3600])
    assert s.n_seg == 1  # the original is untouched
    b = S.split_segments(S.make_session(np.arange(0, 3.6 * 3600), np.zeros(int(3.6 * 3600)), {}), 3600)
    assert b.n_seg == 4


def test_to_seconds():
    naive = datetime(2026, 1, 2)
    aware = naive.replace(tzinfo=UTC)
    assert S.to_seconds(naive)[0] == S.to_seconds(aware)[0] == aware.timestamp()
    assert S.to_seconds(np.datetime64("2026-01-02T00:00:00"))[0] == aware.timestamp()
    assert S.to_days([aware.timestamp() / 86400])[0] == aware.timestamp() / 86400


def fake_decode(n=600, alt=True, power=True):
    t = T0.timestamp() + np.arange(n, dtype=float)
    t[300:] += 60  # one pause
    cols = {
        "timestamp": t,
        "heart_rate": 120 + 10 * np.sin(np.arange(n) / 50),
        "enhanced_speed": np.full(n, 3.0),
        "distance": 3.0 * np.arange(n),
    }
    if alt:
        a = 100 + 0.04 * cols["distance"]
        a[10:20] = np.nan
        cols["enhanced_altitude"] = a
    if power:
        cols["power"] = np.r_[np.full(n - 100, 200.0), np.zeros(100)]
        cols["cadence"] = np.full(n, 85.0)
    summary = dict(sport="running", sub_sport="generic", start_time=T0, total_timer_time=n, avg_heart_rate=130)
    return summary, cols


def test_decode_cache(tmp_path, monkeypatch):
    calls = []

    def dec(path):
        calls.append(path)
        return fake_decode()

    monkeypatch.setattr(S, "decode", dec)
    src = tmp_path / "123_ACTIVITY.fit"
    src.write_bytes(b"x")
    cache = tmp_path / "cache"
    s1, c1 = S.decode_cached(src, cache)
    s2, c2 = S.decode_cached(src, cache)
    assert len(calls) == 1 and (cache / "123_ACTIVITY.npz").exists()
    assert s2 == s1 and s2["start_time"].tzinfo is not None
    assert c2.keys() == c1.keys() and all(np.array_equal(c1[k], c2[k], equal_nan=True) for k in c1)
    st = os.stat(src)
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    S.decode_cached(src, cache)
    assert len(calls) == 2
    assert not list(cache.glob("*.tmp"))


def test_load_run_and_ride_cleaning(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "decode", lambda path: fake_decode())
    r = S.load_run(tmp_path / "1_ACTIVITY.fit")
    assert r.id == "1" and r.start == T0 and r.sub_sport == "generic"
    assert np.allclose(r.channels["g"][30:-30], 4.0)  # altitude gap filled, then the slope
    assert r.reset.sum() == 2 and r.gap[300] == 61

    summary, cols = fake_decode()
    cols["heart_rate"][50:52] = 30  # dropout
    cols["heart_rate"][100:300] = 150  # strap stuck for 200 s
    monkeypatch.setattr(S, "decode", lambda path: (summary, cols))
    d = S.load_ride(tmp_path / "2_ACTIVITY.fit")
    assert np.all(np.isnan(d.hr[50:52])) and np.all(np.isnan(d.hr[100:300]))
    assert len(d.t) < 600 and set(d.channels) == {"w", "cad"}  # the coasting tail is trimmed

    monkeypatch.setattr(S, "decode", lambda path: fake_decode(alt=False))
    with pytest.raises(ValueError, match="no altitude"):
        S.load_run(tmp_path / "3_ACTIVITY.fit")


def test_grade_window(tmp_path, monkeypatch):
    summary, cols = fake_decode()
    cols["enhanced_altitude"] = 100 + 5 * np.sin(cols["distance"] / 20)  # ~125 m hills: a 100 m window flattens them
    monkeypatch.setattr(S, "decode", lambda path: (summary, cols))
    src = tmp_path / "4_ACTIVITY.fit"
    src.write_bytes(b"x")
    cache = tmp_path / "cache"
    default = S.load_run(src, cache)
    wide = S.load_run(src, cache, grade_half_m=100.0)  # same cache entry, different window
    d, a = cols["distance"], cols["enhanced_altitude"]
    assert default.grade_half_m == S.GRADE_HALF_M and wide.grade_half_m == 100.0
    assert np.array_equal(default.channels["g"], S.centered_slope(d, a, S.GRADE_HALF_M))
    assert np.array_equal(wide.channels["g"], S.centered_slope(d, a, 100.0))
    mid = slice(100, -100)  # away from the ends, where the window is cut short
    assert np.abs(wide.channels["g"][mid]).max() < 0.5 * np.abs(default.channels["g"][mid]).max()
    assert S.split_segments(wide, 120).grade_half_m == 100.0
    assert S.load_ride(src).grade_half_m is None
    with pytest.raises(ValueError, match="positive"):
        S.load_run(src, grade_half_m=0)


def test_speed_from_distance(tmp_path, monkeypatch):
    n = 600
    t = np.arange(n, dtype=float)
    true = np.where(t < 300, 3.0, 4.0)  # pace step at t = 300
    d = np.r_[0, np.cumsum(true[:-1])]
    watch = np.empty(n)  # a causally smoothed speed, as the watch records it
    watch[0] = true[0]
    for i in range(1, n):
        watch[i] = watch[i - 1] + (true[i] - watch[i - 1]) / 5
    ts = T0.timestamp() + t
    ts[450:] += 60  # a recording gap
    cols = {"timestamp": ts, "heart_rate": np.full(n, 140.0), "enhanced_speed": watch, "distance": d,
            "enhanced_altitude": np.full(n, 100.0)}
    summary = dict(sport="running", sub_sport="generic", start_time=T0, total_timer_time=n, avg_heart_rate=140)
    monkeypatch.setattr(S, "decode", lambda path: (summary, cols))
    w = S.load_run(tmp_path / "5_ACTIVITY.fit", speed="watch")
    dist = S.load_run(tmp_path / "5_ACTIVITY.fit")
    assert w.speed == "watch" and dist.speed == "distance"
    assert np.allclose(dist.channels["v"][50:250], w.channels["v"][50:250])  # steady pace: the sources agree

    def crossing(v):
        return np.flatnonzero(v[:450] >= 3.5)[0]

    assert crossing(dist.channels["v"]) == 300  # centred: no lag
    assert crossing(w.channels["v"]) >= 303
    gap = slice(448, 452)  # windows that straddle the gap fall back to the watch
    assert np.array_equal(dist.channels["v"][gap], watch[gap])
    assert np.allclose(dist.channels["v"][460:590], 4.0)
    assert S.split_segments(dist, 120).speed == "distance"
    with pytest.raises(ValueError, match="speed"):
        S.load_run(tmp_path / "5_ACTIVITY.fit", speed="gps")


def summary(id, days, sub="generic", minutes=30, hr=140, alt=True, sport="running", strap=None):
    return S.Summary(f"{id}.fit", id, T0 + timedelta(days=days), sport, sub, 60 * minutes, hr, alt, strap)


def test_select():
    xs = [
        summary("a", 0),
        summary("b", -1, sub="trail"),
        summary("c", -2, minutes=10),
        summary("d", -3, hr=None),
        summary("e", -4, alt=False),
        summary("f", -100),
        summary("g", -5, sport="cycling", sub="virtual_activity"),
    ]
    until = T0 + timedelta(hours=1)
    road = S.select(
        xs, since=until - timedelta(days=91), until=until, sub_sports=S.ROAD, need_hr=True, need_altitude=True
    )
    assert [x.id for x in road] == ["a"]
    assert [x.id for x in S.select(xs, sub_sports=S.RUN_ALL)] == ["f", "e", "d", "b", "a"]
    assert [x.id for x in S.select(xs, sports=("cycling",))] == ["g"]
    assert [x.id for x in S.select(xs, until=T0)] == ["f", "g", "e", "d", "b"]  # until is exclusive
    assert [x.id for x in S.select(xs, since=T0, exclude={"a"})] == []


def test_strap_fraction(tmp_path, monkeypatch):
    meta, cols = fake_decode()
    n = len(cols["timestamp"])
    assert S.strap_fraction(cols) is None  # source not recorded
    cols[S.WRIST_HR] = cols["heart_rate"].copy()
    assert S.strap_fraction(cols) == 0.0  # wrist only
    cols[S.STRAP_HR] = np.where(np.arange(n) < 450, cols["heart_rate"], np.nan)
    cols["heart_rate"][:100] = np.nan  # records without HR don't count
    assert S.strap_fraction(cols) == pytest.approx(350 / 500)
    monkeypatch.setattr(S, "decode", lambda path: (meta, cols))
    assert S.summarize(tmp_path / "6_ACTIVITY.fit").strap_frac == pytest.approx(0.7)

    xs = [summary(str(i), -i, strap=f) for i, f in enumerate([None, 0.0, 0.5, 0.99, 1.0])]
    assert len(S.select(xs)) == 5
    assert sorted(x.id for x in S.select(xs, min_strap_frac=0.9)) == ["3", "4"]
    assert sorted(x.id for x in S.select(xs, min_strap_frac=0.0)) == ["1", "2", "3", "4"]  # unknown left out


# --- against the legacy scripts (private data) --------------------------------------------------------------


def golden(sport):
    p = LOCAL / f"model_goldens_{sport}.npz"
    if not p.exists():
        pytest.skip(f"{p.name} not present; see tests/tools/make_model_goldens.py")
    return np.load(p)


@pytest.mark.local
@pytest.mark.parametrize("sport", ["run", "ride"])
def test_loader_matches_legacy(sport):
    z = golden(sport)
    load = partial(S.load_run, speed="watch") if sport == "run" else S.load_ride  # the legacy script's speed
    chans = ("v", "g") if sport == "run" else ("w", "cad")
    for i, name in enumerate(z["files"]):
        s = load(LOCAL / "model_fit" / str(name))
        for k in ("t", "dt", "gap", "reset", "hr"):
            assert np.array_equal(getattr(s, k), z[f"s{i}_{k}"], equal_nan=True), (name, k)
        for k in chans:
            assert np.array_equal(s.channels[k], z[f"s{i}_{k}"], equal_nan=True), (name, k)


@pytest.mark.local
@pytest.mark.parametrize("sport", ["run", "ride"])
def test_selection_matches_legacy(sport):
    z = golden(sport)
    folder = LEGACY / ("runs" if sport == "run" else "rides")
    if not folder.exists():
        pytest.skip(f"{folder} not present")
    sums = [S.summarize(p, LOCAL / "model_cache") for p in sorted(folder.glob("*.fit"))]
    until = datetime.fromisoformat(str(z["until"]))
    if sport == "run":
        exclude = set(z["exclude"].tolist())  # excluded by hand in the legacy script
        sel = S.select(
            sums,
            since=until - timedelta(days=91),
            until=until,
            sub_sports=S.ROAD,
            need_hr=True,
            need_altitude=True,
            exclude=exclude,
        )
    else:
        sel = S.select(sums, since=until - timedelta(days=120))
    assert [Path(s.path).name for s in sel] == list(z["sel_files"])
    assert [s.start.replace(tzinfo=None).isoformat() for s in sel] == list(z["sel_dates"])
