"""The one place FIT files are decoded."""

import warnings
from datetime import UTC

import fitparse
import numpy as np


def _utc(dt):
    # fitparse returns naive datetimes that are UTC
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


def _is_number(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def decode(path):
    """One pass over a FIT file: (summary, columns).

    summary: sport, sub_sport (strings or None), start_time (aware UTC datetime or None), total_timer_time (s),
    avg_heart_rate, all from the first session message.
    columns: float arrays over the records that carry a timestamp, NaN where a record lacks the field.
    `timestamp` is UTC seconds. Non-numeric fields are left out.
    """
    session, recs = None, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fitparse calls datetime.utcfromtimestamp per field
        for msg in fitparse.FitFile(str(path)).get_messages(["session", "record"]):
            if msg.name == "session":
                if session is None:
                    session = msg.get_values()
            else:
                r = msg.get_values()
                if r.get("timestamp") is not None:
                    recs.append(r)
    session = session or {}
    start = session.get("start_time")
    summary = {
        "sport": None if session.get("sport") is None else str(session["sport"]),
        "sub_sport": None if session.get("sub_sport") is None else str(session["sub_sport"]),
        "start_time": _utc(start) if start is not None else None,
        "total_timer_time": session.get("total_timer_time"),
        "avg_heart_rate": session.get("avg_heart_rate"),
    }
    keys = {}
    for r in recs:
        for k, v in r.items():
            if v is not None and k != "timestamp":
                keys[k] = keys.get(k, True) and _is_number(v)
    cols = {"timestamp": np.array([_utc(r["timestamp"]).timestamp() for r in recs], float)}
    for k, numeric in keys.items():
        if numeric:
            cols[k] = np.array([np.nan if r.get(k) is None else r[k] for r in recs], float)
    return summary, cols
