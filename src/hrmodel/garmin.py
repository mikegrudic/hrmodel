"""Download activities with Garmin's read-only Personal API (pip install "hrmodel[garmin]").

The key comes from --key-file, else GARMIN_PERSONAL_API_KEY, else the library's default key file. Create one
at https://connect.garmin.com/app/settings/personalApiToken. The short-lived bearer token is cached per key
under ~/.cache/hrmodel, so several people's keys on one machine never share a token.
"""

import hashlib
import io
import time
import zipfile
from datetime import date
from pathlib import Path

TOKEN_DIR = Path("~/.cache/hrmodel").expanduser()
KINDS = {"run": ("running", None), "ride": ("cycling", "virtual_ride")}  # (search type, typeKey filter or None)


def _client(key_file=None):
    try:
        from garmin_personal_api import GarminPersonalApiClient, PersonalApiAuthenticator, resolve_api_key
    except ImportError:
        raise SystemExit('Garmin download needs the optional dependency: pip install "hrmodel[garmin]"') from None
    key = resolve_api_key(key_file=key_file)
    TOKEN_DIR.mkdir(parents=True, exist_ok=True)
    cache = TOKEN_DIR / f"garmin-token-{hashlib.sha256(key.encode()).hexdigest()[:12]}.json"
    with PersonalApiAuthenticator(bearer_token_cache_file=cache) as auth:
        token = auth.obtain_token(key)
    return GarminPersonalApiClient(token.access_token)


def _activity_ids(client, search_type, type_key, start):
    """IDs of matching activities since start, paging until a page brings nothing new. The search rejects
    subtypes such as virtual_ride, so it filters on the parent type and type_key narrows the results."""
    seen, ids = set(), []
    while True:
        page = client.search_activities(
            start=len(seen), limit=100, activity_type=search_type, start_date=start, end_date=date.today()
        )
        new = [a for a in page or [] if str(a["activityId"]) not in seen]
        if not new:
            return ids
        seen.update(str(a["activityId"]) for a in new)
        ids += [str(a["activityId"]) for a in new if type_key in (None, a["activityType"]["typeKey"])]


def download(kind, out_dir, since, key_file=None, pause_s=1.0):
    """Fetch kind ('run' or 'ride') activities started on or after the date `since` into out_dir as
    <id>_ACTIVITY.fit, skipping IDs already there. Returns the number downloaded."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    have = {p.name.split("_")[0] for p in out.rglob("*.fit")}
    n = 0
    with _client(key_file) as client:
        for aid in _activity_ids(client, *KINDS[kind], since):
            if aid in have:
                continue
            with zipfile.ZipFile(io.BytesIO(client.download_activity(aid))) as zf:
                name = next((m for m in zf.namelist() if m.lower().endswith(".fit")), None)
                if name:
                    (out / f"{aid}_ACTIVITY.fit").write_bytes(zf.read(name))
                    n += 1
            time.sleep(pause_s)
    return n
