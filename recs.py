#!/usr/bin/env python3
"""
Enrich the recommendation-collection form data with Last.fm metadata.

Reads the published Google Sheet CSV, reshapes it from one row per playlist
into one row per recommended track, looks up every artist (and track) on
Last.fm, and writes:

  tracks_enriched.csv   one row per recommendation
  playlist_summary.csv  one row per submitted playlist
  data_issues.csv       likely typos / lookup problems, with suggestions

Needs pandas, requests, and a LASTFM_API_KEY environment variable.
"""

import json
import math
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

# ------------------------------------------------------------------ config --

CSV_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vThNYQMxzpNqabhrTPO7gW_UHsKAxwG271c3yduo5E75zgg3dT9bOTKB0lIUYKle0OeRceDI9qYJRV9/pub?gid=692158855&single=true&output=csv"
API_KEY = os.environ.get("LASTFM_API_KEY")

# Map each Seed dropdown option to the seed song's track and artist.
SEEDS = {
    "Lover's Rock – TV Girl": {"track": "Lover's Rock", "artist": "TV Girl"},
    "Wait for Me - Kings of Leon": {"track": "Wait for Me", "artist": "Kings of Leon"},
    "Like A Boy - Ciara": {"track": "Like A Buy", "artist": "Ciara"},
    "From The Start - Laufey": {"track": "From The Start", "artist": "Laufey"}
}

# Column titles from the form.
COL_SUBMITTER = "Submitted by:"
COL_PLATFORM = "Platform"
COL_SEED = "Seed"
COL_TRACK = "R{i} Track"    # {i} is replaced with 1..NUM_RECS
COL_ARTIST = "R{i} Artist"

# When True, rows whose seed starts with "Test" are skipped.
EXCLUDE_TEST_SEEDS = False

NUM_RECS = 10          # recommendations per form submission
TOP_TAGS = 10          # how many of an artist's top tags to keep
MIN_TAG_WEIGHT = 10    # Last.fm tag weights run 0-100; drop rarely applied tags
REQUEST_DELAY = 0.25   # seconds between API calls (Last.fm asks for < 5/sec)
CACHE_FILE = Path("lastfm_cache.json")

# Typo detection
CHECK_TRACKS = True          # also verify each song title exists for its artist
SUSPICIOUS_LISTENERS = 1000  # a "found" artist this obscure is often a misspelling
SUGGESTIONS = 3              # how many "did you mean" options to show

# Tags that describe something other than genre. Compared after normalization
# (lowercase, hyphens/underscores turned into spaces).
TAG_BLOCKLIST = {
    "seen live", "favorites", "favourites", "favorite", "favourite",
    "my favorite", "favorite artists", "female vocalists", "female vocalist",
    "male vocalists", "male vocalist", "awesome", "love", "beautiful", "cool",
    "amazing", "all", "spotify", "under 2000 listeners",
    # nationality and decade tags describe origin/era rather than genre
    "american", "british", "usa", "uk", "canadian", "australian",
    "60s", "70s", "80s", "90s", "00s", "10s", "2010s", "2020s",
}

API_ROOT = "https://ws.audioscrobbler.com/2.0/"

# Last.fm error codes worth caching: 6 = not found.
# Anything else (rate limits, service errors) is retried on the next run.
CACHEABLE_ERRORS = {6}


# ------------------------------------------------------------- helpers ------

def simplify(text):
    """Lowercase, straighten quotes/dashes, collapse spaces. Used for comparisons."""
    text = str(text)
    for fancy, plain in {"‘": "'", "’": "'", "“": '"', "”": '"',
                         "–": "-", "—": "-", " ": " "}.items():
        text = text.replace(fancy, plain)
    return re.sub(r"\s+", " ", text).strip().lower()


def seed_key(label):
    return simplify(label).replace(" ", "")


# ------------------------------------------------------------- Last.fm ------

def load_cache():
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text())
    return {}


def save_cache(cache):
    CACHE_FILE.write_text(json.dumps(cache, indent=1))


def lastfm(method, cache, **params):
    """Call a Last.fm method, using the local cache when possible."""
    key = method + "|" + "|".join(f"{k}={simplify(v)}" for k, v in sorted(params.items()))
    if key in cache:
        return cache[key]

    query = {"method": method, "api_key": API_KEY, "format": "json", **params}
    try:
        resp = requests.get(API_ROOT, params=query, timeout=15)
        data = resp.json()
    except (requests.RequestException, ValueError) as exc:
        print(f"    request failed ({method}, {params}): {exc}")
        return {"error": -1}
    finally:
        time.sleep(REQUEST_DELAY)

    if data.get("error") == 10:
        sys.exit("Last.fm says the API key is invalid. Check LASTFM_API_KEY.")
    if "error" not in data or data["error"] in CACHEABLE_ERRORS:
        cache[key] = data
    else:
        print(f"    Last.fm error {data['error']} ({method}): {data.get('message')}")
    return data


def as_list(x):
    """Last.fm returns a bare dict instead of a list when there's one result."""
    if x is None:
        return []
    return [x] if isinstance(x, dict) else list(x)


def suggest_artists(artist, cache):
    data = lastfm("artist.search", cache, artist=artist, limit=SUGGESTIONS)
    matches = as_list(data.get("results", {}).get("artistmatches", {}).get("artist"))
    return [m["name"] for m in matches[:SUGGESTIONS] if simplify(m["name"]) != simplify(artist)]


def suggest_tracks(track, artist, cache):
    data = lastfm("track.search", cache, track=track, artist=artist, limit=SUGGESTIONS)
    matches = as_list(data.get("results", {}).get("trackmatches", {}).get("track"))
    return [f"{m['name']} - {m['artist']}" for m in matches[:SUGGESTIONS]]


def normalize_tag(tag):
    tag = tag.lower().replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", tag).strip()


def get_artist(artist, cache):
    """Return Last.fm name, listener count, and filtered genre tags for an artist."""
    info = lastfm("artist.getinfo", cache, artist=artist, autocorrect=1)
    if "error" in info or "artist" not in info:
        return {"lastfm_name": None, "listeners": None, "tags": {}, "found": False}

    a = info["artist"]
    listeners = int(a.get("stats", {}).get("listeners", 0) or 0)

    tag_data = lastfm("artist.gettoptags", cache, artist=artist, autocorrect=1)
    tags = {}
    for t in as_list(tag_data.get("toptags", {}).get("tag")):  # sorted by weight
        tag = normalize_tag(t.get("name", ""))
        weight = int(t.get("count", 0) or 0)
        if not tag or tag in TAG_BLOCKLIST or weight < MIN_TAG_WEIGHT or tag in tags:
            continue
        tags[tag] = weight
        if len(tags) >= TOP_TAGS:
            break

    return {
        "lastfm_name": a.get("name", artist),
        "listeners": listeners,
        "tags": tags,
        "found": True,
    }


def check_track(track, artist, cache):
    """Return (found, corrected_title) for a song by a given artist."""
    info = lastfm("track.getinfo", cache, track=track, artist=artist, autocorrect=1)
    if "error" in info or "track" not in info:
        return False, None
    return True, info["track"].get("name", track)


# ------------------------------------------------------------- metrics ------

def cosine(a, b):
    """Weighted cosine similarity between two {tag: weight} dicts."""
    if not a or not b:
        return math.nan
    dot = sum(w * b[t] for t, w in a.items() if t in b)
    norm_a = math.sqrt(sum(w * w for w in a.values()))
    norm_b = math.sqrt(sum(w * w for w in b.values()))
    return dot / (norm_a * norm_b)


def jaccard(a, b):
    """Overlap between two tag sets, ignoring weights."""
    if not a or not b:
        return math.nan
    return len(a & b) / len(a | b)


# ------------------------------------------------------------- loading ------

def load_form_data():
    df = pd.read_csv(CSV_URL)
    df.columns = df.columns.str.strip()

    needed = [COL_SUBMITTER, COL_PLATFORM, COL_SEED] + [
        c.format(i=i) for i in range(1, NUM_RECS + 1) for c in (COL_TRACK, COL_ARTIST)]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns: {missing}\nSheet has: {list(df.columns)}\n"
                 "Rename the form questions or update the COL_ settings at the top.")

    seeds = {seed_key(k): v for k, v in SEEDS.items()}
    rows = []
    for idx, sub in df.iterrows():
        seed_label = str(sub[COL_SEED]).strip()
        if EXCLUDE_TEST_SEEDS and seed_label.lower().startswith("test"):
            continue
        seed = seeds.get(seed_key(seed_label))
        if seed is None:
            print(f"Warning: seed {seed_label!r} isn't in SEEDS; skipping sheet row {idx + 2}.")
            continue

        for i in range(1, NUM_RECS + 1):
            track = sub.get(COL_TRACK.format(i=i))
            artist = sub.get(COL_ARTIST.format(i=i))
            if pd.isna(artist) or not str(artist).strip():
                print(f"Warning: sheet row {idx + 2} has no artist for recommendation {i}.")
                continue
            rows.append({
                "playlist_id": idx + 1,
                "sheet_row": idx + 2,
                "submitted_by": str(sub[COL_SUBMITTER]).strip(),
                "platform": str(sub[COL_PLATFORM]).strip(),
                "seed": seed_label,
                "seed_track": seed["track"],
                "seed_artist": seed["artist"],
                "position": i,
                "track": "" if pd.isna(track) else str(track).strip(),
                "artist": str(artist).strip(),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main ------

def main():
    if not API_KEY:
        sys.exit("Set the LASTFM_API_KEY environment variable first.")
    if CSV_URL.startswith("PASTE"):
        sys.exit("Set CSV_URL at the top of the script to your published CSV link.")

    tracks = load_form_data()
    if tracks.empty:
        sys.exit("No usable rows found in the sheet.")

    cache = load_cache()
    issues = []

    def issue(row, field, entered, problem, suggestion=""):
        issues.append({
            "sheet_row": row.get("sheet_row", "SEEDS"),
            "submitted_by": row.get("submitted_by", ""),
            "platform": row.get("platform", ""),
            "seed": row.get("seed", ""),
            "position": row.get("position", ""),
            "field": field,
            "entered": entered,
            "problem": problem,
            "suggestion": suggestion,
        })

    try:
        # --- Artists (recommendations + seeds), each looked up once ---
        names = sorted(set(tracks["artist"]) | set(tracks["seed_artist"]), key=str.lower)
        lookups = {}
        for n, artist in enumerate(names, 1):
            print(f"[{n}/{len(names)}] {artist}")
            lookups[artist] = get_artist(artist, cache)

        artist_problems = {}
        for artist, res in lookups.items():
            if not res["found"]:
                sugg = suggest_artists(artist, cache)
                artist_problems[artist] = ("artist not found on Last.fm",
                                           ", ".join(sugg) or "no close matches")
            elif simplify(res["lastfm_name"]) != simplify(artist):
                artist_problems[artist] = ("Last.fm auto-corrected the name; confirm it's right",
                                           res["lastfm_name"])
            elif res["listeners"] < SUSPICIOUS_LISTENERS:
                sugg = suggest_artists(artist, cache)
                artist_problems[artist] = (
                    f"only {res['listeners']} listeners; may be a misspelling",
                    ", ".join(sugg) or "")
            elif not res["tags"]:
                artist_problems[artist] = ("no usable genre tags; genre similarity will be blank", "")

        for artist, (problem, sugg) in artist_problems.items():
            for _, row in tracks[tracks["artist"] == artist].iterrows():
                issue(row, "artist", artist, problem, sugg)
            for seed_label, s in SEEDS.items():
                if s["artist"] == artist:
                    issue({"seed": seed_label}, "seed artist", artist,
                          problem + " (affects every track for this seed)", sugg)

        # --- Track titles ---
        if CHECK_TRACKS:
            pairs = tracks[["track", "artist"]].drop_duplicates()
            pairs = pairs[pairs["track"] != ""]
            print(f"\nChecking {len(pairs)} song titles...")
            for _, pair in pairs.iterrows():
                artist_res = lookups[pair["artist"]]
                if not artist_res["found"]:
                    continue  # already reported via the artist
                lookup_artist = artist_res["lastfm_name"]
                found, corrected = check_track(pair["track"], lookup_artist, cache)
                if found and simplify(corrected) == simplify(pair["track"]):
                    continue
                if found:
                    problem, sugg = "Last.fm auto-corrected the title; confirm it's right", corrected
                else:
                    problem = f"song not found for {lookup_artist}"
                    sugg = "; ".join(suggest_tracks(pair["track"], lookup_artist, cache)) \
                        or "no close matches (may be the wrong artist)"
                hit = (tracks["track"] == pair["track"]) & (tracks["artist"] == pair["artist"])
                for _, row in tracks[hit].iterrows():
                    issue(row, "track", pair["track"], problem, sugg)

        for row in tracks.itertuples():
            if not row.track:
                issue(row._asdict(), "track", "", "song title left blank", "")
    finally:
        save_cache(cache)

    # --- Metrics ---
    def enrich(row):
        rec = lookups[row["artist"]]
        seed = lookups[row["seed_artist"]]
        rec_key = simplify(rec["lastfm_name"] or row["artist"])
        seed_k = simplify(seed["lastfm_name"] or row["seed_artist"])
        return pd.Series({
            "lastfm_artist": rec["lastfm_name"],
            "found_on_lastfm": rec["found"],
            "listeners": rec["listeners"],
            "top_tags": ", ".join(rec["tags"]),
            "tag_cosine": cosine(rec["tags"], seed["tags"]),
            "tag_jaccard": jaccard(set(rec["tags"]), set(seed["tags"])),
            "is_seed_artist": rec_key == seed_k,
            "artist_key": rec_key,
        })

    tracks = pd.concat([tracks, tracks.apply(enrich, axis=1)], axis=1)
    tracks["found_on_lastfm"] = tracks["found_on_lastfm"].astype(bool)
    tracks["is_seed_artist"] = tracks["is_seed_artist"].astype(bool)
    tracks["listeners"] = pd.to_numeric(tracks["listeners"], errors="coerce")
    # Listener counts are extremely skewed, so log scale is fairer to average.
    tracks["log10_listeners"] = (tracks["listeners"] + 1).map(math.log10)

    summary = (
        tracks.groupby(["playlist_id", "platform", "seed", "submitted_by"])
        .agg(
            n_tracks=("artist", "size"),
            n_not_found=("found_on_lastfm", lambda s: int((~s).sum())),
            median_listeners=("listeners", "median"),
            mean_log10_listeners=("log10_listeners", "mean"),
            mean_tag_cosine=("tag_cosine", "mean"),
            mean_tag_jaccard=("tag_jaccard", "mean"),
            seed_artist_rate=("is_seed_artist", "mean"),
            unique_artists=("artist_key", "nunique"),
        )
        .reset_index()
    )

    tracks.drop(columns=["artist_key"]).to_csv("tracks_enriched.csv", index=False)
    summary.to_csv("playlist_summary.csv", index=False)

    metrics = ["median_listeners", "mean_log10_listeners", "mean_tag_cosine",
               "mean_tag_jaccard", "seed_artist_rate", "unique_artists"]
    print("\nPlatform averages across playlists:")
    print(summary.groupby("platform")[metrics].mean().round(3).to_string())

    # --- Data check report ---
    issues_df = pd.DataFrame(issues)
    if issues_df.empty:
        print("\nData check: no problems found.")
        Path("data_issues.csv").unlink(missing_ok=True)
    else:
        issues_df["_r"] = pd.to_numeric(issues_df["sheet_row"], errors="coerce").fillna(0)
        issues_df["_p"] = pd.to_numeric(issues_df["position"], errors="coerce").fillna(0)
        issues_df = issues_df.sort_values(["_r", "_p"]).drop(columns=["_r", "_p"])
        issues_df.to_csv("data_issues.csv", index=False)
        print(f"\nData check: {len(issues_df)} possible problem(s). "
              "Fix them in the Google Sheet, then rerun.")
        for r in issues_df.itertuples():
            where = (f"sheet row {r.sheet_row}, {r.platform}, rec #{r.position}"
                     if r.sheet_row != "SEEDS" else f"SEEDS entry {r.seed!r}")
            line = f"  - {where} ({r.field}): {r.entered!r} -> {r.problem}"
            if r.suggestion:
                line += f". Did you mean: {r.suggestion}"
            print(line)
        print("Full list saved to data_issues.csv")

    print("\nWrote tracks_enriched.csv and playlist_summary.csv")


if __name__ == "__main__":
    main()
