#!/usr/bin/env python3
"""
Analyze the Spotify vs. YouTube Music comparison.

Inputs:
  playlist_summary.csv, tracks_enriched.csv   written by recs.py (same folder)
  the ratings tab of the Google Sheet          RATINGS_CSV_URL below

Outputs (in ./analysis/):
  playlist_scores.csv      one row per playlist: Last.fm metrics + average ratings
  platform_comparison.csv  one row per platform
  seed_head_to_head.csv    per seed: which platform scored higher on each measure
  report.txt               plain-English summary of the results
  *.png                    charts for the slides

Needs pandas and matplotlib.
"""

import math
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter

try:
    from recs import SEEDS
except ImportError:
    SEEDS = {}

# ------------------------------------------------------------------ config --

# Published CSV (or export) link for the ratings tab of the Google Sheet.
RATINGS_CSV_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vThNYQMxzpNqabhrTPO7gW_UHsKAxwG271c3yduo5E75zgg3dT9bOTKB0lIUYKle0OeRceDI9qYJRV9/pub?gid=14855426&single=true&output=csv"

SUMMARY_FILE = "playlist_summary.csv"
TRACKS_FILE = "tracks_enriched.csv"
OUT_DIR = Path("analysis")

# The seed numbers used in the playlist names ("Seed 1 - Playlist A"):
# Seed 1 is the first entry in SEEDS in recs.py, Seed 2 the second, and so on.
SEED_ORDER = list(SEEDS)

# Which platform each playlist letter stands for.
PLAYLIST_LETTERS = {"A": "Spotify", "B": "YouTube Music"}

# Rating form column titles. If a title isn't found exactly, the script looks
# for a column containing the keyword in brackets.
COL_RATER = "Rater"            # [rater / name]
COL_PLAYLIST = "Playlist"      # [playlist]
COL_FIT = "Fit"                # [fit / match]
COL_ENJOY = "Enjoyment"        # [enjoy]
COL_DISCOVERY = "Discovery"    # [discover / new to you]   (optional)
COL_COMMENTS = "Comments"      # [comment]                  (optional)

# Chart styling
PLATFORMS = ["Spotify", "YouTube Music"]
COLORS = {"Spotify": "#2a78d6", "YouTube Music": "#eb6834"}
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e6e5e1"


# ------------------------------------------------------------- helpers ------

def simplify(text):
    """Lowercase, drop accents, straighten quotes/dashes, collapse spaces."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    for fancy, plain in {"‘": "'", "’": "'", "“": '"', "”": '"',
                         "–": "-", "—": "-", " ": " "}.items():
        text = text.replace(fancy, plain)
    return re.sub(r"\s+", " ", text).strip().lower()


def canon_platform(name):
    s = simplify(name)
    if "spotify" in s:
        return "Spotify"
    if "youtube" in s:
        return "YouTube Music"
    return str(name).strip()


def seed_number(label):
    key = simplify(label).replace(" ", "")
    for i, seed in enumerate(SEED_ORDER, 1):
        if simplify(seed).replace(" ", "") == key:
            return i
    m = re.search(r"seed\s*(\d+)", simplify(label))
    return int(m.group(1)) if m else None


def seed_name(n):
    return f"Seed {n}"


def find_col(df, name, keywords):
    lookup = {simplify(c): c for c in df.columns}
    if simplify(name) in lookup:
        return lookup[simplify(name)]
    for c in df.columns:
        if any(k in simplify(c) for k in keywords):
            return c
    return None


def sign_test_p(wins, losses):
    """Two-sided exact sign test (ties already excluded)."""
    n = wins + losses
    if n == 0:
        return math.nan
    k = min(wins, losses)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(p, 1.0)


def fmt_count(x, _=None):
    if x >= 1e6:
        return f"{x / 1e6:.3g}M"
    if x >= 1e3:
        return f"{x / 1e3:.3g}K"
    return f"{x:.3g}"


# ------------------------------------------------------------- loading ------

def load_lastfm():
    for f in (SUMMARY_FILE, TRACKS_FILE):
        if not Path(f).exists():
            sys.exit(f"Can't find {f}. Run recs.py first, in this same folder.")

    summary = pd.read_csv(SUMMARY_FILE)
    tracks = pd.read_csv(TRACKS_FILE)
    for df in (summary, tracks):
        df["platform"] = df["platform"].map(canon_platform)
        df["seed_num"] = df["seed"].map(seed_number)

    bad = summary[summary["seed_num"].isna()]["seed"].unique()
    if len(bad):
        print(f"Warning: couldn't number these seeds, skipping them: {list(bad)}\n"
              "  Check SEED_ORDER at the top of this script.")
    summary = summary.dropna(subset=["seed_num"])
    tracks = tracks.dropna(subset=["seed_num"])
    summary["seed_num"] = summary["seed_num"].astype(int)
    tracks["seed_num"] = tracks["seed_num"].astype(int)

    counts = summary.groupby(["seed_num", "platform"]).size()
    for (s, p), n in counts[counts > 1].items():
        print(f"Warning: {seed_name(s)} has {n} {p} playlists in the sheet "
              "(duplicate submission?). Averaging them.")
    return summary, tracks


def load_ratings():
    if RATINGS_CSV_URL.startswith("PASTE"):
        print("No RATINGS_CSV_URL set: analyzing Last.fm data only.\n")
        return None

    df = pd.read_csv(RATINGS_CSV_URL)
    df.columns = df.columns.str.strip()
    cols = {
        "rater": find_col(df, COL_RATER, ["rater", "name"]),
        "playlist": find_col(df, COL_PLAYLIST, ["playlist"]),
        "fit": find_col(df, COL_FIT, ["fit", "match"]),
        "enjoyment": find_col(df, COL_ENJOY, ["enjoy"]),
        "discovery": find_col(df, COL_DISCOVERY, ["discover", "new to you"]),
        "comments": find_col(df, COL_COMMENTS, ["comment"]),
    }
    missing = [k for k in ("rater", "playlist", "fit", "enjoyment") if cols[k] is None]
    if missing:
        sys.exit(f"Ratings sheet is missing columns for: {missing}\n"
                 f"Sheet has: {list(df.columns)}\nUpdate the COL_ settings at the top.")

    df = df.rename(columns={v: k for k, v in cols.items() if v})
    if df.empty:
        print("The ratings tab has no responses yet: analyzing Last.fm data only.\n")
        return None

    def parse(name):
        m = re.search(r"seed\s*(\d+).*playlist\s*([a-z])", simplify(name))
        if not m:
            return None, None
        return int(m.group(1)), PLAYLIST_LETTERS.get(m.group(2).upper())

    df[["seed_num", "platform"]] = df["playlist"].apply(lambda x: pd.Series(parse(x)))
    bad = df[df["seed_num"].isna() | df["platform"].isna()]
    if not bad.empty:
        print(f"Warning: couldn't read these playlist names, skipping: "
              f"{bad['playlist'].unique().tolist()}")
    df = df.drop(bad.index)
    df["seed_num"] = df["seed_num"].astype(int)

    for c in ("fit", "enjoyment", "discovery"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # If someone rated the same playlist twice, keep their latest rating.
    df["rater_key"] = df["rater"].map(simplify)
    before = len(df)
    df = df.drop_duplicates(subset=["rater_key", "seed_num", "platform"], keep="last")
    if len(df) < before:
        print(f"Note: dropped {before - len(df)} duplicate rating(s), kept each rater's latest.")
    return df


# ------------------------------------------------------------- analysis -----

LASTFM_METRICS = ["median_listeners", "mean_log10_listeners", "mean_tag_cosine",
                  "mean_tag_jaccard", "seed_artist_rate", "unique_artists", "n_not_found"]
RATING_METRICS = ["fit", "enjoyment", "discovery"]


def build_tables(summary, ratings):
    per_playlist = (summary.groupby(["seed_num", "platform"])[LASTFM_METRICS]
                    .mean().reset_index())
    rating_cols = []
    if ratings is not None:
        present = [c for c in RATING_METRICS if c in ratings]
        r = ratings.groupby(["seed_num", "platform"]).agg(
            **{f"avg_{c}": (c, "mean") for c in present},
            n_ratings=("fit", "size")).reset_index()
        per_playlist = per_playlist.merge(r, on=["seed_num", "platform"], how="left")
        rating_cols = [f"avg_{c}" for c in present]

    per_playlist.insert(0, "seed", per_playlist["seed_num"].map(seed_name))
    labels = {i: s for i, s in enumerate(SEED_ORDER, 1)}
    per_playlist.insert(1, "seed_song", per_playlist["seed_num"].map(labels))
    per_playlist = per_playlist.sort_values(["seed_num", "platform"])

    # Platform comparison: Last.fm metrics averaged over playlists,
    # ratings averaged over every individual rating.
    plat = per_playlist.groupby("platform")[LASTFM_METRICS].mean()
    plat.insert(0, "n_playlists", per_playlist.groupby("platform").size())
    if ratings is not None:
        for c in [c for c in RATING_METRICS if c in ratings]:
            g = ratings.groupby("platform")[c]
            plat[f"avg_{c}"] = g.mean()
            plat[f"sd_{c}"] = g.std()
        plat["n_ratings"] = ratings.groupby("platform").size()
    plat = plat.reindex([p for p in PLATFORMS if p in plat.index]).reset_index()

    # Head-to-head per seed
    measures = [("median_listeners", "Popularity (median listeners)"),
                ("mean_tag_cosine", "Genre similarity to seed"),
                ("seed_artist_rate", "Share of songs by seed artist"),
                ("unique_artists", "Different artists")]
    measures += [(c, {"avg_fit": "Fit rating", "avg_enjoyment": "Enjoyment rating",
                      "avg_discovery": "Songs new to raters"}[c]) for c in rating_cols]
    h2h = []
    for s, grp in per_playlist.groupby("seed_num"):
        g = grp.set_index("platform")
        if not all(p in g.index for p in PLATFORMS):
            continue
        for col, label in measures:
            a, b = g.loc[PLATFORMS[0], col], g.loc[PLATFORMS[1], col]
            if pd.isna(a) or pd.isna(b):
                higher = "n/a"
            elif abs(a - b) < 1e-9:
                higher = "tie"
            else:
                higher = PLATFORMS[0] if a > b else PLATFORMS[1]
            h2h.append({"seed": seed_name(s), "measure": label,
                        PLATFORMS[0]: a, PLATFORMS[1]: b, "higher": higher})
    h2h = pd.DataFrame(h2h)
    return per_playlist, plat, h2h, rating_cols


def paired_ratings(ratings):
    """Compare each rater's scores for the two playlists of the same seed."""
    out = {}
    for c in ("fit", "enjoyment"):
        wide = ratings.pivot_table(index=["rater_key", "seed_num"], columns="platform",
                                   values=c).dropna()
        if not all(p in wide for p in PLATFORMS) or wide.empty:
            continue
        diff = wide[PLATFORMS[0]] - wide[PLATFORMS[1]]
        w, l, t = int((diff > 0).sum()), int((diff < 0).sum()), int((diff == 0).sum())
        out[c] = {"pairs": len(diff), "first_higher": w, "second_higher": l, "ties": t,
                  "mean_diff": diff.mean(), "p": sign_test_p(w, l)}
    return out


# --------------------------------------------------------------- charts -----

def style():
    plt.rcParams.update({
        "font.size": 10, "text.color": TEXT,
        "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": "#c9c8c3", "axes.labelcolor": TEXT2, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "legend.frameon": False, "savefig.dpi": 200,
    })


def legend(fig):
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[p]) for p in PLATFORMS]
    fig.legend(handles, PLATFORMS, loc="upper right", ncol=2, fontsize=9,
               bbox_to_anchor=(0.99, 1.0))


def grouped_bars(ax, groups, values, fmt="{:.2f}", label_values=True):
    """values: {platform: [v per group]}. Draws side-by-side bars per group."""
    width = 0.36
    x = range(len(groups))
    for i, p in enumerate(PLATFORMS):
        offs = [xi + (i - 0.5) * (width + 0.02) for xi in x]
        vals = values[p]
        ax.bar(offs, [0 if pd.isna(v) else v for v in vals], width=width,
               color=COLORS[p], edgecolor=SURFACE, linewidth=1)
        if label_values:
            for o, v in zip(offs, vals):
                if not pd.isna(v):
                    ax.annotate(fmt.format(v), (o, v), xytext=(0, 3),
                                textcoords="offset points", ha="center",
                                fontsize=8, color=TEXT2, zorder=5,
                                bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none"))
    ax.set_xticks(list(x))
    ax.set_xticklabels(groups)
    ax.tick_params(axis="x", length=0)


def chart_ratings_overall(ratings, path):
    present = [c for c in ("fit", "enjoyment") if c in ratings]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    groups = [c.capitalize() for c in present]
    means = {p: [ratings.loc[ratings.platform == p, c].mean() for c in present]
             for p in PLATFORMS}
    grouped_bars(ax, groups, means)
    # individual ratings as small dots over each bar
    for i, p in enumerate(PLATFORMS):
        for gi, c in enumerate(present):
            vals = ratings.loc[ratings.platform == p, c].dropna()
            xs = [gi + (i - 0.5) * 0.38 + ((j % 7) - 3) * 0.025 for j in range(len(vals))]
            ax.scatter(xs, vals, s=10, color=TEXT, alpha=0.35, zorder=3, linewidths=0)
    ax.set_ylim(0, 5.6)
    ax.set_yticks(range(0, 6))
    ax.set_ylabel("Rating (1-5)")
    ax.set_title("Average team rating by platform", pad=22)
    ax.text(0, 1.02, "Bars = average; dots = individual ratings", transform=ax.transAxes,
            fontsize=8, color=TEXT2)
    legend(fig)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_ratings_by_seed(per_playlist, rating_cols, path):
    cols = [c for c in ("avg_fit", "avg_enjoyment") if c in rating_cols]
    seeds = sorted(per_playlist["seed_num"].unique())
    fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.8), sharey=True)
    axes = [axes] if len(cols) == 1 else axes
    for ax, c in zip(axes, cols):
        vals = {p: [per_playlist.query("seed_num == @s and platform == @p")[c].mean()
                    for s in seeds] for p in PLATFORMS}
        grouped_bars(ax, [seed_name(s) for s in seeds], vals, fmt="{:.1f}")
        ax.set_ylim(0, 5.6)
        ax.set_yticks(range(0, 6))
        ax.set_title(c.replace("avg_", "").capitalize() + " rating by seed")
    axes[0].set_ylabel("Average rating (1-5)")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def chart_lastfm(per_playlist, path):
    seeds = sorted(per_playlist["seed_num"].unique())
    groups = [seed_name(s) for s in seeds] + ["All"]
    panels = [
        ("median_listeners", "Popularity: median Last.fm listeners", "log"),
        ("mean_tag_cosine", "Genre similarity to seed (0-1)", None),
        ("seed_artist_rate", "Share of songs by the seed's artist", "pct"),
        ("unique_artists", "Different artists (out of 10)", None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    for ax, (col, title, kind) in zip(axes.flat, panels):
        vals = {}
        for p in PLATFORMS:
            sub = per_playlist[per_playlist.platform == p]
            per_seed = [sub.loc[sub.seed_num == s, col].mean() for s in seeds]
            vals[p] = per_seed + [sub[col].mean()]
        if kind == "log":
            # Dots, not bars: a bar's length means nothing on a log scale.
            for i, p in enumerate(PLATFORMS):
                xs = [g + (i - 0.5) * 0.3 for g in range(len(groups))]
                ax.scatter(xs, vals[p], s=55, color=COLORS[p], edgecolors=SURFACE,
                           linewidths=1.5, zorder=3)
                for x_, v in zip(xs, vals[p]):
                    if not pd.isna(v):
                        ax.annotate(fmt_count(v), (x_, v), xytext=(0, 7),
                                    textcoords="offset points", ha="center",
                                    fontsize=8, color=TEXT2)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels(groups)
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.6, len(groups) - 0.4)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_count))
            ax.yaxis.set_minor_formatter(NullFormatter())
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi * 1.6)
        elif kind == "pct":
            grouped_bars(ax, groups, vals, fmt="{:.0%}")
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.set_ylim(0, max(0.1, max(v for vs in vals.values() for v in vs
                                         if not pd.isna(v)) * 1.25))
        elif col == "unique_artists":
            grouped_bars(ax, groups, vals, fmt="{:.0f}")
            ax.set_ylim(0, 11.5)
        else:
            grouped_bars(ax, groups, vals)
            ax.set_ylim(0, 1.1)
        ax.axvline(len(seeds) - 0.5, color=GRID, linewidth=1)
        ax.set_title(title)
    legend(fig)
    fig.suptitle("Last.fm comparison by seed", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def chart_popularity_spread(tracks, path):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    for i, p in enumerate(PLATFORMS):
        vals = tracks.loc[(tracks.platform == p) & (tracks.listeners > 0), "listeners"]
        ys = [i + ((j % 9) - 4) * 0.035 for j in range(len(vals))]
        ax.scatter(vals, ys, s=22, color=COLORS[p], alpha=0.75,
                   edgecolors=SURFACE, linewidths=0.8, zorder=3)
        if len(vals):
            med = vals.median()
            ax.plot([med, med], [i - 0.25, i + 0.25], color=TEXT, linewidth=2, zorder=4)
            ax.annotate(f"median {fmt_count(med)}", (med, i + 0.27), ha="center",
                        fontsize=8, color=TEXT2)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_count))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(range(len(PLATFORMS)))
    ax.set_yticklabels(PLATFORMS)
    ax.set_ylim(-0.6, len(PLATFORMS) - 0.3)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Last.fm listeners of the recommended artist (log scale)")
    ax.set_title("How mainstream were the recommendations? (one dot per song)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_enjoyment_vs_popularity(per_playlist, path):
    if "avg_enjoyment" not in per_playlist:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.grid(axis="x", visible=True)
    for p in PLATFORMS:
        sub = per_playlist[per_playlist.platform == p].dropna(
            subset=["median_listeners", "avg_enjoyment"])
        ax.scatter(sub.median_listeners, sub.avg_enjoyment, s=60, color=COLORS[p],
                   edgecolors=SURFACE, linewidths=1.5, zorder=3, label=p)
        for _, r in sub.iterrows():
            ax.annotate(f"S{r.seed_num}", (r.median_listeners, r.avg_enjoyment),
                        xytext=(6, 4), textcoords="offset points", fontsize=8, color=TEXT2)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_count))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(1, 5.2)
    ax.set_xlabel("Median Last.fm listeners in the playlist (log scale)")
    ax.set_ylabel("Average enjoyment (1-5)")
    ax.set_title("Did more mainstream playlists get rated higher?")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- report ----

def write_report(per_playlist, plat, h2h, paired, ratings):
    p1, p2 = PLATFORMS
    lines = ["SPOTIFY vs. YOUTUBE MUSIC: RESULTS", "=" * 34, ""]
    seeds = sorted(per_playlist.seed_num.unique())
    lines.append(f"{len(per_playlist)} playlists across {len(seeds)} seeds.")
    if ratings is not None:
        lines.append(f"{len(ratings)} ratings from {ratings.rater_key.nunique()} raters.")
    lines.append("")

    pi = plat.set_index("platform")
    have_both = all(p in pi.index for p in PLATFORMS)

    def row(label, col, fmt):
        if col not in pi or not have_both:
            return
        a, b = pi.loc[p1, col], pi.loc[p2, col]
        lines.append(f"  {label:<38}{fmt(a):>12}{fmt(b):>16}")

    lines.append(f"  {'Measure (platform average)':<38}{p1:>12}{p2:>16}")
    lines.append("  " + "-" * 66)
    row("Median listeners", "median_listeners", lambda v: fmt_count(round(v)))
    row("Genre similarity (cosine, 0-1)", "mean_tag_cosine", lambda v: f"{v:.2f}")
    row("Genre similarity (Jaccard, 0-1)", "mean_tag_jaccard", lambda v: f"{v:.2f}")
    row("Songs by the seed's own artist", "seed_artist_rate", lambda v: f"{v:.0%}")
    row("Different artists (of 10)", "unique_artists", lambda v: f"{v:.1f}")
    row("Fit rating (1-5)", "avg_fit", lambda v: f"{v:.2f}")
    row("Enjoyment rating (1-5)", "avg_enjoyment", lambda v: f"{v:.2f}")
    row("Songs new to raters (of 10)", "avg_discovery", lambda v: f"{v:.1f}")
    lines.append("")

    if not h2h.empty:
        lines.append("Per seed, which platform's playlist scored higher:")
        for measure, g in h2h.groupby("measure", sort=False):
            c = g["higher"].value_counts()
            parts = [f"{p} {c.get(p, 0)}" for p in PLATFORMS]
            if c.get("tie", 0):
                parts.append(f"tie {c['tie']}")
            lines.append(f"  {measure:<34}" + ", ".join(parts))
        lines.append("  (For popularity and seed-artist share, 'higher' means safer/more")
        lines.append("   mainstream, not better.)")
        lines.append("")

    for c, r in paired.items():
        lines.append(f"{c.capitalize()}: each rater's two playlists for the same seed, compared")
        lines.append(f"  {p1} higher in {r['first_higher']}, {p2} higher in "
                     f"{r['second_higher']}, tied in {r['ties']} (of {r['pairs']} pairs).")
        lines.append(f"  Average difference ({p1} minus {p2}): {r['mean_diff']:+.2f} points.")
        lines.append(f"  Sign test p = {r['p']:.3f}"
                     + ("  (unlikely to be chance)" if r['p'] < 0.05 else
                        "  (could easily be chance)"))
        lines.append("")

    lines += [
        "Caveats: small sample (few seeds and raters, and pairs from the same rater",
        "aren't independent, so treat p-values as rough); fresh accounts only show",
        "cold-start behavior; ratings weren't blind; Last.fm's user base skews",
        "toward some genres.",
    ]
    if ratings is not None and "comments" in ratings:
        com = ratings.dropna(subset=["comments"])
        com = com[com["comments"].astype(str).str.strip() != ""]
        if not com.empty:
            lines += ["", "Rater comments:"]
            for _, r in com.sort_values(["seed_num", "platform"]).iterrows():
                lines.append(f"  [{seed_name(r.seed_num)}, {r.platform}] {r['comments']}")
    return "\n".join(lines)


# ---------------------------------------------------------------- main ------

def main():
    if not SEED_ORDER:
        sys.exit("SEED_ORDER is empty. Run this from the folder with recs.py, "
                 "or list the seeds at the top of this script.")
    summary, tracks = load_lastfm()
    ratings = load_ratings()
    per_playlist, plat, h2h, rating_cols = build_tables(summary, ratings)
    paired = paired_ratings(ratings) if ratings is not None else {}

    OUT_DIR.mkdir(exist_ok=True)
    per_playlist.to_csv(OUT_DIR / "playlist_scores.csv", index=False)
    plat.to_csv(OUT_DIR / "platform_comparison.csv", index=False)
    h2h.to_csv(OUT_DIR / "seed_head_to_head.csv", index=False)

    style()
    chart_lastfm(per_playlist, OUT_DIR / "lastfm_by_seed.png")
    chart_popularity_spread(tracks, OUT_DIR / "popularity_spread.png")
    if ratings is not None:
        chart_ratings_overall(ratings, OUT_DIR / "ratings_overall.png")
        chart_ratings_by_seed(per_playlist, rating_cols, OUT_DIR / "ratings_by_seed.png")
        chart_enjoyment_vs_popularity(per_playlist, OUT_DIR / "enjoyment_vs_popularity.png")

    report = write_report(per_playlist, plat, h2h, paired, ratings)
    (OUT_DIR / "report.txt").write_text(report)
    print(report)
    print(f"\nWrote tables, charts, and report.txt to {OUT_DIR}/")


if __name__ == "__main__":
    main()