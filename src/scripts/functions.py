from __future__ import annotations

import inspect
import io
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
import umap
from sklearn.neighbors import NearestNeighbors
import networkx as nx
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
from sklearn.metrics import silhouette_score



EXPECTED_COLUMNS = [
    "SOURCE_SUBREDDIT",
    "TARGET_SUBREDDIT",
    "POST_ID",
    "TIMESTAMP",
    "LINK_SENTIMENT",
    "PROPERTIES",
]

# The 86 post features, in file order (from the SNAP page; verify the order
# against the page, since a wrong order would silently mislabel every feature).
PROPERTY_NAMES = [
    "n_chars", "n_chars_no_space", "frac_alpha", "frac_digits", "frac_upper",
    "frac_space", "frac_special", "n_words", "n_unique_words", "n_long_words",
    "avg_word_len", "n_unique_stopwords", "frac_stopwords", "n_sentences",
    "n_long_sentences", "avg_chars_per_sentence", "avg_words_per_sentence",
    "readability_ari", "vader_pos", "vader_neg", "vader_compound",
] + [
    "LIWC_" + name for name in (
        "Funct Pronoun Ppron I We You SheHe They Ipron Article Verbs AuxVb "
        "Past Present Future Adverbs Prep Conj Negate Quant Numbers Swear "
        "Social Family Friends Humans Affect Posemo Negemo Anx Anger Sad "
        "CogMech Insight Cause Discrep Tentat Certain Inhib Incl Excl "
        "Percept See Hear Feel Bio Body Health Sexual Ingest Relativ Motion "
        "Space Time Work Achiev Leisure Home Money Relig Death Assent "
        "Dissent Nonflu Filler"
    ).split()
]
assert len(PROPERTY_NAMES) == 86, len(PROPERTY_NAMES)

# Reference dates for annotating time plots (verify before using in a report).
EVENTS = {
    # Reddit-internal events (these can shift link behaviour directly)
    #"Gamergate begins":            "2014-08-27",  # verify; the controversy starts mid-Aug 2014
    #"The Fappening leak":          "2014-08-31",  # r/TheFappening banned about a week later
    "FPH & harassment-policy bans":"2015-06-10",  # verify
    #"Taylor firing / blackout":    "2015-07-02",
    #"Ellen Pao resigns":           "2015-07-10",
    "Pizzagate / comment edits":   "2016-11-23",  # verify

    # Political and social events
    #"Ukraine: MH17 shot down":     "2014-07-17",
    "Ferguson (Brown shooting)":   "2014-08-09",
    "Ferguson grand jury":         "2014-11-24",
    "Charlie Hebdo":               "2015-01-07",
    #"Trump announces candidacy":   "2015-06-16",
    #"Charleston church shooting":  "2015-06-17",
    "Paris attacks":               "2015-11-13",
    #"San Bernardino shooting":     "2015-12-02",
    "Cologne New Year's assaults": "2015-12-31",  # reports surfaced early Jan 2016
    "Brussels attacks":            "2016-03-22",
    "Trump presumptive nominee":   "2016-05-03",  # verify; after Indiana primary
    #"Orlando Pulse shooting":      "2016-06-12",
    "Brexit referendum":           "2016-06-23",
    #"Dallas police shooting":      "2016-07-07",
    "Nice attack":                 "2016-07-14",
    #"DNC email leak":              "2016-07-22",
    "Access Hollywood tape":       "2016-10-07",
    "US election":                 "2016-11-08",
    "Trump inauguration":          "2017-01-20",
    #"Women's March":               "2017-01-21",
    #"Travel ban executive order":  "2017-01-27",
}

# Small, cited list of 2015 moderation events (date = day of the announcement / action).
MODERATION_EVENTS = {
    "Anti-harassment policy announced":  "2015-05-14",
    "FPH + 4 subs banned":               "2015-06-10",
    "Blackout (mods privatise subs)":    "2015-07-02",
    "Pao resigns, Huffman CEO":          "2015-07-10",
    "New content policy + CoonTown ban": "2015-08-05",
}

# Targeted bans that are visible in the hyperlink data (the June 2015 bans, e.g.
# fatpeoplehate or coontown, are absent from the SNAP files and cannot be studied).
#June 10th 2015: FPH, Hamplanethatred, Transfags, neofag, shitniggerssay.
BANS = {
    "altright": {
        "date": "2017-02-01",
        "also_banned": ["alternativeright"],
        "source": "reported by TechCrunch, Fortune and Engadget on 2017-02-01",
    },
    "publichealthwatch": {
        "date": "2016-10-01",
        # enoughhillhate also stops on 2016-09-30, about an hour earlier, so it is
        # treated as removed at the same time (excluded from outcomes and controls).
        "also_banned": ["enoughhillhate"],
        "source": "inferred from the data (last link on 2016-09-30); no external source found",
    },
}

MODERATION_SOURCES = {
    "Anti-harassment policy announced":
        "https://thenextweb.com/news/reddit-is-finally-introducing-an-anti-harassment-policy",
    "FPH + 4 subs banned":
        "https://fortune.com/2015/06/10/reddit-censorship-ban",
    "Blackout (mods privatise subs)":
        "https://www.npr.org/sections/thetwo-way/2015/07/03/419756207/parts-of-social-sharing-site-reddit-go-dark-in-apparent-user-revolt",
    "Pao resigns, Huffman CEO":
        "https://www.itpro.com/strategy/24921/reddit-ceo-ellen-pao-quits-amid-user-revolt",
    "New content policy + CoonTown ban":
        "https://techcrunch.com/2015/08/05/reddit-finally-bans-rcoontown-and-other-hateful-subreddits-updates-user-policies",
}

# The intervention studied in the moderation analysis: the 2015-06-10 harassment bans.
FPH_BAN_DATE = "2015-06-10"
FPH_BANNED_SUBREDDITS = [
    "fatpeoplehate", "hamplanethatred", "transfags", "neofag", "shitniggerssay",
]


def moderation_event_table() -> pd.DataFrame:
    """The cited moderation events as a table (for the notebook / README)."""
    return pd.DataFrame(
        {"date": pd.to_datetime(pd.Series(MODERATION_EVENTS)),
         "source": pd.Series(MODERATION_SOURCES)}
    ).rename_axis("event")

# --------------------------------------------------------------------------
# Structure and quality
# --------------------------------------------------------------------------
def overview(links: pd.DataFrame) -> pd.Series:
    """One-glance summary of size and coverage."""
    src, tgt = links["SOURCE_SUBREDDIT"], links["TARGET_SUBREDDIT"]
    all_subs = pd.unique(pd.concat([src.astype(str), tgt.astype(str)]))
    return pd.Series(
        {
            "rows (hyperlinks)": len(links),
            "unique source subreddits": src.nunique(),
            "unique target subreddits": tgt.nunique(),
            "unique subreddits overall": len(all_subs),
            "unique POST_IDs": links["POST_ID"].nunique(),
            "first timestamp": links["TIMESTAMP"].min(),
            "last timestamp": links["TIMESTAMP"].max(),
            "self-links (source == target)": int(
                (src.astype(str) == tgt.astype(str)).sum()
            ),
            "missing values": int(links.isna().sum().sum()),
        }
    )

def missing_report(links: pd.DataFrame, props: pd.DataFrame | None = None):
    """Missing values per column (links table, and optionally the features)."""
    parts = [links.isna().sum().rename("missing")]
    if props is not None:
        parts.append(props.isna().sum().rename("missing"))
    out = pd.concat(parts).to_frame()
    total = len(links)
    out["share"] = (out["missing"] / total).round(4)
    return out[out["missing"] > 0] if (out["missing"] > 0).any() else out.head(0)


def duplicate_report(links: pd.DataFrame) -> pd.Series:
    """Duplicate checks: whole rows, repeated link keys, and per-post repeats."""
    key = ["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "POST_ID", "TIMESTAMP"]

    by_post = links.groupby("POST_ID").agg(
        n_rows=("LINK_SENTIMENT", "size"),
        n_sentiments=("LINK_SENTIMENT", "nunique"),
        n_locations=("HYPERLINK_LOCATION", "nunique"),
    )
    multi = by_post["n_rows"] > 1

    return pd.Series(
        {
            "total rows": len(links),
            "total unique posts": len(by_post),
            "extra copies of fully duplicated rows": links.duplicated().sum(),
            "posts with multiple rows": multi.sum(),
            "rows belonging to those posts": by_post.loc[multi, "n_rows"].sum(),
            "posts with conflicting link sentiments": (by_post["n_sentiments"] > 1).sum(),
            "posts appearing in both title and body": (by_post["n_locations"] > 1).sum(),
        }
    ).astype(int)

def duplicate_processing(links: pd.DataFrame, keep: str = "body") -> pd.DataFrame:
    """Remove duplicate links for the same post, keeping only one location."""
    drop = "title" if keep == "body" else "body"
    has_keep = (links["HYPERLINK_LOCATION"] == keep).groupby(links["POST_ID"]).transform("any")
    return links[~(has_keep & (links["HYPERLINK_LOCATION"] == drop))].copy()



def fuse_og_datasets(links1: pd.DataFrame, links2: pd.DataFrame) -> pd.DataFrame:
    """Stack the body (`links1`) and title (`links2`) hyperlink tables.

    All original columns are retained, and a HYPERLINK_LOCATION column
    ("body" or "title") is added to record where the link appeared in the post.
    The input frames are not modified.
    """
    return pd.concat(
        [links1.assign(HYPERLINK_LOCATION="body"), links2.assign(HYPERLINK_LOCATION="title")],
        axis=0,
        ignore_index=True,
    )


def embedding_coverage(links: pd.DataFrame, emb: pd.DataFrame) -> pd.Series:
    """How much of the hyperlink data can be matched to an embedding.

    Reports coverage of subreddits (source, target, either) and of links
    (both endpoints have an embedding), so the clustered population is explicit.
    """
    have = set(emb["subreddit"])
    src = links["SOURCE_SUBREDDIT"].astype(str).str.lower()
    tgt = links["TARGET_SUBREDDIT"].astype(str).str.lower()
    subs = pd.unique(pd.concat([src, tgt]))
    src_ok, tgt_ok = src.isin(have), tgt.isin(have)
    return pd.Series({
        "subreddits in embeddings": len(have),
        "subreddits in links": len(subs),
        "link subreddits with an embedding": int(pd.Series(subs).isin(have).sum()),
        "share of link subreddits covered": round(float(pd.Series(subs).isin(have).mean()), 4),
        "embedded subreddits that appear in links": len(have.intersection(subs)),
        "share of links with both endpoints embedded": round(float((src_ok & tgt_ok).mean()), 4),
        "share of links with source embedded": round(float(src_ok.mean()), 4),
        "share of links with target embedded": round(float(tgt_ok.mean()), 4),
    })


def remove_low_activity(
    links: pd.DataFrame,
    period_minimum: float = 1,
    period: str = "W",
    direction: str = "both",       # "out", "in", or "both" (out + in added)
    endpoints: str = "both",       # "source", "target", or "both" must be active
    mode: str = "per_period",      # "per_period", "mean" or "median"
) -> pd.DataFrame:
    """Keep links whose endpoint subreddit(s) are active enough.

    mode="per_period": a subreddit counts only in the periods where it has >= `period_minimum` links.
    mode="mean":   a subreddit is kept (in all its periods) if its mean links per period
                   over every period in the data's span (empty ones count as 0) is >= `period_minimum`.
    mode="median": same, but with the median instead of the mean.

    The mean and median rules select different populations: neither result is a
    subset of the other in general. The threshold is on link *counts*, so it does
    not guarantee that a kept subreddit has several distinct neighbours, nor that
    the remaining graph is connected; check with `connectivity_report`.
    """
    if direction not in {"out", "in", "both"}:
        raise ValueError("direction must be 'out', 'in' or 'both'")
    if endpoints not in {"source", "target", "both"}:
        raise ValueError("endpoints must be 'source', 'target' or 'both'")
    if mode not in {"per_period", "mean", "median"}:
        raise ValueError("mode must be 'per_period', 'mean' or 'median'")

    per = links["TIMESTAMP"].dt.to_period(period)
    src, tgt = links["SOURCE_SUBREDDIT"], links["TARGET_SUBREDDIT"]

    out_counts = links.groupby([src, per], observed=True).size()
    in_counts = links.groupby([tgt, per], observed=True).size()
    out_counts.index.names = in_counts.index.names = ["sub", "period"]

    if direction == "out":
        activity = out_counts
    elif direction == "in":
        activity = in_counts
    else:
        activity = out_counts.add(in_counts, fill_value=0)

    if mode == "per_period":
        active = activity[activity >= period_minimum].index           # (subreddit, period) pairs
        src_ok = pd.MultiIndex.from_arrays([src, per]).isin(active)
        tgt_ok = pd.MultiIndex.from_arrays([tgt, per]).isin(active)
    else:
        all_periods = pd.period_range(per.min(), per.max(), freq=period)
        if mode == "mean":
            typical = activity.groupby(level="sub").sum() / len(all_periods)
        else:
            # subreddits x periods matrix with 0 for empty periods, then the row median
            grid = activity.unstack("period").reindex(columns=all_periods, fill_value=0).fillna(0)
            typical = grid.median(axis=1)
        active = typical.index[typical >= period_minimum]              # subreddits
        valid = per.notna().to_numpy()                          # same NaT handling as above
        src_ok = src.isin(active).to_numpy() & valid
        tgt_ok = tgt.isin(active).to_numpy() & valid

    mask = {"source": src_ok, "target": tgt_ok, "both": src_ok & tgt_ok}[endpoints]
    return links[mask]

def trim_to_period(links: pd.DataFrame, start: str , end: str ) -> pd.DataFrame:
    """Keep links with start <= TIMESTAMP <= end (whole end day included)."""
    end = pd.Timestamp(end) + pd.Timedelta(days=1)
    return links[(links["TIMESTAMP"] >= start) & (links["TIMESTAMP"] < end)]


def connectivity_report(links: pd.DataFrame) -> pd.Series:
    """Neighbour counts and connectedness of the subreddit hyperlink graph.

    A link-count threshold does not guarantee that each subreddit links to several
    distinct subreddits, or that the graph is connected, so this checks both.
    Neighbours are counted ignoring direction.
    """
    G = nx.from_pandas_edgelist(
        links.drop_duplicates(["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT"]),
        "SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", create_using=nx.DiGraph,
    )
    n_neigh = pd.Series({n: len(set(G.successors(n)) | set(G.predecessors(n))) for n in G})
    weak = list(nx.weakly_connected_components(G))
    return pd.Series(
        {
            "subreddits (nodes)": G.number_of_nodes(),
            "distinct directed pairs (edges)": G.number_of_edges(),
            "median distinct neighbours": float(n_neigh.median()),
            "subreddits with only 1 neighbour": int((n_neigh == 1).sum()),
            "weakly connected components": len(weak),
            "largest component (share of nodes)": round(max(map(len, weak)) / G.number_of_nodes(), 3),
            "strongly connected components": nx.number_strongly_connected_components(G),
        }
    )

# --------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------
def sentiment_balance(links: pd.DataFrame) -> pd.DataFrame:
    counts = links["LINK_SENTIMENT"].value_counts().sort_index()
    return pd.DataFrame({"links": counts, "share": (counts / counts.sum()).round(4)})

def subreddit_table(links: pd.DataFrame, neg: pd.Series | None = None) -> pd.DataFrame:
    """One row per subreddit: links sent/received, negative (-1) and non-negative (+1) counts and shares (%).

    `neg` is an optional boolean Series aligned with `links` that marks which links count
    as negative (default: LINK_SENTIMENT == -1). Pass e.g. a VADER- or LIWC-based flag
    to build the same table from another negativity measure.
    """
    neg = links["LINK_SENTIMENT"].eq(-1) if neg is None else neg.reindex(links.index).fillna(False).astype(bool)
    t = pd.concat(
        {
            "out": links.groupby("SOURCE_SUBREDDIT", observed=True).size(),
            "in": links.groupby("TARGET_SUBREDDIT", observed=True).size(),
            "neg_out": links[neg].groupby("SOURCE_SUBREDDIT", observed=True).size(),
            "neg_in": links[neg].groupby("TARGET_SUBREDDIT", observed=True).size(),
        },
        axis=1,
    ).fillna(0).astype(int)
    t.index.name = "subreddit"

    t["total"] = t["out"] + t["in"]
    t["nonneg_out"] = t["out"] - t["neg_out"]
    t["nonneg_in"] = t["in"] - t["neg_in"]
    for name, num, den in [
        ("neg_out_share", "neg_out", "out"), ("neg_in_share", "neg_in", "in"),
        ("nonneg_out_share", "nonneg_out", "out"), ("nonneg_in_share", "nonneg_in", "in"),
    ]:
        t[name] = 100 * t[num] / t[den].where(t[den] > 0)   # NaN if it never sent/received
    return t

def _base_column(stat: str) -> str:
    """Which link count a stat is measured over (used for the min_links filter)."""
    if stat == "total":
        return "total"
    return "in" if stat == "in" or "_in" in stat else "out"


def top_sentiment_subreddits(
    links: pd.DataFrame,
    n: int = 15,
    stat: str = "neg_out_share",
    min_links: int = 20,
    ascending: bool = False,
) -> pd.DataFrame:
    """Top n subreddits by `stat` (e.g. 'neg_out_share', 'neg_in_share', 'nonneg_out_share',
    'nonneg_in_share', or a count such as 'neg_out'), with sent/received totals alongside.
    Subreddits with fewer than `min_links` links in the stat's direction are excluded."""
    t = subreddit_table(links)
    if stat not in t.columns:
        raise ValueError(f"stat must be one of {list(t.columns)}")
    t = t[t[_base_column(stat)] >= min_links]
    return t.sort_values(stat, ascending=ascending).head(n).round(3)


def top_active_subreddits(
    links: pd.DataFrame, n: int = 15, stat: str = "total"
) -> pd.DataFrame:
    """Top n subreddits by link count: 'out' (sent), 'in' (received) or 'total'."""
    if stat not in {"out", "in", "total"}:
        raise ValueError("stat must be 'out', 'in' or 'total'")
    return subreddit_table(links).sort_values(stat, ascending=False).head(n)

def degree_table(links: pd.DataFrame) -> pd.DataFrame:
    """Out/in link counts per subreddit, and negative out/in counts."""
    neg = links["LINK_SENTIMENT"] == -1
    out_deg = links.groupby("SOURCE_SUBREDDIT", observed=True).size().rename("out")
    in_deg = links.groupby("TARGET_SUBREDDIT", observed=True).size().rename("in")
    out_neg = links[neg].groupby("SOURCE_SUBREDDIT", observed=True).size().rename("out_neg")
    in_neg = links[neg].groupby("TARGET_SUBREDDIT", observed=True).size().rename("in_neg")
    table = pd.concat([out_deg, in_deg, out_neg, in_neg], axis=1).fillna(0).astype(int)
    table["total"] = table["out"] + table["in"]
    return table.sort_values("total", ascending=False)

def period_counts(links: pd.DataFrame, period: str = "W") -> pd.DataFrame:
    """Links per period, negative links per period and negative share."""
    time_period = links["TIMESTAMP"].dt.to_period(period).dt.start_time
    neg = links["LINK_SENTIMENT"] == -1
    out = pd.DataFrame({"links": links.groupby(time_period).size(), "neg": neg.groupby(time_period).sum()})
    out["neg_share"] = out["neg"] / out["links"]
    return out

### to change --> param: get median in + out links per weeks or as it is now
def activity_thresholds(links: pd.DataFrame, thresholds=1, direction: str = "out") -> pd.DataFrame:
    """For each m: how many (subreddit, week) cells have at least m outgoing/incoming links?"""
    if direction not in {"out", "in"}:
        raise ValueError("direction must be 'out' or 'in'")
    col = "SOURCE_SUBREDDIT" if direction == "out" else "TARGET_SUBREDDIT"
    week = links["TIMESTAMP"].dt.to_period("W")
    cells = links.groupby([links[col], week], observed=True).size()

    rows = []
    for m in np.atleast_1d(thresholds):
        keep = cells >= m
        rows.append(
            {
                "min links per week (m)": m,
                "subreddit-weeks kept": int(keep.sum()),
                "share of all cells": round(float(keep.mean()), 3),
                "subreddits with >=1 kept week": int(
                    keep[keep].index.get_level_values(0).nunique()
                ),
            }
        )
    return pd.DataFrame(rows)


def property_summary(props: pd.DataFrame) -> pd.DataFrame:
    """Per-feature mean, spread, range, zero share and skewness."""
    desc = props.describe().T[["mean", "std", "min", "50%", "max"]]
    desc["zero_share"] = (props == 0).mean()
    desc["skew"] = props.skew()
    return desc.round(3)


# --------------------------------------------------------------------------
# Correlation
# --------------------------------------------------------------------------

def size_vs_negativity(links: pd.DataFrame, min_links: int = 20, direction: str = "out") -> pd.DataFrame:
    """Per subreddit: link count, negative count and negative share (0-1).
    direction: 'out' (links sent), 'in' (links received) or 'both' (sent + received added)."""
    if direction not in {"out", "in", "both"}:
        raise ValueError("direction must be 'out', 'in' or 'both'")
    s = subreddit_table(links)
    if direction == "out":
        t = s[["out", "neg_out"]].set_axis(["links", "neg"], axis=1)
    elif direction == "in":
        t = s[["in", "neg_in"]].set_axis(["links", "neg"], axis=1)
    else:
        t = pd.DataFrame({"links": s["total"], "neg": s["neg_out"] + s["neg_in"]})
    t = t[t["links"] >= min_links].copy()
    t["neg_share"] = t["neg"] / t["links"]
    return t

# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plot_periodicaly(links: pd.DataFrame, events: dict | None = EVENTS):
    wk = period_counts(links, period="W")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(wk.index, wk["links"])
    axes[0].set_ylabel("links per week")
    axes[1].plot(wk.index, wk["neg_share"], color="tab:red")
    axes[1].set_ylabel("share negative")
    if events:
        add_events_to_plot(axes[0], events, show_key=False)
        add_events_to_plot(axes[1], events, number_lines=False)
    fig.tight_layout()
    return fig


def plot_degree_distribution(table: pd.DataFrame):
    """Log-log histogram of out- and in-link counts per subreddit."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col in zip(axes, ["out", "in"]):
        values = table.loc[table[col] > 0, col]
        bins = np.unique(np.logspace(0, np.log10(values.max() + 1), 40).astype(int))
        ax.hist(values, bins=bins)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"{col}-links per subreddit")
        ax.set_ylabel("number of subreddits")
    fig.tight_layout()
    return fig


def plot_property_distributions(props: pd.DataFrame, columns=None, ncols: int = 4):
    columns = list(columns) if columns is not None else list(props.columns[:12])
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 2.4 * nrows))
    for ax, col in zip(np.ravel(axes), columns):
        ax.hist(props[col].dropna(), bins=40)
        ax.set_title(col, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in np.ravel(axes)[len(columns):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(props: pd.DataFrame, sample: int = 200_000):
    data = props if len(props) <= sample else props.sample(sample, random_state=0)
    corr = data.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_title("Correlation between text features")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig

def add_events_to_plot(ax, events: dict, numbered: bool = True, show_key: bool = True,
                       number_lines: bool = True, fontsize: int = 8, min_gap: float = 0.03,
                       pad: float = 0.01, **line_kw):
    """Draw a dashed vertical line per event in the plotted range.

    numbered=True (default): a small number on each line, plus a key
    ("1  2015-06-10  name") to the right of the axes. Long names are not written on
    the plot, so close dates do not overlap. Numbers closer than `min_gap`
    (fraction of the x-range) are pushed onto a lower row.
      show_key=False      -> no key (e.g. on the upper panel of a shared-x figure)
      number_lines=False  -> no numbers on the lines (key only)
    numbered=False: the full names, horizontally above the axes. Each label goes on
    the lowest row where it does not overlap an earlier label (widths are measured,
    plus `pad`).
    """
    xmin, xmax = ax.get_xlim()
    trans = ax.get_xaxis_transform()          # x in data units, y in axes fraction
    kw = dict(color="grey", ls="--", lw=1, alpha=0.8) | line_kw

    visible = []                              # (timestamp, name, fraction of x-range)
    for name, date in sorted(events.items(), key=lambda kv: pd.Timestamp(kv[1])):
        x = pd.Timestamp(date)
        xnum = ax.xaxis.convert_units(x)
        if xmin <= xnum <= xmax:              # skip events outside the plotted range
            visible.append((x, name, (xnum - xmin) / (xmax - xmin)))

    if numbered:
        last_x_per_row: list[float] = []
        key = []
        for i, (x, name, frac) in enumerate(visible, start=1):
            ax.axvline(x, **kw)
            key.append(f"{i:>2}  {x:%Y-%m-%d}  {name}")
            if not number_lines:
                continue
            row = next((r for r, last in enumerate(last_x_per_row) if frac - last >= min_gap),
                       len(last_x_per_row))
            if row == len(last_x_per_row):
                last_x_per_row.append(frac)
            else:
                last_x_per_row[row] = frac
            ax.text(x, 0.98 - 0.05 * row, str(i), transform=trans, ha="center", va="top",
                    fontsize=fontsize,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="grey", lw=0.5))
        if show_key and key:
            ax.text(1.01, 1.0, "Events\n" + "\n".join(key), transform=ax.transAxes,
                    ha="left", va="top", fontsize=fontsize, family="monospace")
        return ax

    renderer = ax.figure.canvas.get_renderer()
    ax_width_px = ax.get_window_extent(renderer).width
    row_end: list[float] = []                 # right edge (axes fraction) used on each row
    for x, name, frac in visible:
        ax.axvline(x, **kw)
        txt = ax.text(x, 1.01, name, transform=trans, ha="left", va="bottom",
                      fontsize=fontsize, color="dimgrey")
        width = txt.get_window_extent(renderer).width / ax_width_px + pad
        row = next((r for r, end in enumerate(row_end) if frac >= end), len(row_end))
        if row == len(row_end):
            row_end.append(0)
        row_end[row] = frac + width
        txt.set_y(1.01 + 0.045 * row)
    return ax


# --------------------------------------------------------------------------
# Cluster function
# --------------------------------------------------------------------------
EMBEDDING_DIM = 300
ID_COL = "subreddit"
EMB_COLS = [f"dim_{i}" for i in range(EMBEDDING_DIM)]

# Kelly's colours of maximum contrast (white removed). Clusters beyond this list
# reuse a colour with a different marker, so every cluster stays distinguishable.
CATEGORICAL_COLORS = [
    "#222222", "#E8B900", "#875692", "#F38400", "#A1CAF1", "#BE0032", "#C2B280",
    "#848482", "#008856", "#E68FAC", "#0067A5", "#F99379", "#604E97", "#F6A600",
    "#B3446C", "#DCD300", "#882D17", "#8DB600", "#654522", "#E25822", "#2B3D26",
]
CATEGORICAL_MARKERS = ["o", "^", "s", "D"]


def load_embeddings(path) -> pd.DataFrame:
    """Read the SNAP subreddit embeddings file.

    The file has no header row, so it is read with header=None (otherwise the
    first subreddit would be used as column names and lost). Columns are named
    'subreddit' and 'dim_0' ... 'dim_299'.
    """
    emb = pd.read_csv(path, header=None)
    if emb.shape[1] != EMBEDDING_DIM + 1:
        raise ValueError(f"expected {EMBEDDING_DIM + 1} columns, got {emb.shape[1]}")
    emb.columns = [ID_COL] + EMB_COLS
    emb[ID_COL] = emb[ID_COL].astype(str).str.lower()
    return emb


def _embedding_matrix(df: pd.DataFrame) -> np.ndarray:
    """The dim_* columns as an array, with a clear error for frames not made by load_embeddings."""
    if not set(EMB_COLS).issubset(df.columns):
        raise ValueError(
            "embedding columns 'dim_0'...'dim_299' not found: load the file with "
            "fn.load_embeddings(path) instead of pd.read_csv (the file has no header row)"
        )
    return df[EMB_COLS].to_numpy()


def cluster_style(cluster_id: int) -> tuple[str, str]:
    """(colour, marker) for a cluster id, from the categorical palette."""
    n = len(CATEGORICAL_COLORS)
    return CATEGORICAL_COLORS[cluster_id % n], CATEGORICAL_MARKERS[(cluster_id // n) % len(CATEGORICAL_MARKERS)]


def find_clusters(df, n_clusters=10):
    """
    Groups communities using K-means on L2-normalized embeddings.

    Parameters:
        df (pd.DataFrame): Output of load_embeddings ('subreddit' + 'dim_*' columns).
        n_clusters (int): Number of clusters to create.

    Returns:
        pd.DataFrame: Copy of df with an additional 'cluster' column.
    """
    X = normalize(_embedding_matrix(df), norm="l2")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clustered_df = df.copy()
    clustered_df["cluster"] = kmeans.fit_predict(X)
    return clustered_df


def cluster_summary(clustered_df, activity: pd.Series | None = None, n_examples: int = 8):
    """One row per cluster: size and example members.

    If `activity` (subreddit -> link count) is given, the examples are the most
    active members, which are usually the easiest to recognise.
    """
    rows = []
    for cid, group in clustered_df.groupby("cluster"):
        names = group[ID_COL]
        if activity is not None:
            names = names.iloc[np.argsort(-names.map(activity).fillna(0).to_numpy(), kind="stable")]
        rows.append({"cluster": cid, "n_communities": len(group),
                     "examples": ", ".join(names.head(n_examples))})
    return pd.DataFrame(rows).set_index("cluster")


def links_in_cluster(
    links: pd.DataFrame,
    clustered_df: pd.DataFrame,
    cluster_id: int,
    mode: str = "both",
    cluster_col: str = "cluster",
) -> pd.DataFrame:
    """
    Keeps only the hyperlinks involving subreddits of a given cluster.

    Parameters:
        links (pd.DataFrame): Hyperlinks with SOURCE_SUBREDDIT / TARGET_SUBREDDIT columns.
        clustered_df (pd.DataFrame): Output of find_clusters.
        cluster_id (int): The cluster to keep.
        mode (str): "both"   -> source AND target in the cluster (intra-cluster links)
                    "source" -> source in the cluster
                    "target" -> target in the cluster
                    "either" -> source OR target in the cluster
        cluster_col (str): Name of the column holding the cluster labels.

    Returns:
        pd.DataFrame: Filtered hyperlinks.
    """
    names = clustered_df.loc[clustered_df[cluster_col] == cluster_id, ID_COL]
    members = set(names.astype(str).str.lower())

    src = links["SOURCE_SUBREDDIT"].astype(str).str.lower().isin(members)
    tgt = links["TARGET_SUBREDDIT"].astype(str).str.lower().isin(members)

    masks = {"both": src & tgt, "source": src, "target": tgt, "either": src | tgt}
    if mode not in masks:
        raise ValueError(f"mode must be one of {list(masks)}, got {mode!r}")

    return links[masks[mode]].reset_index(drop=True)


def cluster_palette(n: int) -> list:
    """n distinguishable categorical colours (glasbey, from colorcet, a datashader dependency)."""
    try:
        import colorcet as cc
        return list(cc.glasbey_category10[:n])
    except ImportError:                       # fallback: tab20 + tab20b
        cols = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors)
        return cols[:n]


def plot_clusters_umap(clustered_df, dimension=2, point_size=4,
                       title="Subreddit embeddings, UMAP projection",
                       labels: dict | None = None, random_state: int = 42):
    """
    Projects the embeddings to 2D (or 3D) with UMAP and colours points by cluster.

    UMAP keeps nearby points nearby, so tight groups are communities with similar
    users. Distances between far-apart groups and the axes themselves have no
    direct meaning.

    Parameters:
        clustered_df (pd.DataFrame): Output of find_clusters.
        dimension (int): 2 or 3.
        point_size (float): Marker size.
        title (str): Plot title.
        labels (dict, optional): {cluster id: short topic name} for the legend.
        random_state (int): UMAP seed.

    Returns:
        (fig, coords): The figure and the UMAP coordinates (n x dimension), so the
        same projection can be reused, e.g. as a network layout.
    """
    if dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")

    # On umap-learn >= 0.6, compatibility_layout=True keeps the 0.5.x layout (and
    # silences its FutureWarning); older versions don't accept the argument.
    # n_jobs=1 is what random_state forces anyway.
    umap_kwargs = dict(n_components=dimension, metric="cosine", random_state=random_state, n_jobs=1)
    if "compatibility_layout" in inspect.signature(umap.UMAP.__init__).parameters:
        umap_kwargs["compatibility_layout"] = True
    coords = umap.UMAP(**umap_kwargs).fit_transform(_embedding_matrix(clustered_df))
    cluster_ids = clustered_df["cluster"].to_numpy()

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d" if dimension == 3 else None)

    for cid in np.unique(cluster_ids):
        mask = cluster_ids == cid
        color, marker = cluster_style(int(cid))
        pts = [coords[mask, d] for d in range(dimension)]
        name = f"{cid}: {labels[cid]}" if labels and cid in labels else str(cid)
        ax.scatter(*pts, s=point_size, color=color, marker=marker, alpha=0.7,
                   label=f"{name} (n={mask.sum()})", linewidths=0)
        center = [np.median(p) for p in pts]
        ax.text(*center, str(cid), fontsize=9, fontweight="bold", ha="center", va="center",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor=color, lw=1.5))

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    if dimension == 3:
        ax.set_zlabel("UMAP 3")
    ax.set_title(title)
    ax.legend(title="Cluster", loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8,
              markerscale=8 / max(point_size, 1) ** 0.5, ncol=1 + (len(np.unique(cluster_ids)) > 15))
    fig.tight_layout()
    return fig, coords


def find_knn(df, k=5):
    """
    Finds the k most similar communities for each subreddit
    using cosine similarity between their embeddings.

    Parameters:
        df (pd.DataFrame): Output of load_embeddings (or a row subset of it).
        k (int): Number of nearest neighbors to find.

    Returns:
        pd.DataFrame: Table containing each community and its k nearest neighbors.
    """
    names = df[ID_COL].to_numpy()
    X = _embedding_matrix(df)
    _, indices = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X).kneighbors(X)
    # column 0 is the community itself
    return pd.DataFrame({"subreddit": names, "neighbors": [list(names[row[1:]]) for row in indices]})


def create_knn_graph(knn_df):
    """
    Creates an undirected graph with an edge between each community and each
    of its k nearest neighbours.

    Parameters:
        knn_df (pd.DataFrame): Output of find_knn().

    Returns:
        nx.Graph: Network graph with communities as nodes.
    """
    G = nx.Graph()
    for source, neighbors in zip(knn_df["subreddit"], knn_df["neighbors"]):
        G.add_node(source)
        G.add_edges_from((source, n) for n in neighbors)
    return G


def plot_knn_graph(G, shownames=True, font=7, title="KNN graph",
                   highlighted_communities=None, clusters: dict | None = None,
                   highlight_label="highlighted", seed=42):
    """
    Draws a kNN graph with a force-directed (spring) layout: linked nodes attract,
    all nodes repel, so densely connected groups of similar communities end up close.

    Parameters:
        G (nx.Graph): Output of create_knn_graph.
        shownames (bool): Show node names.
        font (int): Font size of the names.
        title (str): Title of the plot.
        highlighted_communities (list): Communities drawn larger, with a red outline.
        clusters (dict): Optional subreddit -> cluster id, used to colour nodes by
                         cluster with a categorical legend.
        highlight_label (str): Legend label for highlighted communities.

    Returns:
        fig: The figure.
    """
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(14, 10))
    pos = nx.spring_layout(G, seed=seed)
    nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.5, ax=ax)

    highlighted = set(highlighted_communities or [])
    nodes = list(G.nodes())
    if clusters is not None:
        colors = [cluster_style(int(clusters[n]))[0] if n in clusters else "lightgrey" for n in nodes]
    else:
        colors = ["steelblue"] * len(nodes)
    sizes = [60 if n in highlighted else 20 for n in nodes]
    edgecolors = ["red" if n in highlighted else "none" for n in nodes]
    nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_size=sizes, node_color=colors,
                           edgecolors=edgecolors, linewidths=1.5, ax=ax)
    if shownames:
        nx.draw_networkx_labels(G, pos, font_size=font, ax=ax)

    handles = []
    if clusters is not None:
        present = sorted({int(clusters[n]) for n in nodes if n in clusters})
        handles += [Line2D([], [], ls="", marker="o", color=cluster_style(c)[0], label=f"cluster {c}")
                    for c in present]
    if highlighted:
        handles.append(Line2D([], [], ls="", marker="o", markerfacecolor="white",
                              markeredgecolor="red", markeredgewidth=1.5, label=highlight_label))
    if handles:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)

    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    return fig


def find_negative_communities(df, threshold):
    """
    Finds communities with a proportion of negative messages above a threshold.

    Parameters:
        df (pd.DataFrame): DataFrame containing SOURCE_SUBREDDIT and LINK_SENTIMENT.
        threshold (float): Minimum proportion of negative messages (between 0 and 1).

    Returns:
        list: Names of communities with a negative message ratio above the threshold.
    """

    # Calculate the proportion of negative messages for each community
    negative_ratio = (
        df.groupby("SOURCE_SUBREDDIT")["LINK_SENTIMENT"]
        .apply(lambda x: (x == -1).sum() / len(x))
    )

    # Return communities above the threshold
    return negative_ratio[negative_ratio > threshold].index.tolist()


# --------------------------------------------------------------------------
# Plots: link counts next to negative shares
# --------------------------------------------------------------------------
def plot_counts_and_share(frames: dict, events: dict | None = None, vline=None,
                          xlabel: str | None = None, title: str | None = None,
                          logy_counts: bool = True, figsize=(12, 6), share_only: bool = False):
    """Two stacked panels sharing x: links per period (top) and negative share (bottom).

    `frames` maps a label to a frame with 'links' and 'neg_share' columns indexed by
    time (e.g. the output of `period_counts`, or `group_series`). A negative share
    is only meaningful next to the number of links it is computed from.
    With `share_only`, only the negative-share panel is drawn.
    """
    if share_only:
        fig, ax_s = plt.subplots(figsize=(figsize[0], figsize[1] * 0.6))
        ax_n = None
    else:
        fig, (ax_n, ax_s) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                         gridspec_kw={"height_ratios": [1, 1.4]})
    for label, f in frames.items():
        if ax_n is not None:
            ax_n.plot(f.index, f["links"], lw=1, label=label)
        ax_s.plot(f.index, f["neg_share"], lw=1, label=label)
    ax_s.set_ylabel("share of links that are negative")
    if ax_n is not None:
        ax_n.set_ylabel("links per week")
        if logy_counts:
            ax_n.set_yscale("log")
        ax_n.legend(loc="best", fontsize=8)
    else:
        ax_s.legend(loc="best", fontsize=8)
    if vline is not None:
        for ax in [a for a in (ax_n, ax_s) if a is not None]:
            ax.axvline(vline, color="black", lw=1.2)
    if events:
        if ax_n is not None:
            add_events_to_plot(ax_n, events, show_key=False, number_lines=False)
        add_events_to_plot(ax_s, events)
    if xlabel:
        ax_s.set_xlabel(xlabel)
    if title:
        (ax_n if ax_n is not None else ax_s).set_title(title)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Intervention design: exposed communities, matched controls, weekly panel
# --------------------------------------------------------------------------
def _relative_week(ts: pd.Series, ban_date) -> pd.Series:
    """Whole weeks since `ban_date` (week 0 starts exactly at the ban, week -1 is the week before)."""
    return ((ts - pd.Timestamp(ban_date)) // pd.Timedelta(weeks=1)).astype(int)


def ban_partners(links: pd.DataFrame, banned, ban_date, min_links: int = 1) -> pd.Series:
    """Subreddits that exchanged at least `min_links` links (either direction) with a
    banned subreddit strictly before `ban_date`. Only pre-ban rows are read.

    Returns partner -> number of links with the banned subreddit(s), sorted descending.
    """
    banned = {banned} if isinstance(banned, str) else set(banned)
    pre = links[links["TIMESTAMP"] < pd.Timestamp(ban_date)]
    src, tgt = pre["SOURCE_SUBREDDIT"], pre["TARGET_SUBREDDIT"]
    partner = pd.concat([tgt[src.isin(banned)], src[tgt.isin(banned)]])
    counts = partner[~partner.isin(banned)].value_counts()
    return counts[counts >= min_links].rename("links_with_banned")


def pre_period_profile(links: pd.DataFrame, ban_date, weeks: int = 12, exclude=(),
                       direction: str = "sent") -> pd.DataFrame:
    """Activity of every subreddit (as a sender, or as a target with direction="received")
    in the `weeks` weeks before the ban.

    Links to or from `exclude` (the banned subreddits) are dropped first, so the
    profile describes the same links as the outcome. Columns: links, mean links
    per week, weeks with at least one link, negative links and negative share.
    """
    T = pd.Timestamp(ban_date)
    w = links[(links["TIMESTAMP"] >= T - pd.Timedelta(weeks=weeks)) & (links["TIMESTAMP"] < T)]
    exclude = set(exclude)
    w = w[~w["SOURCE_SUBREDDIT"].isin(exclude) & ~w["TARGET_SUBREDDIT"].isin(exclude)]
    rel = _relative_week(w["TIMESTAMP"], T)
    src = w["SOURCE_SUBREDDIT"] if direction == "sent" else w["TARGET_SUBREDDIT"]
    prof = pd.DataFrame({
        "links": src.value_counts(),
        "active_weeks": rel.groupby(src).nunique(),
        "neg": w["LINK_SENTIMENT"].eq(-1).groupby(src).sum(),
    })
    prof["links_per_week"] = prof["links"] / weeks
    prof["neg_share"] = prof["neg"] / prof["links"]
    prof.index.name = "subreddit"
    return prof


def assign_clusters(emb: pd.DataFrame, clustered_ref: pd.DataFrame) -> pd.Series:
    """Assign every subreddit in `emb` to the nearest centroid (cosine) of a reference
    clustering (output of `find_clusters`), so the themes found on the active
    subreddits can be used for any subreddit that has an embedding.
    """
    Xref = normalize(_embedding_matrix(clustered_ref), norm="l2")
    labels = clustered_ref["cluster"].to_numpy()
    ids = np.unique(labels)
    centroids = normalize(np.vstack([Xref[labels == c].mean(axis=0) for c in ids]), norm="l2")
    X = normalize(_embedding_matrix(emb), norm="l2")
    return pd.Series(ids[np.argmax(X @ centroids.T, axis=1)], index=emb[ID_COL].to_numpy(), name="cluster")


def match_controls(profile: pd.DataFrame, treated, pool, n_per_treated: int = 3,
                   cluster_of: pd.Series | dict | None = None, caliper: float | None = None):
    """Nearest-neighbour matching on pre-ban activity and negativity.

    Distance: Euclidean on standardised log(1 + links per week) and negative share.
    For each treated subreddit the `n_per_treated` closest pool subreddits are taken
    (with replacement across treated); with `cluster_of`, only pool subreddits in the
    same cluster are eligible. `caliper` (in standard deviations) drops matches that
    are too far. Returns (controls: list, matches: DataFrame of treated -> control).
    """
    feats = pd.DataFrame({"log_rate": np.log1p(profile["links_per_week"]), "neg_share": profile["neg_share"]})
    feats = (feats - feats.mean()) / feats.std()
    treated = [s for s in treated if s in feats.index]
    pool = [s for s in pool if s in feats.index]
    if cluster_of is not None:
        cluster_of = pd.Series(cluster_of)
    rows = []
    for t in treated:
        cand = pool
        if cluster_of is not None:
            if t not in cluster_of.index:
                continue
            cand = [p for p in pool if cluster_of.get(p) == cluster_of[t]]
        if not cand:
            continue
        dist = np.sqrt(((feats.loc[cand] - feats.loc[t]) ** 2).sum(axis=1)).nsmallest(n_per_treated)
        if caliper is not None:
            dist = dist[dist <= caliper]
        rows += [{"treated": t, "control": c, "distance": d} for c, d in dist.items()]
    matches = pd.DataFrame(rows, columns=["treated", "control", "distance"])
    return sorted(set(matches["control"])), matches


def balance_table(profile: pd.DataFrame, groups: dict) -> pd.DataFrame:
    """Pre-ban summary per group, to check that matching worked."""
    rows = {}
    for name, subs in groups.items():
        p = profile.loc[profile.index.intersection(list(subs))]
        rows[name] = {
            "subreddits": len(p),
            "median links/week": p["links_per_week"].median(),
            "mean links/week": p["links_per_week"].mean(),
            "mean active weeks": p["active_weeks"].mean(),
            "mean neg share": p["neg_share"].mean(),
            "pooled neg share": p["neg"].sum() / p["links"].sum(),
        }
    return pd.DataFrame(rows).T.round(3)


def weekly_panel(links: pd.DataFrame, subs, ban_date, weeks_before: int = 12, weeks_after: int = 12,
                 exclude=(), scope: str = "sent") -> pd.DataFrame:
    """Subreddit x relative-week panel of links sent, negative links and negative share.

    scope="sent":     every link sent by a subreddit in `subs`.
    scope="received": every link received by a subreddit in `subs` (the panel's `sub` is the target).
    scope="among":    only links whose source AND target are in `subs` (a closed network).
    Links to or from `exclude` (the banned subreddits) are always removed, so a
    banned subreddit disappearing is not counted as a change in behaviour.
    Weeks without links are absent (their weight would be 0 anyway).
    """
    if scope not in {"sent", "among", "received"}:
        raise ValueError("scope must be 'sent', 'received' or 'among'")
    T = pd.Timestamp(ban_date)
    subs, exclude = set(subs), set(exclude)
    w = links[(links["TIMESTAMP"] >= T - pd.Timedelta(weeks=weeks_before))
              & (links["TIMESTAMP"] < T + pd.Timedelta(weeks=weeks_after))]
    w = w[~w["SOURCE_SUBREDDIT"].isin(exclude) & ~w["TARGET_SUBREDDIT"].isin(exclude)]
    key = "TARGET_SUBREDDIT" if scope == "received" else "SOURCE_SUBREDDIT"
    w = w[w[key].isin(subs)]
    if scope == "among":
        w = w[w["TARGET_SUBREDDIT"].isin(subs)]
    panel = (pd.DataFrame({"sub": w[key].to_numpy(),
                           "rel_week": _relative_week(w["TIMESTAMP"], T).to_numpy(),
                           "neg": w["LINK_SENTIMENT"].eq(-1).to_numpy()})
               .groupby(["sub", "rel_week"])
               .agg(links=("neg", "size"), neg=("neg", "sum"))
               .reset_index())
    panel["neg_share"] = panel["neg"] / panel["links"]
    return panel


def group_series(panel: pd.DataFrame, subs) -> pd.DataFrame:
    """Pooled weekly links, negative links and negative share for a group of subreddits."""
    g = panel[panel["sub"].isin(set(subs))].groupby("rel_week")[["links", "neg"]].sum()
    g["neg_share"] = g["neg"] / g["links"]
    return g


def _fit_fe_wls(data: pd.DataFrame, terms: list[str]):
    """WLS of neg_share on `terms` + subreddit and week fixed effects, weights = links,
    standard errors clustered by subreddit."""
    import statsmodels.formula.api as smf
    formula = "neg_share ~ " + " + ".join(terms) + " + C(sub) + C(rel_week)"
    groups = pd.factorize(data["sub"])[0]
    return smf.wls(formula, data=data, weights=data["links"]).fit(
        cov_type="cluster", cov_kwds={"groups": groups})


def did_estimate(panel: pd.DataFrame, treated) -> dict:
    """Difference-in-differences on a `weekly_panel` (rel_week >= 0 is post).

    Model: neg_share = beta * treated x post + subreddit FE + week FE, weighted by
    links, standard errors clustered by subreddit. beta is the change in the negative
    share of treated subreddits relative to controls, in share units (0.01 = 1 point).
    Also returns the raw pooled 2x2 difference for transparency.
    """
    d = panel.copy()
    d["treated"] = d["sub"].isin(set(treated)).astype(int)
    d["post"] = (d["rel_week"] >= 0).astype(int)
    d["D"] = d["treated"] * d["post"]
    res = _fit_fe_wls(d, ["D"])
    lo, hi = res.conf_int().loc["D"]
    pooled = d.groupby(["treated", "post"])[["neg", "links"]].sum()
    share = pooled["neg"] / pooled["links"]
    raw = (share.get((1, 1), np.nan) - share.get((1, 0), np.nan)) - (share.get((0, 1), np.nan) - share.get((0, 0), np.nan))
    return {
        "beta": res.params["D"], "se": res.bse["D"], "ci_low": lo, "ci_high": hi, "p": res.pvalues["D"],
        "raw_2x2": raw,
        "treated subs": d.loc[d["treated"] == 1, "sub"].nunique(),
        "control subs": d.loc[d["treated"] == 0, "sub"].nunique(),
        "sub-weeks": len(d), "links": int(d["links"].sum()),
    }


def event_study(panel: pd.DataFrame, treated, bin_weeks: int = 2, ref_bin: int = -1) -> pd.DataFrame:
    """Treated-vs-control gap in negative share per bin of `bin_weeks` weeks around the ban,
    relative to the bin just before the ban (`ref_bin`), with subreddit and week FE.
    Flat pre-ban coefficients support the parallel-trends assumption of the DiD."""
    d = panel.copy()
    d["treated"] = d["sub"].isin(set(treated)).astype(int)
    d["bin"] = d["rel_week"] // bin_weeks
    terms, names = [], {}
    for b in sorted(d["bin"].unique()):
        if b == ref_bin:
            continue
        col = f"tb_{'m' if b < 0 else 'p'}{abs(b)}"
        d[col] = d["treated"] * (d["bin"] == b).astype(int)
        terms.append(col)
        names[col] = b
    res = _fit_fe_wls(d, terms)
    ci = res.conf_int()
    rows = [{"bin": names[c], "week_start": names[c] * bin_weeks, "coef": res.params[c],
             "ci_low": ci.loc[c, 0], "ci_high": ci.loc[c, 1]} for c in terms]
    rows.append({"bin": ref_bin, "week_start": ref_bin * bin_weeks, "coef": 0.0, "ci_low": 0.0, "ci_high": 0.0})
    return pd.DataFrame(rows).sort_values("bin").reset_index(drop=True)


def plot_event_study(es: pd.DataFrame, bin_weeks: int = 2, ax=None, title: str | None = None,
                     label=None, offset: float = 0.0):
    """Event-study coefficients with 95 % CIs; the vertical line is the ban."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))
    x = es["week_start"] + bin_weeks / 2 + offset
    ax.errorbar(x, es["coef"], yerr=[es["coef"] - es["ci_low"], es["ci_high"] - es["coef"]],
                fmt="o", capsize=3, label=label)
    ax.axhline(0, color="grey", lw=1)
    ax.axvline(0, color="black", lw=1.2)
    ax.set_xlabel("weeks relative to the ban")
    ax.set_ylabel("treated − control\nnegative share")
    if title:
        ax.set_title(title)
    return ax


def ban_design(links: pd.DataFrame, banned: str, ban_date, also_banned=(), min_links: int = 2,
               min_active_weeks: int = 4, weeks: int = 12, n_per_treated: int = 3,
               cluster_of: pd.Series | None = None, scope: str = "sent") -> dict:
    """Build the full design for one ban, using only pre-ban data for eligibility.

    exposed:  partners with >= `min_links` links with the banned subreddit before the ban,
              and >= `min_active_weeks` weeks with a link sent in the `weeks` weeks before it.
    pool:     subreddits with the same activity floor and NO link at all with any banned
              subreddit before the ban.
    controls: matched from the pool (`match_controls`), within the same cluster if
              `cluster_of` is given.
    scope:    "sent" (all links sent by each group) or "among" (links inside each group).
    Returns a dict with the sets, the pre-ban profile, the matching and the panel.
    """
    T = pd.Timestamp(ban_date)
    removed = {banned, *also_banned}
    profile = pre_period_profile(links, T, weeks=weeks, exclude=removed)
    active = set(profile.index[profile["active_weeks"] >= min_active_weeks]) - removed
    any_contact = set(ban_partners(links, removed, T, min_links=1).index)
    exposed = sorted(set(ban_partners(links, removed, T, min_links=min_links).index) & active)
    pool = sorted(active - any_contact)
    if cluster_of is not None:
        exposed = [s for s in exposed if s in cluster_of.index]
    controls, matches = match_controls(profile, exposed, pool, n_per_treated=n_per_treated,
                                       cluster_of=cluster_of)
    exposed = sorted(set(matches["treated"]))      # drop exposed with no eligible control
    assert not set(exposed) & set(controls), "exposed and control sets overlap"
    if scope == "among":
        # one closed network per group: links among exposed, and links among controls
        panel = pd.concat([
            weekly_panel(links, exposed, T, weeks, weeks, exclude=removed, scope="among"),
            weekly_panel(links, controls, T, weeks, weeks, exclude=removed, scope="among"),
        ], ignore_index=True)
    else:
        panel = weekly_panel(links, set(exposed) | set(controls), T, weeks, weeks, exclude=removed)
    assert not panel["sub"].isin(removed).any()
    return {"banned": banned, "date": T, "removed": removed, "profile": profile, "exposed": exposed,
            "controls": controls, "pool": pool, "matches": matches, "panel": panel, "scope": scope}


def placebo_did(links: pd.DataFrame, design: dict, shift_weeks: int = 6) -> dict:
    """DiD with a fake ban `shift_weeks` weeks before the real one, on pre-ban data only."""
    fake = design["date"] - pd.Timedelta(weeks=shift_weeks)
    subs = set(design["exposed"]) | set(design["controls"])
    panel = weekly_panel(links, subs, fake, shift_weeks, shift_weeks, exclude=design["removed"])
    assert panel["rel_week"].max() < shift_weeks
    return did_estimate(panel, design["exposed"])


# --------------------------------------------------------------------------
# Cluster validation and within/between-cluster negativity
# --------------------------------------------------------------------------
def cluster_stability(emb: pd.DataFrame, ks=(8, 10, 12), seeds=range(10)) -> pd.DataFrame:
    """For each k: mean pairwise adjusted Rand index between K-means runs with different
    seeds (1 = identical partitions) and the cosine silhouette score of the first run."""
    from itertools import combinations
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    X = normalize(_embedding_matrix(emb), norm="l2")
    rows = []
    for k in ks:
        labels = [KMeans(n_clusters=k, random_state=s, n_init=10).fit_predict(X) for s in seeds]
        aris = [adjusted_rand_score(a, b) for a, b in combinations(labels, 2)]
        rows.append({"k": k, "mean ARI between seeds": np.mean(aris), "min ARI": np.min(aris),
                     "silhouette (cosine)": silhouette_score(X, labels[0], metric="cosine")})
    return pd.DataFrame(rows).set_index("k").round(3)


def cluster_bootstrap_jaccard(clustered: pd.DataFrame, n_boot: int = 50, frac: float = 0.8,
                              seed: int = 0) -> pd.Series:
    """Per-cluster stability (the idea behind Hennig's clusterboot): recluster random
    subsamples with the same k, and for each reference cluster record the best Jaccard
    overlap with a subsample cluster. A mean >= 0.75 is usually read as stable and
    <= 0.5 as a cluster that dissolves."""
    rng = np.random.default_rng(seed)
    X = normalize(_embedding_matrix(clustered), norm="l2")
    ref = clustered["cluster"].to_numpy()
    ids = np.unique(ref)
    scores = {c: [] for c in ids}
    for b in range(n_boot):
        idx = rng.choice(len(X), size=int(frac * len(X)), replace=False)
        lab = KMeans(n_clusters=len(ids), random_state=b, n_init=10).fit_predict(X[idx])
        r = ref[idx]
        for c in ids:
            a = r == c
            if not a.any():
                continue
            scores[c].append(max((a & (lab == j)).sum() / (a | (lab == j)).sum() for j in range(len(ids))))
    return pd.Series({c: np.mean(v) for c, v in scores.items()}, name="mean bootstrap Jaccard").round(3)


def within_between_shares(links: pd.DataFrame, cluster_of, ban_date, subs=None,
                          weeks: int = 12, exclude=()) -> pd.DataFrame:
    """Observed hyperlinks classified as within-cluster (source and target in the same
    cluster) or between-cluster, per relative week. Links whose source or target has
    no cluster are dropped. Optionally restricted to links sent by `subs`."""
    T = pd.Timestamp(ban_date)
    cluster_of = pd.Series(cluster_of)
    w = links[(links["TIMESTAMP"] >= T - pd.Timedelta(weeks=weeks)) & (links["TIMESTAMP"] < T + pd.Timedelta(weeks=weeks))]
    exclude = set(exclude)
    w = w[~w["SOURCE_SUBREDDIT"].isin(exclude) & ~w["TARGET_SUBREDDIT"].isin(exclude)]
    if subs is not None:
        w = w[w["SOURCE_SUBREDDIT"].isin(set(subs))]
    cs, ct = w["SOURCE_SUBREDDIT"].map(cluster_of), w["TARGET_SUBREDDIT"].map(cluster_of)
    keep = (cs.notna() & ct.notna()).to_numpy()
    out = (pd.DataFrame({"kind": np.where(cs[keep].to_numpy() == ct[keep].to_numpy(), "within", "between"),
                         "rel_week": _relative_week(w["TIMESTAMP"][keep], T).to_numpy(),
                         "neg": w["LINK_SENTIMENT"][keep].eq(-1).to_numpy()})
             .groupby(["kind", "rel_week"]).agg(links=("neg", "size"), neg=("neg", "sum")))
    out["neg_share"] = out["neg"] / out["links"]
    return out

def sensitivity_grid(links: pd.DataFrame, banned: str, ban_date, also_banned=(), min_links=(1, 2, 5),
                     floors=(2, 4, 8), cluster_options: dict | None = None, scope: str = "sent") -> pd.DataFrame:
    """DiD estimate for every combination of eligibility threshold, activity floor and
    control-matching option (`cluster_options` maps a label to a cluster_of Series or None)."""
    cluster_options = cluster_options or {"any cluster": None}
    rows = []
    for m in min_links:
        for floor in floors:
            for label, cl in cluster_options.items():
                d = ban_design(links, banned, ban_date, also_banned, min_links=m,
                               min_active_weeks=floor, cluster_of=cl, scope=scope)
                r = did_estimate(d["panel"], d["exposed"])
                rows.append({"min links with banned": m, "min active pre-weeks": floor, "controls": label,
                             **{k: r[k] for k in ["treated subs", "control subs", "beta", "ci_low", "ci_high", "p"]}})
    return pd.DataFrame(rows).set_index(["min links with banned", "min active pre-weeks", "controls"])


def prepost_table(weekly: pd.DataFrame, by=()) -> pd.DataFrame:
    """Pool a weekly table (with 'rel_week', 'links', 'neg' in index or columns) into
    before (rel_week < 0) and after the ban, optionally split by the columns in `by`."""
    w = weekly.reset_index()
    w["period"] = np.where(w["rel_week"] < 0, "before", "after")
    g = w.groupby([*by, "period"])[["links", "neg"]].sum()
    g["neg_share"] = g["neg"] / g["links"]
    return g.unstack("period").reindex(columns=["before", "after"], level=1)


# ==========================================================================
# Reframe: triggers, reactors, feuds
# --------------------------------------------------------------------------
# A negative link S -> T is read as "S reacts negatively to something T did":
# the negativity is expressed by the source; the target is what provoked it.
# ==========================================================================

# --------------------------------------------------------------------------
# Step 0: loading and text features
# --------------------------------------------------------------------------
DEFAULT_PROPERTIES = ("vader_neg", "vader_compound", "LIWC_Anger", "LIWC_Swear", "LIWC_Negemo")


def load_links(data_dir) -> pd.DataFrame:
    """Read the body and title hyperlink files, stack them (`fuse_og_datasets`, which adds
    HYPERLINK_LOCATION) and add DAY and WEEK columns (start of the day / ISO week)."""
    data_dir = Path(data_dir)

    def read(name):
        return pd.read_csv(data_dir / name, sep="\t", parse_dates=["TIMESTAMP"])

    links = fuse_og_datasets(read("soc-redditHyperlinks-body.tsv"), read("soc-redditHyperlinks-title.tsv"))
    links["DAY"] = links["TIMESTAMP"].dt.floor("D")
    links["WEEK"] = links["TIMESTAMP"].dt.to_period("W").dt.start_time
    return links


def parse_properties(links: pd.DataFrame, names=DEFAULT_PROPERTIES, chunk: int = 200_000) -> pd.DataFrame:
    """Extract selected text features from the PROPERTIES column (86 comma-separated floats,
    named by PROPERTY_NAMES). The strings are parsed by pandas' C reader in chunks and only
    the requested columns are kept, so the full 86-column table is never built.
    Returns a float32 frame aligned with `links.index`."""
    names = list(names)
    unknown = [n for n in names if n not in PROPERTY_NAMES]
    if unknown:
        raise ValueError(f"unknown property names: {unknown}")
    idx = [PROPERTY_NAMES.index(n) for n in names]
    col = links["PROPERTIES"].astype(str)
    parts = []
    for start in range(0, len(col), chunk):
        text = "\n".join(col.iloc[start:start + chunk])
        parts.append(pd.read_csv(io.StringIO(text), header=None, usecols=idx, dtype=np.float32))
    out = pd.concat(parts, ignore_index=True).rename(columns=dict(zip(idx, names)))[names]
    if len(out) != len(links):
        raise ValueError(f"parsed {len(out)} rows for {len(links)} links")
    out.index = links.index
    return out


# --------------------------------------------------------------------------
# Step 1a: out- and in-negativity per subreddit (rates, smoothed, tested)
# --------------------------------------------------------------------------
def beta_prior_mom(k, n, min_n: int = 20) -> tuple[float, float]:
    """Method-of-moments Beta(alpha, beta) prior for the shares k/n, fitted on units with
    n >= `min_n` (small units would inflate the variance with binomial noise)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    keep = n >= min_n
    p = k[keep] / n[keep]
    m, v = p.mean(), p.var()
    common = m * (1 - m) / v - 1 if v > 0 else np.inf
    if not np.isfinite(common) or common <= 0:
        common = 1.0 / max(m * (1 - m), 1e-9)       # fallback: weak prior around the mean
    return m * common, (1 - m) * common


def smoothed_share(k, n, alpha: float, beta: float):
    """Posterior mean (k + alpha) / (n + alpha + beta): pulled to the prior mean when n is small."""
    return (np.asarray(k, float) + alpha) / (np.asarray(n, float) + alpha + beta)


def _bh(p) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def negativity_profile(links: pd.DataFrame, neg: pd.Series | None = None, min_n_prior: int = 20) -> pd.DataFrame:
    """`subreddit_table` plus, for each direction d in {out, in}:
    - neg_{d}_share_smooth: Beta-smoothed negative share (%), prior fitted on subreddits with
      >= `min_n_prior` links in that direction (see README, "Measuring negativity");
    - p_{d}: one-sided binomial p-value of 'share above the global negative rate'.
    Also neg_out_per_activity = neg_out / (out + in). The global rate and the priors are
    stored in `.attrs`. Multiple-testing correction is done in `assign_roles`."""
    from scipy import stats
    t = subreddit_table(links, neg)
    p0 = t["neg_out"].sum() / t["out"].sum()
    t.attrs["global_rate"] = p0
    for d in ("out", "in"):
        k, n = t[f"neg_{d}"].to_numpy(), t[d].to_numpy()
        a, b = beta_prior_mom(k, n, min_n_prior)
        t.attrs[f"prior_{d}"] = (a, b)
        t[f"neg_{d}_share_smooth"] = 100 * smoothed_share(k, n, a, b)
        p = np.full(len(t), np.nan)
        has = n > 0
        p[has] = stats.binom.sf(k[has] - 1, n[has], p0)
        t[f"p_{d}"] = p
    t["neg_out_per_activity"] = t["neg_out"] / t["total"]
    return t


# --------------------------------------------------------------------------
# Step 1b: concentration (Gini, Lorenz, top-x % shares)
# --------------------------------------------------------------------------
def gini(x) -> float:
    """Gini coefficient of non-negative values (0 = equal, (n-1)/n = one unit holds everything)."""
    x = np.sort(np.asarray(x, float))
    n, s = len(x), x.sum()
    if n == 0 or s == 0:
        return np.nan
    return float(2 * np.sum(np.arange(1, n + 1) * x) / (n * s) - (n + 1) / n)


def lorenz_curve(x) -> tuple[np.ndarray, np.ndarray]:
    """Lorenz curve: cumulative share of units (smallest first) vs cumulative share of the total."""
    x = np.sort(np.asarray(x, float))
    return np.linspace(0, 1, len(x) + 1), np.concatenate([[0], np.cumsum(x) / x.sum()])


def top_share(x, frac: float) -> float:
    """Share of the total held by the top `frac` of units (at least one unit)."""
    x = np.sort(np.asarray(x, float))[::-1]
    k = max(1, int(np.ceil(frac * len(x))))
    return float(x[:k].sum() / x.sum())


def concentration_table(profile: pd.DataFrame, cols=("neg_out", "out", "neg_in", "in")) -> pd.DataFrame:
    """Concentration of each count over subreddits. The population for neg_out and out is every
    subreddit that sent >= 1 link (for neg_in and in: received >= 1 link), so negative and all
    links are compared on the same population."""
    rows = {}
    for c in cols:
        base = _base_column(c)
        x = profile.loc[profile[base] > 0, c]
        xs = np.sort(x.to_numpy(float))[::-1]
        rows[c] = {"population": f"{base} >= 1", "subreddits": len(x), "total": int(x.sum()),
                   "subreddits with >= 1": int((x > 0).sum()), "gini": round(gini(x), 3),
                   "top 0.1 % share": round(top_share(x, 0.001), 3), "top 1 % share": round(top_share(x, 0.01), 3),
                   "top 10 % share": round(top_share(x, 0.10), 3),
                   "subreddits holding 50 %": int(np.searchsorted(np.cumsum(xs) / xs.sum(), 0.5) + 1)}
    return pd.DataFrame(rows).T


def plot_lorenz(profile: pd.DataFrame, panels: dict | None = None, figsize=(11, 4)):
    """Concentration curves: share of links held by the top x % of subreddits (x on a log
    scale, so the top 1 % is readable). One panel per direction, negative vs all links."""
    panels = panels or {"links sent": ("out", "neg_out"), "links received": ("in", "neg_in")}
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (title, (base, negc)) in zip(axes, panels.items()):
        pop = profile[profile[base] > 0]
        for c, label, color in [(base, "all links", SERIES_COLORS["blue"]), (negc, "negative links", SERIES_COLORS["orange"])]:
            xs = np.sort(pop[c].to_numpy(float))[::-1]
            frac = np.arange(1, len(xs) + 1) / len(xs)
            ax.plot(frac, np.cumsum(xs) / xs.sum(), color=color, lw=2, label=label)
        ax.axvline(0.01, color="black", ls=":", lw=1)
        ax.text(0.0105, 0.03, "top 1 %", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(1 / len(pop), 1)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("top share of subreddits (log scale)")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("cumulative share of links")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Step 1c: roles (reactors, triggers, both)
# --------------------------------------------------------------------------
# Colours: the first three slots of the validated categorical palette (blue, orange, aqua),
# which stay distinguishable for colour-blind readers on scatter plots, plus a recessive grey.
SERIES_COLORS = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "grey": "#9a9a94"}
ROLE_COLORS = {"reactor": SERIES_COLORS["orange"], "trigger": SERIES_COLORS["blue"],
               "both": SERIES_COLORS["aqua"], "neither": "#c8c8c2"}


def assign_roles(profile: pd.DataFrame, min_links: int = 50, q: float = 0.05, min_ratio: float = 1.5) -> pd.DataFrame:
    """Label subreddits by where their negativity sits:
    - reactor: sends a share of negative links significantly above the global rate;
    - trigger: receives a share of negative links significantly above the global rate;
    - both:    meets both conditions; neither: has >= `min_links` in some direction but no flag;
    - too few links: fewer than `min_links` links in both directions.
    'Significantly above' = BH q-value < `q` among subreddits with >= `min_links` links in that
    direction AND a smoothed share >= `min_ratio` x the global rate (so that a tiny excess
    is not flagged just because a subreddit is huge)."""
    t = profile.copy()
    p0 = 100 * t.attrs["global_rate"]
    flag = {}
    for d in ("out", "in"):
        elig = (t[d] >= min_links).to_numpy()
        qv = np.full(len(t), np.nan)
        qv[elig] = _bh(t.loc[elig, f"p_{d}"])
        t[f"q_{d}"] = qv
        flag[d] = elig & (qv < q) & (t[f"neg_{d}_share_smooth"].to_numpy() >= min_ratio * p0)
        t[f"eligible_{d}"] = elig
    any_elig = t["eligible_out"] | t["eligible_in"]
    t["role"] = np.select([flag["out"] & flag["in"], flag["out"], flag["in"], any_elig],
                          ["both", "reactor", "trigger", "neither"], "too few links")
    return t


def plot_roles(roles: pd.DataFrame, n_labels: int = 8, figsize=(9, 7), min_links: int = 100):
    """Smoothed negative share sent (x) vs received (y). Only subreddits with >= `min_links`
    links in BOTH directions are drawn: they are the only ones tested as reactor AND as trigger,
    so every colour can be read from the position. Point size grows with log activity."""
    t = roles[(roles["role"] != "too few links") & (roles["out"] >= min_links) & (roles["in"] >= min_links)]
    fig, ax = plt.subplots(figsize=figsize)
    for role in ["neither", "trigger", "reactor", "both"]:
        r = t[t["role"] == role]
        ax.scatter(r["neg_out_share_smooth"], r["neg_in_share_smooth"], s=4 + 6 * np.log1p(r["total"]),
                   color=ROLE_COLORS[role], alpha=0.35 if role == "neither" else 0.75,
                   edgecolors="none", label=f"{role} ({len(r)})")
    label = pd.concat([
        t[t["role"].isin(["reactor", "both"])].nlargest(n_labels, "neg_out"),
        t[t["role"].isin(["trigger", "both"])].nlargest(n_labels, "neg_in"),
    ])
    for name, row in label[~label.index.duplicated()].iterrows():
        ax.annotate(name, (row["neg_out_share_smooth"], row["neg_in_share_smooth"]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("negative share of links sent (%, smoothed)")
    ax.set_ylabel("negative share of links received (%, smoothed)")
    ax.set_title(f"{len(t):,} subreddits with at least {min_links} links sent and {min_links} received", fontsize=10)
    ax.legend(title="role", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Step 1d: pairs, feuds and reciprocity of negativity
# --------------------------------------------------------------------------
def pair_table(links: pd.DataFrame, neg: pd.Series | None = None) -> pd.DataFrame:
    """One row per directed pair (source, target): number of links and negative links."""
    neg = links["LINK_SENTIMENT"].eq(-1) if neg is None else neg.reindex(links.index).fillna(False).astype(bool)
    d = pd.DataFrame({"source": links["SOURCE_SUBREDDIT"].to_numpy(), "target": links["TARGET_SUBREDDIT"].to_numpy(),
                      "neg": neg.to_numpy()})
    out = d.groupby(["source", "target"], observed=True).agg(links=("neg", "size"), neg=("neg", "sum"))
    out["neg"] = out["neg"].astype(int)
    return out


def feud_pairs(pairs: pd.DataFrame, min_neg: int = 3) -> pd.DataFrame:
    """Unordered pairs {A, B} with >= `min_neg` negative links in BOTH directions, ranked by the
    smaller of the two negative counts (a one-sided attack cannot rank high)."""
    rev = pairs[["links", "neg"]].copy()
    rev.index = rev.index.swaplevel()
    rev.index.names = pairs.index.names
    both = pairs[["links", "neg"]].join(rev, rsuffix="_back", how="inner")
    a, b = both.index.get_level_values(0), both.index.get_level_values(1)
    both = both[np.asarray(a.astype(str) < b.astype(str))]
    both = both[(both["neg"] >= min_neg) & (both["neg_back"] >= min_neg)]
    out = pd.DataFrame({
        "neg A->B": both["neg"], "links A->B": both["links"], "neg share A->B (%)": 100 * both["neg"] / both["links"],
        "neg B->A": both["neg_back"], "links B->A": both["links_back"],
        "neg share B->A (%)": 100 * both["neg_back"] / both["links_back"],
    })
    out["min neg"] = np.minimum(out["neg A->B"], out["neg B->A"])
    out.index.names = ["A", "B"]
    return out.sort_values(["min neg", "neg A->B"], ascending=False).round(1)


def negative_reciprocity(pairs: pd.DataFrame, n_iter: int = 200, seed: int = 0) -> pd.Series:
    """Is negativity returned? Among directed pairs A->B with >= 1 negative link, the share where
    B->A also has >= 1 negative link, compared with
    (a) the same share among pairs A->B whose links are all non-negative, and
    (b) a null that shuffles the targets of the negative edges (keeps every subreddit's number
        of negative out- and in-edges; self-loops and duplicate edges are dropped).
    """
    rng = np.random.default_rng(seed)
    src = pairs.index.get_level_values(0).astype(str).to_numpy()
    tgt = pairs.index.get_level_values(1).astype(str).to_numpy()
    codes, uniques = pd.factorize(np.concatenate([src, tgt]))
    s, t = codes[:len(src)].astype(np.int64), codes[len(src):].astype(np.int64)
    N = np.int64(len(uniques))
    is_neg = (pairs["neg"] > 0).to_numpy()

    neg_codes = np.unique(s[is_neg] * N + t[is_neg])
    observed = np.isin(t[is_neg] * N + s[is_neg], neg_codes).mean()
    pos_only = np.isin(t[~is_neg] * N + s[~is_neg], neg_codes).mean()

    ns, nt = s[is_neg], t[is_neg]
    null = np.empty(n_iter)
    for i in range(n_iter):
        pt = rng.permutation(nt)
        ok = ns != pt
        c = np.unique(ns[ok] * N + pt[ok])
        null[i] = np.isin((c % N) * N + c // N, c).mean()
    return pd.Series({
        "negative directed pairs": int(is_neg.sum()),
        "P(B->A negative | A->B negative)": observed,
        "P(B->A negative | A->B only non-negative)": pos_only,
        "null mean (shuffled targets)": null.mean(),
        "null sd": null.std(ddof=1),
        "z vs null": (observed - null.mean()) / null.std(ddof=1),
        "empirical p vs null": (1 + (null >= observed).sum()) / (n_iter + 1),
    })


# --------------------------------------------------------------------------
# Step 1e: embedding distance between source and target
# --------------------------------------------------------------------------
def pair_cosine_distance(pairs: pd.DataFrame, emb: pd.DataFrame, chunk: int = 200_000) -> pd.Series:
    """Cosine distance (1 - cosine similarity) between the embeddings of the source and the
    target of each directed pair (index of `pair_table`). NaN when either has no embedding.
    Computed on distinct pairs, in float32 and in chunks, to keep memory low."""
    X = normalize(_embedding_matrix(emb), norm="l2").astype(np.float32)
    row = pd.Series(np.arange(len(emb)), index=emb[ID_COL].to_numpy())
    row = row[~row.index.duplicated()]
    si = row.reindex(pairs.index.get_level_values(0).astype(str)).to_numpy()
    ti = row.reindex(pairs.index.get_level_values(1).astype(str)).to_numpy()
    ok = ~(np.isnan(si) | np.isnan(ti))
    si, ti = si[ok].astype(np.int64), ti[ok].astype(np.int64)
    d = np.empty(len(si), dtype=np.float32)
    for start in range(0, len(si), chunk):
        sl = slice(start, start + chunk)
        d[sl] = 1 - np.einsum("ij,ij->i", X[si[sl]], X[ti[sl]])
    out = np.full(len(pairs), np.nan, dtype=np.float32)
    out[ok] = d
    return pd.Series(out, index=pairs.index, name="distance")


def _weighted_median(x, w) -> float:
    order = np.argsort(x)
    x, cw = np.asarray(x)[order], np.cumsum(np.asarray(w, float)[order])
    return float(x[np.searchsorted(cw, cw[-1] / 2)])


def _cluster_boot_diff(dist, w_a, w_b, cluster, n_boot: int = 1000, seed: int = 0):
    """Bootstrap CI of (weighted mean of dist with weights w_a) - (same with w_b), resampling
    clusters (source subreddits) with replacement, because links of one source are not independent."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(cluster)
    k = len(uniq)
    sums = np.vstack([np.bincount(codes, weights=v, minlength=k)
                      for v in (dist * w_a, w_a, dist * w_b, w_b)])
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        c = np.bincount(rng.integers(0, k, k), minlength=k)
        sa, na, sb, nb = sums @ c
        diffs[i] = sa / na - sb / nb
    return np.percentile(diffs, [2.5, 97.5])


def distance_by_sign(pairs: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Compare source-target embedding distance of negative and non-negative links.
    `pairs` is a `pair_table` with a 'distance' column; pairs without a distance are dropped.
    unit = 'link': every link counts (a pair weighs as many links as it has of that sign);
    unit = 'pair': distinct pairs, negative = >= 1 negative link, non-negative = none.
    The difference of means has a 95 % CI from a bootstrap over source subreddits;
    the Mann-Whitney p-value treats units as independent and is only indicative."""
    from scipy import stats
    p = pairs.dropna(subset=["distance"])
    dist = p["distance"].to_numpy(float)
    src = p.index.get_level_values(0).to_numpy()
    neg_n = p["neg"].to_numpy(float)
    pos_n = (p["links"] - p["neg"]).to_numpy(float)
    weights = {"link": (neg_n, pos_n), "pair": ((neg_n > 0).astype(float), (neg_n == 0).astype(float))}
    rows = []
    for unit, (wn, wp) in weights.items():
        lo, hi = _cluster_boot_diff(dist, wn, wp, src, n_boot, seed)
        xn = np.repeat(dist, wn.astype(int))
        xp = np.repeat(dist, wp.astype(int))
        rows.append({"unit": unit, "n negative": len(xn), "n non-negative": len(xp),
                     "median, negative": _weighted_median(dist, wn), "median, non-negative": _weighted_median(dist, wp),
                     "mean, negative": xn.mean(), "mean, non-negative": xp.mean(),
                     "mean difference": xn.mean() - xp.mean(), "CI low (source bootstrap)": lo,
                     "CI high (source bootstrap)": hi,
                     "Mann-Whitney p": stats.mannwhitneyu(xn, xp).pvalue})
    return pd.DataFrame(rows).set_index("unit")


def within_source_distance_gap(pairs: pd.DataFrame, min_each: int = 5) -> pd.DataFrame:
    """For each source with >= `min_each` negative and >= `min_each` non-negative links (with a
    known distance): mean distance of its negative links minus that of its non-negative links.
    This holds the source fixed, so it is not driven by which subreddits tend to be negative."""
    p = pairs.dropna(subset=["distance"]).copy()
    p["pos"] = p["links"] - p["neg"]
    p["d_neg"] = p["distance"] * p["neg"]
    p["d_pos"] = p["distance"] * p["pos"]
    g = p.groupby(level=0, observed=True)[["neg", "pos", "d_neg", "d_pos"]].sum()
    g = g[(g["neg"] >= min_each) & (g["pos"] >= min_each)]
    out = pd.DataFrame({"neg links": g["neg"], "non-neg links": g["pos"],
                        "mean dist, negative": g["d_neg"] / g["neg"], "mean dist, non-negative": g["d_pos"] / g["pos"]})
    out["gap"] = out["mean dist, negative"] - out["mean dist, non-negative"]
    return out


def summarize_gap(gaps: pd.DataFrame) -> pd.Series:
    """Summary of `within_source_distance_gap`, with a Wilcoxon signed-rank test (median gap = 0)."""
    from scipy import stats
    g = gaps["gap"]
    return pd.Series({"sources": len(g), "median gap": g.median(), "mean gap": g.mean(),
                      "share of sources with gap > 0": (g > 0).mean(),
                      "Wilcoxon p": stats.wilcoxon(g).pvalue})


def random_pair_baseline(emb: pd.DataFrame, links: pd.DataFrame, n: int = 200_000, mode: str = "activity",
                         seed: int = 0) -> np.ndarray:
    """Cosine distances of random (source, target) pairs: the distance expected if links
    ignored who is similar to whom.
    mode="activity": the source is the source of a random link and the target the target of
    another random link, so busy subreddits are drawn as often as they link (the fair
    reference for link-level distances).
    mode="uniform": both ends drawn uniformly from the subreddits in `links` (dominated by
    the many tiny subreddits). Pairs without embeddings or with source == target are dropped."""
    if mode not in {"activity", "uniform"}:
        raise ValueError("mode must be 'activity' or 'uniform'")
    rng = np.random.default_rng(seed)
    if mode == "activity":
        s = links["SOURCE_SUBREDDIT"].to_numpy()[rng.integers(0, len(links), n)]
        t = links["TARGET_SUBREDDIT"].to_numpy()[rng.integers(0, len(links), n)]
    else:
        subs = pd.unique(pd.concat([links["SOURCE_SUBREDDIT"], links["TARGET_SUBREDDIT"]]).astype(str))
        s, t = subs[rng.integers(0, len(subs), n)], subs[rng.integers(0, len(subs), n)]
    fake = pd.DataFrame({"links": 1, "neg": 0}, index=pd.MultiIndex.from_arrays([s, t]))
    d = pair_cosine_distance(fake, emb).to_numpy()
    return d[~np.isnan(d) & (s != t)]


def plot_distance_by_sign(pairs: pd.DataFrame, baseline: np.ndarray | None = None, bins: int = 60, figsize=(9, 4)):
    """Distribution of source-target embedding distance for negative and non-negative links
    (link-weighted), with the random-pair baseline if given."""
    p = pairs.dropna(subset=["distance"])
    dist = p["distance"].to_numpy(float)
    every = np.concatenate([dist, baseline]) if baseline is not None else dist
    edges = np.linspace(min(0.0, dist.min()), np.quantile(every, 0.999), bins + 1)   # drop the empty far tail
    fig, ax = plt.subplots(figsize=figsize)
    for w, label, color in [((p["links"] - p["neg"]).to_numpy(float), "non-negative links", SERIES_COLORS["blue"]),
                            (p["neg"].to_numpy(float), "negative links", SERIES_COLORS["orange"])]:
        h, _ = np.histogram(dist, bins=edges, weights=w, density=True)
        ax.stairs(h, edges, lw=2, color=color, label=f"{label} (median {_weighted_median(dist, w):.2f})")
    if baseline is not None:
        h, _ = np.histogram(baseline, bins=edges, density=True)
        ax.stairs(h, edges, lw=1.5, ls="--", color=SERIES_COLORS["grey"], label=f"random pairs (median {np.median(baseline):.2f})")
    ax.set_xlabel("cosine distance between source and target embeddings")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ==========================================================================
# Step 2: what triggers negativity? Pile-on events
# --------------------------------------------------------------------------
# A pile-on is a week in which a target suddenly receives far more negative
# links than its own recent baseline, from several source communities.
# ==========================================================================

# Every dated event in this file (including the ones commented out of EVENTS to keep
# the plots readable), used only to match pile-ons to the nearest real-world event.
ALL_EVENTS = {
    **EVENTS, **MODERATION_EVENTS,
    "Ukraine: MH17 shot down": "2014-07-17",
    "Gamergate begins": "2014-08-27",
    "The Fappening leak": "2014-08-31",
    "Trump announces candidacy": "2015-06-16",
    "Charleston church shooting": "2015-06-17",
    "Victoria Taylor fired / blackout": "2015-07-02",
    "Pao apologises": "2015-07-06",
    "Huffman previews quarantine": "2015-07-29",
    "San Bernardino shooting": "2015-12-02",
    "Orlando Pulse shooting": "2016-06-12",
    "Dallas police shooting": "2016-07-07",
    "DNC email leak": "2016-07-22",
    "Women's March": "2017-01-21",
    "Travel ban executive order": "2017-01-27",
    "r/altright banned": "2017-02-01",
}


def target_week_series(links: pd.DataFrame, min_neg: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weekly incoming negative links and weekly incoming links (all signs), as
    targets x weeks tables with empty weeks filled with 0. Only targets that receive at
    least `min_neg` negative links in some week are kept (no other target can burst)."""
    weeks = pd.date_range(links["WEEK"].min(), links["WEEK"].max(), freq="7D")
    neg = links["LINK_SENTIMENT"].eq(-1)
    negw = links[neg].groupby(["TARGET_SUBREDDIT", "WEEK"], observed=True).size().unstack(fill_value=0)
    negw = negw[negw.max(axis=1) >= min_neg].reindex(columns=weeks, fill_value=0)
    sub = links[links["TARGET_SUBREDDIT"].isin(negw.index)]
    allw = (sub.groupby(["TARGET_SUBREDDIT", "WEEK"], observed=True).size().unstack(fill_value=0)
            .reindex(index=negw.index, columns=weeks, fill_value=0))
    return negw, allw


def detect_bursts(negw: pd.DataFrame, allw: pd.DataFrame, window: int = 8, min_history: int = 4,
                  z: float = 3.0, min_neg: int = 5, share_check: bool = True) -> pd.DataFrame:
    """Flag target-weeks whose incoming negative links jump above the target's own recent past.

    Baseline: mean and sd of the previous `window` weeks (current week excluded, at least
    `min_history` weeks). A week is flagged when
      z = (x - mean) / max(sd, sqrt(mean), 1) >= `z`   (the floor stops 1-2 links from counting),
      x >= `min_neg`, and
      (if `share_check`) the negative share of incoming links that week is above the
      baseline share, so that the burst is one of negativity, not just of attention.
    Returns one row per flagged (target, week)."""
    X, A = negw.T.astype(float), allw.T.astype(float)            # weeks x targets
    prevX, prevA = X.shift(1), A.shift(1)
    mean = prevX.rolling(window, min_periods=min_history).mean()
    sd = prevX.rolling(window, min_periods=min_history).std()
    scale = np.maximum(np.maximum(sd.fillna(0), np.sqrt(mean.fillna(0))), 1.0)
    zs = (X - mean) / scale
    base_neg = prevX.rolling(window, min_periods=min_history).sum()
    base_all = prevA.rolling(window, min_periods=min_history).sum()
    base_share = (base_neg / base_all.where(base_all > 0)).fillna(0)
    share = X / A.where(A > 0)
    flag = (zs >= z) & (X >= min_neg) & mean.notna()
    if share_check:
        flag &= share > base_share
    cols = {"neg": X, "links": A, "baseline_mean": mean, "baseline_sd": sd, "z": zs,
            "neg_share": share, "baseline_share": base_share, "baseline_links": base_all}
    fs = flag.stack()
    sel = fs.index[fs.to_numpy(dtype=bool)]                       # flagged (week, target) cells
    out = pd.DataFrame({k: v.stack().reindex(sel) for k, v in cols.items()}, index=sel)
    out.index.names = ["week", "target"]
    return out.reset_index().sort_values(["target", "week"]).reset_index(drop=True)


def burst_episodes(bursts: pd.DataFrame, gap: int = 1) -> pd.DataFrame:
    """Merge flagged weeks of the same target into episodes (a gap of up to `gap` unflagged
    weeks is bridged). One row per episode: start / end week (start of the last flagged week),
    flagged weeks, peak week, peak negative links, baseline mean before the episode, max z."""
    b = bursts.sort_values(["target", "week"])
    new = (b["target"] != b["target"].shift()) | ((b["week"] - b["week"].shift()) > pd.Timedelta(weeks=gap + 1))
    b = b.assign(episode=new.cumsum() - 1)
    g = b.groupby("episode")
    ep = pd.DataFrame({
        "target": g["target"].first(), "start": g["week"].min(), "end": g["week"].max(),
        "flagged_weeks": g.size(), "peak_week": b.loc[g["neg"].idxmax(), "week"].to_numpy(),
        "peak_neg": g["neg"].max(), "baseline_mean": g["baseline_mean"].first(),
        "baseline_share": g["baseline_share"].first(), "new_target": g["baseline_links"].first().eq(0),
        "max_z": g["z"].max(),
    })
    return ep


def describe_episodes(episodes: pd.DataFrame, links: pd.DataFrame, roles: pd.DataFrame | None = None,
                      min_sources: int = 3, max_top_share: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Describe each episode from its negative links (window = start .. end + 7 days):
    negative links, excess over the baseline, distinct sources, top source and its share,
    share sent by Step 1 reactors / 'both' (if `roles` is given), negative share in the
    window, duration (days between the first and last day above the baseline daily rate),
    peak-day share and half-life (days from the peak day until the daily count first falls
    to half the peak's excess over the baseline), and the kind:
    'pile-on' (>= `min_sources` sources and top source < `max_top_share`) or 'single attacker'.
    Returns (episodes with these columns, participants: episode x source x negative links)."""
    neg = links[links["LINK_SENTIMENT"] == -1]
    by_target = dict(tuple(neg.groupby("TARGET_SUBREDDIT", observed=True)))
    all_in = links.groupby(["TARGET_SUBREDDIT", "WEEK"], observed=True).size()
    reactive = set(roles.index[roles["role"].isin(["reactor", "both"])]) if roles is not None else set()
    rows, parts = [], []
    for eid, ep in episodes.iterrows():
        lo, hi = ep["start"], ep["end"] + pd.Timedelta(days=7)
        w = by_target[ep["target"]]
        w = w[(w["TIMESTAMP"] >= lo) & (w["TIMESTAMP"] < hi)]
        n_weeks = (hi - lo).days / 7
        src = w["SOURCE_SUBREDDIT"].value_counts()
        parts.append(pd.DataFrame({"episode": eid, "source": src.index, "neg_links": src.to_numpy()}))
        daily = w.groupby(w["TIMESTAMP"].dt.floor("D")).size().reindex(pd.date_range(lo, hi - pd.Timedelta(days=1)), fill_value=0)
        base_day = ep["baseline_mean"] / 7
        above = daily.index[daily > base_day]
        peak_day = daily.idxmax()
        half = base_day + 0.5 * (daily.max() - base_day)
        after = daily[daily.index > peak_day]
        below = after.index[after <= half]
        weeks_in = pd.date_range(lo, ep["end"], freq="7D")
        n_in = sum(all_in.get((ep["target"], wk), 0) for wk in weeks_in)
        rows.append({
            "neg_links": len(w), "excess": len(w) - ep["baseline_mean"] * n_weeks,
            "sources": len(src), "top_source": src.index[0], "top_source_share": src.iloc[0] / len(w),
            "reactor_share": w["SOURCE_SUBREDDIT"].isin(reactive).mean() if roles is not None else np.nan,
            "neg_share": len(w) / n_in if n_in else np.nan,
            "duration_days": (above.max() - above.min()).days + 1 if len(above) else 0,
            "peak_day": peak_day, "peak_day_share": daily.max() / len(w),
            "half_life_days": (below[0] - peak_day).days if len(below) else np.nan,
        })
    desc = pd.concat([episodes, pd.DataFrame(rows, index=episodes.index)], axis=1)
    desc["kind"] = np.where((desc["sources"] >= min_sources) & (desc["top_source_share"] < max_top_share),
                            "pile-on", "single attacker")
    if roles is not None:
        desc["target_role"] = desc["target"].map(roles["role"]).fillna("too few links")
    return desc, pd.concat(parts, ignore_index=True)


def recurring_sources(participants: pd.DataFrame, desc: pd.DataFrame, roles: pd.DataFrame | None = None,
                      min_links: int = 2, kind: str | None = "pile-on") -> pd.DataFrame:
    """How many episodes (of `kind`, or all) each source joined with >= `min_links` negative
    links, with the source's Step 1 role."""
    p = participants[participants["neg_links"] >= min_links]
    if kind is not None:
        p = p[p["episode"].isin(desc.index[desc["kind"] == kind])]
    out = p.groupby("source").agg(episodes=("episode", "nunique"), neg_links=("neg_links", "sum"))
    if roles is not None:
        out["role"] = out.index.map(roles["role"]).fillna("too few links")
    return out.sort_values(["episodes", "neg_links"], ascending=False)


def reddit_url(post_id: str) -> str:
    """Link to a post from its SNAP POST_ID. About 90 % of the IDs are the 6-character reddit
    id followed by an 's'; the others are the bare 6-character id (which may itself end in 's'),
    so the 's' is only stripped from 7-character IDs."""
    pid = str(post_id)
    return f"https://www.reddit.com/comments/{pid[:-1] if len(pid) == 7 and pid.endswith('s') else pid}"


def episode_posts(episode: pd.Series, links: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """The negative posts of one episode, from its peak day outwards (closest to the peak first),
    with reddit URLs, to look up what the pile-on was about."""
    lo, hi = episode["start"], episode["end"] + pd.Timedelta(days=7)
    w = links[(links["TARGET_SUBREDDIT"] == episode["target"]) & links["LINK_SENTIMENT"].eq(-1)
              & (links["TIMESTAMP"] >= lo) & (links["TIMESTAMP"] < hi)]
    w = w.drop_duplicates("POST_ID").assign(
        dist=(w["TIMESTAMP"] - (episode["peak_day"] + pd.Timedelta(hours=12))).abs())
    w = w.sort_values("dist").head(n)
    return pd.DataFrame({"source": w["SOURCE_SUBREDDIT"], "time": w["TIMESTAMP"], "post_id": w["POST_ID"],
                         "url": w["POST_ID"].map(reddit_url)}).reset_index(drop=True)


def match_events(dates, events: dict | None = None, max_days: int = 14) -> pd.DataFrame:
    """Nearest event (within +-`max_days`) for each date: name and offset in days (date - event)."""
    events = ALL_EVENTS if events is None else events
    ev = pd.Series(pd.to_datetime(list(events.values())), index=list(events.keys())).sort_values()
    rows = []
    for d in pd.to_datetime(pd.Series(dates)):
        off = (d - ev).dt.days
        i = off.abs().idxmin()
        ok = abs(off[i]) <= max_days
        rows.append({"event": i if ok else None, "days after event": int(off[i]) if ok else np.nan})
    return pd.DataFrame(rows)


def plot_pileon_timeline(desc: pd.DataFrame, events: dict | None = None, n_labels: int = 10, figsize=(13, 5)):
    """Every pile-on as a dot at its peak week, height = excess negative links (log scale),
    coloured by the target's Step 1 role; the biggest ones are labelled."""
    fig, ax = plt.subplots(figsize=figsize)
    colors = {**ROLE_COLORS, "too few links": "#c8c8c2"}
    for role in ["too few links", "neither", "reactor", "trigger", "both"]:
        r = desc[desc["target_role"] == role]
        if len(r):
            ax.scatter(r["peak_week"], r["excess"].clip(lower=1), s=10 + 3 * r["sources"],
                       color=colors[role], alpha=0.8, edgecolors="white", linewidths=0.5,
                       label=f"target role: {role} ({len(r)})")
    for _, row in desc.nlargest(n_labels, "excess").iterrows():
        ax.annotate(row["target"], (row["peak_week"], row["excess"]), fontsize=7, xytext=(4, 2),
                    textcoords="offset points")
    ax.set_yscale("log")
    ax.set_ylabel("excess negative links over the baseline")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=5, frameon=False,
              title="dot size = number of sources", title_fontsize=7)
    if events:
        add_events_to_plot(ax, events)
    fig.tight_layout()
    return fig


def plot_episode_daily(desc_rows: pd.DataFrame, links: pd.DataFrame, top_sources: int = 3, pad_days: int = 14,
                       ncols: int = 2, figsize_per=(6.5, 2.8)):
    """Small multiples: daily negative links into each episode's target, from `pad_days` before
    to `pad_days` after the episode, stacked by its top sources (+ 'other')."""
    palette = [SERIES_COLORS["blue"], SERIES_COLORS["orange"], SERIES_COLORS["aqua"]]
    n = len(desc_rows)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize_per[0] * ncols, figsize_per[1] * nrows), squeeze=False)
    for ax, (_, ep) in zip(axes.ravel(), desc_rows.iterrows()):
        lo = ep["start"] - pd.Timedelta(days=pad_days)
        hi = ep["end"] + pd.Timedelta(days=7 + pad_days)
        w = links[(links["TARGET_SUBREDDIT"] == ep["target"]) & links["LINK_SENTIMENT"].eq(-1)
                  & (links["TIMESTAMP"] >= lo) & (links["TIMESTAMP"] < hi)]
        days = pd.date_range(lo, hi - pd.Timedelta(days=1))
        top = w["SOURCE_SUBREDDIT"].value_counts().index[:top_sources]
        grp = w["SOURCE_SUBREDDIT"].where(w["SOURCE_SUBREDDIT"].isin(top), "other")
        tab = (w.groupby([w["TIMESTAMP"].dt.floor("D"), grp]).size().unstack(fill_value=0)
               .reindex(index=days, fill_value=0).reindex(columns=[*top, "other"], fill_value=0))
        bottom = np.zeros(len(tab))
        for c, color in zip(tab.columns, palette[:len(top)] + ["#b4b4ae"]):
            ax.bar(tab.index, tab[c], bottom=bottom, width=0.85, color=color, label=c, edgecolor="white", linewidth=0.3)
            bottom += tab[c].to_numpy()
        ax.axvspan(ep["start"], ep["end"] + pd.Timedelta(days=7), color="#eeeeea", zorder=0)
        ax.set_title(f"r/{ep['target']}  ({ep['start']:%Y-%m-%d})", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3, axis="y")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("negative links / day", fontsize=8)
    fig.tight_layout()
    return fig


# ==========================================================================
# Step 3: does negativity actually spread? Chaining, retaliation, carry-over
# --------------------------------------------------------------------------
# Every statistic is compared with null models that keep each source's activity:
#   labels: permute the negative flags among a source's posts in the same block (month);
#   times:  redraw each post's time uniformly inside its (source, block).
# Nulls act on posts (all links of a post share their label and timestamp).
# Caveat: chains are inferred from timing; the data do not say what S reacted to.
# ==========================================================================
_K = np.int64(2 ** 28)               # seconds per entity slot in the sort keys (~8.5 years)
_OFF = np.int64(60 * 86400)          # time offset so that t - delta is never negative
DAY = 86400


def spread_context(links: pd.DataFrame, block: str = "M") -> dict:
    """Integer-coded arrays for the spread tests: subreddit codes, one row per post (source,
    time in seconds, negative flag, primary target, block bounds and group) and one row per
    link (source, target, post)."""
    codes_all, names = pd.factorize(pd.concat([links["SOURCE_SUBREDDIT"], links["TARGET_SUBREDDIT"]],
                                              ignore_index=True).astype(str))
    n = len(links)
    l_src, l_tgt = codes_all[:n].astype(np.int64), codes_all[n:].astype(np.int64)
    l_post, post_ids = pd.factorize(links["POST_ID"])
    first = np.unique(l_post, return_index=True)[1]
    t0 = links["TIMESTAMP"].min().floor("D")
    secs = ((links["TIMESTAMP"] - t0).dt.total_seconds().to_numpy()).astype(np.int64) + _OFF
    neg_l = links["LINK_SENTIMENT"].eq(-1).to_numpy()
    p_src, p_time, p_neg, p_tgt = l_src[first], secs[first], neg_l[first], l_tgt[first]
    if not (np.array_equal(p_src[l_post], l_src) and np.array_equal(p_time[l_post], secs)
            and np.array_equal(p_neg[l_post], neg_l)):
        raise ValueError("a POST_ID has several sources, timestamps or labels")
    per = links["TIMESTAMP"].iloc[first].dt.to_period(block)
    b_start = ((per.dt.start_time - t0).dt.total_seconds().to_numpy()).astype(np.int64) + _OFF
    b_end = ((per.dt.end_time - t0).dt.total_seconds().to_numpy()).astype(np.int64) + _OFF + 1
    b_start, b_end = np.maximum(b_start, secs.min()), np.minimum(b_end, secs.max() + 1)
    group = pd.factorize(pd.MultiIndex.from_arrays([p_src, per.to_numpy()]))[0]
    return {"names": np.asarray(names), "N": np.int64(len(names)), "t0": t0, "block": block,
            "l_src": l_src, "l_tgt": l_tgt, "l_post": l_post,
            "p_src": p_src, "p_tgt": p_tgt, "p_time": p_time, "p_neg": p_neg,
            "p_bstart": b_start, "p_bend": b_end, "p_group": group,
            "p_group_order": np.argsort(group, kind="stable")}


def null_labels(ctx: dict, rng) -> tuple[np.ndarray, np.ndarray]:
    """Permute the negative flags among the posts of each (source, block); times unchanged."""
    g = ctx["p_group"]
    shuffled = np.lexsort((rng.random(len(g)), g))
    neg = np.empty_like(ctx["p_neg"])
    neg[ctx["p_group_order"]] = ctx["p_neg"][shuffled]
    return neg, ctx["p_time"]


def null_times(ctx: dict, rng) -> tuple[np.ndarray, np.ndarray]:
    """Redraw each post's time uniformly inside its (source, block); labels unchanged."""
    span = ctx["p_bend"] - ctx["p_bstart"]
    t = ctx["p_bstart"] + (rng.random(len(span)) * span).astype(np.int64)
    return ctx["p_neg"], t


NULLS = {"labels": null_labels, "times": null_times}


def spread_state(ctx: dict, neg: np.ndarray, time: np.ndarray, post_order: np.ndarray | None = None) -> dict:
    """Sorted keys of the negative links (by target, by source, by ordered pair) and the posts
    sorted by (source, time), for one labelling / timing of the posts."""
    m = neg[ctx["l_post"]]
    s, t, tm = ctx["l_src"][m], ctx["l_tgt"][m], time[ctx["l_post"]][m]
    N = ctx["N"]
    order = np.argsort(tm, kind="stable")
    s, t, tm = s[order], t[order], tm[order]
    st = {"s": s, "t": t, "tm": tm, "N": N,
          "key_tgt": np.sort(t * _K + tm),
          "key_pair": np.sort((s * N + t) * _K + tm)}
    ks = s * _K + tm
    st["src_order"] = np.argsort(ks, kind="stable")
    st["key_src"] = ks[st["src_order"]]
    if post_order is None:
        post_order = np.lexsort((time, ctx["p_src"]))
    st["post_order"] = post_order
    st["p_neg"], st["p_time"], st["p_src"], st["p_tgt"] = neg, time, ctx["p_src"], ctx["p_tgt"]
    return st


def _window_count(keys, ent, tm, delta_s, window):
    q = ent * _K + tm
    if window == "after":                         # (t, t + delta]
        return np.searchsorted(keys, q + delta_s, "right") - np.searchsorted(keys, q, "right")
    return np.searchsorted(keys, q, "left") - np.searchsorted(keys, q - delta_s, "left")   # [t - delta, t)


def chaining_stat(st: dict, delta_days: float, window: str = "after", return_flags: bool = False) -> dict:
    """Share of negative links B -> C that are followed (window='after', within (t, t + delta])
    or preceded ('before', [t - delta, t)) by >= 1 negative link A -> B with A != C."""
    d = np.int64(delta_days * DAY)
    n_all = _window_count(st["key_tgt"], st["s"], st["tm"], d, window)            # anything into B
    n_c = _window_count(st["key_pair"], st["t"] * st["N"] + st["s"], st["tm"], d, window)   # C -> B
    n = n_all - n_c
    out = {"share": float((n > 0).mean()), "mean responses": float(n.mean())}
    if return_flags:
        out["flags"] = n > 0
    return out


def retaliation_stat(st: dict, delta_days: float, window: str = "after", return_flags: bool = False) -> dict:
    """Share of negative links S -> T followed (or preceded) within delta by a negative T -> S."""
    d = np.int64(delta_days * DAY)
    n = _window_count(st["key_pair"], st["t"] * st["N"] + st["s"], st["tm"], d, window)
    out = {"share": float((n > 0).mean()), "mean responses": float(n.mean())}
    if return_flags:
        out["flags"] = n > 0
    return out


def carryover_stat(st: dict, delta_days: float, other_target: bool = False, k_next: int = 1) -> dict:
    """Pairs (post, one of the same source's next `k_next` posts) at most delta apart:
    P(next negative | previous negative) ('share'), P(next negative | previous non-negative),
    the base rate of the next post being negative, and lift = share / base. With
    `other_target`, only pairs whose later post goes to a different (primary) target: spread
    to new targets, not a continued campaign. k_next = 1 compares consecutive posts only;
    k_next = 5 pools each post with each of its next 5 posts (pairs, not posts, are counted)."""
    o = st["post_order"]
    src, tm, neg, tgt = st["p_src"][o], st["p_time"][o], st["p_neg"][o], st["p_tgt"][o]
    prev_l, nxt_l = [], []
    for step in range(1, k_next + 1):
        ok = (src[step:] == src[:-step]) & ((tm[step:] - tm[:-step]) <= delta_days * DAY)
        if other_target:
            ok &= tgt[step:] != tgt[:-step]
        prev_l.append(neg[:-step][ok])
        nxt_l.append(neg[step:][ok])
    prev, nxt = np.concatenate(prev_l), np.concatenate(nxt_l)
    base = nxt.mean()
    p_nn = nxt[prev].mean()
    return {"share": float(p_nn), "P(next neg | prev non-neg)": float(nxt[~prev].mean()),
            "base": float(base), "lift": float(p_nn / base), "pairs": int(len(prev))}


MECHANISMS = {
    "chaining": (chaining_stat, ("after", "before")),
    "retaliation": (retaliation_stat, ("after", "before")),
    "carry-over": (carryover_stat, ("any target", "other target")),
}


def _evaluate(st, specs, carry_k: int = 1):
    out = []
    for mech, variant, delta in specs:
        fn_, _ = MECHANISMS[mech]
        if mech == "carry-over":
            out.append(fn_(st, delta, other_target=(variant == "other target"), k_next=carry_k)["share"])
        else:
            out.append(fn_(st, delta, window=variant)["share"])
    return np.array(out)


def spread_tests(ctx: dict, deltas=(1, 3, 7), nulls=("labels", "times"), mechanisms=None,
                 n_iter: int = 100, seed: int = 0, carry_k: int = 1) -> pd.DataFrame:
    """Observed statistic vs null for every mechanism x variant x delta x null.
    'observed' is the share of negative links followed by a response (chaining, retaliation)
    or P(next post negative | previous negative) (carry-over, over the next `carry_k` posts).
    Each null draw is shared by all statistics. Columns: null mean, 95 % band, ratio
    observed / null mean, z and the empirical one-sided p-value (1 + #null >= observed) / (n_iter + 1)."""
    mechanisms = mechanisms or list(MECHANISMS)
    specs = [(m, v, d) for m in mechanisms for v in MECHANISMS[m][1] for d in deltas]
    base_order = np.lexsort((ctx["p_time"], ctx["p_src"]))
    obs = _evaluate(spread_state(ctx, ctx["p_neg"], ctx["p_time"], base_order), specs, carry_k)
    rows = []
    for null in nulls:
        rng = np.random.default_rng(seed)
        draws = np.empty((n_iter, len(specs)))
        for i in range(n_iter):
            neg, time = NULLS[null](ctx, rng)
            st = spread_state(ctx, neg, time, base_order if null == "labels" else None)
            draws[i] = _evaluate(st, specs, carry_k)
        for j, (m, v, d) in enumerate(specs):
            x = draws[:, j]
            sd = x.std(ddof=1)
            rows.append({"mechanism": m, "variant": v, "delta_days": d, "null": null, "observed": obs[j],
                         "null mean": x.mean(), "null 2.5%": np.percentile(x, 2.5),
                         "null 97.5%": np.percentile(x, 97.5), "ratio": obs[j] / x.mean(),
                         "z": (obs[j] - x.mean()) / sd if sd > 0 else np.nan,
                         "p": (1 + (x >= obs[j]).sum()) / (n_iter + 1)})
    return pd.DataFrame(rows).set_index(["mechanism", "variant", "delta_days", "null"]).sort_index()


def plot_lag_profiles(table: pd.DataFrame, null: str = "labels", figsize=(13, 3.8)):
    """Observed / null-mean ratio against delta (log x), with the 95 % null band turned into a
    ratio band, one panel per mechanism and one line per variant. Ratio 1 = no excess."""
    t = table.xs(null, level="null")
    mechs = list(dict.fromkeys(t.index.get_level_values(0)))
    fig, axes = plt.subplots(1, len(mechs), figsize=figsize, sharey=False)
    for ax, mech in zip(np.atleast_1d(axes), mechs):
        tm = t.loc[mech]
        for (variant, sub), color in zip(tm.groupby(level=0, sort=False),
                                         [SERIES_COLORS["orange"], SERIES_COLORS["blue"]]):
            sub = sub.droplevel(0)
            x = sub.index.to_numpy(float)
            ax.plot(x, sub["ratio"], marker="o", ms=5, lw=2, color=color, label=variant)
            ax.fill_between(x, sub["null 2.5%"] / sub["null mean"], sub["null 97.5%"] / sub["null mean"],
                            color=color, alpha=0.15, lw=0)
        ax.axhline(1, color="black", lw=1)
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{v * 24:.0f} h" if v < 1 else f"{v:g} d" for v in x], fontsize=8)
        ax.set_title(mech)
        ax.set_xlabel("window delta")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel(f"observed / null mean ({null} null)")
    fig.tight_layout()
    return fig


def group_retaliation(ctx: dict, groups: pd.Series, delta_days: float = 3, null: str = "labels",
                      n_iter: int = 50, seed: int = 0) -> pd.DataFrame:
    """Retaliation share by group of the attacked subreddit T (e.g. its Step 1 role), observed
    and under the null (mean over `n_iter` draws)."""
    def by_group(st):
        f = retaliation_stat(st, delta_days, return_flags=True)["flags"]
        g = pd.Series(ctx["names"][st["t"]]).map(groups).fillna("other").to_numpy()
        return pd.DataFrame({"g": g, "f": f}).groupby("g")["f"].agg(["mean", "size"])
    base_order = np.lexsort((ctx["p_time"], ctx["p_src"]))
    obs = by_group(spread_state(ctx, ctx["p_neg"], ctx["p_time"], base_order))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_iter):
        neg, time = NULLS[null](ctx, rng)
        draws.append(by_group(spread_state(ctx, neg, time, base_order if null == "labels" else None))["mean"])
    d = pd.concat(draws, axis=1)
    return pd.DataFrame({"attacks": obs["size"], "observed": obs["mean"], "null mean": d.mean(axis=1),
                         "null 97.5%": d.quantile(0.975, axis=1), "ratio": obs["mean"] / d.mean(axis=1)})


# --------------------------------------------------------------------------
# Step 3: cascade trees of chained negative links
# --------------------------------------------------------------------------
def cascade_forest(st: dict, delta_days: float, max_steps: int = 20) -> dict:
    """Link chained negative links into trees. The parent of a negative link A -> B at t2 is
    the most recent negative link B -> C (C != A) in [t2 - delta, t2): A reacts to B, who was
    reacting to C. Links without such a parent are roots. Arrays follow st's time order."""
    d = np.int64(delta_days * DAY)
    s, t, tm = st["s"], st["t"], st["tm"]
    keys, order = st["key_src"], st["src_order"]
    n = len(s)
    q = t * _K + tm                                 # B's own negative links strictly before t2
    idx = np.searchsorted(keys, q, "left") - 1
    parent = np.full(n, -1, dtype=np.int64)
    pending = np.arange(n)
    for _ in range(max_steps):
        i = idx[pending]
        valid = i >= 0
        cand = np.where(valid, order[np.maximum(i, 0)], 0)
        valid &= (s[cand] == t[pending]) & (tm[cand] >= tm[pending] - d)
        same = valid & (t[cand] == s[pending])      # B -> A is retaliation, not chaining: step back
        good = valid & ~same
        parent[pending[good]] = cand[good]
        pending, idx_next = pending[same], i[same] - 1
        if not len(pending):
            break
        idx[pending] = idx_next
    root = np.arange(n)
    depth = np.zeros(n, dtype=np.int64)
    for i in range(n):                              # parents are earlier, so one pass in time order
        p = parent[i]
        if p >= 0:
            root[i], depth[i] = root[p], depth[p] + 1
    return {"parent": parent, "root": root, "depth": depth}


def cascade_summary(forest: dict) -> dict:
    """Tree sizes and depths of a cascade forest, plus headline numbers."""
    root, depth = forest["root"], forest["depth"]
    sizes = np.bincount(root, minlength=len(root))
    roots = np.flatnonzero(forest["parent"] < 0)
    tree_depth = np.zeros(len(root), dtype=np.int64)
    np.maximum.at(tree_depth, root, depth)
    sizes, tree_depth = sizes[roots], tree_depth[roots]
    return {"sizes": sizes, "depths": tree_depth, "trees": len(roots),
            "share in cascades (size >= 2)": float(sizes[sizes >= 2].sum() / sizes.sum()),
            "mean size": float(sizes.mean()), "largest": int(sizes.max()), "max depth": int(tree_depth.max())}


def cascade_null(ctx: dict, deltas=(1, 3, 7), null: str = "labels", n_iter: int = 50, seed: int = 0) -> dict:
    """Observed cascade summaries and null draws for each delta: {delta: (observed, [null summaries])}."""
    base_order = np.lexsort((ctx["p_time"], ctx["p_src"]))
    st0 = spread_state(ctx, ctx["p_neg"], ctx["p_time"], base_order)
    out = {d: (cascade_summary(cascade_forest(st0, d)), []) for d in deltas}
    rng = np.random.default_rng(seed)
    for _ in range(n_iter):
        neg, time = NULLS[null](ctx, rng)
        st = spread_state(ctx, neg, time, base_order if null == "labels" else None)
        for d in deltas:
            out[d][1].append(cascade_summary(cascade_forest(st, d)))
    return out


def cascade_table(results: dict) -> pd.DataFrame:
    """Headline cascade numbers per delta: observed vs null mean and 95 % band."""
    rows = []
    for d, (obs, nulls) in results.items():
        for k in ["share in cascades (size >= 2)", "mean size", "largest", "max depth"]:
            x = np.array([n[k] for n in nulls], float)
            rows.append({"delta_days": d, "measure": k, "observed": obs[k], "null mean": x.mean(),
                         "null 2.5%": np.percentile(x, 2.5), "null 97.5%": np.percentile(x, 97.5)})
    return pd.DataFrame(rows).set_index(["delta_days", "measure"])


def _ccdf(values, grid):
    v = np.sort(np.asarray(values))
    return 1 - np.searchsorted(v, grid, "left") / len(v)


def plot_cascades(results: dict, figsize_per=(4.2, 3.4)):
    """Per delta: CCDF of tree size (top) and of tree depth (bottom), observed (orange) vs null
    mean (grey line) and 95 % band. Log-log for size."""
    deltas = list(results)
    fig, axes = plt.subplots(2, len(deltas), figsize=(figsize_per[0] * len(deltas), figsize_per[1] * 2), squeeze=False)
    for j, d in enumerate(deltas):
        obs, nulls = results[d]
        for i, key in enumerate(["sizes", "depths"]):
            ax = axes[i, j]
            top = max(obs[key].max(), max(n[key].max() for n in nulls))
            grid = np.unique(np.round(np.logspace(0, np.log10(top + 1), 60))).astype(int) if key == "sizes" \
                else np.arange(0, top + 1)
            nul = np.array([_ccdf(n[key], grid) for n in nulls])
            ax.fill_between(grid, np.percentile(nul, 2.5, axis=0), np.percentile(nul, 97.5, axis=0),
                            color=SERIES_COLORS["grey"], alpha=0.3, lw=0, label="null 95 % band")
            ax.plot(grid, nul.mean(axis=0), color=SERIES_COLORS["grey"], lw=1.5, label="null mean")
            ax.plot(grid, _ccdf(obs[key], grid), color=SERIES_COLORS["orange"], lw=2, label="observed")
            ax.set_yscale("log")
            if key == "sizes":
                ax.set_xscale("log")
                ax.set_title(f"delta = {d:g} days")
            ax.set_xlabel("tree size (negative links)" if key == "sizes" else "tree depth (chain length)")
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel("share of trees >= x")
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def largest_cascades(st: dict, forest: dict, ctx: dict, k: int = 5) -> pd.DataFrame:
    """The k biggest cascade trees: root link and date, size, depth, time span, number of
    subreddits involved and the most involved ones."""
    names, t0 = ctx["names"], ctx["t0"]
    root = forest["root"]
    sizes = np.bincount(root, minlength=len(root))
    rows = []
    for r in np.argsort(-sizes)[:k]:
        members = np.flatnonzero(root == r)
        subs = pd.Series(np.concatenate([names[st["s"][members]], names[st["t"][members]]])).value_counts()
        when = lambda sec: t0 + pd.Timedelta(seconds=int(sec - _OFF))
        rows.append({"root link": f"{names[st['s'][r]]} -> {names[st['t'][r]]}", "start": when(st["tm"][r]),
                     "end": when(st["tm"][members].max()), "size": int(sizes[r]),
                     "depth": int(forest["depth"][members].max()), "subreddits": len(subs),
                     "most involved": ", ".join(subs.index[:6])})
    return pd.DataFrame(rows)


# ==========================================================================
# Extended analyses (src/scripts/analysis_results.ipynb, sections 0-5)
# --------------------------------------------------------------------------
# Burst profiles, overlap and null model; displacement after a ban; the political
# subreddit set. Everything takes the links table and returns tables, no files.
# ==========================================================================
def storm_profile(desc: pd.DataFrame, links: pd.DataFrame, pad_days: int = 14) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily negative links into each episode's target, aligned at its peak day (offset 0),
    from -`pad_days` to +`pad_days`. Returns (episodes x offset counts, summary per offset:
    mean, median, quartiles, and the mean baseline daily rate = baseline_mean / 7)."""
    neg = links[links["LINK_SENTIMENT"] == -1]
    by_t = dict(tuple(neg.groupby("TARGET_SUBREDDIT", observed=True)))
    offs = np.arange(-pad_days, pad_days + 1)
    rows = {}
    for eid, ep in desc.iterrows():
        days = ep["peak_day"] + pd.to_timedelta(offs, unit="D")
        w = by_t[ep["target"]]
        rows[eid] = w.groupby(w["TIMESTAMP"].dt.floor("D")).size().reindex(days, fill_value=0).to_numpy()
    mat = pd.DataFrame.from_dict(rows, orient="index", columns=offs)
    summ = pd.DataFrame({"mean": mat.mean(), "median": mat.median(), "q25": mat.quantile(0.25),
                         "q75": mat.quantile(0.75)})
    summ["baseline"] = (desc.loc[mat.index, "baseline_mean"] / 7).mean()
    summ.index.name = "days from peak"
    return mat, summ


def storm_overlap(parts: pd.DataFrame, desc: pd.DataFrame, weights: pd.Series, top: int = 20,
                  n_null: int = 200, seed: int = 0) -> dict:
    """Overlap of the participant sets of the `top` episodes with the largest excess.

    jaccard:  top x top Jaccard similarity of their sets of sources (labels 'target (date)').
    summary:  observed mean pairwise Jaccard and share of pairs sharing >= 1 source, against a
              null that keeps each episode's number of sources but draws them at random from
              all senders of negative links, with probability proportional to `weights` (e.g.
              the negative links each subreddit sends): overlap beyond what activity explains.
    members:  sources present in >= 2 of the top episodes (source x episode, True/False)."""
    from itertools import combinations
    ep = desc.nlargest(top, "excess")
    labels = [f"{r['target']} ({r['peak_day']:%Y-%m-%d})" for _, r in ep.iterrows()]
    sets = [set(parts.loc[parts["episode"] == e, "source"]) for e in ep.index]

    def pair_stats(ss):
        j = [len(a & b) / len(a | b) for a, b in combinations(ss, 2)]
        s = [len(a & b) > 0 for a, b in combinations(ss, 2)]
        return np.mean(j), np.mean(s)

    jac = pd.DataFrame([[len(a & b) / len(a | b) for b in sets] for a in sets], index=labels, columns=labels)
    obs_j, obs_s = pair_stats(sets)
    w = weights[weights > 0]
    p = (w / w.sum()).to_numpy()
    rng = np.random.default_rng(seed)
    null = np.array([pair_stats([set(rng.choice(w.index.to_numpy(), size=len(s), replace=False, p=p)) for s in sets])
                     for _ in range(n_null)])
    summary = pd.Series({
        "episodes": len(sets), "mean sources per episode": np.mean([len(s) for s in sets]),
        "mean pairwise Jaccard": obs_j, "null mean Jaccard": null[:, 0].mean(),
        "null 97.5% Jaccard": np.percentile(null[:, 0], 97.5),
        "share of pairs sharing >= 1 source": obs_s, "null share of pairs sharing": null[:, 1].mean(),
        "p (Jaccard)": (1 + (null[:, 0] >= obs_j).sum()) / (n_null + 1)})
    allsrc = sorted(set().union(*sets))
    mem = pd.DataFrame({lab: [s in st for s in allsrc] for lab, st in zip(labels, sets)}, index=allsrc)
    mem = mem[mem.sum(axis=1) >= 2]
    return {"jaccard": jac, "summary": summary, "members": mem.loc[mem.sum(axis=1).sort_values(ascending=False).index]}


def in_storm_flags(links: pd.DataFrame, desc: pd.DataFrame) -> pd.Series:
    """True for the negative links that belong to an episode: target = episode target and
    time in the episode window [start, end + 7 days) (the window of describe_episodes)."""
    flag = pd.Series(False, index=links.index)
    neg = links["LINK_SENTIMENT"].eq(-1)
    for tgt, eps in desc.groupby("target"):
        m = neg & links["TARGET_SUBREDDIT"].eq(tgt)
        ts = links.loc[m, "TIMESTAMP"]
        hit = pd.Series(False, index=ts.index)
        for _, ep in eps.iterrows():
            hit |= (ts >= ep["start"]) & (ts < ep["end"] + pd.Timedelta(days=7))
        flag.loc[hit.index[hit]] = True
    return flag


def shuffled_bursts(links: pd.DataFrame, n_iter: int = 50, block: str | None = None, seed: int = 0,
                    z: float = 3.0, min_neg: int = 5) -> pd.DataFrame:
    """Null model for burst detection: permute the timestamps of all links (block=None), or
    only among links of the same calendar period (block='M': each target keeps its monthly
    counts), rerun target_week_series -> detect_bursts -> burst_episodes, and record what is
    found. Targets, labels and the overall weekly volume are unchanged. One row per draw."""
    rng = np.random.default_rng(seed)
    base = links[["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "LINK_SENTIMENT", "TIMESTAMP"]].copy()
    ts = base["TIMESTAMP"].to_numpy()
    groups = (np.zeros(len(base), dtype=np.int64) if block is None
              else pd.factorize(base["TIMESTAMP"].dt.to_period(block))[0])
    order = np.argsort(groups, kind="stable")
    bounds = np.flatnonzero(np.diff(groups[order])) + 1
    rows = []
    for _ in range(n_iter):
        new = ts.copy()
        for idx in np.split(order, bounds):
            new[idx] = ts[rng.permutation(idx)]
        sh = base.assign(TIMESTAMP=new)
        sh["WEEK"] = sh["TIMESTAMP"].dt.to_period("W").dt.start_time
        nw, aw = target_week_series(sh, min_neg=min_neg)
        b = detect_bursts(nw, aw, z=z, min_neg=min_neg)
        e = burst_episodes(b) if len(b) else pd.DataFrame(columns=["target", "peak_neg"])
        rows.append({"flagged weeks": len(b), "episodes": len(e), "distinct targets": e["target"].nunique(),
                     "mean peak negative links": float(e["peak_neg"].mean()) if len(e) else 0.0,
                     "max peak negative links": float(e["peak_neg"].max()) if len(e) else 0.0})
    return pd.DataFrame(rows)


def attacker_redirect(links: pd.DataFrame, banned: str, ban_date, also_banned=(), weeks: int = 12,
                      min_neg: int = 1, top: int = 8) -> dict:
    """Where does the negativity of a banned subreddit's attackers go?

    attackers: subreddits that sent >= `min_neg` negative links to the banned subreddit(s) in
    the `weeks` weeks before the ban. Their negative links are counted by target in the
    `weeks` before and after. Returns {'attackers', 'by_target' (top targets + 'banned' +
    'other', before / after), 'summary'}."""
    T = pd.Timestamp(ban_date)
    removed = {banned, *also_banned}
    lo, hi = T - pd.Timedelta(weeks=weeks), T + pd.Timedelta(weeks=weeks)
    w = links[(links["TIMESTAMP"] >= lo) & (links["TIMESTAMP"] < hi)]
    neg = w[w["LINK_SENTIMENT"] == -1]
    pre_neg = neg[neg["TIMESTAMP"] < T]
    att = pre_neg[pre_neg["TARGET_SUBREDDIT"].isin(removed)]["SOURCE_SUBREDDIT"].value_counts()
    attackers = sorted(set(att.index[att >= min_neg]) - removed)
    a = w[w["SOURCE_SUBREDDIT"].isin(attackers)].assign(period=lambda d: np.where(d["TIMESTAMP"] < T, "before", "after"))
    an = a[a["LINK_SENTIMENT"] == -1]
    tgt = an["TARGET_SUBREDDIT"].where(~an["TARGET_SUBREDDIT"].isin(removed), "(banned) " + banned)
    counts = an.groupby([tgt.rename("target"), "period"]).size().unstack(fill_value=0).reindex(
        columns=["before", "after"], fill_value=0)
    keep = counts.drop(index=[f"(banned) {banned}"], errors="ignore").sum(axis=1).nlargest(top).index
    lab = counts.index.where(counts.index.isin(keep) | counts.index.str.startswith("(banned)"), "other")
    by_target = counts.groupby(lab).sum().sort_values("before", ascending=False)
    tot = a.groupby("period").agg(links=("LINK_SENTIMENT", "size"), neg=("LINK_SENTIMENT", lambda s: (s == -1).sum()))
    to_banned = an["TARGET_SUBREDDIT"].isin(removed)
    not_b = ~a["TARGET_SUBREDDIT"].isin(removed)
    share_ex = a[not_b].groupby("period")["LINK_SENTIMENT"].apply(lambda s: (s == -1).mean())
    before_t = set(an.loc[(an["period"] == "before") & ~to_banned, "TARGET_SUBREDDIT"])
    after_t = set(an.loc[an["period"] == "after", "TARGET_SUBREDDIT"])
    summary = pd.Series({
        "attackers": len(attackers),
        "negative links before (all targets)": int(tot.loc["before", "neg"]) if "before" in tot.index else 0,
        "  of which to the banned subreddit": int((to_banned & (an["period"] == "before")).sum()),
        "negative links after": int(tot.loc["after", "neg"]) if "after" in tot.index else 0,
        "negative share before (excl. banned)": share_ex.get("before", np.nan),
        "negative share after": share_ex.get("after", np.nan),
        "links sent before": int(tot.loc["before", "links"]) if "before" in tot.index else 0,
        "links sent after": int(tot.loc["after", "links"]) if "after" in tot.index else 0,
        "targets attacked after, never attacked before": len(after_t - before_t),
        "targets attacked after": len(after_t)})
    return {"attackers": attackers, "by_target": by_target, "summary": summary}


def political_set(community: pd.Series, emb: pd.DataFrame, seeds=(), anchor: str = "politics", k: int = 30,
                  clusters=("Politics (left/general)", "Politics (right)"), candidates=None) -> pd.DataFrame:
    """Political subreddits from three sources, each recorded: members of the named political
    `clusters` of `community`, a hand-picked list `seeds`, and the `k` nearest neighbours of
    `anchor` in the embeddings (cosine), among `candidates` if given (e.g. active subreddits).
    Returns one row per subreddit: cluster, seed, neighbour (True/False), similarity to anchor."""
    e = emb.set_index("subreddit")
    X = normalize(e.to_numpy(float))
    sim = pd.Series(X @ X[e.index.get_loc(anchor)], index=e.index)
    pool = sim.drop(anchor)
    if candidates is not None:
        pool = pool[pool.index.isin(set(candidates))]
    nn = set(pool.nlargest(k).index)
    in_cl = set(community.index[community.isin(clusters)])
    subs = sorted(in_cl | set(seeds) | nn | {anchor})
    out = pd.DataFrame({"cluster": [community.get(s) if s in in_cl else None for s in subs],
                        "seed": [s in set(seeds) or s == anchor for s in subs],
                        "neighbour": [s in nn for s in subs],
                        "similarity to r/" + anchor: sim.reindex(subs).to_numpy()}, index=subs)
    out.index.name = "subreddit"
    return out


# ==========================================================================
# Data story figures (Plotly) and export to results/
# --------------------------------------------------------------------------
# Informal, story-facing versions of the notebook's figures (Dorada the Explorer).
# Colours: the validated categorical palette of the dataviz reference instance; role
# colours as in ROLE_COLORS; real vs shuffled = orange vs grey; negative links = red.
# ==========================================================================
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
STORY_COLORS = {"negative": "#ec4647", "calm": "#b4b4ae", "real": "#f47230", "shuffled": "#9a9a94",
                "blue": "#257de0", "aqua": "#00b894", "violet": "#6a4ce2", "text": "#191919",
                "muted": "#666666", "grid": "#ececec"}
STORY_ROLES = {"reactor": "Reactor", "trigger": "Target", "both": "Feuder", "neither": "Calm"}
STORY_ROLE_COLORS = {STORY_ROLES[k]: v for k, v in ROLE_COLORS.items()}


def story_layout(fig, title: str, subtitle: str | None = None, xtitle: str | None = None,
                 ytitle: str | None = None, height: int = 520, legend: bool = True):
    """Shared look of the story charts: white surface, hairline grid, title + one-line
    subtitle, legend on top, compact margins (the site shows them in a ~52vw x 52vh frame)."""
    import textwrap
    lines = textwrap.wrap(subtitle, 125) if subtitle else []     # long subtitles wrap instead of being cut
    t = f"<b>{title}</b>" + "".join(f"<br><span style='font-size:13px;color:{STORY_COLORS['muted']}'>{ln}</span>"
                                    for ln in lines)
    fig.update_layout(
        template="simple_white", height=height, title=dict(text=t, x=0.01, xanchor="left", y=0.97),
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color=STORY_COLORS["text"]),
        margin=dict(l=60, r=24, t=64 + 22 * len(lines) + (4 if lines else 0), b=56), hoverlabel=dict(font_size=12),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None))
    fig.update_xaxes(title=xtitle, showgrid=True, gridcolor=STORY_COLORS["grid"], linecolor="#bbbbbb",
                     ticks="outside", tickcolor="#bbbbbb")
    fig.update_yaxes(title=ytitle, showgrid=True, gridcolor=STORY_COLORS["grid"], linecolor="#bbbbbb",
                     ticks="outside", tickcolor="#bbbbbb")
    return fig


def save_story(fig, stop: str, name: str, data=None, root=None, png: bool = True,
               width: int = 1000, scale: float = 2) -> list[Path]:
    """Write one story asset to results/<stop>/: <name>.html (Plotly, plotly.js from the CDN,
    fills the frame it is shown in), <name>.png (kaleido; skipped with a message if it is not
    available) and the data behind it (<name>.csv for a DataFrame/Series, <name>.json for a dict)."""
    import json
    out = Path(root or RESULTS_DIR) / stop
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    if fig is not None:
        h = out / f"{name}.html"
        fig.write_html(h, include_plotlyjs="cdn", full_html=True, default_width="100%", default_height="100%",
                       config={"responsive": True, "displaylogo": False})
        html = h.read_text(encoding="utf-8").replace(
            "<head>", "<head><style>html,body{height:100%;margin:0}</style>", 1)
        h.write_text(html, encoding="utf-8")
        paths.append(h)
        if png:
            try:
                p = out / f"{name}.png"
                fig.write_image(p, width=width, height=fig.layout.height or 520, scale=scale)
                paths.append(p)
            except Exception as err:          # kaleido / Chrome missing: keep the HTML
                print(f"PNG skipped for {name}: {err}")
    if data is not None:
        if isinstance(data, (pd.DataFrame, pd.Series)):
            p = out / f"{name}.csv"
            data.to_csv(p)
        else:
            p = out / f"{name}.json"
            p.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        paths.append(p)
    return paths


def story_lorenz(curves: dict, colors: dict | None = None, marks=(0.01,), title: str = "",
                 subtitle: str | None = None, xtitle: str = "the loudest communities (top %, log scale)",
                 ytitle: str = "share of all negative links they write"):
    """'The top x % of communities write y % of the negative links': cumulative share held by the
    top-x % (sorted descending), one line per {label: values}, log x axis, the `marks` labelled."""
    import plotly.graph_objects as go
    fig = go.Figure()
    palette = [STORY_COLORS["negative"], STORY_COLORS["shuffled"], STORY_COLORS["blue"], STORY_COLORS["aqua"]]
    for i, (lab, v) in enumerate(curves.items()):
        v = np.sort(np.asarray(v, float))[::-1]
        v = v[v > 0] if (v > 0).any() else v
        n_all = len(np.asarray(list(curves.values())[i]))
        x = 100 * np.arange(1, len(v) + 1) / n_all
        y = 100 * np.cumsum(v) / v.sum()
        c = (colors or {}).get(lab, palette[i % len(palette)])
        fig.add_scatter(x=x, y=y, mode="lines", name=lab, line=dict(color=c, width=2.5),
                        hovertemplate="top %{x:.2f} % of communities<br>write %{y:.1f} % of negative links<extra>" + lab + "</extra>")
        for m in marks:
            k = max(int(np.ceil(m * n_all - 1e-9)), 1)       # 1e-9: 5/312 of 312 must give 5, not 6
            if k <= len(v):
                fig.add_scatter(x=[x[k - 1]], y=[y[k - 1]], mode="markers+text", showlegend=False,
                                marker=dict(size=10, color=c, line=dict(color="white", width=2)),
                                text=[f"top {100 * m:.2g} %: {y[k - 1]:.0f} %"], textposition="middle right",
                                textfont=dict(color=STORY_COLORS["text"]), hoverinfo="skip")
    fig.update_xaxes(type="log", ticksuffix=" %", dtick=1)
    fig.update_yaxes(range=[0, 101], ticksuffix=" %")
    return story_layout(fig, title, subtitle, xtitle, ytitle)


def story_null_bars(table: pd.DataFrame, labels: dict, title: str, subtitle: str | None = None,
                    ytitle: str = "how often it happens", pct: bool = True, verdict_alpha: float = 0.05):
    """Real vs shuffled bars, one group per row of `table` (index labels mapped by `labels`,
    columns observed, null mean, null 2.5%, null 97.5%, p); the shuffled bar carries the 95 %
    band of the null as an error bar, and each group is tagged REAL or TRICK by p < verdict_alpha."""
    import plotly.graph_objects as go
    t = table.loc[list(labels)]
    f = 100 if pct else 1
    names = list(labels.values())
    fig = go.Figure()
    fig.add_bar(x=names, y=f * t["observed"], name="real data", marker_color=STORY_COLORS["real"],
                hovertemplate="%{x}<br>real: %{y:.2f}" + (" %" if pct else "") + "<extra></extra>")
    fig.add_bar(x=names, y=f * t["null mean"], name="shuffled times / labels", marker_color=STORY_COLORS["shuffled"],
                error_y=dict(type="data", symmetric=False, array=f * (t["null 97.5%"] - t["null mean"]),
                             arrayminus=f * (t["null mean"] - t["null 2.5%"]), color="#555555", thickness=1.2),
                hovertemplate="%{x}<br>shuffled: %{y:.2f}" + (" %" if pct else "") + "<extra></extra>")
    top = f * np.maximum(t["observed"], t["null 97.5%"])
    for n, y, p, r in zip(names, top, t["p"], t["observed"] / t["null mean"]):
        real = (p < verdict_alpha) and r > 1
        fig.add_annotation(x=n, y=y, yshift=18, showarrow=False,
                           text=f"<b>{'REAL' if real else 'TRICK'}</b> (×{r:.2f})",
                           font=dict(color=STORY_COLORS["real"] if real else STORY_COLORS["muted"], size=13))
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_yaxes(ticksuffix=" %" if pct else "", rangemode="tozero")
    return story_layout(fig, title, subtitle, None, ytitle)


def story_timeline(series: dict, events: dict | None = None, title: str = "", subtitle: str | None = None,
                   ytitle: str = "share of links that are negative", pct: bool = True, colors: dict | None = None,
                   rangeslider: bool = False, key: bool = True):
    """One line per {label: Series indexed by date}; dated `events` as hairline markers with
    hover labels (numbered, not written on the plot, so they never collide). With `key`, the
    numbered list of events is printed under the chart (so the static PNG can be read too)."""
    import plotly.graph_objects as go
    fig = go.Figure()
    palette = [STORY_COLORS["negative"], STORY_COLORS["shuffled"], STORY_COLORS["blue"], STORY_COLORS["aqua"]]
    f = 100 if pct else 1
    ymax = 0
    for i, (lab, s) in enumerate(series.items()):
        c = (colors or {}).get(lab, palette[i % len(palette)])
        fig.add_scatter(x=s.index, y=f * s.to_numpy(), mode="lines+markers", name=lab,
                        line=dict(color=c, width=2.5), marker=dict(size=6),
                        hovertemplate="%{x|%b %Y}: %{y:.1f}" + (" %" if pct else "") + "<extra>" + lab + "</extra>")
        ymax = max(ymax, np.nanmax(f * s.to_numpy()))
    for i, (name, d) in enumerate((events or {}).items(), 1):
        fig.add_vline(x=pd.Timestamp(d), line=dict(color="#bbbbbb", width=1))
        fig.add_scatter(x=[pd.Timestamp(d)], y=[ymax * 1.06], mode="markers+text", text=[str(i)],
                        textposition="top center", marker=dict(symbol="triangle-down", size=9, color="#777777"),
                        showlegend=False, hovertemplate=f"{i}. {name}<br>{pd.Timestamp(d):%d %b %Y}<extra></extra>")
    fig.update_yaxes(ticksuffix=" %" if pct else "", rangemode="tozero")
    if rangeslider:
        fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.08))
    story_layout(fig, title, subtitle, None, ytitle)
    if key and events:
        items = [f"<b>{i}</b> {name} ({pd.Timestamp(d):%d %b %Y})" for i, (name, d) in enumerate(events.items(), 1)]
        rows = ["   ·   ".join(items[j:j + 3]) for j in range(0, len(items), 3)]
        fig.add_annotation(text="<br>".join(rows), xref="paper", yref="paper", x=0, xanchor="left", y=0,
                           yanchor="top", yshift=-(70 if rangeslider else 36), showarrow=False, align="left",
                           font=dict(size=11, color=STORY_COLORS["muted"]))
        fig.update_layout(margin=dict(b=(90 if rangeslider else 56) + 17 * len(rows)),
                          height=(fig.layout.height or 520) + 17 * len(rows))
    return fig


def plot_network_2d(edges: pd.DataFrame, nodes: pd.DataFrame | None = None, pos: dict | None = None,
                    title: str = "", subtitle: str | None = None, seed: int = 42, neg_threshold: float = 0.5,
                    height: int = 560, label_all: bool = True):
    """Small directed network for the story. `edges`: source, target, links, neg (counts).
    `nodes` (optional, indexed by subreddit): colour, size, group, hover. Edges are arrows,
    red when at least `neg_threshold` of their links are negative, grey otherwise, width ~ sqrt(links).
    Positions: `pos` if given, else a circle with the nodes ordered by group then by degree
    (a spring layout collapses the many small components of a top-k edge list)."""
    import plotly.graph_objects as go
    G = nx.DiGraph()
    for _, e in edges.iterrows():
        G.add_edge(e["source"], e["target"], weight=float(e["links"]))
    nodes = nodes if nodes is not None else pd.DataFrame(index=list(G.nodes))
    auto = pos is None
    if auto:
        grp = nodes.reindex(list(G.nodes))["group"].fillna("") if "group" in nodes else pd.Series("", index=list(G.nodes))
        deg = dict(G.degree(weight="weight"))
        order = sorted(G.nodes, key=lambda n: (str(grp[n]), -deg[n]))
        ang = np.pi / 2 - 2 * np.pi * np.arange(len(order)) / max(len(order), 1)
        pos = {n: (np.cos(a), np.sin(a)) for n, a in zip(order, ang)}
    fig = go.Figure()
    wmax = np.sqrt(edges["links"].max())
    for _, e in edges.iterrows():
        (x0, y0), (x1, y1) = pos[e["source"]], pos[e["target"]]
        share = e["neg"] / e["links"] if e["links"] else 0
        col = STORY_COLORS["negative"] if share >= neg_threshold else "#b9b9b3"
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                           arrowhead=3, arrowsize=1, arrowwidth=1 + 3 * np.sqrt(e["links"]) / wmax,
                           arrowcolor=col, standoff=14, startstandoff=10, opacity=0.85)
    mx = [(pos[e["source"]][0] + pos[e["target"]][0]) / 2 for _, e in edges.iterrows()]
    my = [(pos[e["source"]][1] + pos[e["target"]][1]) / 2 for _, e in edges.iterrows()]
    fig.add_scatter(x=mx, y=my, mode="markers", marker=dict(size=14, opacity=0), showlegend=False,
                    hovertext=[f"r/{e['source']} → r/{e['target']}<br>{int(e['links'])} links, {int(e['neg'])} negative"
                               for _, e in edges.iterrows()], hoverinfo="text")
    names = list(G.nodes)
    groups = nodes.reindex(names)["group"].fillna("") if "group" in nodes else pd.Series("", index=names)
    for g in dict.fromkeys(groups):
        sel = [n for n in names if groups[n] == g]
        col = nodes.reindex(sel)["colour"].fillna(STORY_COLORS["blue"]) if "colour" in nodes else [STORY_COLORS["blue"]] * len(sel)
        size = nodes.reindex(sel)["size"].fillna(14) if "size" in nodes else [16] * len(sel)
        hov = nodes.reindex(sel)["hover"].fillna("") if "hover" in nodes else [""] * len(sel)
        fig.add_scatter(x=[pos[n][0] for n in sel], y=[pos[n][1] for n in sel],
                        mode="markers+text" if label_all else "markers", name=g or "subreddit",
                        showlegend=bool(g), text=[f"r/{n}" for n in sel],
                        textposition=[("middle right" if pos[n][0] > 0.05 else "middle left" if pos[n][0] < -0.05
                                       else "top center" if pos[n][1] > 0 else "bottom center") for n in sel] if auto
                        else "top center",
                        textfont=dict(size=11, color=STORY_COLORS["text"]),
                        marker=dict(size=list(size), color=list(col), line=dict(color="white", width=2)),
                        hovertext=[f"<b>r/{n}</b><br>{h}" for n, h in zip(sel, hov)], hoverinfo="text")
    fig.update_xaxes(visible=False, range=[-2.1, 2.1] if auto else None)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1, range=[-1.2, 1.2] if auto else None)
    story_layout(fig, title, subtitle, height=height)
    fig.update_layout(plot_bgcolor="white", xaxis_showgrid=False, yaxis_showgrid=False)
    return fig


def longest_chain(st: dict, forest: dict, ctx: dict) -> pd.DataFrame:
    """The deepest chain of a cascade forest, from its root to its deepest link: one row per
    negative link (step, source, target, time). Step 1 is the root (C <- B ... reads B -> C)."""
    names, t0 = ctx["names"], ctx["t0"]
    leaf = int(np.argmax(forest["depth"]))
    path = [leaf]
    while forest["parent"][path[-1]] >= 0:
        path.append(int(forest["parent"][path[-1]]))
    path = path[::-1]
    return pd.DataFrame({"step": np.arange(1, len(path) + 1), "source": names[st["s"][path]],
                         "target": names[st["t"][path]],
                         "time": [t0 + pd.Timedelta(seconds=int(st["tm"][i] - _OFF)) for i in path]})


def story_roles_scatter(roles: pd.DataFrame, highlight=(), dropdown=(), n_labels: int = 3, title: str = "",
                        subtitle: str | None = None):
    """Reactors vs Triggers for the story: % negative links written (x) vs % negative links received (y),
    smoothed shares of subreddits with a role, coloured by story role (Reactor / Target /
    Feuder / Calm). `highlight` subreddits are ringed and labelled, plus about `n_labels` others
    (0 = none); `dropdown` adds a menu that rings any of the listed subreddits."""
    import plotly.graph_objects as go
    r = roles[roles["role"].isin(STORY_ROLES)].copy()
    r["story"] = r["role"].map(STORY_ROLES)
    fig = go.Figure()
    for role in ["Calm", "Reactor", "Target", "Feuder"]:
        d = r[r["story"] == role]
        fig.add_scatter(x=d["neg_out_share_smooth"], y=d["neg_in_share_smooth"], mode="markers",
                        name=f"{role} ({len(d)})", marker=dict(size=7 if role != "Calm" else 5,
                                                              color=STORY_ROLE_COLORS[role],
                                                              opacity=0.85 if role != "Calm" else 0.5,
                                                              line=dict(color="white", width=0.6)),
                        text=d.index, customdata=np.c_[d["out"], d["in"]],
                        hovertemplate="<b>r/%{text}</b><br>writes %{x:.1f} % negative links (of %{customdata[0]})"
                                      "<br>receives %{y:.1f} % negative links (of %{customdata[1]})<extra>" + role + "</extra>")
    lab = list(highlight)
    for role, by in [("reactor", "neg_out"), ("trigger", "neg_in"), ("both", "neg_out")] if n_labels else []:
        lab += [s for s in r[r["role"] == role].nlargest(n_labels // 3 or 1, by).index if s not in lab]
    for s in lab:
        fig.add_annotation(x=np.log10(r.loc[s, "neg_out_share_smooth"]), y=np.log10(r.loc[s, "neg_in_share_smooth"]),
                           text=f"r/{s}",
                           showarrow=True, arrowhead=0, arrowcolor="#888888", ax=18, ay=-18,
                           font=dict(size=11, color=STORY_COLORS["text"]),
                           bgcolor="rgba(255,255,255,0.8)" if s in highlight else None)
    for s in highlight:
        fig.add_scatter(x=[r.loc[s, "neg_out_share_smooth"]], y=[r.loc[s, "neg_in_share_smooth"]], mode="markers",
                        marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(color=STORY_COLORS["text"], width=2)),
                        showlegend=False, hoverinfo="skip")
    if len(dropdown):
        fig.add_scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                        marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=STORY_COLORS["blue"], width=3)))
        k = len(fig.data) - 1
        buttons = [dict(label="pick a community", method="restyle", args=[{"x": [[None]], "y": [[None]]}, [k]])]
        buttons += [dict(label=f"r/{s}", method="restyle",
                         args=[{"x": [[r.loc[s, "neg_out_share_smooth"]]], "y": [[r.loc[s, "neg_in_share_smooth"]]]}, [k]])
                    for s in dropdown if s in r.index]
        fig.update_layout(updatemenus=[dict(buttons=buttons, x=0.0, xanchor="left", y=1.02, yanchor="bottom",
                                            showactive=True, bgcolor="white")])
    fig.update_xaxes(type="log", ticksuffix=" %", dtick=1)
    fig.update_yaxes(type="log", ticksuffix=" %", dtick=1)
    story_layout(fig, title, subtitle, "negative links it WRITES (%, log)", "negative links it RECEIVES (%, log)",
                 height=580)
    if len(dropdown):
        fig.update_layout(margin=dict(t=130))
    return fig


def story_storm_explorer(pile: pd.DataFrame, parts: pd.DataFrame, events: dict | None = None, title: str = "",
                         subtitle: str | None = None, n_sources: int = 8):
    """Every storm (pile-on) as a dot at its peak day, height = extra negative links, size = number of
    communities that joined; hover lists who joined; a range slider to move through time."""
    import plotly.graph_objects as go
    who = parts.sort_values("neg_links", ascending=False).groupby("episode")["source"].apply(
        lambda s: ", ".join(f"r/{x}" for x in s.iloc[:n_sources]) + (" …" if len(s) > n_sources else ""))
    d = pile.assign(who=pile.index.map(who), target_role=pile["target_role"].replace({"too few links": "neither"}))
    fig = go.Figure()
    for role in ["neither", "reactor", "trigger", "both"]:
        col = ROLE_COLORS[role]
        x = d[d["target_role"] == role]
        if not len(x):
            continue
        name = "Calm or small" if role == "neither" else STORY_ROLES[role]
        fig.add_scatter(x=x["peak_day"], y=x["excess"].clip(lower=1), mode="markers", name=f"target: {name}",
                        marker=dict(size=6 + 1.2 * np.sqrt(x["sources"]) * 3, color=col, opacity=0.85,
                                    line=dict(color="white", width=1)),
                        customdata=np.c_[x["target"], x["sources"], x["neg_links"], x["who"]],
                        hovertemplate="<b>storm on r/%{customdata[0]}</b><br>%{x|%d %b %Y}<br>%{customdata[2]} negative links "
                                      "from %{customdata[1]} communities<br>joined by: %{customdata[3]}<extra></extra>")
    for i, (name, dt) in enumerate((events or {}).items(), 1):
        fig.add_vline(x=pd.Timestamp(dt), line=dict(color="#cccccc", width=1))
    fig.update_yaxes(type="log", tickvals=[3, 5, 10, 20, 30, 50, 100])
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.08))
    return story_layout(fig, title, subtitle, None, "extra negative links (log)", height=560)


def story_community_explorer(links: pd.DataFrame, prof: pd.DataFrame, roles: pd.DataFrame, subs, title: str = "",
                             subtitle: str | None = None, n_targets: int = 5):
    """'Find your community': a dropdown over `subs`; for the chosen one, monthly negative links it
    writes and receives (left) and its top targets of negative links (right), with its Reactor /
    Trigger scores in the panel title."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    subs = [s for s in subs if s in prof.index]
    neg = links[links["LINK_SENTIMENT"] == -1]
    month = neg["TIMESTAMP"].dt.to_period("M").dt.start_time
    out_m = neg[neg["SOURCE_SUBREDDIT"].isin(subs)].groupby([neg["SOURCE_SUBREDDIT"], month]).size()
    in_m = neg[neg["TARGET_SUBREDDIT"].isin(subs)].groupby([neg["TARGET_SUBREDDIT"], month]).size()
    tops = neg[neg["SOURCE_SUBREDDIT"].isin(subs)].groupby(["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT"]).size()
    months = pd.period_range(max(month.min(), pd.Timestamp("2014-01-01")), month.max(), freq="M").start_time
    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38], horizontal_spacing=0.12,
                        subplot_titles=("negative links per month", "its favourite targets (negative links)"))
    buttons = []
    for i, s in enumerate(subs):
        vis = i == 0
        o = out_m.get(s, pd.Series(dtype=float)).reindex(months, fill_value=0) if s in out_m.index.get_level_values(0) else pd.Series(0, index=months)
        n = in_m.get(s, pd.Series(dtype=float)).reindex(months, fill_value=0) if s in in_m.index.get_level_values(0) else pd.Series(0, index=months)
        t = tops.loc[s].nlargest(n_targets) if s in tops.index.get_level_values(0) else pd.Series(dtype=float)
        fig.add_scatter(x=months, y=o.to_numpy(), mode="lines", name="it writes", visible=vis,
                        line=dict(color=STORY_COLORS["real"], width=2.2), legendgroup="w", showlegend=True, row=1, col=1)
        fig.add_scatter(x=months, y=n.to_numpy(), mode="lines", name="it receives", visible=vis,
                        line=dict(color=STORY_COLORS["blue"], width=2.2), legendgroup="r", showlegend=True, row=1, col=1)
        fig.add_bar(x=t.to_numpy()[::-1], y=[f"r/{x}" for x in t.index[::-1]], orientation="h", visible=vis,
                    marker_color=STORY_COLORS["negative"], showlegend=False, row=1, col=2,
                    hovertemplate="%{y}: %{x} negative links<extra></extra>")
        p = prof.loc[s]
        role = STORY_ROLES.get(roles["role"].get(s), "not enough links") if s in roles.index else "not enough links"
        head = (f"<b>r/{s}</b> · {role} · writes {p['neg_out_share_smooth']:.1f} % negative links, "
                f"receives {p['neg_in_share_smooth']:.1f} %")
        mask = [False] * (3 * len(subs))
        mask[3 * i:3 * i + 3] = [True, True, True]
        buttons.append(dict(label=f"r/{s}", method="update",
                            args=[{"visible": mask}, {"title.text": f"<b>{title}</b><br><span style='font-size:13px'>{head}</span>"}]))
    story_layout(fig, title, None, height=560)
    p0 = prof.loc[subs[0]]
    r0 = STORY_ROLES.get(roles["role"].get(subs[0]), "not enough links") if subs[0] in roles.index else "not enough links"
    fig.update_layout(title_text=f"<b>{title}</b><br><span style='font-size:13px'><b>r/{subs[0]}</b> · {r0} · writes "
                                 f"{p0['neg_out_share_smooth']:.1f} % negative links, receives {p0['neg_in_share_smooth']:.1f} %</span>",
                      updatemenus=[dict(buttons=buttons, x=1.0, xanchor="right", y=1.18, yanchor="bottom", bgcolor="white")],
                      margin=dict(t=120, b=80),
                      legend=dict(orientation="h", x=0, xanchor="left", y=-0.12, yanchor="top"))
    return fig


# ==========================================================================
# P3 revision of results.ipynb: dataset filter, community structure, tables and plots
# moved out of the notebook, moderation hypotheses.
# ==========================================================================
def activity_counts(links: pd.DataFrame) -> pd.Series:
    """Links per subreddit as source or target, descending."""
    return pd.concat([links["SOURCE_SUBREDDIT"], links["TARGET_SUBREDDIT"]]).value_counts()


def keep_subreddits(links: pd.DataFrame, subs) -> pd.DataFrame:
    """Keep only the links whose source AND target are in `subs`."""
    subs = set(subs)
    return links[links["SOURCE_SUBREDDIT"].isin(subs) & links["TARGET_SUBREDDIT"].isin(subs)].copy()


def plot_min_links_curve(act: pd.Series, cut: int | None = None, figsize=(8, 3.8)):
    """Number of subreddits with at least m links (sent + received), against m (log-log).
    `cut` marks the activity of the last subreddit kept."""
    v = np.sort(act.to_numpy())[::-1]
    m = np.unique(np.logspace(0, np.log10(v.max()), 300).astype(int))
    n = len(v) - np.searchsorted(v[::-1], m, side="left")
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(m, n, color=SERIES_COLORS["blue"], lw=2)
    if cut is not None:
        k = int((act >= cut).sum())
        ax.axvline(cut, color=SERIES_COLORS["orange"], lw=1.2)
        ax.annotate(f"cut: {cut} links, {k:,} subreddits kept", (cut, k), xytext=(8, 8),
                    textcoords="offset points", fontsize=9, color=SERIES_COLORS["orange"])
    ax.set(xscale="log", yscale="log", xlabel="minimum number of links (sent + received)",
           ylabel="subreddits with at least that many links")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def community_table(com: pd.Series, act: pd.Series, n_examples: int = 3) -> pd.DataFrame:
    """One row per topical community: number of subreddits and its most active members."""
    d = pd.DataFrame({"community": com, "activity": act.reindex(com.index).fillna(0)})
    g = d.sort_values("activity", ascending=False).groupby("community")
    return pd.DataFrame({"subreddits": g.size(),
                         "most active members": g.apply(lambda x: ", ".join(x.index[:n_examples]))}
                        ).sort_values("subreddits", ascending=False)


def community_matrix(links: pd.DataFrame, com: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Community x community counts of all links and of negative links (rows = source)."""
    d = pd.DataFrame({"s": links["SOURCE_SUBREDDIT"].map(com), "t": links["TARGET_SUBREDDIT"].map(com),
                      "neg": links["LINK_SENTIMENT"].eq(-1)}).dropna(subset=["s", "t"])
    n = d.groupby(["s", "t"]).size().unstack(fill_value=0)
    k = d.groupby(["s", "t"])["neg"].sum().unstack(fill_value=0)
    idx = sorted(set(n.index) | set(n.columns))
    n = n.reindex(index=idx, columns=idx, fill_value=0)
    k = k.reindex(index=idx, columns=idx, fill_value=0)
    n.index.name = k.index.name = "source community"
    n.columns.name = k.columns.name = "target community"
    return n, k


def within_between(links: pd.DataFrame, com: pd.Series, n_boot: int = 1000, seed: int = 0) -> pd.Series:
    """Negative share of links inside one topical community vs between two, with a 95 % bootstrap
    interval of the difference that resamples source subreddits."""
    cs, ct = links["SOURCE_SUBREDDIT"].map(com), links["TARGET_SUBREDDIT"].map(com)
    ok = cs.notna() & ct.notna()
    d = pd.DataFrame({"src": links.loc[ok, "SOURCE_SUBREDDIT"], "within": (cs[ok] == ct[ok]).to_numpy(),
                      "neg": links.loc[ok, "LINK_SENTIMENT"].eq(-1).to_numpy()})
    by = d.groupby(["src", "within"])["neg"].agg(["sum", "size"]).unstack(fill_value=0)
    S = by["sum"].reindex(columns=[False, True], fill_value=0).to_numpy(float)
    N = by["size"].reindex(columns=[False, True], fill_value=0).to_numpy(float)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(S), len(S))
        s, n = S[i].sum(axis=0), N[i].sum(axis=0)
        boot.append(s[0] / n[0] - s[1] / n[1])
    w, b = S[:, 1].sum() / N[:, 1].sum(), S[:, 0].sum() / N[:, 0].sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return pd.Series({"within": w, "between": b, "difference": b - w, "95% low": lo, "95% high": hi,
                      "links within": int(N[:, 1].sum()), "links between": int(N[:, 0].sum())})


def plot_community_heatmap(cm_links: pd.DataFrame, cm_neg: pd.DataFrame, min_links: int = 100, figsize=(9.5, 8)):
    """Negative share (%) of the links from each topical community (rows) to each other (columns);
    cells with fewer than `min_links` links are blank."""
    rate = (100 * cm_neg / cm_links).where(cm_links >= min_links)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(rate, cmap="Reds", vmin=0)
    ax.set_xticks(range(len(rate)), rate.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(rate)), rate.index, fontsize=8)
    ax.set_xlabel("target community")
    ax.set_ylabel("source community")
    fig.colorbar(im, ax=ax, shrink=0.7, label=f"negative share of links (%), blank: < {min_links} links")
    ax.set_title("Negative share of links between topical communities")
    fig.tight_layout()
    return fig


def plot_counts_vs_share(elig: pd.DataFrame, roles: pd.DataFrame, labels=(), rho: float | None = None,
                         figsize=(9, 6)):
    """Negative links sent (symlog x) vs smoothed negative share sent (y), coloured by role,
    with a least-squares line of the share on log10(1 + negative links) and `labels` annotated."""
    fig, ax = plt.subplots(figsize=figsize)
    role_of = roles.loc[elig.index, "role"]
    for role, marker in zip(["neither", "trigger", "reactor", "both"], CATEGORICAL_MARKERS):
        r = elig[role_of == role]
        ax.scatter(r["neg_out"], r["neg_out_share_smooth"], s=12 if role == "neither" else 24, marker=marker,
                   color=ROLE_COLORS[role], alpha=0.45 if role == "neither" else 0.85,
                   edgecolors="white", linewidths=0.4, label=f"{role} ({len(r):,})", zorder=1 if role == "neither" else 2)
    lx = np.log10(1 + elig["neg_out"])
    b, a = np.polyfit(lx, elig["neg_out_share_smooth"], 1)
    xs = np.r_[0, np.logspace(0, np.log10(elig["neg_out"].max()), 200)]
    ax.plot(xs, a + b * np.log10(1 + xs), color="black", lw=1.5, zorder=3,
            label=f"trend: +{b:.1f} points per ×10 negative links")
    for name in labels:
        ax.annotate(f"r/{name}", (elig.loc[name, "neg_out"], elig.loc[name, "neg_out_share_smooth"]),
                    xytext=(4, 3), textcoords="offset points", fontsize=7, color="#333333")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(-0.2, 3 * elig["neg_out"].max())
    ax.set_xlabel("negative links sent (log scale)")
    ax.set_ylabel("negative share of links sent (%, smoothed)")
    ax.set_title(f"{len(elig):,} subreddits with enough links sent"
                 + (f" (Spearman ρ = {rho:.2f})" if rho is not None else ""), fontsize=10)
    ax.legend(title="role", fontsize=8, title_fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Pile-ons: tables and plots
# --------------------------------------------------------------------------
def threshold_sensitivity(negw: pd.DataFrame, allw: pd.DataFrame, zs=(2.5, 3, 4), mins=(5, 10)) -> pd.DataFrame:
    """Number of flagged weeks, episodes and targets for each burst threshold."""
    rows = []
    for z in zs:
        for m in mins:
            b = detect_bursts(negw, allw, z=z, min_neg=m)
            e = burst_episodes(b)
            rows.append({"z at least": z, "min negative links": m, "flagged weeks": len(b), "episodes": len(e),
                         "distinct targets": e["target"].nunique()})
    return pd.DataFrame(rows).set_index(["z at least", "min negative links"])


def burst_null_table(obs: dict, nulls: dict) -> pd.DataFrame:
    """Observed burst counts against each shuffled-time null: null mean, 95 % band, ratio, p."""
    return pd.concat({k: pd.DataFrame({"observed": obs, "null mean": v.mean(), "null 2.5%": v.quantile(0.025),
                                       "null 97.5%": v.quantile(0.975), "ratio": pd.Series(obs) / v.mean(),
                                       "p": {c: (1 + (v[c] >= obs[c]).sum()) / (len(v) + 1) for c in obs}})
                      for k, v in nulls.items()}, names=["null"])


def storm_tone_table(links: pd.DataFrame, pile: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Mean LIWC / VADER features of negative links inside a pile-on vs other negative links,
    with two-sided Mann-Whitney p-values. Returns (table, number of negative links in pile-ons)."""
    from scipy import stats
    props = parse_properties(links, names=("vader_neg", "LIWC_Anger", "LIWC_Swear", "LIWC_Negemo"))
    lex = pd.DataFrame({"LIWC anger (% of words)": 100 * props["LIWC_Anger"],
                        "LIWC swear (% of words)": 100 * props["LIWC_Swear"],
                        "LIWC negative emotion (% of words)": 100 * props["LIWC_Negemo"],
                        "VADER negative score (x 100)": 100 * props["vader_neg"],
                        "has >= 1 anger or swear word (%)": 100 * ((props["LIWC_Anger"] > 0) | (props["LIWC_Swear"] > 0))})
    in_storm = in_storm_flags(links, pile)
    negm = links["LINK_SENTIMENT"].eq(-1)
    grp = pd.Series(np.where(in_storm[negm], "inside a pile-on", "other negative links"), index=links.index[negm])
    tab = lex.loc[negm].groupby(grp).mean().T
    tab["Mann-Whitney p"] = [stats.mannwhitneyu(lex.loc[negm & in_storm, c], lex.loc[negm & ~in_storm, c]).pvalue
                             for c in lex.columns]
    return tab, int((in_storm & negm).sum())


def plot_storm_profile(storm_avg: pd.DataFrame, n: int, figsize=(10, 3.6)):
    """Mean daily negative links into pile-on targets, aligned at the peak day, with the
    interquartile range and the targets' mean baseline rate."""
    fig, ax = plt.subplots(figsize=figsize)
    c = SERIES_COLORS["orange"]
    ax.fill_between(storm_avg.index, storm_avg["q25"], storm_avg["q75"], color=c, alpha=0.15, lw=0,
                    label="interquartile range")
    ax.plot(storm_avg.index, storm_avg["mean"], color=c, lw=2, marker="o", ms=3, label="mean over pile-ons")
    ax.axhline(storm_avg["baseline"].iloc[0], color=SERIES_COLORS["grey"], lw=1.2, label="mean baseline daily rate")
    ax.set(xlabel="days from the peak day", ylabel="negative links into the target / day",
           title=f"Pile-ons aligned at their peak (n = {n})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_storm_overlap(ov: dict, n_rows: int = 20, figsize=(13, 6)):
    """Which recurring sources joined which of the largest pile-ons (dark = took part)."""
    m = ov["members"].head(n_rows).astype(int)
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(m.to_numpy(), cmap="Greys", aspect="auto", vmin=0, vmax=1.5)
    ax.set_yticks(range(len(m)), m.index, fontsize=8)
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=70, ha="right", fontsize=7)
    ax.set_title(f"Sources present in at least 2 of the {int(ov['summary']['episodes'])} largest pile-ons "
                 "(dark = took part)", fontsize=10)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Propagation: verdict per mechanism
# --------------------------------------------------------------------------
def verdict_rows(tab: pd.DataFrame, mech: str, variant: str, before: str | None = None, label: str | None = None,
                 deltas=(1, 3, 7), alpha: float = 0.05) -> list[dict]:
    """One row per window: the mechanism counts as a reaction only if the observed statistic is
    above both nulls (p < alpha under labels and times) and not already above the labels null in
    the window before the link (when `before` is given)."""
    out = []
    for d in deltas:
        a_l, a_t = tab.loc[(mech, variant, d, "labels")], tab.loc[(mech, variant, d, "times")]
        b_l = tab.loc[(mech, before, d, "labels")] if before else None
        excess = (a_l["p"] < alpha) and (a_t["p"] < alpha)
        not_before = True if b_l is None else b_l["p"] >= alpha
        out.append({"mechanism": label or mech, "delta_days": d, "observed": a_l["observed"],
                    "ratio (labels)": a_l["ratio"], "p (labels)": a_l["p"],
                    "ratio (times)": a_t["ratio"], "p (times)": a_t["p"],
                    "ratio before (labels)": np.nan if b_l is None else b_l["ratio"],
                    "p before (labels)": np.nan if b_l is None else b_l["p"],
                    "reaction": bool(excess and not_before)})
    return out


# --------------------------------------------------------------------------
# Moderation: three hypotheses per ban, each with matched controls
# --------------------------------------------------------------------------
HYPOTHESES = {
    "reactors": "its reactors (negativity they send)",
    "triggers": "its triggers (negativity they receive)",
    "similar": "the 50 most similar communities (negativity they send)",
}


def plain_did(d: dict) -> pd.Series:
    """A did_estimate result in plain words, in percentage points."""
    return pd.Series({"change vs comparison (points)": 100 * d["beta"],
                      "95 % range low": 100 * d["ci_low"], "95 % range high": 100 * d["ci_high"],
                      "p": d["p"], "communities studied": d["treated subs"], "comparison communities": d["control subs"]})


def ban_hypotheses(links: pd.DataFrame, emb: pd.DataFrame, banned: str, ban_date, also_banned=(),
                   weeks: int = 12, min_links: int = 1, min_active_weeks: int = 4, k_similar: int = 50,
                   n_per_treated: int = 3, placebo_weeks: int = 6) -> dict:
    """Did negativity go down after a ban, for three groups of communities?

    reactors:     subreddits with >= `min_links` links TO the banned subreddit(s) in the `weeks`
                  weeks before (they react to it); outcome = negative share of the links they send.
    triggers:     subreddits with >= `min_links` links FROM the banned subreddit(s) in the `weeks`
                  weeks before (it reacts to them); outcome = negative share of the links they
                  receive from others.
    similar:      the `k_similar` subreddits closest to the banned one in the embeddings (cosine),
                  with no link at all with it before the ban; outcome = negative share sent.
    Each group needs >= `min_active_weeks` active weeks (in the outcome's direction) before the ban.
    Controls: `n_per_treated` nearest pre-ban neighbours (activity, negative share) among active
    subreddits with no link with the banned ones, never in the 'similar' group. Links to or from
    the banned subreddits are removed from every outcome. Returns {group: result dict}."""
    T = pd.Timestamp(ban_date)
    removed = {banned, *also_banned}
    pre = links[(links["TIMESTAMP"] >= T - pd.Timedelta(weeks=weeks)) & (links["TIMESTAMP"] < T)]
    to_b = pre.loc[pre["TARGET_SUBREDDIT"].isin(removed), "SOURCE_SUBREDDIT"].value_counts()
    from_b = pre.loc[pre["SOURCE_SUBREDDIT"].isin(removed), "TARGET_SUBREDDIT"].value_counts()
    contact = set(ban_partners(links, removed, T, min_links=1).index)
    prof = {d: pre_period_profile(links, T, weeks=weeks, exclude=removed, direction=d) for d in ("sent", "received")}
    active = {d: set(p.index[p["active_weeks"] >= min_active_weeks]) - removed for d, p in prof.items()}
    e = emb.set_index("subreddit")
    X = normalize(e.to_numpy(float))
    sim = pd.Series(X @ X[e.index.get_loc(banned)], index=e.index).drop(list(removed), errors="ignore")
    sim = sim[sim.index.isin(active["sent"] - contact)]
    similar = set(sim.nlargest(k_similar).index)
    groups = {"reactors": (set(to_b.index[to_b >= min_links]) - removed, "sent"),
              "triggers": (set(from_b.index[from_b >= min_links]) - removed, "received"),
              "similar": (similar, "sent")}
    out = {}
    for name, (subs, direction) in groups.items():
        exposed = sorted(subs & active[direction])
        pool = sorted(active[direction] - contact - similar)
        controls, matches = match_controls(prof[direction], exposed, pool, n_per_treated=n_per_treated)
        exposed = sorted(set(matches["treated"]))
        panel = weekly_panel(links, set(exposed) | set(controls), T, weeks, weeks, exclude=removed, scope=direction)
        did = did_estimate(panel, exposed)
        fake = T - pd.Timedelta(weeks=placebo_weeks)
        pp = weekly_panel(links, set(exposed) | set(controls), fake, placebo_weeks, placebo_weeks,
                          exclude=removed, scope=direction)
        pp = pp[pp["rel_week"] < placebo_weeks]
        placebo = did_estimate(pp, exposed)
        series = {"studied": group_series(panel, exposed), "comparison": group_series(panel, controls)}
        out[name] = {"exposed": exposed, "controls": controls, "direction": direction, "panel": panel,
                     "did": did, "placebo": placebo, "series": series,
                     "event_study": event_study(panel, exposed, bin_weeks=2)}
    return {"banned": banned, "date": T, "removed": removed, "groups": out}


def ban_result_table(res: dict) -> pd.DataFrame:
    """One row per hypothesis, in plain words (shares and changes in percentage points)."""
    rows = {}
    for name, g in res["groups"].items():
        p = g["panel"].assign(post=g["panel"]["rel_week"] >= 0, studied=g["panel"]["sub"].isin(g["exposed"]))
        sh = p.groupby(["studied", "post"])[["neg", "links"]].sum()
        sh = 100 * sh["neg"] / sh["links"]
        d, pl = g["did"], g["placebo"]
        rows[name] = {"communities studied": len(g["exposed"]), "comparison communities": len(g["controls"]),
                      "studied: before (%)": sh.get((True, False)), "studied: after (%)": sh.get((True, True)),
                      "comparison: before (%)": sh.get((False, False)), "comparison: after (%)": sh.get((False, True)),
                      "change vs comparison (points)": 100 * d["beta"],
                      "95 % range": f"{100 * d['ci_low']:+.1f} to {100 * d['ci_high']:+.1f}",
                      "same test, fake date 6 weeks earlier (points)": 100 * pl["beta"]}
    t = pd.DataFrame(rows).T
    t.index.name = "hypothesis"
    return t


def plot_ban_group(g: dict, title: str, event_label: str = "ban", figsize=(10, 6)):
    """Two panels around the ban: weekly negative share of the studied group and its comparison
    group (top), and their difference per 2-week bin relative to the 2 weeks before (bottom).
    The weeks after the ban are shaded."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    for ax in (a1, a2):
        ax.axvspan(-0.5, 12, color="#f1ece4", zorder=0)
        ax.axvline(-0.5, color="black", lw=1.2)
        ax.grid(alpha=0.3)
    lab = "negativity received" if g["direction"] == "received" else "negativity sent"
    for (name, s), c in zip(g["series"].items(), [SERIES_COLORS["orange"], SERIES_COLORS["grey"]]):
        n = len(g["exposed"]) if name == "studied" else len(g["controls"])
        a1.plot(s.index, 100 * s["neg_share"], color=c, lw=2, marker="o", ms=3,
                label=f"{'communities studied' if name == 'studied' else 'matched comparison'} ({n})")
    a1.set_ylabel(f"{lab}:\n% of links negative")
    a1.legend(fontsize=8, loc="upper left")
    ymax = a1.get_ylim()[1]
    a1.text(-6, ymax * 0.97, f"before the {event_label}", ha="center", va="top", fontsize=9, color="#555555")
    a1.text(6, ymax * 0.97, f"after the {event_label}", ha="center", va="top", fontsize=9, color="#555555")
    es = g["event_study"]
    x = es["week_start"] + 1
    a2.errorbar(x, 100 * es["coef"], yerr=[100 * (es["coef"] - es["ci_low"]), 100 * (es["ci_high"] - es["coef"])],
                fmt="o", capsize=3, color=SERIES_COLORS["blue"])
    a2.axhline(0, color="grey", lw=1)
    a2.set_ylabel("studied − comparison\n(points, vs 2 weeks before)")
    a2.set_xlabel(f"weeks relative to the {event_label}")
    a1.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_ban_comparison(results: dict, figsize=(9, 4)):
    """Change vs comparison (points) with its 95 % range, for each ban x hypothesis."""
    rows = [(ban, h, 100 * g["did"]["beta"], 100 * g["did"]["ci_low"], 100 * g["did"]["ci_high"])
            for ban, r in results.items() for h, g in r["groups"].items()]
    fig, ax = plt.subplots(figsize=figsize)
    colors = [SERIES_COLORS["orange"], SERIES_COLORS["blue"]]
    hyp = list(HYPOTHESES)
    for i, ban in enumerate(results):
        sub = [r for r in rows if r[0] == ban]
        y = [hyp.index(r[1]) + (0.15 if i == 0 else -0.15) for r in sub]
        est = np.array([r[2] for r in sub])
        lo, hi = np.array([r[3] for r in sub]), np.array([r[4] for r in sub])
        ax.errorbar(est, y, xerr=[est - lo, hi - est], fmt="o", capsize=4, color=colors[i % 2], label=f"r/{ban}")
    ax.axvline(0, color="black", lw=1)
    ax.text(0, len(hyp) - 0.45, " no change", fontsize=8, va="bottom")
    ax.set_yticks(range(len(hyp)), [HYPOTHESES[h].split(" (")[0] for h in hyp], fontsize=9)
    ax.set_ylim(-0.6, len(hyp) - 0.3)
    ax.invert_yaxis()
    ax.set_xlabel("change after the ban vs matched comparison\n(percentage points, dot = estimate, bar = 95 % range)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Website charts (src/scripts/story_figures.ipynb). Informal wording, Plotly.
# --------------------------------------------------------------------------
def story_storm_membership(ov: dict, n_sources: int = 25, title: str = "", subtitle: str | None = None):
    """Who joined which of the largest storms: sources (rows) x storms (columns, by date)."""
    import plotly.graph_objects as go
    m = ov["members"].head(n_sources).astype(int)
    cols = sorted(m.columns, key=lambda c: c.split("(")[-1])
    m = m[cols]
    fig = go.Figure(go.Heatmap(z=m.to_numpy(), x=cols, y=[f"r/{s}" for s in m.index],
                               colorscale=[[0, "#f5f5f3"], [1, STORY_COLORS["real"]]], showscale=False, xgap=2, ygap=2,
                               hovertemplate="%{y} in the storm on %{x}: %{z}<extra></extra>"))
    story_layout(fig, title, subtitle, None, None, height=720, legend=False)
    fig.update_xaxes(tickangle=55, showgrid=False, tickfont=dict(size=10))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=11))
    return fig


def story_average_storm(storm_avg: pd.DataFrame, title: str = "", subtitle: str | None = None):
    """The average storm, all storms aligned at their peak day, with the normal level."""
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_scatter(x=storm_avg.index, y=storm_avg["q75"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=storm_avg.index, y=storm_avg["q25"], mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(244,114,48,0.15)", name="middle half of the storms", hoverinfo="skip")
    fig.add_scatter(x=storm_avg.index, y=storm_avg["mean"], mode="lines+markers", name="average storm",
                    line=dict(color=STORY_COLORS["negative"], width=2.5),
                    hovertemplate="%{x:+d} days: %{y:.2f} negative links / day<extra></extra>")
    fig.add_hline(y=storm_avg["baseline"].iloc[0], line=dict(color=STORY_COLORS["shuffled"], width=1.5, dash="dot"),
                  annotation_text="normal level", annotation_position="top left")
    return story_layout(fig, title, subtitle, "days before / after the peak", "negative links into the target per day")


def story_storms_per_target(per_target: pd.Series, n: int = 15, title: str = "", subtitle: str | None = None):
    """Horizontal bars: the targets hit by the most storms."""
    import plotly.graph_objects as go
    pt = per_target.head(n)[::-1]
    fig = go.Figure(go.Bar(x=pt.to_numpy(), y=[f"r/{s}" for s in pt.index], orientation="h",
                           marker_color=[STORY_COLORS["negative"] if v >= 2 else STORY_COLORS["calm"] for v in pt],
                           text=pt.to_numpy(), textposition="outside", hovertemplate="%{y}: %{x} storms<extra></extra>"))
    story_layout(fig, title, subtitle, "number of storms", None, height=560, legend=False)
    fig.update_xaxes(dtick=1)
    return fig


def story_chance_zone(tests: pd.DataFrame, mech: str, variant: str = "after", title: str = "",
                      subtitle: str | None = None, deltas=(1, 3, 7)):
    """Real data against chance, per time window (labels null): the grey zone is the 95 % range of the
    shuffled data and the dot is the real data, both as a difference from the shuffled mean (in %).
    A dot inside the zone is no more than chance. The raw percentages are written under each window."""
    import plotly.graph_objects as go
    t = tests.xs("labels", level="null").loc[(mech, variant)].loc[list(deltas)]
    rel = lambda c: 100 * (t[c] / t["null mean"] - 1)
    lo, hi, real = rel("null 2.5%"), rel("null 97.5%"), rel("observed")
    d = 2 if t["observed"].max() < 0.02 else 1                     # decimals of the raw percentages
    x = [f"<b>within {w:g} day{'s' if w > 1 else ''}</b><br>real {100 * o:.{d}f} %, shuffled {100 * m:.{d}f} %"
         for w, o, m in zip(deltas, t["observed"], t["null mean"])]
    raw = 100 * t[["observed", "null mean", "null 2.5%", "null 97.5%"]].to_numpy()
    fig = go.Figure()
    fig.add_bar(x=x, y=hi - lo, base=lo, width=0.5, name="what chance alone gives (95 % of the shuffles)",
                marker_color="rgba(154,154,148,0.4)", customdata=raw,
                hovertemplate="shuffled data: %{customdata[1]:.2f} % on average<br>95 % range: %{customdata[2]:.2f} "
                              "to %{customdata[3]:.2f} %<extra></extra>")
    fig.add_scatter(x=x, y=real, mode="markers+text", name="real data", customdata=raw,
                    marker=dict(size=15, color=STORY_COLORS["real"], line=dict(color="white", width=2)),
                    text=[f"{v:+.1f} %" for v in real], textposition="middle right",
                    hovertemplate="real data: %{customdata[0]:.2f} %<br>%{y:+.1f} % compared with shuffled data<extra></extra>")
    fig.add_hline(y=0, line=dict(color="#555555", width=1.2, dash="dot"))
    story_layout(fig, title, subtitle, None, "more or less often than in shuffled data")
    top = max(6.0, 1.35 * float(np.nanmax(np.abs([lo, hi, real]))))
    fig.update_yaxes(range=[-top, top], ticksuffix=" %", tickformat="+.0f", zeroline=False)
    fig.update_xaxes(showgrid=False)
    fig.update_layout(margin=dict(b=70))
    return fig


def story_storms_vs_shuffled(null: pd.Series, observed: int, title: str = "", subtitle: str | None = None,
                             bin_width: int = 5):
    """Shuffled-time test of the storms: histogram of the number of storms found in each shuffled
    copy of the data (`null`, one value per shuffle), against the number in the real data."""
    import plotly.graph_objects as go
    start = bin_width * np.floor(null.min() / bin_width)
    fig = go.Figure(go.Histogram(x=null, xbins=dict(start=start, size=bin_width), marker_color=STORY_COLORS["shuffled"],
                                 marker_line=dict(color="white", width=1.5),
                                 hovertemplate="%{x} storms: %{y} shuffles<extra></extra>"))
    top = np.histogram(null, bins=np.arange(start, null.max() + 2 * bin_width, bin_width))[0].max()
    fig.add_scatter(x=[observed, observed], y=[0, 0.8 * top], mode="lines", line=dict(color=STORY_COLORS["real"], width=4),
                    hovertemplate=f"real data: {observed} storms<extra></extra>")
    fig.add_annotation(x=observed, y=0.8 * top, text=f"<b>real data<br>{observed} storms</b>", showarrow=False, yanchor="bottom",
                       yshift=4, font=dict(size=14))
    fig.add_annotation(x=null.mean(), y=1.02 * top, text=f"<b>shuffled data<br>{null.mean():.0f} storms on average</b>",
                       showarrow=False, yanchor="bottom", yshift=4, font=dict(size=14))
    story_layout(fig, title, subtitle, "number of storms found", "number of shuffles", legend=False)
    fig.update_xaxes(range=[start - 3 * bin_width, observed + 5 * bin_width])
    fig.update_yaxes(range=[0, 1.3 * top])
    return fig


def story_counts_vs_share(elig: pd.DataFrame, roles: pd.DataFrame, labels=(), title: str = "", subtitle: str | None = None):
    """Number of negative links written (log x) vs share of negative links (y), coloured by story role."""
    import plotly.graph_objects as go
    fig = go.Figure()
    r = roles.loc[elig.index, "role"].map(STORY_ROLES).fillna("Calm")
    for role in ["Calm", "Target", "Reactor", "Feuder"]:
        d = elig[r == role]
        fig.add_scatter(x=d["neg_out"] + 1, y=d["neg_out_share_smooth"], mode="markers", name=f"{role} ({len(d)})",
                        marker=dict(size=6 if role == "Calm" else 8, color=STORY_ROLE_COLORS[role],
                                    opacity=0.5 if role == "Calm" else 0.85, line=dict(color="white", width=0.6)),
                        text=d.index, customdata=d["out"],
                        hovertemplate="<b>r/%{text}</b><br>%{x} negative links (of %{customdata})<br>%{y:.1f} % of its links are negative<extra></extra>")
    for s in labels:
        fig.add_annotation(x=np.log10(elig.loc[s, "neg_out"] + 1), y=elig.loc[s, "neg_out_share_smooth"], text=f"r/{s}",
                           showarrow=True, arrowhead=0, ax=16, ay=-16, font=dict(size=10), arrowcolor="#888888")
    fig.update_xaxes(type="log")
    fig.update_yaxes(ticksuffix=" %")
    return story_layout(fig, title, subtitle, "negative links it writes (+1, log scale)", "share of its links that are negative",
                        height=580)


def story_ban_panel(res: dict, group: str = "reactors", title: str = "", subtitle: str | None = None,
                    event_label: str = "ban"):
    """Weekly share of negative links of one group of `ban_hypotheses` (by default the banned community's
    reactors) vs its matched comparison, with the weeks after the ban shaded."""
    import plotly.graph_objects as go
    names = {"reactors": ("communities that linked to it", "similar communities that never did"),
             "triggers": ("communities it linked to", "similar communities it never linked to"),
             "similar": ("the 50 most similar communities", "other comparable communities")}[group]
    fig = go.Figure()
    for key, name, col in zip(["studied", "comparison"], names, [STORY_COLORS["negative"], STORY_COLORS["shuffled"]]):
        s = res["groups"][group]["series"][key]
        fig.add_scatter(x=s.index, y=100 * s["neg_share"], mode="lines+markers", line=dict(color=col, width=2.5),
                        marker=dict(size=6), name=name, hovertemplate="week %{x}: %{y:.1f} % negative<extra>" + name + "</extra>")
    fig.add_vrect(x0=-0.5, x1=11.5, fillcolor="#e9dfd0", opacity=0.6, line_width=0, layer="below")
    fig.add_vline(x=-0.5, line=dict(color="#333333", width=1.2))
    for x, txt in [(-6.5, "before"), (5.5, f"after the {event_label}")]:
        fig.add_annotation(x=x, y=0.04, yref="y domain", text=txt, showarrow=False, font=dict(size=13, color="#555555"))
    story_layout(fig, title, subtitle, f"weeks before / after the {event_label}", "% of their links that are negative")
    fig.update_xaxes(range=[-12.5, 11.5])
    fig.update_yaxes(ticksuffix=" %", rangemode="tozero")
    return fig


def story_where_anger_went(reds: dict, title: str = "", subtitle: str | None = None):
    """Side-by-side horizontal bars: negative links of the banned community's attackers by target,
    12 weeks before vs after, one panel per ban."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=len(reds), subplot_titles=[f"r/{b}" for b in reds], horizontal_spacing=0.22)
    for i, (ban, red) in enumerate(reds.items(), 1):
        bt = red["by_target"]
        lab = [("all other targets" if t == "other" else f"r/{t.replace('(banned) ', '')}" + (" (banned)" if t.startswith("(banned)") else ""))
               for t in bt.index]
        for per, col in [("before", STORY_COLORS["shuffled"]), ("after", STORY_COLORS["negative"])]:
            fig.add_bar(y=lab, x=bt[per], orientation="h", name=f"12 weeks {per}", marker_color=col, legendgroup=per,
                        showlegend=(i == 1), hovertemplate="%{y}: %{x} negative links<extra>" + per + "</extra>", row=1, col=i)
        fig.update_yaxes(autorange="reversed", row=1, col=i)
    story_layout(fig, title, subtitle, "negative links", None, height=620)
    fig.update_layout(barmode="group", margin=dict(b=100),          # legend below: above, it covers the panel names
                      legend=dict(x=0.5, xanchor="center", yref="container", y=0.01, yanchor="bottom"))
    return fig


def story_period_ratio_bars(el_tests: pd.DataFrame, title: str = "", subtitle: str | None = None, delta: float = 1):
    """Real ÷ shuffled for the three mechanisms, reference year vs campaign year (labels null)."""
    import plotly.graph_objects as go
    t = (el_tests.xs("labels", level="null").reset_index()
         .query("delta_days == @delta and variant in ['after', 'any target']").set_index(["period", "mechanism"]))
    names = {"chaining": "passing it on", "retaliation": "shouting back", "carry-over": "staying negative"}
    fig = go.Figure()
    for per, col, lab in [("reference year", STORY_COLORS["shuffled"], "2015 (Feb 2015 - Jan 2016)"),
                          ("campaign year", STORY_COLORS["negative"], "election year (Feb 2016 - Jan 2017)")]:
        s = t.loc[per].reindex(list(names))
        fig.add_bar(x=[names[m] for m in s.index], y=s["ratio"], name=lab, marker_color=col, customdata=s["p"],
                    text=[f"×{r:.2f}" for r in s["ratio"]], textposition="outside",
                    hovertemplate="%{x}: real ÷ shuffled = %{y:.2f} (p = %{customdata:.3f})<extra></extra>")
    fig.add_hline(y=1, line=dict(color="#555555", width=1.2))
    story_layout(fig, title, subtitle, None, "real ÷ shuffled (1 = no more than chance)")
    fig.update_layout(barmode="group", bargap=0.35)
    return fig
