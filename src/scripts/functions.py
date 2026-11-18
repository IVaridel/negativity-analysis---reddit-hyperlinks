from __future__ import annotations

import inspect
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


EXPECTED_COLUMNS = [
    "SOURCE_SUBREDDIT",
    "TARGET_SUBREDDIT",
    "POST_ID",
    "TIMESTAMP",
    "POST_LABEL",
    "POST_PROPERTIES",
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

MODERATION_EVENTS = {
    "beatingwomen banned":               "2014-06-09",
    "Pao becomes interim CEO":           "2014-11-10",  # verify; sources say Nov 2014
    "Revenge-porn ban":                  "2015-02-24",  # verify; sources say Feb 2015
    "Anti-harassment policy announced":  "2015-05-14",
    "FPH + 4 subs banned":               "2015-06-10",
    #"Victoria Taylor fired":             "2015-07-02",
    "Blackout (mods privatise subs)":    "2015-07-03",  # verify; roughly July 2-3
    #"Pao apologises":                    "2015-07-06",
    "Pao resigns, Huffman CEO":          "2015-07-10",
    #"Huffman previews quarantine":       "2015-07-29",  # verify; announcement reported ~this date
    "New content policy + CoonTown ban": "2015-08-05",
}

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

def subreddit_table(links: pd.DataFrame) -> pd.DataFrame:
    """One row per subreddit: links sent/received, negative (-1) and non-negative (+1) counts and shares (%)."""
    neg = links["LINK_SENTIMENT"].eq(-1)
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


def property_sentiment_gap(props: pd.DataFrame, sentiment: pd.Series, top: int = 15):
    """Correlation of each feature with 'link is negative' (1/0)."""
    is_neg = (sentiment == -1).astype(float).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):  # constant columns give NaN
        corr = props.apply(lambda col: np.corrcoef(col.to_numpy(), is_neg)[0, 1])
    corr = corr.rename("corr_with_negative").dropna()
    return corr.reindex(corr.abs().sort_values(ascending=False).index).head(top).round(3)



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

def add_events_to_plot(ax, events: dict, show_key: bool = True, number_lines: bool = True,
                       min_gap: float = 0.03, **line_kw):
    """Mark events with numbered dashed lines and list the numbers in a key.

    Long event names are not written on the plot, so close dates do not overlap.
    Numbers that are closer than `min_gap` (fraction of the x-range) are pushed
    onto a lower row. The key is placed to the right of the axes.
    """
    xmin, xmax = ax.get_xlim()
    trans = ax.get_xaxis_transform()          # x in data units, y in axes fraction
    kw = dict(color="grey", ls="--", lw=1, alpha=0.8) | line_kw

    inside = sorted(
        (pd.Timestamp(date), name) for name, date in events.items()
        if xmin <= ax.xaxis.convert_units(pd.Timestamp(date)) <= xmax
    )
    last_x_per_row: list[float] = []
    key = []
    for i, (x, name) in enumerate(inside, start=1):
        ax.axvline(x, **kw)
        key.append(f"{i:>2}  {x:%Y-%m-%d}  {name}")
        if not number_lines:
            continue
        frac = (ax.xaxis.convert_units(x) - xmin) / (xmax - xmin)
        row = next((r for r, last in enumerate(last_x_per_row) if frac - last >= min_gap),
                   len(last_x_per_row))
        if row == len(last_x_per_row):
            last_x_per_row.append(frac)
        else:
            last_x_per_row[row] = frac
        ax.text(x, 0.98 - 0.05 * row, str(i), transform=trans, ha="center", va="top",
                fontsize=8, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="grey", lw=0.5))
    if show_key and key:
        ax.text(1.01, 1.0, "Events\n" + "\n".join(key), transform=ax.transAxes,
                ha="left", va="top", fontsize=8, family="monospace")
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


def plot_clusters_umap(clustered_df, dimension=2, point_size=4, title="Subreddit embeddings, UMAP projection"):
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

    Returns:
        (fig, coords): The figure and the UMAP coordinates (n x dimension).
    """
    if dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")

    # On umap-learn >= 0.6, compatibility_layout=True keeps the 0.5.x layout (and
    # silences its FutureWarning); older versions don't accept the argument.
    # n_jobs=1 is what random_state forces anyway.
    umap_kwargs = dict(n_components=dimension, metric="cosine", random_state=42, n_jobs=1)
    if "compatibility_layout" in inspect.signature(umap.UMAP.__init__).parameters:
        umap_kwargs["compatibility_layout"] = True
    coords = umap.UMAP(**umap_kwargs).fit_transform(_embedding_matrix(clustered_df))
    labels = clustered_df["cluster"].to_numpy()

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d" if dimension == 3 else None)

    for cid in np.unique(labels):
        mask = labels == cid
        color, marker = cluster_style(int(cid))
        pts = [coords[mask, d] for d in range(dimension)]
        ax.scatter(*pts, s=point_size, color=color, marker=marker, alpha=0.7,
                   label=f"{cid} (n={mask.sum()})", linewidths=0)
        center = [np.median(p) for p in pts]
        ax.text(*center, str(cid), fontsize=9, fontweight="bold", ha="center", va="center",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor=color, lw=1.5))

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    if dimension == 3:
        ax.set_zlabel("UMAP 3")
    ax.set_title(title)
    ax.legend(title="Cluster", loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8,
              markerscale=8 / max(point_size, 1) ** 0.5, ncol=1 + (len(np.unique(labels)) > 15))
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