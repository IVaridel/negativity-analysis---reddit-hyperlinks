#gitfrom __future__ import annotations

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
    """Combine two links tables, keeping only the columns in EXPECTED_COLUMNS."""
    links1["HYPERLINK_LOCATION"] = "body"
    links2["HYPERLINK_LOCATION"] = "title"
    out = pd.concat([links1, links2], axis=0, ignore_index=True)

    return out.copy()

def remove_low_activity(
    links: pd.DataFrame,
    period_minimum: float = 1,
    period: str = "W",
    direction: str = "both",       # "out", "in", or "both" (out + in added)
    endpoints: str = "both",       # "source", "target", or "both" must be active
    mode: str = "per_period",      # "per_period", "mean" or "median"
) -> pd.DataFrame:
    """Keep links whose endpoint subreddit(s) are active enough.

    mode="per_period": a subreddit counts only in the periods where it has >= `minimum` links.
    mode="mean":   a subreddit is kept (in all its periods) if its mean links per period
                   over every period in the data's span (empty ones count as 0) is >= `minimum`.
    mode="median": same, but with the median instead of the mean.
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

# --------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------
def sentiment_balance(links: pd.DataFrame) -> pd.DataFrame:
    counts = links["LINK_SENTIMENT"].value_counts().sort_index()
    return pd.DataFrame({"links": counts, "share": (counts / counts.sum()).round(4)})

def subreddit_table(links: pd.DataFrame) -> pd.DataFrame:
    """One row per subreddit: links sent/received, negative/neutral-positive counts and shares (%)."""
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
    t["pos_out"] = t["out"] - t["neg_out"]
    t["pos_in"] = t["in"] - t["neg_in"]
    for name, num, den in [
        ("neg_out_share", "neg_out", "out"), ("neg_in_share", "neg_in", "in"),
        ("pos_out_share", "pos_out", "out"), ("pos_in_share", "pos_in", "in"),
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
    """Top n subreddits by `stat` (e.g. 'neg_out_share', 'neg_in_share', 'pos_out_share',
    'pos_in_share', or a count such as 'neg_out'), with sent/received totals alongside.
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
def _mark_events(ax, events: dict | None):
    for name, date in (events or {}).items():
        ax.axvline(pd.Timestamp(date), color="grey", ls="--", lw=0.8)
        ax.text(pd.Timestamp(date), ax.get_ylim()[1], f" {name}", rotation=90,
                va="top", fontsize=7, color="grey")


def plot_periodicaly(links: pd.DataFrame, events: dict | None = EVENTS):
    wk = period_counts(links, period="W")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(wk.index, wk["links"])
    axes[0].set_ylabel("links per week")
    axes[1].plot(wk.index, wk["neg_share"], color="tab:red")
    axes[1].set_ylabel("share negative")
    for ax in axes:
        _mark_events(ax, events)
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

def add_events_to_plot(ax, events: dict, stagger: bool = True, **line_kw):
    """Draw a dashed vertical line and a label above the axes for each event."""
    xmin, xmax = ax.get_xlim()
    trans = ax.get_xaxis_transform()          # x in data units, y in axes fraction
    kw = dict(color="grey", ls="--", lw=1, alpha=0.8) | line_kw

    for i, (name, date) in enumerate(events.items()):
        x = pd.Timestamp(date)
        if not (xmin <= ax.xaxis.convert_units(x) <= xmax):
            continue                           # skip events outside the plotted range
        ax.axvline(x, **kw)
        y = 1.02 + (0.12 * (i % 2) if stagger else 0)   # alternate heights to reduce overlap
        ax.text(x, y, name, transform=trans, rotation=45,
                ha="left", va="bottom", fontsize=8)
    return ax


# --------------------------------------------------------------------------
# Cluster function
# --------------------------------------------------------------------------





def find_clusters(df, n_clusters=10):
    """
    Groups communities using K-means on L2-normalized embeddings.

    Parameters:
        df (pd.DataFrame): Community names in the first column,
                           embeddings in the remaining columns.
        n_clusters (int): Number of clusters to create.

    Returns:
        pd.DataFrame: Original DataFrame with an additional 'cluster' column.
    """

    # Select and normalize embeddings
    X = normalize(df.iloc[:, 1:], norm="l2")

    # Apply K-means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X)

    # Add cluster labels
    clustered_df = df.copy()
    clustered_df["cluster"] = clusters

    return clustered_df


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
        clustered_df (pd.DataFrame): Output of find_clusters (subreddit names in the
                                     first column, cluster labels in cluster_col).
        cluster_id (int): The cluster to keep.
        mode (str): "both"   -> source AND target in the cluster (intra-cluster links)
                    "source" -> source in the cluster
                    "target" -> target in the cluster
                    "either" -> source OR target in the cluster
        cluster_col (str): Name of the column holding the cluster labels.

    Returns:
        pd.DataFrame: Filtered hyperlinks.
    """
    names = clustered_df.loc[clustered_df[cluster_col] == cluster_id, clustered_df.columns[0]]
    members = set(names.astype(str).str.lower())

    src = links["SOURCE_SUBREDDIT"].astype(str).str.lower().isin(members)
    tgt = links["TARGET_SUBREDDIT"].astype(str).str.lower().isin(members)

    masks = {"both": src & tgt, "source": src, "target": tgt, "either": src | tgt}
    if mode not in masks:
        raise ValueError(f"mode must be one of {list(masks)}, got {mode!r}")

    return links[masks[mode]].reset_index(drop=True)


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
        clustered_df (pd.DataFrame): Output of find_clusters (subreddit names in the
                                     first column, cluster labels in cluster_col).
        cluster_id (int): The cluster to keep.
        mode (str): "both"   -> source AND target in the cluster (intra-cluster links)
                    "source" -> source in the cluster
                    "target" -> target in the cluster
                    "either" -> source OR target in the cluster
        cluster_col (str): Name of the column holding the cluster labels.

    Returns:
        pd.DataFrame: Filtered hyperlinks.
    """
    names = clustered_df.loc[clustered_df[cluster_col] == cluster_id, clustered_df.columns[0]]
    members = set(names.astype(str).str.lower())

    src = links["SOURCE_SUBREDDIT"].astype(str).str.lower().isin(members)
    tgt = links["TARGET_SUBREDDIT"].astype(str).str.lower().isin(members)

    masks = {"both": src & tgt, "source": src, "target": tgt, "either": src | tgt}
    if mode not in masks:
        raise ValueError(f"mode must be one of {list(masks)}, got {mode!r}")

    return links[masks[mode]].reset_index(drop=True)


def plot_clusters_umap(clustered_df, dimension=2):
    """
    Visualizes communities and their clusters using a 2D or 3D UMAP projection.
    Displays each cluster number at its center.

    Parameters:
        clustered_df (pd.DataFrame): DataFrame with community names in the first
                                     column, embeddings in the remaining columns,
                                     and a 'cluster' column.
        dimension (int): Number of dimensions (2 or 3).

    Returns:
        None: Displays a UMAP scatter plot.
    """

    # Select embedding vectors
    X = clustered_df.iloc[:, 1:-1]

    # Ensure dimension is either 2 or 3
    if dimension not in [2, 3]:
        dimension = 2

    # Apply UMAP
    coords = umap.UMAP(
        n_components=dimension,
        metric="cosine",
        random_state=42
    ).fit_transform(X)

    n_clusters = clustered_df["cluster"].nunique()

    cmap = plt.get_cmap("tab20", n_clusters)
    
    norm = mcolors.BoundaryNorm(
    np.arange(-0.5, n_clusters + 0.5, 1),
    cmap.N)

    # Create cluster labels
    labels = clustered_df["cluster"]

    if dimension == 2:
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111)

        scatter = plt.scatter(
            coords[:, 0], coords[:, 1],
            c=labels,
            cmap=cmap,
            norm=norm,
            s=2
        )

        # Add cluster numbers at their centers
        for cluster_id in labels.unique():
            mask = labels == cluster_id
            center_x = coords[mask, 0].mean()
            center_y = coords[mask, 1].mean()

            ax.text(
                center_x, center_y,
                str(cluster_id),
                fontsize=12,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="black")
            )

        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_title("Reddit communities - UMAP clusters")
        


    else:
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection="3d")

        scatter = ax.scatter(
            coords[:, 0], coords[:, 1], coords[:, 2],
            c=labels,
            cmap=cmap,
            norm=norm,
            s=2
        )

        # Add cluster numbers at their centers
        for cluster_id in labels.unique():
            mask = labels == cluster_id
            center_x = coords[mask, 0].mean()
            center_y = coords[mask, 1].mean()
            center_z = coords[mask, 2].mean()

            ax.text(
                center_x, center_y, center_z,
                str(cluster_id),
                fontsize=8,
                fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.8)
            )

        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_zlabel("UMAP 3")
        ax.set_title("Reddit communities - UMAP clusters")

    plt.colorbar(
        scatter,
        ax=ax,
        ticks=np.arange(n_clusters),
        boundaries=np.arange(-0.5, n_clusters + 0.5, 1),
        spacing="uniform",
        label="Cluster number")
    
    plt.show()



def create_knn_graph(knn_df):
    """
    Creates a graph of Reddit communities based on their K nearest neighbors.

    Parameters:
        knn_df (pd.DataFrame): Output of find_knn(), containing subreddit
                               names and their nearest neighbors.

    Returns:
        nx.Graph: Network graph with communities as nodes
    """

    G = nx.Graph()

    # Creation of the graph, communities by communities
    for _, row in knn_df.iterrows():
        source = row["subreddit"]

        for neighbor in row["neighbors"]:
            G.add_edge(source, neighbor)

    return G

def find_knn(df, k=5):
    """
    Finds the k most similar communities for each subreddit
    using cosine similarity between their embeddings.

    Parameters:
        df (pd.DataFrame): Community names in the first column,
                           embeddings in the remaining columns.
        k (int): Number of nearest neighbors to find.

    Returns:
        pd.DataFrame: Table containing each community and its k nearest neighbors.
    """

    # Extract community names and embeddings
    names = df.iloc[:, 0]
    X = df.iloc[:, 1:]

    # Fit nearest neighbors model
    knn = NearestNeighbors(n_neighbors=k + 1, metric="cosine")
    knn.fit(X)

    # Find nearest neighbors
    distances, indices = knn.kneighbors(X)

    # Create results
    results = []

    for i in range(len(names)):
        neighbors = []

        for j in range(1, k + 1):  # Skip the community itself
            neighbors.append(names.iloc[indices[i, j]])

        results.append({
            "subreddit": names.iloc[i],
            "neighbors": neighbors
        })

    return pd.DataFrame(results)


def plot_knn_graph(G, shownames=True, font=7, title="KNN graph",
                   highlighted_communities=None):
    """
    Visualizes a KNN graph of Reddit communities.
    Parameters:
        G (nx.Graph): NetworkX graph containing communities and weighted edges.
        shownames (boolean)   : true to show names, false to hide them
        font (int) : fontsize of the names
        title (string) : title of the graph
        highlighted_communities (list): Communities to highlight in red.

    Returns:
        None: Displays the graph.

    """

    plt.figure(figsize=(14, 10))

    # Calculate node positions
    pos = nx.spring_layout(G, weight="weight", seed=42)

    # Draw edges
    nx.draw_networkx_edges(
        G, pos,
        alpha=0.3,
        width=0.5
    )

    # Define node colors
    highlighted_communities = highlighted_communities or []

    node_colors = [
        "red" if node in highlighted_communities else "steelblue"
        for node in G.nodes()
    ]

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos,
        node_size=10,
        node_color=node_colors
    )

    # Show names
    if shownames:
        nx.draw_networkx_labels(G, pos, font_size=font)

    plt.title(title)
    plt.axis("off")
    plt.show()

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