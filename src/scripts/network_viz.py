"""Network visualisation of negativity between subreddits (Tim & Nicolas).

Pipeline (see README "Network visualisation Methods"):
    links  -> select_population()        which subreddits are in the graph (states the filter)
           -> node_negativity()          Bayesian-smoothed negative share per subreddit
           -> build_graph()              directed, weighted nx.DiGraph (one edge per A->B pair)
           -> add_clusters()             topic cluster per node (k-means on embeddings)
           -> filter_edges()             keep each node's strongest edges (proportional k)
           -> fa2_layout() / embedding_layout()
           -> draw_network()             matplotlib figure

All time-dependent figures should reuse ONE layout so frames are comparable.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

import functions as fn

LINK_COLUMNS = ["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "POST_ID", "TIMESTAMP",
                "LINK_SENTIMENT"]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_links(data_dir, columns=LINK_COLUMNS) -> pd.DataFrame:
    """Body + title hyperlinks with only the columns the graph needs (faster, smaller)."""
    data_dir = Path(data_dir)
    parts = [
        pd.read_csv(data_dir / f"soc-redditHyperlinks-{loc}.tsv", sep="\t",
                    usecols=columns, parse_dates=["TIMESTAMP"])
        for loc in ("body", "title")
    ]
    return fn.fuse_og_datasets(*parts)


def select_population(links: pd.DataFrame, period_minimum: float = 10,
                      mode: str = "median", period: str = "W") -> tuple[pd.DataFrame, str]:
    """Links between active subreddits, plus a one-line description of the rule.

    Uses fn.remove_low_activity with direction='both' (in + out links) and
    endpoints='both' (source AND target must be active). The returned description
    should go in every figure caption: the filter defines the population shown.
    """
    sub = fn.remove_low_activity(links, period_minimum=period_minimum, period=period,
                                 direction="both", endpoints="both", mode=mode)
    n_nodes = len(pd.unique(pd.concat([sub["SOURCE_SUBREDDIT"], sub["TARGET_SUBREDDIT"]])))
    rule = (f"subreddits with {mode} >= {period_minimum:g} links (in+out) per "
            f"{ {'W': 'week', 'M': 'month'}.get(period, period) }; {n_nodes} subreddits, "
            f"{len(sub):,} links")
    return sub, rule


def clusters_for(emb: pd.DataFrame, n_clusters: int = 25,
                 cache: str | Path | None = None) -> pd.Series:
    """subreddit -> k-means cluster id (Joaquin's fn.find_clusters), cached to CSV."""
    if cache is not None and Path(cache).exists():
        return pd.read_csv(cache, index_col=0)["cluster"]
    clustered = fn.find_clusters(emb, n_clusters=n_clusters)
    out = clustered.set_index("subreddit")["cluster"]
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(cache)
    return out


# --------------------------------------------------------------------------
# Negativity
# --------------------------------------------------------------------------
def beta_prior(k: pd.Series, n: pd.Series, min_n: int = 20,
               default_strength: float = 20.0) -> tuple[float, float]:
    """Empirical-Bayes Beta(alpha, beta) prior for per-subreddit negative shares.

    Mean = global negative rate p_bar = sum(k) / sum(n). Strength alpha + beta is
    estimated by the method of moments from subreddits with n >= min_n: the spread of
    their raw shares minus the binomial noise expected from their sizes. Falls back to
    `default_strength` if the spread is not larger than the noise.
    """
    p_bar = k.sum() / n.sum()
    big = n >= min_n
    p_hat = k[big] / n[big]
    noise = (p_bar * (1 - p_bar) / n[big]).mean()
    between_var = p_hat.var() - noise
    if big.sum() < 10 or between_var <= 0:
        strength = default_strength
    else:
        strength = max(p_bar * (1 - p_bar) / between_var - 1, 1.0)
    return p_bar * strength, (1 - p_bar) * strength


def smoothed_share(k, n, alpha: float, beta: float):
    """(k + alpha) / (n + alpha + beta): pulled toward the prior mean when n is small."""
    return (k + alpha) / (n + alpha + beta)


def node_negativity(links: pd.DataFrame, prior: tuple[float, float] | None = None) -> pd.DataFrame:
    """Per subreddit: out/in link counts, raw and smoothed negative share of OUTGOING links.

    Columns: out, in, total, neg_out, neg_in, p_hat, p_tilde.
    p_tilde = (neg_out + alpha) / (out + alpha + beta); subreddits that send no links
    get the prior mean. Returns the prior used in .attrs["prior"].
    """
    t = fn.subreddit_table(links)[["out", "in", "total", "neg_out", "neg_in"]].copy()
    if prior is None:
        prior = beta_prior(t["neg_out"], t["out"])
    a, b = prior
    t["p_hat"] = t["neg_out"] / t["out"].where(t["out"] > 0)
    t["p_tilde"] = smoothed_share(t["neg_out"], t["out"], a, b)
    t.attrs["prior"] = prior
    return t


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------
def build_graph(links: pd.DataFrame, nodes: pd.DataFrame | None = None,
                drop_self_loops: bool = True) -> nx.DiGraph:
    """Directed graph, one edge per (source, target) pair.

    Edge attributes: weight (number of links), neg (negative links), neg_share
    (raw), neg_tilde (smoothed with the same prior as the nodes).
    Node attributes: every column of `nodes` (default: node_negativity(links)).
    """
    if nodes is None:
        nodes = node_negativity(links)
    a, b = nodes.attrs.get("prior", beta_prior(nodes["neg_out"], nodes["out"]))

    e = (links.assign(neg=links["LINK_SENTIMENT"].eq(-1))
              .groupby(["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT"], observed=True)
              .agg(weight=("neg", "size"), neg=("neg", "sum"))
              .reset_index())
    if drop_self_loops:
        e = e[e["SOURCE_SUBREDDIT"] != e["TARGET_SUBREDDIT"]]
    e["neg_share"] = e["neg"] / e["weight"]
    e["neg_tilde"] = smoothed_share(e["neg"], e["weight"], a, b)

    G = nx.from_pandas_edgelist(e, "SOURCE_SUBREDDIT", "TARGET_SUBREDDIT",
                                edge_attr=["weight", "neg", "neg_share", "neg_tilde"],
                                create_using=nx.DiGraph)
    attrs = nodes.loc[nodes.index.intersection(list(G.nodes))].to_dict("index")
    nx.set_node_attributes(G, attrs)
    G.graph["prior"] = (a, b)
    return G


def add_clusters(G: nx.Graph, clusters: pd.Series, missing: int = -1) -> nx.Graph:
    """Set node attribute 'cluster' (`missing` for subreddits without an embedding)."""
    nx.set_node_attributes(G, {n: int(clusters.get(n, missing)) for n in G.nodes}, "cluster")
    return G


def filter_edges(G: nx.DiGraph, frac: float = 0.2, k_min: int = 1,
                 weight: str = "weight") -> nx.DiGraph:
    """Keep, for every node, its top `frac` outgoing edges by weight (at least k_min).

    Proportional k: hubs keep more edges than small nodes, but every node keeps its
    strongest link. An edge kept by its source stays. Nodes are never removed, so the
    filtered graph can still have isolated nodes (a threshold doesn't guarantee
    connectivity).
    """
    keep = []
    for u in G.nodes:
        out = sorted(G.out_edges(u, data=weight), key=lambda e: -e[2])
        k = max(k_min, int(np.ceil(frac * len(out))))
        keep += [(a, b) for a, b, _ in out[:k]]
    H = G.edge_subgraph(keep).copy()
    H.add_nodes_from(G.nodes(data=True))
    H.graph.update(G.graph)
    return H


# --------------------------------------------------------------------------
# Layouts
# --------------------------------------------------------------------------
def fa2_layout(G: nx.Graph, iterations: int = 2000, seed: int = 0,
               scaling: float = 2.0, gravity: float = 1.0, lin_log: bool = False,
               dissuade_hubs: bool = False, strong_gravity: bool = False,
               weight: str | None = "log_weight") -> dict:
    """ForceAtlas2 positions (networkx implementation).

    The graph is made undirected (A->B and B->A links summed) and the edge weight is
    log(1 + links) by default, so a few huge edges don't collapse the layout.
    lin_log=True gives tighter, better separated communities; dissuade_hubs pushes
    hubs to the periphery of their group (Gephi's 'dissuade hubs').
    """
    U = nx.Graph()
    U.add_nodes_from(G.nodes)
    for u, v, w in G.edges(data="weight", default=1):     # merge A->B and B->A
        old = U.get_edge_data(u, v, {"weight": 0})["weight"]
        U.add_edge(u, v, weight=old + w)
    for u, v, d in U.edges(data=True):
        d["log_weight"] = np.log1p(d["weight"])

    pos = nx.forceatlas2_layout(U, max_iter=iterations, scaling_ratio=scaling,
                                gravity=gravity, linlog=lin_log,
                                distributed_action=dissuade_hubs,
                                strong_gravity=strong_gravity, weight=weight, seed=seed)
    return {n: np.asarray(p) for n, p in pos.items()}


def embedding_layout(G: nx.Graph, emb: pd.DataFrame, seed: int = 42,
                     n_neighbors: int = 15, min_dist: float = 0.3) -> dict:
    """2-D UMAP of the graph nodes' embeddings: position = audience similarity.

    Nodes without an embedding are placed at the weighted mean of their neighbours
    (or the centre if they have none), so they are drawn but clearly not 'topical'.
    """
    import umap

    e = emb.set_index("subreddit")
    have = [n for n in G.nodes if n in e.index]
    xy = umap.UMAP(n_components=2, metric="cosine", n_neighbors=n_neighbors,
                   min_dist=min_dist, random_state=seed).fit_transform(e.loc[have])
    pos = dict(zip(have, xy))
    centre = xy.mean(axis=0)
    for n in G.nodes:
        if n in pos:
            continue
        nb = [(m, G.get_edge_data(n, m, G.get_edge_data(m, n, {})).get("weight", 1))
              for m in nx.all_neighbors(G, n) if m in pos]
        if nb:
            w = np.array([x[1] for x in nb], float)
            pos[n] = np.average([pos[m] for m, _ in nb], axis=0, weights=w)
        else:
            pos[n] = centre
    return pos


def normalise_layout(pos: dict) -> dict:
    """Rescale positions to [-1, 1] on the larger axis (keeps aspect ratio)."""
    xy = np.array(list(pos.values()), float)
    c = (xy.max(0) + xy.min(0)) / 2
    s = (xy.max(0) - xy.min(0)).max() / 2 or 1
    return {n: (np.asarray(p) - c) / s for n, p in pos.items()}


# --------------------------------------------------------------------------
# Edge bundling
# --------------------------------------------------------------------------
def bundle_edges(G: nx.DiGraph, pos: dict, weight: str | None = "log_weight",
                 initial_bandwidth: float = 0.05, decay: float = 0.7,
                 iterations: int = 4, **params) -> dict:
    """Kernel-density edge bundling (datashader.bundling.hammer_bundle).

    Returns {(u, v): (n, 2) array} with one bundled path per edge, so edges keep
    their own colour/opacity when drawn. Bundling ignores direction: A->B and B->A
    follow the same cable. Positions should be normalised (normalise_layout) since
    the bandwidth is in layout units.
    Parameters: initial_bandwidth (larger -> fewer, fatter cables), decay (how fast
    the bandwidth shrinks per iteration), iterations.
    """
    from datashader.bundling import hammer_bundle

    names = list(G.nodes)
    idx = {n: i for i, n in enumerate(names)}
    xy = np.array([pos[n] for n in names], float)
    nodes = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]})
    elist = list(G.edges(data="weight"))
    edges = pd.DataFrame({"source": [idx[u] for u, _, _ in elist],
                          "target": [idx[v] for _, v, _ in elist],
                          "edge_id": np.arange(len(elist))})
    kw = dict(initial_bandwidth=initial_bandwidth, decay=decay, iterations=iterations,
              include_edge_id=True) | params
    if weight == "log_weight":
        edges["weight"] = np.log1p([w for *_, w in elist])
        kw["weight"] = "weight"
    elif weight is not None:
        edges["weight"] = [G.edges[u, v][weight] for u, v, _ in elist]
        kw["weight"] = "weight"
    else:
        kw["weight"] = None
    out = hammer_bundle(nodes, edges, **kw).dropna()
    paths = {}
    for eid, grp in out.groupby("edge_id", sort=False):
        u, v, _ = elist[int(eid)]
        paths[(u, v)] = grp[["x", "y"]].to_numpy()
    return paths


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
N_CLUSTERS = 25
NO_CLUSTER_COLOUR = (0.6, 0.6, 0.6)


def cluster_colours(n_clusters: int = N_CLUSTERS) -> dict:
    """Fixed cluster id -> colour map (same colours in every figure / frame)."""
    pal = dict(enumerate(fn.cluster_palette(n_clusters)))
    pal[-1] = NO_CLUSTER_COLOUR
    return pal


def curved_edge(p, q, rad: float = 0.15, n: int = 16) -> np.ndarray:
    """Quadratic Bezier from p to q bending to the RIGHT of the direction p->q.

    With this convention A->B and B->A are two separate arcs, so direction can be read
    without arrowheads (state the convention in the caption).
    """
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    ctrl = (p + q) / 2 + rad * np.array([d[1], -d[0]])
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p + 2 * (1 - t) * t * ctrl + t ** 2 * q


def node_sizes(G, attr: str = "total", smin: float = 8, smax: float = 400) -> np.ndarray:
    """sqrt-scaled marker areas so a few huge subreddits don't dominate."""
    v = np.sqrt(np.array([G.nodes[n].get(attr, 0) for n in G.nodes], float))
    if v.max() == v.min():
        return np.full(len(v), (smin + smax) / 2)
    return smin + (v - v.min()) / (v.max() - v.min()) * (smax - smin)


def draw_network(G: nx.DiGraph, pos: dict, ax=None, *,
                 node_attr: str = "p_tilde", vmin: float | None = None,
                 vmax: float | None = None, cmap: str = "Reds",
                 edge_mode: str = "binary", neg_threshold: float = 0.3,
                 edge_alpha_range=(0.03, 0.5), edge_width: float = 0.6,
                 rad: float = 0.15, edge_paths: dict | None = None,
                 outline_clusters: bool = True,
                 labels: int | list = 0, title: str | None = None,
                 caption: str | None = None, colorbar: bool = True):
    """Draw the negativity network.

    Nodes: fill = `node_attr` on a sequential red map, size = sqrt(total links),
    outline = topic cluster (categorical) if outline_clusters.
    Edges: curved (bend right = direction), opacity = log(links);
    edge_mode="binary" -> red if smoothed negative share > neg_threshold else grey,
    edge_mode="gradient" -> colour by smoothed negative share.
    edge_paths: {(u, v): array} precomputed paths (e.g. bundle_edges); edges
    without a path fall back to curved_edge.
    labels: number of largest nodes to label, or an explicit list.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 12))
    fig = ax.figure
    nodes = list(G.nodes)
    vals = np.array([G.nodes[n].get(node_attr, np.nan) for n in nodes], float)
    vmin = np.nanpercentile(vals, 2) if vmin is None else vmin
    vmax = np.nanpercentile(vals, 98) if vmax is None else vmax
    norm = plt.Normalize(vmin, vmax)
    cm = plt.get_cmap(cmap)

    # ---- edges (drawn light-first so heavy / negative edges end on top)
    edges = sorted(G.edges(data=True), key=lambda e: (e[2]["neg_tilde"], e[2]["weight"]))
    if edges:
        w = np.log1p([d["weight"] for *_, d in edges])
        a_lo, a_hi = edge_alpha_range
        alpha = a_lo + (w - w.min()) / ((w.max() - w.min()) or 1) * (a_hi - a_lo)
        if edge_mode == "binary":
            base = np.array([(0.80, 0.10, 0.10) if d["neg_tilde"] > neg_threshold
                             else (0.55, 0.55, 0.55) for *_, d in edges])
        else:
            base = np.array([cm(norm(d["neg_tilde"]))[:3] for *_, d in edges])
        colours = np.column_stack([base, alpha])
        paths = edge_paths or {}
        segs = [paths[(u, v)] if (u, v) in paths else curved_edge(pos[u], pos[v], rad)
                for u, v, _ in edges]
        ax.add_collection(LineCollection(segs, colors=colours, linewidths=edge_width,
                                         zorder=1, capstyle="round"))

    # ---- nodes
    sizes = node_sizes(G)
    order = np.argsort(sizes)[::-1]                         # small nodes on top
    xy = np.array([pos[n] for n in nodes])
    if outline_clusters and "cluster" in G.nodes[nodes[0]]:
        cl = np.array([G.nodes[n]["cluster"] for n in nodes])
        pal = cluster_colours()
        edgecolors = [pal[c] for c in cl[order]]
    else:
        edgecolors = "black"
    sc = ax.scatter(xy[order, 0], xy[order, 1], s=sizes[order], c=vals[order], cmap=cm,
                    norm=norm, edgecolors=edgecolors, linewidths=1.4, zorder=2)

    # ---- labels
    if isinstance(labels, int) and labels > 0:
        labels = [nodes[i] for i in np.argsort(sizes)[::-1][:labels]]
    for n in labels or []:
        ax.annotate(n, pos[n], fontsize=7, ha="center", va="bottom",
                    xytext=(0, 4), textcoords="offset points", zorder=3)

    # ---- legends / colourbar
    if colorbar:
        cb = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.01)
        cb.set_label("smoothed share of negative outgoing links" if node_attr == "p_tilde"
                     else node_attr)
    if edge_mode == "binary":
        ax.legend(handles=[
            Line2D([], [], color=(0.8, 0.1, 0.1), label=f"edge mostly negative (> {neg_threshold:.0%})"),
            Line2D([], [], color=(0.55, 0.55, 0.55), label="other edges")],
            loc="lower left", fontsize=8, frameon=False)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    if title:
        ax.set_title(title)
    if caption:
        ax.text(0, -0.01, caption, transform=ax.transAxes, fontsize=8, va="top",
                color="dimgrey", wrap=True)
    return fig, ax


def cluster_legend(ax, G: nx.Graph, names: dict | None = None, **kw):
    """Categorical legend for the cluster outline colours present in G."""
    cl = sorted({G.nodes[n].get("cluster", -1) for n in G.nodes})
    ids = [c for c in cl if c != -1]
    pal = cluster_colours()
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=pal[c], mew=2,
                      label=f"{c}: {names[c]}" if names and c in names else f"cluster {c}")
               for c in ids]
    if -1 in cl:
        handles.append(Line2D([], [], marker="o", ls="", mfc="white", mec=NO_CLUSTER_COLOUR,
                              mew=2, label="no embedding"))
    return ax.figure.legend(handles=handles, **({"loc": "center right", "fontsize": 7,
                                                  "frameon": False, "title": "topic cluster"} | kw))


# --------------------------------------------------------------------------
# Time: snapshots and animation (same layout in every frame)
# --------------------------------------------------------------------------
def snapshot_graph(links_period: pd.DataFrame, base: nx.DiGraph) -> nx.DiGraph:
    """Graph for one time window on the FIXED node set and edge set of `base`.

    Node 'total' (size) is kept from `base` so nodes don't jump between frames.
    p_tilde is recomputed from this window's outgoing links with base's prior, so
    a quiet subreddit sits at the prior mean (global rate) instead of 0 or 100%.
    Edges: only edges of `base` that carry links in this window, with this window's
    weight / negativity.
    """
    a, b = base.graph["prior"]
    stats = fn.subreddit_table(links_period) if len(links_period) else None
    H = nx.DiGraph()
    H.graph.update(base.graph)
    for n, d in base.nodes(data=True):
        k = stats["neg_out"].get(n, 0) if stats is not None else 0
        m = stats["out"].get(n, 0) if stats is not None else 0
        H.add_node(n, **(d | {"out_period": int(m), "neg_out_period": int(k),
                              "p_tilde": smoothed_share(k, m, a, b)}))
    if len(links_period):
        e = (links_period.assign(neg=links_period["LINK_SENTIMENT"].eq(-1))
                         .groupby(["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT"], observed=True)
                         .agg(weight=("neg", "size"), neg=("neg", "sum")))
        for (u, v), row in e.iterrows():
            if base.has_edge(u, v):
                H.add_edge(u, v, weight=int(row["weight"]), neg=int(row["neg"]),
                           neg_share=row["neg"] / row["weight"],
                           neg_tilde=smoothed_share(row["neg"], row["weight"], a, b))
    return H


def animate_network(links: pd.DataFrame, base: nx.DiGraph, pos: dict, *,
                    freq: str = "M", start=None, end=None, edge_paths: dict | None = None,
                    events: dict | None = None, vmin: float = 0.0, vmax: float = 0.3,
                    labels: int | list = 15, caption: str | None = None,
                    edge_mode: str = "gradient", figsize=(11, 13), interval: int = 600,
                    **draw_kw):
    """FuncAnimation: one frame per `freq` window (default month).

    Top: the network (fixed layout, colour scale fixed by vmin/vmax across frames).
    Edges default to edge_mode="gradient": in one month an edge carries few links, so
    its smoothed share rarely crosses a binary threshold.
    Bottom: weekly link count (bars) and weekly negative share (line) of the SAME
    links, with a shaded current window and dashed moderation events.
    Save with anim.save("file.gif", writer="pillow", fps=2).
    """
    from matplotlib.animation import FuncAnimation

    links = links[links["SOURCE_SUBREDDIT"].isin(base.nodes)
                  & links["TARGET_SUBREDDIT"].isin(base.nodes)]
    if start is not None or end is not None:
        links = fn.trim_to_period(links, start or links["TIMESTAMP"].min(),
                                  end or links["TIMESTAMP"].max())
    per = links["TIMESTAMP"].dt.to_period(freq)
    periods = pd.period_range(per.min(), per.max(), freq=freq)
    groups = dict(list(links.groupby(per)))
    weekly = fn.period_counts(links, "W")
    if isinstance(labels, int) and labels > 0:
        tot = {n: base.nodes[n].get("total", 0) for n in base.nodes}
        labels = sorted(tot, key=tot.get, reverse=True)[:labels]

    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0.02, 0.29, 0.86, 0.66])
    axt = fig.add_axes([0.08, 0.10, 0.82, 0.14])
    axn = axt.twinx()

    axt.bar(weekly.index, weekly["links"], width=6, color="0.82", label="links / week")
    axt.set_ylabel("links / week", fontsize=8)
    axn.plot(weekly.index, weekly["neg_share"], color="tab:red", lw=1, label="negative share")
    axn.set_ylabel("negative share", fontsize=8, color="tab:red")
    for a_ in (axt, axn):
        a_.tick_params(labelsize=7)
    if events:
        fn.add_events_to_plot(axt, events, numbered=True, fontsize=6)
        key = axt.get_legend()                 # move the numbered key below the panel
        key.set_bbox_to_anchor((0.5, -0.25))
        key._loc = 9                           # upper center
        key.set_ncols(3) if hasattr(key, "set_ncols") else None
    cursor = [None]
    xy_all = np.array(list(pos.values()))
    pad = 0.05
    lims = (xy_all.min(0) - pad, xy_all.max(0) + pad)

    def frame(i):
        p = periods[i]
        ax.clear()
        H = snapshot_graph(groups.get(p, links.iloc[:0]), base)
        draw_network(H, pos, ax=ax, vmin=vmin, vmax=vmax, edge_paths=edge_paths,
                     labels=labels, colorbar=False, edge_mode=edge_mode, **draw_kw)
        ax.set_xlim(lims[0][0], lims[1][0])
        ax.set_ylim(lims[0][1], lims[1][1])
        n_links = len(groups.get(p, []))
        ax.set_title(f"{p.strftime('%B %Y')}   ({n_links:,} links)", fontsize=13)
        if caption:
            ax.text(0, -0.01, caption, transform=ax.transAxes, fontsize=7, va="top",
                    color="dimgrey")
        if cursor[0] is not None:
            cursor[0].remove()
        cursor[0] = axt.axvspan(p.start_time, p.end_time, color="tab:blue", alpha=0.2)
        return []

    sm = plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=draw_kw.get("cmap", "Reds"))
    cax = fig.add_axes([0.9, 0.55, 0.015, 0.3])
    fig.colorbar(sm, cax=cax).set_label("smoothed negative share (month)", fontsize=8)
    return FuncAnimation(fig, frame, frames=len(periods), interval=interval, blit=False)
