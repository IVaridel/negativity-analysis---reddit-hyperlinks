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
    """Per subreddit: link counts and raw / smoothed negative shares, sent and received.

    Columns: out, in, total, neg_out, neg_in,
             p_hat, p_tilde        (links SENT:     neg_out / out, smoothed)
             p_hat_in, p_tilde_in  (links RECEIVED: neg_in / in, smoothed)
    Sent and received shares get separate empirical-Bayes priors (same global mean,
    different spread), stored in .attrs["prior"] and .attrs["prior_in"]. A subreddit
    that never sends (or receives) gets the prior mean on that side.
    """
    t = fn.subreddit_table(links)[["out", "in", "total", "neg_out", "neg_in"]].copy()
    if prior is None:
        prior = beta_prior(t["neg_out"], t["out"])
    prior_in = beta_prior(t["neg_in"], t["in"])
    a, b = prior
    t["p_hat"] = t["neg_out"] / t["out"].where(t["out"] > 0)
    t["p_tilde"] = smoothed_share(t["neg_out"], t["out"], a, b)
    t["p_hat_in"] = t["neg_in"] / t["in"].where(t["in"] > 0)
    t["p_tilde_in"] = smoothed_share(t["neg_in"], t["in"], *prior_in)
    t.attrs["prior"] = prior
    t.attrs["prior_in"] = prior_in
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
    G.graph["prior_in"] = nodes.attrs.get("prior_in", (a, b))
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


def curved_edge(p, q, rad: float = 0.15, n: int = 40) -> np.ndarray:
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


def tapered_segments(paths: list, widths_at_source, taper=(1.0, 0.12)):
    """Split each path into its segments with widths shrinking from source to target.

    Returns (segments, widths, path_index) for one LineCollection: the edge is wide
    where it leaves the sender and thin where it reaches the receiver.
    """
    segs, widths, idx = [], [], []
    for i, (P, w0) in enumerate(zip(paths, widths_at_source)):
        P = np.asarray(P, float)
        if len(P) < 2:
            continue
        segs.append(np.stack([P[:-1], P[1:]], axis=1))
        widths.append(w0 * np.linspace(taper[0], taper[1], len(P) - 1))
        idx.append(np.full(len(P) - 1, i))
    if not segs:
        return np.empty((0, 2, 2)), np.empty(0), np.empty(0, int)
    return np.concatenate(segs), np.concatenate(widths), np.concatenate(idx)


def draw_network(G: nx.DiGraph, pos: dict, ax=None, *,
                 node_attr: str = "p_tilde", vmin: float | None = None,
                 vmax: float | None = None, cmap: str = "Reds",
                 edge_mode: str = "binary", neg_threshold: float = 0.3,
                 edge_alpha_range=(0.03, 0.5), edge_width: float = 0.6,
                 rad: float = 0.15, edge_paths: dict | None = None,
                 taper: tuple | None = (4.0, 0.15),
                 node_style: str = "sent_received", in_attr: str = "p_tilde_in",
                 ring_frac: float = 0.45, outline_clusters: bool = True,
                 labels: int | list = 0, title: str | None = None,
                 caption: str | None = None, colorbar: bool = True):
    """Draw the negativity network.

    Nodes: size = sqrt(total links).
      node_style="sent_received": fill = negativity of links SENT (`node_attr`), thick
      ring = negativity of links RECEIVED (`in_attr`), same colour scale for both;
      ring_frac = ring width as a share of the node radius.
      node_style="single": fill = `node_attr` only.
      outline_clusters: thin halo in the topic-cluster colour (categorical).
    Edges: curved (bend right), opacity = log(links); taper=(w_source, w_target) as
      multiples of edge_width -> wide at the sender, thin at the receiver (None = uniform).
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
    two = node_style == "sent_received"
    vals_in = np.array([G.nodes[n].get(in_attr, np.nan) for n in nodes], float) if two else vals
    both = np.concatenate([vals, vals_in])
    vmin = np.nanpercentile(both, 2) if vmin is None else vmin
    vmax = np.nanpercentile(both, 98) if vmax is None else vmax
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
        if taper:
            pieces, widths, idx = tapered_segments(segs, np.full(len(segs), edge_width), taper)
            ax.add_collection(LineCollection(pieces, colors=colours[idx], linewidths=widths,
                                             zorder=1, capstyle="butt"))
        else:
            ax.add_collection(LineCollection(segs, colors=colours, linewidths=edge_width,
                                             zorder=1, capstyle="round"))

    # ---- nodes
    sizes = node_sizes(G)
    order = np.argsort(sizes)[::-1]                         # small nodes on top
    xy = np.array([pos[n] for n in nodes])
    diam = np.sqrt(sizes)                                   # marker diameter in points
    if two:
        ring_lw = ring_frac * diam / 2                      # ring drawn as a thick marker edge
        node_edge = cm(norm(np.nan_to_num(vals_in, nan=vmin)))
    else:
        ring_lw = np.full(len(nodes), 0.4)
        node_edge = np.tile((0.2, 0.2, 0.2, 1.0), (len(nodes), 1))
    if outline_clusters and "cluster" in G.nodes[nodes[0]]:
        cl = np.array([G.nodes[n].get("cluster", -1) for n in nodes])
        pal = cluster_colours()
        halo = (diam + ring_lw + 2.5) ** 2                  # just outside the ring
        ax.scatter(xy[order, 0], xy[order, 1], s=halo[order], facecolors="none",
                   edgecolors=[pal[c] for c in cl[order]], linewidths=1.3, zorder=2)
    sc = ax.scatter(xy[order, 0], xy[order, 1], s=sizes[order], c=vals[order], cmap=cm,
                    norm=norm, edgecolors=node_edge[order], linewidths=ring_lw[order],
                    zorder=3)

    # ---- labels
    if isinstance(labels, int) and labels > 0:
        labels = [nodes[i] for i in np.argsort(sizes)[::-1][:labels]]
    for n in labels or []:
        ax.annotate(n, pos[n], fontsize=7, ha="center", va="bottom",
                    xytext=(0, 4), textcoords="offset points", zorder=4)

    # ---- legends / colourbar
    if colorbar:
        cb = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.01)
        cb.set_label("smoothed negative share\n(node fill: links sent, ring: links received)"
                     if two else "smoothed share of negative outgoing links"
                     if node_attr == "p_tilde" else node_attr)
    handles = []
    if two:
        handles.append(Line2D([], [], marker="o", ls="", ms=11, mfc=cm(0.85), mec=cm(0.3),
                              mew=3, label="fill = negativity sent, ring = received"))
    if edge_mode == "binary":
        handles += [
            Line2D([], [], color=(0.8, 0.1, 0.1), label=f"edge mostly negative (smoothed > {neg_threshold:.0%})"),
            Line2D([], [], color=(0.55, 0.55, 0.55), label="other edges")]
    if taper:
        handles.append(Line2D([], [], color="none", label="edges: wide at sender, thin at receiver"))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    if title:
        ax.set_title(title)
    # legend + caption go BELOW the axes so they never cover nodes
    y = 0.0
    if handles:
        leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 0),
                        ncols=2, fontsize=8, frameon=False, borderaxespad=0.2)
        fig.canvas.draw_idle()
        r = fig.canvas.get_renderer()
        bb = leg.get_window_extent(r).transformed(ax.transAxes.inverted())
        y = bb.y0
    if caption:
        ax.text(0, y - 0.005, caption, transform=ax.transAxes, fontsize=8, va="top",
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
        get = (lambda col: stats[col].get(n, 0)) if stats is not None else (lambda col: 0)
        k, m, ki, mi = get("neg_out"), get("out"), get("neg_in"), get("in")
        H.add_node(n, **(d | {"out_period": int(m), "neg_out_period": int(k),
                              "in_period": int(mi), "neg_in_period": int(ki),
                              "p_tilde": smoothed_share(k, m, a, b),
                              "p_tilde_in": smoothed_share(ki, mi, *base.graph.get("prior_in", (a, b)))}))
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
                     labels=labels, colorbar=False, edge_mode=edge_mode,
                     caption=caption, **draw_kw)
        ax.set_xlim(lims[0][0], lims[1][0])
        ax.set_ylim(lims[0][1], lims[1][1])
        n_links = len(groups.get(p, []))
        ax.set_title(f"{p.strftime('%B %Y')}   ({n_links:,} links)", fontsize=13)
        if cursor[0] is not None:
            cursor[0].remove()
        cursor[0] = axt.axvspan(p.start_time, p.end_time, color="tab:blue", alpha=0.2)
        return []

    sm = plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=draw_kw.get("cmap", "Reds"))
    cax = fig.add_axes([0.9, 0.55, 0.015, 0.3])
    fig.colorbar(sm, cax=cax).set_label("smoothed negative share this month\n(fill: sent, ring: received)", fontsize=8)
    return FuncAnimation(fig, frame, frames=len(periods), interval=interval, blit=False)


# --------------------------------------------------------------------------
# Sent vs received negativity (scatter)
# --------------------------------------------------------------------------
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#8a8984",
       "grid": "#e6e5e1", "surface": "#fcfcfb", "point": "#b9b8b3"}
SENDER_COLOUR = "#eb6834"      # reference palette slot 2 (orange)
TARGET_COLOUR = "#2a78d6"      # reference palette slot 1 (blue)


def place_labels(ax, points: dict, fontsize: float = 8, color: str = "#0b0b0b",
                 pad_pt: float = 5, avoid_xy=None):
    """Label points without overlaps: try 8 positions around each point, keep the first
    whose text box overlaps no earlier label (and, if given, the fewest `avoid_xy` points).
    points: {label: (x, y)} in data coordinates.
    """
    fig = ax.figure
    r = fig.canvas.get_renderer()
    cands = [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]
    placed = []
    axbb = ax.get_window_extent(r)
    avoid = ax.transData.transform(np.asarray(avoid_xy)) if avoid_xy is not None else None
    for name, (x, y) in points.items():
        best, best_cost = None, None
        for dx, dy in cands:
            t = ax.annotate(name, (x, y), xytext=(dx * pad_pt, dy * pad_pt),
                            textcoords="offset points", fontsize=fontsize, color=color,
                            ha={1: "left", -1: "right", 0: "center"}[dx],
                            va={1: "bottom", -1: "top", 0: "center"}[dy], zorder=5)
            bb = t.get_window_extent(r).expanded(1.05, 1.15)
            cost = 1000 * sum(bb.overlaps(o) for o in placed)
            if bb.x0 < axbb.x0 or bb.x1 > axbb.x1 or bb.y0 < axbb.y0 or bb.y1 > axbb.y1:
                cost += 500                          # keep labels inside the plot area
            if avoid is not None:
                cost += int(((avoid[:, 0] > bb.x0) & (avoid[:, 0] < bb.x1) &
                             (avoid[:, 1] > bb.y0) & (avoid[:, 1] < bb.y1)).sum())
            if best_cost is None or cost < best_cost:
                if best is not None:
                    best.remove()
                best, best_cost, best_bb = t, cost, bb
            else:
                t.remove()
            if cost == 0:
                break
        placed.append(best_bb)


def plot_sent_vs_received(nodes: pd.DataFrame, subreddits, ax=None, *, n_highlight: int = 5,
                          min_links: int = 100,
                          title: str | None = None, caption: str | None = None,
                          lim: tuple | None = None, smin: float = 20, smax: float = 260,
                          smin_highlight: float = 60):
    """Scatter of smoothed negativity sent (x) vs received (y), one dot per subreddit.

    Above the diagonal = receives a larger negative share than it sends. Grey dots for
    everyone; the `n_highlight` subreddits furthest below / above the diagonal are
    coloured (orange = mainly sender, blue = mainly target) and labelled. Only
    subreddits with >= min_links links sent AND received can be highlighted, so a
    'received' share that is mostly prior does not get singled out.
    Dot area = sqrt(total links). Returns (ax, spearman result, table of highlights).
    """
    from scipy import stats

    d = nodes.loc[list(subreddits), ["out", "in", "total", "p_tilde", "p_tilde_in"]].copy()
    d["gap"] = d["p_tilde_in"] - d["p_tilde"]
    r = stats.spearmanr(d["p_tilde"], d["p_tilde_in"])
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 6.5))

    v = np.sqrt(d["total"].to_numpy(float))
    size = smin + (v - v.min()) / ((v.max() - v.min()) or 1) * (smax - smin)
    eligible = d[(d["out"] >= min_links) & (d["in"] >= min_links)]
    senders = eligible.nsmallest(n_highlight, "gap").index
    targets = eligible.nlargest(n_highlight, "gap").index
    colour = np.where(d.index.isin(senders), SENDER_COLOUR,
                      np.where(d.index.isin(targets), TARGET_COLOUR, INK["point"]))
    hi = d.index.isin(senders.union(targets))
    size = np.where(hi, np.maximum(size, smin_highlight), size)   # >= ~8px highlighted dots
    order = np.argsort(-size)                        # big dots first, small on top
    for mask, z in [(~hi, 2), (hi, 3)]:              # highlights above the grey cloud
        o = [i for i in order if mask[i]]
        ax.scatter(d["p_tilde"].to_numpy()[o], d["p_tilde_in"].to_numpy()[o], s=size[o],
                   c=colour[o], edgecolors=INK["surface"], linewidths=1.5, zorder=z)

    lo = 0 if lim is None else lim[0]
    hi_lim = (max(d["p_tilde"].max(), d["p_tilde_in"].max()) * 1.08) if lim is None else lim[1]
    ax.plot([lo, hi_lim], [lo, hi_lim], color=INK["muted"], lw=1, zorder=1)
    ax.annotate("sends = receives", (hi_lim * 0.97, hi_lim * 0.97), xytext=(-3, 3),
                textcoords="offset points", rotation=45, ha="right", va="bottom",
                fontsize=8, color=INK["secondary"], rotation_mode="anchor")
    ax.set_xlim(lo, hi_lim); ax.set_ylim(lo, hi_lim); ax.set_aspect("equal")

    pts = {n: tuple(d.loc[n, ["p_tilde", "p_tilde_in"]]) for n in senders.union(targets)}
    place_labels(ax, pts, color=INK["primary"],
                 avoid_xy=d[["p_tilde", "p_tilde_in"]].to_numpy())

    pct = plt.FuncFormatter(lambda t, _: f"{t:.0%}")
    ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct)
    ax.set_xlabel("negative share of links SENT (smoothed)", color=INK["secondary"])
    ax.set_ylabel("negative share of links RECEIVED (smoothed)", color=INK["secondary"])
    ax.grid(True, color=INK["grid"], lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK["grid"])
    ax.tick_params(colors=INK["secondary"], labelsize=8)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=8, mfc=SENDER_COLOUR, mec=INK["surface"],
               label=f"{n_highlight} most sender-heavy (≥ {min_links} links each way)"),
        Line2D([], [], marker="o", ls="", ms=8, mfc=TARGET_COLOUR, mec=INK["surface"],
               label=f"{n_highlight} most target-heavy (≥ {min_links} links each way)"),
        Line2D([], [], marker="o", ls="", ms=8, mfc=INK["point"], mec=INK["surface"],
               label="other subreddits (area = activity)")],
        loc="upper left", fontsize=8, frameon=False, labelcolor=INK["primary"])
    ax.set_title(title or f"Spearman ρ = {r.statistic:.2f} (n = {len(d)})", fontsize=10,
                 color=INK["primary"], loc="left")
    if caption:
        ax.text(0, -0.13, caption, transform=ax.transAxes, fontsize=7.5, va="top",
                color=INK["secondary"], wrap=True)
    table = d.loc[senders.union(targets), ["out", "in", "p_tilde", "p_tilde_in", "gap"]]
    return ax, r, table.sort_values("gap")
