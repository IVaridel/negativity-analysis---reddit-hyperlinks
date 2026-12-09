"""Time-windowed negativity networks between clusters and subreddits (dashboard builder).

Builds on
  - Nico's notebooks (Nico part/): k = 25 k-means on the top-3000 most active subreddits,
    hand-written cluster names, merged communities (Gaming1..4 -> Gaming), windowed
    community-to-community edge counts;
  - functions.py (fn): fn.find_clusters (k-means on L2-normalised embeddings),
    fn.load_embeddings, fn.cluster_palette, fn.MODERATION_EVENTS;
  - network_viz.py (nv): nv.load_links, nv.beta_prior / nv.smoothed_share (empirical-Bayes
    negativity), nv.embedding_layout (UMAP), nv.normalise_layout.

Three views, each available as a network and as a heatmap, for any window size
(week / month / quarter / year) and any date range:
  clusters  negativity between communities (within-community links = node colour / diagonal)
  zoom      the N most active subreddits of one community + the other communities collapsed
            into one node each ("zoom in" on the clusters view)
  top       the N most active subreddits overall (fixed set, links between them only)

The data is aggregated in Python (one row per window x source x target) and written,
with network_JNT_3d_template.html (3-D network + heatmap), to ONE standalone HTML file,
results/network_JNT_3d_<VERSION>.html: no Jupyter kernel is needed to move the slider or
change the window size. Bump VERSION for every change; older versions' files stay frozen.
The 2-D x/y positions in the payload are no longer drawn (the 2-D page was retired in V2).
"""
from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex
from sklearn.manifold import MDS
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize

import functions as fn
import network_viz as nv

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "network_JNT_3d_template.html"   # the (only) dashboard: 3-D network + heatmap
VERSION = "V3"   # bump for every change; results/network_JNT_3d_<VERSION>.html of older versions are kept frozen

FREQS = {"W": "Week", "M": "Month", "Q": "Quarter", "Y": "Year"}

# Nico's names for the k = 25 clusters (Nico part/cluster_negativity_network.ipynb)
COMMUNITY_NAMES = {
    0: "Tech", 1: "World news & regions", 2: "Gaming1", 7: "Gaming2", 12: "Gaming3",
    23: "Gaming4", 3: "Personal & mental health", 4: "Viral / default content",
    6: "Sports1", 21: "Sports2", 8: "Politics (left/general)", 10: "Politics (right)",
    20: "Drama & Reddit meta", 13: "Crypto", 14: "Shitposting & cringe",
    15: "Movies, TV & fandom", 9: "Work, money & self-improvement1",
    11: "Work, money & self-improvement2", 16: "Hobbies & lifestyle",
    18: "US cities & outdoors", 22: "Q&A & storytelling",
    5: "Other1", 17: "Other2", 19: "Other3", 24: "Other4",
}


# --------------------------------------------------------------------------
# Clusters -> communities
# --------------------------------------------------------------------------
def merged_names(names: dict = COMMUNITY_NAMES) -> dict:
    """Drop a trailing number so split clusters share one name (Gaming1..4 -> Gaming)."""
    return {k: re.sub(r"\d+$", "", v).strip() for k, v in names.items()}


def top_clusters(links: pd.DataFrame, emb: pd.DataFrame, n_top: int = 3000,
                 n_clusters: int = 25) -> pd.Series:
    """Recompute Nico's clustering: top-n by activity, with an embedding, k-means (fn.find_clusters).

    Only needed if Nico's CSV is missing. KMeans(random_state=42, n_init=10) on the same
    input should give the same partition, but cluster ids (and so the names) may differ.
    """
    act = activity(links)
    sub = emb[emb["subreddit"].isin(act.head(n_top).index)]
    return fn.find_clusters(sub, n_clusters=n_clusters).set_index("subreddit")["cluster"]


def load_communities(path, names: dict | None = None, merge: bool = True,
                     hide=()) -> pd.Series:
    """subreddit -> community name, from Nico's subreddit_clusters_k25.csv."""
    clusters = pd.read_csv(path, index_col=0)["cluster"]
    names = names or (merged_names() if merge else COMMUNITY_NAMES)
    com = clusters.map(names)
    return com[~com.isin(list(hide))].dropna()


def activity(links: pd.DataFrame) -> pd.Series:
    """Links per subreddit as source or target (Nico's activity definition), descending."""
    return pd.concat([links["SOURCE_SUBREDDIT"], links["TARGET_SUBREDDIT"]]).value_counts()


def community_colours(communities) -> dict:
    """Fixed community -> hex colour (glasbey via fn.cluster_palette), same in every view."""
    pal = fn.cluster_palette(len(communities))
    return {c: to_hex(col) for c, col in zip(sorted(communities), pal)}


# --------------------------------------------------------------------------
# Time windows
# --------------------------------------------------------------------------
def windows(ts: pd.Series, freq: str) -> tuple[np.ndarray, pd.PeriodIndex]:
    """Window index of every timestamp + the full list of windows (empty ones included).

    freq: "W" (Monday-Sunday weeks), "M", "Q", "Y" (calendar periods). The first and
    last windows can be partial (data runs 2013-12-31 -> 2017-04-30).
    """
    per = ts.dt.to_period(freq)
    full = pd.period_range(per.min(), per.max(), freq=freq)
    return full.get_indexer(per), full


def window_labels(full: pd.PeriodIndex, freq: str) -> list[str]:
    if freq == "W":
        return [f"{p.start_time:%d %b %Y} – {p.end_time:%d %b}" for p in full]
    if freq == "M":
        return [f"{p.start_time:%b %Y}" for p in full]
    if freq == "Q":
        return [f"{p.year} Q{p.quarter}" for p in full]
    return [str(p.year) for p in full]


def aggregate(src: np.ndarray, dst: np.ndarray, win: np.ndarray,
              neg: np.ndarray) -> np.ndarray:
    """Rows (window, source id, target id, links, negative links), as one int array."""
    df = pd.DataFrame({"w": win, "s": src, "d": dst, "k": neg})
    g = df.groupby(["w", "s", "d"], sort=True)["k"].agg(["size", "sum"]).reset_index()
    return g[["w", "s", "d", "size", "sum"]].to_numpy(np.int64)


# --------------------------------------------------------------------------
# Layouts
# --------------------------------------------------------------------------
def mds_layout(vectors: np.ndarray, seed: int = 42, dim: int = 2) -> np.ndarray:
    """Metric MDS (dim = 2 or 3) of cosine distances: close = similar audience (embedding)."""
    if len(vectors) <= 1:
        return np.zeros((len(vectors), dim))
    d = cosine_distances(normalize(vectors))
    return MDS(n_components=dim, dissimilarity="precomputed", random_state=seed,
               n_init=4, normalized_stress="auto").fit_transform(d)


def centroid_layout(community: pd.Series, emb: pd.DataFrame, dim: int = 2) -> dict:
    """Community positions: MDS of the (L2-normalised) mean embedding of their members."""
    e = emb.set_index("subreddit")
    X = normalize(e.loc[e.index.intersection(community.index)])
    lab = community.reindex(e.index.intersection(community.index)).to_numpy()
    names = sorted(community.unique())
    cent = np.vstack([X[lab == c].mean(axis=0) for c in names])
    return nv.normalise_layout(dict(zip(names, mds_layout(cent, dim=dim))))


def spread_radially(xy: np.ndarray, r_min: float = 0.1, r_max: float = 0.6) -> np.ndarray:
    """Replace each point's angle and distance around the centroid by their RANKS: angles
    evenly spaced in the original angular order, distances evenly spaced between r_min and
    r_max in the original distance order. MDS of a few similar subreddits puts most of
    them in a tight clump plus a few outliers; this keeps the arrangement (which side,
    central or peripheral) but makes the labels readable. Positions are ordinal only."""
    if len(xy) < 2:
        return np.zeros_like(xy, dtype=float)
    v = xy - xy.mean(axis=0)
    a = np.arctan2(v[:, 1], v[:, 0])
    n = len(xy)
    ang = a.min() + 2 * np.pi * np.argsort(np.argsort(a)) / n
    rank = np.argsort(np.argsort(np.hypot(v[:, 0], v[:, 1])))
    r = r_min + (r_max - r_min) * rank / (n - 1)
    return np.column_stack([r * np.cos(ang), r * np.sin(ang)])


def ring_positions(centre: str, others: list[str], pos: dict, radius: float = 1.0) -> dict:
    """Others on a circle, in the angular order they have around `centre` in `pos`
    (so the zoom view keeps the orientation of the clusters view), evenly spaced."""
    c = np.asarray(pos.get(centre, (0, 0)))
    ang = {o: np.arctan2(*(np.asarray(pos[o]) - c)[::-1]) if o in pos else 0.0 for o in others}
    order = sorted(others, key=lambda o: ang[o])
    if not order:
        return {}
    start = ang[order[0]]
    step = 2 * np.pi / len(order)
    return {o: radius * np.array([np.cos(start + i * step), np.sin(start + i * step)])
            for i, o in enumerate(order)}


# --------------------------------------------------------------------------
# Views
# --------------------------------------------------------------------------
def _records(links: pd.DataFrame, src_id: pd.Series, dst_id: pd.Series,
             freqs=tuple(FREQS)) -> dict:
    neg = links["LINK_SENTIMENT"].eq(-1).to_numpy(np.int64)
    out = {}
    for f in freqs:
        win, _ = windows(links["TIMESTAMP"], f)
        out[f] = aggregate(src_id.to_numpy(), dst_id.to_numpy(), win, neg)
    return out


def _priors(rec: np.ndarray, n_nodes: int, within: bool) -> dict:
    """Empirical-Bayes Beta priors (nv.beta_prior) from whole-period totals of this view.

    edge: shares of (source, target) pairs between different nodes;
    node: shares of links each node SENDS to other nodes in the view.
    The same prior is used for every window, so a small window is pulled toward the
    view's whole-period rate.
    """
    df = pd.DataFrame(rec, columns=["w", "s", "d", "n", "k"])
    between = df[df["s"] != df["d"]]
    e = between.groupby(["s", "d"])[["n", "k"]].sum()
    nd = between.groupby("s")[["n", "k"]].sum()
    a_e, b_e = nv.beta_prior(e["k"], e["n"])
    a_n, b_n = nv.beta_prior(nd["k"], nd["n"], min_n=20 if n_nodes > 30 else 5)
    pri = {"edge": [a_e, b_e], "node": [a_n, b_n]}
    if within:
        w = df[df["s"] == df["d"]].groupby("s")[["n", "k"]].sum()
        pri["within"] = list(nv.beta_prior(w["k"], w["n"], min_n=5))
    return pri


def _pack(nodes: list[dict], rec: dict, title: str, rule: str, within: bool,
          freqs=tuple(FREQS)) -> dict:
    return {
        "title": title, "rule": rule, "within": within, "nodes": nodes,
        "prior": _priors(rec["M"], len(nodes), within),
        "rec": {f: rec[f].ravel().tolist() for f in freqs},
    }


def clusters_view(links: pd.DataFrame, community: pd.Series, pos: dict,
                  colours: dict) -> dict:
    """Community -> community links (both endpoints clustered); self pairs = within links."""
    s = links["SOURCE_SUBREDDIT"].map(community)
    d = links["TARGET_SUBREDDIT"].map(community)
    keep = s.notna() & d.notna()
    L = links[keep]
    names = sorted(community.unique())
    idx = {c: i for i, c in enumerate(names)}
    rec = _records(L, s[keep].map(idx), d[keep].map(idx))
    size = community.value_counts()
    nodes = [{"id": c, "label": textwrap.fill(c, 16).replace("\n", "<br>"), "community": c,
              "colour": colours[c], "kind": "community", "x": float(pos[c][0]),
              "y": float(pos[c][1]), "members": int(size[c]), "show_label": True}
             for c in names]
    rule = (f"{len(L):,} of {len(links):,} links ({len(L) / len(links):.0%}) have both ends in "
            f"the {len(community):,} clustered subreddits (top-3000 by activity with an "
            f"embedding, k-means k = 25, merged into {len(names)} communities)")
    return _pack(nodes, rec, "Between clusters", rule, within=True)


def top_view(links: pd.DataFrame, community: pd.Series, emb: pd.DataFrame, colours: dict,
             n_top: int = 100, n_labels: int = 30) -> dict:
    """The n_top most active subreddits (whole period, in + out links); links between them."""
    act = activity(links)
    top = list(act.head(n_top).index)
    idx = {n: i for i, n in enumerate(top)}
    s, d = links["SOURCE_SUBREDDIT"], links["TARGET_SUBREDDIT"]
    keep = s.isin(idx) & d.isin(idx) & (s != d)
    L = links[keep]
    rec = _records(L, s[keep].map(idx), d[keep].map(idx))

    G = nx.DiGraph()
    G.add_nodes_from(top)
    pairs = L.groupby(["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT"]).size()
    G.add_weighted_edges_from((a, b, w) for (a, b), w in pairs.items())
    pos = nv.normalise_layout(nv.embedding_layout(G, emb))
    nodes = [{"id": n, "label": n, "community": community.get(n, "no cluster"),
              "colour": colours.get(community.get(n), "#999999"), "kind": "sub",
              "x": float(pos[n][0]), "y": float(pos[n][1]), "activity": int(act[n]),
              "show_label": i < n_labels} for i, n in enumerate(top)]
    rule = (f"{n_top} most active subreddits (in + out links, whole period, all links); "
            f"{len(L):,} links between them (self-links dropped)")
    return _pack(nodes, rec, f"Top {n_top} subreddits", rule, within=False)


def zoom_view(links: pd.DataFrame, community: pd.Series, emb: pd.DataFrame, cname: str,
              cluster_pos: dict, colours: dict, n_inner: int = 20) -> dict:
    """The n_inner most active subreddits of community `cname`, with everything else
    collapsed: one node per other community + one 'rest of <cname>' node.

    Kept links: at least one end in the inner set (inner <-> inner, inner <-> outside).
    Links between two collapsed nodes belong to the clusters view and are dropped.
    """
    act = activity(links)
    members = community.index[community.eq(cname)]
    inner = list(act.reindex(members).dropna().sort_values(ascending=False).head(n_inner).index)
    rest = f"rest of {cname}"
    others = [c for c in sorted(community.unique()) if c != cname]

    def node_of(sub: pd.Series) -> pd.Series:
        out = sub.where(sub.isin(inner))
        com = sub.map(community)
        out = out.fillna(com.where(com.ne(cname)))
        return out.fillna(com.where(com.eq(cname)).map({cname: rest}))

    s, d = node_of(links["SOURCE_SUBREDDIT"]), node_of(links["TARGET_SUBREDDIT"])
    inner_set = set(inner)
    keep = s.notna() & d.notna() & (s.isin(inner_set) | d.isin(inner_set)) & (s != d)
    L = links[keep]
    names = inner + [rest] + others
    idx = {n: i for i, n in enumerate(names)}
    rec = _records(L, s[keep].map(idx), d[keep].map(idx))

    e = emb.set_index("subreddit")
    have = [n for n in inner if n in e.index]
    xy = mds_layout(e.loc[have].to_numpy()) if have else np.zeros((0, 2))
    pos = dict(zip(have, spread_radially(xy, r_min=0.15, r_max=0.68)))
    for n in inner:
        pos.setdefault(n, np.zeros(2))
    ring = ring_positions(cname, others + [rest], {**cluster_pos, rest: cluster_pos[cname] * 0.0})
    pos.update(ring)

    nodes = ([{"id": n, "label": n, "community": cname, "colour": colours[cname], "kind": "sub",
               "x": float(pos[n][0]), "y": float(pos[n][1]), "activity": int(act[n]),
               "show_label": True} for n in inner]
             + [{"id": rest, "label": f"other {cname}<br>subs", "community": cname,
                 "colour": colours[cname], "kind": "rest", "x": float(pos[rest][0]),
                 "y": float(pos[rest][1]), "show_label": True}]
             + [{"id": c, "label": textwrap.fill(c, 16).replace("\n", "<br>"), "community": c,
                 "colour": colours[c], "kind": "community", "x": float(pos[c][0]),
                 "y": float(pos[c][1]), "show_label": True} for c in others])
    rule = (f"{len(inner)} most active subreddits of '{cname}' (centre, MDS of embeddings) and "
            f"all other communities collapsed into one node each (ring); {len(L):,} links with "
            f"at least one end in the inner set")
    return _pack(nodes, rec, f"Inside: {cname}", rule, within=False)


# --------------------------------------------------------------------------
# Dashboard
# --------------------------------------------------------------------------
def build_payload(links: pd.DataFrame, community: pd.Series, emb: pd.DataFrame, *,
                  n_top: int = 100, n_inner: int = 20,
                  events: dict | None = None) -> dict:
    """Everything the dashboard needs: windows per frequency, the three views, events."""
    colours = community_colours(community.unique())
    cpos = centroid_layout(community, emb)
    comms = sorted(community.unique())
    views = {"clusters": clusters_view(links, community, cpos, colours),
             "top": top_view(links, community, emb, colours, n_top=n_top),
             "zoom": {c: zoom_view(links, community, emb, c, cpos, colours, n_inner=n_inner)
                      for c in comms}}
    freqs = {}
    for f, name in FREQS.items():
        _, full = windows(links["TIMESTAMP"], f)
        freqs[f] = {"name": name, "labels": window_labels(full, f),
                    "start": [p.start_time.strftime("%Y-%m-%d") for p in full],
                    "end": [p.end_time.strftime("%Y-%m-%d") for p in full]}
    events = fn.MODERATION_EVENTS if events is None else events
    return {"freqs": freqs, "views": views, "communities": comms, "colours": colours,
            "global_rate": float(links["LINK_SENTIMENT"].eq(-1).mean()),
            "events": [{"label": k, "date": v} for k, v in events.items()]}


def write_dashboard(payload: dict, out_dir, version: str = VERSION,
                    template: Path = TEMPLATE, start: dict | None = None) -> Path:
    """Write results/network_JNT_3d_<version>.html (payload + template); returns the path.

    Only the latest version's code is kept; files of older versions are left untouched
    (frozen), so they can still be opened. The payload needs 3-D positions
    (add_3d_positions).
    `start` optionally sets the opening state of the page (any key of the template's `S`,
    e.g. {"view": "zoom", "cluster": "Politics (right)", "freq": "W"}); without it the page
    opens as before (clusters view, monthly).
    """
    path = Path(out_dir) / f"network_JNT_3d_{version}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    if start:
        payload = {**payload, "start": start}
    html = (template.read_text(encoding="utf-8")
            .replace("__VERSION__", version)
            .replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":"))))
    path.write_text(html, encoding="utf-8")
    return path


def load_dashboard_data(path) -> dict:
    """The payload (`const DATA = {...}`) embedded in a written dashboard, e.g.
    results/network_JNT_3d_V3.html, so its views can be reused (view_edges, within_between)
    without rebuilding them."""
    html = Path(path).read_text(encoding="utf-8")
    start = html.index("const DATA = ") + len("const DATA = ")
    return json.JSONDecoder().raw_decode(html, start)[0]


# --------------------------------------------------------------------------
# 3-D positions (for network_JNT_3d_template.html)
# --------------------------------------------------------------------------
def embedding_layout_3d(names: list[str], emb: pd.DataFrame, seed: int = 42,
                        n_neighbors: int = 15, min_dist: float = 0.3) -> dict:
    """3-D UMAP of the subreddits' embeddings (as nv.embedding_layout, with 3 components).
    Subreddits without an embedding go to the centre."""
    import umap

    e = emb.set_index("subreddit")
    have = [n for n in names if n in e.index]
    xyz = umap.UMAP(n_components=3, metric="cosine", n_neighbors=n_neighbors,
                    min_dist=min_dist, random_state=seed).fit_transform(e.loc[have])
    pos = dict(zip(have, xyz))
    return {n: pos.get(n, xyz.mean(axis=0)) for n in names}


def fibonacci_sphere(n: int) -> np.ndarray:
    """n points spread almost evenly over the unit sphere."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])


def sphere_assign(dirs: np.ndarray) -> np.ndarray:
    """Give every direction its own, evenly spaced point on the unit sphere (greedy:
    longest vectors first, each takes the free point closest in angle). Keeps which side
    of the sphere a node is on, removes clumps (3-D version of ring_positions)."""
    n = len(dirs)
    pts = fibonacci_sphere(n)
    unit = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    out, free = np.zeros_like(pts), list(range(n))
    for i in np.argsort(-np.linalg.norm(dirs, axis=1)):
        j = max(free, key=lambda k: pts[k] @ unit[i])
        out[i] = pts[j]
        free.remove(j)
    return out


def spread_3d(xyz: np.ndarray, r_min: float = 0.15, r_max: float = 0.65) -> np.ndarray:
    """3-D version of spread_radially: directions spread over the sphere, radius = rank of
    the distance from the centroid (ordinal positions)."""
    if len(xyz) < 2:
        return np.zeros((len(xyz), 3))
    v = xyz - xyz.mean(axis=0)
    rank = np.argsort(np.argsort(np.linalg.norm(v, axis=1)))
    r = r_min + (r_max - r_min) * rank / (len(xyz) - 1)
    return sphere_assign(v) * r[:, None]


def add_3d_positions(payload: dict, community: pd.Series, emb: pd.DataFrame,
                     seed: int = 42) -> dict:
    """Add x3, y3, z3 to every node of every view (in place; returns the payload).

    clusters  3-D MDS of community centroid embeddings
    top       3-D UMAP of the subreddits' embeddings
    zoom      inner subreddits: 3-D MDS of their embeddings, spread inside a ball of
              radius 0.65; collapsed communities on the unit sphere, on the side where they
              are in the 3-D cluster layout.
    All positions are fixed for every time window.
    """
    def put(node, p):
        node["x3"], node["y3"], node["z3"] = (round(float(v), 4) for v in p)

    c3 = centroid_layout(community, emb, dim=3)
    for nd in payload["views"]["clusters"]["nodes"]:
        put(nd, c3[nd["id"]])

    top = payload["views"]["top"]["nodes"]
    p3 = nv.normalise_layout(embedding_layout_3d([n["id"] for n in top], emb, seed=seed))
    for nd in top:
        put(nd, p3[nd["id"]])

    e = emb.set_index("subreddit")
    for cname, view in payload["views"]["zoom"].items():
        inner = [n for n in view["nodes"] if n["kind"] == "sub"]
        outer = [n for n in view["nodes"] if n["kind"] != "sub"]
        have = [n["id"] for n in inner if n["id"] in e.index]
        xyz = dict(zip(have, spread_3d(mds_layout(e.loc[have].to_numpy(), seed=seed, dim=3))))
        for nd in inner:
            put(nd, xyz.get(nd["id"], np.zeros(3)))
        centre = np.asarray(c3[cname])
        dirs = np.vstack([np.asarray(c3[n["id"]]) - centre if n["kind"] == "community"
                          else -centre for n in outer])            # 'rest of X': away from the others
        for nd, p in zip(outer, sphere_assign(dirs)):
            put(nd, p)
    return payload


# --------------------------------------------------------------------------
# Tables for the notebook (same numbers as the dashboard)
# --------------------------------------------------------------------------
def view_edges(view: dict, payload: dict, freq: str = "M") -> pd.DataFrame:
    """Long table of one view: window, source, target, links, negative, raw/smoothed share."""
    r = np.asarray(view["rec"][freq]).reshape(-1, 5)
    ids = [n["id"] for n in view["nodes"]]
    df = pd.DataFrame(r, columns=["w", "s", "d", "links", "negative"])
    df["window"] = pd.to_datetime(np.asarray(payload["freqs"][freq]["start"])[df["w"]])
    df["source"] = np.asarray(ids)[df["s"]]
    df["target"] = np.asarray(ids)[df["d"]]
    a, b = view["prior"]["edge"]
    df["share"] = df["negative"] / df["links"]
    df["share_smoothed"] = nv.smoothed_share(df["negative"], df["links"], a, b)
    return df[["window", "source", "target", "links", "negative", "share", "share_smoothed"]]


def within_between(view: dict, payload: dict, freq: str = "M") -> pd.DataFrame:
    """Per window: links and negative share WITHIN communities vs BETWEEN them."""
    df = view_edges(view, payload, freq)
    df["kind"] = np.where(df["source"].eq(df["target"]), "within", "between")
    g = df.groupby(["window", "kind"])[["links", "negative"]].sum().unstack("kind")
    out = pd.DataFrame({f"{k}_links": g[("links", k)] for k in ("within", "between")})
    for k in ("within", "between"):
        out[f"{k}_share"] = g[("negative", k)] / g[("links", k)]
    return out


# --------------------------------------------------------------------------
# Alternative 3-D layouts for the top-subreddits view (V3)
# --------------------------------------------------------------------------
def robust_normalise(xyz: np.ndarray, q: float = 95) -> np.ndarray:
    """Centre on the mean and scale so the q-th percentile distance from the centre is 1.
    Nodes further out are pulled in on a log scale (r -> 1 + log r), so a few isolated
    nodes cannot squeeze everyone else into the middle. Directions are kept."""
    v = xyz - xyz.mean(axis=0)
    r = np.linalg.norm(v, axis=1)
    s = np.percentile(r, q) or 1.0
    rn = r / s
    rc = np.where(rn > 1, 1 + np.log(np.maximum(rn, 1)), rn)
    return v / np.maximum(r, 1e-12)[:, None] * (rc * 0.9)[:, None]


def _link_graph(view: dict) -> nx.Graph:
    """Undirected whole-period graph of a view: weight = log(1 + links A->B + links B->A)."""
    r = np.asarray(view["rec"]["Y"]).reshape(-1, 5)
    ids = [n["id"] for n in view["nodes"]]
    G = nx.Graph()
    G.add_nodes_from(ids)
    for s, d, n in zip(r[:, 1], r[:, 2], r[:, 3]):
        if s == d:
            continue
        a, b = ids[s], ids[d]
        G.add_edge(a, b, links=G.get_edge_data(a, b, {"links": 0})["links"] + int(n))
    for _, _, e in G.edges(data=True):
        e["weight"] = float(np.log1p(e["links"]))
    return G


def fa2_3d(G: nx.Graph, pos: dict | None = None, seed: int = 42, max_iter: int = 600, **kw) -> dict:
    """networkx ForceAtlas2 in 3-D (log link weights). kw: scaling_ratio, gravity, linlog,
    distributed_action (Gephi's 'dissuade hubs'), strong_gravity."""
    p = nx.forceatlas2_layout(G, pos=pos, dim=3, max_iter=max_iter, weight="weight", seed=seed, **kw)
    return {n: np.asarray(v) for n, v in p.items()}


TOP_LAYOUTS = {   # id: (label, description) -- shown in the dashboard's Layout dropdown
    "umap": ("UMAP (V2)", "3-D UMAP of the embeddings (n_neighbors 15, min_dist 0.3): close = similar audience"),
    "umap_spread": ("UMAP spread", "3-D UMAP, n_neighbors 99 (all others: global structure), min_dist 1.5, spread 2: "
                    "same meaning, opened up"),
    "fa2_bal": ("FA2 balanced", "ForceAtlas2 3-D on whole-period links (log weights), scaling 10, gravity 1"),
    "fa2_spread": ("FA2 spread", "ForceAtlas2 3-D, scaling 40, gravity 0.2: more room between nodes"),
    "fa2_linlog": ("FA2 LinLog + dissuade hubs", "ForceAtlas2 3-D, LinLog, dissuade hubs, scaling 10, gravity 1: "
                   "tighter, better separated groups, hubs pushed outwards"),
    "umap_fa2": ("UMAP → FA2 refine", "start from the UMAP positions, 150 ForceAtlas2 iterations (scaling 10, "
                 "gravity 1): topic geography kept, crowded core pushed apart by links"),
}


def add_top_layouts(payload: dict, emb: pd.DataFrame, seed: int = 42) -> dict:
    """Add views.top.layouts = {id: {label, desc, pos: [[x, y, z], ...]}} (node order),
    all robust-normalised. 'umap' is the V2 layout (x3, y3, z3), re-normalised the same way."""
    import umap

    view = payload["views"]["top"]
    ids = [n["id"] for n in view["nodes"]]
    G = _link_graph(view)
    base = np.array([[n["x3"], n["y3"], n["z3"]] for n in view["nodes"]])
    e = emb.set_index("subreddit")
    have = [n for n in ids if n in e.index]
    xyz = umap.UMAP(n_components=3, metric="cosine", n_neighbors=min(99, len(have) - 1), min_dist=1.5,
                    spread=2.0, random_state=seed).fit_transform(e.loc[have])
    um = dict(zip(have, xyz))
    centre = xyz.mean(axis=0)
    raw = {
        "umap": base,
        "umap_spread": np.array([um.get(n, centre) for n in ids]),
        "fa2_bal": fa2_3d(G, seed=seed, scaling_ratio=10, gravity=1),
        "fa2_spread": fa2_3d(G, seed=seed, scaling_ratio=40, gravity=0.2),
        "fa2_linlog": fa2_3d(G, seed=seed, scaling_ratio=10, gravity=1, linlog=True, distributed_action=True),
        "umap_fa2": fa2_3d(G, pos={n: base[i] * 100 for i, n in enumerate(ids)}, seed=seed, max_iter=150,
                           scaling_ratio=10, gravity=1),
    }
    view["layouts"] = {}
    for k, (label, desc) in TOP_LAYOUTS.items():
        p = raw[k]
        arr = np.array([p[n] for n in ids]) if isinstance(p, dict) else p
        view["layouts"][k] = {"label": label, "desc": desc,
                              "pos": np.round(robust_normalise(arr), 4).tolist()}
    return payload
