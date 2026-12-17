"""
Negativity before vs after the LAST POST of a quarantined community (e.g. r/european),
measured in the subreddits RELATED to it by the k-means clustering, against a control group.

Pipeline
--------
1. `last_post_report`      : find (and let you check) the date of the community's last post.
2. `related_from_cluster`  : treated group = the other members of the community's k-means cluster.
3. `run_cluster_event`     : control group + t-tests, for several window lengths (weeks around the date).
4. plots                   : `plot_activity`, `plot_event_study`, `plot_changes`, `plot_summary`.

Control group (details in `run_cluster_event`): subreddits from OTHER clusters, with no link to the
community just before the event, active in the same windows, matched 1:1 (or 1:ratio) on
pre-period activity and pre-period negativity.

Tests (unit = one subreddit; score = negative share over the window):
    - paired t-test post vs pre in the treated group and in the control group (+ Wilcoxon)
    - Welch t-test on the change of treated vs the change of control = difference-in-differences
    - same tests with three scores: 'pooled' (all links of the window), 'mean' and 'median'
      of the weekly negative shares
    - 'aggregate' robustness check: Welch t-test on the WEEKLY series of the whole group
Expected links DataFrame: SOURCE_SUBREDDIT, TARGET_SUBREDDIT, TIMESTAMP (datetime64),
LINK_SENTIMENT (-1 negative, 1 neutral/positive).
`clustered_df` = output of find_clusters: first column = subreddit name, then the embedding
columns, last column = 'cluster'.
"""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


# --------------------------------------------------------------------------
# Basic helpers
# --------------------------------------------------------------------------
def _lower(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower()


def prepare(links: pd.DataFrame, direction: str = "out") -> pd.DataFrame:
    """Long table (sub, ts, neg). 'out' = negativity a subreddit SENDS, 'in' = RECEIVES, 'both' = either."""
    if direction not in {"out", "in", "both"}:
        raise ValueError("direction must be 'out', 'in' or 'both'")
    neg = (links["LINK_SENTIMENT"] == -1).astype("int8").to_numpy()
    ts = links["TIMESTAMP"].to_numpy()
    parts = []
    if direction in ("out", "both"):
        parts.append(pd.DataFrame({"sub": _lower(links["SOURCE_SUBREDDIT"]).to_numpy(), "ts": ts, "neg": neg}))
    if direction in ("in", "both"):
        parts.append(pd.DataFrame({"sub": _lower(links["TARGET_SUBREDDIT"]).to_numpy(), "ts": ts, "neg": neg}))
    return pd.concat(parts, ignore_index=True)


def window_stats(long: pd.DataFrame, start, end, min_links_week: int = 3) -> pd.DataFrame:
    """Per-subreddit negativity in [start, end): pooled, mean and median of the weekly shares
    (weeks with fewer than `min_links_week` links are ignored for mean / median)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    w = long[(long["ts"] >= start) & (long["ts"] < end)]
    wk = ((w["ts"] - start) // pd.Timedelta(days=7)).rename("wk")
    g = w.groupby([w["sub"], wk]).agg(n=("neg", "size"), neg=("neg", "sum")).reset_index()
    totals = g.groupby("sub").agg(n_links=("n", "sum"), n_neg=("neg", "sum"))
    ok = g[g["n"] >= min_links_week].copy()
    ok["share"] = ok["neg"] / ok["n"]
    weekly = ok.groupby("sub")["share"].agg(mean="mean", median="median", n_weeks="size")
    out = totals.join(weekly)
    out["n_weeks"] = out["n_weeks"].fillna(0).astype(int)
    out["pooled"] = out["n_neg"] / out["n_links"]
    return out[["n_links", "n_neg", "n_weeks", "pooled", "mean", "median"]]


def _weekly_group(long: pd.DataFrame, subs, start, n_weeks: int) -> pd.DataFrame:
    """Weekly pooled negative share of a GROUP of subreddits, n_weeks weekly bins from `start`."""
    start = pd.Timestamp(start)
    stop = start + pd.Timedelta(weeks=n_weeks)
    w = long[long["sub"].isin(set(subs)) & (long["ts"] >= start) & (long["ts"] < stop)]
    wk = ((w["ts"] - start) // pd.Timedelta(days=7)).rename("wk")
    g = w.groupby(wk).agg(n=("neg", "size"), neg=("neg", "sum")).reindex(range(n_weeks), fill_value=0)
    g["share"] = g["neg"] / g["n"].replace(0, np.nan)
    return g


# --------------------------------------------------------------------------
# 1. Last post
# --------------------------------------------------------------------------
def last_post_report(links: pd.DataFrame, community: str, n_last: int = 8) -> dict:
    """When did `community` stop posting? 'Post' = a link whose SOURCE is the community.

    Returns the last post timestamp, the event date used by the analysis (the day AFTER the last post,
    so that the last day belongs to the 'before' period), the last posts, and monthly activity.
    CHECK this against the date you expect (e.g. 29 Feb 2016): a stray post long after the real end
    of activity would shift the event date."""
    community = community.lower()
    src = links.loc[_lower(links["SOURCE_SUBREDDIT"]) == community, "TIMESTAMP"].sort_values()
    tgt = links.loc[_lower(links["TARGET_SUBREDDIT"]) == community, "TIMESTAMP"].sort_values()
    if src.empty:
        raise ValueError(f"'{community}' never appears as SOURCE_SUBREDDIT in the data")
    last = src.iloc[-1]
    monthly = src.groupby(src.dt.to_period("M")).size()
    return dict(community=community, last_post=last, event=last.normalize() + pd.Timedelta(days=1),
                last_posts=src.tail(n_last).reset_index(drop=True),
                last_link_received=tgt.iloc[-1] if len(tgt) else pd.NaT,
                n_posts=len(src), monthly_posts=monthly.tail(12))


# --------------------------------------------------------------------------
# 2. Related subreddits from the clustering
# --------------------------------------------------------------------------
def related_from_cluster(clustered_df: pd.DataFrame, community: str, max_related: int | None = None) -> pd.DataFrame:
    """Other members of the community's cluster, with their cosine similarity to it
    (computed on the embedding columns of `clustered_df`). `max_related` keeps only the most similar."""
    community = community.lower()
    names = _lower(clustered_df.iloc[:, 0]).reset_index(drop=True)
    cl = clustered_df["cluster"].reset_index(drop=True)
    hit = names == community
    if not hit.any():
        raise ValueError(f"'{community}' is not in clustered_df (is it in the embeddings / the reduced set?)")
    cid = cl[hit].iloc[0]
    X = clustered_df.iloc[:, 1:-1].to_numpy(float)
    Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    sim = Xn @ Xn[hit.to_numpy().argmax()]
    members = (cl == cid) & ~hit
    out = pd.DataFrame({"subreddit": names[members].to_numpy(), "similarity": sim[members.to_numpy()],
                        "cluster": cid}).sort_values("similarity", ascending=False).reset_index(drop=True)
    return out.head(max_related) if max_related else out


# --------------------------------------------------------------------------
# Matching and tests
# --------------------------------------------------------------------------
def pick_controls(treated: pd.DataFrame, pool: pd.DataFrame, ratio: int = 1, match_on=("n", "pooled")) -> list:
    """Optimal one-to-one matching (Hungarian algorithm) on standardised pre-period features;
    repeated `ratio` times without replacement."""
    def feats(df):
        f = pd.DataFrame(index=df.index)
        if "n" in match_on:
            f["n"] = np.log1p(df["n_links_pre"].astype(float))
        if "pooled" in match_on:
            f["pooled"] = df["pooled_pre"].astype(float)
        return f

    ft, fp = feats(treated), feats(pool)
    allf = pd.concat([ft, fp])
    mu, sd = allf.mean(), allf.std(ddof=0).replace(0, 1)
    ft, fp = (ft - mu) / sd, (fp - mu) / sd
    chosen, available = [], list(fp.index)
    for _ in range(ratio):
        if not available:
            break
        _, cols = linear_sum_assignment(cdist(ft.to_numpy(), fp.loc[available].to_numpy()))
        picked = [available[c] for c in cols]
        chosen += picked
        available = [a for a in available if a not in set(picked)]
    return chosen


def _paired(pre, post) -> dict:
    d = post - pre
    n = len(d)
    sd = d.std(ddof=1)
    se = sd / np.sqrt(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, p = stats.ttest_1samp(d, 0.0)
        try:
            p_np = stats.wilcoxon(d).pvalue
        except ValueError:
            p_np = np.nan
    crit = stats.t.ppf(0.975, n - 1)
    return dict(n_treated=n, mean_pre=pre.mean(), mean_post=post.mean(), effect=d.mean(),
                ci_low=d.mean() - crit * se, ci_high=d.mean() + crit * se, t=t, p=p, p_nonparam=p_np,
                cohen_d=d.mean() / sd if sd > 0 else np.nan)


def _welch(x1, x2, n_labels=("n_treated", "n_control")) -> dict:
    """Welch t-test of mean(x1) - mean(x2) (+ Mann-Whitney)."""
    n1, n2 = len(x1), len(x2)
    v1, v2 = x1.var(ddof=1), x2.var(ddof=1)
    eff = x1.mean() - x2.mean()
    se = np.sqrt(v1 / n1 + v2 / n2)
    dof = se**4 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)) if se > 0 else np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, p = stats.ttest_ind(x1, x2, equal_var=False)
        try:
            p_np = stats.mannwhitneyu(x1, x2, alternative="two-sided").pvalue
        except ValueError:
            p_np = np.nan
    crit = stats.t.ppf(0.975, dof) if np.isfinite(dof) else np.nan
    sp = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    return {n_labels[0]: n1, n_labels[1]: n2, "mean_pre": np.nan, "mean_post": np.nan, "effect": eff,
            "ci_low": eff - crit * se, "ci_high": eff + crit * se, "t": t, "p": p, "p_nonparam": p_np,
            "cohen_d": eff / sp if sp > 0 else np.nan}


def _bh(p) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    pv, n = p[ok], ok.sum()
    if n:
        o = np.argsort(pv)
        adj = np.minimum.accumulate((pv[o] * n / np.arange(1, n + 1))[::-1])[::-1]
        r = np.empty(n)
        r[o] = np.minimum(adj, 1)
        out[ok] = r
    return out


def _adjust(df: pd.DataFrame) -> pd.DataFrame:
    """Benjamini-Hochberg within each test type."""
    df = df.copy()
    df["p"] = pd.to_numeric(df["p"], errors="coerce")
    df["p_adj"] = np.nan
    for _, idx in df.groupby("test").groups.items():
        df.loc[idx, "p_adj"] = _bh(df.loc[idx, "p"].to_numpy())
    return df


# --------------------------------------------------------------------------
# 3. Main analysis
# --------------------------------------------------------------------------
def run_cluster_event(links: pd.DataFrame, clustered_df: pd.DataFrame, community: str = "european",
                      event=None, windows=(4, 8, 12, 26, 52), direction: str = "out",
                      drop_community_links: bool = True, max_related: int | None = None,
                      ratio: int = 3, lookback_weeks: int = 26, exclude_linked_from_control: bool = True,
                      min_links: int = 30, min_links_week: int = 3, min_weeks: int = 3, min_treated: int = 5,
                      match_on=("n", "pooled"), score_stats=("pooled", "mean", "median")) -> dict:
    """Before/after test in the subreddits of the community's cluster, against a matched control.

    event : date string (e.g. '2016-02-29'). None -> day after the community's last post found in the data.
            NOTE: the window 'before' is [event - W weeks, event), 'after' is [event, event + W weeks).
    drop_community_links : remove all links to/from the community when computing negativity (recommended:
            those links disappear at the event and would create a mechanical before/after change).
    max_related : keep only the N cluster members closest to the community (None = whole cluster).
    """
    community = community.lower()
    notes: list[str] = []
    report = last_post_report(links, community)
    ev = pd.Timestamp(event) if event is not None else report["event"]
    print(f"Last post of '{community}': {report['last_post']}  ->  event date used: {ev.date()}")

    related = related_from_cluster(clustered_df, community, max_related)
    treated_all = set(related["subreddit"])
    names = _lower(clustered_df.iloc[:, 0]).reset_index(drop=True)
    cl = clustered_df["cluster"].reset_index(drop=True)
    own_cluster = cl[names == community].iloc[0]
    other_clusters = set(names[cl != own_cluster])           # known NOT to be in the community's cluster
    print(f"Cluster {own_cluster}: {len(treated_all)} related subreddits "
          f"({len(other_clusters)} subreddits in other clusters available for the control)")

    src, tgt = _lower(links["SOURCE_SUBREDDIT"]), _lower(links["TARGET_SUBREDDIT"])
    linked: set = set()
    if exclude_linked_from_control:
        m = (links["TIMESTAMP"] >= ev - pd.Timedelta(weeks=lookback_weeks)) & (links["TIMESTAMP"] < ev)
        linked = (set(src[m & (tgt == community)]) | set(tgt[m & (src == community)])) - {community}
    if drop_community_links:
        long = prepare(links[~((src == community) | (tgt == community))], direction)
    else:
        long = prepare(links, direction)
    d0, d1 = links["TIMESTAMP"].min(), links["TIMESTAMP"].max() + pd.Timedelta(seconds=1)

    rows, agg_rows, groups, tables = [], [], {}, {}
    for W in windows:
        pre_s, post_e = ev - pd.Timedelta(weeks=W), ev + pd.Timedelta(weeks=W)
        if pre_s < d0 or post_e > d1:
            notes.append(f"{W}w: skipped (needs {pre_s.date()} -> {post_e.date()}, data covers {d0.date()} -> {d1.date()})")
            continue
        pre = window_stats(long, pre_s, ev, min_links_week)
        post = window_stats(long, ev, post_e, min_links_week)
        j = pre.join(post, lsuffix="_pre", rsuffix="_post", how="inner")
        elig = j[(j["n_links_pre"] >= min_links) & (j["n_links_post"] >= min_links)
                 & (j["n_weeks_pre"] >= min_weeks) & (j["n_weeks_post"] >= min_weeks)]
        tr = elig[elig.index.isin(treated_all)]
        if len(tr) < min_treated:
            notes.append(f"{W}w: skipped (only {len(tr)} eligible related subreddits out of {len(treated_all)})")
            continue
        pool = elig[elig.index.isin(other_clusters) & ~elig.index.isin(linked) & (elig.index != community)]
        ctrl_idx = pick_controls(tr, pool, ratio, match_on)
        if len(ctrl_idx) < 3:
            notes.append(f"{W}w: skipped (control pool too small: {len(pool)})")
            continue
        ct = elig.loc[ctrl_idx]
        groups[W] = (list(tr.index), list(ctrl_idx))
        tables[W] = pd.concat([tr.assign(group="related (treated)"), ct.assign(group="control")])

        base = dict(community=community, event=ev.date(), window_weeks=W, direction=direction)
        for st in score_stats:
            a_t, b_t, a_c, b_c = (tr[f"{st}_pre"].to_numpy(), tr[f"{st}_post"].to_numpy(),
                                  ct[f"{st}_pre"].to_numpy(), ct[f"{st}_post"].to_numpy())
            rows.append(base | dict(stat=st, test="related post vs pre", n_control=np.nan) | _paired(a_t, b_t))
            rows.append(base | dict(stat=st, test="control post vs pre") | _paired(a_c, b_c)
                        | dict(n_control=len(ct), n_treated=np.nan))
            rows.append(base | dict(stat=st, test="DiD (related vs control)") | _welch(b_t - a_t, b_c - a_c))

        # aggregate robustness check: weekly pooled series of the whole group
        s = {}
        for lab, idx in [("related", list(tr.index)), ("control", list(ctrl_idx))]:
            s[lab] = (_weekly_group(long, idx, pre_s, W)["share"], _weekly_group(long, idx, ev, W)["share"])
        diff = (s["related"][0] - s["control"][0], s["related"][1] - s["control"][1])
        for lab, (x1, x2) in [("related weekly series", s["related"]), ("control weekly series", s["control"]),
                              ("related - control weekly series", diff)]:
            x1, x2 = x1.dropna().to_numpy(), x2.dropna().to_numpy()
            if len(x1) >= 4 and len(x2) >= 4:
                r = _welch(x2, x1, ("n_weeks_post", "n_weeks_pre"))   # effect = post - pre
                r["mean_pre"], r["mean_post"] = x1.mean(), x2.mean()
                agg_rows.append(base | dict(test=lab, stat="weekly pooled") | r)

    res = _adjust(pd.DataFrame(rows)) if rows else pd.DataFrame()
    agg = _adjust(pd.DataFrame(agg_rows)) if agg_rows else pd.DataFrame()
    for n in notes:
        print(n)
    return dict(community=community, event=ev, report=report, related=related, results=res, aggregate=agg,
                groups=groups, tables=tables, long=long, notes=notes)


# --------------------------------------------------------------------------
# Diagnostics on the control (pre-event data only)
# --------------------------------------------------------------------------
def control_diagnostics(out: dict, W: int, min_links_half: int = 5) -> dict:
    """1. balance: related vs control on the matching variables (|SMD| < 0.1 good, > 0.25 poor).
    2. pre-trend: did the two groups already move differently in the two halves of the pre window?
       A significant p-value means the control is doubtful."""
    long, ev = out["long"], out["event"]
    tr, ct = out["groups"][W]
    pre = window_stats(long, ev - pd.Timedelta(weeks=W), ev)
    rows = []
    for var, f in [("pre #links (log)", lambda d: np.log1p(d["n_links"])),
                   ("pre negativity (pooled)", lambda d: d["pooled"]),
                   ("pre negativity (weekly mean)", lambda d: d["mean"])]:
        a, b = f(pre.loc[pre.index.isin(tr)]), f(pre.loc[pre.index.isin(ct)])
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        rows.append(dict(variable=var, related=a.mean(), control=b.mean(),
                         SMD=(a.mean() - b.mean()) / sd if sd > 0 else np.nan))
    mid = ev - pd.Timedelta(weeks=W) / 2
    h1, h2 = window_stats(long, ev - pd.Timedelta(weeks=W), mid), window_stats(long, mid, ev)
    j = h1.join(h2, lsuffix="_1", rsuffix="_2", how="inner")
    j = j[(j["n_links_1"] >= min_links_half) & (j["n_links_2"] >= min_links_half)]
    j["trend"] = j["pooled_2"] - j["pooled_1"]
    a, b = j.loc[j.index.isin(tr), "trend"], j.loc[j.index.isin(ct), "trend"]
    if len(a) >= 3 and len(b) >= 3:
        t, p = stats.ttest_ind(a, b, equal_var=False)
        pretrend = dict(n_related=len(a), n_control=len(b), trend_related=a.mean(), trend_control=b.mean(),
                        diff=a.mean() - b.mean(), t=t, p=p)
    else:
        pretrend = dict(note="not enough subreddits with data in both halves of the pre window")
    return dict(balance=pd.DataFrame(rows), pretrend=pretrend)


# --------------------------------------------------------------------------
# 4. Graphs
# --------------------------------------------------------------------------
def plot_activity(links: pd.DataFrame, community: str, event=None, weeks_before: int = 52, weeks_after: int = 12):
    """Weekly posts of the community (and links it receives): confirms the date of the last post."""
    community = community.lower()
    rep = last_post_report(links, community)
    ev = pd.Timestamp(event) if event is not None else rep["event"]
    s, e = ev - pd.Timedelta(weeks=weeks_before), ev + pd.Timedelta(weeks=weeks_after)
    src, tgt = _lower(links["SOURCE_SUBREDDIT"]), _lower(links["TARGET_SUBREDDIT"])
    ts = links["TIMESTAMP"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for lab, m, c in [("posts made in the community", src == community, "tab:red"),
                      ("links received from other subreddits", tgt == community, "tab:grey")]:
        t = ts[m & (ts >= s) & (ts < e)]
        wk = ((t - s) // pd.Timedelta(days=7))
        g = wk.value_counts().reindex(range(weeks_before + weeks_after), fill_value=0).sort_index()
        ax.plot([s + pd.Timedelta(weeks=i) for i in g.index], g.values, color=c, label=lab)
    ax.axvline(ev, color="k", ls="--", lw=1, label=f"event: {ev.date()}")
    ax.set_ylabel("links per week")
    ax.set_title(f"r/{community}: activity around its last post")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_event_study(out: dict, W: int = 12, weeks_before: int | None = None, weeks_after: int | None = None):
    """Top: weekly negative share of the related subreddits vs the control group.
    Bottom: the difference (related - control) with 95% CI. Lines should be parallel BEFORE the event."""
    long, ev = out["long"], out["event"]
    tr, ct = out["groups"][W]
    wb, wa = weeks_before or W, weeks_after or W
    start = ev - pd.Timedelta(weeks=wb)
    g = {k: _weekly_group(long, idx, start, wb + wa) for k, idx in [("related", tr), ("control", ct)]}
    x = np.arange(-wb, wa)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for k, c in [("related", "tab:red"), ("control", "tab:blue")]:
        p, n = g[k]["share"], g[k]["n"]
        se = np.sqrt(p * (1 - p) / n)
        n_s = len(tr) if k == "related" else len(ct)
        a1.plot(x, p, color=c, marker="o", ms=3, label=f"{k} (n={n_s} subreddits)")
        a1.fill_between(x, p - 1.96 * se, p + 1.96 * se, color=c, alpha=0.15)
    d = g["related"]["share"] - g["control"]["share"]
    se = np.sqrt(g["related"]["share"] * (1 - g["related"]["share"]) / g["related"]["n"]
                 + g["control"]["share"] * (1 - g["control"]["share"]) / g["control"]["n"])
    a2.plot(x, d, color="k", marker="o", ms=3)
    a2.fill_between(x, d - 1.96 * se, d + 1.96 * se, color="k", alpha=0.12)
    a2.axhline(d[x < 0].mean(), color="grey", ls=":", lw=1, label="mean before")
    a2.axhline(d[x >= 0].mean(), color="tab:green", ls=":", lw=1, label="mean after")
    for a in (a1, a2):
        a.axvline(0, color="k", ls="--", lw=1)
    a1.set_ylabel("share of negative links")
    a2.set_ylabel("related - control")
    a2.set_xlabel(f"weeks relative to {ev.date()} (last post of r/{out['community']})")
    a1.set_title(f"Weekly negativity - window {W} weeks")
    a1.legend()
    a2.legend()
    fig.tight_layout()
    return fig


def plot_changes(out: dict, W: int = 12, stat: str = "pooled"):
    """Distribution of the per-subreddit change (post - pre): this is what the t-tests compare."""
    t = out["tables"][W]
    t = t.assign(change=t[f"{stat}_post"] - t[f"{stat}_pre"])
    groups = ["related (treated)", "control"]
    data = [t.loc[t["group"] == g, "change"].to_numpy() for g in groups]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot(data, showfliers=False)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"{g}\n(n={len(d)})" for g, d in zip(groups, data)])
    rng = np.random.default_rng(0)
    for i, (d, c) in enumerate(zip(data, ["tab:red", "tab:blue"]), 1):
        ax.scatter(i + rng.normal(0, 0.05, len(d)), d, s=10, alpha=0.4, color=c)
        ax.scatter(i, d.mean(), marker="D", color="k", zorder=3, label="mean" if i == 1 else None)
    ax.axhline(0, color="grey", lw=1)
    ax.set_ylabel(f"change in negative share ({stat}), post - pre")
    ax.set_title(f"Per-subreddit change, window {W} weeks")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_summary(out: dict):
    """DiD effect (related minus control, post minus pre) with 95% CI, for every window and score."""
    d = out["results"]
    d = d[d["test"] == "DiD (related vs control)"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    marks = {"pooled": "o", "mean": "s", "median": "^"}
    for k, (st, g) in enumerate(d.groupby("stat")):
        pos = np.arange(len(g)) * 4 + k
        sig = g["p_adj"] < 0.05
        ax.errorbar(g["effect"], pos, xerr=[g["effect"] - g["ci_low"], g["ci_high"] - g["effect"]],
                    fmt="none", ecolor="grey", capsize=2)
        ax.scatter(g["effect"], pos, marker=marks.get(st, "o"), c=np.where(sig, "tab:red", "grey"),
                   zorder=3, label=st)
    wins = sorted(d["window_weeks"].unique())
    ax.set_yticks([i * 4 + 1 for i in range(len(wins))])
    ax.set_yticklabels([f"{w} weeks" for w in wins])
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("DiD in negative share (after - before, related - control); red = p_adj < 0.05")
    ax.legend(title="score")
    fig.tight_layout()
    return fig
