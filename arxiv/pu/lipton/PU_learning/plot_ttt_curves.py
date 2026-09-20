"""
Build continual-learning accuracy curves for the TTT strategies from the per-sample
records CSV written by eval_TEDn_X_rewrite_Z_ttt.py.

Figures (saved to <outdir>):
  ttt_curve_sample.png             overlay: mean accuracy vs sample number
  ttt_curve_sample_cumulative.png  overlay: cumulative accuracy vs sample number
  ttt_curve_batch.png              overlay: per-batch accuracy vs batch number
  ttt_curve_<strategy>_sample.png  per strategy: mean + cumulative

Expected shapes: online rises then plateaus (above none); none flat; episodic climbs
within each batch and drops at the reset boundary (sawtooth at the sample level, flat
at the batch level).

Standalone:  python plot_ttt_curves.py [samples_csv] [outdir]
"""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statistics import NormalDist

try:
    from scipy.stats import t as _student_t
except Exception:  # pragma: no cover - scipy is expected in the analysis env
    _student_t = None
from sklearn.metrics import roc_auc_score

# Presentation-readable defaults applied to every figure below (no data changes).
plt.rcParams.update({
    "figure.figsize": (11, 7),
    "font.size": 20,
    "axes.labelsize": 30,
    "xtick.labelsize": 24,
    "ytick.labelsize": 24,
    "legend.fontsize": 24,
    "legend.title_fontsize": 24,
})

def _savefig(outdir, basename):
    """Save the current figure as PNG+PDF, or PDF-only when TTT_PDF_ONLY=1. bbox_inches="tight"
    so the below-axes legend (see _legend()) is never clipped."""
    if os.environ.get("TTT_PDF_ONLY", "") != "1":
        plt.savefig(os.path.join(outdir, f"{basename}.png"), dpi=150, bbox_inches="tight")
    plt.savefig(os.path.join(outdir, f"{basename}.pdf"), bbox_inches="tight")


MEAN_LINEWIDTH = 5.3
MEAN_LINEWIDTH_WIDE = 5.9
CI_ALPHA = 0.38


def _legend(title=None):
    """Legend placed BELOW the axes (never inside the [0,1] y-range where curves live), so a
    long renamed label (e.g. "Test-Time Training (Sun et al)") can never overlap a curve."""
    plt.legend(title=title, loc="upper center", bbox_to_anchor=(0.5, -0.18),
               ncol=2, frameon=False)


STRATEGY_ORDER = ["none", "episodic", "online"]
STRATEGY_COLOR = {"none": "#FFA500", "episodic": "#ff7f0e", "online": "#1f77b4"}
# Legend display names (used only when TTT_RENAME=1; unknown strategies fall back to raw name).
STRATEGY_LABEL = {"none": "Supervised",
                  "online": "Test-Time Training (Sun et al)",
                  "episodic": "Episodic Test-Time Training"}
# Strategies to omit from every figure (comma list, e.g. TTT_EXCLUDE=episodic).
EXCLUDE = set(x for x in os.environ.get("TTT_EXCLUDE", "").split(",") if x)
RENAME = os.environ.get("TTT_RENAME", "") == "1"


def _disp(s):
    """Legend label for strategy `s`."""
    return STRATEGY_LABEL.get(s, s)


def _rolling(series, window):
    return series.rolling(window=window, center=True, min_periods=max(1, window // 4)).mean()


def _xvals(index, scale=1):
    return np.asarray(index, dtype=float) * scale


def _maybe_shift_marker(x):
    if x is not None:
        plt.axvline(x, color="red", linewidth=5.6, linestyle="--", alpha=0.9)


def _sample_curves(df, col="correct"):
    """Mean-across-seeds `col` per sample_id, for each strategy."""
    out = {}
    for strat, g in df.groupby("strategy"):
        out[strat] = g.groupby("sample_id")[col].mean().sort_index()
    return out


def _batch_curves(df, col="correct"):
    """Mean-across-seeds per-batch `col`, for each strategy."""
    out = {}
    for strat, g in df.groupby("strategy"):
        per_seed_batch = g.groupby(["seed", "batch_id"])[col].mean().reset_index()
        out[strat] = per_seed_batch.groupby("batch_id")[col].mean().sort_index()
    return out


def _batch_balanced_accuracy(df, col="correct"):
    """Per strategy: balanced accuracy per batch = mean(human-side `col`, AI-side `col`),
    each averaged across seeds first. Unlike a plain per-batch mean of `col` (_batch_curves),
    this is robust to a batch's human:AI row ratio not being 1:1 -- which happens in the
    z332_only view, where AI rows are filtered down to one ai_source and can be sparse or
    absent in some batches. Batches missing either class are NaN (dropped), matching the
    existing convention for Z-subset curves (see make_ramp_plots)."""
    out = {}
    for strat, g in df.groupby("strategy"):
        def _side(label):
            sub = g[g["label"] == label]
            per_seed = sub.groupby(["seed", "batch_id"])[col].mean().reset_index()
            return per_seed.groupby("batch_id")[col].mean()
        combined = pd.concat([_side("human").rename("h"), _side("ai").rename("a")], axis=1)
        out[strat] = ((combined["h"] + combined["a"]) / 2.0).dropna().sort_index()
    return out


def _balanced_rolling(df, col, window):
    """Per strategy: rolling-window balanced accuracy vs sample number. A centered rolling
    mean of `col` is computed separately within the human-only and AI-only sub-sequences
    (each in their own sample_id order), then both are reindexed onto the full sample_id
    axis (nearest available value) and averaged. This is what makes it 'balanced': the
    result doesn't depend on the human:AI row ratio inside a window, unlike a plain rolling
    mean of `col` over all rows (relevant for the z332_only view's sparse AI rows)."""
    out = {}
    all_sids = np.sort(df["sample_id"].unique())
    for strat, g in df.groupby("strategy"):
        hu = g[g["label"] == "human"].groupby("sample_id")[col].mean().sort_index()
        ai = g[g["label"] == "ai"].groupby("sample_id")[col].mean().sort_index()
        hu_r = _rolling(hu, window).reindex(all_sids).ffill().bfill()
        ai_r = _rolling(ai, window).reindex(all_sids).ffill().bfill()
        out[strat] = ((hu_r + ai_r) / 2.0).dropna()
    return out


def _cumulative_balanced_accuracy(df, col="correct"):
    """Per strategy: cumulative balanced accuracy vs sample number = running mean of `col`
    within human rows and within AI rows so far, averaged; per seed then averaged across
    seeds by sample_id. NaN before the first row of either class has appeared in that seed's
    stream (e.g. the z332_only view before any AI-of-source row shows up)."""
    out = {}
    for strat, g in df.groupby("strategy"):
        pieces = []
        for _seed, gs in g.groupby("seed"):
            gs = gs.sort_values("sample_id")
            is_ai = (gs["label"].values == "ai")
            val = gs[col].values.astype(float)
            sid = gs["sample_id"].values
            h_cnt = np.cumsum(~is_ai)
            a_cnt = np.cumsum(is_ai)
            h_sum = np.cumsum(np.where(~is_ai, val, 0.0))
            a_sum = np.cumsum(np.where(is_ai, val, 0.0))
            with np.errstate(invalid="ignore", divide="ignore"):
                h_acc = np.where(h_cnt > 0, h_sum / np.maximum(h_cnt, 1), np.nan)
                a_acc = np.where(a_cnt > 0, a_sum / np.maximum(a_cnt, 1), np.nan)
            pieces.append(pd.Series((h_acc + a_acc) / 2.0, index=sid))
        out[strat] = pd.concat(pieces, axis=1).mean(axis=1).sort_index() if pieces else pd.Series(dtype=float)
    return out


def _overlay_accuracy(curves, strategies, color, outdir, basename, xlabel, ylabel, title, window,
                       bold_curves=None, x_scale=1, marker_x=None, band=None):
    """Overlay run-mean accuracy curves for each strategy, with optional mean CI ribbons."""
    plt.figure(figsize=(11, 7))
    for s in strategies:
        bold = bold_curves[s] if bold_curves is not None else curves[s]
        if band is not None and s in band:
            lo, hi = band[s]
            _draw_ci_band(lo, hi, color(s), x_scale=x_scale)
        plt.plot(_xvals(bold.index, x_scale), bold.values, color=color(s), linewidth=MEAN_LINEWIDTH_WIDE, label=_disp(s))
    plt.axhline(0.5, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
    _maybe_shift_marker(marker_x)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.ylim(0, 1)
    _legend()
    plt.grid(False)
    plt.tight_layout()
    _savefig(outdir, basename)
    plt.close()


def _present(strategies):
    ordered = [s for s in STRATEGY_ORDER if s in strategies] + \
              [s for s in strategies if s not in STRATEGY_ORDER]
    return [s for s in ordered if s not in EXCLUDE]


def _safe_auc(y, s):
    """AUC that higher prob_ai => AI (== the reported flip=False metric, since
    roc_auc_score(1-y,1-s)==roc_auc_score(y,s)). NaN if a window is single-class."""
    y = np.asarray(y)
    if np.unique(y).size < 2:
        return np.nan
    return roc_auc_score(y, np.asarray(s))


def _sliding_auc(df, window, stride):
    """Per strategy: AUC over the trailing `window` samples, every `stride` samples,
    computed per seed then averaged across seeds (aligned on the right-edge sample_id)."""
    out = {}
    for strat, g in df.groupby("strategy"):
        pieces = []
        for _seed, gs in g.groupby("seed"):
            gs = gs.sort_values("sample_id")
            y = (gs["label"].values == "ai").astype(int)
            s = gs["prob_ai"].values
            sid = gs["sample_id"].values
            n = len(gs)
            idx, val = [], []
            for end in range(window, n + 1, stride):
                idx.append(sid[end - 1])
                val.append(_safe_auc(y[end - window:end], s[end - window:end]))
            pieces.append(pd.Series(val, index=idx))
        out[strat] = pd.concat(pieces, axis=1).mean(axis=1).sort_index() if pieces else pd.Series(dtype=float)
    return out


def _batch_auc(df):
    """Per strategy: AUC within each batch (per seed), averaged across seeds by batch_id."""
    out = {}
    for strat, g in df.groupby("strategy"):
        rows = []
        for (_seed, b), gb in g.groupby(["seed", "batch_id"]):
            rows.append((b, _safe_auc((gb["label"].values == "ai").astype(int), gb["prob_ai"].values)))
        pdf = pd.DataFrame(rows, columns=["batch_id", "auc"])
        out[strat] = pdf.groupby("batch_id")["auc"].mean().sort_index()
    return out


def _batch_recall(df):
    """Per strategy: AI recall (TPR @0.5) within each batch = fraction of AI items with
    pred_ai==1, per seed then averaged across seeds by batch_id."""
    out = {}
    ai = df[df["label"] == "ai"]
    for strat, g in ai.groupby("strategy"):
        per_seed_batch = g.groupby(["seed", "batch_id"])["pred_ai"].mean().reset_index()
        out[strat] = per_seed_batch.groupby("batch_id")["pred_ai"].mean().sort_index()
    return out


def _batch_meanprob_ai(df):
    """Per strategy: per-batch mean P(AI) over AI rows, avg across seeds by batch_id."""
    out = {}
    ai = df[df["label"] == "ai"]
    for strat, g in ai.groupby("strategy"):
        per = g.groupby(["seed", "batch_id"])["prob_ai"].mean().reset_index()
        out[strat] = per.groupby("batch_id")["prob_ai"].mean().sort_index()
    return out


def _batch_meanprob_human(df):
    """Per strategy: per-batch mean P(human)=1-P(AI) over human rows, avg across seeds.
    Independent of the AI mixture, so identical for the full stream and any AI-subset view."""
    out = {}
    hu = df[df["label"] == "human"].copy()
    hu["p_human"] = 1.0 - hu["prob_ai"]
    for strat, g in hu.groupby("strategy"):
        per = g.groupby(["seed", "batch_id"])["p_human"].mean().reset_index()
        out[strat] = per.groupby("batch_id")["p_human"].mean().sort_index()
    return out


def _batch_human_recall(df):
    """Per strategy: per-batch fraction of human rows with P(human)>=0.5 (i.e. prob_ai<=0.5),
    the human-side mirror of _batch_recall; avg across seeds. Human-only, so subset-independent."""
    out = {}
    hu = df[df["label"] == "human"].copy()
    hu["h_correct"] = ((1.0 - hu["prob_ai"]) >= 0.5).astype(int)
    for strat, g in hu.groupby("strategy"):
        per = g.groupby(["seed", "batch_id"])["h_correct"].mean().reset_index()
        out[strat] = per.groupby("batch_id")["h_correct"].mean().sort_index()
    return out


# ---------------- confidence-interval bands (opt-in; see show_ci below) ----------------
# Each _xxx_band() mirrors the grouping of its corresponding mean-computing function above,
# but stops one step earlier (at the per-(seed[,batch]) intermediate) and takes a quantile
# across that replicate axis instead of a mean, giving a (lower, upper) CI band per strategy.
# These are separate, additive functions -- the mean-computing functions above are never
# touched -- so existing figures (built with show_ci=False, the default) are byte-for-byte
# unaffected by this addition. With only 3 replicates (today's STREAM_SEEDS) the band is wide
# and not very meaningful; with the ~100-permutations-per-detector runs it becomes a real CI.


def _sample_band(df, col="correct", ci_level=0.95):
    alpha = (1 - ci_level) / 2
    lo, hi = {}, {}
    for strat, g in df.groupby("strategy"):
        gb = g.groupby("sample_id")[col]
        lo[strat] = gb.quantile(alpha).sort_index()
        hi[strat] = gb.quantile(1 - alpha).sort_index()
    return lo, hi


def _batch_band(df, col="correct", ci_level=0.95):
    alpha = (1 - ci_level) / 2
    lo, hi = {}, {}
    for strat, g in df.groupby("strategy"):
        per_seed_batch = g.groupby(["seed", "batch_id"])[col].mean().reset_index()
        gb = per_seed_batch.groupby("batch_id")[col]
        lo[strat] = gb.quantile(alpha).sort_index()
        hi[strat] = gb.quantile(1 - alpha).sort_index()
    return lo, hi


def _batch_balanced_band(df, col="correct", ci_level=0.95):
    alpha = (1 - ci_level) / 2
    lo, hi = {}, {}
    for strat, g in df.groupby("strategy"):
        h = g[g["label"] == "human"].groupby(["seed", "batch_id"])[col].mean()
        a = g[g["label"] == "ai"].groupby(["seed", "batch_id"])[col].mean()
        combined = pd.concat([h.rename("h"), a.rename("a")], axis=1).dropna()
        per_seed_bal = ((combined["h"] + combined["a"]) / 2.0).rename("bal").reset_index()
        gb = per_seed_bal.groupby("batch_id")["bal"]
        lo[strat] = gb.quantile(alpha).sort_index()
        hi[strat] = gb.quantile(1 - alpha).sort_index()
    return lo, hi


def _balanced_rolling_band(df, col, window, ci_level=0.95):
    alpha = (1 - ci_level) / 2
    lo, hi = {}, {}
    for strat, g in df.groupby("strategy"):
        all_sids = np.sort(g["sample_id"].unique())
        pieces = []
        for seed, gs in g.groupby("seed"):
            hu = gs[gs["label"] == "human"].groupby("sample_id")[col].mean().sort_index()
            ai = gs[gs["label"] == "ai"].groupby("sample_id")[col].mean().sort_index()
            hu_r = _rolling(hu, window).reindex(all_sids).ffill().bfill()
            ai_r = _rolling(ai, window).reindex(all_sids).ffill().bfill()
            pieces.append(((hu_r + ai_r) / 2.0).rename(seed))
        if not pieces:
            lo[strat], hi[strat] = pd.Series(dtype=float), pd.Series(dtype=float)
            continue
        wide = pd.concat(pieces, axis=1)
        lo[strat] = wide.quantile(alpha, axis=1).dropna().sort_index()
        hi[strat] = wide.quantile(1 - alpha, axis=1).dropna().sort_index()
    return lo, hi


def _cumulative_balanced_band(df, col="correct", ci_level=0.95):
    alpha = (1 - ci_level) / 2
    lo, hi = {}, {}
    for strat, g in df.groupby("strategy"):
        pieces = []
        for _seed, gs in g.groupby("seed"):
            gs = gs.sort_values("sample_id")
            is_ai = (gs["label"].values == "ai")
            val = gs[col].values.astype(float)
            sid = gs["sample_id"].values
            h_cnt = np.cumsum(~is_ai)
            a_cnt = np.cumsum(is_ai)
            h_sum = np.cumsum(np.where(~is_ai, val, 0.0))
            a_sum = np.cumsum(np.where(is_ai, val, 0.0))
            with np.errstate(invalid="ignore", divide="ignore"):
                h_acc = np.where(h_cnt > 0, h_sum / np.maximum(h_cnt, 1), np.nan)
                a_acc = np.where(a_cnt > 0, a_sum / np.maximum(a_cnt, 1), np.nan)
            pieces.append(pd.Series((h_acc + a_acc) / 2.0, index=sid))
        if not pieces:
            lo[strat], hi[strat] = pd.Series(dtype=float), pd.Series(dtype=float)
            continue
        wide = pd.concat(pieces, axis=1)
        lo[strat] = wide.quantile(alpha, axis=1).sort_index()
        hi[strat] = wide.quantile(1 - alpha, axis=1).sort_index()
    return lo, hi


def _sliding_auc_band(df, window, stride, ci_level=0.95):
    alpha = (1 - ci_level) / 2
    lo, hi = {}, {}
    for strat, g in df.groupby("strategy"):
        pieces = []
        for _seed, gs in g.groupby("seed"):
            gs = gs.sort_values("sample_id")
            y = (gs["label"].values == "ai").astype(int)
            s = gs["prob_ai"].values
            sid = gs["sample_id"].values
            n = len(gs)
            idx, val = [], []
            for end in range(window, n + 1, stride):
                idx.append(sid[end - 1])
                val.append(_safe_auc(y[end - window:end], s[end - window:end]))
            pieces.append(pd.Series(val, index=idx))
        if not pieces:
            lo[strat], hi[strat] = pd.Series(dtype=float), pd.Series(dtype=float)
            continue
        wide = pd.concat(pieces, axis=1)
        lo[strat] = wide.quantile(alpha, axis=1).sort_index()
        hi[strat] = wide.quantile(1 - alpha, axis=1).sort_index()
    return lo, hi


def _batch_auc_band(df, ci_level=0.95):
    alpha = (1 - ci_level) / 2
    lo, hi = {}, {}
    for strat, g in df.groupby("strategy"):
        rows = []
        for (_seed, b), gb in g.groupby(["seed", "batch_id"]):
            rows.append((b, _safe_auc((gb["label"].values == "ai").astype(int), gb["prob_ai"].values)))
        pdf = pd.DataFrame(rows, columns=["batch_id", "auc"])
        gbq = pdf.groupby("batch_id")["auc"]
        lo[strat] = gbq.quantile(alpha).sort_index()
        hi[strat] = gbq.quantile(1 - alpha).sort_index()
    return lo, hi


def _batch_recall_band(df, ci_level=0.95):
    alpha = (1 - ci_level) / 2
    lo, hi = {}, {}
    ai = df[df["label"] == "ai"]
    for strat, g in ai.groupby("strategy"):
        per_seed_batch = g.groupby(["seed", "batch_id"])["pred_ai"].mean().reset_index()
        gb = per_seed_batch.groupby("batch_id")["pred_ai"]
        lo[strat] = gb.quantile(alpha).sort_index()
        hi[strat] = gb.quantile(1 - alpha).sort_index()
    return lo, hi


def _batch_meanprob_ai_band(df, ci_level=0.95):
    alpha = (1 - ci_level) / 2
    lo, hi = {}, {}
    ai = df[df["label"] == "ai"]
    for strat, g in ai.groupby("strategy"):
        per = g.groupby(["seed", "batch_id"])["prob_ai"].mean().reset_index()
        gb = per.groupby("batch_id")["prob_ai"]
        lo[strat] = gb.quantile(alpha).sort_index()
        hi[strat] = gb.quantile(1 - alpha).sort_index()
    return lo, hi


def _batch_meanprob_human_band(df, ci_level=0.95):
    alpha = (1 - ci_level) / 2
    lo, hi = {}, {}
    hu = df[df["label"] == "human"].copy()
    hu["p_human"] = 1.0 - hu["prob_ai"]
    for strat, g in hu.groupby("strategy"):
        per = g.groupby(["seed", "batch_id"])["p_human"].mean().reset_index()
        gb = per.groupby("batch_id")["p_human"]
        lo[strat] = gb.quantile(alpha).sort_index()
        hi[strat] = gb.quantile(1 - alpha).sort_index()
    return lo, hi


def _batch_human_recall_band(df, ci_level=0.95):
    alpha = (1 - ci_level) / 2
    lo, hi = {}, {}
    hu = df[df["label"] == "human"].copy()
    hu["h_correct"] = ((1.0 - hu["prob_ai"]) >= 0.5).astype(int)
    for strat, g in hu.groupby("strategy"):
        per = g.groupby(["seed", "batch_id"])["h_correct"].mean().reset_index()
        gb = per.groupby("batch_id")["h_correct"]
        lo[strat] = gb.quantile(alpha).sort_index()
        hi[strat] = gb.quantile(1 - alpha).sort_index()
    return lo, hi


def _batch_subset_auc_band(df, source, ci_level=0.95):
    alpha = (1 - ci_level) / 2
    sub = df[(df["label"] == "human") | ((df["label"] == "ai") & (df["ai_source"] == source))]
    lo, hi = {}, {}
    for strat, g in sub.groupby("strategy"):
        rows = []
        for (_seed, b), gb in g.groupby(["seed", "batch_id"]):
            rows.append((b, _safe_auc((gb["label"].values == "ai").astype(int), gb["prob_ai"].values)))
        pdf = pd.DataFrame(rows, columns=["batch_id", "auc"])
        gbq = pdf.groupby("batch_id")["auc"]
        lo[strat] = gbq.quantile(alpha).sort_index()
        hi[strat] = gbq.quantile(1 - alpha).sort_index()
    return lo, hi


def _batch_subset_recall_band(df, source, ci_level=0.95):
    alpha = (1 - ci_level) / 2
    sub = df[(df["label"] == "ai") & (df["ai_source"] == source)]
    lo, hi = {}, {}
    for strat, g in sub.groupby("strategy"):
        per = g.groupby(["seed", "batch_id"])["pred_ai"].mean().reset_index()
        gb = per.groupby("batch_id")["pred_ai"]
        lo[strat] = gb.quantile(alpha).sort_index()
        hi[strat] = gb.quantile(1 - alpha).sort_index()
    return lo, hi


def _draw_ci_band(lo, hi, color, x_scale=1):
    """Darker-than-raw semi-transparent CI ribbon, overlaid on the current axes. `lo`/`hi` are
    usually already one-value-per-x (from a groupby-quantile), but a couple of the *_band()
    producers build theirs via pd.concat(per_seed_pieces) before quantiling, which can carry a
    duplicate x index through if the source samples CSV itself has duplicate (seed, x) rows
    (has happened on real data, e.g. from a rerun writing into an existing merged CSV) --
    .reindex() requires a unique index, so collapse duplicates first rather than crash."""
    if lo.index.has_duplicates:
        lo = lo.groupby(level=0).mean()
    if hi.index.has_duplicates:
        hi = hi.groupby(level=0).mean()
    idx = lo.index.intersection(hi.index)
    if len(idx) == 0:
        return
    lo_a = lo.reindex(idx).sort_index()
    hi_a = hi.reindex(idx).sort_index()
    plt.fill_between(_xvals(lo_a.index, x_scale), lo_a.values, hi_a.values,
                      color=color, alpha=CI_ALPHA, linewidth=0, zorder=1)



# ---------------- run-mean curves + standard-error confidence intervals ----------------
# The permutation plots have multiple independent runs per strategy: detector_seed x
# perm_seed. Curves below first compute the requested metric within each run, then plot the
# mean across runs. CI ribbons are mean +/- tcrit * standard error at each x location.

def _run_key_columns(df):
    cols = []
    if "detector_seed" in df.columns:
        cols.append("detector_seed")
    elif "seed" in df.columns:
        cols.append("seed")
    if "perm_seed" in df.columns and not df["perm_seed"].isna().all():
        cols.append("perm_seed")
    return cols


def _with_run_id(df):
    out = df.copy()
    cols = _run_key_columns(out)
    if cols:
        out["_run_id"] = out[cols].astype("string").fillna("NA").agg("|".join, axis=1)
    else:
        out["_run_id"] = "run0"
    return out


def _ci_critical(n, ci_level):
    if n <= 1:
        return 0.0
    q = 0.5 + ci_level / 2.0
    if _student_t is not None:
        return float(_student_t.ppf(q, n - 1))
    return NormalDist().inv_cdf(q)


def _mean_ci_from_wide(wide, ci_level):
    if wide.empty:
        empty = pd.Series(dtype=float)
        return empty, empty, empty
    wide = wide.sort_index()
    # Keep only x positions where every run contributes. This avoids end-of-stream
    # artifacts when one detector seed has a few extra test-time batches/samples.
    expected_n = wide.shape[1]
    wide = wide.loc[wide.count(axis=1).eq(expected_n)]
    if wide.empty:
        empty = pd.Series(dtype=float)
        return empty, empty, empty
    mean = wide.mean(axis=1, skipna=True).sort_index()
    n = wide.count(axis=1).reindex(mean.index)
    sd = wide.std(axis=1, ddof=1).reindex(mean.index)
    sem = sd / np.sqrt(n.where(n > 0, np.nan))
    crit = pd.Series([_ci_critical(int(v), ci_level) for v in n.fillna(0)], index=mean.index)
    margin = (sem * crit).fillna(0.0)
    return mean, mean - margin, mean + margin


def _mean_ci_from_rows(rows, x_col, value_col, ci_level):
    if rows.empty:
        empty = pd.Series(dtype=float)
        return empty, empty, empty
    wide = rows.pivot_table(index=x_col, columns="_run_id", values=value_col, aggfunc="mean")
    return _mean_ci_from_wide(wide, ci_level)


def _mean_ci_by_strategy(rows, x_col, value_col, ci_level):
    means, lows, highs = {}, {}, {}
    for strat, g in rows.groupby("strategy"):
        means[strat], lows[strat], highs[strat] = _mean_ci_from_rows(g, x_col, value_col, ci_level)
    return means, lows, highs


def _run_metric_rows(df, x_col, value_col):
    d = _with_run_id(df)
    return d.groupby(["strategy", "_run_id", x_col], dropna=False)[value_col].mean().reset_index()


def _curve_mean(rows, x_col, value_col):
    return _mean_ci_by_strategy(rows, x_col, value_col, 0.95)[0]


def _sample_curves(df, col="correct"):
    return _curve_mean(_run_metric_rows(df, "sample_id", col), "sample_id", col)


def _sample_band(df, col="correct", ci_level=0.95):
    _mean, lo, hi = _mean_ci_by_strategy(_run_metric_rows(df, "sample_id", col), "sample_id", col, ci_level)
    return lo, hi


def _batch_curves(df, col="correct"):
    return _curve_mean(_run_metric_rows(df, "batch_id", col), "batch_id", col)


def _batch_band(df, col="correct", ci_level=0.95):
    _mean, lo, hi = _mean_ci_by_strategy(_run_metric_rows(df, "batch_id", col), "batch_id", col, ci_level)
    return lo, hi


def _batch_balanced_rows(df, col="correct"):
    d = _with_run_id(df)
    group_cols = ["strategy", "_run_id", "batch_id"]
    h = d[d["label"] == "human"].groupby(group_cols)[col].mean()
    a = d[d["label"] == "ai"].groupby(group_cols)[col].mean()
    combined = pd.concat([h.rename("h"), a.rename("a")], axis=1).dropna()
    if combined.empty:
        return pd.DataFrame(columns=group_cols + ["balanced"])
    combined["balanced"] = (combined["h"] + combined["a"]) / 2.0
    return combined.reset_index()[group_cols + ["balanced"]]


def _batch_balanced_accuracy(df, col="correct"):
    return _curve_mean(_batch_balanced_rows(df, col), "batch_id", "balanced")


def _batch_balanced_band(df, col="correct", ci_level=0.95):
    _mean, lo, hi = _mean_ci_by_strategy(_batch_balanced_rows(df, col), "batch_id", "balanced", ci_level)
    return lo, hi


def _balanced_rolling(df, col, window):
    # Kept for compatibility with older callers; no rolling is used in the new plots.
    return _sample_curves(df, col)


def _balanced_rolling_band(df, col, window, ci_level=0.95):
    return _sample_band(df, col, ci_level)


def _cumulative_balanced_rows(df, col="correct"):
    d = _with_run_id(df)
    rows = []
    for (strat, run_id), gs in d.groupby(["strategy", "_run_id"]):
        gs = gs.sort_values("sample_id")
        is_ai = (gs["label"].values == "ai")
        val = gs[col].values.astype(float)
        sid = gs["sample_id"].values
        h_cnt = np.cumsum(~is_ai)
        a_cnt = np.cumsum(is_ai)
        h_sum = np.cumsum(np.where(~is_ai, val, 0.0))
        a_sum = np.cumsum(np.where(is_ai, val, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            h_acc = np.where(h_cnt > 0, h_sum / np.maximum(h_cnt, 1), np.nan)
            a_acc = np.where(a_cnt > 0, a_sum / np.maximum(a_cnt, 1), np.nan)
        rows.append(pd.DataFrame({
            "strategy": strat,
            "_run_id": run_id,
            "sample_id": sid,
            "balanced": (h_acc + a_acc) / 2.0,
        }))
    if not rows:
        return pd.DataFrame(columns=["strategy", "_run_id", "sample_id", "balanced"])
    return pd.concat(rows, ignore_index=True).dropna(subset=["balanced"])


def _cumulative_balanced_accuracy(df, col="correct"):
    return _curve_mean(_cumulative_balanced_rows(df, col), "sample_id", "balanced")


def _cumulative_balanced_band(df, col="correct", ci_level=0.95):
    _mean, lo, hi = _mean_ci_by_strategy(_cumulative_balanced_rows(df, col), "sample_id", "balanced", ci_level)
    return lo, hi


def _sliding_auc_rows(df, window, stride):
    d = _with_run_id(df)
    rows = []
    for (strat, run_id), gs in d.groupby(["strategy", "_run_id"]):
        gs = gs.sort_values("sample_id")
        y = (gs["label"].values == "ai").astype(int)
        s = gs["prob_ai"].values
        sid = gs["sample_id"].values
        for end in range(window, len(gs) + 1, stride):
            rows.append((strat, run_id, sid[end - 1], _safe_auc(y[end - window:end], s[end - window:end])))
    return pd.DataFrame(rows, columns=["strategy", "_run_id", "sample_id", "auc"])


def _sliding_auc(df, window, stride):
    return _curve_mean(_sliding_auc_rows(df, window, stride), "sample_id", "auc")


def _sliding_auc_band(df, window, stride, ci_level=0.95):
    _mean, lo, hi = _mean_ci_by_strategy(_sliding_auc_rows(df, window, stride), "sample_id", "auc", ci_level)
    return lo, hi


def _batch_auc_rows(df):
    d = _with_run_id(df)
    rows = []
    for (strat, run_id, b), gb in d.groupby(["strategy", "_run_id", "batch_id"]):
        rows.append((strat, run_id, b, _safe_auc((gb["label"].values == "ai").astype(int), gb["prob_ai"].values)))
    return pd.DataFrame(rows, columns=["strategy", "_run_id", "batch_id", "auc"])


def _batch_auc(df):
    return _curve_mean(_batch_auc_rows(df), "batch_id", "auc")


def _batch_auc_band(df, ci_level=0.95):
    _mean, lo, hi = _mean_ci_by_strategy(_batch_auc_rows(df), "batch_id", "auc", ci_level)
    return lo, hi


def _batch_recall(df):
    rows = _run_metric_rows(df[df["label"] == "ai"], "batch_id", "pred_ai")
    return _curve_mean(rows, "batch_id", "pred_ai")


def _batch_recall_band(df, ci_level=0.95):
    rows = _run_metric_rows(df[df["label"] == "ai"], "batch_id", "pred_ai")
    _mean, lo, hi = _mean_ci_by_strategy(rows, "batch_id", "pred_ai", ci_level)
    return lo, hi


def _batch_meanprob_ai(df):
    rows = _run_metric_rows(df[df["label"] == "ai"], "batch_id", "prob_ai")
    return _curve_mean(rows, "batch_id", "prob_ai")


def _batch_meanprob_ai_band(df, ci_level=0.95):
    rows = _run_metric_rows(df[df["label"] == "ai"], "batch_id", "prob_ai")
    _mean, lo, hi = _mean_ci_by_strategy(rows, "batch_id", "prob_ai", ci_level)
    return lo, hi


def _batch_meanprob_human(df):
    hu = df[df["label"] == "human"].copy()
    hu["p_human"] = 1.0 - hu["prob_ai"]
    rows = _run_metric_rows(hu, "batch_id", "p_human")
    return _curve_mean(rows, "batch_id", "p_human")


def _batch_meanprob_human_band(df, ci_level=0.95):
    hu = df[df["label"] == "human"].copy()
    hu["p_human"] = 1.0 - hu["prob_ai"]
    rows = _run_metric_rows(hu, "batch_id", "p_human")
    _mean, lo, hi = _mean_ci_by_strategy(rows, "batch_id", "p_human", ci_level)
    return lo, hi


def _batch_human_recall(df):
    hu = df[df["label"] == "human"].copy()
    hu["h_correct"] = ((1.0 - hu["prob_ai"]) >= 0.5).astype(int)
    rows = _run_metric_rows(hu, "batch_id", "h_correct")
    return _curve_mean(rows, "batch_id", "h_correct")


def _batch_human_recall_band(df, ci_level=0.95):
    hu = df[df["label"] == "human"].copy()
    hu["h_correct"] = ((1.0 - hu["prob_ai"]) >= 0.5).astype(int)
    rows = _run_metric_rows(hu, "batch_id", "h_correct")
    _mean, lo, hi = _mean_ci_by_strategy(rows, "batch_id", "h_correct", ci_level)
    return lo, hi

def make_curves(samples_csv, outdir, window=51, title_suffix="",
                auc_window=300, auc_stride=None, batch_size=None, mark_shift=False,
                show_ci=False, ci_level=0.95, g100_adv_axis=False):
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(samples_csv)
    strategies = _present(df["strategy"].unique().tolist())
    if auc_stride is None:
        auc_stride = max(1, auc_window // 10)
    if g100_adv_axis:
        # Exactly half of every batch is AI, and at g100 100% of that AI half is adversarial
        # (rewrite_Z from the first batch) -- so "total adversarial text seen" is just "total
        # test-time data seen" / 2, at both sample and batch granularity. Sample-level: samples
        # strictly alternate human,AI,human,AI,... regardless of batch size, so sample_id/2 is
        # exact. Batch-level: each batch contributes batch_size/2 new (all-adversarial) AI items.
        assert batch_size is not None, (
            "g100_adv_axis=True needs batch_size to convert the batch axis into a data-volume count")
        batch_x_scale = batch_size / 2.0
        batch_xlabel = "Total # Adversarial Text Seen"
        sample_x_scale = 0.5
        sample_xlabel = "Total # Adversarial Text Seen"
    else:
        batch_x_scale = batch_size if batch_size is not None else 1
        batch_xlabel = "Total # Test-Time Data Seen" if batch_size is not None else "Test Batch #"
        sample_x_scale = 1
        sample_xlabel = "Test Sample #"
    n_batches = int(df["batch_id"].max()) + 1
    shift_marker_x = (n_batches * batch_x_scale / 2.0) if mark_shift and batch_size is not None else None
    sample_shift_marker_x = (n_batches * batch_x_scale / 2.0) if mark_shift else None

    sample_c = _sample_curves(df)
    bal_sample_c = sample_c
    cum_bal_sample_c = _cumulative_balanced_accuracy(df, "correct")
    batch_bal_c = _batch_balanced_accuracy(df, "correct")
    if show_ci:
        bal_sample_lo, bal_sample_hi = _sample_band(df, "correct", ci_level)
        cum_bal_lo, cum_bal_hi = _cumulative_balanced_band(df, "correct", ci_level)
        batch_bal_lo, batch_bal_hi = _batch_balanced_band(df, "correct", ci_level)

    def color(s):
        return STRATEGY_COLOR.get(s, None)

    # ---- 1. sample-level mean across runs (overlay). ----
    plt.figure(figsize=(11, 7))
    for s in strategies:
        bal = bal_sample_c[s]
        if show_ci:
            _draw_ci_band(bal_sample_lo[s], bal_sample_hi[s], color(s), x_scale=sample_x_scale)
        plt.plot(_xvals(bal.index, sample_x_scale), bal.values, color=color(s), linewidth=MEAN_LINEWIDTH_WIDE, label=_disp(s))
    _maybe_shift_marker(sample_shift_marker_x)
    plt.xlabel(sample_xlabel)
    plt.ylabel("Balanced Accuracy")
    plt.ylim(0, 1)
    _legend()
    plt.grid(False)
    plt.tight_layout()
    _savefig(outdir, "ttt_curve_sample")
    plt.close()

    # ---- 2. sample-level cumulative BALANCED accuracy (overlay) ----
    plt.figure(figsize=(11, 7))
    for s in strategies:
        cum = cum_bal_sample_c[s]
        if show_ci:
            _draw_ci_band(cum_bal_lo[s], cum_bal_hi[s], color(s), x_scale=sample_x_scale)
        plt.plot(_xvals(cum.index, sample_x_scale), cum.values, color=color(s), linewidth=MEAN_LINEWIDTH_WIDE, label=_disp(s))
    _maybe_shift_marker(sample_shift_marker_x)
    plt.xlabel(sample_xlabel)
    plt.ylabel("Balanced Accuracy (cumulative)")
    plt.ylim(0, 1)
    _legend()
    plt.grid(False)
    plt.tight_layout()
    _savefig(outdir, "ttt_curve_sample_cumulative")
    plt.close()

    # ---- 3. batch-level BALANCED accuracy (overlay, mean across runs [+ CI]) ----
    plt.figure(figsize=(11, 7))
    for s in strategies:
        ser = batch_bal_c[s]
        if show_ci:
            _draw_ci_band(batch_bal_lo[s], batch_bal_hi[s], color(s), x_scale=batch_x_scale)
        plt.plot(_xvals(ser.index, batch_x_scale), ser.values, color=color(s),
                 linewidth=MEAN_LINEWIDTH, label=_disp(s))
    _maybe_shift_marker(shift_marker_x)
    plt.xlabel(batch_xlabel)
    plt.ylabel("Balanced Accuracy")
    plt.ylim(0, 1)
    _legend()
    plt.grid(False)
    plt.tight_layout()
    _savefig(outdir, "ttt_curve_batch")
    plt.close()

    # ---- 3b. sliding-window AUC vs sample number ----
    auc_sample = _sliding_auc(df, window=auc_window, stride=auc_stride)
    if show_ci:
        auc_sample_lo, auc_sample_hi = _sliding_auc_band(df, window=auc_window, stride=auc_stride, ci_level=ci_level)
    plt.figure(figsize=(11, 7))
    for s in strategies:
        ser = auc_sample[s]
        if show_ci:
            _draw_ci_band(auc_sample_lo[s], auc_sample_hi[s], color(s), x_scale=sample_x_scale)
        plt.plot(_xvals(ser.index, sample_x_scale), ser.values, color=color(s), linewidth=MEAN_LINEWIDTH, label=_disp(s))
    plt.axhline(0.5, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
    _maybe_shift_marker(sample_shift_marker_x)
    plt.xlabel(sample_xlabel)
    plt.ylabel("AUC")
    plt.ylim(0, 1)
    _legend()
    plt.grid(False)
    plt.tight_layout()
    _savefig(outdir, "ttt_curve_sample_auc")
    plt.close()

    # ---- 3c. per-batch AUC vs batch number (mean across runs [+ CI]) ----
    auc_batch = _batch_auc(df)
    if show_ci:
        auc_batch_lo, auc_batch_hi = _batch_auc_band(df, ci_level)
    plt.figure(figsize=(11, 7))
    for s in strategies:
        ser = auc_batch[s]
        if show_ci:
            _draw_ci_band(auc_batch_lo[s], auc_batch_hi[s], color(s), x_scale=batch_x_scale)
        plt.plot(_xvals(ser.index, batch_x_scale), ser.values, color=color(s),
                 linewidth=MEAN_LINEWIDTH, label=_disp(s))
    plt.axhline(0.5, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
    _maybe_shift_marker(shift_marker_x)
    plt.xlabel(batch_xlabel)
    plt.ylabel("AUC")
    plt.ylim(0, 1)
    _legend()
    plt.grid(False)
    plt.tight_layout()
    _savefig(outdir, "ttt_curve_batch_auc")
    plt.close()

    # ---- 3d. per-batch AI recall (TPR @0.5) vs batch number (mean across runs [+ CI]) ----
    recall_batch = _batch_recall(df)
    if show_ci:
        recall_batch_lo, recall_batch_hi = _batch_recall_band(df, ci_level)
    plt.figure(figsize=(11, 7))
    for s in strategies:
        ser = recall_batch[s]
        if show_ci:
            _draw_ci_band(recall_batch_lo[s], recall_batch_hi[s], color(s), x_scale=batch_x_scale)
        plt.plot(_xvals(ser.index, batch_x_scale), ser.values, color=color(s),
                 linewidth=MEAN_LINEWIDTH, label=_disp(s))
    _maybe_shift_marker(shift_marker_x)
    plt.xlabel(batch_xlabel)
    plt.ylabel("AI Recall")
    plt.ylim(0, 1)
    _legend()
    plt.grid(False)
    plt.tight_layout()
    _savefig(outdir, "ttt_curve_batch_recall")
    plt.close()

    # ---- 3e/3f/3g. per-batch mean P(AI|AI), mean P(human|human), human recall ----
    for curvef, bandf, ylab, fname in [
        (_batch_meanprob_ai,     _batch_meanprob_ai_band,     "P(AI | AI)",       "ttt_curve_batch_pai_ai"),
        (_batch_meanprob_human,  _batch_meanprob_human_band,  "P(human | human)", "ttt_curve_batch_phuman_human"),
        (_batch_human_recall,    _batch_human_recall_band,    "Human Recall",     "ttt_curve_batch_human_recall"),
    ]:
        curves = curvef(df)
        band_lo, band_hi = bandf(df, ci_level) if show_ci else (None, None)
        plt.figure(figsize=(11, 7))
        for s in strategies:
            ser = curves.get(s)
            if ser is None or ser.empty:
                continue
            if show_ci and s in band_lo:
                _draw_ci_band(band_lo[s], band_hi[s], color(s), x_scale=batch_x_scale)
            plt.plot(_xvals(ser.index, batch_x_scale), ser.values, color=color(s),
                     linewidth=MEAN_LINEWIDTH, label=_disp(s))
        _maybe_shift_marker(shift_marker_x)
        plt.xlabel(batch_xlabel)
        plt.ylabel(ylab)
        plt.ylim(0, 1)
        _legend()
        plt.grid(False)
        plt.tight_layout()
        _savefig(outdir, fname)
        plt.close()

    # ---- 4. per-strategy detail (mean across runs + BALANCED cumulative [+ CI]) ----
    for s in strategies:
        plt.figure(figsize=(11, 7))
        if show_ci:
            _draw_ci_band(bal_sample_lo[s], bal_sample_hi[s], color(s), x_scale=sample_x_scale)
        plt.plot(_xvals(bal_sample_c[s].index, sample_x_scale), bal_sample_c[s].values, color=color(s),
                 linewidth=MEAN_LINEWIDTH_WIDE, label="mean over runs")
        plt.plot(_xvals(cum_bal_sample_c[s].index, sample_x_scale), cum_bal_sample_c[s].values, color="black",
                 linewidth=3.0, linestyle="--", label="balanced cumulative")
        _maybe_shift_marker(sample_shift_marker_x)
        plt.xlabel(sample_xlabel)
        plt.ylabel("Balanced Accuracy")
        plt.ylim(0, 1)
        _legend(title=None)
        plt.grid(False)
        plt.tight_layout()
        _savefig(outdir, f"ttt_curve_{s}_sample")
        plt.close()

    # ---- 5. P-set-calibrated BALANCED accuracy (threshold from known-human text, not 0.5) ----
    if "correct_cal" in df.columns:
        cal_sample_band = None
        cal_batch_band = None
        if show_ci:
            cal_sample_lo, cal_sample_hi = _sample_band(df, "correct_cal", ci_level)
            cal_sample_band = {s: (cal_sample_lo[s], cal_sample_hi[s]) for s in strategies if s in cal_sample_lo}
            cal_batch_lo, cal_batch_hi = _batch_balanced_band(df, "correct_cal", ci_level)
            cal_batch_band = {s: (cal_batch_lo[s], cal_batch_hi[s]) for s in strategies if s in cal_batch_lo}
        _overlay_accuracy(
            _sample_curves(df, "correct_cal"), strategies, color,
            outdir, "ttt_curve_sample_acc_cal",
            sample_xlabel, "Balanced Accuracy (calibrated)", "", window,
            bold_curves=_sample_curves(df, "correct_cal"),
            marker_x=sample_shift_marker_x, x_scale=sample_x_scale, band=cal_sample_band)
        _overlay_accuracy(
            _batch_balanced_accuracy(df, "correct_cal"), strategies, color,
            outdir, "ttt_curve_batch_acc_cal",
            batch_xlabel, "Balanced Accuracy (calibrated)", "", max(5, window // 3),
            x_scale=batch_x_scale, marker_x=shift_marker_x, band=cal_batch_band)

    print(f"wrote curves to {outdir} for strategies: {strategies}")


def _batch_fracz(df):
    """Fraction of a batch's AI items that are rewrite_Z, avg across seeds by batch_id."""
    ai = df[df["label"] == "ai"].copy()
    ai["isz"] = (ai["ai_source"] == "Z").astype(int)
    per = ai.groupby(["seed", "batch_id"])["isz"].mean().reset_index()
    return per.groupby("batch_id")["isz"].mean().sort_index()


def _batch_subset_auc(df, source):
    """Per-batch AUC on {human vs AI-of-`source`} only, avg across seeds. Isolates the
    model's competence on one AI source (e.g. Z) as it ramps in, free of the changing
    mixture difficulty."""
    sub = df[(df["label"] == "human") | ((df["label"] == "ai") & (df["ai_source"] == source))]
    out = {}
    for strat, g in sub.groupby("strategy"):
        rows = []
        for (_seed, b), gb in g.groupby(["seed", "batch_id"]):
            rows.append((b, _safe_auc((gb["label"].values == "ai").astype(int), gb["prob_ai"].values)))
        out[strat] = pd.DataFrame(rows, columns=["batch_id", "auc"]).groupby("batch_id")["auc"].mean().sort_index()
    return out


def _batch_subset_recall(df, source):
    """Per-batch recall (TPR@0.5) on AI-of-`source` only, avg across seeds."""
    sub = df[(df["label"] == "ai") & (df["ai_source"] == source)]
    out = {}
    for strat, g in sub.groupby("strategy"):
        per = g.groupby(["seed", "batch_id"])["pred_ai"].mean().reset_index()
        out[strat] = per.groupby("batch_id")["pred_ai"].mean().sort_index()
    return out



# Run-mean versions of the ramp helpers. These override the earlier historical helpers so
# ramp plots use the same mean +/- SE CI semantics as the main curves.

def _batch_fracz(df):
    ai = df[df["label"] == "ai"].copy()
    ai["isz"] = (ai["ai_source"] == "Z").astype(int)
    rows = _run_metric_rows(ai, "batch_id", "isz")
    return _curve_mean(rows, "batch_id", "isz").get(next(iter(rows["strategy"].unique()), None), pd.Series(dtype=float)) if not rows.empty else pd.Series(dtype=float)


def _batch_subset_auc_rows(df, source):
    sub = df[(df["label"] == "human") | ((df["label"] == "ai") & (df["ai_source"] == source))]
    d = _with_run_id(sub)
    rows = []
    for (strat, run_id, b), gb in d.groupby(["strategy", "_run_id", "batch_id"]):
        rows.append((strat, run_id, b, _safe_auc((gb["label"].values == "ai").astype(int), gb["prob_ai"].values)))
    return pd.DataFrame(rows, columns=["strategy", "_run_id", "batch_id", "auc"])


def _batch_subset_auc(df, source):
    return _curve_mean(_batch_subset_auc_rows(df, source), "batch_id", "auc")


def _batch_subset_recall(df, source):
    sub = df[(df["label"] == "ai") & (df["ai_source"] == source)]
    rows = _run_metric_rows(sub, "batch_id", "pred_ai")
    return _curve_mean(rows, "batch_id", "pred_ai")


def _batch_subset_auc_band(df, source, ci_level=0.95):
    _mean, lo, hi = _mean_ci_by_strategy(_batch_subset_auc_rows(df, source), "batch_id", "auc", ci_level)
    return lo, hi


def _batch_subset_recall_band(df, source, ci_level=0.95):
    sub = df[(df["label"] == "ai") & (df["ai_source"] == source)]
    rows = _run_metric_rows(sub, "batch_id", "pred_ai")
    _mean, lo, hi = _mean_ci_by_strategy(rows, "batch_id", "pred_ai", ci_level)
    return lo, hi

def make_ramp_plots(samples_csv, outdir, title_suffix="", batch_size=None, mark_shift=False,
                    show_ci=False, ci_level=0.95, g100_adv_axis=False):
    """Gradual-shift diagnostics (only when ai_source is present): AUC and recall on the
    Z-subset over batches, with the %Z schedule overlaid. The Z-subset curves isolate
    'is the model getting better at rewrite_Z' from 'the stream is getting harder'."""
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(samples_csv)
    if "ai_source" not in df.columns or (df["ai_source"] == "Z").sum() == 0:
        return  # not a gradual run, or no Z present (growth=0)
    strategies = _present(df["strategy"].unique().tolist())
    fracz = _batch_fracz(df)
    if g100_adv_axis:
        assert batch_size is not None, (
            "g100_adv_axis=True needs batch_size to convert the batch axis into a data-volume count")
        batch_x_scale = batch_size / 2.0
        batch_xlabel = "Total # Adversarial Text Seen"
    else:
        batch_x_scale = batch_size if batch_size is not None else 1
        batch_xlabel = "Total # Test-Time Data Seen" if batch_size is not None else "Test Batch #"
    n_batches = int(df["batch_id"].max()) + 1
    shift_marker_x = (n_batches * batch_x_scale / 2.0) if mark_shift and batch_size is not None else None

    for metric, fn, bandf, ylab, fname in [
        ("auc", _batch_subset_auc, _batch_subset_auc_band, "AUC on {human vs Z-AI}", "ttt_curve_zsubset_auc"),
        ("recall", _batch_subset_recall, _batch_subset_recall_band, "Z-AI recall", "ttt_curve_zsubset_recall"),
    ]:
        curves = fn(df, "Z")
        band_lo, band_hi = bandf(df, "Z", ci_level) if show_ci else (None, None)
        plt.figure(figsize=(11, 7))
        for s in strategies:
            ser = curves.get(s)
            if ser is None or ser.empty:
                continue
            if show_ci and s in band_lo:
                _draw_ci_band(band_lo[s], band_hi[s], STRATEGY_COLOR.get(s), x_scale=batch_x_scale)
            plt.plot(_xvals(ser.index, batch_x_scale), ser.values, color=STRATEGY_COLOR.get(s), linewidth=MEAN_LINEWIDTH_WIDE, label=_disp(s))
        plt.plot(_xvals(fracz.index, batch_x_scale), fracz.values, color="black", linestyle=":", linewidth=1.0, label="%Z in batch")
        plt.axhline(0.5, color="gray", linewidth=0.6, linestyle=":")
        _maybe_shift_marker(shift_marker_x)
        plt.xlabel(batch_xlabel)
        plt.ylabel(ylab)
        plt.ylim(0, 1)
        _legend()
        plt.grid(False)
        plt.tight_layout()
        _savefig(outdir, fname)
        plt.close()
    print(f"wrote ramp Z-subset plots -> {outdir}")


def make_eda_pred_hist(samples_csv, outdir, modes=("none", "online"), title_suffix=""):
    """EDA: per mode, one figure with two panels -- FIRST batch (left) and LAST batch
    (right) of the test stream. In each panel, two overlaid histograms of P(AI):
    human writing (grey) vs AI writing (blue). One figure per mode. Log-x since
    predictions pile up near 0. Comparing left->right panel shows how the human/AI
    separation evolves as adaptation proceeds over the stream."""
    os.makedirs(outdir, exist_ok=True)
    df = pd.read_csv(samples_csv)
    bins = np.logspace(-5, 0, 41)
    for mode in modes:
        if mode in EXCLUDE or mode not in df["strategy"].unique():
            continue
        g = df[df["strategy"] == mode]
        bmin, bmax = int(g["batch_id"].min()), int(g["batch_id"].max())
        fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharex=True, sharey=True)
        for ax, bid, name in [(axes[0], bmin, f"first batch (id {bmin})"),
                              (axes[1], bmax, f"last batch (id {bmax})")]:
            b = g[g["batch_id"] == bid]
            hp = np.clip(b.loc[b["label"] == "human", "prob_ai"].values, 1e-5, 1)
            ap = np.clip(b.loc[b["label"] == "ai", "prob_ai"].values, 1e-5, 1)
            ax.hist(hp, bins=bins, alpha=0.55, color="#7f7f7f", label="human writing")
            ax.hist(ap, bins=bins, alpha=0.55, color="#1f77b4", label="AI writing")
            ax.axvline(0.5, color="red", linestyle=":", linewidth=1, label="0.5 threshold")
            ax.set_xscale("log")
            ax.set_xlabel("P(AI)")
            # Panel identifier (first vs last batch) kept as an in-axes annotation, not a title.
            ax.text(0.03, 0.97, name, transform=ax.transAxes, ha="left", va="top", fontsize=20)
            ax.legend(fontsize=18)
        axes[0].set_ylabel("Count")
        plt.tight_layout()
        _savefig(outdir, f"eda_pred_hist_{mode}")
        plt.close()
        print(f"wrote {outdir}/eda_pred_hist_{mode}.png (+.pdf)")


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else "logging_accuracy_xz_TTT_rewrite_Z_samples.csv"
    out = sys.argv[2] if len(sys.argv) > 2 else "figs/ttt"
    make_curves(csv, out)
