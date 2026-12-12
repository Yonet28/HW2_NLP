"""Produce every table and figure of the paper from the JSONL results.

    python -m patchbench.analyze --results results/ --out results/analysis/

Outputs: tables as CSV and LaTeX, figures as PDF and PNG, random failure examples (Markdown),
and summary.json with the hypothesis verdicts.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from .experiments import EDGE, MIDDLE

B = 2000
MARGIN = 5.0          # equivalence margin for H3, in accuracy points
EN_COLOR, FR_COLOR = "#2a78d6", "#eb6834"
INK, MUTED = "#0b0b0b", "#52514e"


def load(results_dir):
    rows = []
    for p in sorted(glob.glob(os.path.join(results_dir, "*.jsonl"))):
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    df = pd.DataFrame(rows)
    df["model_short"] = df["model"].str.split("/").str[-1]
    for c in ("correct", "trap", "trap_previous", "marker_found", "parsed"):
        df[c] = df[c].astype(float)
    return df


# --------------------------------------------------------------------------- statistics

def boot_ci(stat, units, rng, b=B):
    """Percentile CI of stat(resampled units). units: array of unit ids."""
    vals = []
    for _ in range(b):
        vals.append(stat(rng.choice(units, len(units), replace=True)))
    vals = np.array([v for v in vals if v is not None and not np.isnan(v)])
    return np.percentile(vals, [2.5, 97.5]) if len(vals) else (np.nan, np.nan)


def paired_gap(df, a, b_, key="cond", rng=None):
    """Mean of correct[a] - correct[b] over shared pair_ids, in points, with bootstrap CI."""
    p = df[df[key].isin([a, b_])].pivot_table(index="pair_id", columns=key, values="correct")
    if a not in p.columns or b_ not in p.columns:
        return np.nan, np.nan, np.nan, 0
    p = p.dropna()
    if p.empty:
        return np.nan, np.nan, np.nan, 0
    d = (p[a] - p[b_]).values * 100
    lo, hi = boot_ci(lambda s: d[s].mean(), np.arange(len(d)), rng)
    return d.mean(), lo, hi, len(d)


def acc_ci(x, rng):
    x = np.asarray(x) * 100
    lo, hi = boot_ci(lambda s: x[s].mean(), np.arange(len(x)), rng)
    return x.mean(), lo, hi


def fmt(m, lo, hi):
    return f"{m:.1f} [{lo:.1f}, {hi:.1f}]" if not np.isnan(m) else "n/a"


# --------------------------------------------------------------------------- analyses

def table_main(df, rng):
    """Accuracy by model, language and number of distractors (native template), with the paired gap."""
    out = []
    m = df[(df.exp == "main") & (df.template == "native")]
    for (model, d), g in m.groupby(["model_short", "d"]):
        row = {"model": model, "d": d}
        for lang in ("en", "fr"):
            row[f"acc_{lang}"] = fmt(*acc_ci(g[g.ctx_lang == lang].correct, rng))
        gap = paired_gap(g, "en", "fr", key="ctx_lang", rng=rng)
        row["gap_en_minus_fr"] = fmt(*gap[:3]); row["n_pairs"] = gap[3]
        row["_gap"] = gap
        out.append(row)
    return out


def h2_interaction(df, rng):
    """Middle drop per language and interaction I = M_fr - M_en (native template), plus a logistic GEE
    with exchangeable correlation within items: correct ~ lang * zone + C(d)."""
    res = {}
    m = df[(df.exp == "main") & (df.template == "native") & df.pos.isin(EDGE | MIDDLE)].copy()
    m["zone"] = np.where(m.pos.isin(MIDDLE), "middle", "edge")
    for model, g in m.groupby("model_short"):
        units = g.pair_id.unique()
        by = {u: x for u, x in g.groupby("pair_id")}

        def stat(sample):
            s = pd.concat([by[u] for u in sample])
            a = s.groupby(["ctx_lang", "zone"]).correct.mean()
            try:
                return ((a["fr", "edge"] - a["fr", "middle"]) - (a["en", "edge"] - a["en", "middle"])) * 100
            except KeyError:
                return np.nan
        a = g.groupby(["ctx_lang", "zone"]).correct.mean() * 100
        I = stat(units)
        lo, hi = boot_ci(stat, units, rng, b=1000)
        r = {"M_en": a["en", "edge"] - a["en", "middle"], "M_fr": a["fr", "edge"] - a["fr", "middle"],
             "I": I, "I_ci": [lo, hi]}
        try:
            import statsmodels.api as sm
            import statsmodels.formula.api as smf
            g2 = g.assign(fr=(g.ctx_lang == "fr").astype(int), mid=(g.zone == "middle").astype(int))
            fit = smf.gee("correct ~ fr * mid + C(d)", groups="pair_id", data=g2,
                          family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
            ci = fit.conf_int().loc["fr:mid"].tolist()
            coef = float(fit.params["fr:mid"])
            if abs(coef) > 10 or not all(abs(x) < 50 for x in ci):
                # a cell at 0% or 100% accuracy (separation) makes logistic estimates diverge
                r["gee_note"] = "separation: a language x zone cell is at 0% or 100%; rely on the bootstrap interval"
            else:
                r["gee_fr_x_middle_logodds_(negative=larger_FR_middle_drop)"] = coef
                r["gee_ci"] = ci
                r["gee_p"] = float(fit.pvalues["fr:mid"])
        except Exception as e:          # noqa: BLE001
            r["gee_error"] = str(e)
        res[model] = r
    return res


def decomposition(df, rng):
    """Oracle, template and token-length components of the gap, per model."""
    rows, verdicts = [], {}
    for model, g in df.groupby("model_short"):
        r = {"model": model}
        o = g[g.exp == "oracle"]
        for t in ("native", "arrow"):
            r[f"oracle_gap_{t}"] = paired_gap(o[o.cond == f"oracle_{t}"], "en", "fr", "ctx_lang", rng)
        cb = o[o.cond == "closed_book"]
        r["closed_book_acc"] = cb.correct.mean() * 100 if len(cb) else np.nan
        mm = g[(g.exp == "main") & (g.d == 0)]
        for t in ("native", "arrow"):
            r[f"full_gap_{t}_d0"] = paired_gap(mm[mm.template == t], "en", "fr", "ctx_lang", rng)
        L = g[g.exp == "length"]
        if len(L):
            r["len_content_matched"] = paired_gap(L, "en", "fr", rng=rng)
            r["len_en_long_vs_fr"] = paired_gap(L, "en_long", "fr", rng=rng)
            r["len_en_vs_fr_short"] = paired_gap(L, "en", "fr_short", rng=rng)
            r["len_budget_baseline"] = paired_gap(L, "en", "fr_budget", rng=rng)
            r["len_cost_25"] = paired_gap(L, "en", "en_long", rng=rng)
            r["len_cost_50"] = paired_gap(L, "en", "en_plus50", rng=rng)
            fs = L[L.cond == "fr_short"]
            r["fr_short_matched_rate"] = float(fs["matched"].astype(float).mean()) if "matched" in fs else np.nan
            # share of the content-matched gap explained by length
            need = ["en", "fr", "en_long", "fr_short"]
            p = L[L.cond.isin(need)].pivot_table(index="pair_id", columns="cond", values="correct")
            p = p.reindex(columns=need).dropna()
            arr = p.values; cols = list(p.columns)
            ci = {c: cols.index(c) for c in ("en", "fr", "en_long", "fr_short")}

            def share(s):
                x = arr[s]
                g0 = (x[:, ci["en"]] - x[:, ci["fr"]]).mean()
                tm = ((x[:, ci["en_long"]] - x[:, ci["fr"]]).mean() + (x[:, ci["en"]] - x[:, ci["fr_short"]]).mean()) / 2
                return np.nan if abs(g0) < 1e-9 else 1 - tm / g0
            if len(arr) == 0:
                r["share_explained_by_length"] = (np.nan, np.nan, np.nan)
                verdicts[model] = "incomplete"
            else:
                r["share_explained_by_length"] = (share(np.arange(len(arr))),
                                                  *boot_ci(share, np.arange(len(arr)), rng))
            # H3 verdict with the equivalence margin
            g1, g2 = r["len_en_long_vs_fr"], r["len_en_vs_fr_short"]
            inside = all(-MARGIN <= x[1] and x[2] <= MARGIN for x in (g1, g2))
            outside = all((x[1] > 0 or x[2] < 0) and (x[2] > MARGIN or x[1] < -MARGIN) for x in (g1, g2))
            if verdicts.get(model) != "incomplete":
                verdicts[model] = "supported" if inside else ("contradicted" if outside else "inconclusive")
        if len(L):
            fs = L[L.cond == "fr_short"]
            r["fr_short_token_excess_pct"] = float(((fs.ctx_tokens / fs.L_en) - 1).mean() * 100)
        c = g[g.exp == "crosslang"]
        if len(c):
            r["crosslang_acc"] = {k: v * 100 for k, v in c.groupby("cond").correct.mean().items()}
            for cond in ("ctx_en_q_fr", "ctx_fr_q_en", "ctx_fr_q_fr"):
                r[f"crosslang_ctx_en_q_en_minus_{cond}"] = paired_gap(c, "ctx_en_q_en", cond, rng=rng)
        # prompt format and padding (explains the pilot): same items as main, d = 0, native template
        pf = g[g.exp == "promptfmt"]
        if len(pf):
            base = g[(g.exp == "main") & (g.template == "native") & (g.d == 0)].assign(cond="marker_pad1")
            both = pd.concat([pf, base[base.pair_id.isin(pf.pair_id)]])
            for cond in ("marker_pad1", "marker_pad0", "plain_pad1", "plain_pad0"):
                sub = both[both.cond == cond]
                r[f"promptfmt_{cond}_gap"] = paired_gap(sub, "en", "fr", "ctx_lang", rng)
                r[f"promptfmt_{cond}_acc_fr"] = sub[sub.ctx_lang == "fr"].correct.mean() * 100
                r[f"promptfmt_{cond}_prev_fr"] = sub[sub.ctx_lang == "fr"].trap_previous.mean() * 100
        rows.append(r)
    return rows, verdicts


def interference(df):
    m = df[(df.exp == "main") & (df.template == "native")]
    t = m.groupby(["model_short", "ctx_lang", "d"]).agg(
        accuracy=("correct", "mean"), trap_rate=("trap", "mean"), previous_value=("trap_previous", "mean"),
        n=("correct", "size"))
    return (t[["accuracy", "trap_rate", "previous_value"]] * 100).round(1).join(t["n"])


def templates(df):
    """Accuracy with the native and the arrow template (paper Table 5)."""
    m = df[df.exp == "main"]
    t = (m.groupby(["model_short", "ctx_lang", "d", "template"]).correct.mean() * 100).round(1)
    return t.unstack(["d", "template"])


def error_share(df):
    """Share of errors that are values of the target statistic (trap), per model and language (Table 4)."""
    w = df[(df.exp == "main") & (df.correct == 0)]
    return (w.groupby(["model_short", "ctx_lang"])[["trap", "trap_previous"]].mean() * 100).round(1)


def format_compliance(df):
    """Accuracy by presence of the answer marker, outside the closed-book condition (Section 6.3)."""
    from scipy.stats import fisher_exact
    out = []
    # only questions that ask for the "Answer: <number>" format
    x = df[(df.cond != "closed_book") & ~df.cond.str.startswith("plain") & ~df.cond.str.startswith("para_c")]
    for (model, lang), g in x.groupby(["model_short", "q_lang"]):
        row = {"model": model, "q_lang": lang, "marker_missing_pct": round((1 - g.marker_found.mean()) * 100, 1)}
        for mk, h in g.groupby("marker_found"):
            key = "with_marker" if mk else "without_marker"
            row[f"acc_{key}"] = round(h.correct.mean() * 100, 1)
            row[f"trap_{key}"] = round(h.trap.mean() * 100, 1)
        ct = pd.crosstab(g.marker_found, g.correct)
        if ct.shape == (2, 2):
            row["fisher_p"] = float(fisher_exact(ct.values)[1])
        out.append(row)
    return pd.DataFrame(out)


def fig_decomposition_column(rows, out):
    """Column-width version used in the paper (Figure 2): Qwen-style models with a length experiment."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in rows if "len_content_matched" in r]
    if not rows:
        return
    keys = [("oracle_gap_native", "Oracle"), ("full_gap_native_d0", "Full context"),
            ("len_content_matched", "Long, content-matched"), ("len_en_long_vs_fr", "Long, EN-long vs FR"),
            ("len_en_vs_fr_short", "Long, EN vs FR-short"), ("len_budget_baseline", "Fixed budget (baseline)")]
    greys = ["#9b9a96", "#2b2b2b", "#5e5d5a"]
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    y = np.arange(len(keys))[::-1]
    h = 0.72 / len(rows)
    for k, r in enumerate(sorted(rows, key=lambda r: r["model"])):
        vals = [r[key] for key, _ in keys]
        mu = np.array([v[0] for v in vals]); lo = np.array([v[1] for v in vals]); hi = np.array([v[2] for v in vals])
        yy = y + (len(rows) - 1) * h / 2 - k * h
        label = r["model"].replace("Qwen2.5-", "Qwen-").replace("-Instruct", "")
        ax.barh(yy, mu, height=h * 0.9, color=greys[k % 3], label=label)
        ax.errorbar(mu, yy, xerr=[mu - lo, hi - mu], fmt="none", ecolor=INK, lw=0.8, capsize=1.5)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([l for _, l in keys], fontsize=7.5, color=INK)
    ax.set_xlabel("English minus French accuracy (points)", fontsize=7.5)
    ax.tick_params(axis="x", labelsize=7, colors=MUTED); ax.grid(axis="x", color="#e6e5e0", lw=0.7)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig2_decomposition.{ext}"), dpi=220)
    plt.close(fig)


# --------------------------------------------------------------------------- HW3 analyses

def main_gap_length_positions(df, rng):
    """Main-experiment gap restricted to the patches of the length experiment (1, 10, 20), d = 0, native,
    so that the main and length experiments can be compared at the same positions."""
    from .experiments import LENGTH_POS
    rows = []
    m = df[(df.exp == "main") & (df.template == "native") & (df.d == 0) & df.pos.isin(LENGTH_POS)]
    for model, g in m.groupby("model_short"):
        gap = paired_gap(g, "en", "fr", "ctx_lang", rng)
        rows.append({"model": model, "acc_en": round(g[g.ctx_lang == "en"].correct.mean() * 100, 1),
                     "acc_fr": round(g[g.ctx_lang == "fr"].correct.mean() * 100, 1),
                     "gap": fmt(*gap[:3]), "n_pairs": gap[3]})
    return pd.DataFrame(rows)


def length_by_language(df, rng):
    """Accuracy and context length of every condition of the length experiment, per language, and the
    length cost within each language (paired)."""
    rows, costs = [], []
    L = df[df.exp == "length"]
    for model, g in L.groupby("model_short"):
        for cond, h in g.groupby("cond"):
            rows.append({"model": model, "cond": cond, "lang": h.ctx_lang.iloc[0],
                         "accuracy": round(h.correct.mean() * 100, 1), "ctx_tokens": round(h.ctx_tokens.mean()),
                         "n": len(h)})
        for base, longer in (("en", "en_long"), ("en", "en_plus50"), ("fr", "fr_plus25"), ("fr", "fr_plus50")):
            if longer in set(g.cond):
                c = paired_gap(g, base, longer, rng=rng)
                costs.append({"model": model, "comparison": f"{base} minus {longer}", "cost": fmt(*c[:3]),
                              "n_pairs": c[3]})
    return pd.DataFrame(rows), pd.DataFrame(costs)


def h2_permutation(df, n_perm=10000, seed=0):
    """Permutation test for the position x language interaction (native template, both d). Under the null,
    the two languages of an item are exchangeable, so the sign of each item's EN minus FR difference is
    flipped at random. I = Delta_middle - Delta_edge (= M_FR - M_EN)."""
    r = np.random.default_rng(seed)
    rows = []
    m = df[(df.exp == "main") & (df.template == "native") & df.pos.isin(EDGE | MIDDLE)]
    for model, g in m.groupby("model_short"):
        p = g.pivot_table(index="pair_id", columns="ctx_lang", values="correct").dropna()
        pos = p.index.str.split("|").str[2].astype(int)
        diff = (p["en"] - p["fr"]).values
        mid = np.isin(pos, list(MIDDLE))
        obs = (diff[mid].mean() - diff[~mid].mean()) * 100
        signs = r.choice([-1, 1], size=(n_perm, len(diff)))
        perm = ((signs * diff)[:, mid].mean(1) - (signs * diff)[:, ~mid].mean(1)) * 100
        rows.append({"model": model, "I": round(obs, 1), "p_permutation": float((np.abs(perm) >= abs(obs)).mean()),
                     "n_pairs": len(diff)})
    return pd.DataFrame(rows)


def paraphrase_table(df, rng):
    """Gap for every question wording x template on the same items (main items, d = 0, first 20 items)."""
    from .data import FORMAT_STYLES
    rows = []
    for model, g in df.groupby("model_short"):
        pp = g[g.exp == "paraphrase"]
        if pp.empty:
            continue
        ids = set(pp.pair_id)
        parts = [pp.assign(wording=pp.cond.str.rsplit("_", n=1).str[0])]
        mm = g[(g.exp == "main") & (g.d == 0) & g.pair_id.isin(ids)]
        parts.append(mm.assign(wording="marker", cond="marker_" + mm.template))
        pf = g[(g.exp == "promptfmt") & (g.cond == "plain_pad1") & g.pair_id.isin(ids)]
        parts.append(pf.assign(wording="plain", cond="plain_native"))
        allp = pd.concat(parts)
        for cond, h in allp.groupby("cond"):
            gap = paired_gap(h, "en", "fr", "ctx_lang", rng)
            wording = h.wording.iloc[0]
            rows.append({"model": model, "wording": wording, "template": h.template.iloc[0],
                         "answer_format": wording in FORMAT_STYLES,
                         "acc_en": round(h[h.ctx_lang == "en"].correct.mean() * 100, 1),
                         "acc_fr": round(h[h.ctx_lang == "fr"].correct.mean() * 100, 1),
                         "gap": round(gap[0], 1), "gap_ci": f"[{gap[1]:.1f}, {gap[2]:.1f}]", "n_pairs": gap[3],
                         "previous_value_fr": round(h[h.ctx_lang == "fr"].trap_previous.mean() * 100, 1)})
    t = pd.DataFrame(rows)
    if t.empty:
        return t, t
    summ = t.groupby(["model", "answer_format", "template"]).gap.agg(["mean", "min", "max", "count"]).round(1).reset_index()
    return t.sort_values(["model", "answer_format", "wording", "template"]), summ


def retrieve_table(df, rng):
    """Retrieve-then-answer (BM25, top 3 patches) versus full context on the same items."""
    rows = []
    for model, g in df.groupby("model_short"):
        rt = g[g.exp == "retrieve"]
        if rt.empty:
            continue
        for d, h in rt.groupby("d"):
            full = g[(g.exp == "main") & (g.template == "native") & (g.d == d) & g.pair_id.isin(set(h.pair_id))]
            gr = paired_gap(h, "en", "fr", "ctx_lang", rng)
            gf = paired_gap(full, "en", "fr", "ctx_lang", rng)
            row = {"model": model, "d": d}
            for lang in ("en", "fr"):
                x = h[h.ctx_lang == lang]
                row[f"recall_{lang}"] = round(x.retrieved_target.astype(float).mean() * 100, 1)
                row[f"acc_retrieve_{lang}"] = round(x.correct.mean() * 100, 1)
                row[f"acc_full_{lang}"] = round(full[full.ctx_lang == lang].correct.mean() * 100, 1)
                row[f"acc_retrieve_{lang}_when_retrieved"] = round(x[x.retrieved_target.astype(bool)].correct.mean() * 100, 1)
            row.update({"gap_retrieve": fmt(*gr[:3]), "gap_full": fmt(*gf[:3]), "n_pairs": gr[3]})
            rows.append(row)
    return pd.DataFrame(rows)


def parsing(df):
    return (df.groupby(["model_short", "q_lang"])[["marker_found", "parsed"]].mean() * 100).round(1)


# --------------------------------------------------------------------------- figures

def fig_position(df, out, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = df[(df.exp == "main") & (df.template == "native")]
    models = sorted(m.model_short.unique()); D = sorted(m.d.unique())
    fig, axes = plt.subplots(len(D), len(models), figsize=(3.2 * len(models), 2.6 * len(D)),
                             sharey=True, squeeze=False)
    for i, d in enumerate(D):
        for j, model in enumerate(models):
            ax = axes[i][j]
            g = m[(m.model_short == model) & (m.d == d)]
            for lang, color, mk in (("en", EN_COLOR, "o"), ("fr", FR_COLOR, "s")):
                pts = []
                for pos, x in g[g.ctx_lang == lang].groupby("pos"):
                    pts.append((pos + 1, *acc_ci(x.correct, rng)))
                pts = np.array(pts)
                if not len(pts):
                    continue
                ax.fill_between(pts[:, 0], pts[:, 2], pts[:, 3], color=color, alpha=0.12, lw=0)
                ax.plot(pts[:, 0], pts[:, 1], color=color, lw=2, marker=mk, ms=5,
                        label="English" if lang == "en" else "French")
            ax.set_ylim(0, 100); ax.set_xticks([1, 4, 7, 10, 14, 17, 20])
            ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8)
            if i == 0:
                ax.set_title(model, fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"Accuracy (%)\n{d} distractors", fontsize=8, color=INK)
            if i == len(D) - 1:
                ax.set_xlabel("Patch containing the answer", fontsize=8, color=INK)
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig3_position.{ext}"), dpi=200)
    plt.close(fig)


def fig_decomposition(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [("oracle_gap_native", "Oracle, native template"), ("oracle_gap_arrow", "Oracle, arrow template"),
            ("full_gap_native_d0", "Full context, native"), ("full_gap_arrow_d0", "Full context, arrow"),
            ("len_en_long_vs_fr", "Token-matched (EN-long vs FR)"), ("len_en_vs_fr_short", "Token-matched (EN vs FR-short)"),
            ("len_budget_baseline", "Fixed token budget (baseline)")]
    rows = [r for r in rows if "len_content_matched" in r]
    if not rows:
        return
    fig, axes = plt.subplots(1, len(rows), figsize=(2.6 * len(rows) + 1.8, 2.8), sharey=True, squeeze=False)
    y = np.arange(len(keys))[::-1]
    for ax, r in zip(axes[0], rows):
        vals = [r.get(k, (np.nan,) * 3) for k, _ in keys]
        m = np.array([v[0] for v in vals])
        err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
        ax.barh(y, m, height=0.55, color=FR_COLOR)
        ax.errorbar(m, y, xerr=err, fmt="none", ecolor=INK, lw=1, capsize=2)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels([l for _, l in keys], fontsize=7, color=INK)
        ax.set_title(r["model"], fontsize=9, color=INK)
        ax.set_xlabel("EN minus FR accuracy (points)", fontsize=7.5, color=INK)
        ax.grid(axis="x", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_decomposition_wide.{ext}"), dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- examples

def examples(df, out, k=12, seed=0):
    """Randomly sampled failures (not cherry-picked), regenerating the prompt for context."""
    from .data import build_item, render_question
    f = df[(df.exp == "main") & (df.correct == 0)]
    if f.empty:
        return
    s = f.sample(min(k, len(f)), random_state=seed)
    lines = ["# Randomly sampled failures (seed 0)\n"]
    for _, r in s.iterrows():
        lines.append(f"- **{r.model_short}**, {r.ctx_lang.upper()}, {r.template}, patch {r.pos + 1}, "
                     f"{r.d} distractors. Gold {r.answer:g}, previous {r.previous:g}. "
                     f"Output: `{r.output}`. Trap: {bool(r.trap)}, previous value: {bool(r.trap_previous)}.")
    with open(os.path.join(out, "table7_failures.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- main

def to_jsonable(o):
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 2)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (tuple, list, np.ndarray)):
        return [to_jsonable(x) for x in o]
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/analysis")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    df = load(args.results)

    main_rows = table_main(df, rng)
    t1 = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in main_rows])
    t1.to_csv(os.path.join(args.out, "table2_main.csv"), index=False)
    with open(os.path.join(args.out, "table2_main.tex"), "w") as fh:
        fh.write(t1.to_latex(index=False))

    dec, verdicts = decomposition(df, rng)
    with open(os.path.join(args.out, "table3_decomposition.json"), "w") as fh:
        json.dump(to_jsonable(dec), fh, indent=1)
    flat = []
    for r in dec:
        row = {"model": r["model"]}
        for k, v in r.items():
            if isinstance(v, tuple) and len(v) >= 3:
                row[k] = fmt(*v[:3])
            elif k not in ("model", "crosslang_acc"):
                row[k] = v
        flat.append(row)
    t2 = pd.DataFrame(flat).set_index("model").T
    t2.to_csv(os.path.join(args.out, "table3_decomposition.csv"))
    with open(os.path.join(args.out, "table3_decomposition.tex"), "w") as fh:
        fh.write(t2.to_latex())

    h2 = h2_interaction(df, rng)
    inter = interference(df); inter.to_csv(os.path.join(args.out, "table5_interference.csv"))
    pars = parsing(df); pars.to_csv(os.path.join(args.out, "table_parsing.csv"))
    fig_position(df, args.out, rng)
    fig_decomposition(dec, args.out)
    fig_decomposition_column(dec, args.out)
    templates(df).to_csv(os.path.join(args.out, "table6_templates.csv"))
    error_share(df).to_csv(os.path.join(args.out, "table5_error_share.csv"))
    format_compliance(df).to_csv(os.path.join(args.out, "format_compliance.csv"), index=False)
    pf_rows = []
    for r in dec:
        for cond in ("marker_pad1", "marker_pad0", "plain_pad1", "plain_pad0"):
            if f"promptfmt_{cond}_gap" in r:
                g = r[f"promptfmt_{cond}_gap"]
                pf_rows.append({"model": r["model"], "question": "final" if cond.startswith("marker") else "pilot",
                                "padding": int(cond[-1]), "gap": fmt(*g[:3]), "n_pairs": g[3],
                                "acc_fr": round(r[f"promptfmt_{cond}_acc_fr"], 1),
                                "previous_value_fr": round(r[f"promptfmt_{cond}_prev_fr"], 1)})
    pd.DataFrame(pf_rows).to_csv(os.path.join(args.out, "table4_promptfmt.csv"), index=False)
    # HW3 analyses
    main_gap_length_positions(df, rng).to_csv(os.path.join(args.out, "hw3_main_gap_patches_1_10_20.csv"), index=False)
    lb, lc = length_by_language(df, rng)
    lb.to_csv(os.path.join(args.out, "hw3_length_by_language.csv"), index=False)
    lc.to_csv(os.path.join(args.out, "hw3_length_cost_per_language.csv"), index=False)
    h2_permutation(df).to_csv(os.path.join(args.out, "hw3_h2_permutation.csv"), index=False)
    pt, ps = paraphrase_table(df, rng)
    pt.to_csv(os.path.join(args.out, "hw3_paraphrase.csv"), index=False)
    ps.to_csv(os.path.join(args.out, "hw3_paraphrase_summary.csv"), index=False)
    retrieve_table(df, rng).to_csv(os.path.join(args.out, "hw3_retrieve.csv"), index=False)
    examples(df, args.out, seed=args.seed)

    summary = {
        "n_rows": len(df), "models": sorted(df.model_short.unique()),
        "H1_main_gap": {r["model"] + f"|d={r['d']}": r["_gap"] for r in main_rows},
        "H2": h2, "H3_verdict": verdicts, "equivalence_margin": MARGIN,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(to_jsonable(summary), fh, indent=1)
    print(t1.to_string(index=False)); print(); print(t2.to_string()); print()
    print(json.dumps(to_jsonable({"H2": h2, "H3": verdicts}), indent=1)); print(); print(inter); print(pars)


if __name__ == "__main__":
    main()
