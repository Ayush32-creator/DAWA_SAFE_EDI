"""Phase 8: final figures and LaTeX-ready tables for the paper (results/paper/).

Everything is read from the result files of Phases 1-5 and the app revision (no model is
re-run, nothing is recomputed from data). Numbers that exist only in a Markdown report are
listed in ``REPORT_NUMBERS`` with their source file, and the script stops if a number is not
found verbatim in that file, so the tables cannot drift from the reports.

Figures (PDF for LaTeX + PNG 300 dpi): one style, grey-scale with hatching so they stay
readable in black and white, Okabe-Ito-free (no colour is needed to read them).
Tables: booktabs LaTeX (``\\usepackage{booktabs}``), one file per table.

Phase 6 tables are read from results/phase6/ when the files exist (pharmacist ratings, single-rater while one
rater has returned the form; real prescriptions v1 and v2), else written as placeholders marked TBD.

Output: results/paper/figures/*.pdf|png, results/paper/tables/*.tex, results/paper/README.md
Run:    python scripts/phase8_paper.py
"""
from __future__ import annotations

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dawasafe.utils import paths  # noqa: E402

RES = paths.RESULTS
OUT = RES / "paper"
FIG, TAB = OUT / "figures", OUT / "tables"
GREYS = ["#1a1a1a", "#5e5e5e", "#9a9a9a", "#d0d0d0"]
HATCH = ["", "//", "..", "xx"]
TIERS = ["Critical", "High", "Moderate"]
# declared audit threshold (models/ is local only, so the value is read from the RQ2 report, where it is printed)
THR = float(re.search(r"Thresholds \(out-of-fold max F1 on the full training set\): main ([0-9.]+)",
                      (RES / "rq2_revision_report.md").read_text(encoding="utf-8")).group(1))

# numbers quoted only in Markdown reports: (value as printed, source file); checked verbatim
REPORT_NUMBERS = {
    "az_products": ("253,973", "phase2_cleaning_summary.md"),
    "discontinued": ("7,905", "phase2_cleaning_summary.md"),
    "stems": ("123,272", "phase2_cleaning_summary.md"),
    "units": ("185,500", "phase2_cleaning_summary.md"),
    "class_coverage": ("225,817 (88.9%)", "phase2_cleaning_summary.md"),
    "ingredients": ("1,714", "phase2_cleaning_summary.md"),
    "ismp_pairs": ("536 undirected pairs", "phase1_ground_truth_report.md"),
    "ismp_high_alert": ("39 items (26 classes, 13 specific drugs)", "phase1_ground_truth_report.md"),
    "gt_pairs": ("**199**", "phase1_ground_truth_report.md"),
    "test_pairs": ("**161 pairs**", "phase1_ground_truth_report.md"),
    "candidates": ("**9,585,945**", "phase2_blocking_report.md"),
    "cross_candidates": ("**9,474,332**", "phase2_blocking_report.md"),
    "ext_candidates": ("**111,613**", "phase2_blocking_report.md"),
    "blocking_recall": ("**Recall: 84.1%**", "phase2_blocking_report.md"),
    "blocking_eval": ("evaluable: **107**", "phase2_blocking_report.md"),
    "positives": ("**Positives: 511**", "phase4_training_data.md"),
    "synthetic": ("Prescriptions: **1000**; medicines: 4,499", "phase5_synthetic_summary.md"),
    "ext_stems": ("27,579", "audit_report.md"),
    "same_name": ("2,186", "audit_report.md"),
}


def check_report_numbers() -> dict[str, str]:
    """Every REPORT_NUMBERS value must occur verbatim in its source report."""
    out = {}
    for key, (val, src) in REPORT_NUMBERS.items():
        text = (RES / src).read_text(encoding="utf-8")
        if val not in text:
            raise SystemExit(f"{key}: '{val}' not found in results/{src}")
        out[key] = re.sub(r"\*", "", val)
    return out


# ---------------------------------------------------------------- style
def style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9,
                         "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#333333", "hatch.linewidth": 0.6, "savefig.bbox": "tight",
                         "pdf.fonttype": 42})


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- LaTeX
def tex_escape(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("−", "$-$"), ("≥", r"$\geq$"), ("→", r"$\rightarrow$")):
        s = s.replace(a, b)
    return s


def write_table(name: str, df: pd.DataFrame, caption: str, label: str, align: str | None = None,
                note: str = "") -> None:
    cols = list(df.columns)
    align = align or "l" + "r" * (len(cols) - 1)
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{" + tex_escape(caption) + "}", r"\label{" + label + "}",
             r"\small", r"\begin{tabular}{" + align + "}", r"\toprule",
             " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for row in df.itertuples(index=False):
        lines.append(" & ".join(tex_escape(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(r"\par\smallskip\footnotesize " + tex_escape(note))
    lines.append(r"\end{table}")
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def nice_class(c: str) -> str:
    """'NEURO CNS' -> 'Neuro CNS' (short words are abbreviations), as in the app."""
    return " ".join(w if len(w) <= 3 else w.title() for w in str(c or "").split())


def f3(x) -> str:
    return "" if pd.isna(x) else f"{x:.3f}"


def pct(x) -> str:
    return "" if pd.isna(x) else f"{100 * x:.1f}\\%".replace("\\%", "%")


def n(x) -> str:
    return f"{int(x):,}"


# ---------------------------------------------------------------- RQ2 / RQ3
RQ2_ROWS = [("baseline", "Levenshtein"), ("baseline", "Jaro-Winkler"), ("baseline", "Soundex match"),
            ("baseline", "Metaphone match"), ("baseline", "Metaphone code similarity"),
            ("baseline", "FDA-style average"), ("original", "LightGBM"), ("A", "LightGBM"),
            ("B", "Logistic Regression"), ("B", "LightGBM")]
RUN_LABEL = {"baseline": "Baseline", "original": "ISMP only (first run)", "A": "Exp. A (ISMP negatives, monotone)",
             "B": "Exp. B (leave-one-source-out)"}


def rq2(r: pd.DataFrame) -> None:
    a = r[r.subset == "all pairs"].set_index(["run", "scorer"])
    rows = []
    for run, sc in RQ2_ROWS:
        x = a.loc[(run, sc)]
        rows.append({"Scorer": sc if run == "baseline" else f"{sc}, {RUN_LABEL[run]}",
                     "MRR (95% CI)": f"{x.MRR:.3f} ({x.MRR_ci_low:.3f}–{x.MRR_ci_high:.3f})",
                     "R@1": f3(x["R@1"]), "R@5": f3(x["R@5"]), "R@10": f3(x["R@10"]),
                     "ROC-AUC (hard)": f3(x.ROC_AUC_hard), "PR-AUC (hard)": f3(x.PR_AUC_hard)})
    write_table("tab_rq2_ranking", pd.DataFrame(rows),
                "RQ2: ranking of the true partner among each brand's blocking candidates (161 Indian test pairs). "
                "Hard negatives = blocker distractors.", "tab:rq2", "lrrrrrr",
                "Models were trained on international ISMP pairs (plus, in Exp. B, the Indian pairs of the other "
                "sources); the Indian pairs of a source are never in its own training set.")

    v = pd.read_csv(RES / "rq2_revision_vs_baselines.csv")
    v = v[(v.subset == "all pairs") & v.model.isin(["B: LightGBM", "A: LightGBM", "original: LightGBM"])]
    write_table("tab_rq2_paired", pd.DataFrame({
        "Model": v.model, "vs. baseline": v.versus, "Δ MRR": v["diff"].map(f3),
        "95% CI": [f"{a:.3f} to {b:.3f}" for a, b in zip(v.ci_low, v.ci_high)],
        "P(Δ ≤ 0)": v.p_le_0.map(lambda p: f"{p:.3f}")}),
        "RQ2: paired bootstrap (2000 resamples) of per-pair reciprocal rank, model minus baseline, 161 pairs.",
        "tab:rq2paired", "llrrr")

    # figure: MRR with CI
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    labels, vals, lo, hi, kinds = [], [], [], [], []
    for run, sc in RQ2_ROWS:
        x = a.loc[(run, sc)]
        labels.append(sc if run == "baseline" else f"{sc} ({'first run' if run == 'original' else 'Exp. ' + run})")
        vals.append(x.MRR)
        lo.append(x.MRR - x.MRR_ci_low)
        hi.append(x.MRR_ci_high - x.MRR)
        kinds.append(run)
    y = np.arange(len(labels))[::-1]
    for yi, v_, k in zip(y, vals, kinds):
        ax.barh(yi, v_, color=GREYS[3] if k == "baseline" else (GREYS[0] if k == "B" else GREYS[2]),
                hatch="" if k in ("baseline", "B") else "//", edgecolor="#333333", lw=0.5, height=0.7)
    ax.errorbar(vals, y, xerr=[lo, hi], fmt="none", ecolor="#333333", elinewidth=0.8, capsize=2)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Mean reciprocal rank (95% bootstrap CI)")
    ax.set_xlim(0, 0.4)
    save(fig, "fig_rq2_mrr")

    ab = pd.read_csv(RES / "rq2_revision_ablation.csv")
    ab = ab[ab.subset.isin(["all pairs", "RQ3 subset (Indian normalisation changes a name)"])]
    write_table("tab_rq3_ablation", pd.DataFrame({
        "Run": ab.run.map(lambda r: "first run" if r == "original" else f"Exp. {r}"), "Model": ab.model,
        "Pairs": ab.pairs.map(n), "MRR with": ab.MRR_with_ind.map(f3), "MRR without": ab.MRR_without_ind.map(f3),
        "Δ (95% CI)": [f"{d:.3f} ({a:.3f} to {b:.3f})" for d, a, b in zip(ab["diff"], ab.ci_low, ab.ci_high)]}),
        "RQ3: with vs. without the 14 Indian-accent features (paired bootstrap of reciprocal rank). "
        "104 = pairs where the Indian normalisation changes at least one name.", "tab:rq3", "llrrrr")

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ab = ab.reset_index(drop=True)
    yy = np.arange(len(ab))[::-1]
    mk = {"LightGBM": "o", "Logistic Regression": "s"}
    for yi, rw in zip(yy, ab.itertuples(index=False)):
        sub = rw.subset == "all pairs"
        ax.errorbar(rw.diff, yi, xerr=[[rw.diff - rw.ci_low], [rw.ci_high - rw.diff]], fmt=mk[rw.model],
                    color=GREYS[0], mfc=GREYS[0] if sub else "white", ms=4, elinewidth=0.8, capsize=2)
    ax.axvline(0, color="#333333", lw=0.7, ls="--")
    ax.set_yticks(yy, [f"{'first run' if r.run == 'original' else 'Exp. ' + r.run}, "
                       f"{'LGBM' if r.model == 'LightGBM' else 'LR'}, {r.pairs}" for r in ab.itertuples()])
    ax.set_xlabel("Δ MRR, with − without Indian features (95% CI)")
    ax.set_title("filled: all 161 pairs; open: 104 pairs changed by the normaliser", fontsize=7.5)
    save(fig, "fig_rq3_ablation")

    # audit model (Experiment B LightGBM), 50,000 random candidate pairs: scripts/phase8_audit_shap.py.
    # The first-run figure is kept as fig_rq2_shap_first_run, labelled as the earlier model.
    for src, col, name, label in (
            ("rq2_audit_shap_importance.csv", "mean_abs_shap_all_candidates", "fig_rq2_shap",
             "mean |SHAP|, audit model (50,000 candidate pairs)"),
            ("rq2_shap_importance.csv", "mean_abs_shap_indian_test", "fig_rq2_shap_first_run",
             "mean |SHAP|, first-run model (earlier; Indian test set)")):
        sh = pd.read_csv(RES / src).sort_values(col, ascending=False).head(12)
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        groups = sorted(set(sh.group))
        yy = np.arange(len(sh))[::-1]
        for yi, rw in zip(yy, sh.itertuples(index=False)):
            g = groups.index(rw.group)
            ax.barh(yi, getattr(rw, col), color=GREYS[g % 4], hatch=HATCH[g % 4], edgecolor="#333333", lw=0.5)
        ax.set_yticks(yy, sh.feature)
        ax.set_xlabel(label)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor=GREYS[i % 4], hatch=HATCH[i % 4], edgecolor="#333333", label=g)
                           for i, g in enumerate(groups)], loc="lower right", frameon=False)
        save(fig, name)


# ---------------------------------------------------------------- RQ1 / RQ4
def rq1_rq4() -> None:
    tc = pd.read_csv(RES / "rq1_tier_counts.csv", index_col=0)
    cs = pd.read_csv(RES / "rq4_critical_split.csv")
    cb = cs[cs.subset == "brand-name pairs"].set_index("Critical pairs")
    main, strict = "main (class unknown 0.7)", [c for c in tc.columns if c.startswith("strict")][0]
    runner = [c for c in tc.columns if c.startswith("runner-up")][0]
    rows = [{"Tier": t, "Declared threshold": n(tc.loc[t, main]), "Strict cut-off 0.9": n(tc.loc[t, strict]),
             "Runner-up scorer": n(tc.loc[t, runner])} for t in TIERS]
    for k, lab in (("different ingredients (high-alert drug involved)", "  of which different ingredients"),
                   ("same ingredients, different dose (high-alert drug)", "  of which same ingredients, other dose")):
        rows.insert(1 if "different ingredients" in lab else 2,
                    {"Tier": lab, "Declared threshold": n(cb.loc[k, main]),
                     "Strict cut-off 0.9": n(cb.loc[k, strict]), "Runner-up scorer": "–"})
    write_table("tab_rq1_tiers", pd.DataFrame(rows),
                "RQ1: confusable brand-name pairs with different compositions by risk tier (generic-named products "
                "excluded). Critical = a high-alert drug is involved and the compositions differ.", "tab:rq1", "lrrr",
                f"Declared threshold = out-of-fold max-F1 threshold of the audit scorer ({THR:.3f}). A different dose of "
                "the same ingredients counts as a different composition (strength mix-up of a high-alert drug).")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, col, title in ((axes[0], main, f"Declared threshold ({THR:.3f})"), (axes[1], strict, "Strict cut-off (0.9)")):
        x = np.arange(len(TIERS))
        d_ing = cb.loc["different ingredients (high-alert drug involved)", col]
        d_dose = cb.loc["same ingredients, different dose (high-alert drug)", col]
        ax.bar(0, d_ing, color=GREYS[0], edgecolor="#333333", lw=0.5, label="Critical: different ingredients")
        ax.bar(0, d_dose, bottom=d_ing, color="white", hatch="//", edgecolor="#333333", lw=0.5,
               label="Critical: same ingredients, other dose")
        ax.bar(x[1:], [tc.loc[t, col] for t in TIERS[1:]], color=[GREYS[1], GREYS[2]], edgecolor="#333333", lw=0.5)
        for xi, t in zip(x, TIERS):
            ax.text(xi, tc.loc[t, col], f"{int(tc.loc[t, col]):,}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, TIERS)
        ax.set_title(title)
        ax.set_ylabel("pairs")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_ylim(0, tc.loc["High", col] * 1.12)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    save(fig, "fig_rq1_tiers")

    cv = pd.read_csv(RES / "rq1_threshold_curve.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.plot(cv.threshold, cv.iloc[:, 1], color=GREYS[0], lw=1.4, label="different compositions")
    ax.plot(cv.threshold, cv.iloc[:, 2], color=GREYS[1], lw=1.4, ls="--", label="of which Critical (high-alert)")
    ax.set_yscale("log")
    for t, lab in ((THR, "declared"), (0.9, "strict")):
        ax.axvline(t, color="#777777", lw=0.6, ls=":")
        ax.text(t, cv.iloc[:, 1].max(), lab, fontsize=7, ha="center", va="bottom")
    ax.set_xlabel("confusability threshold")
    ax.set_ylabel("confusable brand-name pairs (log)")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "fig_rq1_threshold_curve")

    bc = pd.read_csv(RES / "rq1_by_therapeutic_class.csv")
    bc = bc[bc["class"] != "(unknown)"].head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    left = np.zeros(len(bc))
    for i, t in enumerate(TIERS):
        ax.barh(bc["class"].map(nice_class), bc[t], left=left, color=GREYS[i], hatch=HATCH[i], edgecolor="#333333",
                lw=0.4, label=t)
        left += bc[t].to_numpy()
    ax.set_xlabel("confusable different-composition pairs touching the class")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.1f}M" if v else "0"))
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_rq1_classes")

    ct = pd.read_csv(RES / "rq4_confusion_types.csv")
    write_table("tab_rq4_types", pd.DataFrame({
        "Confusion type": ct["confusion type"], "Candidates": ct["candidate pairs"].map(n),
        "Confusable": ct.confusable.map(n), "Critical": ct.Critical.map(n), "High": ct.High.map(n),
        "Critical + High": ct["share Critical+High"].map(pct)}),
        "RQ4: confusion types among brand-name pairs at the declared threshold (rows overlap).", "tab:rq4types",
        "lrrrrr")
    rc = pd.read_csv(RES / "rq4_risk_by_class.csv").head(10)
    write_table("tab_rq4_classes", pd.DataFrame({"Therapeutic class": rc["class"].map(nice_class),
                                                 "Pair sides": rc["count"].map(n), "Mean risk": rc["mean risk"].map(f3)}),
                "RQ4: therapeutic classes with the highest mean risk (confusability × danger), classes with ≥ 500 "
                "confusable pair sides.", "tab:rq4classes", "lrr")


# ---------------------------------------------------------------- Phase 5
def phase5() -> None:
    oc = pd.read_csv(RES / "phase5_ocr_comparison.csv")
    eng = {"paddleocr": "PaddleOCR 3.7", "tesseract": "Tesseract 5.4", "easyocr": "EasyOCR 1.7.2"}
    p = oc.pivot(index="engine", columns="difficulty")
    rows = [{"Engine": eng[e], "Clean": f3(p.loc[e, ("brand_acc", "clean")]), "Medium": f3(p.loc[e, ("brand_acc", "medium")]),
             "Hard": f3(p.loc[e, ("brand_acc", "hard")]), "All": f3(p.loc[e, ("brand_acc", "all")]),
             "Stem+variant (all)": f3(p.loc[e, ("unit_acc", "all")]), "Char. acc. (all)": f3(p.loc[e, ("char_acc", "all")]),
             "s / image": f"{p.loc[e, ('sec_per_image', 'all')]:.1f}"} for e in eng]
    write_table("tab_p5_ocr", pd.DataFrame(rows),
                "Prescription pipeline: brand-match accuracy by OCR engine on 100 synthetic printed prescriptions "
                "(34 clean, 33 medium, 33 hard), CPU.", "tab:p5ocr", "lrrrrrrr",
                "Synthetic pages only; real prescriptions are reported separately (Table \\ref{tab:realrx}).")

    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    diffs = ["clean", "medium", "hard"]
    w = 0.26
    for i, e in enumerate(eng):
        ax.bar(np.arange(3) + (i - 1) * w, [p.loc[e, ("brand_acc", d)] for d in diffs], w, color=GREYS[i],
               hatch=HATCH[i], edgecolor="#333333", lw=0.5, label=eng[e])
    ax.set_xticks(np.arange(3), [d.title() for d in diffs])
    ax.set_ylabel("brand-match accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    save(fig, "fig_p5_ocr")

    m = pd.read_csv(RES / "phase5_rx_metrics.csv")
    m = m[m.difficulty == "all"].set_index("source")
    src = {"perfect text (no OCR)": "Printed text (1000 pages)", "paddleocr": "PaddleOCR (100)",
           "tesseract": "Tesseract (100)", "easyocr": "EasyOCR (100)"}
    rows = []
    for s, lab in src.items():
        x = m.loc[s]
        rows.append({"Text source": lab,
                     "Alerts / page": f"{x.alerts_per_page_before:.1f} → {x.alerts_per_page_after:.2f}",
                     "No-known-LASA pages alerted": f"{pct(x.no_gt_pages_any_alert_before)} → {pct(x.no_gt_pages_any_alert_after)}",
                     "Recall, model only": f"{x.recall_model_before:.3f} → {x.recall_model_after:.3f}",
                     "Recall with list": f3(x.recall_list_after), "Precision (known pairs)": f3(x.gt_alert_precision)})
    write_table("tab_p5_alerts", pd.DataFrame(rows),
                "Prescription pipeline: alerts on synthetic prescriptions, every index partner (before) → "
                "team alert policy (after: known confusions + Critical possible confusions, at most 2).",
                "tab:p5alerts", "lrrrrr",
                "Recall with the known-confusion list measures lookup, not discovery (the pages were generated from "
                "that list). No-known-LASA pages give an upper bound on false alarms. Brand-extension alerts are "
                "not included (app-only).")
    x = m.loc["perfect text (no OCR)"]
    rows = [{"Direction": "As written (written brand should win)", "Correct": pct(x.disamb_written_correct),
             "Uncertain": pct(x.disamb_written_uncertain), "Wrong": pct(x.disamb_written_wrong)},
            {"Direction": "Swapped (partner should win)", "Correct": pct(x.disamb_swapped_correct),
             "Uncertain": pct(x.disamb_swapped_uncertain), "Wrong": pct(x.disamb_swapped_wrong)},
            {"Direction": "Both", "Correct": pct(x.disamb_correct), "Uncertain": pct(x.disamb_uncertain),
             "Wrong": pct(x.disamb_wrong)}]
    write_table("tab_p5_disamb", pd.DataFrame(rows),
                f"Context disambiguation on {int(x.disamb_cases)} synthetic cases with a strength or form clue "
                "(printed text). Always trusting the printed name scores 50% over both directions.",
                "tab:p5disamb", "lrrr")

    b = pd.read_csv(RES / "phase7_alert_burden.csv")
    rows = [{"Clean pages": f"{r.source.split(' (')[0].replace('perfect text', 'Printed text')}, {r.pages}",
             "Pages": n(r.n), "Extensions counted": pct(r.share_warning_extensions_counted),
             "Extensions as notes": pct(r.share_warning_notes_not_counted),
             "No extension alerts": pct(r.share_warning_phase5_policy)} for r in b.itertuples(index=False)]
    write_table("tab_app_alert_burden", pd.DataFrame(rows),
                "App: share of clean synthetic prescriptions with at least one warning, by how brand-extension "
                "alerts are counted.", "tab:burden", "lrrrr",
                "Notes = soft 'Check the suffix' notes, not counted unless the extension adds a high-alert drug or "
                "changes the therapeutic class.")


# ---------------------------------------------------------------- data + placeholders
def data_and_placeholders(c: dict) -> None:
    rows = [("A-Z Medicine Dataset of India: products", c["az_products"]),
            ("  discontinued (kept, flagged)", c["discontinued"]),
            ("  with a therapeutic class (250k join)", c["class_coverage"]),
            ("Distinct ingredient names", c["ingredients"]),
            ("Brand stems / stem + variant units", f"{c['stems']} / {c['units']}"),
            ("ISMP Confused Drug Names (2024): pairs", c["ismp_pairs"].split()[0]),
            ("  training positives after exclusions", c["positives"].split(": ")[1]),
            ("ISMP High-Alert Medications (acute care)", c["ismp_high_alert"]),
            ("Published Indian LASA pairs (5 sources)", c["gt_pairs"]),
            ("  Indian name test set", c["test_pairs"].split()[0]),
            ("Candidate pairs (blocking)", c["candidates"]),
            ("  cross-brand / brand-extension", f"{c['cross_candidates']} / {c['ext_candidates']}"),
            ("Blocking recall on evaluable Indian pairs", f"{c['blocking_recall'].split(': ')[1]} of {c['blocking_eval'].split()[-1]}"),
            ("Synthetic printed prescriptions / medicines", c["synthetic"].replace("Prescriptions: ", "").replace("; medicines: ", " / ")),
            ("Brand stems selling different drugs under variants", c["ext_stems"]),
            ("Brand names used by several companies for unrelated drugs", c["same_name"])]
    write_table("tab_data", pd.DataFrame(rows, columns=["Item", "Count"]), "Data used in this study.", "tab:data", "lr",
                "A-Z catalogue as of about 2022. ISMP lists are used for internal research only and not redistributed.")
    tbd = "TBD"
    pharm = paths.RESULTS / "phase6" / "pharmacist_rating_metrics.csv"
    if not pharm.exists():
        write_table("tab_pharmacist", pd.DataFrame([
            {"Measure": "Pairs rated / raters", "Value": tbd},
            {"Measure": "Fleiss' kappa (all raters)", "Value": tbd},
            {"Measure": "Model precision vs majority vote", "Value": tbd},
            {"Measure": "Model recall vs majority vote", "Value": tbd},
            {"Measure": "Model F1 vs majority vote", "Value": tbd}]),
            "PLACEHOLDER - Pharmacist validation (Phase 6, 200 stratified pairs). To be filled after the rating "
            "study.", "tab:pharm", "lr")
    else:
        pm = pd.read_csv(pharm).set_index("measure")
        sf = paths.RESULTS / "phase6" / "pharmacist_rating_sensitivity.csv"
        ps = pd.read_csv(sf).set_index("measure") if sf.exists() else None
        n_r = int(pm.loc["raters", "value"])

        def pc(m, src=None):
            v = (pm if src is None else src).loc[m]
            return f"{v.value:.3f} [{v.ci_low:.3f}, {v.ci_high:.3f}]" if pd.notna(v.get("ci_low")) else f"{v.value:.3f}"
        ref = "the single rater" if n_r == 1 else "the majority vote"
        kname = "Fleiss" + chr(39) + " kappa"
        prow = [("Pairs rated / raters", "share", "share rated confusable"),
                (kname, "kappa", kname),
                ("Audit model ROC-AUC", "ci", "audit model (LightGBM): ROC-AUC"),
                ("Runner-up (FDA-style) ROC-AUC", "ci", "runner-up (FDA-style average): ROC-AUC")]
        for t, tl in (("audit threshold 0.342", "0.342"), ("app alert threshold 0.9", "0.9")):
            for m_ in ("precision", "recall", "F1"):
                prow.append((f"Audit model at {tl}: {m_} vs {ref}", "ci", f"audit model at {t}: {m_}"))

        def val(kind, m, src):
            s_ = pm if src is None else src
            if kind == "share":
                return f"{int(s_.loc['pairs with a reference label', 'value'])} / {n_r}; {s_.loc[m, 'value']:.3f} confusable"
            if kind == "kappa":
                return "not computable (one rater)" if n_r == 1 else f"{s_.loc[m, 'value']:.3f}"
            return pc(m, src)
        cols = ["Measure", "Main: Yes = confusable"] + (["Post-hoc: only scores 4-5"] if ps is not None else [])
        table = [[lab, val(k, m, None)] + ([val(k, m, ps)] if ps is not None else []) for lab, k, m in prow]
        write_table("tab_pharmacist", pd.DataFrame(table, columns=cols),
                    ("Pharmacist validation, SINGLE RATER (one licensed pharmacist, 200 stratified pairs). "
                     if n_r == 1 else f"Pharmacist validation ({n_r} raters, 200 stratified pairs). ")
                    + "Pre-set thresholds; none tuned on the ratings.", "tab:pharm", "lr" + "r" * (len(cols) - 1),
                    "Pairs sampled by score stratum, not in proportion to the market: precision and recall describe "
                    "this sample. CIs: bootstrap over pairs. Post-hoc sensitivity analysis (decided after the ratings "
                    "were seen): only Yes answers scored 4-5 count as confusable; the main result is the Yes/No column.")
    real = paths.RESULTS / "phase6" / "real_rx_metrics.csv"
    if not real.exists():
        write_table("tab_real_rx", pd.DataFrame([
            {"Measure": m_, "Real prescriptions": tbd, "Synthetic (for comparison)": s}
            for m_, s in (("Prescriptions", "100 (benchmark)"), ("Brand-match accuracy (PaddleOCR)", "0.993"),
                          ("Stem + variant accuracy (PaddleOCR)", "0.982"), ("Alert recall, known pairs (with list)", "1.000"),
                          ("Alert precision, known pairs", "1.000"))]),
            "PLACEHOLDER - Real anonymised prescriptions (Phase 6) vs. synthetic. Reported separately; never pooled.",
            "tab:realrx", "lrr")
        return
    r = pd.read_csv(real).set_index(["engine", "metric"])
    v2f = paths.RESULTS / "phase6" / "real_rx_v2_optimistic_metrics.csv"
    r2 = pd.read_csv(v2f).set_index(["engine", "metric"]) if v2f.exists() else None
    syn = pd.read_csv(paths.RESULTS / "phase5_ocr_comparison.csv").set_index(["engine", "difficulty"])
    frf = paths.RESULTS / "phase6" / "real_rx_fresh_metrics.csv"
    fr_all = fr = None
    if frf.exists():
        fr = pd.read_csv(frf)
        fr_all = fr[fr.subset == "all"].set_index(["engine", "metric"])

    def cell(eng, metric, src=r):
        v = src.loc[(eng, metric)]
        return f"{v.value:.3f} [{v.ci_low:.3f}, {v.ci_high:.3f}]" if pd.notna(v.ci_low) else f"{v.value:.3f}"
    rows = []
    for eng, name in (("paddleocr", "PaddleOCR"), ("tesseract", "Tesseract")):
        for metric, label, scol in (("brand-name character accuracy", "character accuracy", "char_acc"),
                                    ("brand match, stem", "brand match (stem)", "brand_acc"),
                                    ("brand match, stem + variant", "brand match (stem + variant)", "unit_acc"),
                                    ("false matches per page", "false matches per page", "extra_matches_per_page")):
            row = {"Measure": f"{name}: {label}", "Real, v1 main (95% CI)": cell(eng, metric)}
            if r2 is not None:
                row["Real, v2 after error analysis (optimistic)"] = cell(eng, metric, r2)
            if fr_all is not None:
                row["Fresh 16, frozen app"] = cell(eng, metric, fr_all)
            row["Synthetic"] = f"{syn.loc[(eng, 'all'), scol]:.3f}"
            rows.append(row)
    write_table("tab_real_rx", pd.DataFrame(rows),
                "Real printed prescriptions (n = 39, Phase 6) vs. the synthetic OCR benchmark (n = 100). Reported "
                "separately; never pooled. v1 (pre-declared medicine-line rules) is the main result; v2 rules were "
                "written after the error analysis of the same 39 prescriptions, so v2 is optimistic."
                + (" Fresh 16: new printed prescriptions and bills collected after the app was frozen (commit "
                   "12b42d5), run once as a small independent check." if fr_all is not None else ""), "tab:realrx",
                "l" + "r" * (len(rows[0]) - 1),
                "Real: 95% bootstrap CIs over prescriptions (fresh set: 13 clusters, same-patient pages resampled "
                "together); brand match over medicine lines whose brand is in the "
                "catalogue. Character accuracy: real on brand names, synthetic on whole medicine lines. Labels "
                "AI-drafted; low-confidence rows verified by one team member; 30-row random spot-check 30/30 correct"
                + (" (the 39); all 83 fresh-set rows verified by one team member." if fr_all is not None else "."))
    if fr is None:
        return
    fs = fr.set_index(["engine", "subset", "metric"])

    def fcell(eng, sub, metric):
        v = fs.loc[(eng, sub, metric)]
        if pd.isna(v.value):
            return "-"
        return f"{v.value:.3f} [{v.ci_low:.3f}, {v.ci_high:.3f}]" if pd.notna(v.ci_low) else f"{v.value:.3f}"
    frows = []
    for eng, name in (("paddleocr", "PaddleOCR"), ("tesseract", "Tesseract")):
        for metric, label in (("brand match, stem", "brand match (stem)"),
                              ("brand match, stem + variant", "brand match (stem + variant)"),
                              ("false matches per page", "false matches per page"),
                              ("alerts per page", "alerts per page")):
            frows.append({"Measure": f"{name}: {label}",
                          **{h: fcell(eng, s, metric) for s, h in (("all", "All (16)"), ("prescription", "Prescriptions (11)"),
                                                                   ("bill", "Bills (5)"))}})
    write_table("tab_real_rx_fresh", pd.DataFrame(frows),
                "Fresh printed test set (n = 16: 11 prescriptions, 5 pharmacy/hospital bills), frozen app version, "
                "run once: a small independent check, by document type.", "tab:realrxfresh", "lrrr",
                "95% bootstrap CIs over 13 clusters (same-patient pages resampled together); wide because the set is "
                "small. Brand match over medicine lines whose brand is in the catalogue (56 lines: 33 on "
                "prescriptions, 23 on bills). Alerts counted as in the v1 evaluation (no brand-extension notes).")


def readme() -> None:
    figs = sorted(p.stem for p in FIG.glob("*.pdf"))
    tabs = sorted(p.stem for p in TAB.glob("*.tex"))
    text = ["# Paper material (Phase 8)", "",
            "Generated by `scripts/phase8_paper.py` from the result files (no model re-run). Figures are grey-scale "
            "with hatching (readable in black and white), PDF for LaTeX and PNG at 300 dpi. Tables are booktabs "
            "LaTeX (`\\usepackage{booktabs}`); include them with `\\input{tables/<name>.tex}`.", "",
            "Phase 6 tables are filled from `results/phase6/` when the files exist (`tab_pharmacist.tex`: "
            "`pharmacist_rating_metrics.csv`, single-rater while only one rater has returned the form; "
            "`tab_real_rx.tex`: `real_rx_metrics.csv` (v1, main) and `real_rx_v2_optimistic_metrics.csv`).",
            "", "Text material: `methods_notes.md`, `results_summary.md`, `limitations_future_work.md`.", "",
            "## Figures", ""] + [f"- `figures/{f}.pdf`" for f in figs] + ["", "## Tables", ""] + \
           [f"- `tables/{t}.tex`" for t in tabs] + [""]
    (OUT / "README.md").write_text("\n".join(text), encoding="utf-8")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    style()
    c = check_report_numbers()
    rq2(pd.read_csv(RES / "rq2_revision_results.csv"))
    rq1_rq4()
    phase5()
    data_and_placeholders(c)
    readme()
    print(f"figures: {len(list(FIG.glob('*.pdf')))}, tables: {len(list(TAB.glob('*.tex')))} -> {OUT}")
    print(json.dumps(c, indent=1))


if __name__ == "__main__":
    main()
