"""Compile all defense follow-up experiment results into SUMMARY.json and SUMMARY.md."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "experiments/defense_followup"


def load_json(rel: str) -> dict | None:
    p = BASE / rel
    return json.loads(p.read_text()) if p.exists() else None


def fmt(mean: float, std: float | None = None) -> str:
    if std is None:
        return f"{mean*100:.2f}%"
    return f"{mean*100:.2f} ± {std*100:.2f}%"


def main() -> None:
    exp1 = load_json("exp1_single_omic_linear/single_omic_and_linear_results.json")
    exp2b = load_json("exp2b_gate_audit/gate_audit_summary.json")
    exp23 = load_json("exp2_3_gate_and_wiring/gate_and_wiring_results.json")
    exp4 = load_json("exp4_confusion_matrices/confusion_matrices.json")
    exp5 = load_json("exp5_multiseed_stats/multiseed_results.json")
    exp6 = load_json("exp6_xai_checks/xai_summary.json")

    combined = {
        "exp1_single_omic_linear": exp1,
        "exp2b_gate_audit": exp2b,
        "exp2_3_gate_and_wiring": exp23,
        "exp4_confusion_matrices": exp4,
        "exp5_multiseed_stats": exp5,
        "exp6_xai_checks": exp6,
    }
    (BASE / "SUMMARY.json").write_text(json.dumps(combined, indent=2))

    lines = ["# Defense Follow-Up Experiments — Unified Summary", ""]
    lines.append("Reference: **TokenOSCAR (256x32)** — BRCA `89.93 ± 2.15%`, LUNG `97.34 ± 1.30%`, COADREAD `89.26 ± 2.55%`, Avg F1 `92.18%`.")
    lines.append("")

    if exp1:
        lines.append("## Exp 1: Single-Omic, Classical Linear & BRCA PAM50-Removed (Q6)")
        lines.append("| Model | BRCA F1 | LUNG F1 | COADREAD F1 | Avg F1 |")
        lines.append("|---|---|---|---|---|")
        keys = [
            "mRNA_only_mlp",
            "mRNA_only_transformer",
            "CNV_only_mlp",
            "Proteomics_only_mlp",
            "logreg_mRNA_only",
            "logreg_concat_3omics",
            "linearsvc_mRNA_only",
            "linearsvc_concat_3omics",
        ]
        for k in keys:
            vals = []
            cells = []
            for c in ("BRCA", "LUNG", "COADREAD"):
                if k in exp1.get(c, {}):
                    s = exp1[c][k]["summary"]
                    vals.append(s["f1_macro_mean"])
                    cells.append(fmt(s["f1_macro_mean"], s["f1_macro_std"]))
                else:
                    cells.append("-")
            avg = f"{sum(vals)/len(vals)*100:.2f}%" if vals else "-"
            lines.append(f"| `{k}` | {cells[0]} | {cells[1]} | {cells[2]} | {avg} |")
        if "BRCA_no_PAM50" in exp1:
            npam = exp1["BRCA_no_PAM50"]
            lines.append("")
            lines.append(f"**BRCA PAM50-removed ({npam.get('n_pam50_removed', '?')} genes removed from mRNA):**")
            for k in ("mRNA_only_mlp", "TokenOSCAR_3omics"):
                if k in npam:
                    s = npam[k]["summary"]
                    lines.append(f"- `{k}`: F1 = {fmt(s['f1_macro_mean'], s['f1_macro_std'])}, Acc = {fmt(s['accuracy_mean'], s['accuracy_std'])}")
        lines.append("")

    if exp23:
        lines.append("## Exp 2a & Exp 3: Fixed Gate Controls & Architectural Wiring (Q3, Q4, Q15)")
        lines.append("| Variant | BRCA F1 | LUNG F1 | COADREAD F1 | Avg F1 |")
        lines.append("|---|---|---|---|---|")
        for k in ("fixed_gate_0.5", "fixed_gate_1.0", "chained_FT", "unrestricted_all2all"):
            vals = []
            cells = []
            for c in ("BRCA", "LUNG", "COADREAD"):
                if k in exp23.get(c, {}):
                    s = exp23[c][k]["summary"]
                    vals.append(s["f1_macro_mean"])
                    cells.append(fmt(s["f1_macro_mean"], s["f1_macro_std"]))
                else:
                    cells.append("-")
            avg = f"{sum(vals)/len(vals)*100:.2f}%" if vals else "-"
            lines.append(f"| `{k}` | {cells[0]} | {cells[1]} | {cells[2]} | {avg} |")
        lines.append("")

    if exp2b:
        lines.append("## Exp 2b: BRCA Gate Distribution & Variance Audit (Q3)")
        for gname, g in exp2b.items():
            lines.append(
                f"- **{gname}**: mean={g['overall_mean']:.4f}, within-patient coord std={g['within_patient_coord_std_mean']:.4f}, "
                f"IQR={g['within_patient_iqr_mean']:.4f}, range=[{g['within_patient_min_mean']:.3f}, {g['within_patient_max_mean']:.3f}], "
                f"frac>0.5={g['frac_gt_0.5_mean']*100:.2f}%, Kruskal-Wallis p={g['kruskal_mean_p']:.2e}"
            )
        lines.append("")

    if exp4:
        lines.append("## Exp 4: 5-Fold OOF Confusion Matrices (Q16)")
        for c in ("BRCA", "LUNG", "COADREAD"):
            if c in exp4:
                d = exp4[c]
                lines.append(f"- **{c}** (N={d['n_samples']}): Fold F1={fmt(d['fold_f1_mean'], d['fold_f1_std'])}, OOF F1={fmt(d['oof_f1_macro'])}, OOF Acc={fmt(d['oof_accuracy'])} — `exp4_confusion_matrices/cm_{c.lower()}.png`")
        lines.append("")

    if exp5:
        lines.append("## Exp 5: 3-Seed Stability (Seeds 42, 123, 2024) & Nadeau-Bengio Tests (Q8)")
        res5 = exp5["results"]
        st5 = exp5["stats"]
        lines.append("| Variant | BRCA (15 folds) | LUNG (15 folds) | COADREAD (15 folds) | 3-Cohort Avg |")
        lines.append("|---|---|---|---|---|")
        for v in ("TokenOSCAR", "Concat", "Reverse", "mRNA_only"):
            vals = [res5[c][v]["pooled_3seed_mean"] for c in ("BRCA", "LUNG", "COADREAD")]
            cells = [fmt(res5[c][v]["pooled_3seed_mean"], res5[c][v]["pooled_3seed_std"]) for c in ("BRCA", "LUNG", "COADREAD")]
            lines.append(f"| `{v}` | {cells[0]} | {cells[1]} | {cells[2]} | {sum(vals)/3*100:.2f}% |")
        lines.append("")
        lines.append("**Nadeau-Bengio corrected paired t-tests (TokenOSCAR vs reference, 15 paired folds):**")
        for c in ("BRCA", "LUNG", "COADREAD"):
            for comp, st in st5[c].items():
                lines.append(
                    f"- {c} `{comp}`: delta={st['mean_diff']*100:+.2f}%, t={st['t_stat']:.2f}, p={st['p_value']:.4f} "
                    f"(95% CI [{st['ci95_low']*100:+.2f}%, {st['ci95_high']*100:+.2f}%])"
                )
        lines.append("")

    if exp6:
        lines.append("## Exp 6: BRCA XAI Comparison, Adebayo Check & Signed LumA Hallmarks (Q10, Q12)")
        for o, d in exp6["attribution_comparison_by_omic"].items():
            lines.append(
                f"- **{o}**: Spearman(Van, IG)={d['spearman_van_vs_ig']:.3f}, Spearman(IxG, IG)={d['spearman_ixg_vs_ig']:.3f}, "
                f"Top20-Overlap(IxG, IG)={d['top20_overlap_ixg_vs_ig']*100:.1f}%"
            )
        sig_neg = exp6.get("luma_signed_hallmark_ig_neg100_sig", [])
        lines.append(f"- **LumA down-regulated top-IG MSigDB Hallmarks (FDR < 0.05):** {len(sig_neg)} terms — " + ", ".join(f"{r['term']} (q={r['fdr_q']:.2e})" for r in sig_neg[:5]))
        lines.append("")

    (BASE / "SUMMARY.md").write_text("\n".join(lines))
    print(f"Wrote {BASE / 'SUMMARY.md'} and {BASE / 'SUMMARY.json'}")


if __name__ == "__main__":
    main()
