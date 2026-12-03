"""RQ3 Follow-up on Symmetric Pathway-TokenOSCAR (`sym_direct_128`, T=128, M=32):

Part A (--part table52):
  Full Table 5.2 component ablation on `sym_direct_128` (seed=42, matched 5-fold CV)
  across BRCA, LUNG, COADREAD:
    - concat, no_self_attn, no_cross_attn, no_both_gates, no_cross_gate, no_self_gate, full

Part B (--part multiseed):
  3-seed stability (seeds 42, 123, 2024 x 5 folds = 15 paired folds/cohort) +
  Nadeau-Bengio (2003) paired t-tests & 95% CIs comparing:
    - Pathway_Full_Bio       (`sym_direct_128` Full, Bio order)
    - Pathway_Concat         (`sym_direct_128` Concatenation)
    - Pathway_CrossGate_NoSA (`sym_direct_128` Without self-attention)
    - Pathway_Reverse        (`sym_direct_128` Full, Reverse order)
  and paired against OmicToTokens Full & mRNA_only from Exp 5 (`multiseed_results.json`).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.run_multiseed_and_stats import nadeau_bengio_ttest
from models.pathway_tokenizer import build_pathway_spec, load_pathway_sets, rppa_feature_to_genes
from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/pathway_ablation_suite"
EXP5_PATH = ROOT / "experiments/defense_followup/exp5_multiseed_stats/multiseed_results.json"
UNMAPPED_DIMS = {"mRNA": 64, "CNV": 64, "Proteomics": 16}
SEEDS = [42, 123, 2024]

TABLE52_VARIANTS: dict[str, dict] = {
    "concat": {
        "label": "Concatenation",
        "use_cross_attention": False,
        "use_gated_fusion": False,
        "use_self_attention": False,
        "use_self_gate": False,
        "use_pos_embed": False,
        "cross_order": ("CNV", "mRNA", "Proteomics"),
    },
    "no_self_attn": {
        "label": "Without self-attention (cross + gate)",
        "use_cross_attention": True,
        "use_gated_fusion": True,
        "use_self_attention": False,
        "use_self_gate": False,
        "use_pos_embed": False,
        "cross_order": ("CNV", "mRNA", "Proteomics"),
    },
    "no_cross_attn": {
        "label": "Without cross-attention (self + gate + pos)",
        "use_cross_attention": False,
        "use_gated_fusion": False,
        "use_self_attention": True,
        "use_self_gate": True,
        "use_pos_embed": True,
        "cross_order": ("CNV", "mRNA", "Proteomics"),
    },
    "no_both_gates": {
        "label": "Without both gates (+ pos)",
        "use_cross_attention": True,
        "use_gated_fusion": False,
        "use_self_attention": True,
        "use_self_gate": False,
        "use_pos_embed": True,
        "cross_order": ("CNV", "mRNA", "Proteomics"),
    },
    "no_cross_gate": {
        "label": "Without cross gate (self gate + pos)",
        "use_cross_attention": True,
        "use_gated_fusion": False,
        "use_self_attention": True,
        "use_self_gate": True,
        "use_pos_embed": True,
        "cross_order": ("CNV", "mRNA", "Proteomics"),
    },
    "no_self_gate": {
        "label": "Without self gate (cross gate + pos)",
        "use_cross_attention": True,
        "use_gated_fusion": True,
        "use_self_attention": True,
        "use_self_gate": False,
        "use_pos_embed": True,
        "cross_order": ("CNV", "mRNA", "Proteomics"),
    },
    "full": {
        "label": "Pathway sym_direct_128 (Full, 4/4)",
        "use_cross_attention": True,
        "use_gated_fusion": True,
        "use_self_attention": True,
        "use_self_gate": True,
        "use_pos_embed": True,
        "cross_order": ("CNV", "mRNA", "Proteomics"),
    },
}

MULTISEED_VARIANTS: dict[str, dict] = {
    "Pathway_Full_Bio": TABLE52_VARIANTS["full"],
    "Pathway_Concat": TABLE52_VARIANTS["concat"],
    "Pathway_CrossGate_NoSA": TABLE52_VARIANTS["no_self_attn"],
    "Pathway_Reverse": {
        **TABLE52_VARIANTS["full"],
        "label": "Pathway sym_direct_128 (Reverse)",
        "cross_order": ("Proteomics", "mRNA", "CNV"),
    },
}


def build_sym128(
    oscar_cfg: dict,
    dims: dict[str, int],
    pw_specs: dict[str, dict],
    vspec: dict,
) -> TokenOSCARModel:
    m = oscar_cfg["model"]
    t = oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(m["num_classes"]),
        num_tokens=128,
        token_dim=32,
        d_mid=256,
        n_heads=4,
        n_layers=int(m["n_layers"]),
        fusion_hidden=int(m["fusion_hidden"]),
        dropout=float(m["dropout"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        use_cross_attention=vspec["use_cross_attention"],
        use_gated_fusion=vspec["use_gated_fusion"],
        use_original_for_proteomics=True,
        use_self_attention=vspec["use_self_attention"],
        use_self_gate=vspec["use_self_gate"],
        use_pos_embed=vspec["use_pos_embed"],
        cross_order=vspec["cross_order"],
        encoder_type="pathway_bottleneck",
        pathway_specs=pw_specs,
        pathway_unmapped_dim_per_omic=UNMAPPED_DIMS,
        pathway_mid_dim=None,
    )


def format_markdown(data: dict) -> str:
    lines = ["# Pathway `sym_direct_128` Follow-Up Report (Table 5.2 + 3-Seed Nadeau-Bengio)", ""]

    t52 = data.get("table52", {})
    if t52:
        lines += [
            "## Part A: Table 5.2 on Symmetric `Pathway sym_direct_128` (seed=42, matched 5-fold)",
            "",
            "### Macro-F1 (%, mean ± std)",
            "| Variant | BRCA | LUNG | COADREAD | Avg F1 |",
            "|---|---|---|---|---|",
        ]
        for vk, vspec in TABLE52_VARIANTS.items():
            cells, vals = [], []
            for c in ("BRCA", "LUNG", "COADREAD"):
                e = t52.get(vk, {}).get(c)
                if e:
                    s = e["summary"]
                    cells.append(f"{100*s['f1_macro_mean']:.2f}±{100*s['f1_macro_std']:.2f}")
                    vals.append(100 * s["f1_macro_mean"])
                else:
                    cells.append("—")
            avg = f"{sum(vals)/len(vals):.2f}" if len(vals) == 3 else "—"
            lines.append(f"| {vspec['label']} | {cells[0]} | {cells[1]} | {cells[2]} | {avg} |")

        lines += [
            "",
            "### Accuracy (%, mean ± std)",
            "| Variant | BRCA | LUNG | COADREAD | Avg Acc |",
            "|---|---|---|---|---|",
        ]
        for vk, vspec in TABLE52_VARIANTS.items():
            cells, vals = [], []
            for c in ("BRCA", "LUNG", "COADREAD"):
                e = t52.get(vk, {}).get(c)
                if e:
                    s = e["summary"]
                    cells.append(f"{100*s['accuracy_mean']:.2f}±{100*s['accuracy_std']:.2f}")
                    vals.append(100 * s["accuracy_mean"])
                else:
                    cells.append("—")
            avg = f"{sum(vals)/len(vals):.2f}" if len(vals) == 3 else "—"
            lines.append(f"| {vspec['label']} | {cells[0]} | {cells[1]} | {cells[2]} | {avg} |")
        lines.append("")

    ms = data.get("multiseed", {})
    if ms:
        lines += [
            "## Part B: 3-Seed Stability (seeds 42, 123, 2024 × 5 folds = 15 folds/cohort)",
            "",
            "### Pooled Macro-F1 (%, mean ± std over 15 folds)",
            "| Variant | BRCA | LUNG | COADREAD | Avg F1 |",
            "|---|---|---|---|---|",
        ]
        for vk in MULTISEED_VARIANTS:
            cells, vals = [], []
            for c in ("BRCA", "LUNG", "COADREAD"):
                e = ms.get(c, {}).get(vk)
                if e and "pooled_3seed_mean" in e:
                    cells.append(f"{100*e['pooled_3seed_mean']:.2f}±{100*e['pooled_3seed_std']:.2f}")
                    vals.append(100 * e["pooled_3seed_mean"])
                else:
                    cells.append("—")
            avg = f"{sum(vals)/len(vals):.2f}" if len(vals) == 3 else "—"
            lines.append(f"| `{vk}` | {cells[0]} | {cells[1]} | {cells[2]} | {avg} |")

        stats = data.get("multiseed_stats", {})
        if stats:
            lines += [
                "",
                "### Nadeau-Bengio Paired t-tests (Δ Macro-F1 %, 95% CI, p-value; 15 pairs)",
                "| Comparison | BRCA | LUNG | COADREAD |",
                "|---|---|---|---|",
            ]
            all_comps = []
            for c in ("BRCA", "LUNG", "COADREAD"):
                for k in stats.get(c, {}):
                    if k not in all_comps:
                        all_comps.append(k)
            for cname in all_comps:
                row = []
                for c in ("BRCA", "LUNG", "COADREAD"):
                    st = stats.get(c, {}).get(cname)
                    if st:
                        row.append(
                            f"{100*st['mean_diff']:+.2f} [{100*st['ci95_low']:+.2f}, {100*st['ci95_high']:+.2f}], p={st['p_value']:.3f}"
                        )
                    else:
                        row.append("—")
                lines.append(f"| `{cname}` | {row[0]} | {row[1]} | {row[2]} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "table52", "multiseed"], default="all")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    configure_runtime()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "sym128_followup_results.json"
    out_md = args.out_dir / "sym128_followup_summary.md"
    data: dict = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    data.setdefault("table52", {})
    data.setdefault("multiseed", {})
    data.setdefault("multiseed_stats", {})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Sym128FollowUp] device={device} part={args.part}", flush=True)

    pf_db = load_pathway_sets("pathformer")
    cohorts = ("BRCA", "LUNG", "COADREAD")
    cohort_data = {}
    for cohort in cohorts:
        spec = COHORTS[cohort]
        oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
        folds_dir = ROOT / spec["folds"]
        stems = _stems(spec["prefix"])
        ref_cols = {
            name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
            for name in ("mRNA", "CNV", "Proteomics")
        }
        folds = [load_fold(folds_dir / f"fold_{i}", ref_cols, spec["prefix"]) for i in range(1, 6)]
        dims = {name: folds[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
        pw_specs = {
            "mRNA": build_pathway_spec(list(ref_cols["mRNA"]), pf_db),
            "CNV": build_pathway_spec(list(ref_cols["CNV"]), pf_db),
            "Proteomics": build_pathway_spec(
                list(ref_cols["Proteomics"]), pf_db, feature_mapper=rppa_feature_to_genes
            ),
        }
        cohort_data[cohort] = (oscar_cfg, folds, dims, pw_specs)

    def save_all() -> None:
        out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
        out_md.write_text(format_markdown(data), encoding="utf-8")

    # Part A: Table 5.2 on sym_direct_128 (seed 42)
    if args.part in ("all", "table52"):
        for vk, vspec in TABLE52_VARIANTS.items():
            data["table52"].setdefault(vk, {})
            for cohort in cohorts:
                if cohort in data["table52"][vk]:
                    print(f"[SKIP T5.2] {vk} / {cohort}", flush=True)
                    continue
                oscar_cfg, folds, dims, pw_specs = cohort_data[cohort]
                probe = build_sym128(oscar_cfg, dims, pw_specs, vspec)
                n_params = sum(p.numel() for p in probe.parameters())
                del probe
                print(f"\n=== [T5.2 sym128] {vk} / {cohort} (params={n_params:,}) ===", flush=True)
                rows = []
                for fid, fold in enumerate(folds, start=1):
                    row = run_oscar_fold(
                        oscar_cfg,
                        dims,
                        fold,
                        device,
                        MATCHED_MAX_EPOCHS,
                        build=lambda c=oscar_cfg, d=dims, p=pw_specs, v=vspec: build_sym128(c, d, p, v),
                    )
                    row["fold"] = fid
                    rows.append(row)
                    print(
                        f"  fold {fid}: ep={row['chosen_epoch']} "
                        f"F1={100*row['test']['f1_macro']:.2f}% acc={100*row['test']['accuracy']:.2f}%",
                        flush=True,
                    )
                s = summarize(rows)
                print(
                    f"  => [T5.2 {vk} {cohort}] F1 {100*s['f1_macro_mean']:.2f}±{100*s['f1_macro_std']:.2f} | "
                    f"Acc {100*s['accuracy_mean']:.2f}±{100*s['accuracy_std']:.2f}",
                    flush=True,
                )
                data["table52"][vk][cohort] = {"params_total": n_params, "summary": s, "folds": rows}
                save_all()

    # Part B: 3-seed stability + Nadeau-Bengio
    if args.part in ("all", "multiseed"):
        exp5 = json.loads(EXP5_PATH.read_text(encoding="utf-8")) if EXP5_PATH.is_file() else None
        for cohort in cohorts:
            oscar_cfg, folds, dims, pw_specs = cohort_data[cohort]
            data["multiseed"].setdefault(cohort, {})
            data["multiseed_stats"].setdefault(cohort, {})

            for vk, vspec in MULTISEED_VARIANTS.items():
                entry = data["multiseed"][cohort].setdefault(vk, {"seeds": {}})
                # Reuse seed=42 from Table 5.2 if already computed
                t52_map = {
                    "Pathway_Full_Bio": "full",
                    "Pathway_Concat": "concat",
                    "Pathway_CrossGate_NoSA": "no_self_attn",
                }
                if "42" not in entry["seeds"] and vk in t52_map and cohort in data["table52"].get(t52_map[vk], {}):
                    src = data["table52"][t52_map[vk]][cohort]
                    entry["seeds"]["42"] = {"summary": src["summary"], "folds": src["folds"]}
                    print(f"[REUSE seed=42] {cohort} / {vk} from Table 5.2", flush=True)

                for seed in SEEDS:
                    if str(seed) in entry["seeds"]:
                        print(f"[SKIP MS] {cohort} / {vk} / seed={seed}", flush=True)
                        continue
                    cfg = copy.deepcopy(oscar_cfg)
                    cfg["train"]["seed"] = seed
                    print(f"\n=== [MS sym128] {cohort} / {vk} / seed={seed} ===", flush=True)
                    rows = []
                    for fid, fold in enumerate(folds, start=1):
                        row = run_oscar_fold(
                            cfg,
                            dims,
                            fold,
                            device,
                            MATCHED_MAX_EPOCHS,
                            build=lambda c=cfg, d=dims, p=pw_specs, v=vspec: build_sym128(c, d, p, v),
                        )
                        row["fold"] = fid
                        rows.append(row)
                        print(
                            f"  fold {fid}: ep={row['chosen_epoch']} "
                            f"F1={100*row['test']['f1_macro']:.2f}% acc={100*row['test']['accuracy']:.2f}%",
                            flush=True,
                        )
                    s = summarize(rows)
                    print(
                        f"  => seed={seed}: F1 {100*s['f1_macro_mean']:.2f}±{100*s['f1_macro_std']:.2f}",
                        flush=True,
                    )
                    entry["seeds"][str(seed)] = {"summary": s, "folds": rows}
                    save_all()

                f1_all = [r["test"]["f1_macro"] for s in SEEDS for r in entry["seeds"][str(s)]["folds"]]
                acc_all = [r["test"]["accuracy"] for s in SEEDS for r in entry["seeds"][str(s)]["folds"]]
                entry["pooled_3seed_mean"] = float(np.mean(f1_all))
                entry["pooled_3seed_std"] = float(np.std(f1_all))
                entry["pooled_3seed_acc_mean"] = float(np.mean(acc_all))
                entry["pooled_3seed_acc_std"] = float(np.std(acc_all))
                print(
                    f"*** [{cohort} / {vk}] 3-seed F1 = "
                    f"{100*entry['pooled_3seed_mean']:.2f}±{100*entry['pooled_3seed_std']:.2f} ***",
                    flush=True,
                )
                save_all()

            # Compute Nadeau-Bengio paired tests for this cohort
            pw_vec = {
                vk: np.array(
                    [r["test"]["f1_macro"] for s in SEEDS for r in data["multiseed"][cohort][vk]["seeds"][str(s)]["folds"]],
                    dtype=float,
                )
                for vk in MULTISEED_VARIANTS
            }
            pairs = [
                ("Pathway_Full_vs_Concat", pw_vec["Pathway_Full_Bio"], pw_vec["Pathway_Concat"]),
                ("Pathway_Full_vs_CrossGateNoSA", pw_vec["Pathway_Full_Bio"], pw_vec["Pathway_CrossGate_NoSA"]),
                ("Pathway_Full_vs_Reverse", pw_vec["Pathway_Full_Bio"], pw_vec["Pathway_Reverse"]),
                ("Pathway_CrossGateNoSA_vs_Concat", pw_vec["Pathway_CrossGate_NoSA"], pw_vec["Pathway_Concat"]),
            ]
            if exp5 and cohort in exp5.get("results", {}):
                for ref_name in ("TokenOSCAR", "Concat", "mRNA_only"):
                    if ref_name in exp5["results"][cohort]:
                        ref_vec = np.array(
                            [
                                r["test"]["f1_macro"]
                                for s in SEEDS
                                for r in exp5["results"][cohort][ref_name]["seeds"][str(s)]["folds"]
                            ],
                            dtype=float,
                        )
                        pairs.append((f"Pathway_Full_vs_Omic_{ref_name}", pw_vec["Pathway_Full_Bio"], ref_vec))
                        pairs.append((f"Pathway_CrossGateNoSA_vs_Omic_{ref_name}", pw_vec["Pathway_CrossGate_NoSA"], ref_vec))

            for cname, a, b in pairs:
                st = nadeau_bengio_ttest(a, b, k=5)
                data["multiseed_stats"][cohort][cname] = st
                print(
                    f"  [NB {cohort}] {cname}: diff={100*st['mean_diff']:+.2f}% "
                    f"CI=[{100*st['ci95_low']:+.2f}, {100*st['ci95_high']:+.2f}] p={st['p_value']:.4f}",
                    flush=True,
                )
            save_all()

    print("\n" + format_markdown(data), flush=True)


if __name__ == "__main__":
    main()
