"""Shared plumbing for the experiment scripts.

Each ``run_*.py`` defines ``LABELS`` (result key -> table label) and a
``build_model(name, cohort)`` function, then calls ``run_experiment``. Every
variant is trained with the matched nested 5-fold protocol
(``oscar_utils.run_oscar_fold``). Results are merged into
``<out_dir>/results.json`` (finished cohort/variant pairs are skipped) and a
Markdown table is written to ``<out_dir>/summary.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.pathway_tokenizer import build_pathway_spec, load_pathway_sets, rppa_feature_to_genes  # noqa: E402
from models.proposed import OMICS  # noqa: E402
from oscar_utils import (  # noqa: E402
    COHORTS,
    MATCHED_MAX_EPOCHS,
    configure_runtime,
    default_data_root,
    feature_names,
    load_fold,
    run_oscar_fold,
    summarize,
)
from train_baselines_matched import MOXGATE_CONFIGS  # noqa: E402

COHORT_KEYS = ("BRCA", "LUNG", "COADREAD")
PROPOSED_REF = {
    "f1_macro": {"BRCA": 89.58, "LUNG": 96.16, "COADREAD": 91.16, "avg": 92.30},
    "accuracy": {"BRCA": 91.78, "LUNG": 96.19, "COADREAD": 91.88, "avg": 93.28},
}


# =============================================================================
# Cohort loading
# =============================================================================

@dataclass
class Cohort:
    name: str
    cfg: dict
    folds: list[dict]
    dims: dict[str, int]
    feature_names: dict[str, list[str]]
    pathway_specs: dict[str, dict]

    def model_kwargs(self) -> dict:
        """Hyperparameters every pathway model takes from ``configs/<cohort>.yaml``."""
        m, t = self.cfg["model"], self.cfg["train"]
        return dict(
            num_classes=int(m["num_classes"]),
            fusion_hidden=int(m["fusion_hidden"]),
            dropout=float(m["dropout"]),
            lr=float(t["lr"]),
            weight_decay=float(t["weight_decay"]),
        )

    def moxgate_cfg(self) -> dict:
        return yaml.safe_load(open(ROOT / MOXGATE_CONFIGS[self.name]))


def pathway_specs(feature_names: dict[str, list[str]], db_name: str = "pathformer") -> dict[str, dict]:
    db = load_pathway_sets(db_name)
    return {
        "mRNA": build_pathway_spec(feature_names["mRNA"], db),
        "CNV": build_pathway_spec(feature_names["CNV"], db),
        "Proteomics": build_pathway_spec(feature_names["Proteomics"], db, feature_mapper=rppa_feature_to_genes),
    }


def load_cohort(name: str, data_root: Path | None = None, pathway_db: str = "pathformer") -> Cohort:
    spec = COHORTS[name]
    cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
    folds_dir = (data_root or default_data_root()) / spec["folds"]
    ref_cols = feature_names(folds_dir / "fold_1", spec["prefix"])
    folds = [load_fold(folds_dir / f"fold_{i}", ref_cols, spec["prefix"]) for i in range(1, 6)]
    dims = {n: folds[0]["dev"][n].shape[1] for n in OMICS}
    names = {n: list(ref_cols[n]) for n in OMICS}
    return Cohort(name, cfg, folds, dims, names, pathway_specs(names, pathway_db))


# =============================================================================
# Training one variant on one cohort
# =============================================================================

def count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def run_variant(name: str, cohort: Cohort, build_model, train_cfg: dict, device: torch.device) -> dict:
    build = partial(build_model, name, cohort)
    params = count_params(build())
    rows = []
    for fid, fold in enumerate(cohort.folds, start=1):
        t0 = time.time()
        row = run_oscar_fold(train_cfg, cohort.dims, fold, device, MATCHED_MAX_EPOCHS, build=build)
        row["fold"] = fid
        rows.append(row)
        print(
            f"[{cohort.name} {name} fold{fid}] F1={row['test']['f1_macro']*100:.2f}% "
            f"Acc={row['test']['accuracy']*100:.2f}% epoch={row['chosen_epoch']} ({time.time() - t0:.1f}s)",
            flush=True,
        )
    return {"params_total": params, "summary": summarize(rows), "folds": rows}


# =============================================================================
# Markdown summary table
# =============================================================================

def _cell(results: dict, key: str, cohort: str, metric: str) -> str:
    block = results.get(cohort, {}).get(key)
    if not block:
        return "—"
    s = block["summary"]
    return f"{100 * s[f'{metric}_mean']:.2f}±{100 * s[f'{metric}_std']:.2f}"


def _avg(results: dict, key: str, metric: str) -> float | None:
    blocks = [results.get(c, {}).get(key) for c in COHORT_KEYS]
    if not all(blocks):
        return None
    return sum(100 * b["summary"][f"{metric}_mean"] for b in blocks) / len(blocks)


def format_markdown(title: str, results: dict, labels: dict[str, str]) -> str:
    lines = [f"# {title}", "", "Matched nested 5-fold, seed 42. Mean ± std over folds.", ""]
    for metric, metric_name in (("f1_macro", "Macro-F1"), ("accuracy", "Accuracy")):
        ref = PROPOSED_REF[metric]
        lines += [
            f"## {metric_name} (%)",
            "",
            "| Variant | BRCA | LUNG | COADREAD | Avg | Δ vs proposed |",
            "|---|---|---|---|---:|---:|",
            f"| Proposed (reported) | {ref['BRCA']:.2f} | {ref['LUNG']:.2f} | {ref['COADREAD']:.2f} "
            f"| {ref['avg']:.2f} | 0.00 |",
        ]
        for key, label in labels.items():
            avg = _avg(results, key, metric)
            cells = " | ".join(_cell(results, key, c, metric) for c in COHORT_KEYS)
            if avg is None:
                lines.append(f"| {label} | {cells} | — | — |")
            else:
                lines.append(f"| {label} | {cells} | {avg:.2f} | {avg - ref['avg']:+.2f} |")
        lines.append("")
    return "\n".join(lines)


# =============================================================================
# Entry point shared by every run_*.py
# =============================================================================

def run_experiment(title: str, labels: dict[str, str], build_model, out_dir: Path, train_config=None) -> None:
    """Train every selected variant on every selected cohort.

    ``build_model(name, cohort)`` returns a fresh model. ``train_config(name, cohort)``
    returns the config whose ``train`` block (seed, batch size, lr, weight decay)
    drives the loop; by default the cohort config.
    """
    # --- 1) command-line arguments ---
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--variants", nargs="*", default=list(labels), help=f"subset of {list(labels)}")
    parser.add_argument("--cohorts", nargs="*", default=list(COHORT_KEYS), help=f"subset of {list(COHORT_KEYS)}")
    parser.add_argument("--out-dir", type=Path, default=None, help=f"default {out_dir}")
    parser.add_argument("--data-root", type=Path, default=None, help="directory that contains csv/processed")
    parser.add_argument("--pathway-db", default="pathformer", choices=["pathformer", "hallmark", "pathformer+hallmark"])
    args = parser.parse_args()

    unknown = [v for v in args.variants if v not in labels]
    if unknown:
        raise SystemExit(f"Unknown variants {unknown}; choose from {list(labels)}")

    # --- 2) output folder (suffixed with the pathway database when it is not the default) ---
    if args.out_dir is None:
        args.out_dir = out_dir if args.pathway_db == "pathformer" else out_dir.with_name(f"{out_dir.name}_{args.pathway_db.replace('+', '_')}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    summary_path = args.out_dir / "summary.md"

    # --- 3) runtime, and results from earlier runs (finished variants are skipped) ---
    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = json.loads(out_path.read_text()) if out_path.is_file() else {}
    print(f"[{title}] device={device} variants={args.variants} cohorts={args.cohorts}", flush=True)

    # --- 4) every cohort x every variant; save after each finished variant ---
    for cohort_name in [c.upper() for c in args.cohorts]:
        cohort = load_cohort(cohort_name, args.data_root, args.pathway_db)
        results.setdefault(cohort_name, {})
        for name in args.variants:
            if name in results[cohort_name]:
                print(f"[SKIP {cohort_name} {name}] {_cell(results, name, cohort_name, 'f1_macro')}", flush=True)
                continue
            train_cfg = train_config(name, cohort) if train_config else cohort.cfg
            results[cohort_name][name] = run_variant(name, cohort, build_model, train_cfg, device)
            out_path.write_text(json.dumps(results, indent=2))
            summary_path.write_text(format_markdown(title, results, labels))
            print(f"[DONE {cohort_name} {name}] F1={_cell(results, name, cohort_name, 'f1_macro')}", flush=True)

    # --- 5) final table ---
    summary = format_markdown(title, results, labels)
    summary_path.write_text(summary)
    print(summary, flush=True)
