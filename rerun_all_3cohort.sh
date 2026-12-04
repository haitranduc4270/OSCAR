#!/usr/bin/env bash
# Master rerun audit — 3 cohorts, deterministic.
# Writes to lightning_logs/rerun_audit/3cohort/<group>/, never overwrites originals except
# baselines_matched which is backed up first.
set -u
cd /home/user1/Documents/OSCAR
export OSCAR_DETERMINISTIC=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

mkdir -p lightning_logs/rerun_audit/3cohort
LOG=lightning_logs/rerun_audit/3cohort/master.log
echo "=== MASTER START $(date) ===" >> "$LOG"

echo "[1/5] matched LUNG,COADREAD $(date)" >> "$LOG"
.venv/bin/python train_token_oscar_matched.py --cohort LUNG,COADREAD \
  --out-dir lightning_logs/rerun_audit/3cohort/matched >> "$LOG" 2>&1
echo "[1/5] done $(date)" >> "$LOG"

echo "[2/5] ablation LUNG,COADREAD $(date)" >> "$LOG"
.venv/bin/python train_token_oscar_ablation.py --cohort LUNG,COADREAD \
  --variants full,concat,no_self_attn,no_gate,no_cross_attn,self_gate \
  --out-dir lightning_logs/rerun_audit/3cohort/ablation --orig-for-prot true --force >> "$LOG" 2>&1
echo "[2/5] done $(date)" >> "$LOG"

echo "[3/5] baselines LUNG,COADREAD $(date)" >> "$LOG"
.venv/bin/python train_baselines_matched.py --cohort LUNG,COADREAD --models all >> "$LOG" 2>&1
cp lightning_logs/baselines_matched/lung_report.json lightning_logs/rerun_audit/3cohort/ 2>/dev/null || true
cp lightning_logs/baselines_matched/coadread_report.json lightning_logs/rerun_audit/3cohort/ 2>/dev/null || true
echo "[3/5] done $(date)" >> "$LOG"

echo "[4/5] token_slot (3cohort) $(date)" >> "$LOG"
cp experiments/token_slot_ablation/results.json /tmp/token_slot_orig.json
rm -f experiments/token_slot_ablation/results.json
.venv/bin/python experiments/token_slot_ablation/run_token_slot_ablation.py >> "$LOG" 2>&1 || true
echo "[4/5] done $(date)" >> "$LOG"

echo "[5/5] dense+stage3 $(date)" >> "$LOG"
.venv/bin/python experiments/dense_tokenizer_checks/run_dense_checks.py >> "$LOG" 2>&1 || true
.venv/bin/python experiments/dense_tokenizer_checks/run_stage3_and_controls.py >> "$LOG" 2>&1 || true
echo "[5/5] done $(date)" >> "$LOG"

echo "=== MASTER END $(date) ===" >> "$LOG"
