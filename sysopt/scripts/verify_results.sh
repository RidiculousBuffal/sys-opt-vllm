#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# 冻结前完整性检查：关键产物是否齐全、非空。
#   bash scripts/verify_results.sh
set -uo pipefail
cd "$(dirname "$0")/.."

missing=0
check() {
  local p=$1
  if [[ -s "$p" ]]; then
    printf '  OK   %-58s %8s\n' "$p" "$(du -h "$p" | cut -f1)"
  else
    printf '  MISS %-58s\n' "$p"
    missing=$((missing + 1))
  fi
}

echo "[raw runs]"
for r in A1 A3_bound A3x_unbound E1_local E1_remote \
         E2b_clean E2b_contended E2b_isolated_unpinned E2b_isolated_pinned \
         E3_no_offload E3_offload4g S1_prefill S2_decode S4_drift \
         L_S3_offload L_S3_nooffload L_S1_prefill L_S2_decode L_S4_drift \
         R_tight_rr_67 R_tight_prefix_67 R_tight_rr_76 R_tight_prefix_76 \
         R_loose_rr_67 R_loose_prefix_67 \
         P_tp2_c1 P_tp2_c2 P_tp2_c4 P_tp2_c8 P_tp2_c16 \
         P_pp2_c1 P_pp2_c2 P_pp2_c4 P_pp2_c8 P_pp2_c16; do
  check "results/raw/${r}.jsonl"
done

echo "[nsys / ncu]"
for r in NSYS1 S1_prefill S2_decode S4_drift; do
  check "results/nsys/${r}.nsys-rep"
  check "results/nsys/${r}_stats_cuda_gpu_kern_sum.csv"
done
check "results/ncu/NCU1.ncu-rep"
check "results/ncu/NCU2.ncu-rep"

echo "[bundles / AI]"
for b in S1_prefill S2_decode S4_drift S3_NSYS1 S3_A2 S5_E2_clean S5_E2_contended; do
  check "results/bundles/${b}.json"
  check "results/ai/${b}_rule.json"
  check "results/ai/${b}_llm.json"
done

echo "[reports / figures]"
for f in results/reports/step0_1_analysis.md \
         results/reports/e1_e2_analysis.md \
         results/reports/e2b_summary.md \
         results/reports/e3_summary.md \
         results/reports/s1_s2_analysis.md \
         results/reports/s4_drift.md \
         results/reports/kernel_mix.md \
         results/reports/ai_pipeline.md \
         results/reports/data_manifest.md \
         results/reports/lifecycle_budget.md \
         results/reports/routing_analysis.md \
         results/reports/parallel_analysis.md \
         results/reports/p1_kernel_selection.md \
         results/reports/kernel_matrix.md \
         results/reports/splitk_p2.md \
         results/reports/splitk_ab.md \
         results/env_manifest.json \
         report/系统优化课程报告.md \
         report/figures/fig_e3.png \
         report/figures/fig_ttft_cdf.png \
         report/figures/fig_kernel_mix.png \
         report/figures/fig_s4_epoch.png \
         report/figures/fig_lifecycle.png \
         report/figures/fig_routing.png \
         report/figures/fig_parallel.png \
         report/figures/fig_kernel_matrix.png \
         report/figures/fig_splitk_ab.png; do
  check "$f"
done

echo
if (( missing == 0 )); then
  echo "ALL PRESENT"
else
  echo "MISSING: $missing"
  exit 1
fi
