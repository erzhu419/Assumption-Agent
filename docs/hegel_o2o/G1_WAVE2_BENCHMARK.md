# Wave 2 on node007

Run from the worktree root inside the pinned environment with four assigned RTX 2080 Ti cards. Set `MANIFEST` to the frozen TRAIN/DEV-only release, `SFT` to its matching primary `closed_menu_v2` SFT export, and `RUN` to a fresh output directory. Use the same cached NF4 snapshot for every command.

## Smoke

Use separate launches so all four CUDA contexts are recreated. A failed comparison exits nonzero. Keep the default turn limits and drift checks.

```bash
set -euo pipefail
mkdir -p "$RUN"
launch=(torchrun --standalone --nproc-per-node=4 -m)
common=(--protocol closed_menu_v2 --precision fp16 --seed 0 --manifest-path "$MANIFEST")
rl=(--sft-adapter "$SFT" --groups-per-rank 2)
fast=(--decode-batch-size 8 --replay-micro-batch-size 4 --balance-ranks --eval-batch-size 8)

for phase in save resume; do
  "${launch[@]}" hegel_o2o.train_rloo "${common[@]}" "${rl[@]}" "${fast[@]}" \
    --mode ddp-smoke --smoke-phase "$phase" --ckpt-dir "$RUN/smoke"
done
```

Check `smoke/ddp_smoke_report.json` for `passed`, `checkpoint_parity`, `next_step_parity`, `memory_ok` and `max_abs_sampling_replay_logprob_diff`. The maximum across NVML, allocated and reserved peaks must stay below 9,500,000,000 bytes on every card in both phases. The closed-menu warning starts at 0.05 and the default rejection limit is 0.50.

## Timing

Continue in the same Bash session. Each command times the complete launch including model loading and final output. Run the stages independently to separate DEV time from the ten training updates. The two DEV runs use exactly the same adapter.

```bash
for mode in serial batched; do
  micro=1
  eval_size=1
  opts=(--decode-batch-size 1 --replay-micro-batch-size 1)
  if [[ $mode == batched ]]; then
    micro=4
    eval_size=8
    opts=("${fast[@]}")
  fi
  time -p "${launch[@]}" hegel_o2o.train_rloo "${common[@]}" "${rl[@]}" "${opts[@]}" \
    --mode train --updates 10 --save-steps 0 --eval-steps "" --ckpt-dir "$RUN/rl-$mode"
  time -p "${launch[@]}" hegel_o2o.g1_eval "${common[@]}" --arm hegel_o2o --adapter "$SFT" \
    --greedy --eval-batch-size "$eval_size" --output-dir "$RUN/dev-$mode"
  time -p "${launch[@]}" hegel_o2o.train_sft "${common[@]}" --epochs 1 --save-steps 0 \
    --grad-accum-steps 8 --micro-batch-size "$micro" --design-b-weight 0.25 --beta-dpo 0.1 \
    --ckpt-dir "$RUN/sft-$mode"
done
cmp "$RUN/dev-serial/raw_traces.jsonl" "$RUN/dev-batched/raw_traces.jsonl"
cmp "$RUN/dev-serial/eval_summary.json" "$RUN/dev-batched/eval_summary.json"
```

Compare median `real` seconds across repeated runs in fresh directories. Divide serial time by batched time. For a full Wave 1 comparison, run the serial commands from the saved Wave 1 checkout with the new batch flags removed. Wave 2 already uses the fast stop check and paired preference scoring at size one.

Check each rank's `memory` in `rloo_summary.json` and the peak fields in `sft_summary.json`. Record total sampled tokens, overflow counts and maximum replay drift alongside wall time. Size one uses the original global RNG stream. Batched RLOO uses one stream per sibling and balancing can change rank assignment, so exact restart comparisons require matching flags. Inspect any DEV byte difference before accepting the run.

For inline DEV selection use the same `fast` array with the normal training schedule and `--eval-steps 0,16,32,64,128`. Rival training accepts the same controls through `hegel_o2o.train_rivals --arm standard_r1` or `--arm flat_memory` and the corresponding `--stage sft` or `--stage rloo`. Use the matching rival SFT export for RLOO.
