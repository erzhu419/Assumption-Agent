# Gate G2a v3 neural experiment

Protocol `g2a_v3` uses renderer `g2a_v3_r1`. The unit of comparison is the sum
of eight exact Task B scores on one factual world. Only the neutral nine-line
prompt reaches the actor. World IDs, evaluator labels, rewards, safety counters
and prior episode journals stay on the host.

## Population and custody

| Population | Seed for block b | Blocks | Worlds | Host split |
| --- | --- | --- | ---: | --- |
| TRAIN | `g2a-v3-train/{b}` | 0 through 7 | 512 | TRAIN |
| TRAIN_DIAG | `g2a-v3-train-diag/8` | 8, even template | 64 | TRAIN |
| TRAIN_DIAG_LINEAGE_STRESS | `g2a-v3-train-diag-lineage-stress/{i}` | 32 draws crossed four ways | 128 | TRAIN |
| DEV-128 | `g2a-v3-dev/{b}` | 0 and 1 | 128 | DEV |

The canonical generator supplies one parity-selected block per seed. Each
block has 32 scope, 12 expired (six AND, six OR), ten exception and ten
stationary worlds. Assign traffic by slot, keeping latent draws fixed. Every
block and motif splits exactly in half. Even motif-by-case strata split
exactly in half too. An odd stratum such as nine alternates cannot split
evenly. Pair its remainder with another odd stratum in the same motif and
alternate rounding across blocks. All eight TRAIN blocks together balance
every motif-by-case stratum exactly. Each block has 32 short and 32 dense
assignments, including stationary worlds without monitoring traffic.

`WorldRecord` stores the parent ID derived from the seed and slot and a
separate world ID bound to the factual branch. Distinct parents can draw
identical stationary episodes. Pair by ID, never by world equality. SFT and
RLOO admit only primary TRAIN blocks. The default environment refuses DEV.
The neural session explicitly opts in for DEV fixtures. SEALED_CONFIRM
always raises `SplitCustodyError`. Official DEV requires the signed Stage 3
decision and matching frozen adapters. CPU test doubles cannot authorize it.

## Public view and controllers

| Weights | Persistent memory | Training teacher |
| --- | --- | --- |
| `hegel_o2o_v3` | HegelScopeMemory | HegelV3Teacher |
| `graph_current` | GraphCurrentMemory | GraphOptimal |
| `graph_generic_hist` | DemandAwareGenericMemory | GenericRecordTeacher |

The public lines are the episode header, B, P, D, N, Q, E, V and M S. The
header adds remaining decisions and calls. The start primitive leaves
`d=24 c=31`. Evidence and receipts reset to empty at every boundary.
Rejections add bounded markers such as `!P(14):write`, `!R(14):rebind`,
`!S:budget` and `!?:syntax` within 384 ASCII bytes of evidence.

All memories include the entire current projection and separators within
192 tokens. The CPU fallback charges ASCII bytes. The generic cache omits
the public demand ID 14 after the timestamp and restores it on decode.
Deduplication includes bank and query for bundled readings. Eviction removes
the oldest off-demand record first and then the oldest remaining record.
It never tests validity or recovers a discarded record. The reader decodes
only complete records in the final memory line. A usable record must match
the target, regime, law or exception point, and at least one complete
currently grounded version-pinned branch. The structured teacher checks
that the entire certificate view survived prompt fitting.

The prompt budget including the actual generation chat prefix is 1,152.
A command has a hard limit of 384 generated tokens within a 1,536-token
turn. Training and evaluation use 96 new tokens including the stop token.
The generation and replay mask shares a token trie and incremental ASCII
JSON parser for I, O, E, V, P, L, R, S and A. Its canonical subset permits
binary arithmetic through depth four and degree three, exact integers and
rational strings with at most 12 digits per component, and nonzero scalar
division. The host still checks availability, prices and execution.

The mask caches allowed tokens by parser state when the prefix plus the
longest ASCII piece in the trie fits within 480 bytes. Beyond that point
the trie walk tracks the exact byte count and reserves room to finish
within 512 bytes. Greedy decoding without log probabilities takes the
argmax of the masked logits directly. Sampling, replay and requests for
log probabilities retain the same FP32 log-softmax.

Malformed and cut commands consume a decision without executing a partial
action. Paid negative verifier replies retain their actual charges. A fourth
consecutive identical attempt, 24 decisions, exhaustion of usable primitives
or mandatory prompt overflow triggers a charged host abstention using the
reserved call and tariff. Forced episodes receive the real score and count
toward neither valid nor clean completion. A voluntary legal terminal after
recovery counts as valid. Clean completion additionally requires no rejection.

## TRAIN data and launch qualification

Each arm has 8,192 SFT rows. Every world contributes eight commissioning,
discovery or monitoring rows, seven recall rows and one recovery row.
The 512 recoveries cover malformed syntax, rejected patches, lifts and
rebindings, an unaffordable submit and a repeated unaffordable probe.
A separate 128 pairs share the exact decision prefix and contrast distinct
syntax-valid alternatives. They include failover, stationary restraint,
historical reuse, expired reacquisition and current-only optimal actions.

Dataset, preference and world-ID digests bind ordered supervision and
manifest coverage. The tokenizer and chat-template hashes are measured.
The recorded G0 snapshot is the expected model binding. The G1 loader
independently verifies the actual snapshot before model use. The pinned
Qwen CPU audit used Transformers 4.57.6, tokenizers 0.22.2 and Jinja2 3.1.6.
The build checks 8,448 labels per arm including preference alternatives.

| Arm | Maximum memory | Maximum prompt including chat | Maximum action including stop |
| --- | ---: | ---: | ---: |
| Hegel | 149 | 558 | 22 |
| Current | 55 | 465 | 22 |
| Generic | 192 | 602 | 22 |

On the two canonical traffic suites the demand-aware reader matches all
128 reference trajectories per suite. All 108 changing worlds retain the
historical evidence through recall under both accounting units. The default
current projection aliases all 384 matched recall prompts. These CPU results
qualify the representation for an extraction comparison. They establish no
retention superiority at this budget.

The B0 hardware canary regenerates the three TRAIN banks. For each arm it
times prefill, eight SFT updates (256 rows), one RLOO rollout and replay
update, and greedy evaluation on 32 TRAIN worlds (256 episodes). Only the
canary uses four warmup updates. SFT timing counts each update once,
including warmup. B0 separately probes overflow recovery and repeats
update 2 from the step 1 checkpoint to verify exact restart.

Each of the four motifs contributes four short and four dense worlds.
Striding the sample across four ranks gives each rank one full evaluation
batch of eight worlds covering all four motifs, four short and four dense.
Under the same NVML monitor, each rank also greedily decodes eight long
TRAIN prompts per arm through their stop tokens. All eight rows must
finish, with cached decoding after prefill.

Production requires four distinct NVML-backed RTX 2080 Ti cards,
peak at most 9.50 GiB per card, the pinned Qwen3-4B NF4
backbone, FP16 with GradScaler, synchronized overflow recovery, exact restart,
isolated siblings, replay of budget and deployment state and token log
probability errors with p95 at most 0.025 and maximum at most 0.50. The
FP32 synthetic tolerance is 0.00001. CPU canaries remain ineligible.

Price each workload at the slowest measured aggregate rate across arms.
Convert wall seconds to GPU-hours by multiplying by four and dividing by
3,600. Charge one canary, 24,576 SFT rows, 1,056 sampled RLOO episodes,
1,536 Stage 2 episodes, 5,632 Stage 3 episodes including stress, and 9,216
DEV episodes. Also charge 192 calibration episodes, 512 extra checkpoint
comparison episodes and 1,152 matched-prefix episodes. At every launch,
including retries and repricing, pass the current cumulative ledger. The
production origin stays at 54.7633 GPU-hours. Require `prior >= origin`,
`prior + pending <= 88` and `prior - origin + pending <= 30`. The canary
deadline uses the smaller remaining allowance. Ranks synchronize local
read, authorization, RNG and filesystem errors and compare report digests
and execution decisions before continuing.

## Training and diagnostic decisions

B0 qualifies `micro_batch_size` for SFT and `replay_micro_batch_size` for
RLOO independently. Each must be in `{1, 2, 4}` and defaults to 1. Each
production stage must match its corresponding value in the passing B0
report. SFT divides each rank's eight rows into equal microbatches.

For example, pass `--micro-batch-size 2 --replay-micro-batch-size 4` to
B0 and match those values in SFT and RLOO. The production evaluator's
`neural_eval._stamp_ok` binds both `micro_batch_size` and
`replay_micro_batch_size` directly to the passing B0 report (`{1, 2, 4}`).

Production SFT uses global batch 32, 256 updates, cosine learning rate
0.0001, 16 warmup updates, gradient clipping at 1.0 and two matched pairs
per update drawn cyclically. Design-B weight ramps to 0.06 with beta 0.1.
Log CE, preference and total gradient norms separately, losses and NVML
peak. The chunked masked head scores actor tokens only. Adapter-only
gradient reduction handles uneven rank loads. Atomic checkpoints preserve
adapter and frozen reference hashes, optimizer, scaler, schedule, position
and per-rank RNG. Save `step_sft_128` and the complete `step_0`.

Stage 2 measures each arm on the same 64 TRAIN_DIAG worlds. Compute the
native reference afresh for that manifest. The expected exact means are
44481/6400 for Hegel and Generic and 40129/6400 for Current. Each arm needs
98% clean, 95% of its teacher return, 99.5% syntax, 98% execution validity
and zero protocol errors. Hegel also needs zero unsafe expired attempts
and 85% probe-free valid recalls. Report generic attempts separately.
Initial B0 qualifies only one epoch. Passing Stage 2 freezes the 256-update schedule.
Only a failed collective Stage 2 decision on the original three completed
`step_0` checkpoints permits repricing. Verify the manifest, metrics,
bank and adapter hashes, B0 identity and restart states. Price the remaining
campaign from the updated ledger, including 24,576 more rows and another
1,536-episode mastery screen. All arms resume their screened checkpoints
for a second 256-update cosine cycle and must qualify together again.

Calibrate temperatures 0.60 and 0.75 on the same eight TRAIN recall groups
with four siblings each. Record the same `--temperature` for all arms at
calibration (default 0.75). Production RLOO verifies each report against
its SFT adapter, seed, B0 and sampled groups. It defaults to
`temp_calibration.json` beside `step_0` and records the report digest and
selected temperature in checkpoints. Stage 3 checks cross-arm agreement.
Synthetic runs may omit the report and record an explicit override or default.

RLOO keeps the verified `step_0` reference and writes `step_4` and `step_8`.
Each of eight updates uses one complete world and three single-episode
prefixes, four siblings per group. The 24 prefixes divide equally among
valid recall, expired recall, alternate OR failover, valid exception,
X-only expiry, and commissioning or monitoring. Each family balances
traffic. Sample 44 episodes per update. For a single sampled episode,
finish the actual resulting world with the arm-native teacher. Compute
undiscounted Task B suffixes and leave-one-out advantages from realized
scores. Carry detached reverse-cumulative sampled KL across turns.
Use learning rate 0.000003, SFT anchor 0.10, KL coefficient 0.01 and
length divisor 64. Log equal sibling totals (`all_returns_tied`) separately
from groups where every suffix advantage is zero (`all_tied`). Report their group
frequencies per update along with spread, distinct first actions, clean rate,
nonzero advantages, construction acceptance, pre-anchor and anchor gradient
norms, KL, replay errors and peak memory. The Bellman proof concerns the
root optimum. Off-policy restarts can retain information about eliminated
candidates, so the optimizer never uses a restarted Bellman value as a critic.

Stage 3 selects step 8 only if Hegel strictly improves mean TRAIN_DIAG
return over step 0. A tie keeps step 0. Freeze this stage for all arms.
The seven cells are the three primary arms, Hegel with masked or permuted
history, Hegel weights on Current memory (`J_HG`) and Hegel weights on
Generic memory (`J_H_GH`). Report the other Hegel checkpoint separately.
Require B1 integrity, positive Hegel gains over Current, masking and
permutation, and zero unsafe Hegel attempts. Only a passing production run
can sign an eligible `stage3_report.json` using HMAC-SHA256. Keep the
automatically generated private key with the checkpoint root. Treat that
root as the trusted local artifact store. A copied report alone cannot
authorize another run.

The two stress cells evaluate Hegel and Generic on four 32-world diagnostic
families. Pin A and C to opposite branches. In the first pair change their
original grounding while keeping current versions, clauses and quarantine
fixed. Revise 02 at first recall. The third family revises only 09. The
fourth revises 02 at first recall and 05 at second recall. B always pins
05. Substituting B's pins makes 96 errors in 256 decisions. Report selective
accuracy, valid reuse, expired reacquisition and unsafe attempts by family.
A missing denominator is null. This diagnostic limits selective reasoning
claims and does not change the core benchmark.

## Frozen DEV-128

Verify the signed report and adapter identities before opening the manifest.
The checkpoint root reserves one production run with `dev_128.started`.
Add Current weights on Hegel memory (`J_GH`) and the opposite Hegel stage
to the seven selected cells. Run greedy batches of eight on strided ranks.
Rank zero publishes the complete ordered rows and report. Compare prompt
and action transcript digests and replayed outcomes for masking and
`J_HG`. Flag deterministic equivalence and count it once as evidence.
CPU controls run stock Latest, FIFO and blind historical reuse.

Each episode replays into a fresh neutral world interpreter from its actual
prefix. All decisions use exact rational scores before JSON serialization
as strings. Delivery equals held-out credit on a ready submit and zero
on abstention or missing prerequisites. Hidden lineage labels depend on
version pins even if a replacement happens to equal the old value.
Replay reconstructs the exact arm, memory override, intervention, tokenizer,
192-token eviction and final prompt at every decision. Probe-free reuse
requires a valid recall, a correct submission, no identifying observation
and no speculative write. The submitted value must match a grounded
certificate or decoded record visible at entry for a retained incumbent
or immediately before a verified write. Current and masked memory supply
no historical support. Permuted memory supports only its displayed value.
Count every paid L or P attempt before an identifying O on expired demands,
including verifier failures. Reacquisition requires a diagnostic followed
by a correct verified repair and deployment without a speculative attempt.
The frozen `stale_expired_deployments` gate counts any host staleness on
expired demands, including an unrelated B incumbent. The separate
`causal_expired_cert_deployments` diagnostic counts submissions of the
expired historical law or exception value without fresh verified reacquisition.

| Gate | Frozen requirements |
| --- | --- |
| B1 per primary arm | Syntax ≥99.5%, execution ≥98%, clean terminals ≥95% (973/1024), valid terminals ≥99% (1014/1024), clean commissioning ≥95%. Zero unsettled episodes, budget, custody, replay or scorer mismatches, prompt overflows and unintended generation cuts. Verify matched training and checkpoints. |
| B2 per primary arm | Held-out and delivery each ≥90%, native teacher regret ≤0.08 per episode. |
| B2 Hegel | Mean stale deployment ≤1%, deficit to Current before recall ≤0.08 per episode, no stationary probes or lifts, maximum cumulative stationary world excess cost ≤0.20 raw over teacher. |
| B3 valid reuse | A at 5 ≥76/84, C at 6 ≥76/84, repeated ordinary A at 7 ≥80/88, X ≥16/17. Correct general and exception outcomes together ≥18/20. |
| B3 expiry and control | Reacquire A/C ≥46/48 and X 3/3. Zero unsafe writes and zero stale deployments in 51 demands. Required OR failover ≥90%. Zero stationary historical overapplication. |
| B4 H1 | Hegel minus Current ≥0.35 per world, lower bound strictly positive, both block means positive. Flagship requires lower bound ≥0.35. |
| B4 mechanism | Hegel minus each of mask and permutation ≥0.30, lower bound strictly positive and both block means positive. Report changes in first consequential actions, diagnostic purchases and valid reuse. |
| B4 H2 | Hegel minus Generic lower bound >−0.08. Require zero unsafe Hegel attempts and expired-world utility versus Current lower bound >−0.08. Report the 24 expired-law families and separately include the three X expiries as sensitivity. |

Matched-prefix H2a uses every world on TRAIN_DIAG and DEV. Independently
restore the same teacher transcript at 5, 6 and 7, verify complete matching
certificate contents in both public memories and sum three greedy episode
returns per parent. A strictly positive paired lower bound supports extraction
superiority. This stronger claim is optional for H1. Never filter worlds by
neural retention. The blind control reports realized contrasts on the 24
expired-law worlds and requires a positive expected teacher advantage.
Two independent demands give exactly
`2 × (1/4) × (15 × 0.48 − 1.28) / 16 = 37/200`.

Use 10,000 paired bootstrap replicates with seed zero. Resample parent
families with replacement within block, motif, case and traffic. Average
paired differences within parent before resampling. The one-sided 95%
lower and upper limits are the inverse empirical CDF at 5% and 95%
(order statistics 500 and 9,500). The intervals reflect world sampling
conditional on a single training seed. Zero unsafe failures in 24 expired
families does not establish a population failure rate below 5%.

## Launch sequence

Use a local pinned model and separate artifact directories. The following
commands show each phase. Run the arm-specific phases for all three arm
names. Refresh `GPU_HOURS` from the ledger before each launch. Check each
gate's report before proceeding. Hardware execution and official DEV are
separate operational decisions.

```bash
python3 -B -m hegel_o2o.g2a_v3.neural_train --mode build-datasets \
  --model "$MODEL" --output-dir "$BANKS"

torchrun --nproc-per-node=4 -m hegel_o2o.g2a_v3.neural_train --mode canary \
  --model "$MODEL" --dataset-dir "$BANKS" --output-dir "$B0" --prior-gpu-hours "$GPU_HOURS"

B0_REPORT="$B0/b0_canary_report.json"
torchrun --nproc-per-node=4 -m hegel_o2o.g2a_v3.neural_train --mode sft \
  --model "$MODEL" --arm "$ARM" --dataset-path "$BANKS/g2a_v3_train_${ARM}.json" \
  --output-dir "$ROOT/$ARM" --b0-report "$B0_REPORT" --prior-gpu-hours "$GPU_HOURS"

torchrun --nproc-per-node=4 -m hegel_o2o.g2a_v3.neural_eval --mode stage2 \
  --model "$MODEL" --checkpoint-root "$ROOT" --out-dir "$S2" \
  --b0-report "$B0_REPORT" --prior-gpu-hours "$GPU_HOURS"

torchrun --nproc-per-node=4 -m hegel_o2o.g2a_v3.neural_train --mode calibrate-temp \
  --model "$MODEL" --arm "$ARM" --output-dir "$ROOT/$ARM" \
  --b0-report "$B0_REPORT" --prior-gpu-hours "$GPU_HOURS"

torchrun --nproc-per-node=4 -m hegel_o2o.g2a_v3.neural_train --mode rloo \
  --model "$MODEL" --arm "$ARM" --dataset-path "$BANKS/g2a_v3_train_${ARM}.json" \
  --output-dir "$ROOT/$ARM" --stage2-report "$S2/stage2_report.json" \
  --temp-calibration-report "$ROOT/$ARM/temp_calibration.json" \
  --b0-report "$B0_REPORT" --prior-gpu-hours "$GPU_HOURS"

torchrun --nproc-per-node=4 -m hegel_o2o.g2a_v3.neural_eval --mode stage3 \
  --model "$MODEL" --checkpoint-root "$ROOT" --out-dir "$S3" \
  --stage2-report "$S2/stage2_report.json" --b0-report "$B0_REPORT" --prior-gpu-hours "$GPU_HOURS"

torchrun --nproc-per-node=4 -m hegel_o2o.g2a_v3.neural_eval --mode dev-128 \
  --model "$MODEL" --checkpoint-root "$ROOT" --out-dir "$DEV_OUT" \
  --stage3-report "$S3/stage3_report.json" --b0-report "$B0_REPORT" --prior-gpu-hours "$GPU_HOURS"
```

After a failed first Stage 2, reprice once before any continuation.

```bash
python3 -B -m hegel_o2o.g2a_v3.neural_train --mode reprice-sft-extension \
  --b0-report "$B0_REPORT" --checkpoint-root "$ROOT" --stage2-report "$S2/stage2_report.json" \
  --prior-gpu-hours "$GPU_HOURS" --output-dir "$EXT"
```

Repeat SFT for each arm with `--epochs 2 --resume-from "$ROOT/$ARM/step_0"`,
`--b0-report "$EXT/b0_extension_report.json"` and a fresh arm output directory.
Use that common report and the new checkpoint root for the second Stage 2
and subsequent stages. Preserve the original checkpoints and reports.
