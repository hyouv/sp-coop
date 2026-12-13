# Frozen-policy cooperative pretraining

The experiment uses the calibrated V4 u020 policy in the V6 configuration. Its
checkpoint hash and the original simulator source lock are checked on startup.
The actor observes the normal public projections of other seats. The central
critic gets all four inventories. The only learned policy parameters are the
`team_*` modules. Both action decoders and the original Transformer stay frozen.

## Data

The two collectors own alternating 128-game training shards. Each also
collects 64 separate prediction validation games. Within a split the seed
identifies a single game and difficulty. Half of each shard is hard and half
abyss. All four seats use the original teacher throughout, with temperature 1
and the original four-band mask. The learner can begin as soon as the first
training shard is published. It makes three passes over the same data and
shuffles the shard order after the first pass.

The stored inputs are actual decision-time observations and legal action
records. Sampling keeps the first decision per seat, round, phase and kind,
plus a 10% sample of subsequent decisions in the group. The draw is independent
of the action taken. Combat records supply targets only. The probability of
a clean defense refers to personal combat before joint defense. Loss uses
billed LP capped at the remaining individual LP. The saved label means no
LP charged across the team, conditional on joint defense actually occurring.
The four output slots start at the acting player and wrap around the table.
Dead seats are masked. Early wipes have zero R10 LP and survivors. Those
targets are masked from R10 onward. Boss damage uses only the R14 health pool.

## Optimization and comparisons

The public head predicts the observing seat's combat outcomes plus joint
outcomes. The private head predicts all seats plus joint outcomes. Only
the public auxiliary loss and the frozen-policy drift penalty can update
the team adapter. The two existing value heads regress complete discounted
Monte Carlo returns with the inherited V6 reward definition. Private losses
use detached actor features. No PPO, advantage weights or entropy bonuses
are used.

For the policy regularizer, let d be student log probability minus teacher
log probability at the sampled legal action. The mean of exp(d) − 1 − d
estimates KL(teacher || student). Layout actions are measured per active
operator step. This estimate can have sampling and numerical error. If either
branch exceeds 0.02 on the prediction validation sample, that shard's adapter
changes are rolled back, its optimizer state is cleared and its rate is halved.
Validation uses the full held-out shard set for published checkpoints and
a fixed 2,048-row subset for intermediate checks. The loss metrics average
masked minibatch losses. They do not estimate match win rates.

The evaluator uses equal numbers of hard and abyss rooms and temperature 0.
It evaluates the initial policy, then the first shard, every tenth shard
and the final pass. It selects on total wins in 256 fixed games, retaining
the previous winner on ties. The selected policy and initial policy are
compared on 512 new rooms. If the initial model stays best, the comparison
reuses its result. All checkpoints use the usual policy loader. The standard
optimizer starts empty for downstream use. Actual auxiliary heads and
optimizer state live under `auxiliary_state`.

## Running on two GPUs

Use the experiment directory, the project Python environment and Node.js on
PATH. The source checkpoint is located relative to the experiment directory.
Use a new run folder for a new configuration. Example commands for the
four concurrent processes follow. Keep one process of each kind per run.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
C=config/coop-aux-m0.json
O=runs/coop_aux_m0_20261213
mkdir -p "$O"
for rank in 0 1; do
    CUDA_VISIBLE_DEVICES=$rank python -u -m layout_rl.aux_data --rank "$rank" --output "$O" --config "$C" >>"$O/collect$rank.log" 2>&1 &
done
CUDA_VISIBLE_DEVICES=0 python -u -m layout_rl.aux_train --output "$O" --config "$C" >>"$O/train.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -u -m layout_rl.aux_eval --output "$O" --config "$C" >>"$O/eval.log" 2>&1 &
wait
```

Run `tail -n 30 -f "$O/summary.log"` to follow one Chinese log in Beijing time.
The trainer writes progress, validation scope, losses, drift and rollback events.
Collectors and gameplay evaluation append progress about once a minute and
record completed shards or results. Gameplay win rates are separate from
prediction errors. Resuming appends to the existing log. To import pre-upgrade
training and gameplay history once, run `python -m layout_rl.aux_log "$O"`
with all writers stopped. This command refuses to overwrite an existing log.

A step in `events.jsonl` corresponds to one training shard, with multiple
optimizer steps. Read the most recent `trained` event for progress when
`status.json` reports a wait for the next shard. Gameplay outputs are stored
as `eval_*.json`, `best.json` and `comparison.json`. The trainer atomically
replaces `last.pt` and preserves each published policy as a hard link.
The collector also publishes completed shards by atomic rename. If interrupted,
restart only the missing processes in the same directory with the same settings.
Remove a deliberate `stop.request` before resuming. The loader reads local
pickle shards and checkpoints created by these commands, so use trusted files.
