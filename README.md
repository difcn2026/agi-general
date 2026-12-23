# AGI General — BabyAI learned policy + disclosed POV fallback

This repository is the **agent-code and checkpoint release** for the AGI General
BALROG submission candidate (PR #21 in `balrog-ai/experiments`). It contains the
code and weights needed to reproduce the BabyAI learned-policy behaviour used in
the submission's `learned_official_replay_scale16_timeout64` agent type.

**Scope and honesty boundary**

- This is a **narrow BabyAI policy**, not a complete planner, not general AGI, and
  not an accepted leaderboard entry.
- Only BabyAI has a learned component. BabaIsAI, Crafter, MiniHack, NLE and
  TextWorld contain no trained component in the submitted candidate (they use the
  constant `wait` action, matching the official dummy agent; where invalid the
  evaluator substitutes the environment default action). Their 0.00% results are
  formatting/compilation baselines, not evidence of learning.
- The submitted agent is a **hybrid**: a learned replay-16 policy on supported
  single-instruction BabyAI missions, with a disclosed hand-coded POV map fallback
  for other missions. Open missions use the learned policy for at most 64 actions,
  then switch to the fallback (GI-678). This is an interaction guard, not a
  learned improvement.
- PR #21 is open, unmerged, unverified, with 0 reviews at the time of writing.
  Nothing here implies leaderboard acceptance.

## What is being released

- `agi_general/gi459/reproduce_v18.py` etc.: the original inference/support modules
  used by the candidate (feature history, state predictor v2, policy, POV decode,
  POV map fallback, MiniGrid fork).
- Checkpoints (kept at their original relative paths):
  - `agi_general/gi467/state_predictor_v2.pt`
  - `agi_general/gi467/policy_seed1.pt` (base policy; head contract unchanged)
  - `agi_general/gi470/pickup_head_v22.pt`
  - `agi_general/gi506/policy_replay_scale16.pt`
  - POV/feature pickles: `agi_general/gi169/pov_decoder_transpose.pkl`,
    `agi_general/gi169/pov_tile_lookup.pkl`, `agi_general/gi87/forward_model_all.pkl`,
    `agi_general/gi86/forward_model.pkl`
- `agi_general/gi155/Minigrid-master` is the MiniGrid/BabyAI fork used by the
  evaluator (upstream MIT license included in that directory).
- `balrog_agent/custom.py` and `balrog_agent/learned.py`: the custom BALROG agent
  wrapper, patched only for portable root discovery; it is installed into new
  module names and does not overwrite BALROG's original agent modules.
  `learned.py` retains legacy development variants; only
  `learned_official_replay_scale16` and `learned_official_replay_scale16_timeout64`
  are supported by this release and only their checkpoints are shipped.

## Install into BALROG

Tested against the BALROG evaluation checkout used for the local submission
(`balrog-ai/BALROG`, `eval.py`). Use a Python 3.10 environment matching BALROG's
installation instructions (see the BALROG README). This repository does not
redistribute BALROG itself; install BALROG separately and use its environment.

```bash
git clone https://github.com/balrog-ai/BALROG.git
cd BALROG
pip install -e .
balrog-post-install
cd /path/to/this/repository
python install_agent.py /path/to/BALROG
```

Set the data root for the support modules and install the Python dependencies
used by the agent (if the BALROG environment already has torch, numpy,
gymnasium, Pillow and minigrid, only the environment variable is needed):

```bash
export AGI_GENERAL_ROOT=/path/to/this/repository/agi_general
```

## Reproduce an evaluation (BabyAI open subset example)

From the BALROG checkout:

```bash
AGI_GENERAL_ROOT=/path/to/this/repository/agi_general \
python eval.py \
  agent.type=learned_official_replay_scale16_timeout64 \
  client.client_name=openai client.model_id=dummy \
  eval.num_workers=1 eval.num_episodes.babyai=100 \
  envs.names=babyai tasks.babyai_tasks='[BabyAI-MixedTrainLocal-v0/open]' \
  eval.save_images=False eval.save_trajectories=True \
  eval.output_dir=/path/to/output
```

The submitted six-environment logs use the same agent type; the other five
environments are constant-`wait`/env-default baselines and do not contain a
trained component.

## Local validation

Using only the released files, with `install_agent.py` applied to a local BALROG
checkout, the official `eval.py` open-task subset produced **100/100 open
episodes** (and a 3/3 smoke check). See `VALIDATION.md` for the exact command and
scope. This is a local evaluator check, not official verification or leaderboard
acceptance.

## Independence / provenance

- `balrog_agent/*.py` adapts BALROG's MIT-licensed agent interface; see
  `THIRD_PARTY_NOTICES.md` and the MIT license of the BALROG project.
- The MiniGrid/BabyAI fork keeps its upstream license.
- All other code and checkpoints are the AGI General project's own artifacts.
  Code is released under the MIT License (`LICENSE`).
- No evaluator episode logs, data dumps, or the BALROG repository are included
  here; the PR submission carries the 705-episode logs.

## Known limitations

- The learned policy was trained for BabyAI single-instruction go-to / open /
  pickup missions covered by its state-predictor training distribution.
- The hand-coded POV fallback is deterministic and not learned.
- Reproducing exact BALROG seed-level results is not possible because BALROG
  derives ephemeral seeds from process/time; compare aggregate ranges and
  fixed-seed paired checks instead.
- Supervisor/verifier review and leaderboard acceptance remain open.
