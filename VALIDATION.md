# Release validation (local)

These are local checks of the released code, not an official leaderboard result.

Date: 2026-12-23. Environment: Windows, Python 3.10 (embedded), BALROG evaluation
checkout (`balrog-ai/BALROG` source tree with `eval.py`), plus the released support
modules and checkpoints under `agi_general/`.

## Smoke check

- Installed `balrog_agent/` with `python install_agent.py <BALROG checkout>`.
- Set `AGI_GENERAL_ROOT` to this repository's `agi_general/` directory.
- Ran official `eval.py` with:
  - `agent.type=learned_official_replay_scale16_timeout64`
  - `client.client_name=openai`, `client.model_id=dummy`
  - `envs.names=babyai`, `tasks.babyai_tasks=[BabyAI-MixedTrainLocal-v0/open]`
  - `eval.num_workers=1`, `eval.save_images=False`, `eval.save_trajectories=True`
- 3 episodes: **3/3 (100.00%)**.

## 100-episode open check

- Same command with `eval.num_episodes.babyai=100`.
- Result: **100/100 (100.00% +/- 0.00%)** on BabyAI open.
- Elapsed: 423 s.

This is consistent with the PR #21 candidate's local evaluator statement
(BabyAI open 100/100 in the 500-episode local run). It is not a new official
evaluation and does not imply maintainer review, merge, verification, or
leaderboard acceptance. The BABYAI seeds are derived from process/time in
BALROG, so exact per-episode results are not reproducible; the aggregate is the
check here.

## 500-episode open check

- Same command with `eval.num_episodes.babyai=500`.
- Result: **500/500 (100.00% +/- 0.00%)** on BabyAI open; average steps 36.014.
- 500 CSV + 502 JSON logs; elapsed 1992.7 s.
- This extends the 100-episode open check; it is still an open-only subset and
  not the six-environment PR candidate.

## PR 5-task BabyAI mix check

- Tasks used in the PR #21 BabyAI logs (100 episodes per task, 500 total):
  `BabyAI-MixedTrainLocal-v0/goto`, `open`, `pickup`,
  `pick_up_seq_go_to`, `putnext`.
- Command: `eval.num_episodes.babyai=100` with that five-task list.
- Result: **98.00% +/- 0.63**, average steps 16.784, elapsed 950.9 s.
  - per task: goto 100%, open 100%, pickup 90%, pick_up_seq_go_to 100%,
    putnext 100%.
- PR #21's recorded BabyAI logs: 98.4% +/- 0.56 (goto 98%, open 100%,
  pickup 94%, pick_up_seq_go_to 100%, putnext 100%). The released files
  reproduce the submitted BabyAI mix within sampling error (2-episode
  difference), but not exactly; BALROG derives episode seeds from
  process/time. This is not the six-environment candidate and is not an
  official leaderboard result.

The test used the public files in this repository, with no access to the
original project paths (`D:\XDLSpro\projects\agi_general`) except to build this
release stage before publication.

## Six-environment full candidate check

- Using the released `balrog_agent/` and `agi_general/` from this repository, the
  official local `eval.py` was run for all six environments in the PR #21
  candidate (local BALROG test tree and environment dependencies).
- BabyAI: **98.0% +/- 0.63** (500 episodes, 5 tasks x 100; see above).
- Non-BabyAI (episodes): babaisai 0.0% (120), crafter 0.0% (10),
  minihack 0.0% (40), nle 0.0% (5), textworld 0.0% (30). These five results
  match the submitted PR logs exactly (all 0.0%); the released agent has no
  trained non-BabyAI policy.
- Total: 705 episodes. Equal-environment average: **16.33%**, versus the PR
  #21 logs' 16.4%. The small difference is the BabyAI sampling difference
  (98.0% vs 98.4%); the other five environments match exactly. This is a close
  local reproduction of the six-environment candidate, not an exact rerun,
  and not a leaderboard or verified result.
