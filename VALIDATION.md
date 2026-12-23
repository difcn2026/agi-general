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

The test used the public files in this repository, with no access to the
original project paths (`D:\XDLSpro\projects\agi_general`) except to build this
release stage before publication.
