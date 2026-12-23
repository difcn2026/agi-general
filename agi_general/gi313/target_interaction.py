# -*- coding: utf-8 -*-
"""GI-313: Pickup diagnosis via oracle target relative feature.

Adds the MapAgent target location (agent-frame, 3 dims) to GI-311 raw-history
features. This is an oracle ablation, not a final map-free policy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "gi311", ROOT / "gi310", ROOT / "gi308", ROOT / "gi102", ROOT / "gi101",
          ROOT / "gi92", ROOT / "gi69", ROOT / "gi38"):
    sys.path.insert(0, str(p))
import belief_bc  # noqa: E402
from belief_bc import ACTION_CLASS, CLASS_ACTIONS, train  # noqa: E402
import belief_frontier as BF  # noqa: E402
from history_policy import feat_hist, K  # noqa: E402
from self_planner import DIRS  # noqa: E402

OUT = ROOT / "gi313"
OUT.mkdir(parents=True, exist_ok=True)


def target_rel(agent, obs):
    d = int(obs["direction"])
    f = DIRS[d]
    r = DIRS[(d + 1) % 4]
    t = agent._target()
    if t is None:
        return [0.0, 0.0, 0.0]
    dx = t[0] - agent.pos[0]; dy = t[1] - agent.pos[1]
    return [(dx * f[0] + dy * f[1]) / 10.0, (dx * r[0] + dy * r[1]) / 10.0, 1.0]


def feat_target(frames, acts, agent, obs):
    agent._update_view(obs)
    return np.concatenate([feat_hist(frames, acts, obs["mission"], obs["direction"]),
                           np.array(target_rel(agent, obs), dtype=np.float32)])


def collect(train_max=100):
    X, Y = [], []
    for env_id in BF.ENVS:
        for seed in range(0, train_max):
            env = gym.make(env_id, render_mode="rgb_array")
            try:
                obs, _ = env.reset(seed=seed)
                agent = belief_bc.MapAgent(obs["mission"])
                frames, acts = [], []
                for _ in range(300):
                    frames.append(obs["image"].astype(np.float32) / 5.0)
                    f = feat_target(frames, acts, agent, obs)
                    a = agent.act(obs)
                    if a not in ACTION_CLASS:
                        break
                    X.append(f); Y.append(ACTION_CLASS[a])
                    front_ok = agent._front_ok(obs); pd = int(obs["direction"])
                    obs, r, term, trunc, info = env.step(a)
                    acts.append(a)
                    if a == 2 and front_ok:
                        fp = DIRS[pd]
                        agent.pos = (agent.pos[0] + fp[0], agent.pos[1] + fp[1])
                    if a in (0, 1):
                        agent.dir = int(obs["direction"])
                    if term or trunc:
                        break
            except Exception:
                pass
            finally:
                env.close()
    return np.stack(X), np.array(Y, dtype=np.int64)


def rollout(model, env_id, seed, collect_labels=False):
    env = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    agent = belief_bc.MapAgent(obs["mission"])
    frames, acts, extra = [], [], []
    ok = False
    for _ in range(300):
        frames.append(obs["image"].astype(np.float32) / 5.0)
        f = feat_target(frames, acts, agent, obs)
        if collect_labels:
            ea = agent.act(obs)
            if ea in ACTION_CLASS:
                extra.append((f, ACTION_CLASS[ea]))
        with torch.no_grad():
            cls = int(model(torch.tensor(f[None, :])).argmax(1).item())
        a = CLASS_ACTIONS[cls]
        front_ok = agent._front_ok(obs); pd = int(obs["direction"])
        obs, r, term, trunc, info = env.step(a)
        acts.append(a)
        if a == 2 and front_ok:
            fp = DIRS[pd]
            agent.pos = (agent.pos[0] + fp[0], agent.pos[1] + fp[1])
        if a in (0, 1):
            agent.dir = int(obs["direction"])
        if term or trunc:
            ok = r > 0
            break
    env.close()
    return ok, extra


def main():
    X, Y = collect(150)
    print(f"train_seeds=0-149 train_samples={len(X)} feature_dim={X.shape[1]}", flush=True)
    model, acc = train(X, Y)
    history = [{"stage": 0, "samples": len(X), "action_acc": acc}]
    for it in range(1, 3):
        ex_X, ex_Y = [], []
        for env_id in BF.ENVS:
            for seed in range(0, 100):
                _, ex = rollout(model, env_id, seed, True)
                for f, y in ex:
                    ex_X.append(f); ex_Y.append(y)
        X = np.concatenate([X, np.stack(ex_X)])
        Y = np.concatenate([Y, np.array(ex_Y)])
        model, acc = train(X, Y)
        history.append({"stage": it, "samples": len(X), "action_acc": acc})
        print("dagger_stage", it, "samples", len(X), "action_acc", acc, flush=True)
    rows = []
    for env_id in BF.ENVS:
        ok = 0
        for seed in range(150, 180):
            s, _ = rollout(model, env_id, seed, False)
            ok += int(s)
        rows.append({"env_id": env_id, "success": ok})
    out = {
        "experiment": "GI-313 oracle-target ablation on map-free raw-history Pickup/Open",
        "K": K, "feature_dim": int(X.shape[1]),
        "train_seeds": "0-149 (initial collect), DAgger 0-99",
        "eval_seeds": "150-179", "leakage_free": True,
        "note": "oracle target from MapAgent; NOT a map-free final solution",
        "baseline_gi311_map_free": {"success": 20, "total": 60},
        "baseline_gi308_ego_map": {"success": 34, "total": 60},
        "total": 60, "success": sum(r["success"] for r in rows),
        "envs": rows, "history": history,
    }
    (OUT / "oracle_target_interaction_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
