# -*- coding: utf-8 -*-
"""GI-314: learned state predictor for map-free Pickup/Open.

Stage A: train a supervised state predictor from raw history to predict
         (ego_map 343 + ego target 3 + ego frontier 3 + carrying 1).
Stage B: train/evaluate a policy on raw history + PREDICTED state.
Only raw history is available at inference. Hand map is used only as a
supervision target, not as policy input.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "gi313", ROOT / "gi311", ROOT / "gi310", ROOT / "gi308", ROOT / "gi307",
          ROOT / "gi102", ROOT / "gi101", ROOT / "gi92", ROOT / "gi69", ROOT / "gi38"):
    sys.path.insert(0, str(p))
import belief_bc  # noqa: E402
from belief_bc import ACTION_CLASS, CLASS_ACTIONS, train  # noqa: E402
import belief_frontier as BF  # noqa: E402
from history_policy import feat_hist, K  # noqa: E402
from self_planner import DIRS  # noqa: E402
from ego_goto import ego_map  # noqa: E402
from target_interaction import target_rel  # noqa: E402

OUT = ROOT / "gi314"
OUT.mkdir(parents=True, exist_ok=True)


def state_vec(agent, obs):
    agent._update_view(obs)
    d = int(obs["direction"])
    f = DIRS[d]
    r = DIRS[(d + 1) % 4]
    t = agent._target()
    mp = ego_map(agent, f, r, t)
    tr = np.array(target_rel(agent, obs), dtype=np.float32)
    fr_raw = BF.frontier_vec(agent)
    if fr_raw[2]:
        fr = [fr_raw[0] * f[0] + fr_raw[1] * f[1],
              fr_raw[0] * r[0] + fr_raw[1] * r[1], 1.0]
    else:
        fr = [0.0, 0.0, 0.0]
    carry = [1.0 if getattr(agent, "carrying", None) is not None else 0.0]
    return np.concatenate([mp, tr, np.array(fr, dtype=np.float32),
                           np.array(carry, dtype=np.float32)])


def collect(train_max=100):
    X, S, Y = [], [], []
    for env_id in BF.ENVS:
        for seed in range(0, train_max):
            env = gym.make(env_id, render_mode="rgb_array")
            try:
                obs, _ = env.reset(seed=seed)
                agent = belief_bc.MapAgent(obs["mission"])
                frames, acts = [], []
                for _ in range(300):
                    frames.append(obs["image"].astype(np.float32) / 5.0)
                    raw = feat_hist(frames, acts, obs["mission"], obs["direction"])
                    s = state_vec(agent, obs)
                    a = agent.act(obs)
                    if a not in ACTION_CLASS:
                        break
                    X.append(raw); S.append(s); Y.append(ACTION_CLASS[a])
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
    return np.stack(X), np.stack(S), np.array(Y, dtype=np.int64)


class StatePredictor(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, 512), nn.ReLU(),
                                 nn.Linear(512, 512), nn.ReLU(),
                                 nn.Linear(512, dout))

    def forward(self, x):
        return self.net(x)


def train_predictor(X, S, epochs=20):
    torch.manual_seed(0)
    m = StatePredictor(X.shape[1], S.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lossf = nn.MSELoss()
    idx = np.random.RandomState(0).permutation(len(X))
    split = int(len(X) * 0.85)
    tr, va = idx[:split], idx[split:]
    for epoch in range(epochs):
        m.train()
        for i in range(0, len(tr), 256):
            b = tr[i:i + 256]
            xb = torch.tensor(X[b]); sb = torch.tensor(S[b])
            opt.zero_grad(); loss = lossf(m(xb), sb); loss.backward(); opt.step()
        if epoch in (0, 9, 19):
            print("predictor_epoch", epoch, "loss", float(loss), flush=True)
    m.eval()
    with torch.no_grad():
        va_mse = float(lossf(m(torch.tensor(X[va])), torch.tensor(S[va])))
    return m, va_mse


def predict_state(m, raw):
    with torch.no_grad():
        return m(torch.tensor(raw[None, :])).numpy()[0]


def featurize(model, Xraw):
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xraw), 1024):
            preds.append(model(torch.tensor(Xraw[i:i + 1024])).numpy())
    return np.concatenate(preds, axis=0)


def rollout(model, sp, env_id, seed, collect_labels=False):
    env = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    agent = belief_bc.MapAgent(obs["mission"])
    frames, acts, extra = [], [], []
    ok = False
    for _ in range(300):
        frames.append(obs["image"].astype(np.float32) / 5.0)
        raw = feat_hist(frames, acts, obs["mission"], obs["direction"])
        ps = predict_state(sp, raw)
        f = np.concatenate([raw, ps])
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
    Xraw, S, Y = collect(150)
    print(f"train_seeds=0-149 raw_dim={Xraw.shape[1]} state_dim={S.shape[1]} samples={len(Xraw)}", flush=True)
    sp, pred_mse = train_predictor(Xraw, S, epochs=20)
    torch.save(sp.state_dict(), OUT / "state_predictor.pt")
    # policy training set uses predicted state, not teacher state
    P = featurize(sp, Xraw)
    X = np.concatenate([Xraw, P], axis=1)
    model, acc = train(X, Y)
    history = [{"stage": 0, "samples": len(X), "action_acc": acc}]
    for it in range(1, 3):
        ex_X, ex_Y = [], []
        for env_id in BF.ENVS:
            for seed in range(0, 100):
                _, ex = rollout(model, sp, env_id, seed, True)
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
            s, _ = rollout(model, sp, env_id, seed, False)
            ok += int(s)
        rows.append({"env_id": env_id, "success": ok})
    out = {
        "experiment": "GI-314 learned state predictor + policy on raw history",
        "K": K,
        "raw_dim": int(Xraw.shape[1]),
        "state_dim": int(S.shape[1]),
        "policy_dim": int(X.shape[1]),
        "predictor_val_mse": pred_mse,
        "train_seeds": "0-149 (initial collect), DAgger 0-99",
        "eval_seeds": "150-179",
        "leakage_free": True,
        "note": "hand map used only as predictor target; policy input is raw history + predicted state",
        "baseline_gi311_map_free": {"success": 20, "total": 60},
        "baseline_gi313_oracle_target": {"success": 25, "total": 60},
        "baseline_gi308_ego_map": {"success": 34, "total": 60},
        "total": 60, "success": sum(r["success"] for r in rows),
        "envs": rows, "history": history,
    }
    (OUT / "learned_state_interaction_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
