# -*- coding: utf-8 -*-
"""GI-317: state predictor v2 with BCE map loss + separate continuous head.

GI-314's MSE predictor collapsed on the sparse 343-dim map (low MSE, policy 13/60).
This version:
  - map (343 cells): BCEWithLogitsLoss with positive class weight;
  - target/frontier/carrying (7 dims): separate MSE head;
  - policy sees raw history + predicted map probabilities/continuous state.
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
for p in (ROOT / "gi314", ROOT / "gi313", ROOT / "gi311", ROOT / "gi310", ROOT / "gi308",
          ROOT / "gi307", ROOT / "gi102", ROOT / "gi101", ROOT / "gi439", ROOT / "gi69", ROOT / "gi38"):
    sys.path.insert(0, str(p))
import belief_bc  # noqa: E402
from belief_bc import ACTION_CLASS, CLASS_ACTIONS, train  # noqa: E402
import belief_frontier as BF  # noqa: E402
from history_policy import feat_hist, K  # noqa: E402
from self_planner import DIRS  # noqa: E402
from learned_state_interaction import state_vec  # noqa: E402

OUT = ROOT / "gi459"
OUT.mkdir(parents=True, exist_ok=True)
MAP_DIM = 343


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


class StatePredictorV2(nn.Module):
    def __init__(self, din):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(din, 2048), nn.ReLU(),
                                      nn.Linear(2048, 2048), nn.ReLU())
        self.map_head = nn.Linear(2048, MAP_DIM)
        self.cont_head = nn.Linear(2048, 7)

    def forward(self, x):
        z = self.backbone(x)
        return self.map_head(z), self.cont_head(z)


def train_predictor(X, S, epochs=30):
    torch.manual_seed(0)
    m = StatePredictorV2(X.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    # current target/map occurrence is sparse; keep positive cells learnable
    pos_weight = torch.tensor(5.0)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    mse = nn.MSELoss()
    idx = np.random.RandomState(0).permutation(len(X))
    split = int(len(X) * 0.85)
    tr, va = idx[:split], idx[split:]
    for epoch in range(epochs):
        m.train()
        for i in range(0, len(tr), 256):
            b = tr[i:i + 256]
            xb = torch.tensor(X[b])
            mb = torch.tensor(S[b, :MAP_DIM])
            cb = torch.tensor(S[b, MAP_DIM:])
            opt.zero_grad()
            logits, cont = m(xb)
            loss = bce(logits, mb) + mse(cont, cb)
            loss.backward(); opt.step()
        if epoch in (0, 9, 19):
            print("predictor_v2_epoch", epoch, "loss", float(loss), flush=True)
    m.eval()
    with torch.no_grad():
        xv = torch.tensor(X[va])
        logits, cont = m(xv)
        pred = (torch.sigmoid(logits) > 0.5).float()
        tv = torch.tensor(S[va, :MAP_DIM])
        tp = float((pred * tv).sum()); fp = float((pred * (1 - tv)).sum()); fn = float(((1 - pred) * tv).sum())
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-9)
        acc = float((pred == tv).float().mean())
        cont_mse = float(mse(cont, torch.tensor(S[va, MAP_DIM:])))
    print("val_map_acc", acc, "val_map_f1", f1, "val_cont_mse", cont_mse, flush=True)
    return m, {"map_acc": acc, "map_f1": f1, "cont_mse": cont_mse}


def featurize(m, X):
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            logits, cont = m(torch.tensor(X[i:i + 1024]))
            outs.append(torch.cat([torch.sigmoid(logits), cont], dim=1).numpy())
    return np.concatenate(outs, axis=0)


def rollout(model, sp, env_id, seed, collect_labels=False):
    env = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    agent = belief_bc.MapAgent(obs["mission"])
    frames, acts, extra = [], [], []
    ok = False
    for _ in range(300):
        frames.append(obs["image"].astype(np.float32) / 5.0)
        raw = feat_hist(frames, acts, obs["mission"], obs["direction"])
        ps = featurize(sp, raw[None, :])[0]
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
    print(f"train_seeds=0-149 samples={len(Xraw)}", flush=True)
    sp, metrics = train_predictor(Xraw, S, epochs=30)
    torch.save(sp.state_dict(), OUT / "state_predictor_v2.pt")
    X = np.concatenate([Xraw, featurize(sp, Xraw)], axis=1)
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
    torch.save(model.state_dict(), OUT / "policy_seed1.pt")
    third_rows = []
    for env_id in BF.ENVS:
        ok = 0
        for seed in range(210, 240):
            s, _ = rollout(model, sp, env_id, seed, False)
            ok += int(s)
        third_rows.append({"env_id": env_id, "success": ok})
    rows = []
    for env_id in BF.ENVS:
        ok = 0
        for seed in range(150, 180):
            s, _ = rollout(model, sp, env_id, seed, False)
            ok += int(s)
        rows.append({"env_id": env_id, "success": ok})
    new_rows = []
    for env_id in BF.ENVS:
        ok = 0
        for seed in range(180, 210):
            s, _ = rollout(model, sp, env_id, seed, False)
            ok += int(s)
        new_rows.append({"env_id": env_id, "success": ok})
    out = {
        "experiment": "GI-317 learned state predictor v2 (BCE map + continuous head)",
        "K": K,
        "feature_dim": int(X.shape[1]),
        "predictor_metrics": metrics,
        "train_seeds": "0-149 (initial collect), DAgger 0-99",
        "eval_seeds": "150-179",
        "leakage_free": True,
        "note": "hand map used only as predictor target; policy input is raw history + predicted state",
        "baseline_gi314_learned_state": {"success": 13, "total": 60},
        "baseline_gi311_map_free": {"success": 20, "total": 60},
        "baseline_gi308_ego_map": {"success": 34, "total": 60},
        "baseline_gi316_oracle_state": {"success": 47, "total": 60},
        "total": 60, "success": sum(r["success"] for r in rows),
        "envs": rows, "new_eval_seeds": "180-209",
        "new_success": sum(r["success"] for r in new_rows), "new_envs": new_rows,
        "third_eval_seeds": "210-239",
        "third_success": sum(r["success"] for r in third_rows), "third_envs": third_rows,
        "history": history,
    }
    (OUT / "state_v2_interaction_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
