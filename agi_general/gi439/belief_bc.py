# -*- coding: utf-8 -*-
"""GI-92: learned policy over the hand-built belief map (imitation of MapAgent)."""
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
sys.path.insert(0, str(ROOT / "gi69"))
sys.path.insert(0, str(ROOT / "gi38"))
sys.path.insert(0, str(ROOT / "gi41"))
from map_agent import MapAgent  # noqa: E402
from train_bc import one_hot, OPS, COLORS, TYPES  # noqa: E402
from self_planner import DIRS, parse_task  # noqa: E402

ENVS = ["BabyAI-GoToLocalS6N3-v0", "BabyAI-GoToRedBall-v0",
        "BabyAI-GoToObjMazeS4R2-v0", "BabyAI-GoToObjS6-v1",
        "BabyAI-GoToObjMazeS5-v0"]
OUT = ROOT / "gi92"

def mission_vec(mission):
    try:
        op, color, typ = parse_task(mission)
        cvec = one_hot(color, COLORS)
    except ValueError:
        # Generic "open the door" has no color. Keep the existing feature dimension
        # by encoding uncertainty over all door colors instead of dropping features.
        if mission.strip().lower() == "open the door":
            op, typ = "open", "door"
            # one_hot() includes an extra "unknown" slot; preserve that length.
            cvec = (np.ones(len(COLORS), dtype=np.float32) / len(COLORS)).tolist() + [0.0]
        else:
            raise
    return np.array(one_hot(op, OPS) + cvec + one_hot(typ, TYPES),
                    dtype=np.float32)
CLASS_ACTIONS = [0, 1, 2, 3, 5]
ACTION_CLASS = {a: i for i, a in enumerate(CLASS_ACTIONS)}


def img_vec(image):
    return image.astype(np.float32).reshape(-1) / 5.0


def feat(agent, obs):
    agent._update_view(obs)
    t = agent._target()
    if t is None:
        rel = [0.0, 0.0, 0.0]
    else:
        rel = [(t[0] - agent.pos[0]) / 10.0, (t[1] - agent.pos[1]) / 10.0, 1.0]
    d = int(obs["direction"])
    one = np.zeros(4, dtype=np.float32); one[d] = 1.0
    return np.concatenate([img_vec(obs["image"]), mission_vec(obs["mission"]),
                           one, np.array(rel, dtype=np.float32)])


class Policy(nn.Module):
    def __init__(self, din):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, 256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, 5))

    def forward(self, x):
        return self.net(x)


def collect():
    X, Y = [], []
    for env_id in ENVS:
        for seed in range(0, 150):
            env = gym.make(env_id, render_mode="rgb_array")
            try:
                obs, info = env.reset(seed=seed)
                agent = MapAgent(obs["mission"])
                for _ in range(300):
                    f = feat(agent, obs)
                    a = agent.act(obs)
                    if a not in ACTION_CLASS:
                        break
                    X.append(f); Y.append(ACTION_CLASS[a])
                    front_ok = agent._front_ok(obs)
                    pd = int(obs["direction"])
                    obs, r, term, trunc, info = env.step(a)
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


def train(X, y):
    torch.manual_seed(1)
    model = Policy(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    idx = np.random.RandomState(0).permutation(len(X))
    split = int(len(X) * 0.85)
    tr, va = idx[:split], idx[split:]
    for epoch in range(15):
        model.train()
        for i in range(0, len(tr), 256):
            b = tr[i:i + 256]
            xb = torch.tensor(X[b]); yb = torch.tensor(y[b])
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step()
        if epoch in (0, 5, 10, 14):
            print("epoch", epoch, "loss", float(loss), flush=True)
    model.eval()
    with torch.no_grad():
        acc = float((model(torch.tensor(X[va])).argmax(1).numpy() == y[va]).mean())
    return model, acc


def evaluate(model):
    rows = []
    for env_id in ENVS:
        ok = 0
        for seed in range(100, 130):
            env = gym.make(env_id, render_mode="rgb_array")
            obs, info = env.reset(seed=seed)
            agent = MapAgent(obs["mission"])
            r = 0.0
            for _ in range(600):
                f = feat(agent, obs)
                with torch.no_grad():
                    cls = int(model(torch.tensor(f[None, :])).argmax(1).item())
                a = CLASS_ACTIONS[cls]
                front_ok = agent._front_ok(obs); pd = int(obs["direction"])
                obs, r, term, trunc, info = env.step(a)
                if a == 2 and front_ok:
                    fp = DIRS[pd]
                    agent.pos = (agent.pos[0] + fp[0], agent.pos[1] + fp[1])
                if a in (0, 1):
                    agent.dir = int(obs["direction"])
                if term or trunc:
                    break
            ok += r > 0
            env.close()
        rows.append({"env_id": env_id, "success": ok})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, Y = collect()
    print("samples", len(X), flush=True)
    model, acc = train(X, Y)
    rows = evaluate(model)
    out = {"total": 150, "success": sum(r["success"] for r in rows),
           "envs": rows, "action_acc": acc}
    (OUT / "belief_bc_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
