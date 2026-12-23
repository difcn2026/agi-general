# -*- coding: utf-8 -*-
"""GI-761: train a fully learned B-main behavior-cloning policy on teacher demos."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gi761"))
from bc_common import Policy, episode_inputs, mission_vec, build_vocab  # noqa: E402


def main():
    z = np.load(ROOT / "gi761" / "teacher_demos.npz")
    meta = json.loads((ROOT / "gi761" / "teacher_demos.json").read_text(encoding="utf-8"))
    frames = z["frames"]; dirs = z["dirs"]; acts = z["actions"]
    starts = z["starts"]; lengths = z["lengths"]
    missions = meta["missions"]
    vocab = build_vocab(missions)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(lengths))
    val_n = max(1, len(lengths) // 10)
    val_ids = set(order[:val_n].tolist())
    Xs = []; ys = []; eps = []
    for ei, (st, ln) in enumerate(zip(starts, lengths)):
        st = int(st); ln = int(ln)
        mvec = mission_vec(missions[ei], vocab)
        Xs.append(episode_inputs(frames[st:st + ln], dirs[st:st + ln], acts[st:st + ln], mvec))
        ys.append(acts[st:st + ln].astype(np.int64))
        eps.append(ei)
    X = np.concatenate(Xs, 0)
    Y = np.concatenate(ys, 0)
    episode_of_step = np.concatenate([np.full(len(y), ei, dtype=np.int64) for ei, y in zip(eps, ys)])
    tr = np.array([e not in val_ids for e in episode_of_step])
    va = ~tr
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1); np.random.seed(1)
    model = Policy(len(vocab)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss()
    Xtr = torch.tensor(X[tr], device=dev); Ytr = torch.tensor(Y[tr], device=dev)
    Xva = torch.tensor(X[va], device=dev); Yva = torch.tensor(Y[va], device=dev)
    best = -1.0; best_state = None; hist = []
    for ep in range(30):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(Xtr), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = lossf(model(Xtr[b]), Ytr[b])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            lv = model(Xva); va_acc = float((lv.argmax(1) == Yva).float().mean().item())
            lt = model(Xtr); tr_acc = float((lt.argmax(1) == Ytr).float().mean().item())
        hist.append({"epoch": ep + 1, "train_acc": tr_acc, "val_acc": va_acc})
        if va_acc > best:
            best = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(ep + 1, tr_acc, va_acc, flush=True)
    torch.save(best_state, ROOT / "gi761" / "policy_bc.pt")
    out = {"samples": int(len(X)), "train_samples": int(tr.sum()), "val_samples": int(va.sum()),
           "episodes": int(len(lengths)), "val_episodes": int(len(val_ids)),
           "vocab": vocab, "input_dim": int(X.shape[1]), "best_val_action_acc": best,
           "epochs": 30, "history": hist, "policy": "gi761/policy_bc.pt",
           "note": "fully learned B-main policy from hand-teacher demos; no map/hand parser at inference"}
    (ROOT / "gi761" / "bc_train_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("samples", "episodes", "input_dim", "best_val_action_acc")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
