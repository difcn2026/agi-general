# -*- coding: utf-8 -*-
"""Official BALROG agent: learned v22 predictor/policy + Pickup head, hand-coded fallback.

Learned path runs on single-instruction go-to/open/pick-up missions, where the v22
five-task model has training coverage. Multi-step and PutNext missions fall back to
the existing hand-coded POV map agent. This is a hybrid agent, not a complete learner.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("AGI_GENERAL_ROOT", "")).resolve()
for _p in (ROOT / "gi439", ROOT / "gi456", ROOT / "gi459", ROOT / "gi467", ROOT / "gi470"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

from .agi_general_custom import ACTIONS, CustomAgent, LLMResponse, decode  # noqa: E402

_CACHE = None
_CACHE_OFFICIAL = None
_CACHE_OFFICIAL_V2 = None
_CACHE_TEACHER200 = None
_CACHE_SOUP = None
_CACHE_SOUP025 = None
_CACHE_SOUP075 = None
_CACHE_V22V27 = None
_CACHE_REPLAY = None
_CACHE_REPLAY_SCALE = None
_CACHE_REPLAY_SCALE8 = None
_CACHE_REPLAY_SCALE16 = None
_CACHE_REPLAY_SCALE32 = None
_CACHE_CARRY_GOTO = None
_CACHE_CARRY_GOTO_SCALE = None
_CACHE_CARRY_GOTO_600 = None
_CACHE_CARRY_SOUP = None
_CACHE_SEQCARRY_STATE = None
_CACHE_SEQCARRY_STATE_DAGGER = None
_CACHE_SEQCARRY_SPATIAL = None
_CACHE_CARRY_SOUP3 = None
_CACHE_CARRY_DAGGER = None
_CACHE_CARRY_DAGGER_AGG = None
_CACHE_SOUP1632 = None
_CACHE_ENS3 = None
_CACHE_CARRY_ENS = None
_CACHE_DROP_HEAD = None
_CACHE_GENERIC = None


class _EnsemblePolicy(torch.nn.Module):
    def __init__(self, policies):
        super().__init__()
        self.policies = torch.nn.ModuleList(policies)

    def forward(self, x):
        return torch.stack([p(x) for p in self.policies], dim=0).mean(dim=0)


def _load():
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    spec = importlib.util.spec_from_file_location("gi459_v18_balrog", ROOT / "gi459" / "reproduce_v18.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    st = torch.load(ROOT / "gi467" / "state_predictor_v2.pt", map_location="cpu")
    sp = mod.StatePredictorV2(st["backbone.0.weight"].shape[1])
    sp.load_state_dict(st)
    sp.eval()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi467" / "policy_seed1.pt", map_location="cpu"))
    policy.eval()

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(3424, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1))

        def forward(self, x):
            return self.net(x).squeeze(-1)

    head = Head()
    head.load_state_dict(torch.load(ROOT / "gi470" / "pickup_head_v22.pt", map_location="cpu"))
    head.eval()
    _CACHE = (mod, sp, policy, head)
    return _CACHE


def _load_official():
    global _CACHE_OFFICIAL
    if _CACHE_OFFICIAL is not None:
        return _CACHE_OFFICIAL
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi480" / "policy_official.pt", map_location="cpu"))
    policy.eval()
    _CACHE_OFFICIAL = (mod, sp, policy, head)
    return _CACHE_OFFICIAL


def _load_official_v2():
    global _CACHE_OFFICIAL_V2
    if _CACHE_OFFICIAL_V2 is not None:
        return _CACHE_OFFICIAL_V2
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi485" / "policy_official_v2.pt", map_location="cpu"))
    policy.eval()
    _CACHE_OFFICIAL_V2 = (mod, sp, policy, head)
    return _CACHE_OFFICIAL_V2


def _load_teacher200():
    global _CACHE_TEACHER200
    if _CACHE_TEACHER200 is not None:
        return _CACHE_TEACHER200
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi486" / "policy_teacher200.pt", map_location="cpu"))
    policy.eval()
    _CACHE_TEACHER200 = (mod, sp, policy, head)
    return _CACHE_TEACHER200


def _load_soup():
    global _CACHE_SOUP
    if _CACHE_SOUP is not None:
        return _CACHE_SOUP
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi489" / "policy_soup.pt", map_location="cpu"))
    policy.eval()
    _CACHE_SOUP = (mod, sp, policy, head)
    return _CACHE_SOUP


def _load_soup025():
    global _CACHE_SOUP025
    if _CACHE_SOUP025 is not None:
        return _CACHE_SOUP025
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi492" / "policy_soup_025.pt", map_location="cpu"))
    policy.eval()
    _CACHE_SOUP025 = (mod, sp, policy, head)
    return _CACHE_SOUP025


def _load_soup075():
    global _CACHE_SOUP075
    if _CACHE_SOUP075 is not None:
        return _CACHE_SOUP075
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi492" / "policy_soup_075.pt", map_location="cpu"))
    policy.eval()
    _CACHE_SOUP075 = (mod, sp, policy, head)
    return _CACHE_SOUP075


def _load_v22v27():
    global _CACHE_V22V27
    if _CACHE_V22V27 is not None:
        return _CACHE_V22V27
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi497" / "policy_v22v27.pt", map_location="cpu"))
    policy.eval()
    _CACHE_V22V27 = (mod, sp, policy, head)
    return _CACHE_V22V27


def _load_replay():
    global _CACHE_REPLAY
    if _CACHE_REPLAY is not None:
        return _CACHE_REPLAY
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi498" / "policy_replay.pt", map_location="cpu"))
    policy.eval()
    _CACHE_REPLAY = (mod, sp, policy, head)
    return _CACHE_REPLAY


def _load_replay_scale():
    global _CACHE_REPLAY_SCALE
    if _CACHE_REPLAY_SCALE is not None:
        return _CACHE_REPLAY_SCALE
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi499" / "policy_replay_scale.pt", map_location="cpu"))
    policy.eval()
    _CACHE_REPLAY_SCALE = (mod, sp, policy, head)
    return _CACHE_REPLAY_SCALE


def _load_replay_scale8():
    global _CACHE_REPLAY_SCALE8
    if _CACHE_REPLAY_SCALE8 is not None:
        return _CACHE_REPLAY_SCALE8
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi500" / "policy_replay_scale8.pt", map_location="cpu"))
    policy.eval()
    _CACHE_REPLAY_SCALE8 = (mod, sp, policy, head)
    return _CACHE_REPLAY_SCALE8


def _load_replay_scale16():
    global _CACHE_REPLAY_SCALE16
    if _CACHE_REPLAY_SCALE16 is not None:
        return _CACHE_REPLAY_SCALE16
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi506" / "policy_replay_scale16.pt", map_location="cpu"))
    policy.eval()
    _CACHE_REPLAY_SCALE16 = (mod, sp, policy, head)
    return _CACHE_REPLAY_SCALE16


def _load_replay_scale32():
    global _CACHE_REPLAY_SCALE32
    if _CACHE_REPLAY_SCALE32 is not None:
        return _CACHE_REPLAY_SCALE32
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi511" / "policy_replay_scale32.pt", map_location="cpu"))
    policy.eval()
    _CACHE_REPLAY_SCALE32 = (mod, sp, policy, head)
    return _CACHE_REPLAY_SCALE32


def _load_carry_goto():
    global _CACHE_CARRY_GOTO
    if _CACHE_CARRY_GOTO is not None:
        return _CACHE_CARRY_GOTO
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi515" / "policy_carry_goto.pt", map_location="cpu"))
    policy.eval()
    _CACHE_CARRY_GOTO = (mod, sp, policy, head)
    return _CACHE_CARRY_GOTO


def _load_carry_goto_scale():
    global _CACHE_CARRY_GOTO_SCALE
    if _CACHE_CARRY_GOTO_SCALE is not None:
        return _CACHE_CARRY_GOTO_SCALE
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi516" / "policy_carry_goto_scale.pt", map_location="cpu"))
    policy.eval()
    _CACHE_CARRY_GOTO_SCALE = (mod, sp, policy, head)
    return _CACHE_CARRY_GOTO_SCALE


def _load_carry_goto_600():
    global _CACHE_CARRY_GOTO_600
    if _CACHE_CARRY_GOTO_600 is not None:
        return _CACHE_CARRY_GOTO_600
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi517" / "policy_carry_goto_600.pt", map_location="cpu"))
    policy.eval()
    _CACHE_CARRY_GOTO_600 = (mod, sp, policy, head)
    return _CACHE_CARRY_GOTO_600


def _load_seqcarry_spatial():
    global _CACHE_SEQCARRY_SPATIAL
    if _CACHE_SEQCARRY_SPATIAL is not None:
        return _CACHE_SEQCARRY_SPATIAL
    import importlib.util
    mod, _, _, head = _load()
    st = torch.load(ROOT / "gi606" / "state_predictor_seqcarry.pt", map_location="cpu")
    sp = mod.StatePredictorV2(st["backbone.0.weight"].shape[1])
    sp.load_state_dict(st); sp.eval()
    spec = importlib.util.spec_from_file_location("gi615_spatial_policy", ROOT / "gi615" / "spatial_policy.py")
    pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
    policy = pm.SpatialCarryPolicy()
    policy.load_state_dict(torch.load(ROOT / "gi615" / "policy_carry_spatial.pt", map_location="cpu"))
    policy.eval()
    _CACHE_SEQCARRY_SPATIAL = (mod, sp, policy, head)
    return _CACHE_SEQCARRY_SPATIAL


def _load_seqcarry_state_dagger():
    global _CACHE_SEQCARRY_STATE_DAGGER
    if _CACHE_SEQCARRY_STATE_DAGGER is not None:
        return _CACHE_SEQCARRY_STATE_DAGGER
    mod, _, _, head = _load()
    st = torch.load(ROOT / "gi606" / "state_predictor_seqcarry.pt", map_location="cpu")
    sp = mod.StatePredictorV2(st["backbone.0.weight"].shape[1])
    sp.load_state_dict(st); sp.eval()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi607" / "policy_carry_state_dagger.pt", map_location="cpu"))
    policy.eval()
    _CACHE_SEQCARRY_STATE_DAGGER = (mod, sp, policy, head)
    return _CACHE_SEQCARRY_STATE_DAGGER


def _load_seqcarry_state():
    global _CACHE_SEQCARRY_STATE
    if _CACHE_SEQCARRY_STATE is not None:
        return _CACHE_SEQCARRY_STATE
    mod, _, _, head = _load()
    st = torch.load(ROOT / "gi606" / "state_predictor_seqcarry.pt", map_location="cpu")
    sp = mod.StatePredictorV2(st["backbone.0.weight"].shape[1])
    sp.load_state_dict(st); sp.eval()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi606" / "policy_carry_state.pt", map_location="cpu"))
    policy.eval()
    _CACHE_SEQCARRY_STATE = (mod, sp, policy, head)
    return _CACHE_SEQCARRY_STATE


def _load_carry_soup():
    global _CACHE_CARRY_SOUP
    if _CACHE_CARRY_SOUP is not None:
        return _CACHE_CARRY_SOUP
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi518" / "policy_carry_soup.pt", map_location="cpu"))
    policy.eval()
    _CACHE_CARRY_SOUP = (mod, sp, policy, head)
    return _CACHE_CARRY_SOUP


def _load_carry_soup3():
    global _CACHE_CARRY_SOUP3
    if _CACHE_CARRY_SOUP3 is not None:
        return _CACHE_CARRY_SOUP3
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi519" / "policy_carry_soup3.pt", map_location="cpu"))
    policy.eval()
    _CACHE_CARRY_SOUP3 = (mod, sp, policy, head)
    return _CACHE_CARRY_SOUP3


def _load_carry_dagger_agg():
    global _CACHE_CARRY_DAGGER_AGG
    if _CACHE_CARRY_DAGGER_AGG is not None:
        return _CACHE_CARRY_DAGGER_AGG
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi603" / "policy_carry_dagger_agg.pt", map_location="cpu"))
    policy.eval()
    _CACHE_CARRY_DAGGER_AGG = (mod, sp, policy, head)
    return _CACHE_CARRY_DAGGER_AGG


def _load_carry_dagger():
    global _CACHE_CARRY_DAGGER
    if _CACHE_CARRY_DAGGER is not None:
        return _CACHE_CARRY_DAGGER
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi601" / "policy_carry_dagger.pt", map_location="cpu"))
    policy.eval()
    _CACHE_CARRY_DAGGER = (mod, sp, policy, head)
    return _CACHE_CARRY_DAGGER


def _load_soup1632():
    global _CACHE_SOUP1632
    if _CACHE_SOUP1632 is not None:
        return _CACHE_SOUP1632
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi520" / "policy_w16_w32_soup.pt", map_location="cpu"))
    policy.eval()
    _CACHE_SOUP1632 = (mod, sp, policy, head)
    return _CACHE_SOUP1632


def _load_ens3():
    global _CACHE_ENS3
    if _CACHE_ENS3 is not None:
        return _CACHE_ENS3
    mod, sp, _, head = _load()
    policies = []
    for rel in ("gi500/policy_replay_scale8.pt", "gi506/policy_replay_scale16.pt",
                "gi511/policy_replay_scale32.pt"):
        p = mod.belief_bc.Policy(3424)
        p.load_state_dict(torch.load(ROOT / rel, map_location="cpu"))
        p.eval()
        policies.append(p)
    policy = _EnsemblePolicy(policies)
    policy.eval()
    _CACHE_ENS3 = (mod, sp, policy, head)
    return _CACHE_ENS3


def _load_carry_ens():
    global _CACHE_CARRY_ENS
    if _CACHE_CARRY_ENS is not None:
        return _CACHE_CARRY_ENS
    mod, sp, _, head = _load()
    policies = []
    for rel in ("gi516/policy_carry_goto_scale.pt", "gi517/policy_carry_goto_600.pt"):
        p = mod.belief_bc.Policy(3424)
        p.load_state_dict(torch.load(ROOT / rel, map_location="cpu"))
        p.eval()
        policies.append(p)
    policy = _EnsemblePolicy(policies)
    policy.eval()
    _CACHE_CARRY_ENS = (mod, sp, policy, head)
    return _CACHE_CARRY_ENS


def _load_drop_head():
    global _CACHE_DROP_HEAD
    if _CACHE_DROP_HEAD is not None:
        return _CACHE_DROP_HEAD

    class DropHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(3424, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1))

        def forward(self, x):
            return self.net(x).squeeze(-1)

    head = DropHead()
    head.load_state_dict(torch.load(ROOT / "gi528" / "drop_head_600.pt", map_location="cpu"))
    head.eval()
    _CACHE_DROP_HEAD = head
    return head


def _load_generic():
    global _CACHE_GENERIC
    if _CACHE_GENERIC is not None:
        return _CACHE_GENERIC
    mod, sp, _, head = _load()
    policy = mod.belief_bc.Policy(3424)
    policy.load_state_dict(torch.load(ROOT / "gi484" / "policy_generic.pt", map_location="cpu"))
    policy.eval()
    _CACHE_GENERIC = (mod, sp, policy, head)
    return _CACHE_GENERIC


class LearnedAgent(CustomAgent):
    MODEL_ID = "agi-general-v22+head"
    REASONING = "v22_learned"

    def __init__(self, client_factory, prompt_builder):
        super().__init__(client_factory, prompt_builder)
        self.sp, self.policy, self.head = (None, None, None)
        self.frames = []
        self.acts = []
        self.current_mission = None
        self.learned_used = False

    def reset(self):
        super().reset()
        self.frames = []
        self.acts = []
        self.current_mission = None
        self.learned_used = False

    def _load_models(self):
        return _load()

    @staticmethod
    def _learned_mission(mission):
        m = mission.lower()
        if " then " in m or " after you " in m or " next to " in m or m.startswith("put "):
            return False
        try:
            from self_planner import parse_task
            parse_task(mission)
        except Exception:
            return False
        return m.startswith("go to ") or m.startswith("open ") or m.startswith("pick up ")

    def act(self, obs, prev_action=None):
        mission = obs.get("mission", "")
        if not self._learned_mission(mission):
            return super().act(obs, prev_action=prev_action)
        mod, sp, policy, head = self._load_models()
        if mission != self.current_mission:
            self.current_mission = mission
            self.frames = []
            self.acts = []
        raw = decode(obs["image"])
        self.frames.append(raw.astype(np.float32) / 5.0)
        f = mod.feat_hist(self.frames, self.acts, mission, obs["direction"])
        f = np.concatenate([f, mod.featurize(sp, f[None, :])[0]])
        with torch.no_grad():
            cls = int(policy(torch.tensor(f[None, :])).argmax(1).item())
            p = float(torch.sigmoid(head(torch.tensor(f[None, :]))).item())
        if mission.lower().startswith("pick up ") and p >= 0.3:
            cls = 3
        a = mod.CLASS_ACTIONS[cls]
        self.acts.append(a)
        self.learned_used = True
        return LLMResponse(
            model_id=self.MODEL_ID,
            completion=ACTIONS[a],
            stop_reason="none",
            input_tokens=0,
            output_tokens=0,
            reasoning=self.REASONING,
        )


class LearnedOfficialAgent(LearnedAgent):
    MODEL_ID = "agi-general-v23-official+head"
    REASONING = "v23_official_learned"

    def _load_models(self):
        return _load_official()


class LearnedOfficialV2Agent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v25-official-v2+head"
    REASONING = "v25_official_v2_learned"

    def _load_models(self):
        return _load_official_v2()


class LearnedOfficialTeacher200Agent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v26-teacher200+head"
    REASONING = "v26_teacher200_learned"

    def _load_models(self):
        return _load_teacher200()


class LearnedOfficialSoupAgent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v27-soup+head"
    REASONING = "v27_soup_learned"

    def _load_models(self):
        return _load_soup()


class LearnedOfficialSoup025Agent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v28-soup025+head"
    REASONING = "v28_soup025_learned"

    def _load_models(self):
        return _load_soup025()


class LearnedOfficialSoup075Agent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v29-soup075+head"
    REASONING = "v29_soup075_learned"

    def _load_models(self):
        return _load_soup075()


class LearnedOfficialV22V27Agent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v30-v22v27soup+head"
    REASONING = "v30_v22v27_soup_learned"

    def _load_models(self):
        return _load_v22v27()


class LearnedOfficialReplayAgent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v31-replay+head"
    REASONING = "v31_replay_learned"

    def _load_models(self):
        return _load_replay()


class LearnedOfficialReplayScaleAgent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v32-replayscale+head"
    REASONING = "v32_replay_scale_learned"

    def _load_models(self):
        return _load_replay_scale()


class LearnedOfficialReplayScale8Agent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v33-replayscale8+head"
    REASONING = "v33_replay_scale8_learned"

    def _load_models(self):
        return _load_replay_scale8()


class LearnedOfficialReplayScale16Agent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v34-replayscale16+head"
    REASONING = "v34_replay_scale16_learned"

    def _load_models(self):
        return _load_replay_scale16()

    def act(self, obs, prev_action=None):
        # GI-599: the BabyAI hybrid policy is the only learned component in this
        # agent.  Other BALROG environments have no mission/image/direction
        # observation, so they use the same constant safe default action as the
        # official dummy agent; EnvWrapper.check_action_validity then substitutes
        # each environment's own default action where required.  This lets one
        # agent type produce all six official log sets without pretending the
        # fallback is learned.
        babyai_obs = (isinstance(obs, dict)
                      and {"mission", "image", "direction"}.issubset(obs.keys()))
        if not babyai_obs:
            return LLMResponse(
                model_id=self.MODEL_ID,
                completion="wait",
                stop_reason="none",
                input_tokens=0,
                output_tokens=0,
                reasoning="environment_default_fallback",
            )
        return super().act(obs, prev_action=prev_action)


class LearnedOfficialReplayScale16TimeoutFallbackAgent(LearnedOfficialReplayScale16Agent):
    """GI-678: switch open missions to the disclosed hand fallback after 64 learned actions.

    This is a hybrid interaction guard, not a learned improvement.  It only
    applies to open missions that the learned policy handles; all other
    missions keep the existing behavior.
    """

    MODEL_ID = "agi-general-v34-replayscale16-timeout64+head"
    REASONING = "v34_replay_scale16_timeout64_learned"
    OPEN_TIMEOUT = 64

    def reset(self):
        super().reset()
        self._tf_mission = None
        self._tf_steps = 0
        self._tf_fallback = False

    def act(self, obs, prev_action=None):
        babyai_obs = (isinstance(obs, dict)
                      and {"mission", "image", "direction"}.issubset(obs.keys()))
        if not babyai_obs:
            return super().act(obs, prev_action=prev_action)
        mission = obs.get("mission", "")
        if mission != self._tf_mission:
            self._tf_mission = mission
            self._tf_steps = 0
            self._tf_fallback = False
        if (not self._tf_fallback and self._learned_mission(mission)
                and mission.lower().startswith("open ")):
            if self._tf_steps < self.OPEN_TIMEOUT:
                self._tf_steps += 1
                return super().act(obs, prev_action=prev_action)
            self._tf_fallback = True
            # Hand the mission to CustomAgent's disclosed POV fallback from the
            # current observation/state; reset only its per-mission bookkeeping.
            self.agent = None
            self.mission = None
            self.last_a = None
            self.last_front = False
            self.last_pd = int(obs.get("direction", 0))
        if self._tf_fallback:
            return CustomAgent.act(self, obs, prev_action=prev_action)
        return super().act(obs, prev_action=prev_action)


class LearnedOfficialReplayScale32Agent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v35-replayscale32+head"
    REASONING = "v35_replay_scale32_learned"

    def _load_models(self):
        return _load_replay_scale32()


class LearnedOfficialSeqAgent(LearnedOfficialReplayScale16Agent):
    """Hand-coded two-subgoal scheduler + learned single-subgoal low-level policy."""

    MODEL_ID = "agi-general-v36-seqsubgoal+head"
    REASONING = "v36_seq_subgoal_learned"

    def __init__(self, client_factory, prompt_builder):
        super().__init__(client_factory, prompt_builder)
        self.seq_phase = 0
        self.seq_pickup = None
        self.seq_goto = None
        self.seq_parsed = False

    def reset(self):
        super().reset()
        self.seq_phase = 0
        self.seq_pickup = None
        self.seq_goto = None
        self.seq_parsed = False

    @staticmethod
    def _parse_seq(mission):
        m = mission.strip().lower()
        patterns = [
            (r"^go to (?:the|a) (.+?) after you pick up (?:the|a) (.+)$", "goto_first"),
            (r"^pick up (?:the|a) (.+?),? then go to (?:the|a) (.+)$", "pickup_first"),
        ]
        for pat, kind in patterns:
            mo = re.match(pat, m)
            if mo:
                return (mo.group(2), mo.group(1)) if kind == "goto_first" else (mo.group(1), mo.group(2))
        return None

    def act(self, obs, prev_action=None):
        mission = obs.get("mission", "")
        if not self.seq_parsed:
            parsed = self._parse_seq(mission)
            self.seq_parsed = True
            if parsed is None:
                self.seq_pickup = None
                self.seq_goto = None
            else:
                self.seq_pickup, self.seq_goto = parsed
                self.seq_phase = 0
        if self.seq_pickup is None:
            return super().act(obs, prev_action=prev_action)
        sub_mission = ("pick up the " + self.seq_pickup) if self.seq_phase == 0 else ("go to the " + self.seq_goto)
        self.current_mission = sub_mission
        obs2 = dict(obs)
        obs2["mission"] = sub_mission
        resp = super().act(obs2, prev_action=prev_action)
        if self.seq_phase == 0 and getattr(resp, "completion", None) == ACTIONS[3]:
            self.seq_phase = 1
        return resp


class LearnedOfficialSeqCarryAgent(LearnedOfficialSeqAgent):
    MODEL_ID = "agi-general-v37-seqcarry+head"
    REASONING = "v37_seq_carry_learned"

    def _load_models(self):
        if getattr(self, "seq_phase", 0) == 1 and getattr(self, "seq_pickup", None) is not None:
            return _load_carry_goto()
        return _load_replay_scale16()


class LearnedOfficialSeqCarryScaleAgent(LearnedOfficialSeqCarryAgent):
    MODEL_ID = "agi-general-v38-seqcarryscale+head"
    REASONING = "v38_seq_carry_scale_learned"

    def _load_models(self):
        if getattr(self, "seq_phase", 0) == 1 and getattr(self, "seq_pickup", None) is not None:
            return _load_carry_goto_scale()
        return _load_replay_scale16()


class LearnedOfficialSeqCarry600Agent(LearnedOfficialSeqCarryAgent):
    MODEL_ID = "agi-general-v39-seqcarry600+head"
    REASONING = "v39_seq_carry600_learned"

    def _load_models(self):
        if getattr(self, "seq_phase", 0) == 1 and getattr(self, "seq_pickup", None) is not None:
            return _load_carry_goto_600()
        return _load_replay_scale16()


class LearnedOfficialSeqCarrySoupAgent(LearnedOfficialSeqCarryAgent):
    MODEL_ID = "agi-general-v40-seqcarrysoup+head"
    REASONING = "v40_seq_carry_soup_learned"

    def _load_models(self):
        if getattr(self, "seq_phase", 0) == 1 and getattr(self, "seq_pickup", None) is not None:
            return _load_carry_soup()
        return _load_replay_scale16()


class LearnedOfficialSeqCarryDaggerAgent(LearnedOfficialSeqCarryAgent):
    MODEL_ID = "agi-general-v46-seqcarrydagger+head"
    REASONING = "v46_seq_carry_dagger_learned"

    def _load_models(self):
        if getattr(self, "seq_phase", 0) == 1 and getattr(self, "seq_pickup", None) is not None:
            return _load_carry_dagger()
        return _load_replay_scale16()


class LearnedOfficialSeqCarryDaggerAggAgent(LearnedOfficialSeqCarryAgent):
    MODEL_ID = "agi-general-v47-seqcarrydaggeragg+head"
    REASONING = "v47_seq_carry_dagger_agg_learned"

    def _load_models(self):
        if getattr(self, "seq_phase", 0) == 1 and getattr(self, "seq_pickup", None) is not None:
            return _load_carry_dagger_agg()
        return _load_replay_scale16()


class LearnedOfficialSeqCarryStateAgent(LearnedOfficialSeqCarryAgent):
    MODEL_ID = "agi-general-v48-seqcarryst+head"
    REASONING = "v48_seq_carry_state_learned"

    def _load_models(self):
        if getattr(self, "seq_phase", 0) == 1 and getattr(self, "seq_pickup", None) is not None:
            return _load_seqcarry_state()
        return _load_replay_scale16()


class LearnedOfficialSeqCarryStateDaggerAgent(LearnedOfficialSeqCarryAgent):
    MODEL_ID = "agi-general-v49-seqcarrystdagger+head"
    REASONING = "v49_seq_carry_state_dagger_learned"

    def _load_models(self):
        if getattr(self, "seq_phase", 0) == 1 and getattr(self, "seq_pickup", None) is not None:
            return _load_seqcarry_state_dagger()
        return _load_replay_scale16()


class LearnedOfficialSeqCarrySpatialAgent(LearnedOfficialSeqCarryAgent):
    MODEL_ID = "agi-general-v50-seqcarryspatial+head"
    REASONING = "v50_seq_carry_spatial_learned"

    def _load_models(self):
        if getattr(self, "seq_phase", 0) == 1 and getattr(self, "seq_pickup", None) is not None:
            return _load_seqcarry_spatial()
        return _load_replay_scale16()


class LearnedOfficialSeqCarrySoup3Agent(LearnedOfficialSeqCarryAgent):
    MODEL_ID = "agi-general-v41-seqcarrysoup3+head"
    REASONING = "v41_seq_carry_soup3_learned"

    def _load_models(self):
        if getattr(self, "seq_phase", 0) == 1 and getattr(self, "seq_pickup", None) is not None:
            return _load_carry_soup3()
        return _load_replay_scale16()


class LearnedOfficialSoup1632Agent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v42-soup1632+head"
    REASONING = "v42_soup1632_learned"

    def _load_models(self):
        return _load_soup1632()


class LearnedOfficialEns3Agent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v43-ens3+head"
    REASONING = "v43_ens3_learned"

    def _load_models(self):
        return _load_ens3()


class LearnedOfficialSeqCarryEnsAgent(LearnedOfficialSeqCarryAgent):
    MODEL_ID = "agi-general-v44-seqcarryens+head"
    REASONING = "v44_seq_carry_ens_learned"

    def _load_models(self):
        if getattr(self, "seq_phase", 0) == 1 and getattr(self, "seq_pickup", None) is not None:
            return _load_carry_ens()
        return _load_replay_scale16()


class LearnedOfficialPutNextAgent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v45-putnext+head"
    REASONING = "v45_putnext_learned"

    def __init__(self, client_factory, prompt_builder):
        super().__init__(client_factory, prompt_builder)
        self.pn_phase = 0
        self.pn_pickup = None
        self.pn_target = None
        self.pn_parsed = False
        self.pn_threshold = float(os.environ.get("AGI_PN_THRESHOLD", "0.5"))
        self.pn_retry = os.environ.get("AGI_PN_RETRY", "0") == "1"
        self.pn_gate = os.environ.get("AGI_PN_GATE", "0") == "1"
        self.pn_gate_only = os.environ.get("AGI_PN_GATE_ONLY", "0") == "1"

    def reset(self):
        super().reset()
        self.pn_phase = 0
        self.pn_pickup = None
        self.pn_target = None
        self.pn_parsed = False

    @staticmethod
    def _parse_putnext(mission):
        mo = re.match(r"^put (?:the|a) (.+?) next to (?:the|a) (.+)$", mission.strip().lower())
        return (mo.group(1), mo.group(2)) if mo else None

    def _target_in_drop_zone(self, obs):
        try:
            from minigrid.core.constants import OBJECT_TO_IDX, COLOR_TO_IDX
            color_name, type_name = self.pn_target.split()
            obj = OBJECT_TO_IDX[type_name]; col = COLOR_TO_IDX[color_name]
        except Exception:
            return True
        raw = decode(obs["image"])
        # Agent is bottom-center [3,6]; a drop lands at [3,5].  The target must be
        # at [3,4] (straight ahead) or [2,5]/[4,5] (front-left/right) to be next to it.
        return any(int(raw[x, y, 0]) == obj and int(raw[x, y, 1]) == col
                   for x, y in ((3, 4), (2, 5), (4, 5)))

    def _drop_prob(self, obs, mission):
        mod, sp, _, _ = _load()
        raw = decode(obs["image"]).astype(np.float32) / 5.0
        frames = self.frames + [raw]
        f = mod.feat_hist(frames, self.acts, mission, obs["direction"])
        f = np.concatenate([f, mod.featurize(sp, f[None, :])[0]])
        with torch.no_grad():
            return float(torch.sigmoid(_load_drop_head()(torch.tensor(f[None, :]))).item())

    def _load_models(self):
        if getattr(self, "pn_phase", 0) == 1:
            return _load_carry_soup()
        return _load_replay_scale16()

    def act(self, obs, prev_action=None):
        mission = obs.get("mission", "")
        if not self.pn_parsed:
            parsed = self._parse_putnext(mission)
            self.pn_parsed = True
            if parsed is None:
                self.pn_pickup = None
                self.pn_target = None
            else:
                self.pn_pickup, self.pn_target = parsed
        if self.pn_pickup is None:
            return super().act(obs, prev_action=prev_action)

        if self.pn_phase == 0:
            sub_mission = "pick up the " + self.pn_pickup
        else:
            sub_mission = "go to the " + self.pn_target

        # Keep history across the subgoal switch, but make the mission vector current.
        self.current_mission = sub_mission
        obs2 = dict(obs)
        obs2["mission"] = sub_mission

        drop_ok = False
        if self.pn_phase == 1:
            in_zone = self._target_in_drop_zone(obs) if self.pn_gate else True
            if self.pn_gate_only:
                drop_ok = in_zone
            else:
                drop_ok = in_zone and self._drop_prob(obs, sub_mission) >= self.pn_threshold
        if drop_ok:
            raw = decode(obs["image"]).astype(np.float32) / 5.0
            self.frames.append(raw)
            self.acts.append(4)
            self.learned_used = True
            if self.pn_retry:
                self.pn_phase = 0
            return LLMResponse(
                model_id=self.MODEL_ID, completion=ACTIONS[4], stop_reason="none",
                input_tokens=0, output_tokens=0, reasoning=self.REASONING)

        resp = super().act(obs2, prev_action=prev_action)
        if self.pn_phase == 0 and getattr(resp, "completion", None) == ACTIONS[3]:
            self.pn_phase = 1
        return resp


class LearnedGenericAgent(LearnedOfficialAgent):
    MODEL_ID = "agi-general-v24-generic+head"
    REASONING = "v24_generic_learned"

    def _load_models(self):
        return _load_generic()

    @staticmethod
    def _learned_mission(mission):
        if mission.strip().lower() == "open the door":
            return True
        return LearnedOfficialAgent._learned_mission(mission)
