#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Install the AGI General custom agent into a BALROG checkout.

Usage:
    python install_agent.py /path/to/BALROG

Copies:
    balrog_agent/custom.py  -> <BALROG>/balrog/agents/agi_general_custom.py
    balrog_agent/learned.py -> <BALROG>/balrog/agents/agi_general_learned.py

Patches <BALROG>/balrog/agents/__init__.py to register the agent type
`learned_official_replay_scale16_timeout64` (and the non-timeout variant).
The existing BALROG custom.py/learned.py are left untouched except that
this installs new module names. A one-time .agi_general.bak backup of
__init__.py is written before patching.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = "# AGI_GENERAL_AGENT_REGISTERED"
IMPORT_LINE = (
    "from .agi_general_learned import ("
    "LearnedOfficialReplayScale16Agent, "
    "LearnedOfficialReplayScale16TimeoutFallbackAgent)  # AGI_GENERAL_AGENT_REGISTERED\n"
)
BRANCH = (
    "        # AGI_GENERAL_AGENT_REGISTERED\n"
    "        if self.config.agent.type == \"learned_official_replay_scale16\":\n"
    "            return LearnedOfficialReplayScale16Agent(client_factory, prompt_builder)\n"
    "        elif self.config.agent.type == \"learned_official_replay_scale16_timeout64\":\n"
    "            return LearnedOfficialReplayScale16TimeoutFallbackAgent(client_factory, prompt_builder)\n"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("balrog", help="path to a BALROG checkout (contains balrog/agents/__init__.py)")
    args = ap.parse_args()
    bal = Path(args.balrog).resolve()
    agents = bal / "balrog" / "agents"
    init = agents / "__init__.py"
    if not init.exists():
        raise SystemExit(f"not a BALROG checkout: {init} not found")
    for name, dst in (("custom.py", "agi_general_custom.py"), ("learned.py", "agi_general_learned.py")):
        (agents / dst).write_bytes((HERE / "balrog_agent" / name).read_bytes())
    text = init.read_text(encoding="utf-8")
    if MARK in text:
        print("agent already registered; module files refreshed")
        return
    backup = agents / ".agi_general__init__.py.bak"
    if not backup.exists():
        backup.write_text(text, encoding="utf-8")
    # top-level import after the package docstring/imports
    if "from .learned import" not in text:
        raise SystemExit("unexpected BALROG agents/__init__.py: no 'from .learned import' found")
    line = next(ln for ln in text.splitlines() if ln.startswith("from .learned import")) + "\n"
    text = text.replace(line, line + IMPORT_LINE, 1)
    anchor = "        if self.config.agent.type == \"naive\":\n"
    if anchor not in text:
        raise SystemExit("unexpected BALROG agents/__init__.py: no naive registration found")
    text = text.replace(anchor, BRANCH + anchor, 1)
    init.write_text(text, encoding="utf-8")
    print("installed AGI General agent into", agents)
    print("set AGI_GENERAL_ROOT to the 'agi_general' directory of this repository")


if __name__ == "__main__":
    main()
