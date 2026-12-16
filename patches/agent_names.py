"""Shared public agent-name configuration."""
from __future__ import annotations

import os


def agent_names() -> list[str]:
    """Return configured names, defaulting to the public generic name."""
    return [name.strip() for name in os.environ.get("VOICE_AGENT_NAMES", "Hermes").split(",") if name.strip()] or ["Hermes"]


def agent_name() -> str:
    return agent_names()[0]
