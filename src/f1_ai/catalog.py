"""Registered application operations and display metadata for standalone clients."""

from .api import adapter
from .games.f1_25 import application as f1_25


_APPLICATIONS = {f1_25.DESCRIPTION["game"]: f1_25}
GAMES = {key: app.DESCRIPTION for key, app in _APPLICATIONS.items()}


def operation(game_id, name):
    """Resolve an installed adapter by ID. Input packages cannot supply Python names or code."""
    if not isinstance(game_id, str) or game_id not in _APPLICATIONS:
        raise ValueError(f"Unsupported game {game_id}")
    return _APPLICATIONS[game_id].resolve(adapter(game_id), name)
