"""Shared pytest fixtures. Its location in the project root also makes the
`engine` package importable from the tests."""

import pytest

from engine.constants import Archetype
from engine.state import GameState


@pytest.fixture
def make_state():
    """Factory for a fresh game with custom classes and starting tiles."""

    def _make(player=Archetype.BRUISER, ai=Archetype.BRUISER, pos=(3, 11)):
        state = GameState.new_game(player, ai)
        state.fighters[0].position, state.fighters[1].position = pos
        return state

    return _make