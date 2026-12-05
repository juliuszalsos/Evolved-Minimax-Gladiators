import pytest

from engine.actions import Action
from engine.constants import Archetype
from engine.rules import apply_action, legal_actions


def positions(state):
    return state.fighters[0].position, state.fighters[1].position


def test_step_moves_one_tile_and_costs_10(make_state):
    s = apply_action(make_state(pos=(3, 11)), Action.STEP_TOWARD)
    assert positions(s) == (4, 11)
    assert s.fighters[0].stamina == 140


def test_jump_moves_two_tiles_and_costs_25(make_state):
    s = apply_action(make_state(pos=(3, 11)), Action.JUMP_TOWARD)
    assert positions(s) == (5, 11)
    assert s.fighters[0].stamina == 125


def test_step_toward_opponent_tile_hops_over(make_state):
    s = apply_action(make_state(pos=(6, 7)), Action.STEP_TOWARD)
    assert positions(s) == (8, 7)


def test_jump_past_adjacent_opponent_lands_on_free_tile(make_state):
    s = apply_action(make_state(pos=(6, 7)), Action.JUMP_TOWARD)
    assert positions(s) == (8, 7)


def test_jump_onto_opponent_collides_and_stops_adjacent(make_state):
    s = apply_action(make_state(pos=(5, 7)), Action.JUMP_TOWARD)
    assert positions(s) == (6, 7)
    assert s.fighters[0].stamina == 125  # still charged a full jump


@pytest.mark.parametrize("action,cost", [(Action.STEP_TOWARD, 10), (Action.JUMP_TOWARD, 25)])
def test_toward_move_blocked_by_board_edge_is_a_wasted_turn(make_state, action, cost):
    state = make_state(pos=(13, 14))
    assert action in legal_actions(state)
    s = apply_action(state, action)
    assert positions(s) == (13, 14)
    assert s.fighters[0].stamina == 150 - cost
    assert s.current_player == 1  # the turn was spent


def test_away_moves_disabled_at_board_edge(make_state):
    actions = legal_actions(make_state(pos=(0, 5)))
    assert Action.STEP_AWAY not in actions
    assert Action.JUMP_AWAY not in actions


def test_jump_away_with_one_tile_of_room_is_clamped(make_state):
    s = apply_action(make_state(pos=(1, 5)), Action.JUMP_AWAY)
    assert s.fighters[0].position == 0
    assert s.fighters[0].stamina == 125


def test_away_depends_on_opponent_not_board_side(make_state):
    # Opponent on the left, so "away" means increasing tile index.
    s = apply_action(make_state(pos=(8, 3)), Action.STEP_AWAY)
    assert s.fighters[0].position == 9


def test_toward_direction_flips_after_hopping_over(make_state):
    s = apply_action(make_state(pos=(6, 7)), Action.STEP_TOWARD)
    assert s.toward_direction(0) == -1
    assert s.toward_direction(1) == 1


def test_fighters_never_share_a_tile_in_any_one_move(make_state):
    for a in range(0, 15):
        for b in range(0, 15):
            if a == b:
                continue
            state = make_state(pos=(a, b))
            for action in legal_actions(state):
                s = apply_action(state, action)
                assert s.fighters[0].position != s.fighters[1].position