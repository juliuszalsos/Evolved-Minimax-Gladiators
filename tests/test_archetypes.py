import random

import pytest

from engine import constants as c
from engine.actions import MOVEMENT_ACTIONS, Action
from engine.constants import Archetype
from engine.rules import (
    apply_action,
    is_terminal,
    legal_actions,
    rage_bonus,
    winner,
)
from engine.state import GameState


def test_baseline_stats_follow_the_csc171_document():
    p = c.BASE_ARCHETYPE_STATS[Archetype.PALADIN]
    b = c.BASE_ARCHETYPE_STATS[Archetype.BRUISER]
    r = c.BASE_ARCHETYPE_STATS[Archetype.ROGUE]
    assert (p.max_hp, p.start_shield, p.max_stamina) == (150, 100, 150)
    assert (b.max_hp, b.start_shield, b.max_stamina) == (225, 25, 150)
    assert (r.max_hp, r.start_shield, r.max_stamina) == (150, 50, 200)


# ---- Paladin -------------------------------------------------------------
def test_paladin_movement_costs_33_percent_more(make_state):
    state = make_state(player=Archetype.PALADIN)
    assert apply_action(state, Action.STEP_TOWARD).fighters[0].stamina == pytest.approx(150 - 13.3)
    assert apply_action(state, Action.JUMP_TOWARD).fighters[0].stamina == pytest.approx(150 - 33.25)


def test_paladin_sleep_restores_stamina_and_15_shield_capped(make_state):
    state = make_state(player=Archetype.PALADIN)
    state.fighters[0].stamina = 10
    state.fighters[0].shield = 90
    f = apply_action(state, Action.SLEEP).fighters[0]
    assert f.stamina == pytest.approx(59.5)   # +33% of 150
    assert f.shield == 100                    # capped at starting shield
    state.fighters[0].shield = 50
    assert apply_action(state, Action.SLEEP).fighters[0].shield == 65


def test_non_paladin_sleep_does_not_regen_shield_and_caps_stamina(make_state):
    state = make_state(player=Archetype.BRUISER)
    state.fighters[0].stamina = 140
    state.fighters[0].shield = 5
    f = apply_action(state, Action.SLEEP).fighters[0]
    assert f.stamina == 150 and f.shield == 5


# ---- Bruiser -------------------------------------------------------------
def test_bruiser_rage_scales_with_hp_lost_and_caps_at_35_percent(make_state):
    f = make_state().fighters[0]
    assert rage_bonus(f) == 0
    f.hp = 112.5                                # 50% lost
    assert rage_bonus(f) == pytest.approx(0.25)
    f.hp = 20                                   # ~91% lost, capped
    assert rage_bonus(f) == pytest.approx(0.35)


def test_rage_increases_damage_dealt(make_state):
    state = make_state(pos=(6, 7))
    state.fighters[0].hp = 112.5
    state.fighters[1].shield = 0
    s = apply_action(state, Action.ATTACK_WEAK)
    assert s.fighters[1].hp == pytest.approx(225 - 12.5)   # 10 * 1.25


def test_non_bruiser_has_no_rage(make_state):
    f = make_state(player=Archetype.ROGUE).fighters[0]
    f.hp = 10
    assert rage_bonus(f) == 0


# ---- Rogue ---------------------------------------------------------------
def test_rogue_movement_is_free(make_state):
    state = make_state(player=Archetype.ROGUE)
    assert apply_action(state, Action.STEP_TOWARD).fighters[0].stamina == 200
    assert apply_action(state, Action.JUMP_TOWARD).fighters[0].stamina == 200


def test_rogue_gets_a_bonus_action_every_third_turn(make_state):
    state = make_state(player=Archetype.ROGUE, ai=Archetype.BRUISER)
    # Turns 1 and 2 are normal.
    for expected_taken in (1, 2):
        state.current_player = 0
        state = apply_action(state, Action.SLEEP)
        assert state.current_player == 1 and not state.bonus_phase
        assert state.fighters[0].turns_taken == expected_taken
    # Turn 3: acts, then acts again before the opponent moves.
    state.current_player = 0
    state = apply_action(state, Action.SLEEP)
    assert state.bonus_phase and state.current_player == 0
    state = apply_action(state, Action.SLEEP)
    assert not state.bonus_phase and state.current_player == 1
    assert state.fighters[0].turns_taken == 3


def test_rogue_bonus_action_can_be_an_attack(make_state):
    state = make_state(player=Archetype.ROGUE, ai=Archetype.BRUISER, pos=(6, 7))
    state.fighters[0].turns_taken = 2
    state = apply_action(state, Action.ATTACK_STRONG)
    assert state.bonus_phase and Action.ATTACK_STRONG in legal_actions(state)
    hp_after_first = state.fighters[1].hp
    state = apply_action(state, Action.ATTACK_STRONG)
    assert state.fighters[1].hp < hp_after_first
    assert state.current_player == 1


def test_bonus_action_is_skipped_if_the_first_action_wins(make_state):
    state = make_state(player=Archetype.ROGUE, pos=(6, 7))
    state.fighters[0].turns_taken = 2
    state.fighters[1].hp = 1
    state.fighters[1].shield = 0
    state = apply_action(state, Action.ATTACK_WEAK)
    assert is_terminal(state) and winner(state) == 0


# ---- Stamina rules -------------------------------------------------------
def test_overexertion_allows_action_and_floors_stamina_at_zero(make_state):
    state = make_state(pos=(6, 7))
    state.fighters[0].stamina = 35                 # heavy attack costs 50
    assert Action.ATTACK_STRONG in legal_actions(state)
    s = apply_action(state, Action.ATTACK_STRONG)
    assert s.fighters[0].stamina == 0
    assert s.fighters[1].hp == pytest.approx(205)  # full damage, no scaling


def test_overexertion_applies_to_movement_too(make_state):
    state = make_state(player=Archetype.PALADIN)
    state.fighters[0].stamina = 5
    s = apply_action(state, Action.JUMP_TOWARD)
    assert s.fighters[0].stamina == 0 and s.fighters[0].position == 5


@pytest.mark.parametrize("archetype", list(Archetype))
def test_zero_stamina_forces_sleep_for_every_archetype(make_state, archetype):
    state = make_state(player=archetype)
    state.fighters[0].stamina = 0
    assert legal_actions(state) == [Action.SLEEP]


def test_acting_with_zero_stamina_raises(make_state):
    state = make_state()
    state.fighters[0].stamina = 0
    with pytest.raises(ValueError):
        apply_action(state, Action.ATTACK_WEAK)


def test_rogue_bonus_action_is_sleep_if_first_action_drained_stamina(make_state):
    state = make_state(player=Archetype.ROGUE, pos=(6, 7))
    state.fighters[0].turns_taken = 2
    state.fighters[0].stamina = 20
    state = apply_action(state, Action.ATTACK_STRONG)
    assert state.fighters[0].stamina == 0
    assert legal_actions(state) == [Action.SLEEP]


# ---- Turn flow -----------------------------------------------------------
def test_turn_order_alternates_and_counts_turns(make_state):
    state = make_state()
    state = apply_action(state, Action.SLEEP)
    assert state.current_player == 1 and state.turn_count == 1
    state = apply_action(state, Action.SLEEP)
    assert state.current_player == 0 and state.turn_count == 2


def test_turn_cap_with_equal_effective_hp_pct_is_a_draw(make_state):
    state = make_state()
    state.turn_count = c.MAX_TURNS
    assert is_terminal(state) and winner(state) is None
    assert legal_actions(state) == []


def test_turn_cap_winner_has_higher_effective_hp_pct(make_state):
    state = make_state(player=Archetype.BRUISER, ai=Archetype.ROGUE)
    state.turn_count = c.MAX_TURNS
    # Bruiser: 150 + 0 of 250 = 60%.  Rogue: 100 + 30 of 200 = 65%.
    state.fighters[0].hp, state.fighters[0].shield = 150, 0
    state.fighters[1].hp, state.fighters[1].shield = 100, 30
    assert winner(state) == 1
    state.fighters[1].hp = 80                    # Rogue 55%
    assert winner(state) == 0


def test_turn_cap_uses_percentages_not_raw_values(make_state):
    # Raw EHP favours the Bruiser (200 vs 180), percentage favours the Rogue.
    state = make_state(player=Archetype.BRUISER, ai=Archetype.ROGUE)
    state.turn_count = c.MAX_TURNS
    state.fighters[0].hp, state.fighters[0].shield = 200, 0   # 80%
    state.fighters[1].hp, state.fighters[1].shield = 150, 30  # 90%
    assert winner(state) == 1


def test_no_winner_before_the_cap(make_state):
    state = make_state()
    state.fighters[1].hp = 1
    state.turn_count = c.MAX_TURNS - 1
    assert winner(state) is None and not is_terminal(state)


def test_illegal_action_does_not_modify_state(make_state):
    state = make_state(pos=(0, 5))
    with pytest.raises(ValueError):
        apply_action(state, Action.STEP_AWAY)
    assert state.fighters[0].position == 0 and state.turn_count == 0


@pytest.mark.parametrize("seed", range(5))
def test_random_playouts_always_finish_and_keep_invariants(seed):
    rng = random.Random(seed)
    for _ in range(40):
        state = GameState.new_game(rng.choice(list(Archetype)), rng.choice(list(Archetype)))
        while not is_terminal(state):
            actions = legal_actions(state)
            assert actions, "a live state must always have a legal action"
            state = apply_action(state, rng.choice(actions))
            a, b = state.fighters
            assert a.position != b.position
            assert 0 <= a.position < c.BOARD_SIZE and 0 <= b.position < c.BOARD_SIZE
            assert a.stamina >= 0 and b.stamina >= 0
            assert a.hp >= 0 and b.hp >= 0