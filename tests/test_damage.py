import pytest

from engine.actions import Action
from engine.constants import Archetype
from engine.rules import apply_action, apply_damage, is_terminal, legal_actions, winner
from engine.state import Fighter


def fighter(archetype):
    return Fighter.create(archetype, 0)


def test_shield_takes_75_percent_and_hp_25_percent():
    f = fighter(Archetype.ROGUE)  # 50 shield, 150 hp
    apply_damage(f, 28)
    assert f.shield == pytest.approx(29)   # 21 absorbed
    assert f.hp == pytest.approx(143)      # 7 to hp


def test_overflow_past_broken_shield_goes_to_hp():
    f = fighter(Archetype.BRUISER)  # 25 shield
    apply_damage(f, 45)             # shield share 33.75, overflow 8.75
    assert f.shield == 0
    assert f.hp == pytest.approx(225 - 11.25 - 8.75)


def test_paladin_ignores_overflow_when_shield_breaks():
    f = fighter(Archetype.PALADIN)
    f.shield = 10
    apply_damage(f, 40)             # shield share 30, 20 overflow ignored
    assert f.shield == 0
    assert f.hp == pytest.approx(140)  # only the 25% share (10)


def test_no_shield_takes_full_damage_to_hp():
    f = fighter(Archetype.BRUISER)
    f.shield = 0
    apply_damage(f, 30)
    assert f.hp == 195


def test_hp_never_goes_below_zero():
    f = fighter(Archetype.ROGUE)
    f.shield = 0
    apply_damage(f, 9999)
    assert f.hp == 0 and f.is_dead


def test_weak_and_medium_attacks_only_reach_adjacent_tiles(make_state):
    for action in (Action.ATTACK_WEAK, Action.ATTACK_MEDIUM):
        s = apply_action(make_state(pos=(5, 7)), action)   # distance 2
        assert s.fighters[1].hp == 225 and s.fighters[1].shield == 25
        s = apply_action(make_state(pos=(6, 7)), action)   # distance 1
        assert s.fighters[1].hp < 225 or s.fighters[1].shield < 25


def test_out_of_range_attack_is_a_wasted_turn_that_costs_stamina(make_state):
    s = apply_action(make_state(pos=(3, 11)), Action.ATTACK_WEAK)
    assert s.fighters[0].stamina == 135
    assert s.fighters[1].hp == 225
    assert s.current_player == 1


def test_heavy_attack_hits_at_two_tiles_and_lunges_one(make_state):
    s = apply_action(make_state(pos=(5, 7)), Action.ATTACK_STRONG)
    assert s.fighters[0].position == 6
    assert s.fighters[1].position == 7
    assert s.fighters[1].hp == pytest.approx(205)  # 45 dmg vs 25 shield, overflow


def test_heavy_attack_when_adjacent_moves_nobody(make_state):
    s = apply_action(make_state(pos=(6, 7)), Action.ATTACK_STRONG)
    assert (s.fighters[0].position, s.fighters[1].position) == (6, 7)


def test_heavy_attack_lunge_works_when_target_is_on_the_left(make_state):
    s = apply_action(make_state(pos=(9, 7)), Action.ATTACK_STRONG)
    assert s.fighters[0].position == 8


def test_attacks_do_not_modify_the_original_state(make_state):
    state = make_state(pos=(6, 7))
    apply_action(state, Action.ATTACK_STRONG)
    assert state.fighters[1].hp == 225 and state.current_player == 0


def test_lethal_hit_ends_the_game(make_state):
    state = make_state(pos=(6, 7))
    state.fighters[1].hp = 5
    state.fighters[1].shield = 0
    s = apply_action(state, Action.ATTACK_WEAK)
    assert is_terminal(s)
    assert winner(s) == 0
    assert legal_actions(s) == []