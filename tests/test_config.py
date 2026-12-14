import json

import pytest

from engine import config
from engine.actions import Action
from engine.archetypes import BASE_ARCHETYPE_STATS, Archetype
from engine.config import AttackStats, BalanceConfig
from engine.rules import apply_action, legal_actions
from engine.state import GameState


def test_default_balance_matches_baseline_constants():
    b = config.DEFAULT_BALANCE
    assert b.archetypes == BASE_ARCHETYPE_STATS
    assert (b.attack_cost(Action.ATTACK_WEAK), b.attack_damage(Action.ATTACK_WEAK)) == (15, 10)
    assert (b.attack_cost(Action.ATTACK_MEDIUM), b.attack_damage(Action.ATTACK_MEDIUM)) == (35, 25)
    assert (b.attack_cost(Action.ATTACK_STRONG), b.attack_damage(Action.ATTACK_STRONG)) == (50, 45)


def test_json_round_trip(tmp_path):
    b = config.DEFAULT_BALANCE.with_archetype(Archetype.ROGUE, max_hp=171, damage_multiplier=1.1)
    path = config.save(b, tmp_path / "stats.json")
    assert config.load(path) == b
    data = json.loads(path.read_text())
    assert data["archetypes"]["Rogue"]["max_hp"] == 171
    assert data["attacks"]["attack_strong"] == {"cost": 50, "damage": 45}


def test_load_or_default_falls_back_when_file_missing(tmp_path):
    assert config.load_or_default(tmp_path / "nope.json") == config.DEFAULT_BALANCE


def test_shipped_data_file_is_valid_and_used_in_play():
    # The shipped file may contain evolved stats rather than the baseline.
    b = config.load(config.DEFAULT_PATH)
    assert config.load_or_default(config.DEFAULT_PATH) == b
    assert set(b.archetypes) == set(Archetype)
    for archetype in Archetype:
        stats = b.stats(archetype)
        assert stats.max_hp > 0 and stats.max_stamina > 0
        assert stats.start_shield >= 0
        assert stats.damage_multiplier > 0
        s = GameState.new_game(archetype, archetype, balance=b)
        assert s.fighters[0].stats == stats
        assert s.fighters[0].hp == stats.max_hp
        assert s.fighters[0].shield == stats.start_shield
        assert s.fighters[0].stamina == stats.max_stamina
    for action in (Action.ATTACK_WEAK, Action.ATTACK_MEDIUM, Action.ATTACK_STRONG):
        assert b.attack_cost(action) > 0
        assert b.attack_damage(action) > 0


def test_bad_files_are_rejected():
    data = config.DEFAULT_BALANCE.to_dict()
    data["archetypes"]["Rogue"]["speed"] = 3
    with pytest.raises(ValueError):
        BalanceConfig.from_dict(data)
    data = config.DEFAULT_BALANCE.to_dict()
    del data["archetypes"]["Paladin"]
    with pytest.raises(ValueError):
        BalanceConfig.from_dict(data)


def test_new_game_builds_fighters_from_the_balance():
    b = config.DEFAULT_BALANCE.with_archetype(Archetype.PALADIN, max_hp=200, start_shield=80)
    s = GameState.new_game(Archetype.PALADIN, Archetype.BRUISER, balance=b)
    assert (s.fighters[0].hp, s.fighters[0].shield) == (200, 80)
    assert s.fighters[1].hp == 225
    assert s.copy().balance is b   # copies share the immutable config


def test_tuned_attack_numbers_are_used_in_play():
    attacks = dict(config.BASE_ATTACK_STATS)
    attacks[Action.ATTACK_WEAK] = AttackStats(cost=20, damage=16)
    b = BalanceConfig(attacks=attacks)
    s = GameState.new_game(Archetype.BRUISER, Archetype.BRUISER, balance=b)
    s.fighters[0].position, s.fighters[1].position = 6, 7
    s.fighters[1].shield = 0
    s = apply_action(s, Action.ATTACK_WEAK)
    assert s.fighters[0].stamina == 130
    assert s.fighters[1].hp == 225 - 16


def test_tuned_attack_cost_controls_affordability_without_overexertion(monkeypatch):
    monkeypatch.setattr("engine.constants.ALLOW_OVEREXERTION", False)
    attacks = dict(config.BASE_ATTACK_STATS)
    attacks[Action.ATTACK_STRONG] = AttackStats(cost=30, damage=45)
    s = GameState.new_game(Archetype.BRUISER, Archetype.BRUISER, balance=BalanceConfig(attacks=attacks))
    s.fighters[0].stamina = 40
    assert Action.ATTACK_STRONG in legal_actions(s)


def test_damage_multiplier_scales_damage_and_stacks_with_rage(make_state):
    b = config.DEFAULT_BALANCE.with_archetype(Archetype.BRUISER, damage_multiplier=1.2)
    s = GameState.new_game(Archetype.BRUISER, Archetype.ROGUE, balance=b)
    s.fighters[0].position, s.fighters[1].position = 6, 7
    s.fighters[0].hp = 112.5          # 50% lost -> +25% rage
    s.fighters[1].shield = 0
    s = apply_action(s, Action.ATTACK_WEAK)
    assert s.fighters[1].hp == pytest.approx(150 - 10 * 1.2 * 1.25)