import json
import random

import pytest

from engine import config
from engine.archetypes import Archetype
from ga import genome as G
from ga.evolve import MIN_EVALS_FOR_FINAL, Candidate, GAConfig, GeneticAlgorithm, pick_final
from ga.fitness import MATCHUPS, Evaluation, MatchupRecord, fitness_from_rates, score
from ga.install import install
from ga.report import build_report
from ga.runner import GameTask, collect, matchup_tasks, play_game

P, B, R = Archetype.PALADIN, Archetype.BRUISER, Archetype.ROGUE


@pytest.fixture(autouse=True)
def default_gene_set():
    """Tests may switch the gene set; always restore the default."""
    G.configure(False)
    yield
    G.configure(False)


# ---- genome ------------------------------------------------------------------
def test_baseline_round_trips_and_is_valid():
    assert G.decode(G.BASELINE_GENOME) == config.DEFAULT_BALANCE
    assert G.is_valid(G.BASELINE_GENOME)
    assert G.distance(G.BASELINE_GENOME) == 0


def test_bounds_are_plus_minus_25_percent():
    assert G.BOUND_FRACTION == 0.25
    for g in G.GENES:
        assert g.lo >= g.baseline * 0.75 - 1e-9 and g.hi <= g.baseline * 1.25 + 1e-9


def test_rogue_movement_stays_free():
    assert "Rogue.movement_cost_multiplier" not in G.GENE_NAMES
    rng = random.Random(0)
    assert G.decode(G.random_genome(rng)).stats(R).movement_cost_multiplier == 0


def test_identity_and_attack_order_rules():
    genome = list(G.BASELINE_GENOME)
    i = G.GENE_NAMES.index
    genome[i("Paladin.max_hp")] = 180
    genome[i("Bruiser.max_hp")] = 175
    assert "Bruiser must have the most HP" in G.violations(tuple(genome))
    genome = list(G.BASELINE_GENOME)
    genome[i("Rogue.max_stamina")] = 160
    genome[i("Bruiser.max_stamina")] = 170
    assert "Rogue must have the most stamina" in G.violations(tuple(genome))
    genome = list(G.BASELINE_GENOME)
    genome[i("attack.medium.cost")] = 43
    genome[i("attack.heavy.cost")] = 40
    assert any("cost must rise" in v for v in G.violations(tuple(genome)))


def test_operators_always_return_valid_genomes_within_bounds():
    rng = random.Random(1)
    pop = [G.random_genome(rng) for _ in range(40)]
    for _ in range(300):
        a, b = rng.sample(pop, 2)
        child = G.mutate(G.crossover(a, b, rng), rng, 0.15, 0.15)
        assert G.is_valid(child)
        assert all(g.lo <= v <= g.hi for g, v in zip(G.GENES, child))
        assert all(isinstance(v, int) for g, v in zip(G.GENES, child) if g.integer)


def test_mutation_changes_something():
    rng = random.Random(2)
    assert all(G.mutate(G.BASELINE_GENOME, rng, 0.03, 0.05) != G.BASELINE_GENOME for _ in range(50))


def test_diversity_measure():
    rng = random.Random(3)
    assert G.diversity([G.BASELINE_GENOME] * 10) == 0
    assert 0.2 < G.diversity([G.random_genome(rng) for _ in range(100)]) < 0.35


# ---- fitness -----------------------------------------------------------------
def test_fitness_formula_matches_the_worked_example():
    f = fitness_from_rates([0.55, 0.45, 0.60], timeout_rate=0.02, distance=0.25)
    assert f.rms == pytest.approx(0.0707, abs=1e-4)
    assert f.max_dev == pytest.approx(0.10)
    assert f.value == pytest.approx(-(0.0707 + 0.05 + 0.01 + 0.0125), abs=1e-3)
    assert fitness_from_rates([0.5, 0.5, 0.5], 0, 0).value == 0


def test_draws_count_half_and_records_pool():
    r = MatchupRecord()
    r.add(True, False, 30, a_first=True)
    r.add(None, True, 100, a_first=False)
    assert r.win_rate == 0.75 and r.timeouts == 1 and r.first_mover_wins == 1
    other = MatchupRecord()
    other.add(False, False, 20, a_first=True)
    r.merge(other)
    assert r.games == 3 and r.win_rate == pytest.approx(0.5)


def test_class_win_rates_from_matchups():
    ev = Evaluation()
    for winner_is_a, m in ((True, (P, B)), (True, (P, R)), (False, (B, R))):
        ev.records[m].add(winner_is_a, False, 10, True)
    rates = ev.class_win_rates()
    assert rates[P] == 1.0 and rates[B] == 0.0 and rates[R] == 0.5


# ---- runner ------------------------------------------------------------------
def test_matchup_tasks_cover_every_matchup_from_both_seats():
    tasks = matchup_tasks("k", config.DEFAULT_BALANCE, 3, 2, random.Random(0))
    assert len(tasks) == 3 * 3 * 2
    for m in MATCHUPS:
        seats = [t.a_first for t in tasks if t.matchup == m]
        assert seats.count(True) == seats.count(False) == 3


def test_games_are_repeatable_and_seat_is_respected():
    task = GameTask("k", config.DEFAULT_BALANCE, (P, R), False, 2, seed=5)
    assert play_game(task) == play_game(task)
    outcome = play_game(task)
    assert outcome.winner in (P, R, None)
    ev = collect([outcome])["k"]
    assert ev.records[(P, R)].games == 1 and ev.records[(P, R)].games_a_first == 0


# ---- GA ----------------------------------------------------------------------
def test_final_pick_ignores_lucky_one_off_measurements():
    lucky = Candidate(G.random_genome(random.Random(4)), evals=1)
    lucky.evaluation.records[(P, B)].add(True, False, 10, True)
    lucky.evaluation.records[(P, B)].add(False, False, 10, False)
    steady = Candidate(G.BASELINE_GENOME, evals=3)
    for m in MATCHUPS:
        for _ in range(6):
            steady.evaluation.records[m].add(True, False, 10, True)
        for _ in range(4):
            steady.evaluation.records[m].add(False, False, 10, False)
    assert lucky.fitness.value > steady.fitness.value     # lucky looks better...
    assert pick_final({1: lucky, 2: steady}) is steady    # ...but is not trusted


def test_tiny_run_writes_every_output_and_installs(tmp_path):
    cfg = GAConfig(
        minutes=0.3, validate_minutes=0.04, depth=1, validate_depth=2, population=4,
        games_per_seat=1, baseline_games_per_seat=1, workers=1, seed=0,
        finalists=2, finalist_depth=2, finalist_minutes=0.04,
    )
    run_dir = GeneticAlgorithm(cfg, tmp_path / "run", log=lambda *_: None).run()
    for name in ("run_config.json", "run_status.json", "baseline.csv", "generations.csv",
                 "evaluations.csv", "best_balance.json", "best_meta.json", "validation.csv",
                 "finalists.csv", "finalist_matchups.csv", "summary.md"):
        assert (run_dir / name).exists(), name
    best = config.load(run_dir / "best_balance.json")
    assert G.is_valid(G.encode(best))
    summary = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "## Verdict" in summary and "## Stat changes" in summary
    assert "## Finalist round" in summary
    meta = json.loads((run_dir / "best_meta.json").read_text())
    assert meta["chosen_by"].startswith("finalist round") and meta["finalist_games"] > 0
    assert json.loads((run_dir / "run_status.json").read_text())["generations"] >= 1

    target = tmp_path / "archetypes.json"
    config.save(config.DEFAULT_BALANCE, target)
    install(run_dir, target)
    assert config.load(target) == best
    assert (tmp_path / "archetypes.backup.json").exists()
    build_report(run_dir)   # rebuilding the report works from the files alone


# ---- specialties fallback ----------------------------------------------------
def test_specialty_genes_are_off_by_default():
    assert len(G.GENES) == 20
    assert not any("rage" in n or "regen" in n or "bonus" in n for n in G.GENE_NAMES)


def test_evolve_specialties_adds_four_genes():
    G.configure(True)
    names = set(G.GENE_NAMES)
    assert {"Paladin.sleep_shield_regen", "Bruiser.rage_per_hp_pct_lost",
            "Bruiser.rage_cap", "Rogue.bonus_move_interval"} <= names
    assert len(G.GENES) == 24
    assert G.decode(G.BASELINE_GENOME) == config.DEFAULT_BALANCE
    interval = G.GENES[G.GENE_NAMES.index("Rogue.bonus_move_interval")]
    assert (interval.lo, interval.hi) == (2, 4)
    rage = G.GENES[G.GENE_NAMES.index("Bruiser.rage_per_hp_pct_lost")]
    assert rage.lo == pytest.approx(0.00375) and rage.hi == pytest.approx(0.00625)
    rng = random.Random(5)
    seen = {G.decode(G.random_genome(rng)).stats(B).rage_per_hp_pct_lost for _ in range(30)}
    assert len(seen) > 5      # enough precision to actually evolve


def test_specialty_run_records_its_gene_set(tmp_path):
    cfg = GAConfig(
        minutes=0.2, validate_minutes=0.03, depth=1, validate_depth=1, population=4,
        games_per_seat=1, baseline_games_per_seat=1, workers=1, seed=1,
        finalists=2, finalist_depth=1, finalist_minutes=0.03, evolve_specialties=True,
    )
    run_dir = GeneticAlgorithm(cfg, tmp_path / "run", log=lambda *_: None).run()
    assert json.loads((run_dir / "run_config.json").read_text())["evolve_specialties"] is True
    G.configure(False)          # the report must switch back to the run's gene set itself
    build_report(run_dir)
    assert "Bruiser rage cap" in (run_dir / "summary.md").read_text(encoding="utf-8")


def test_final_pick_needs_three_measurements():
    assert MIN_EVALS_FOR_FINAL == 3


# ---- speed check and verdicts ------------------------------------------------
def test_speed_check_estimates_and_warnings():
    from ga.evolve import plan_estimates, plan_warnings
    cfg = GAConfig()                                   # defaults: pop 24, 10 per seat
    slow = plan_estimates(cfg, sec_per_game=0.27, evolution_seconds=40 * 60)
    assert slow["generations"] == 6                    # 1,440 games x 0.27 s = 389 s each
    assert slow["validation_games_per_matchup"] < 25
    assert any("generations fit" in t for t in plan_warnings(cfg, slow))
    fast = plan_estimates(cfg, sec_per_game=0.06, evolution_seconds=40 * 60)
    assert fast["generations"] >= 25 and not any("generations" in t for t in plan_warnings(cfg, fast))


def test_report_will_not_call_tiny_samples_balanced(tmp_path):
    from ga.report import write_summary

    def m(w, games, margin):
        return {"w": w, "margin": margin, "games": games, "timeouts": 0, "turns": 30.0,
                "first_games": games // 2, "first_wins": 0, "first_mover_wins": games // 2,
                "draws": 0, "wins_a": int(w * games)}
    tiny = {k: m(w, 10, 0.30) for k, w in
            (("Paladin vs Bruiser", 0.4), ("Paladin vs Rogue", 0.4), ("Bruiser vs Rogue", 0.6))}
    data = {"config": {"depth": 4, "validate_depth": 10, "finalist_depth": 6}, "status": {},
            "best": {}, "baseline": tiny, "best_matchups": tiny, "finalist": {}, "finalists": [],
            "validation": tiny, "generations": []}
    text = write_summary(tmp_path, data, []).read_text(encoding="utf-8")
    assert "**Inconclusive.**" in text and "**Balanced.**" not in text
    assert "too noisy to judge" in text

    # Enough GA games but a tiny check: the verdict falls back to the GA's games.
    solid = {k: m(0.52, 240, 0.06) for k in tiny}
    data["best_matchups"] = solid
    text = write_summary(tmp_path, data, []).read_text(encoding="utf-8")
    assert "**Balanced.**" in text and "too few to judge, so the verdict uses" in text