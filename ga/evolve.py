"""The balancing GA: evolve stat sets until the three matchups sit near 50%.

One run, start to finish (all inside the time budget):
  1. Baseline   - measure the current stats (the "before" picture).
  2. Evolution  - generations of selection, crossover and mutation at a
                  shallow search depth, until the evolution time is used up.
  3. Finalists  - the top stat sets are replayed at a deeper depth (6) with
                  equal games each; the best there is the final choice. Stats
                  tuned at depth 4 can play differently against stronger AI,
                  so the choice is made with stronger play.
  4. Validation - replay the chosen stats at depth 10 for fresh evidence.
  5. Report     - summary.md and charts (see report.py).

Everything is written to runs/<date-time>/ as it happens, so a crash or
Ctrl+C still leaves usable results (Ctrl+C skips straight to the report).

Noise handling: survivors (elites) are replayed every generation and their
games are pooled, so leaders end up measured over many more games. The final
pick must have been measured at least three times (MIN_EVALS_FOR_FINAL).
"""

import csv
import json
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from engine import config as engine_config

from . import genome as G
from .fitness import MATCHUP_LABELS, MATCHUP_SHORT, MATCHUPS, Evaluation, score
from .runner import Runner, collect, default_workers, matchup_tasks

MIN_EVALS_FOR_FINAL = 3

# Rough cost of one AI-vs-AI game at each search depth, relative to depth 4
# (measured on two machines; both showed the same ratios).
DEPTH_COST = {1: 0.05, 2: 0.2, 3: 0.45, 4: 1.0, 5: 2.3, 6: 5.5, 7: 12, 8: 27, 9: 60, 10: 125, 11: 260, 12: 550}

# Below these, the speed check at the start of a run prints a warning.
MIN_GENERATIONS = 10
MIN_FINALIST_GAMES = 30      # per matchup, per finalist
MIN_VALIDATION_GAMES = 25    # per matchup


def depth_cost(depth: int) -> float:
    return DEPTH_COST.get(depth, DEPTH_COST[12] * 2 ** (depth - 12))


def plan_estimates(cfg: "GAConfig", sec_per_game: float, evolution_seconds: float) -> dict:
    """What fits in the time budget, given the measured seconds per game
    (wall time, all workers) at the evolution depth."""
    gen_games = cfg.population * cfg.games_per_seat * 6
    gen_seconds = gen_games * sec_per_game
    fin_game = sec_per_game * depth_cost(cfg.finalist_depth) / depth_cost(cfg.depth)
    val_game = sec_per_game * depth_cost(cfg.validate_depth) / depth_cost(cfg.depth)
    finalists = max(1, cfg.finalists)
    return {
        "sec_per_game": round(sec_per_game, 4),
        "generation_seconds": round(gen_seconds, 1),
        "generations": int(max(0.0, evolution_seconds) // gen_seconds) if gen_seconds else 0,
        "finalist_games_per_matchup": int(cfg.finalist_minutes * 60 / fin_game / finalists / 3) if cfg.finalists > 1 else 0,
        "validation_games_per_matchup": int(cfg.validate_minutes * 60 / val_game / 3),
    }


def plan_warnings(cfg: "GAConfig", plan: dict) -> list[str]:
    tips = []
    if plan["generations"] < MIN_GENERATIONS:
        tips.append(
            f"Only ~{plan['generations']} generations fit (aim for {MIN_GENERATIONS}+). "
            f"Try a smaller population/fewer games (e.g. --population 16 --games 6) or more --minutes."
        )
    if cfg.finalists > 1 and plan["finalist_games_per_matchup"] < MIN_FINALIST_GAMES:
        tips.append(
            f"The finalist round fits only ~{plan['finalist_games_per_matchup']} games per matchup per finalist "
            f"(aim for {MIN_FINALIST_GAMES}+). Try more --finalist-minutes, fewer --finalists or a lower --finalist-depth."
        )
    if plan["validation_games_per_matchup"] < MIN_VALIDATION_GAMES:
        tips.append(
            f"The depth-{cfg.validate_depth} check fits only ~{plan['validation_games_per_matchup']} games per matchup "
            f"(aim for {MIN_VALIDATION_GAMES}+). Try --validate-depth 8 or more --validate-minutes."
        )
    return tips


@dataclass
class GAConfig:
    minutes: float = 60.0              # total budget: baseline + evolution + validation
    validate_minutes: float = 12.0     # reserved at the end for the depth-10 check
    depth: int = 4                     # search depth during evolution
    validate_depth: int = 10
    finalists: int = 5                 # top stat sets replayed at finalist_depth
    finalist_depth: int = 6
    finalist_minutes: float = 8.0      # reserved before validation
    population: int = 24
    games_per_seat: int = 10           # per matchup per evaluation: 2x this many games
    baseline_games_per_seat: int = 20
    elites: int = 2
    tournament: int = 3
    crossover_rate: float = 0.9
    mutation_rate: float = 0.15        # chance each gene mutates
    sigma_start: float = 0.15          # mutation step, as a fraction of a gene's range...
    sigma_end: float = 0.03            # ...shrinking to this by the end of evolution
    min_diversity: float = 0.05        # below this, inject random immigrants
    immigrant_fraction: float = 0.2
    workers: int = field(default_factory=default_workers)
    seed: int | None = None
    evolve_specialties: bool = False   # fallback: class specialties become genes too


@dataclass
class Candidate:
    genome: tuple
    evaluation: Evaluation = field(default_factory=Evaluation)
    evals: int = 0                      # how many times it has been measured
    first_generation: int = 0

    @property
    def fitness(self):
        return score(self.evaluation, G.distance(self.genome))


class RunLog:
    """Writes the run folder's CSV and JSON files."""

    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._gen_file = self._csv("generations.csv", GENERATION_COLUMNS)
        self._eval_file = self._csv("evaluations.csv", evaluation_columns())

    def _csv(self, name, columns):
        path = self.dir / name
        with path.open("w", newline="") as f:
            csv.writer(f).writerow(columns)
        return path

    def append(self, path: Path, row: list) -> None:
        with path.open("a", newline="") as f:
            csv.writer(f).writerow(row)

    def generation(self, row: list) -> None:
        self.append(self._gen_file, row)

    def evaluation(self, row: list) -> None:
        self.append(self._eval_file, row)

    def json(self, name: str, data) -> None:
        (self.dir / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def matchups(self, name: str, rows: list[list]) -> None:
        path = self.dir / name
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(MATCHUP_COLUMNS)
            w.writerows(rows)


GENERATION_COLUMNS = [
    "generation", "elapsed_s", "games_total", "best_fitness", "mean_fitness",
    "best_rms", "best_max_dev", "best_timeout", "best_distance", "best_games",
    "w_PB", "w_PR", "w_BR", "diversity", "mutation_sigma", "immigrants", "best_id",
]
def evaluation_columns() -> list[str]:
    """Depends on the gene set chosen with genome.configure()."""
    return [
        "generation", "genome_id", "games", "evals", "fitness", "rms", "max_dev",
        "timeout_rate", "distance", "w_PB", "w_PR", "w_BR", *G.GENE_NAMES,
    ]
FINALIST_COLUMNS = [
    "rank", "genome_id", "chosen", "ga_fitness", "ga_games", "ga_w_PB", "ga_w_PR", "ga_w_BR",
    "finalist_fitness", "finalist_games", "finalist_w_PB", "finalist_w_PR", "finalist_w_BR",
]
MATCHUP_COLUMNS = [
    "stats", "depth", "matchup", "games", "wins_first_named", "wins_second_named",
    "draws", "timeouts", "win_rate", "margin", "avg_turns",
    "first_named_moved_first_games", "first_named_moved_first_wins", "first_mover_wins",
]


def matchup_rows(label: str, depth: int, ev: Evaluation) -> list[list]:
    rows = []
    for m in MATCHUPS:
        r = ev.records[m]
        rows.append([
            label, depth, MATCHUP_LABELS[m], r.games, r.wins_a, r.wins_b, r.draws,
            r.timeouts, round(r.win_rate, 4), round(r.margin, 4), round(r.avg_turns, 1),
            r.games_a_first, r.wins_a_first, r.first_mover_wins,
        ])
    return rows


def _rates(ev: Evaluation) -> list[float]:
    return [round(ev.win_rate(m), 4) for m in MATCHUPS]


def pick_final(candidates: dict) -> Candidate:
    """Best fitness among stat sets measured at least 3 times (luck filter)."""
    pool = [c for c in candidates.values() if c.evals >= MIN_EVALS_FOR_FINAL]
    pool = pool or list(candidates.values())
    return max(pool, key=lambda c: (c.fitness.value, c.evaluation.games))


class GeneticAlgorithm:
    def __init__(self, cfg: GAConfig, run_dir: Path, log=print):
        self.cfg = cfg
        self.say = log
        G.configure(cfg.evolve_specialties)
        self.rng = random.Random(cfg.seed)
        self.log = RunLog(run_dir)
        self.candidates: dict[tuple, Candidate] = {}
        self.games_total = 0
        self.interrupted = False
        self.generations_done = 0
        self.plan: dict = {}

    # ---- measuring ---------------------------------------------------------
    def measure(self, runner: Runner, genomes: list[tuple], games_per_seat: int, generation: int):
        tasks = []
        for genome in genomes:
            balance = G.decode(genome)
            tasks += matchup_tasks(genome, balance, games_per_seat, self.cfg.depth, self.rng)
        results = collect(runner.run(tasks))
        self.games_total += len(tasks)
        for genome in genomes:
            cand = self.candidates.setdefault(genome, Candidate(genome, first_generation=generation))
            cand.evaluation.merge(results[genome])
            cand.evals += 1

    # ---- breeding ----------------------------------------------------------
    def tournament(self, ranked: list[Candidate]) -> tuple:
        picks = self.rng.sample(ranked, min(self.cfg.tournament, len(ranked)))
        return max(picks, key=lambda c: c.fitness.value).genome

    def next_population(self, ranked: list[Candidate], progress: float) -> tuple[list[tuple], int, float]:
        cfg = self.cfg
        sigma = cfg.sigma_start + (cfg.sigma_end - cfg.sigma_start) * min(1.0, progress)
        population = [c.genome for c in ranked[: cfg.elites]]
        seen = set(population)

        immigrants = 0
        current = [c.genome for c in ranked]
        if G.diversity(current) < cfg.min_diversity and progress < 0.75:
            immigrants = max(1, int(cfg.population * cfg.immigrant_fraction))
            for _ in range(immigrants):
                g = G.random_genome(self.rng)
                if g not in seen:
                    population.append(g)
                    seen.add(g)

        attempts = 0
        while len(population) < cfg.population and attempts < cfg.population * 50:
            attempts += 1
            mum = self.tournament(ranked)
            if self.rng.random() < cfg.crossover_rate:
                child = G.crossover(mum, self.tournament(ranked), self.rng)
            else:
                child = mum
            child = G.mutate(child, self.rng, sigma, cfg.mutation_rate)
            if child not in seen:
                population.append(child)
                seen.add(child)
        return population, immigrants, sigma

    # ---- main loop ---------------------------------------------------------
    def run(self) -> Path:
        cfg = self.cfg
        start = time.perf_counter()
        evo_deadline = start + (cfg.minutes - cfg.validate_minutes - cfg.finalist_minutes) * 60
        fin_deadline = start + (cfg.minutes - cfg.validate_minutes) * 60
        val_deadline = start + cfg.minutes * 60

        self.log.json("run_config.json", {
            **asdict(cfg),
            "started": datetime.now().isoformat(timespec="seconds"),
            "bound_fraction": G.BOUND_FRACTION,
            "genes": [asdict(g) for g in G.GENES],
            "fitness": "-(RMS + 0.5*MaxDev + 0.5*T + 0.05*D)",
        })
        runner = Runner(cfg.workers)
        try:
            self.say(f"Baseline: measuring current stats ({cfg.baseline_games_per_seat * 6} games, depth {cfg.depth})...")
            t0 = time.perf_counter()
            self.measure(runner, [G.BASELINE_GENOME], cfg.baseline_games_per_seat, 0)
            sec_per_game = (time.perf_counter() - t0) / (cfg.baseline_games_per_seat * 6)
            base = self.candidates[G.BASELINE_GENOME]
            self.log.matchups("baseline.csv", matchup_rows("baseline", cfg.depth, base.evaluation))
            self._print_rates("Baseline", base)
            self.plan = plan_estimates(cfg, sec_per_game, evo_deadline - time.perf_counter())
            self._report_plan()

            population = [G.BASELINE_GENOME] + [
                G.random_genome(self.rng) for _ in range(cfg.population - 1)
            ]
            generation, immigrants, sigma, last_duration = 0, 0, cfg.sigma_start, 0.0
            while True:
                generation += 1
                gen_start = time.perf_counter()
                if generation > 1 and gen_start + last_duration > evo_deadline:
                    break
                self.measure(runner, population, cfg.games_per_seat, generation)
                ranked = sorted(
                    (self.candidates[g] for g in population),
                    key=lambda c: c.fitness.value, reverse=True,
                )
                self._log_generation(generation, start, ranked, population, sigma, immigrants)
                self.generations_done = generation
                last_duration = time.perf_counter() - gen_start
                progress = (time.perf_counter() - start) / max(1.0, evo_deadline - start)
                population, immigrants, sigma = self.next_population(ranked, progress)

            leader = pick_final(self.candidates)
            self._write_final(leader)
            self.say(f"\nEvolution done: {self.generations_done} generations, {self.games_total:,} games.")
            self._print_rates(f"Evolution leader (depth {cfg.depth})", leader)
            if cfg.finalists > 1 and cfg.finalist_minutes > 0:
                final = self.finalist_round(runner, fin_deadline)
            else:
                final = leader
            self.validate(runner, final, val_deadline)
            runner.close()
        except KeyboardInterrupt:
            self.interrupted = True
            runner.terminate()
            self.say("\nInterrupted: writing results so far (no validation).")
            if self.candidates:
                self._write_final(pick_final(self.candidates))
        self._finish_status(start)
        return self.log.dir

    def _finish_status(self, start: float) -> None:
        self.log.json("run_status.json", {
            "finished": datetime.now().isoformat(timespec="seconds"),
            "interrupted": self.interrupted,
            "generations": self.generations_done,
            "games_total": self.games_total,
            "elapsed_minutes": round((time.perf_counter() - start) / 60, 1),
            "speed_check": self.plan,
        })
        from .report import build_report

        try:
            path = build_report(self.log.dir)
            self.say(f"\nReport written: {path}")
        except Exception as exc:  # the data files are what matter; never lose them
            self.say(f"\nCould not write the report ({exc}); data files are intact. "
                     f"Retry with: python -m ga report {self.log.dir}")

    # ---- finalist round -----------------------------------------------------
    def select_finalists(self) -> list[Candidate]:
        """Top stat sets by fitness, preferring those measured 3+ times."""
        key = lambda c: (c.fitness.value, c.evaluation.games)  # noqa: E731
        trusted = [c for c in self.candidates.values() if c.evals >= MIN_EVALS_FOR_FINAL]
        others = [c for c in self.candidates.values() if c.evals < MIN_EVALS_FOR_FINAL]
        picks = sorted(trusted, key=key, reverse=True)[: self.cfg.finalists]
        if len(picks) < self.cfg.finalists:
            picks += sorted(others, key=key, reverse=True)[: self.cfg.finalists - len(picks)]
        return picks

    def finalist_round(self, runner: Runner, deadline: float) -> Candidate:
        """Replay the finalists at finalist_depth, the same number of games
        each, until the time slot ends; the best fitness there wins."""
        cfg = self.cfg
        finalists = self.select_finalists()
        evals = {c.genome: Evaluation() for c in finalists}
        self.say(f"\nFinalist round: top {len(finalists)} stat sets at depth {cfg.finalist_depth}...")
        rounds, round_time, last_report = 0, 0.0, time.perf_counter()
        while True:
            now = time.perf_counter()
            if rounds > 0 and now + round_time > deadline:
                break
            tasks = []
            for c in finalists:
                tasks += matchup_tasks(c.genome, G.decode(c.genome), 1, cfg.finalist_depth, self.rng)
            for genome, ev in collect(runner.run(tasks)).items():
                evals[genome].merge(ev)
            self.games_total += len(tasks)
            rounds += 1
            round_time = time.perf_counter() - now
            if time.perf_counter() - last_report > 30:
                last_report = time.perf_counter()
                left = max(0, deadline - last_report) / 60
                self.say(f"  {rounds * 6} games per finalist so far, ~{left:.0f} min left")

        def deep(c):
            return score(evals[c.genome], G.distance(c.genome))

        ranked = sorted(finalists, key=lambda c: deep(c).value, reverse=True)
        winner = ranked[0]
        rows = []
        for rank, c in enumerate(ranked, 1):
            f4, f6 = c.fitness, deep(c)
            rows.append([
                rank, G.genome_id(c.genome), "yes" if c is winner else "",
                round(f4.value, 4), c.evaluation.games, *_rates(c.evaluation),
                round(f6.value, 4), evals[c.genome].games, *_rates(evals[c.genome]),
            ])
        path = self.log.dir / "finalists.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(FINALIST_COLUMNS)
            w.writerows(rows)
        self.log.matchups("finalist_matchups.csv",
                          matchup_rows("finalist", cfg.finalist_depth, evals[winner.genome]))
        self._write_final(winner, deep_fitness=deep(winner), deep_games=evals[winner.genome].games)

        self.say(f"Finalists ranked at depth {cfg.finalist_depth} ({rounds * 6} games each):")
        for row in rows:
            mark = "  <- chosen" if row[2] else ""
            self.say(f"  #{row[0]} {row[1]}  depth {cfg.depth}: {row[3]:+.3f}   depth {cfg.finalist_depth}: {row[8]:+.3f}{mark}")
        self._print_rates(f"Chosen stat set at depth {cfg.finalist_depth}", None, evals[winner.genome])
        return winner

    # ---- validation --------------------------------------------------------
    def validate(self, runner: Runner, final: Candidate, deadline: float) -> None:
        """Replay the final stats at validate_depth until time runs out
        (in rounds of one game per matchup and seat)."""
        cfg = self.cfg
        balance = G.decode(final.genome)
        evaluation = Evaluation()
        rounds, per_round, last_report = 0, 0.0, time.perf_counter()
        self.say(f"\nValidation: replaying the best stats at depth {cfg.validate_depth}...")
        while True:
            now = time.perf_counter()
            if rounds == 0:
                batch = 1                      # always at least one round
            else:
                # Batch several rounds so all workers stay busy, but only as
                # many as still fit before the deadline (no overrun).
                fit = int((deadline - now) // per_round) if per_round else 0
                if fit < 1:
                    break
                batch = min(max(1, cfg.workers), fit)
            tasks = []
            for _ in range(batch):
                tasks += matchup_tasks("final", balance, 1, cfg.validate_depth, self.rng)
            res = collect(runner.run(tasks))
            evaluation.merge(res["final"])
            rounds += batch
            # Time per round, measured on this batch (a batch of one round on
            # several workers overestimates it, which errs on the safe side).
            per_round = (time.perf_counter() - now) / batch
            if time.perf_counter() - last_report > 30:
                last_report = time.perf_counter()
                left = max(0, deadline - last_report) / 60
                self.say(f"  {evaluation.games} games so far, ~{left:.0f} min left")
        self.log.matchups("validation.csv", matchup_rows("final", cfg.validate_depth, evaluation))
        self._print_rates(f"Validation (depth {cfg.validate_depth})", None, evaluation)

    # ---- output helpers ----------------------------------------------------
    def _report_plan(self) -> None:
        cfg, p = self.cfg, self.plan
        self.say(
            f"\nSpeed check: {p['sec_per_game']:.3f} s per depth-{cfg.depth} game on this machine "
            f"({cfg.workers} workers). Expected: ~{p['generations']} generations "
            f"({p['generation_seconds'] / 60:.1f} min each)"
            + (f", ~{p['finalist_games_per_matchup']} finalist games per matchup" if cfg.finalists > 1 else "")
            + f", ~{p['validation_games_per_matchup']} depth-{cfg.validate_depth} check games per matchup."
        )
        for tip in plan_warnings(cfg, p):
            self.say(f"  WARNING: {tip}")
        self.say("")

    def _write_final(self, final: Candidate, deep_fitness=None, deep_games: int = 0) -> None:
        balance = G.decode(final.genome)
        engine_config.save(balance, self.log.dir / "best_balance.json")
        f = final.fitness
        extra = {"chosen_by": f"evolution leader (depth {self.cfg.depth})"}
        if deep_fitness is not None:
            extra = {
                "chosen_by": f"finalist round (depth {self.cfg.finalist_depth})",
                "finalist_fitness": round(deep_fitness.value, 4),
                "finalist_games": deep_games,
            }
        self.log.json("best_meta.json", {
            **extra,
            "genome_id": G.genome_id(final.genome),
            "fitness": round(f.value, 4),
            "rms": round(f.rms, 4),
            "max_dev": round(f.max_dev, 4),
            "timeout_rate": round(f.timeout, 4),
            "distance": round(f.distance, 4),
            "games": final.evaluation.games,
            "evals": final.evals,
            "first_generation": final.first_generation,
            "win_rates": {MATCHUP_LABELS[m]: round(final.evaluation.win_rate(m), 4) for m in MATCHUPS},
            "genes": dict(zip(G.GENE_NAMES, final.genome)),
        })
        self.log.matchups("best_matchups.csv", matchup_rows("best", self.cfg.depth, final.evaluation))

    def _log_generation(self, generation, start, ranked, population, sigma, immigrants):
        # "Best" = the leader that has been measured at least twice, the same
        # rule as the final pick, so charts follow real progress, not luck.
        best = pick_final(self.candidates)
        fb = best.fitness
        mean = sum(c.fitness.value for c in ranked) / len(ranked)
        div = G.diversity(population)
        self.log.generation([
            generation, round(time.perf_counter() - start, 1), self.games_total,
            round(fb.value, 4), round(mean, 4), round(fb.rms, 4), round(fb.max_dev, 4),
            round(fb.timeout, 4), round(fb.distance, 4), best.evaluation.games,
            *_rates(best.evaluation), round(div, 4), round(sigma, 4), immigrants,
            G.genome_id(best.genome),
        ])
        for c in ranked:
            f = c.fitness
            self.log.evaluation([
                generation, G.genome_id(c.genome), c.evaluation.games, c.evals,
                round(f.value, 4), round(f.rms, 4), round(f.max_dev, 4), round(f.timeout, 4),
                round(f.distance, 4), *_rates(c.evaluation), *c.genome,
            ])
        self._write_final(best)
        rates = "  ".join(
            f"{MATCHUP_SHORT[m]} {best.evaluation.win_rate(m):.0%}" for m in MATCHUPS
        )
        self.say(
            f"Gen {generation:3d} | leader {fb.value:+.3f} ({rates}, {best.evaluation.games} games) | mean {mean:+.3f} | "
            f"diversity {div:.2f} | {time.perf_counter() - start:5.0f}s"
        )

    def _print_rates(self, title, cand, evaluation=None):
        ev = evaluation or cand.evaluation
        self.say(f"{title}:")
        for m in MATCHUPS:
            r = ev.records[m]
            self.say(f"  {MATCHUP_LABELS[m]:20} {r.win_rate:6.1%} ± {r.margin:.0%}  ({r.games} games)")


def new_run_dir(root: str | Path = "runs") -> Path:
    return Path(root) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def run_ga(cfg: GAConfig, root: str | Path = "runs", log=print) -> Path:
    return GeneticAlgorithm(cfg, new_run_dir(root), log).run()