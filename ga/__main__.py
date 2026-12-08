"""Command line for the GA. Run from the project root:

    python -m ga run [options]
    python -m ga report runs/<run>
    python -m ga install runs/<run>
"""

import argparse
import sys

from .evolve import GAConfig, run_ga
from .install import install
from .report import build_report
from .runner import default_workers

QUICK = dict(
    minutes=3, validate_minutes=0.6, depth=2, validate_depth=4,
    finalists=3, finalist_depth=3, finalist_minutes=0.5,
    population=10, games_per_seat=3, baseline_games_per_seat=5,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ga", description="Archetype balancing GA")
    sub = parser.add_subparsers(dest="command", required=True)

    d = GAConfig()
    run = sub.add_parser("run", help="run the GA (writes runs/<date-time>/)")
    run.add_argument("--minutes", type=float, default=d.minutes, help=f"total time budget (default {d.minutes:g})")
    run.add_argument("--validate-minutes", type=float, default=d.validate_minutes,
                     help=f"time kept at the end for the depth-10 check (default {d.validate_minutes:g})")
    run.add_argument("--depth", type=int, default=d.depth, help=f"AI search depth while evolving (default {d.depth})")
    run.add_argument("--validate-depth", type=int, default=d.validate_depth, help=f"default {d.validate_depth}")
    run.add_argument("--finalists", type=int, default=d.finalists,
                     help=f"top stat sets replayed deeper before choosing (default {d.finalists}; 1 = skip)")
    run.add_argument("--finalist-depth", type=int, default=d.finalist_depth, help=f"default {d.finalist_depth}")
    run.add_argument("--finalist-minutes", type=float, default=d.finalist_minutes,
                     help=f"time for the finalist round (default {d.finalist_minutes:g})")
    run.add_argument("--evolve-specialties", action="store_true",
                     help="fallback: also evolve Paladin shield regen, Bruiser rage, Rogue bonus interval")
    run.add_argument("--population", type=int, default=d.population, help=f"default {d.population}")
    run.add_argument("--games", type=int, default=d.games_per_seat,
                     help=f"games per matchup per seat per evaluation (default {d.games_per_seat})")
    run.add_argument("--workers", type=int, default=default_workers(),
                     help=f"parallel processes (default {default_workers()} = logical CPUs)")
    run.add_argument("--seed", type=int, default=None, help="make the run repeatable")
    run.add_argument("--out", default="runs", help="folder for run results (default runs)")
    run.add_argument("--quick", action="store_true", help="3-minute smoke test with tiny settings")

    rep = sub.add_parser("report", help="rebuild summary.md and charts for a run")
    rep.add_argument("run_dir")
    ins = sub.add_parser("install", help="use a run's stats in the game (backs up the old file)")
    ins.add_argument("run_dir")

    args = parser.parse_args(argv)
    if args.command == "run":
        cfg = GAConfig(
            minutes=args.minutes, validate_minutes=args.validate_minutes, depth=args.depth,
            validate_depth=args.validate_depth, population=args.population,
            games_per_seat=args.games, workers=args.workers, seed=args.seed,
            finalists=args.finalists, finalist_depth=args.finalist_depth,
            finalist_minutes=args.finalist_minutes, evolve_specialties=args.evolve_specialties,
        )
        if args.quick:
            for key, value in QUICK.items():
                setattr(cfg, key, value)
        if cfg.validate_minutes + cfg.finalist_minutes >= cfg.minutes:
            parser.error("--validate-minutes + --finalist-minutes must be smaller than --minutes")
        evo = cfg.minutes - cfg.validate_minutes - cfg.finalist_minutes
        print(f"GA run: {cfg.minutes:g} min total = ~{evo:g} evolving (depth {cfg.depth}) + "
              f"{cfg.finalist_minutes:g} finalist round (depth {cfg.finalist_depth}) + "
              f"{cfg.validate_minutes:g} validation (depth {cfg.validate_depth}).")
        print(f"Population {cfg.population}, {cfg.workers} workers"
              + (", class specialties EVOLVE too" if cfg.evolve_specialties else "")
              + ". Ctrl+C stops early and keeps results.\n")
        run_dir = run_ga(cfg, args.out)
        print(f"\nDone. Results in {run_dir}")
        print(f"Read {run_dir / 'summary.md'}, then install with: python -m ga install {run_dir}")
    elif args.command == "report":
        print(f"Written: {build_report(args.run_dir)}")
    elif args.command == "install":
        path = install(args.run_dir)
        print(f"Installed {args.run_dir} stats into {path} (previous file backed up as archetypes.backup.json).")
    return 0


if __name__ == "__main__":
    sys.exit(main())