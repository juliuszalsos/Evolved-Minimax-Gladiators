"""Install a run's winning stats as the game's stat table."""

import shutil
from pathlib import Path

from engine import config


def install(run_dir: str | Path, target: str | Path = config.DEFAULT_PATH) -> Path:
    run_dir, target = Path(run_dir), Path(target)
    source = run_dir / "best_balance.json"
    if not source.exists():
        raise FileNotFoundError(f"{source} not found. Is this a GA run folder?")
    balance = config.load(source)            # refuses broken or incomplete files
    if target.exists():
        backup = target.with_name(target.stem + ".backup.json")
        shutil.copyfile(target, backup)
    config.save(balance, target)
    return target