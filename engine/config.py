"""Balance configuration: everything the GA is allowed to tune.

A BalanceConfig holds
  * the stats of each archetype (per-class genes), and
  * the stamina cost and damage of each attack (shared by every class).

It is immutable, so a GameState and all of its Minimax copies can share one
instance. load()/save() read and write the JSON stat table
(data/archetypes.json by default) that the GA produces and the game loads.
"""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import constants as c
from .actions import ATTACK_ACTIONS, Action
from .archetypes import BASE_ARCHETYPE_STATS, Archetype, ArchetypeStats

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "archetypes.json"
FORMAT_VERSION = 1


@dataclass(frozen=True)
class AttackStats:
    cost: float
    damage: float


BASE_ATTACK_STATS = {
    Action.ATTACK_WEAK: AttackStats(c.WEAK_ATTACK_COST, c.WEAK_ATTACK_DAMAGE),
    Action.ATTACK_MEDIUM: AttackStats(c.MEDIUM_ATTACK_COST, c.MEDIUM_ATTACK_DAMAGE),
    Action.ATTACK_STRONG: AttackStats(c.STRONG_ATTACK_COST, c.STRONG_ATTACK_DAMAGE),
}


@dataclass(frozen=True)
class BalanceConfig:
    archetypes: dict = field(default_factory=lambda: dict(BASE_ARCHETYPE_STATS))
    attacks: dict = field(default_factory=lambda: dict(BASE_ATTACK_STATS))

    def __post_init__(self):
        missing = set(Archetype) - set(self.archetypes)
        if missing:
            raise ValueError(f"Missing archetype(s): {sorted(a.value for a in missing)}")
        missing = set(ATTACK_ACTIONS) - set(self.attacks)
        if missing:
            raise ValueError(f"Missing attack(s): {sorted(a.value for a in missing)}")

    # ---- lookups ---------------------------------------------------------
    def stats(self, archetype: Archetype) -> ArchetypeStats:
        return self.archetypes[archetype]

    def attack_cost(self, action: Action) -> float:
        return self.attacks[action].cost

    def attack_damage(self, action: Action) -> float:
        return self.attacks[action].damage

    def with_archetype(self, archetype: Archetype, **changes) -> "BalanceConfig":
        """Copy with some of one archetype's stats changed."""
        new = dict(self.archetypes)
        new[archetype] = replace(new[archetype], **changes)
        return replace(self, archetypes=new)

    # ---- (de)serialisation ----------------------------------------------
    def to_dict(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "archetypes": {a.value: s.to_dict() for a, s in self.archetypes.items()},
            "attacks": {
                a.value: {"cost": s.cost, "damage": s.damage}
                for a, s in self.attacks.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BalanceConfig":
        version = data.get("version", FORMAT_VERSION)
        if version != FORMAT_VERSION:
            raise ValueError(f"Unsupported balance file version {version}")
        return cls(
            archetypes={
                Archetype(name): ArchetypeStats.from_dict(stats)
                for name, stats in data["archetypes"].items()
            },
            attacks={
                Action(name): AttackStats(float(v["cost"]), float(v["damage"]))
                for name, v in data["attacks"].items()
            },
        )


DEFAULT_BALANCE = BalanceConfig()


def save(balance: BalanceConfig, path: str | Path = DEFAULT_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(balance.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def load(path: str | Path = DEFAULT_PATH) -> BalanceConfig:
    return BalanceConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def load_or_default(path: str | Path = DEFAULT_PATH) -> BalanceConfig:
    """Load the stat table, or fall back to the baseline if there is none."""
    path = Path(path)
    return load(path) if path.exists() else DEFAULT_BALANCE