"""The three archetypes and the numbers each one is built from.

ArchetypeStats is the per-class part of a GA chromosome. The baseline values
follow the CSC171 Research Idea document (Zalsos), which wins wherever the
two proposal documents disagree.

This module has no engine imports, so constants.py can re-export from it.
"""

from dataclasses import asdict, dataclass, fields
from enum import Enum


class Archetype(Enum):
    PALADIN = "Paladin"
    BRUISER = "Bruiser"
    ROGUE = "Rogue"


@dataclass(frozen=True)
class ArchetypeStats:
    """One archetype's numbers.

    GA genes (tuned within +-40% of baseline): max_hp, start_shield,
    max_stamina, movement_cost_multiplier, damage_multiplier.
    The remaining fields are class specialties; they stay fixed unless the
    GA fails to reach ~50% win rates, in which case they become genes too.
    """

    max_hp: int
    start_shield: int
    max_stamina: int
    # Multiplier on step/jump stamina cost (Paladin 1.33, Rogue 0.0).
    movement_cost_multiplier: float = 1.0
    # Multiplier on all damage this fighter deals (1.0 = baseline).
    damage_multiplier: float = 1.0
    # --- class specialties ------------------------------------------------
    # Shield gained when sleeping (Paladin: 15).
    sleep_shield_regen: int = 0
    # If True, damage left over after the shield breaks is ignored (Paladin).
    ignores_shield_overflow: bool = False
    # Bruiser rage: +0.5% damage per 1% HP lost, capped at 35%.
    rage_per_hp_pct_lost: float = 0.0
    rage_cap: float = 0.0
    # Rogue: one extra action (any action, attacks included) on every Nth
    # turn (0 = never).
    bonus_move_interval: int = 0

    @property
    def max_effective_hp(self) -> float:
        """Starting Effective HP (HP + shield); see rules.effective_hp."""
        return self.max_hp + self.start_shield

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ArchetypeStats":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown archetype stat(s): {sorted(unknown)}")
        return cls(**data)


BASE_ARCHETYPE_STATS = {
    Archetype.PALADIN: ArchetypeStats(
        max_hp=150,
        start_shield=100,
        max_stamina=150,
        movement_cost_multiplier=1.33,
        sleep_shield_regen=15,
        ignores_shield_overflow=True,
    ),
    Archetype.BRUISER: ArchetypeStats(
        max_hp=225,
        start_shield=25,
        max_stamina=150,
        rage_per_hp_pct_lost=0.005,   # 0.5% damage per 1% HP lost
        rage_cap=0.35,                # capped at +35% damage
    ),
    Archetype.ROGUE: ArchetypeStats(
        max_hp=150,
        start_shield=50,
        max_stamina=200,
        movement_cost_multiplier=0.0,  # movement costs 0 stamina
        bonus_move_interval=3,         # extra action every 3rd turn
    ),
}