"""Game constants and baseline archetype stats.

Values marked PLACEHOLDER are not defined in the proposal documents yet.
They live here so they are easy to tune (and later for the GA to override).
Where the two source documents conflicted, the CSC171 Research Idea
document was followed.
"""

from dataclasses import dataclass
from enum import Enum

# --------------------------------------------------------------------------
# Battlefield
# --------------------------------------------------------------------------
BOARD_SIZE = 15          # tiles are indexed 0..14
PLAYER_START = 3         # human / first fighter
AI_START = 11            # AI / second fighter
STEP_DISTANCE = 1
JUMP_DISTANCE = 2

# If True, an attack with the target out of range is still a legal action: it
# costs stamina and does nothing (a wasted turn). If False, it is disabled.
ALLOW_WHIFF_ATTACKS = True  # PLACEHOLDER: not specified in the documents

# If True, a fighter with ANY stamina left (> 0) may take an action that costs
# more than they have: stamina drops to 0 and the action works at full effect.
# At 0 stamina the fighter can only Sleep (this includes the Rogue).
# If False, an action needs stamina >= its cost.
ALLOW_OVEREXERTION = True

# Safety cap so two defensive players cannot stall forever.
MAX_TURNS = 100          # PLACEHOLDER: decide how a turn-cap game is scored

# --------------------------------------------------------------------------
# Stamina costs
# --------------------------------------------------------------------------
STEP_COST = 10
JUMP_COST = 25
SLEEP_STAMINA_RECOVERY_PCT = 0.33   # fraction of max stamina restored

# Attacks: stamina cost, base damage, range (tiles). Stronger attacks cost
# more stamina. The Strong (heavy) attack's cost already includes its lunge.
WEAK_ATTACK_COST = 15          # PLACEHOLDER
WEAK_ATTACK_DAMAGE = 10        # PLACEHOLDER
WEAK_ATTACK_RANGE = 1
MEDIUM_ATTACK_COST = 30        # PLACEHOLDER
MEDIUM_ATTACK_DAMAGE = 25      # PLACEHOLDER
MEDIUM_ATTACK_RANGE = 1
STRONG_ATTACK_COST = 50        # PLACEHOLDER
STRONG_ATTACK_DAMAGE = 45      # PLACEHOLDER
STRONG_ATTACK_RANGE = 2        # hits anything within 2 tiles, guaranteed

# Strong attack lunge: the attacker moves this many tiles toward the target
# after the hit, but never onto the target's tile (so at distance 1 it does
# not move; at distance 2 it ends adjacent).
STRONG_ATTACK_LUNGE = 1

# --------------------------------------------------------------------------
# Shield mechanics
# --------------------------------------------------------------------------
SHIELD_ABSORB_PCT = 0.75   # shield takes 75% of incoming damage...
HP_BLEED_PCT = 0.25        # ...and the remaining 25% hits HP directly


# --------------------------------------------------------------------------
# Archetypes
# --------------------------------------------------------------------------
class Archetype(Enum):
    PALADIN = "Paladin"
    BRUISER = "Bruiser"
    ROGUE = "Rogue"


@dataclass(frozen=True)
class ArchetypeStats:
    """One archetype's numbers. This is what a GA chromosome encodes."""

    max_hp: int
    start_shield: int
    max_stamina: int
    # Multiplier on step/jump stamina cost (Paladin 1.33, Rogue 0.0).
    movement_cost_multiplier: float = 1.0
    # Shield gained when sleeping (Paladin: 15).
    sleep_shield_regen: int = 0
    # If True, damage left over after the shield breaks is ignored (Paladin).
    ignores_shield_overflow: bool = False
    # Bruiser rage: +0.5% damage per 1% HP lost, capped at 35%.
    rage_per_hp_pct_lost: float = 0.0
    rage_cap: float = 0.0
    # Rogue: gets one extra action (any action, e.g. two attacks in a row)
    # on every Nth turn (0 = never).
    bonus_move_interval: int = 0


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
        bonus_move_interval=3,         # extra move every 3rd turn
    ),
}