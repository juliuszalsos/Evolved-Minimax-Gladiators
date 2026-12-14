"""Game constants and baseline archetype stats.

Values marked PLACEHOLDER are not defined in the proposal documents yet.
They live here so they are easy to tune (and later for the GA to override).
Where the two source documents conflicted, the CSC171 Research Idea
document was followed.
"""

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
MAX_TURNS = 100          # at the cap, higher Effective HP % wins (rules.winner)

# Anti-stall "crowd" rule. Off by default; the game turns it on for human
# games on Medium and Hard (GameState.anti_stall). Five full rounds without
# damage trigger the crowd: quiet_turns counts individual fighter turns,
# so five rounds equal ten fighter turns. Walls move only at the end of
# fighter 1's turn, including any bonus action, once per full quiet round.
# Both arena walls move one tile inward, until the arena is ARENA_MIN_WIDTH
# tiles wide (then nobody can stay out of heavy-attack range). The walls stop
# while someone keeps landing hits, but never move back out.
ANTI_STALL_QUIET_TURNS = 10
ARENA_MIN_WIDTH = 3

# --------------------------------------------------------------------------
# Stamina costs
# --------------------------------------------------------------------------
STEP_COST = 10
JUMP_COST = 25
SLEEP_STAMINA_RECOVERY_PCT = 0.33   # fraction of max stamina restored

# Attacks: stamina cost, base damage, range (tiles). Costs and damage are
# baseline values only: matches read them from config.BalanceConfig, which
# the GA tunes (+-40%). Ranges are fixed rules.
# Stronger attacks cost
# more stamina. The Strong (heavy) attack's cost already includes its lunge.
WEAK_ATTACK_COST = 15          # PLACEHOLDER
WEAK_ATTACK_DAMAGE = 10        # PLACEHOLDER
WEAK_ATTACK_RANGE = 1
MEDIUM_ATTACK_COST = 35        # PLACEHOLDER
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
# Archetypes (defined in archetypes.py, re-exported for existing imports)
# --------------------------------------------------------------------------
from .archetypes import Archetype, ArchetypeStats, BASE_ARCHETYPE_STATS  # noqa: E402,F401
