"""The 8 actions a fighter can take each turn."""

from enum import Enum

from . import constants as c


class Action(Enum):
    STEP_TOWARD = "step_toward"
    STEP_AWAY = "step_away"
    JUMP_TOWARD = "jump_toward"
    JUMP_AWAY = "jump_away"
    ATTACK_WEAK = "attack_weak"
    ATTACK_MEDIUM = "attack_medium"
    ATTACK_STRONG = "attack_strong"
    SLEEP = "sleep"


MOVEMENT_ACTIONS = (
    Action.STEP_TOWARD,
    Action.STEP_AWAY,
    Action.JUMP_TOWARD,
    Action.JUMP_AWAY,
)

ATTACK_ACTIONS = (
    Action.ATTACK_WEAK,
    Action.ATTACK_MEDIUM,
    Action.ATTACK_STRONG,
)

# Tiles moved relative to the opponent: positive = toward, negative = away.
# rules.py converts this to a board direction via toward_direction().
MOVE_DISTANCE = {
    Action.STEP_TOWARD: c.STEP_DISTANCE,
    Action.STEP_AWAY: -c.STEP_DISTANCE,
    Action.JUMP_TOWARD: c.JUMP_DISTANCE,
    Action.JUMP_AWAY: -c.JUMP_DISTANCE,
}

# Base stamina cost of movement (before the archetype's cost multiplier).
MOVE_COST = {
    Action.STEP_TOWARD: c.STEP_COST,
    Action.STEP_AWAY: c.STEP_COST,
    Action.JUMP_TOWARD: c.JUMP_COST,
    Action.JUMP_AWAY: c.JUMP_COST,
}

ATTACK_COST = {
    Action.ATTACK_WEAK: c.WEAK_ATTACK_COST,
    Action.ATTACK_MEDIUM: c.MEDIUM_ATTACK_COST,
    Action.ATTACK_STRONG: c.STRONG_ATTACK_COST,
}

ATTACK_DAMAGE = {
    Action.ATTACK_WEAK: c.WEAK_ATTACK_DAMAGE,
    Action.ATTACK_MEDIUM: c.MEDIUM_ATTACK_DAMAGE,
    Action.ATTACK_STRONG: c.STRONG_ATTACK_DAMAGE,
}

# Maximum distance (in tiles) at which each attack connects.
ATTACK_RANGE = {
    Action.ATTACK_WEAK: c.WEAK_ATTACK_RANGE,
    Action.ATTACK_MEDIUM: c.MEDIUM_ATTACK_RANGE,
    Action.ATTACK_STRONG: c.STRONG_ATTACK_RANGE,
}

# Tiles the attacker moves toward the target after connecting.
# rules.py should apply min(lunge, distance - 1) so fighters never overlap.
ATTACK_LUNGE = {
    Action.ATTACK_WEAK: 0,
    Action.ATTACK_MEDIUM: 0,
    Action.ATTACK_STRONG: c.STRONG_ATTACK_LUNGE,
}


def is_movement(action: Action) -> bool:
    return action in MOVE_DISTANCE


def is_attack(action: Action) -> bool:
    return action in ATTACK_DAMAGE