"""Game rules: legal actions, applying actions, damage, and win checks.

This module never mutates the state it is given. apply_action() returns a
new GameState, which keeps Minimax simple and safe.

Movement rules (all positions are tile indices 0..BOARD_SIZE-1):
  * "toward" / "away" are relative to the opponent, not the board.
  * Step toward onto the opponent's tile: hop over and land one tile past.
  * Jump toward that would land on the opponent: collide and stop adjacent.
  * Jump toward that passes the opponent onto a free tile: land there.
  * A toward move that cannot change the position (it would hop or land off
    the board) is still legal: it is a wasted turn and still costs stamina.
  * Away moves that would leave the board are disabled. A jump away that
    only has room for one tile is clamped to that tile.
  * Stamina is always charged for the chosen movement, even if it is wasted.

Attack costs and damage come from state.balance (a config.BalanceConfig) so
the GA can tune them per match; attack ranges and lunge are fixed rules.

Turn cap: a game that reaches MAX_TURNS is won by the fighter with the higher
Effective HP percentage (see winner()).

Anti-stall (only when state.anti_stall): state.quiet_turns counts individual
fighter turns completed since anyone took damage. From ANTI_STALL_QUIET_TURNS
on, walls move one tile inward only at the end of fighter 1's turn (a full
round), down to ARENA_MIN_WIDTH tiles. Fighters caught by a wall are pushed
inward. All movement rules use the current walls as the board edges.

Stamina rule (overexertion): an action is allowed whenever the fighter has any
stamina left, even if it costs more. Stamina is floored at 0, so the fighter
is then unable to do anything but Sleep (Rogue included) until it recovers.
"""

from . import constants as c
from .actions import (
    ATTACK_ACTIONS,
    ATTACK_LUNGE,
    ATTACK_RANGE,
    MOVE_COST,
    MOVEMENT_ACTIONS,
    Action,
    is_attack,
    is_movement,
)
from .config import DEFAULT_BALANCE, BalanceConfig
from .state import Fighter, GameState

# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _in_board(state: GameState, tile: int) -> bool:
    return state.arena_lo <= tile <= state.arena_hi


def _clamp(state: GameState, tile: int) -> int:
    return max(state.arena_lo, min(state.arena_hi, tile))


def movement_cost(fighter: Fighter, action: Action) -> float:
    """Stamina cost of a movement action after the archetype's multiplier."""
    return round(MOVE_COST[action] * fighter.stats.movement_cost_multiplier, 4)


def can_afford(fighter: Fighter, cost: float) -> bool:
    """At 0 stamina nothing but Sleep is allowed, free actions included.

    With any stamina left: allowed if ALLOW_OVEREXERTION, else only when the
    fighter can pay the full cost.
    """
    if fighter.stamina <= 0:
        return False
    return c.ALLOW_OVEREXERTION or fighter.stamina >= cost


def spend(fighter: Fighter, cost: float) -> None:
    fighter.stamina = max(0, round(fighter.stamina - cost, 4))


def rage_bonus(fighter: Fighter) -> float:
    """Bruiser damage bonus: +0.5% damage per 1% HP lost, capped at 35%."""
    stats = fighter.stats
    if stats.rage_per_hp_pct_lost <= 0:
        return 0.0
    pct_lost = (1 - fighter.hp / fighter.max_hp) * 100
    return min(stats.rage_cap, stats.rage_per_hp_pct_lost * pct_lost)


def attack_damage(
    fighter: Fighter, action: Action, balance: BalanceConfig = DEFAULT_BALANCE
) -> float:
    """Damage dealt before shields: base x class multiplier x (1 + rage)."""
    return (
        balance.attack_damage(action)
        * fighter.stats.damage_multiplier
        * (1 + rage_bonus(fighter))
    )


def effective_hp(fighter: Fighter) -> float:
    """Total damage needed to kill the fighter: HP + shield.

    Exact for Bruiser and Rogue: every point of damage lands on either the
    shield or HP (the 75/25 split only changes the order). The Paladin's
    ignored overflow makes its true value slightly higher, but that depends
    on the size of the shield-breaking hit, so it is left out.
    """
    return fighter.hp + fighter.shield


def effective_hp_pct(fighter: Fighter) -> float:
    """Effective HP as a fraction of the fighter's starting Effective HP."""
    return effective_hp(fighter) / fighter.stats.max_effective_hp


def _grants_bonus_move(fighter: Fighter) -> bool:
    """True if the fighter's current turn earns a bonus action (Rogue: every 3rd)."""
    interval = fighter.stats.bonus_move_interval
    return interval > 0 and (fighter.turns_taken + 1) % interval == 0


# --------------------------------------------------------------------------
# Movement
# --------------------------------------------------------------------------
def _away_is_possible(state: GameState, idx: int) -> bool:
    """Away moves need at least one free tile of room behind the fighter."""
    me = state.fighters[idx]
    return _in_board(state, me.position - state.toward_direction(idx))


def resolve_move(state: GameState, idx: int, action: Action) -> int:
    """Return the fighter's new tile after a movement action."""
    me = state.fighters[idx]
    opp = state.fighters[1 - idx]
    toward = state.toward_direction(idx)

    if action is Action.STEP_AWAY:
        return me.position - toward
    if action is Action.JUMP_AWAY:
        return _clamp(state, me.position - 2 * toward)

    if action is Action.STEP_TOWARD:
        target = me.position + toward
        if target == opp.position:          # hop over the opponent
            target += toward
        return target if _in_board(state, target) else me.position

    # Action.JUMP_TOWARD
    target = _clamp(state, me.position + 2 * toward)
    if target == opp.position:              # collide: stop adjacent
        target = opp.position - toward
    return target


# --------------------------------------------------------------------------
# Damage
# --------------------------------------------------------------------------
def apply_damage(target: Fighter, damage: float) -> None:
    """Apply damage to a fighter in place (call only on copied states).

    With shield up: the shield takes 75% and HP takes 25%. If the shield's
    share exceeds what is left, the excess goes to HP, unless the target
    ignores shield overflow (Paladin), in which case it is discarded.
    """
    if target.shield > 0:
        shield_share = damage * c.SHIELD_ABSORB_PCT
        hp_share = damage * c.HP_BLEED_PCT
        if shield_share > target.shield:
            overflow = shield_share - target.shield
            target.shield = 0
            if not target.stats.ignores_shield_overflow:
                hp_share += overflow
        else:
            target.shield -= shield_share
        target.hp -= hp_share
    else:
        target.hp -= damage

    target.hp = max(0, round(target.hp, 4))
    target.shield = max(0, round(target.shield, 4))


# --------------------------------------------------------------------------
# Legal actions
# --------------------------------------------------------------------------
def is_terminal(state: GameState) -> bool:
    return (
        state.fighters[0].is_dead
        or state.fighters[1].is_dead
        or state.turn_count >= c.MAX_TURNS
    )


TIMEOUT_TIE_EPSILON = 1e-9


def winner(state: GameState) -> int | None:
    """Index of the winning fighter, or None (game ongoing or a draw).

    At the turn cap, the fighter with the higher Effective HP percentage
    (HP + shield over starting HP + shield) wins; an exact tie is a draw.
    Percentages, not raw values, so bigger classes do not win timeouts
    automatically.
    """
    if state.fighters[0].is_dead:
        return 1
    if state.fighters[1].is_dead:
        return 0
    if state.turn_count >= c.MAX_TURNS:
        diff = effective_hp_pct(state.fighters[0]) - effective_hp_pct(state.fighters[1])
        if abs(diff) <= TIMEOUT_TIE_EPSILON:
            return None
        return 0 if diff > 0 else 1
    return None


def legal_actions(state: GameState) -> list[Action]:
    if is_terminal(state):
        return []

    idx = state.current_player
    me = state.fighters[idx]
    actions: list[Action] = []

    for action in MOVEMENT_ACTIONS:
        if not can_afford(me, movement_cost(me, action)):
            continue
        if action in (Action.STEP_AWAY, Action.JUMP_AWAY) and not _away_is_possible(
            state, idx
        ):
            continue
        actions.append(action)

    for action in ATTACK_ACTIONS:
        if not can_afford(me, state.balance.attack_cost(action)):
            continue
        if not c.ALLOW_WHIFF_ATTACKS and state.distance > ATTACK_RANGE[action]:
            continue
        actions.append(action)

    actions.append(Action.SLEEP)
    return actions


# --------------------------------------------------------------------------
# Applying an action
# --------------------------------------------------------------------------
def _shrink_arena(state: GameState) -> None:
    """Move both walls one tile inward and push fighters inside them."""
    state.arena_lo += 1
    state.arena_hi -= 1
    left, right = sorted(state.fighters, key=lambda f: f.position)
    left.position = max(left.position, state.arena_lo)
    right.position = min(right.position, state.arena_hi)
    if left.position >= right.position:          # squeezed together
        if left.position == state.arena_lo:
            right.position = left.position + 1
        else:
            left.position = right.position - 1


def _end_turn(state: GameState) -> None:
    state.quiet_turns += 1          # a hit this turn set it to -1, so it ends at 0
    # Fighter 1 finishes the round. Bonus actions finish before _end_turn runs.
    # Never shrink between the human's turn and the AI's turn.
    if state.current_player == 1 and state.crowd_closing_in:
        _shrink_arena(state)
    state.active.turns_taken += 1
    state.current_player = 1 - state.current_player
    state.turn_count += 1


def apply_action(state: GameState, action: Action, validate: bool = True) -> GameState:
    """Return the new state after the active fighter takes `action`.

    validate=False skips the legality check. Only the AI search uses it, and
    only with actions it took from legal_actions(), because the check costs
    about as much as applying the action.
    """
    if validate and action not in legal_actions(state):
        raise ValueError(f"Illegal action {action} for player {state.current_player}")

    s = state.copy()
    idx = s.current_player
    me = s.fighters[idx]
    opp = s.fighters[1 - idx]

    if is_movement(action):
        new_position = resolve_move(s, idx, action)
        spend(me, movement_cost(me, action))
        me.position = new_position

    elif is_attack(action):
        toward = s.toward_direction(idx)
        distance = s.distance
        spend(me, s.balance.attack_cost(action))
        if distance <= ATTACK_RANGE[action]:
            apply_damage(opp, attack_damage(me, action, s.balance))
            s.quiet_turns = -1    # _end_turn brings it to 0
            lunge = min(ATTACK_LUNGE[action], distance - 1)
            me.position += lunge * toward

    else:  # Action.SLEEP
        me.stamina = min(
            me.max_stamina,
            round(me.stamina + me.max_stamina * c.SLEEP_STAMINA_RECOVERY_PCT, 4),
        )
        me.shield = min(me.max_shield, me.shield + me.stats.sleep_shield_regen)

    if opp.is_dead:
        s.quiet_turns = 0
        return s                              # game over, no turn bookkeeping

    if s.bonus_phase:
        s.bonus_phase = False
        _end_turn(s)
    elif _grants_bonus_move(me):
        s.bonus_phase = True                  # same fighter acts again (any action)
    else:
        _end_turn(s)
    return s
