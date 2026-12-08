"""Play the gladiator game in the terminal.

Run from the project root:   python cli_game.py

Options:
  --seed 42         make the AI's weighted move picks repeatable
  --stats FILE      balance JSON to load (default data/archetypes.json)
  --show-thinking   print the AI's top three moves and their scores

The opponent is the Minimax AI. You choose its difficulty and search depth
before each match.
"""

import argparse
import random

from ai import Difficulty, MinimaxAI
from engine import constants as c
from engine import config
from engine.actions import ATTACK_RANGE, Action, is_attack, is_movement
from engine.constants import Archetype
from engine.rules import (
    apply_action,
    effective_hp_pct,
    is_terminal,
    legal_actions,
    movement_cost,
    winner,
)
from engine.state import GameState

ACTION_NAMES = {
    Action.STEP_TOWARD: "Step toward",
    Action.STEP_AWAY: "Step away",
    Action.JUMP_TOWARD: "Jump toward",
    Action.JUMP_AWAY: "Jump away",
    Action.ATTACK_WEAK: "Weak attack",
    Action.ATTACK_MEDIUM: "Medium attack",
    Action.ATTACK_STRONG: "Heavy attack",
    Action.SLEEP: "Sleep",
}

PLAYER_NAMES = ("You", "AI")
BOARD_MARKERS = ("P", "A")
ARCHETYPES = list(Archetype)
DIFFICULTIES = [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD]
DEFAULT_DEPTH = 6
MAX_DEPTH = 12


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def bar(value: float, maximum: float, width: int = 20) -> str:
    filled = round(width * max(0.0, value) / maximum) if maximum else 0
    return "#" * filled + "." * (width - filled)


def render_board(state: GameState) -> str:
    cells = []
    for tile in range(c.BOARD_SIZE):
        mark = " "
        for i, fighter in enumerate(state.fighters):
            if fighter.position == tile:
                mark = BOARD_MARKERS[i]
        cells.append(f"[{mark}]")
    numbers = "".join(f"{t:^3}" for t in range(c.BOARD_SIZE))
    return "".join(cells) + "\n" + numbers


def render_status(state: GameState) -> str:
    lines = []
    for i, f in enumerate(state.fighters):
        lines.append(
            f"{PLAYER_NAMES[i]:<4} {f.archetype.value:<8} "
            f"HP {bar(f.hp, f.max_hp)} {f.hp:6.1f}/{f.max_hp}  "
            f"SH {f.shield:5.1f}/{f.max_shield}  "
            f"ST {f.stamina:6.1f}/{f.max_stamina}"
        )
    return "\n".join(lines)


def show(state: GameState) -> None:
    print()
    print(f"--- Round {state.turn_count // 2 + 1} " + "-" * 39)
    print(render_board(state))
    print(f"(P = You, A = AI)   distance: {state.distance}")
    print(render_status(state))


def action_label(state: GameState, action: Action) -> str:
    me = state.active
    name = ACTION_NAMES[action]
    if is_movement(action):
        cost = movement_cost(me, action)
        label = f"{name} (stamina {cost:g})"
    elif is_attack(action):
        cost = state.balance.attack_cost(action)
        reach = ATTACK_RANGE[action]
        label = f"{name} (stamina {cost:g}, reach {reach})"
        if state.distance > reach:
            label += " - out of range, will miss"
    else:
        label = f"{name} (+{round(c.SLEEP_STAMINA_RECOVERY_PCT * 100)}% stamina)"
        if me.stats.sleep_shield_regen:
            label = label[:-1] + f", +{me.stats.sleep_shield_regen} shield)"
        cost = 0
    if action is not Action.SLEEP and cost > me.stamina:
        label += " - overexert: stamina drops to 0"
    return label


# --------------------------------------------------------------------------
# Describing what happened
# --------------------------------------------------------------------------
def describe_turn(before: GameState, after: GameState, idx: int, action: Action) -> str:
    who = PLAYER_NAMES[idx]
    me_b, me_a = before.fighters[idx], after.fighters[idx]
    opp_b, opp_a = before.fighters[1 - idx], after.fighters[1 - idx]
    text = f"{who} used {ACTION_NAMES[action]}"

    if is_movement(action):
        if me_b.position == me_a.position:
            text += " but went nowhere (wasted turn)"
        else:
            text += f": tile {me_b.position} -> {me_a.position}"
    elif is_attack(action):
        if before.distance > ATTACK_RANGE[action]:
            text += " and missed (out of range)"
        else:
            shield_loss = opp_b.shield - opp_a.shield
            hp_loss = opp_b.hp - opp_a.hp
            text += f" and hit for {shield_loss:.1f} shield + {hp_loss:.1f} HP"
            if me_b.position != me_a.position:
                text += f" (lunged to tile {me_a.position})"
    else:
        gained = me_a.stamina - me_b.stamina
        text += f": +{gained:.1f} stamina"
        if me_a.shield > me_b.shield:
            text += f", +{me_a.shield - me_b.shield:g} shield"

    if me_a.stamina == 0 and me_b.stamina > 0:
        text += f"  [{who} ran out of stamina and must sleep next turn]"
    if after.bonus_phase and after.current_player == idx:
        text += f"  [{who} gets a bonus action!]"
    return text


# --------------------------------------------------------------------------
# Choosing actions
# --------------------------------------------------------------------------
def choose_ai_action(state: GameState, ai: MinimaxAI, show_thinking: bool) -> Action:
    result = ai.analyse(state)
    if show_thinking and result.depth:
        top = ", ".join(f"{ACTION_NAMES[a]} {score:+.0f}" for a, score in result.ranked[:3])
        print(
            f"  (AI searched depth {result.depth}, {result.nodes:,} positions, "
            f"{result.seconds:.2f}s | top: {top} | played #{result.pick_rank + 1})"
        )
    return result.action


def ask_action(state: GameState) -> Action | None:
    """Prompt the human for an action. Returns None if they quit."""
    actions = legal_actions(state)
    if state.bonus_phase:
        print("\nBonus action! You act again before the AI moves.")
    if actions == [Action.SLEEP]:
        print("\nYou are out of stamina and must sleep.")
    print("\nYour actions:")
    for number, action in enumerate(actions, start=1):
        print(f"  {number}. {action_label(state, action)}")

    while True:
        try:
            raw = input("Choose an action (number, or q to quit): ").strip().lower()
        except EOFError:
            return None
        if raw in ("q", "quit"):
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(actions):
            return actions[int(raw) - 1]
        print("Invalid choice, try again.")


def _ask(prompt: str) -> str | None:
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return None


def choose_difficulty() -> Difficulty | None:
    print("\nChoose the AI difficulty:")
    print("  1. Easy    (usually plays its 3rd-best move, never blunders a loss)")
    print("  2. Medium  (usually plays its 2nd- or 3rd-best move)")
    print("  3. Hard    (always plays its best move)")
    while True:
        raw = _ask("> ")
        if raw is None:
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(DIFFICULTIES):
            return DIFFICULTIES[int(raw) - 1]
        print("Invalid choice, try again.")


def choose_depth() -> int | None:
    print(
        f"\nAI search depth: how many actions ahead it looks (1-{MAX_DEPTH}). "
        f"Higher is stronger but slower; 10 takes up to ~1s per move."
    )
    while True:
        raw = _ask(f"Depth [Enter = {DEFAULT_DEPTH}]: ")
        if raw is None:
            return None
        if raw == "":
            return DEFAULT_DEPTH
        if raw.isdigit() and 1 <= int(raw) <= MAX_DEPTH:
            return int(raw)
        print("Invalid choice, try again.")


def choose_class(
    prompt: str, rng: random.Random, balance: config.BalanceConfig
) -> Archetype | None:
    print(f"\n{prompt}")
    for number, archetype in enumerate(ARCHETYPES, start=1):
        stats = balance.stats(archetype)
        print(
            f"  {number}. {archetype.value:<8} HP {stats.max_hp}, "
            f"Shield {stats.start_shield}, Stamina {stats.max_stamina}"
        )
    print("  r. Random")
    while True:
        try:
            raw = input("> ").strip().lower()
        except EOFError:
            return None
        if raw == "r":
            return rng.choice(ARCHETYPES)
        if raw.isdigit() and 1 <= int(raw) <= len(ARCHETYPES):
            return ARCHETYPES[int(raw) - 1]
        print("Invalid choice, try again.")


# --------------------------------------------------------------------------
# Game loop
# --------------------------------------------------------------------------
def play(
    player_class: Archetype,
    ai_class: Archetype,
    ai: MinimaxAI,
    balance: config.BalanceConfig,
    show_thinking: bool = False,
) -> bool:
    """Play one match. Returns False if the human quit."""
    state = GameState.new_game(player_class, ai_class, balance=balance)
    print(
        f"\nYou are the {player_class.value}. Your opponent is the {ai_class.value} "
        f"({ai.difficulty.value}, depth {ai.depth})."
    )

    while not is_terminal(state):
        idx = state.current_player
        if idx == 0:
            show(state)
            action = ask_action(state)
            if action is None:
                print("\nYou left the arena.")
                return False
        else:
            action = choose_ai_action(state, ai, show_thinking)

        new_state = apply_action(state, action)
        print("\n> " + describe_turn(state, new_state, idx, action))
        state = new_state

    show(state)
    result = winner(state)
    timed_out = not any(f.is_dead for f in state.fighters)
    if timed_out:
        you, ai = (effective_hp_pct(f) * 100 for f in state.fighters)
        print(
            f"\nTime! {c.MAX_TURNS} turns reached. "
            f"Effective HP left - You {you:.1f}%, AI {ai:.1f}%."
        )
    if result == 0:
        print("\nVICTORY! You defeated the AI." if not timed_out else "VICTORY on points!")
    elif result == 1:
        print("\nDEFEAT. The AI defeated you." if not timed_out else "DEFEAT on points.")
    else:
        print("DRAW. Dead even on Effective HP.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Gladiator arena (terminal version)")
    parser.add_argument("--seed", type=int, default=None, help="seed for the AI's weighted picks")
    parser.add_argument(
        "--stats",
        default=str(config.DEFAULT_PATH),
        help="balance JSON to load (falls back to baseline stats if missing)",
    )
    parser.add_argument(
        "--show-thinking", action="store_true", help="print the AI's top moves each turn"
    )
    args = parser.parse_args()
    rng = random.Random(args.seed)
    balance = config.load_or_default(args.stats)

    print("=== GLADIATOR ARENA ===")
    while True:
        player_class = choose_class("Choose your class:", rng, balance)
        if player_class is None:
            break
        ai_class = choose_class("Choose your opponent's class:", rng, balance)
        if ai_class is None:
            break
        difficulty = choose_difficulty()
        if difficulty is None:
            break
        depth = choose_depth()
        if depth is None:
            break
        ai = MinimaxAI(depth=depth, difficulty=difficulty, seed=rng.randrange(2**32))
        if not play(player_class, ai_class, ai, balance, args.show_thinking):
            break
        try:
            again = input("\nPlay again? (y/n): ").strip().lower()
        except EOFError:
            break
        if again != "y":
            break
    print("Thanks for playing!")


if __name__ == "__main__":
    main()