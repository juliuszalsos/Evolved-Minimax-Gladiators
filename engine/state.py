"""Game state data structures.

States are cheap to copy because Minimax clones them constantly.
rules.py should never mutate a state in place; it should copy first.
"""

from dataclasses import dataclass, field, replace

from . import constants as c
from .archetypes import Archetype, ArchetypeStats
from .config import DEFAULT_BALANCE, BalanceConfig


@dataclass
class Fighter:
    archetype: Archetype
    stats: ArchetypeStats      # the numbers this fighter was built from
    hp: float
    shield: float
    stamina: float
    position: int
    turns_taken: int = 0       # used for the Rogue's every-3rd-turn bonus move

    @classmethod
    def create(
        cls,
        archetype: Archetype,
        position: int,
        stats: ArchetypeStats | None = None,
    ) -> "Fighter":
        """Build a fresh fighter at full resources.

        Pass `stats` to override the baseline (e.g. a GA chromosome).
        """
        stats = stats or c.BASE_ARCHETYPE_STATS[archetype]
        return cls(
            archetype=archetype,
            stats=stats,
            hp=stats.max_hp,
            shield=stats.start_shield,
            stamina=stats.max_stamina,
            position=position,
        )

    @property
    def max_hp(self) -> int:
        return self.stats.max_hp

    @property
    def max_shield(self) -> int:
        # Shield regeneration (Paladin sleep) is capped at the starting value.
        return self.stats.start_shield

    @property
    def max_stamina(self) -> int:
        return self.stats.max_stamina

    @property
    def is_dead(self) -> bool:
        return self.hp <= 0

    def copy(self) -> "Fighter":
        # stats is frozen/immutable, so sharing the reference is safe.
        return replace(self)


@dataclass
class GameState:
    fighters: tuple[Fighter, Fighter]
    current_player: int = 0    # index into fighters; 0 moves first
    turn_count: int = 0        # total turns completed by both sides
    bonus_phase: bool = False  # True while the active fighter takes a bonus action
    # Attack costs/damage (and the stat table the fighters were built from).
    # Immutable, so every copy shares the same instance.
    balance: BalanceConfig = field(default=DEFAULT_BALANCE, repr=False)
    # Turns completed since anyone took damage (the turn of the hit counts 0).
    quiet_turns: int = 0
    # Anti-stall crowd rule on/off for this match (see constants).
    anti_stall: bool = False
    # Playable tiles (inclusive). The whole board unless the crowd closed in.
    arena_lo: int = 0
    arena_hi: int = c.BOARD_SIZE - 1

    @classmethod
    def new_game(
        cls,
        player_archetype: Archetype,
        ai_archetype: Archetype,
        player_stats: ArchetypeStats | None = None,
        ai_stats: ArchetypeStats | None = None,
        balance: BalanceConfig | None = None,
        anti_stall: bool = False,
    ) -> "GameState":
        """Start a match. Fighters are built from `balance` (the baseline by
        default); player_stats / ai_stats override a single fighter."""
        balance = balance or DEFAULT_BALANCE
        return cls(
            fighters=(
                Fighter.create(
                    player_archetype,
                    c.PLAYER_START,
                    player_stats or balance.stats(player_archetype),
                ),
                Fighter.create(
                    ai_archetype, c.AI_START, ai_stats or balance.stats(ai_archetype)
                ),
            ),
            balance=balance,
            anti_stall=anti_stall,
        )

    @property
    def crowd_closing_in(self) -> bool:
        """True while the anti-stall rule is shrinking the arena."""
        return (
            self.anti_stall
            and self.quiet_turns >= c.ANTI_STALL_QUIET_TURNS
            and self.arena_hi - self.arena_lo + 1 > c.ARENA_MIN_WIDTH
        )

    @property
    def active(self) -> Fighter:
        return self.fighters[self.current_player]

    @property
    def opponent(self) -> Fighter:
        return self.fighters[1 - self.current_player]

    @property
    def distance(self) -> int:
        return abs(self.fighters[0].position - self.fighters[1].position)

    def toward_direction(self, player_index: int) -> int:
        """+1 if 'toward the opponent' means increasing tile index, else -1.

        'Away' is the opposite sign. Fighters can hop over each other, so
        this is recomputed from current positions rather than stored.
        """
        me = self.fighters[player_index]
        other = self.fighters[1 - player_index]
        return 1 if other.position > me.position else -1

    def copy(self) -> "GameState":
        return GameState(
            fighters=(self.fighters[0].copy(), self.fighters[1].copy()),
            current_player=self.current_player,
            turn_count=self.turn_count,
            bonus_phase=self.bonus_phase,
            balance=self.balance,
            quiet_turns=self.quiet_turns,
            anti_stall=self.anti_stall,
            arena_lo=self.arena_lo,
            arena_hi=self.arena_hi,
        )