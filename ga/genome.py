"""Chromosome encoding for the balancing GA.

A genome is a tuple of numbers, one per evolvable gene, in GENES order.
decode() turns it into an engine BalanceConfig; encode() goes the other way.

Genes (each limited to +-BOUND_FRACTION of its baseline value):
  * per class: max_hp, start_shield, max_stamina, movement_cost_multiplier,
    damage_multiplier
  * shared: cost and damage of the weak, medium and heavy attacks
A gene whose baseline is 0 has a zero-width range and is left out (the
Rogue's movement multiplier: Rogue movement stays free).

Every genome must also pass the rules in violations():
  * identity: Bruiser has the most HP, Paladin the most shield, Rogue the
    most stamina (so balancing never blurs the classes);
  * attacks: weak < medium < heavy in both stamina cost and damage
    ("the stronger the attack, the more stamina it consumes").
Operators that produce an invalid genome retry, and fall back to a parent.

Class specialties are fixed by default. configure(specialties=True) (the
--evolve-specialties fallback) adds them as genes too:
  * Paladin.sleep_shield_regen            (15, +-25%)
  * Bruiser.rage_per_hp_pct_lost, rage_cap (0.5%/1%, 35%, +-25%)
  * Rogue.bonus_move_interval             (3 -> 2..4: it counts whole turns,
                                            so +-25% would allow no change)
The Paladin's overflow rule is on/off, so it always stays on.
"""

import math
import random
from dataclasses import dataclass, replace

from engine.actions import Action
from engine.archetypes import Archetype
from engine.config import DEFAULT_BALANCE, AttackStats, BalanceConfig

BOUND_FRACTION = 0.25

CLASS_FIELDS = (
    "max_hp",
    "start_shield",
    "max_stamina",
    "movement_cost_multiplier",
    "damage_multiplier",
)
INTEGER_FIELDS = {"max_hp", "start_shield", "max_stamina", "sleep_shield_regen", "bonus_move_interval"}
SPECIALTY_GENES = (
    ("Paladin", "sleep_shield_regen"),
    ("Bruiser", "rage_per_hp_pct_lost"),
    ("Bruiser", "rage_cap"),
    ("Rogue", "bonus_move_interval"),
)
# Fields needing more than 3 decimals to move within +-25%.
DECIMALS = {"rage_per_hp_pct_lost": 5}
# Whole-turn intervals: one step either way instead of +-25%.
STEP_RANGES = {"bonus_move_interval": 1}
ATTACKS = (Action.ATTACK_WEAK, Action.ATTACK_MEDIUM, Action.ATTACK_STRONG)
ATTACK_NAMES = {
    Action.ATTACK_WEAK: "weak",
    Action.ATTACK_MEDIUM: "medium",
    Action.ATTACK_STRONG: "heavy",
}

Genome = tuple


@dataclass(frozen=True)
class Gene:
    name: str            # e.g. "Paladin.max_hp" or "attack.heavy.cost"
    baseline: float
    lo: float
    hi: float
    integer: bool
    decimals: int = 3

    @property
    def width(self) -> float:
        return self.hi - self.lo

    def clip(self, value: float) -> float:
        value = min(self.hi, max(self.lo, value))
        return int(round(value)) if self.integer else round(value, self.decimals)

    def normalized(self, value: float) -> float:
        """Position inside the allowed range: 0 = lower bound, 1 = upper."""
        return (value - self.lo) / self.width if self.width else 0.5


def _make_gene(name: str, baseline: float, integer: bool, decimals: int = 3, step: int = 0) -> Gene:
    if step:
        return Gene(name, baseline, baseline - step, baseline + step, integer, decimals)
    lo, hi = baseline * (1 - BOUND_FRACTION), baseline * (1 + BOUND_FRACTION)
    if integer:
        lo, hi = math.ceil(lo - 1e-9), math.floor(hi + 1e-9)
    else:   # round inward to the decimals that values are stored with
        k = 10 ** decimals
        lo, hi = math.ceil(lo * k - 1e-9) / k, math.floor(hi * k + 1e-9) / k
    return Gene(name, baseline, lo, hi, integer, decimals)


def build_genes(baseline: BalanceConfig = DEFAULT_BALANCE, specialties: bool = False) -> tuple[Gene, ...]:
    genes = []
    for archetype in Archetype:
        stats = baseline.stats(archetype)
        fields_ = list(CLASS_FIELDS)
        if specialties:
            fields_ += [f for cls, f in SPECIALTY_GENES if cls == archetype.value]
        for f in fields_:
            gene = _make_gene(
                f"{archetype.value}.{f}", getattr(stats, f), f in INTEGER_FIELDS,
                DECIMALS.get(f, 3), STEP_RANGES.get(f, 0),
            )
            if gene.width > 0:
                genes.append(gene)
    for action in ATTACKS:
        a = baseline.attacks[action]
        genes.append(_make_gene(f"attack.{ATTACK_NAMES[action]}.cost", a.cost, True))
        genes.append(_make_gene(f"attack.{ATTACK_NAMES[action]}.damage", a.damage, True))
    return tuple(genes)


GENES = build_genes()
GENE_NAMES = tuple(g.name for g in GENES)
_INDEX = {g.name: i for i, g in enumerate(GENES)}
SPECIALTIES = False


def configure(specialties: bool) -> None:
    """Choose the gene set for this process (call before any GA work)."""
    global GENES, GENE_NAMES, _INDEX, BASELINE_GENOME, SPECIALTIES
    SPECIALTIES = specialties
    GENES = build_genes(specialties=specialties)
    GENE_NAMES = tuple(g.name for g in GENES)
    _INDEX = {g.name: i for i, g in enumerate(GENES)}
    BASELINE_GENOME = encode(DEFAULT_BALANCE)


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------
def encode(balance: BalanceConfig) -> Genome:
    values = []
    for gene in GENES:
        head, *rest = gene.name.split(".")
        if head == "attack":
            kind, field_name = rest
            action = next(a for a, n in ATTACK_NAMES.items() if n == kind)
            values.append(getattr(balance.attacks[action], field_name))
        else:
            values.append(getattr(balance.stats(Archetype(head)), rest[0]))
    return tuple(gene.clip(v) for gene, v in zip(GENES, values))


def decode(genome: Genome, baseline: BalanceConfig = DEFAULT_BALANCE) -> BalanceConfig:
    per_class: dict[Archetype, dict] = {a: {} for a in Archetype}
    attacks = dict(baseline.attacks)
    for gene, value in zip(GENES, genome):
        head, *rest = gene.name.split(".")
        if head == "attack":
            kind, field_name = rest
            action = next(a for a, n in ATTACK_NAMES.items() if n == kind)
            attacks[action] = replace(attacks[action], **{field_name: value})
        else:
            per_class[Archetype(head)][rest[0]] = value
    archetypes = {
        a: replace(baseline.stats(a), **changes) for a, changes in per_class.items()
    }
    return BalanceConfig(archetypes=archetypes, attacks=attacks)


BASELINE_GENOME = encode(DEFAULT_BALANCE)


def value(genome: Genome, name: str) -> float:
    return genome[_INDEX[name]]


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------
def violations(genome: Genome) -> list[str]:
    """Rule breaks for this genome; an empty list means it is valid."""
    v = lambda name: value(genome, name)  # noqa: E731
    problems = []

    hp = {a: v(f"{a.value}.max_hp") for a in Archetype}
    if not all(hp[Archetype.BRUISER] > hp[a] for a in (Archetype.PALADIN, Archetype.ROGUE)):
        problems.append("Bruiser must have the most HP")
    shield = {a: v(f"{a.value}.start_shield") for a in Archetype}
    if not all(shield[Archetype.PALADIN] > shield[a] for a in (Archetype.BRUISER, Archetype.ROGUE)):
        problems.append("Paladin must have the most shield")
    stamina = {a: v(f"{a.value}.max_stamina") for a in Archetype}
    if not all(stamina[Archetype.ROGUE] > stamina[a] for a in (Archetype.PALADIN, Archetype.BRUISER)):
        problems.append("Rogue must have the most stamina")

    for field_name in ("cost", "damage"):
        weak, medium, heavy = (v(f"attack.{k}.{field_name}") for k in ("weak", "medium", "heavy"))
        if not weak < medium < heavy:
            problems.append(f"attack {field_name} must rise: weak < medium < heavy")
    return problems


def is_valid(genome: Genome) -> bool:
    return not violations(genome)


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------
MAX_TRIES = 100


def random_genome(rng: random.Random) -> Genome:
    """Uniformly random inside the bounds, satisfying the rules."""
    for _ in range(MAX_TRIES * 10):
        genome = tuple(g.clip(rng.uniform(g.lo, g.hi)) for g in GENES)
        if is_valid(genome):
            return genome
    return BASELINE_GENOME


def mutate(genome: Genome, rng: random.Random, sigma_frac: float, rate: float) -> Genome:
    """Gaussian mutation. Each gene mutates with probability `rate` (at least
    one always does); the step's standard deviation is sigma_frac x the gene's
    range width. Retries until valid; returns the input if it never is."""
    for _ in range(MAX_TRIES):
        chosen = [i for i in range(len(GENES)) if rng.random() < rate]
        if not chosen:
            chosen = [rng.randrange(len(GENES))]
        child = list(genome)
        for i in chosen:
            g = GENES[i]
            step = rng.gauss(0, sigma_frac * g.width)
            if g.integer and abs(step) < 1:
                step = 1 if step >= 0 else -1      # integers must actually move
            child[i] = g.clip(child[i] + step)
        child = tuple(child)
        if child != genome and is_valid(child):
            return child
    return genome


def crossover(a: Genome, b: Genome, rng: random.Random) -> Genome:
    """Uniform crossover: each gene comes from either parent with equal chance."""
    for _ in range(MAX_TRIES):
        child = tuple(x if rng.random() < 0.5 else y for x, y in zip(a, b))
        if is_valid(child):
            return child
    return a


# --------------------------------------------------------------------------
# Measures
# --------------------------------------------------------------------------
def distance(genome: Genome) -> float:
    """D: average |change from baseline| as a fraction of the allowed change."""
    total = 0.0
    for g, v in zip(GENES, genome):
        total += abs(v - g.baseline) / (BOUND_FRACTION * abs(g.baseline))
    return total / len(GENES)


def diversity(population: list[Genome]) -> float:
    """Average spread of each gene across the population, in [0, ~0.5].
    Uniformly random genes give ~0.29; identical genomes give 0."""
    if len(population) < 2:
        return 0.0
    spread = 0.0
    for i, g in enumerate(GENES):
        xs = [g.normalized(p[i]) for p in population]
        mean = sum(xs) / len(xs)
        spread += math.sqrt(sum((x - mean) ** 2 for x in xs) / len(xs))
    return spread / len(GENES)


def genome_id(genome: Genome) -> str:
    """Short stable label for a genome (for CSV rows)."""
    import hashlib

    return hashlib.sha1(repr(genome).encode()).hexdigest()[:8]