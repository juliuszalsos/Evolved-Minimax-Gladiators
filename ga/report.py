"""Turn a run folder into summary.md and PNG charts.

Reads only the files a run writes, so it can be re-run any time:
    python -m ga report runs/<run>

Charts need matplotlib; without it the summary is still written.
"""

import csv
import json
from pathlib import Path

from . import genome as G

MATCHUP_ORDER = ["Paladin vs Bruiser", "Paladin vs Rogue", "Bruiser vs Rogue"]
SHORT = {"Paladin vs Bruiser": "w_PB", "Paladin vs Rogue": "w_PR", "Bruiser vs Rogue": "w_BR"}
CLASSES = ["Paladin", "Bruiser", "Rogue"]

# Categorical palette (validated: CVD-separable, in fixed order) and text inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
BALANCED_WITHIN = 0.10      # a matchup counts as balanced within 50% +- this
PINNED_EDGE = 0.02          # gene within 2% of its range edge = "pinned"
# A matchup whose 95% margin of error is wider than this is too noisy to judge
# (about 40 games or fewer). Verdicts use only evidence within it.
MAX_MARGIN = 0.15
MIN_FIRST_MOVE_GAMES = 100


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _matchups(rows: list[dict], label: str | None = None) -> dict:
    out = {}
    for r in rows:
        if label is None or r["stats"] == label:
            out[r["matchup"]] = {
                "w": float(r["win_rate"]),
                "margin": float(r["margin"]),
                "games": int(r["games"]),
                "timeouts": int(r["timeouts"]),
                "turns": float(r["avg_turns"]),
                "first_games": int(r["first_named_moved_first_games"]),
                "first_wins": int(r["first_named_moved_first_wins"]),
                "first_mover_wins": int(r.get("first_mover_wins") or 0),
                "draws": int(r["draws"]),
                "wins_a": int(r["wins_first_named"]),
            }
    return out


def load(run_dir: Path) -> dict:
    return {
        "config": _read_json(run_dir / "run_config.json"),
        "status": _read_json(run_dir / "run_status.json"),
        "best": _read_json(run_dir / "best_meta.json"),
        "baseline": _matchups(_read_csv(run_dir / "baseline.csv")),
        "best_matchups": _matchups(_read_csv(run_dir / "best_matchups.csv")),
        "finalist": _matchups(_read_csv(run_dir / "finalist_matchups.csv")),
        "finalists": _read_csv(run_dir / "finalists.csv"),
        "validation": _matchups(_read_csv(run_dir / "validation.csv")),
        "generations": _read_csv(run_dir / "generations.csv"),
    }


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _count(n) -> str:
    return f"{n:,}" if isinstance(n, int) else "?"


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def class_rates(m: dict) -> dict:
    """Class-by-class win-rate grid from the three matchup win rates."""
    grid = {a: {} for a in CLASSES}
    for label, d in m.items():
        a, b = label.split(" vs ")
        grid[a][b] = d["w"]
        grid[b][a] = 1 - d["w"]
    return grid


def class_table(m: dict) -> list[str]:
    grid = class_rates(m)
    lines = ["| Row class wins vs → | Paladin | Bruiser | Rogue | Overall |", "|---|---|---|---|---|"]
    for a in CLASSES:
        cells = [pct(grid[a][b]) if b in grid[a] else "-" for b in CLASSES]
        overall = sum(grid[a].values()) / len(grid[a]) if grid[a] else 0.5
        lines.append(f"| **{a}** | {' | '.join(cells)} | {pct(overall)} |")
    return lines


def balanced(m: dict) -> bool:
    return bool(m) and all(abs(d["w"] - 0.5) <= BALANCED_WITHIN for d in m.values())


def judgeable(m: dict) -> bool:
    return bool(m) and all(d["margin"] <= MAX_MARGIN for d in m.values())


def verdict_line(d: dict) -> str:
    if d["margin"] > MAX_MARGIN:
        return f"inconclusive ({d['games']} games, too few)"
    dev = abs(d["w"] - 0.5)
    if dev <= BALANCED_WITHIN:
        return "balanced"
    if dev - d["margin"] <= BALANCED_WITHIN:
        return "close (within the margin of error)"
    return "**unbalanced**"


# --------------------------------------------------------------------------
# summary.md
# --------------------------------------------------------------------------
def write_summary(run_dir: Path, data: dict, charts: list[str]) -> Path:
    cfg, status, best = data["config"], data["status"], data["best"]
    base, final, val = data["baseline"], data["best_matchups"], data["validation"]
    fin = data["finalist"]
    fdepth = cfg.get("finalist_depth", 6)
    gens = data["generations"]
    out: list[str] = []
    w = out.append

    w("# GA balance run: summary\n")
    w(f"Run folder: `{run_dir.name}`  ")
    w(f"Started {cfg.get('started', '?')}, ran {status.get('elapsed_minutes', '?')} min, "
      f"{status.get('generations', len(gens))} generations, {_count(status.get('games_total'))} games "
      f"(search depth {cfg.get('depth', '?')}, population {cfg.get('population', '?')}, "
      f"limits ±{int(cfg.get('bound_fraction', G.BOUND_FRACTION) * 100)}%"
      + (", **class specialties evolved too**" if cfg.get("evolve_specialties") else "") + ").\n")

    sc = status.get("speed_check") or {}
    if sc:
        w(f"Speed check: {sc['sec_per_game']:.3f} s per depth-{cfg.get('depth', '?')} game on this machine, "
          f"so about {sc['generations']} generations were expected.\n")

    # ---- verdict -----------------------------------------------------------
    w("## Verdict\n")
    # The deepest evidence with enough games to judge decides the verdict.
    vdepth = cfg.get("validate_depth", 10)
    levels = [
        (val, f"the depth-{vdepth} check"),
        (fin, f"the depth-{fdepth} finalist round"),
        (final, f"the GA's own depth-{cfg.get('depth', '?')} games"),
    ]
    levels = [(m, name) for m, name in levels if m]
    usable = [(m, name) for m, name in levels if judgeable(m)]
    evidence, ev_name = usable[0] if usable else (levels[0] if levels else ({}, "no games"))
    if status.get("interrupted"):
        w("> The run was **interrupted**, so there is no depth-10 check. Treat the result as provisional.\n")
    skipped = [(m, name) for m, name in levels if not judgeable(m)]
    for m, name in skipped:
        if usable and m is not evidence:
            g = min(d["games"] for d in m.values())
            w(f"> {name[0].upper() + name[1:]} played only {g} games per matchup "
              f"(± {pct(max(d['margin'] for d in m.values()))}), too few to judge, so the verdict uses {ev_name}.\n")
    if not usable:
        g = min(d["games"] for d in evidence.values()) if evidence else 0
        rates = ", ".join(f"{k} {pct(d['w'])}" for k, d in evidence.items())
        w(f"**Inconclusive.** {ev_name[0].upper() + ev_name[1:]} played only {g} games per matchup "
          f"({rates}), and margins that wide fit both a balanced and an unbalanced game. "
          "A longer run, or settings sized for this machine (see the speed check), is needed.\n")
    elif balanced(evidence):
        w(f"**Balanced.** In {ev_name}, every matchup is within 50% ± {int(BALANCED_WITHIN * 100)} points.\n")
    elif evidence and all(verdict_line(d) != "**unbalanced**" for d in evidence.values()):
        worst = max(evidence.items(), key=lambda kv: abs(kv[1]["w"] - 0.5))
        w(f"**Nearly balanced.** In {ev_name}, the worst matchup is {worst[0]} at {pct(worst[1]['w'])}, "
          f"which is within its margin of error of the 50% ± {int(BALANCED_WITHIN * 100)} target. "
          "More games would tell whether it is really off.\n")
    else:
        worst = max(evidence.items(), key=lambda kv: abs(kv[1]["w"] - 0.5)) if evidence else None
        if worst:
            w(f"**Not balanced yet.** In {ev_name}, the worst matchup is {worst[0]} at {pct(worst[1]['w'])}. "
              f"If a rerun doesn't fix it, try the fallback: let the class specialties evolve too.\n")
    if best:
        w(f"Fitness of the chosen stat set: **{best['fitness']:+.3f}** (0 is perfect) in the GA's "
          f"depth-{cfg.get('depth', '?')} games ({best['games']} games, {best['evals']} rounds)"
          + (f"; **{best['finalist_fitness']:+.3f}** in the depth-{fdepth} finalist round "
             f"({best['finalist_games']} games)" if "finalist_fitness" in best else "") + ".  ")
        w(f"Chosen by: {best.get('chosen_by', 'evolution leader')}.\n")

    # ---- matchups ----------------------------------------------------------
    w("## Matchup win rates (first-named class wins)\n")
    head = f"| Matchup | Before (depth {cfg.get('depth', '?')}) | After (GA games, depth {cfg.get('depth', '?')}) |"
    sep = "|---|---|---|"
    if fin:
        head += f" After (finalists, depth {fdepth}) |"
        sep += "---|"
    if val:
        head += f" After (depth {cfg.get('validate_depth', 10)} check) | Verdict |"
        sep += "---|---|"
    w(head)
    w(sep)
    for mu in MATCHUP_ORDER:
        b, f = base.get(mu), final.get(mu)
        row = f"| {mu} | {pct(b['w'])} ± {pct(b['margin'])} | " if b else f"| {mu} | - | "
        row += f"{pct(f['w'])} ± {pct(f['margin'])} |" if f else "- |"
        if fin:
            row += f" {pct(fin[mu]['w'])} ± {pct(fin[mu]['margin'])} |" if mu in fin else " - |"
        if val and mu in val:
            v = val[mu]
            row += f" {pct(v['w'])} ± {pct(v['margin'])} | {verdict_line(v)} |"
        w(row)
    w("\n*± is the 95% margin of error: the true rate is very likely within that range.*\n")

    w("### Each class against each other class\n")
    w("**Before:**\n")
    out.extend(class_table(base))
    after_label = (f" (depth {cfg.get('validate_depth', 10)} check)" if val
                   else f" (depth {fdepth} finalist round)" if fin else "")
    w(f"\n**After{after_label}:**\n")
    out.extend(class_table(val or fin or final))
    w("")

    # ---- finalists ---------------------------------------------------------
    if data["finalists"]:
        w(f"## Finalist round (depth {fdepth})\n")
        w(f"The top {len(data['finalists'])} stat sets from evolution were replayed at depth {fdepth}, "
          "the same number of games each. The best fitness there was chosen.\n")
        w(f"| Rank | Stat set | Fitness at depth {cfg.get('depth', '?')} | Fitness at depth {fdepth} | "
          f"PB / PR / BR at depth {fdepth} | Chosen |")
        w("|---|---|---|---|---|---|")
        for r in data["finalists"]:
            rates = " / ".join(pct(float(r[k])) for k in ("finalist_w_PB", "finalist_w_PR", "finalist_w_BR"))
            w(f"| {r['rank']} | `{r['genome_id']}` | {float(r['ga_fitness']):+.3f} ({r['ga_games']} games) | "
              f"{float(r['finalist_fitness']):+.3f} ({r['finalist_games']} games) | {rates} | "
              f"{'✔' if r['chosen'] else ''} |")
        first = data["finalists"][0]
        ga_best = max(data["finalists"], key=lambda r: float(r["ga_fitness"]))
        if ga_best["genome_id"] != first["genome_id"]:
            w(f"\nThe deeper replay changed the choice: `{ga_best['genome_id']}` led at depth "
              f"{cfg.get('depth', '?')}, but `{first['genome_id']}` held up better at depth {fdepth}.")
        w("")

    # ---- stats -------------------------------------------------------------
    if best.get("genes"):
        w("## Stat changes\n")
        w("| Stat | Baseline | New | Change | Allowed range |")
        w("|---|---|---|---|---|")
        for g in G.GENES:
            new = best["genes"].get(g.name)
            if new is None:
                continue
            change = (new - g.baseline) / g.baseline * 100
            flag = " ⚠ at limit" if g.normalized(new) <= PINNED_EDGE or g.normalized(new) >= 1 - PINNED_EDGE else ""
            w(f"| {_nice(g.name)} | {g.baseline:g} | {new:g} | {change:+.1f}%{flag} | {g.lo:g} to {g.hi:g} |")
        if cfg.get("evolve_specialties"):
            w("\nFixed (not evolved): Rogue movement stays free; Paladin overflow rule stays on. "
              "The Rogue's bonus interval may move one whole turn either way (2 to 4).\n")
        else:
            w("\nFixed (not evolved): Rogue movement stays free; class specialties "
              "(Paladin +15 shield on Sleep and overflow rule, Bruiser rage, Rogue bonus action).\n")

    # ---- checks ------------------------------------------------------------
    w("## Checks and warnings\n")
    warnings = _warnings(data)
    if warnings:
        for item in warnings:
            w(f"- ⚠ {item}")
    else:
        w("- No warnings.")
    w("")

    # ---- first-move ---------------------------------------------------------
    if val or final:
        w("## Does moving first matter?\n")
        ev = val or fin or final
        first_wins = sum(d["first_mover_wins"] for d in ev.values())
        total = sum(d["games"] for d in ev.values())
        if total:
            w(f"The fighter who moved first won **{pct(first_wins / total)}** of {total} games. "
              "Every matchup is played equally from both seats, so this does not bias the win rates above."
              + (f" With only {total} games, this figure is too noisy to judge." if total < MIN_FIRST_MOVE_GAMES else "")
              + "\n")

    # ---- charts ------------------------------------------------------------
    if charts:
        w("## Charts\n")
        captions = {
            "fitness.png": "Fitness of the leading stat set and the population average (higher is better; 0 is perfect).",
            "win_rates.png": "The leader's three matchup win rates per generation. The shaded band is 50% ± 10.",
            "stat_changes.png": "How far each stat moved from baseline. The dashed lines are the ±25% limits.",
            "before_after.png": "Matchup win rates before and after, with 95% margins of error.",
        }
        for name in charts:
            w(f"![{name}]({name})  ")
            w(f"*{captions.get(name, '')}*\n")

    w("## Files in this folder\n")
    w("- `best_balance.json`: the new stats (install with `python -m ga install " + run_dir.as_posix() + "`)")
    w("- `generations.csv`, `evaluations.csv`: per-generation and per-stat-set data")
    w("- `baseline.csv`, `best_matchups.csv`, `validation.csv`: matchup results")
    w("- `run_config.json`: every setting used")

    path = run_dir / "summary.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def _nice(name: str) -> str:
    parts = name.split(".")
    if parts[0] == "attack":
        return f"{parts[1].capitalize()} attack {parts[2]}"
    field = parts[1].replace("_", " ").replace("max ", "max ").replace("start shield", "shield")
    return f"{parts[0]} {field}"


def _warnings(data: dict) -> list[str]:
    cfg, best, val, final, gens = data["config"], data["best"], data["validation"], data["best_matchups"], data["generations"]
    items = []
    n_gens = len(gens)
    if n_gens and n_gens < 5:
        items.append(f"Only {n_gens} generations ran. Give the GA more time, or lower the depth/population.")
    if best.get("genes"):
        pinned = [_nice(g.name) for g in G.GENES
                  if g.name in best["genes"]
                  and (g.normalized(best["genes"][g.name]) <= PINNED_EDGE
                       or g.normalized(best["genes"][g.name]) >= 1 - PINNED_EDGE)]
        if pinned:
            items.append("Stats at their ±25% limit (the GA wanted to go further): " + ", ".join(pinned)
                         + ". The limit may be too tight, or a class specialty is the real cause.")
    for name, ev in (("GA games", final), ("depth-10 check", val)):
        games = sum(d["games"] for d in ev.values())
        timeouts = sum(d["timeouts"] for d in ev.values())
        if games and timeouts / games > 0.10:
            items.append(f"{pct(timeouts / games)} of {name} hit the turn cap; those results lean on Effective HP, not knockouts.")
    fin = data["finalist"]
    reference, ref_name = (fin, f"depth-{cfg.get('finalist_depth', 6)} finalist") if fin else (final, f"depth-{cfg.get('depth', '?')} GA")
    if val and reference:
        for mu in MATCHUP_ORDER:
            if mu in val and mu in reference:
                gap = abs(val[mu]["w"] - reference[mu]["w"])
                if gap > val[mu]["margin"] + reference[mu]["margin"]:
                    items.append(f"{mu}: the depth-10 check ({pct(val[mu]['w'])}) disagrees with the "
                                 f"{ref_name} games ({pct(reference[mu]['w'])}). Deeper play changes this matchup.")
    if gens:
        div = [float(g["diversity"]) for g in gens]
        if len(div) >= 6 and max(div[len(div) // 3:]) < 0.03:
            items.append("Population diversity collapsed early; the GA may have settled on a local best.")
    return items


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def write_charts(run_dir: Path, data: dict) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True,
    })
    made = []
    gens = data["generations"]
    if gens:
        x = [int(g["generation"]) for g in gens]

        fig, ax = plt.subplots(figsize=(8, 4.2))
        best = [float(g["best_fitness"]) for g in gens]
        mean = [float(g["mean_fitness"]) for g in gens]
        ax.plot(x, best, color=SERIES[0], lw=2, marker="o", ms=4, label="Leader")
        ax.plot(x, mean, color=SERIES[1], lw=2, ls="--", label="Population average")
        ax.axhline(0, color=INK_2, lw=1)
        _end_label(ax, x[-1], best[-1], "Leader", SERIES[0])
        _end_label(ax, x[-1], mean[-1], "Average", SERIES[1])
        ax.set(title="Fitness over generations (0 = perfect)", xlabel="Generation", ylabel="Fitness")
        ax.legend(frameon=False, loc="lower right")
        made.append(_save(fig, run_dir, "fitness.png"))

        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.axhspan(40, 60, color="#efefef", lw=0)
        ax.axhline(50, color=INK_2, lw=1)
        markers = ["o", "s", "^"]
        for i, mu in enumerate(MATCHUP_ORDER):
            ys = [float(g[SHORT[mu]]) * 100 for g in gens]
            ax.plot(x, ys, color=SERIES[i], lw=2, marker=markers[i], ms=4, label=mu)
            _end_label(ax, x[-1], ys[-1], mu, SERIES[i])
        ax.set(title="Leader's matchup win rates (first-named class)", xlabel="Generation",
               ylabel="Win rate (%)", ylim=(0, 100))
        ax.legend(frameon=False, loc="upper right", fontsize=9)
        made.append(_save(fig, run_dir, "win_rates.png"))

    best = data["best"]
    if best.get("genes"):
        names, changes = [], []
        for g in G.GENES:
            if g.name in best["genes"]:
                names.append(_nice(g.name))
                changes.append((best["genes"][g.name] - g.baseline) / g.baseline * 100)
        fig, ax = plt.subplots(figsize=(8, 0.32 * len(names) + 1.2))
        ys = list(range(len(names)))[::-1]
        ax.barh(ys, changes, color=SERIES[0], height=0.6)
        limit = G.BOUND_FRACTION * 100
        for v in (-limit, limit):
            ax.axvline(v, color=INK_2, lw=1, ls="--")
        ax.axvline(0, color=INK, lw=1)
        for y, c in zip(ys, changes):
            ax.text(c + (1 if c >= 0 else -1), y, f"{c:+.0f}%", va="center",
                    ha="left" if c >= 0 else "right", fontsize=8, color=INK)
        ax.set_yticks(ys, names, fontsize=8)
        ax.set(title="Stat changes from baseline", xlabel="Change (%)", xlim=(-limit - 8, limit + 8))
        ax.grid(axis="y", visible=False)
        made.append(_save(fig, run_dir, "stat_changes.png"))

    depth = data["config"].get("depth", "?")
    sets = [(f"Before (d{depth})", data["baseline"]), (f"GA games (d{depth})", data["best_matchups"])]
    if data["finalist"]:
        sets.append((f"Finalists (d{data['config'].get('finalist_depth', 6)})", data["finalist"]))
    if data["validation"]:
        sets.append((f"Check (d{data['config'].get('validate_depth', 10)})", data["validation"]))
    sets = [(n, m) for n, m in sets if m]
    if sets:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        width = 0.8 / len(sets)
        for i, (label, m) in enumerate(sets):
            xs = [j + (i - (len(sets) - 1) / 2) * width for j in range(len(MATCHUP_ORDER))]
            ws = [m[mu]["w"] * 100 if mu in m else 0 for mu in MATCHUP_ORDER]
            margins = [m[mu]["margin"] * 100 if mu in m else 0 for mu in MATCHUP_ORDER]
            errs = [  # error bars clipped to the 0-100% range
                [min(mg, wv) for wv, mg in zip(ws, margins)],
                [min(mg, 100 - wv) for wv, mg in zip(ws, margins)],
            ]
            ax.bar(xs, ws, width * 0.92, color=SERIES[i], label=label, yerr=errs,
                   error_kw={"ecolor": INK_2, "lw": 1, "capsize": 3})
            for xv, wv in zip(xs, ws):
                ax.text(xv, 2, f"{wv:.0f}%", ha="center", va="bottom", fontsize=7, color=INK, weight="bold")
        ax.axhline(50, color=INK, lw=1)
        ax.set_xticks(range(len(MATCHUP_ORDER)), MATCHUP_ORDER)
        ax.set(title="Matchup win rates, before and after (first-named class)", ylabel="Win rate (%)", ylim=(0, 110))
        ax.grid(axis="x", visible=False)
        ax.legend(frameon=False, ncols=len(sets), loc="upper center", fontsize=9)
        made.append(_save(fig, run_dir, "before_after.png"))
    return made


def _end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=8, color=INK)
    ax.plot([x], [y], marker="o", ms=6, color=color, mec="white", mew=1.5)


def _save(fig, run_dir: Path, name: str) -> str:
    fig.tight_layout()
    fig.savefig(run_dir / name, dpi=150)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return name


def build_report(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    data = load(run_dir)
    G.configure(bool(data["config"].get("evolve_specialties")))   # the run's gene set
    charts = write_charts(run_dir, data)
    return write_summary(run_dir, data, charts)