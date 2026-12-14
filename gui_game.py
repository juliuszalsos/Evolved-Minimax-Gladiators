import os
import math

os.environ["SDL_VIDEO_CENTERED"] = "1"

# Request native DPI handling before SDL creates a window on Windows.
if os.name == "nt":
    import ctypes
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        pass

import pygame

from concurrent.futures import ThreadPoolExecutor

from ai import Difficulty, MinimaxAI
from ai.search import Searcher, search_actions
from ai.evaluation import DEFAULT_WEIGHTS

from engine import constants as c
from engine import config
from engine.state import GameState
from engine.archetypes import Archetype

from engine.actions import (
    Action,
    ATTACK_RANGE,
    is_movement,
    is_attack
)

from engine.rules import (
    legal_actions,
    apply_action,
    movement_cost,
    attack_damage,
    is_terminal,
    winner,
    effective_hp_pct
)

from cli_game import describe_turn, MatchStats


# ============================================================
# WINDOW SETTINGS
# ============================================================

GAME_WIDTH = 1200
WIDTH = 1600
HEIGHT = 900
FPS = 60


# ============================================================
# COLORS
# ============================================================

BACKGROUND = (24, 28, 36)
PANEL = (39, 46, 58)
WHITE = (235, 235, 235)
GRAY = (75, 80, 90)

HP_COLOR = (190, 65, 65)
SHIELD_COLOR = (65, 135, 210)
STAMINA_COLOR = (210, 175, 65)

PLAYER_COLOR = (65, 140, 220)
AI_COLOR = (200, 75, 75)

TILE_COLOR = (115, 100, 80)
WALL_COLOR = (65, 40, 40)

BUTTON_COLOR = (48, 61, 78)
BUTTON_HOVER = (65, 85, 110)
BUTTON_DISABLED = (40, 43, 48)

ATTACK_COLOR = (105, 55, 55)
SLEEP_COLOR = (45, 85, 65)

WARNING_COLOR = (235, 175, 80)
MUTED_COLOR = (130, 135, 145)


# ============================================================
# ARENA SETTINGS
# ============================================================

TILE_SIZE = 68

ARENA_X = (
    GAME_WIDTH - c.BOARD_SIZE * TILE_SIZE
) // 2

ARENA_Y = 350


# ============================================================
# BUTTON SETTINGS
# ============================================================

BUTTON_WIDTH = 270
BUTTON_HEIGHT = 65
BUTTON_GAP = 10

BUTTON_X = 45
BUTTON_Y = 525


# ============================================================
# ACTION DEFINITIONS
# ============================================================

ACTIONS = [
    (Action.STEP_TOWARD, "Step toward"),
    (Action.STEP_AWAY, "Step away"),
    (Action.JUMP_TOWARD, "Jump toward"),
    (Action.JUMP_AWAY, "Jump away"),
    (Action.ATTACK_WEAK, "Weak attack"),
    (Action.ATTACK_MEDIUM, "Medium attack"),
    (Action.ATTACK_STRONG, "Heavy attack"),
    (Action.SLEEP, "Sleep")
]

ACTION_KEYS = {
    pygame.K_1: Action.STEP_TOWARD,
    pygame.K_2: Action.STEP_AWAY,
    pygame.K_3: Action.JUMP_TOWARD,
    pygame.K_4: Action.JUMP_AWAY,
    pygame.K_5: Action.ATTACK_WEAK,
    pygame.K_6: Action.ATTACK_MEDIUM,
    pygame.K_7: Action.ATTACK_STRONG,
    pygame.K_8: Action.SLEEP
}


# ============================================================
# TEXT RENDERING
# ============================================================

def draw_text(screen, font, text, x, y, color=WHITE):

    surface = font.render(str(text), True, color)

    screen.blit(surface, (x, y))


# ============================================================
# RESOURCE BARS
# ============================================================

def format_resource(value):
    """Keep positive resources distinguishable from an actual zero."""
    if 0 < value < 0.1:
        return "<0.1"
    return f"{value:.1f}"


def draw_bar(
    screen,
    font,
    label,
    value,
    maximum,
    x,
    y,
    width,
    color
):

    ratio = value / maximum if maximum > 0 else 0
    ratio = max(0, min(1, ratio))

    draw_text(
        screen,
        font,
        label,
        x,
        y
    )

    bar_x = x + 85
    bar_width = width - 190

    # Empty bar

    draw_scaled_rect(
        screen,
        GRAY,
        (bar_x, y + 3, bar_width, 18),
        border_radius=4
    )

    # Filled portion

    # Keep a sliver visible even when a positive resource is nearly depleted.
    filled_width = max(2, int(bar_width * ratio)) if ratio > 0 else 0

    if filled_width > 0:

        draw_scaled_rect(
            screen,
            color,
            (bar_x, y + 3, filled_width, 18),
            border_radius=4
        )

    # Numerical value

    draw_text(
        screen,
        font,
        f"{format_resource(value)}/{maximum}",
        bar_x + bar_width + 10,
        y
    )


# ============================================================
# FIGHTER STATUS PANELS
# ============================================================

def draw_fighter_status(
    screen,
    font,
    fighter,
    name,
    x,
    y
):

    width = 540

    draw_scaled_rect(
        screen,
        PANEL,
        (x, y, width, 155),
        border_radius=8
    )

    draw_text(
        screen,
        font,
        f"{name} - {fighter.archetype.value}",
        x + 15,
        y + 12
    )

    # Health

    draw_bar(
        screen,
        font,
        "HP",
        fighter.hp,
        fighter.max_hp,
        x + 15,
        y + 45,
        width - 30,
        HP_COLOR
    )

    # Shield

    draw_bar(
        screen,
        font,
        "Shield",
        fighter.shield,
        fighter.max_shield,
        x + 15,
        y + 80,
        width - 30,
        SHIELD_COLOR
    )

    # Stamina

    draw_bar(
        screen,
        font,
        "Stamina",
        fighter.stamina,
        fighter.max_stamina,
        x + 15,
        y + 115,
        width - 30,
        STAMINA_COLOR
    )


# ============================================================
# ARENA RENDERING
# ============================================================

def draw_arena(screen, font, state, animation=None):

    # Draw all 15 tiles

    for tile in range(c.BOARD_SIZE):

        x = ARENA_X + tile * TILE_SIZE

        blocked = not (
            state.arena_lo <= tile <= state.arena_hi
        )

        color = WALL_COLOR if blocked else TILE_COLOR

        draw_scaled_rect(
            screen,
            color,
            (x, ARENA_Y, TILE_SIZE - 3, 55),
            border_radius=4
        )

        draw_text(
            screen,
            font,
            tile,
            x + 23,
            ARENA_Y + 17
        )

    # Draw both fighters

    for index, fighter in enumerate(state.fighters):

        # Interpolate the visual position without modifying the engine state.
        position = fighter.position
        offset = 0
        color = PLAYER_COLOR if index == 0 else AI_COLOR

        if animation is not None:
            progress = animation.progress()
            before = animation.before.fighters[index]
            position = before.position + (fighter.position - before.position) * progress

            if index == animation.actor and is_attack(animation.action):
                direction = animation.before.toward_direction(index)
                offset = direction * 18 * math.sin(math.pi * progress)

            if index != animation.actor and animation.hit and 0.2 < progress < 0.65:
                color = WHITE

        x = int(ARENA_X + position * TILE_SIZE + offset)

        draw_scaled_rect(
            screen,
            color,
            (x + 12, ARENA_Y - 75, 42, 70),
            border_radius=6
        )

        label = "YOU" if index == 0 else "AI"

        draw_text(
            screen,
            font,
            label,
            x + 12,
            ARENA_Y - 105
        )


# ============================================================
# COMBAT ANIMATIONS
# ============================================================

class CombatAnimation:
    """Visual feedback derived from the actual before/after engine states."""

    def __init__(self, before, after, actor, action):
        self.before = before
        self.after = after
        self.actor = actor
        self.action = action
        self.started = pygame.time.get_ticks()
        self.duration = 650 if is_attack(action) or action == Action.SLEEP else 300
        self.hit = is_attack(action) and before.distance <= ATTACK_RANGE[action]

    def progress(self):
        return min(1.0, max(0.0, (pygame.time.get_ticks() - self.started) / self.duration))

    def draw(self, screen, font):
        # Show actual HP and shield losses, not theoretical attack damage.
        progress = self.progress()
        if progress < 0.15:
            return

        target = 1 - self.actor if is_attack(self.action) else self.actor
        before = self.before.fighters[target]
        after = self.after.fighters[target]
        labels = []

        if is_attack(self.action):
            if not self.hit:
                labels.append(("MISS", WARNING_COLOR))
            else:
                if before.hp > after.hp:
                    labels.append((f"-{format_resource(before.hp - after.hp)} HP", HP_COLOR))
                if before.shield > after.shield:
                    labels.append((f"-{format_resource(before.shield - after.shield)} SH", SHIELD_COLOR))
        elif self.action == Action.SLEEP:
            labels.append((f"+{format_resource(after.stamina - before.stamina)} ST", STAMINA_COLOR))
            if after.shield > before.shield:
                labels.append((f"+{format_resource(after.shield - before.shield)} SH", SHIELD_COLOR))

        # Keep the floating labels inside the arena area and canvas.
        x = ARENA_X + after.position * TILE_SIZE + TILE_SIZE // 2
        y = 410 - int(24 * progress)
        for index, (label, color) in enumerate(labels):
            surface = font.render(label, True, color)
            left = max(5, min(GAME_WIDTH - surface.get_width() - 5, x - surface.get_width() // 2))
            screen.blit(surface, (left, y - index * 22))


# ============================================================
# ACTION COSTS
# ============================================================

def get_action_cost(state, action):

    # Buttons always describe the human player's actions.

    fighter = state.fighters[0]

    if is_movement(action):

        return movement_cost(fighter, action)

    if is_attack(action):

        return state.balance.attack_cost(action)

    return 0


# ============================================================
# ACTION DESCRIPTIONS
# ============================================================

def get_action_description(state, action):

    fighter = state.fighters[0]

    cost = get_action_cost(state, action)

    if is_movement(action):

        return f"Stamina: {cost:g}"

    if is_attack(action):

        damage = attack_damage(
            fighter,
            action,
            state.balance
        )

        attack_range = ATTACK_RANGE[action]

        return (
            f"ST: {cost:g} | DMG: {format_resource(damage)} "
            f"| Range: {attack_range}"
        )

    if action == Action.SLEEP:

        recovery = (
            fighter.max_stamina
            * c.SLEEP_STAMINA_RECOVERY_PCT
        )

        actual_recovery = min(
            recovery,
            fighter.max_stamina - fighter.stamina
        )

        return f"Recover {format_resource(actual_recovery)} stamina"

    return ""


# ============================================================
# BUTTON POSITIONING
# ============================================================

def get_button_rect(index):

    column = index % 4
    row = index // 4

    x = BUTTON_X + column * (
        BUTTON_WIDTH + BUTTON_GAP
    )

    y = BUTTON_Y + row * (
        BUTTON_HEIGHT + BUTTON_GAP
    )

    return pygame.Rect(
        x,
        y,
        BUTTON_WIDTH,
        BUTTON_HEIGHT
    )


# ============================================================
# ACTION BUTTON RENDERING
# ============================================================

def draw_action_buttons(
    screen,
    font,
    small_font,
    state,
    window,
    animation=None
):

    mouse_pos = scale_mouse_position(window, pygame.mouse.get_pos())

    human_turn = (
        animation is None
        and state.current_player == 0
        and not is_terminal(state)
    )

    available = (
        legal_actions(state) if human_turn else []
    )

    for index, (action, name) in enumerate(ACTIONS):

        rect = get_button_rect(index)

        enabled = action in available

        color = BUTTON_COLOR
        text_color = WHITE

        # Determine button category

        if is_attack(action):

            color = ATTACK_COLOR

        elif action == Action.SLEEP:

            color = SLEEP_COLOR

        # Determine button availability

        if not enabled:

            color = BUTTON_DISABLED
            text_color = MUTED_COLOR

        elif rect.collidepoint(mouse_pos):

            color = BUTTON_HOVER

        # Button background

        draw_scaled_rect(
            screen,
            color,
            rect,
            border_radius=6
        )

        # Button border

        draw_scaled_rect(
            screen,
            GRAY,
            rect,
            width=1,
            border_radius=6
        )

        # Action name

        draw_text(
            screen,
            font,
            f"{index + 1}. {name}",
            rect.x + 10,
            rect.y + 5,
            text_color
        )

        # Action description

        description = get_action_description(
            state,
            action
        )

        draw_text(
            screen,
            small_font,
            description,
            rect.x + 10,
            rect.y + 27,
            text_color
        )

        # Contextual warnings

        if enabled:

            warning = ""

            if (
                is_attack(action)
                and state.distance > ATTACK_RANGE[action]
            ):

                warning = "OUT OF RANGE - WILL MISS"

            elif (
                get_action_cost(state, action)
                > state.fighters[0].stamina
            ):

                warning = "OVEREXERTION"

            if warning:

                draw_text(
                    screen,
                    small_font,
                    warning,
                    rect.x + 10,
                    rect.y + 46,
                    WARNING_COLOR
                )


# ============================================================
# MOUSE INPUT
# ============================================================

def get_clicked_action(state, mouse_pos):

    if state.current_player != 0:

        return None

    available = legal_actions(state)

    for index, (action, name) in enumerate(ACTIONS):

        rect = get_button_rect(index)

        if rect.collidepoint(mouse_pos):

            if action in available:

                return action

    return None


# ============================================================
# MAIN GAME RENDERING
# ============================================================

def draw_game(screen, font, title_font, state, animation=None):

    screen.fill(BACKGROUND)

    # Game title

    title = title_font.render(
        "EVOLVED MINIMAX GLADIATORS",
        True,
        WHITE
    )

    screen.blit(
        title,
        (WIDTH // 2 - title.get_width() // 2, 20)
    )

    # Human status

    draw_fighter_status(
        screen,
        font,
        state.fighters[0],
        "PLAYER",
        40,
        80
    )

    # AI status

    draw_fighter_status(
        screen,
        font,
        state.fighters[1],
        "AI",
        620,
        80
    )

    # Arena

    draw_arena(
        screen,
        font,
        state,
        animation
    )

    if animation is not None:
        animation.draw(screen, font)

    # Turn counter

    draw_text(
        screen,
        font,
        f"Rounds completed: {state.turn_count // 2}/{c.MAX_TURNS // 2}",
        40,
        430
    )

    # Distance between fighters

    draw_text(
        screen,
        font,
        f"Distance: {state.distance} tiles",
        480,
        430
    )

    # Current turn

    turn_text = (
        "YOUR TURN"
        if state.current_player == 0
        else "AI TURN"
    )

    # Rogue bonus action

    if state.bonus_phase:

        turn_text += " - BONUS ACTION"

    if animation is not None:
        turn_text = "RESOLVING ACTION..."

    draw_text(
        screen,
        title_font,
        turn_text,
        40,
        480
    )


# ============================================================
# WINDOW SCALING AND MOUSE COORDINATES
# ============================================================

def get_viewport(window):

    # Fit the logical canvas inside the window without distortion.

    window_width, window_height = window.get_size()
    scale = min(window_width / WIDTH, window_height / HEIGHT)

    scaled_width = max(1, int(WIDTH * scale))
    scaled_height = max(1, int(HEIGHT * scale))

    return pygame.Rect(
        (window_width - scaled_width) // 2,
        (window_height - scaled_height) // 2,
        scaled_width,
        scaled_height
    )


def scale_mouse_position(window, position):

    # Convert physical window coordinates into logical game coordinates.
    # Ignore clicks in the black margins around the canvas.

    viewport = get_viewport(window)

    if not viewport.collidepoint(position):
        return (-1, -1)

    x, y = position

    return (
        int((x - viewport.x) * WIDTH / viewport.width),
        int((y - viewport.y) * HEIGHT / viewport.height)
    )


# ============================================================
# NATIVE RESOLUTION RENDERING
# ============================================================

class NativeText:
    """Native-resolution glyphs with logical dimensions for existing layouts."""

    def __init__(self, surface, scale):
        self.surface = surface
        self.scale = scale

    def get_width(self):
        return round(self.surface.get_width() / self.scale)

    def get_height(self):
        return round(self.surface.get_height() / self.scale)

    def get_rect(self, **kwargs):
        rect = pygame.Rect(0, 0, self.get_width(), self.get_height())
        for key, value in kwargs.items():
            setattr(rect, key, value)
        return rect


class NativeFont:
    """Cache fonts at the current viewport's actual pixel size."""

    def __init__(self, window, name, size, bold=False):
        self.window = window
        self.name = name
        self.size = size
        self.bold = bold
        self.cached_size = None
        self.font = None

    def render(self, text, antialias, color):
        viewport = get_viewport(self.window)
        scale = min(viewport.width / WIDTH, viewport.height / HEIGHT)
        size = max(1, round(self.size * scale))
        if size != self.cached_size:
            self.font = pygame.font.SysFont(self.name, size, bold=self.bold)
            self.cached_size = size
        return NativeText(self.font.render(text, antialias, color), scale)


class NativeCanvas:
    """Draw directly into the window while retaining 1600x900 layout units."""

    def __init__(self, window):
        self.window = window
        self.offset_x = 0

    def point(self, position):
        viewport = get_viewport(self.window)
        return (viewport.x + round((position[0] + self.offset_x) * viewport.width / WIDTH),
                viewport.y + round(position[1] * viewport.height / HEIGHT))

    def rect(self, rect):
        rect = pygame.Rect(rect)
        x, y = self.point(rect.topleft)
        right, bottom = self.point(rect.bottomright)
        return pygame.Rect(x, y, right - x, bottom - y)

    def length(self, value):
        viewport = get_viewport(self.window)
        return max(1, round(value * min(viewport.width / WIDTH,
                                        viewport.height / HEIGHT))) if value else 0

    def fill(self, color):
        # Clear letterbox margins, then paint the native-resolution viewport.
        self.window.set_clip(None)
        self.window.fill((0, 0, 0))
        viewport = get_viewport(self.window)
        self.window.fill(color, viewport)
        self.window.set_clip(viewport)

    def blit(self, text, destination):
        # Glyphs are already rendered at native resolution; never resample them.
        position = destination.topleft if isinstance(destination, pygame.Rect) else destination
        self.window.blit(text.surface, self.point(position))


def draw_scaled_rect(screen, color, rect, width=0, border_radius=0):
    pygame.draw.rect(screen.window, color, screen.rect(rect),
                     width=screen.length(width),
                     border_radius=screen.length(border_radius))


def draw_scaled_line(screen, color, start, end, width=1):
    pygame.draw.line(screen.window, color, screen.point(start),
                     screen.point(end), width=screen.length(width))


# ============================================================
# IMMERSIVE FULLSCREEN CONTROLS
# ============================================================

class FullscreenControls:
    """Reveal window controls at the top edge of the fullscreen display."""

    def __init__(self, window):
        self.fullscreen = False
        self.windowed_size = window.get_size()
        self.visible = False
        self.font = pygame.font.SysFont("segoeui", 16)

    def toggle(self):
        if self.fullscreen:
            pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
            self.fullscreen = False
        else:
            self.windowed_size = pygame.display.get_window_size()
            pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            self.fullscreen = True
        self.visible = False
        pygame.display.set_caption("Evolved Minimax Gladiators")

    def buttons(self):
        width = pygame.display.get_surface().get_width()
        return [pygame.Rect(width - 144 + i * 48, 0, 48, 36)
                for i in range(3)]

    def handle(self, event):
        # Consume fullscreen controls before menu or combat input sees them.
        if event.type == pygame.KEYDOWN and event.key == pygame.K_F11:
            self.toggle()
            return True
        if not self.fullscreen:
            return False
        if event.type == pygame.MOUSEMOTION:
            self.visible = event.pos[1] < (44 if self.visible else 12)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.visible or event.pos[1] < 12:
                for i, rect in enumerate(self.buttons()):
                    if rect.collidepoint(event.pos):
                        if i == 0:
                            # Restore before minimizing so the desktop is accessible.
                            self.toggle()
                            pygame.display.iconify()
                        elif i == 1:
                            self.toggle()
                        else:
                            pygame.event.post(pygame.event.Event(pygame.QUIT))
                        return True
        return False

    def draw(self, window):
        if not self.fullscreen:
            return
        mouse = pygame.mouse.get_pos()
        self.visible = mouse[1] < (44 if self.visible else 12)
        if not self.visible:
            return
        # Draw in physical window coordinates, outside the logical game canvas.
        for i, rect in enumerate(self.buttons()):
            hovered = rect.collidepoint(mouse)
            color = (180, 55, 55) if i == 2 and hovered else ((65, 75, 90) if hovered else PANEL)
            pygame.draw.rect(window, color, rect)
            x, y = rect.center
            if i == 0:
                pygame.draw.line(window, WHITE, (x-7, y+5), (x+7, y+5), 2)
            elif i == 1:
                pygame.draw.rect(window, WHITE, (x-4, y-8, 12, 12), 1)
                pygame.draw.rect(window, color, (x-8, y-4, 12, 12))
                pygame.draw.rect(window, WHITE, (x-8, y-4, 12, 12), 1)
            else:
                pygame.draw.line(window, WHITE, (x-6, y-6), (x+6, y+6), 2)
                pygame.draw.line(window, WHITE, (x+6, y-6), (x-6, y+6), 2)


def render_scaled_window(window, screen):

    # Present the native-resolution frame without scaling a finished bitmap.
    window.set_clip(None)
    screen.fullscreen_controls.draw(window)
    pygame.display.flip()


# ============================================================
# START MENU AND MATCH CONFIGURATION
# ============================================================

def choose_match(window, screen, clock, font, small_font, title_font, balance):

    screen.offset_x = (WIDTH - GAME_WIDTH) // 2

    # Keep menu choices separate from the game state until Start is pressed.
    classes = list(Archetype)
    difficulties = [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD]
    player_class = Archetype.PALADIN
    opponent_class = Archetype.BRUISER
    difficulty = Difficulty.HARD
    depth = 6

    def button(rect, label, selected=False):
        mouse = scale_mouse_position(window, pygame.mouse.get_pos())
        mouse = (mouse[0] - screen.offset_x, mouse[1])
        color = SLEEP_COLOR if selected else BUTTON_COLOR
        if rect.collidepoint(mouse):
            color = BUTTON_HOVER
        draw_scaled_rect(screen, color, rect, border_radius=6)
        draw_scaled_rect(screen, WARNING_COLOR if selected else GRAY,
                         rect, width=2, border_radius=6)
        text = font.render(label, True, WHITE)
        screen.blit(text, text.get_rect(center=rect.center))

    def class_rect(index, y):
        return pygame.Rect(75 + index * 355, y, 340, 48)

    def start_match():
        return player_class, opponent_class, difficulty, depth

    minus = pygame.Rect(75, 590, 70, 48)
    plus = pygame.Rect(325, 590, 70, 48)
    start = pygame.Rect(410, 695, 380, 60)

    while True:

        # Handle native window controls and scaled menu clicks.
        for event in pygame.event.get():
            if screen.fullscreen_controls.handle(event):
                continue
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key == pygame.K_RETURN:
                    return start_match()
                if event.key == pygame.K_LEFT:
                    depth = max(1, depth - 1)
                if event.key == pygame.K_RIGHT:
                    depth = min(12, depth + 1)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = scale_mouse_position(window, event.pos)
                pos = (pos[0] - screen.offset_x, pos[1])
                for i, archetype in enumerate(classes):
                    if class_rect(i, 125).collidepoint(pos):
                        player_class = archetype
                    if class_rect(i, 285).collidepoint(pos):
                        opponent_class = archetype
                for i, level in enumerate(difficulties):
                    if class_rect(i, 445).collidepoint(pos):
                        difficulty = level
                if minus.collidepoint(pos):
                    depth = max(1, depth - 1)
                if plus.collidepoint(pos):
                    depth = min(12, depth + 1)
                if start.collidepoint(pos):
                    return start_match()

        # Render class choices using the installed evolved statistics.
        screen.fill(BACKGROUND)
        heading = title_font.render("EVOLVED MINIMAX GLADIATORS", True, WHITE)
        screen.blit(heading, heading.get_rect(center=(GAME_WIDTH // 2, 45)))
        for label, y, chosen in [("Choose your class", 90, player_class),
                                  ("Choose opponent class", 250, opponent_class)]:
            draw_text(screen, title_font, label, 75, y)
            for i, archetype in enumerate(classes):
                rect = class_rect(i, y + 35)
                button(rect, archetype.value, archetype == chosen)
                stats = balance.stats(archetype)
                draw_text(screen, font,
                          f"HP {stats.max_hp} | Shield {stats.start_shield} | ST {stats.max_stamina}",
                          rect.x + 8, rect.bottom + 10)
                traits = {Archetype.PALADIN: "Shield recovery / ignores shield overflow",
                          Archetype.BRUISER: "Rage increases damage as HP falls",
                          Archetype.ROGUE: "Periodic bonus action / cheap movement"}
                draw_text(screen, small_font, traits[archetype], rect.x + 8, rect.bottom + 35)

        # Difficulty controls ranked move selection; depth controls search.
        draw_text(screen, title_font, "AI difficulty", 75, 410)
        for i, level in enumerate(difficulties):
            button(class_rect(i, 445), level.value, difficulty == level)
        descriptions = {Difficulty.EASY: "Usually chooses lower-ranked moves. Crowd walls off.",
                        Difficulty.MEDIUM: "Weighted tactical choices. Crowd walls on.",
                        Difficulty.HARD: "Always chooses the best-ranked move. Crowd walls on."}
        draw_text(screen, font, descriptions[difficulty], 75, 505)
        draw_text(screen, title_font, "Search depth", 75, 550)
        button(minus, "-")
        button(plus, "+")
        draw_text(screen, title_font, str(depth), 220, 596)
        draw_text(screen, font, "1-12 actions ahead; higher depths may take longer.", 420, 605)
        button(start, "START MATCH  (Enter)", True)
        draw_text(screen, small_font, "F11: toggle fullscreen", 75, 790, MUTED_COLOR)
        render_scaled_window(window, screen)
        clock.tick(FPS)


# ============================================================
# MATCH OVER SCREEN
# ============================================================

def show_match_over(window, screen, clock, font, small_font, title_font,
                    state, stats, selection):

    screen.offset_x = (WIDTH - GAME_WIDTH) // 2

    # The final animation has completed before entering this screen.
    result = winner(state)
    knockout = any(f.is_dead for f in state.fighters)
    headline = {0: "VICTORY", 1: "DEFEAT", None: "DRAW"}[result]
    reason = "Knockout" if knockout else "Turn limit - decided by effective HP"
    player_class, opponent_class, difficulty, depth = selection

    # Keep all controls in logical canvas coordinates.
    buttons = [
        (pygame.Rect(75, 690, 340, 60), "REMATCH (R)", "rematch"),
        (pygame.Rect(430, 690, 340, 60), "MAIN MENU (M)", "menu"),
        (pygame.Rect(785, 690, 340, 60), "QUIT GAME (Esc)", "quit")
    ]

    while True:

        # Native window controls and keyboard shortcuts remain available.
        for event in pygame.event.get():
            if screen.fullscreen_controls.handle(event):
                continue
            if event.type == pygame.QUIT:
                return "quit"
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return "quit"
                if event.key in (pygame.K_r, pygame.K_RETURN):
                    return "rematch"
                if event.key == pygame.K_m:
                    return "menu"
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = scale_mouse_position(window, event.pos)
                pos = (pos[0] - screen.offset_x, pos[1])
                for rect, label, choice in buttons:
                    if rect.collidepoint(pos):
                        return choice

        screen.fill(BACKGROUND)
        heading = title_font.render("MATCH OVER - " + headline, True, WARNING_COLOR)
        screen.blit(heading, heading.get_rect(center=(GAME_WIDTH // 2, 42)))
        subtitle = font.render(reason + f" | {difficulty.value} | Depth {depth}", True, WHITE)
        screen.blit(subtitle, subtitle.get_rect(center=(GAME_WIDTH // 2, 82)))

        # Reuse the existing HUD to display final resources.
        draw_fighter_status(screen, font, state.fighters[0], "PLAYER", 40, 110)
        draw_fighter_status(screen, font, state.fighters[1], "AI", 620, 110)
        draw_text(screen, font, f"Completed rounds: {state.turn_count // 2}/{c.MAX_TURNS // 2}", 75, 285)
        draw_text(screen, font, f"Final arena width: {state.arena_hi - state.arena_lo + 1} tiles", 620, 285)

        # Report actual damage removed, not nominal attack damage.
        draw_scaled_rect(screen, PANEL, (75, 325, 1050, 330), border_radius=8)
        draw_text(screen, title_font, "MATCH SUMMARY", 95, 340)
        draw_text(screen, font, "PLAYER", 570, 390)
        draw_text(screen, font, "AI", 910, 390)
        rows = [
            ("Damage dealt (HP + shield)", [format_resource(v) for v in stats.damage]),
            ("Successful attacks", stats.hits),
            ("Missed attacks", stats.misses),
            ("Biggest hit", [format_resource(v) for v in stats.biggest_hit]),
            ("Effective HP remaining", [f"{format_resource(effective_hp_pct(f)*100)}%" for f in state.fighters])
        ]
        for i, (label, values) in enumerate(rows):
            y = 425 + i * 43
            draw_text(screen, font, label, 95, y)
            draw_text(screen, font, values[0], 570, y)
            draw_text(screen, font, values[1], 910, y)
            draw_scaled_line(screen, GRAY, (95, y + 30), (1105, y + 30))

        # Draw the three navigation buttons with scaled hover detection.
        mouse = scale_mouse_position(window, pygame.mouse.get_pos())
        mouse = (mouse[0] - screen.offset_x, mouse[1])
        for rect, label, choice in buttons:
            color = BUTTON_HOVER if rect.collidepoint(mouse) else BUTTON_COLOR
            draw_scaled_rect(screen, color, rect, border_radius=6)
            draw_scaled_rect(screen, GRAY, rect, width=1, border_radius=6)
            text = font.render(label, True, WHITE)
            screen.blit(text, text.get_rect(center=rect.center))

        render_scaled_window(window, screen)
        clock.tick(FPS)


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    pygame.init()

    # Leave room for the native title bar and Windows taskbar.

    desktop_width, desktop_height = pygame.display.get_desktop_sizes()[0]

    scale = min(
        (desktop_width * 0.85) / WIDTH,
        (desktop_height * 0.75) / HEIGHT,
        1.0
    )

    window_width = max(1, int(WIDTH * scale))
    window_height = max(1, int(HEIGHT * scale))

    # The actual window is resizable; logical layout units stay fixed.

    window = pygame.display.set_mode(
        (window_width, window_height),
        pygame.RESIZABLE
    )

    screen = NativeCanvas(window)
    screen.fullscreen_controls = FullscreenControls(window)

    pygame.display.set_caption(
        "Evolved Minimax Gladiators"
    )

    clock = pygame.time.Clock()

    font = NativeFont(
        window,
        "segoeui",
        20
    )

    small_font = NativeFont(
        window,
        "arial",
        17
    )

    title_font = NativeFont(
        window,
        "segoeui",
        28,
        bold=True
    )

    # Load evolved balance configuration

    balance = config.load_or_default(
        config.DEFAULT_PATH
    )

    # Keep the same window and canvas across rematches and menu visits.
    try:
        selection = None
        while True:
            if selection is None:
                selection = choose_match(window, screen, clock, font, small_font, title_font, balance)
            if selection is None:
                break
            choice = play_match(window, screen, clock, font, small_font, title_font, balance, selection)
            if choice == "quit":
                break
            if choice == "menu":
                selection = None
            # A rematch keeps the current selection and creates fresh state.
    finally:
        pygame.quit()


# ============================================================
# SCROLLABLE COMBAT LOG
# ============================================================

def get_advisor_depth(enemy_depth, difficulty):
    """Adjust assistance by difficulty without changing the opponent's search."""
    if difficulty == Difficulty.EASY:
        return min(12, enemy_depth + 2)
    if difficulty == Difficulty.HARD:
        return max(2, enemy_depth - 2)
    return enemy_depth


def analyse_suggestions(state, depth):
    """Rank up to three tactical moves from the human fighter's perspective."""
    actions = search_actions(state)
    if not actions:
        return []
    searcher = Searcher(state.current_player, DEFAULT_WEIGHTS, None)
    ranked, _ = searcher.search(state, actions, depth, top_k=3)
    return [action for action, score in ranked[:3]]


class CombatLog:
    """Retain the entire match history, with wrapped text and wheel scrolling."""

    def __init__(self):
        self.entries = [("ARENA", "The match has started.", WARNING_COLOR)]
        self.offset = 0
        self.max_offset = 0
        self.panel = pygame.Rect(1200, 80, 375, 785)
        self.body = pygame.Rect(1215, 145, 330, 535)
        self.switch = pygame.Rect(1495, 98, 62, 30)
        self.bulb = pygame.Rect(1460, 96, 30, 32)
        self.enabled = False
        self.suggestions = []
        self.status = "Suggestions disabled."

    def toggle_at(self, pos):
        if self.switch.collidepoint(pos) or self.bulb.collidepoint(pos):
            self.enabled = not self.enabled
            self.suggestions = []
            return True
        return False

    def draw_advisor(self, screen, font):
        # The bulb and sliding switch remain outside the scrolling history.
        color = WARNING_COLOR if self.enabled else MUTED_COLOR
        draw_scaled_rect(screen, color, (1468, 100, 14, 16), border_radius=7)
        draw_scaled_rect(screen, color, (1471, 118, 8, 4), border_radius=2)
        draw_scaled_line(screen, color, (1472, 125), (1478, 125), 2)
        draw_scaled_rect(screen, (45, 85, 65) if self.enabled else GRAY,
                         self.switch, border_radius=15)
        knob_x = self.switch.right - 26 if self.enabled else self.switch.x + 4
        draw_scaled_rect(screen, (86, 199, 139) if self.enabled else MUTED_COLOR,
                         (knob_x, self.switch.y + 4, 22, 22), border_radius=11)
        # Fixed suggestions panel, with three columns and wrapped move names.
        draw_scaled_rect(screen, BACKGROUND, (1215, 715, 345, 135), border_radius=6)
        draw_text(screen, font, "Minimax Suggestions:", 1225, 723)
        if not self.enabled or not self.suggestions:
            draw_text(screen, font, self.status, 1225, 765, MUTED_COLOR)
            return
        names = dict(ACTIONS)
        for i, action in enumerate(self.suggestions):
            x = 1225 + i * 110
            draw_text(screen, font, f"{i + 1}.", x, 755, WARNING_COLOR)
            for j, word in enumerate(names[action].split()):
                draw_text(screen, font, word, x, 780 + j * 23)


    def append(self, message, idx, round_number):
        # Keep the existing engine-generated description intact.
        self.entries.append((f"{'YOU' if idx == 0 else 'AI'} | ROUND {round_number}",
                             message, PLAYER_COLOR if idx == 0 else AI_COLOR))

    def scroll(self, amount):
        self.offset = max(0, min(self.max_offset, self.offset + amount * 65))

    def draw(self, screen, font, title_font):
        draw_scaled_rect(screen, PANEL, self.panel, border_radius=8)
        draw_text(screen, title_font, "COMBAT LOG", 1215, 95)
        draw_scaled_line(screen, GRAY, (1215, 135), (1560, 135))
        # Wrap each entry at the actual font width, not a character count.
        rows = []
        for label, message, color in self.entries:
            rows.append((label, color, 26))
            line = ""
            for word in message.split():
                candidate = (line + " " + word).strip()
                if line and font.render(candidate, True, WHITE).get_width() > self.body.width - 12:
                    rows.append((line, WHITE, 24))
                    line = word
                else:
                    line = candidate
            if line:
                rows.append((line, WHITE, 24))
            rows.append(("", GRAY, 14))
        total = sum(row[2] for row in rows)
        self.max_offset = max(0, total - self.body.height)
        self.offset = min(self.offset, self.max_offset)
        y = self.body.y - self.max_offset + self.offset
        # Clip text to the scrolling area, preserving the viewport clip.
        previous_clip = screen.window.get_clip()
        screen.window.set_clip(previous_clip.clip(screen.rect(self.body)))
        for line, color, height in rows:
            if y + height > self.body.top and y < self.body.bottom:
                if line:
                    draw_text(screen, font, line, self.body.x, y, color)
                else:
                    draw_scaled_line(screen, GRAY, (self.body.x, y + 5), (self.body.right - 8, y + 5))
            y += height
        screen.window.set_clip(previous_clip)
        # Scrollbar indicates the current position in the full history.
        track = pygame.Rect(1553, self.body.y, 8, self.body.height)
        draw_scaled_rect(screen, GRAY, track, border_radius=4)
        thumb_height = max(20, int(track.height * min(1, self.body.height / max(1, total))))
        fraction = 1 - self.offset / self.max_offset if self.max_offset else 0
        thumb_y = track.y + round((track.height - thumb_height) * fraction)
        draw_scaled_rect(screen, MUTED_COLOR, (track.x, thumb_y, track.width, thumb_height), border_radius=4)
        draw_text(screen, font, "Mouse wheel: scroll history", 1215, 685, MUTED_COLOR)
        self.draw_advisor(screen, font)


# ============================================================
# PLAY ONE MATCH
# ============================================================

def play_match(window, screen, clock, font, small_font, title_font, balance, selection):

    screen.offset_x = 0
    player_class, opponent_class, difficulty, depth = selection

    # Initialize the selected matchup using the same crowd rules as the CLI.

    state = GameState.new_game(
        player_class,
        opponent_class,
        balance=balance,
        anti_stall=difficulty in (Difficulty.MEDIUM, Difficulty.HARD)
    )

    # Initialize AI with the selected difficulty and search depth.

    ai = MinimaxAI(
        depth=depth,
        difficulty=difficulty
    )

    # Match statistics

    stats = MatchStats()

    # Background AI worker

    executor = ThreadPoolExecutor(
        max_workers=1
    )

    ai_future = None
    # The advisor uses its own difficulty-adjusted search depth.
    advisor_depth = get_advisor_depth(depth, difficulty)

    # Independent advisor worker; results are accepted only for the same state.
    advisor_executor = ThreadPoolExecutor(max_workers=1)
    advisor_future = None
    advisor_state = None
    advisor_done_state = None

    # Only one visual action plays at a time.
    animation = None

    # Combat log

    combat_log = CombatLog()
    log_font = NativeFont(window, "segoeui", 20)

    running = True

    # --------------------------------------------------------
    # Execute an action
    # --------------------------------------------------------

    def perform_action(action):

        nonlocal state, animation

        # Validate action

        if action not in legal_actions(state):

            return

        before = state

        idx = state.current_player

        # Apply the engine's combat rules

        after = apply_action(
            state,
            action
        )

        # Generate combat description

        message = describe_turn(
            before,
            after,
            idx,
            action
        )

        combat_log.append(message, idx, before.turn_count // 2 + 1)

        # Update match statistics

        stats.record(
            before,
            after,
            idx,
            action
        )

        # Replace old game state

        state = after

        # Animate the result without changing any combat rules.
        animation = CombatAnimation(before, after, idx, action)

    # --------------------------------------------------------
    # Main game loop
    # --------------------------------------------------------

    try:

        while running:

            selected_action = None

            # Release the action lock when the animation finishes.
            if animation is not None and animation.progress() >= 1.0:
                animation = None

            # ================================================
            # HANDLE PLAYER INPUT
            # ================================================

            for event in pygame.event.get():
                if screen.fullscreen_controls.handle(event):
                    continue

                if event.type == pygame.QUIT:

                    running = False

                elif event.type == pygame.KEYDOWN:

                    if event.key == pygame.K_ESCAPE:

                        running = False

                # History remains scrollable even during AI search and animations.
                if event.type == pygame.MOUSEWHEEL:
                    pos = scale_mouse_position(window, pygame.mouse.get_pos())
                    if combat_log.panel.collidepoint(pos):
                        combat_log.scroll(event.y)
                    continue

                # The advisor toggle is available even during AI turns.
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if combat_log.toggle_at(scale_mouse_position(window, event.pos)):
                        advisor_done_state = None
                        if advisor_future is not None:
                            advisor_future.cancel()
                            advisor_state = None
                        continue

                # Ignore combat input while an action is being animated.
                if animation is not None:
                    continue

                # No actions after match ends

                if is_terminal(state):

                    continue

                # No human input during AI turn

                if state.current_player != 0:

                    continue

                # Mouse input

                if event.type == pygame.MOUSEBUTTONDOWN:

                    if event.button == 1:

                        clicked = get_clicked_action(
                            state,
                            scale_mouse_position(window, event.pos)
                        )

                        if clicked is not None:

                            selected_action = clicked

                # Keyboard input

                elif event.type == pygame.KEYDOWN:

                    action = ACTION_KEYS.get(
                        event.key
                    )

                    if action in legal_actions(state):

                        selected_action = action

            if not running:

                break

            # ================================================
            # EXECUTE HUMAN ACTION
            # ================================================

            if (
                selected_action is not None
                and state.current_player == 0
                and not is_terminal(state)
            ):

                perform_action(
                    selected_action
                )

            # ================================================
            # PROCESS AI TURN
            # ================================================

            if (
                animation is None
                and state.current_player == 1
                and not is_terminal(state)
            ):

                # Start background search

                if ai_future is None:

                    ai_future = executor.submit(
                        ai.analyse,
                        state.copy()
                    )

                # Check whether search is complete

                elif ai_future.done():

                    result = ai_future.result()

                    ai_future = None

                    perform_action(
                        result.action
                    )

            # Refresh suggestions only for the current human decision.
            eligible = (combat_log.enabled and animation is None
                        and state.current_player == 0 and not is_terminal(state))
            if advisor_future is not None and advisor_future.done():
                try:
                    moves = advisor_future.result()
                    if eligible and advisor_state is state:
                        combat_log.suggestions = moves
                        advisor_done_state = state
                except Exception:
                    if eligible and advisor_state is state:
                        advisor_done_state = state
                advisor_future = None
                advisor_state = None
            if not eligible:
                combat_log.suggestions = []
                advisor_done_state = None
                combat_log.status = ("Waiting for your turn..." if combat_log.enabled
                                     else "Suggestions disabled.")
            elif advisor_done_state is not state:
                combat_log.suggestions = []
                combat_log.status = "Analysing moves..."
                if advisor_future is None:
                    advisor_state = state
                    advisor_future = advisor_executor.submit(analyse_suggestions, state.copy(), advisor_depth)
            elif not combat_log.suggestions:
                combat_log.status = "No suggestions available."

            # ================================================
            # RENDER GAME
            # ================================================

            draw_game(
                screen,
                font,
                title_font,
                state,
                animation
            )

            draw_action_buttons(
                screen,
                font,
                small_font,
                state,
                window,
                animation
            )

            # ================================================
            # AI THINKING INDICATOR
            # ================================================

            if ai_future is not None:

                draw_text(
                    screen,
                    font,
                    "AI is thinking...",
                    800,
                    480,
                    WARNING_COLOR
                )

            # ================================================
            # COMBAT LOG
            # ================================================

            # Display the complete scrollable history in the right sidebar.
            combat_log.draw(screen, log_font, title_font)

            # ================================================
            # MATCH OVER
            # ================================================

            if is_terminal(state) and animation is None:

                # Wait for the final animation, then show the full summary.
                return show_match_over(
                    window, screen, clock, font, small_font, title_font,
                    state, stats, selection
                )

            # ================================================
            # UPDATE DISPLAY
            # ================================================

            render_scaled_window(window, screen)

            clock.tick(FPS)

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    finally:

        advisor_executor.shutdown(wait=False, cancel_futures=True)
        executor.shutdown(
            wait=False,
            cancel_futures=True
        )

    return "quit"


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
