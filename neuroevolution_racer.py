"""2D neuroevolution racing demo with a live neural-network visualization.

Install dependencies:
    python -m pip install pygame numpy

Run:
    python neuroevolution_racer.py

Controls:
    SPACE  Pause / resume
    F      Toggle simulation speed (1x / 5x)
    N      End this generation and create the next one
    R      Restart evolution with a fresh random population
    ESC    Quit

The demo uses a small feed-forward network (5 -> 8 -> 2) and a genetic
algorithm. It is a presentation/learning prototype, not a realistic driving
simulator; successful evolution is not guaranteed in every run.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pygame


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCREEN_WIDTH = 1400
SCREEN_HEIGHT = 820
PANEL_X = 660
FPS = 60

POPULATION_SIZE = 16
ELITE_COUNT = 2
TOURNAMENT_SIZE = 4
MAX_CAR_STEPS = 1500

INPUT_COUNT = 5
HIDDEN_COUNT = 8
OUTPUT_COUNT = 2
GENOME_SIZE = (INPUT_COUNT * HIDDEN_COUNT) + HIDDEN_COUNT + (HIDDEN_COUNT * OUTPUT_COUNT) + OUTPUT_COUNT

# The track is a ring between two similar ellipses.
TRACK_CX = 330.0
TRACK_CY = 400.0
TRACK_RX = 276.0
TRACK_RY = 310.0
INNER_RATIO = 0.61
CENTER_RATIO = (1.0 + INNER_RATIO) / 2.0
CENTER_RX = TRACK_RX * CENTER_RATIO
CENTER_RY = TRACK_RY * CENTER_RATIO

SENSOR_ANGLES = (-math.pi / 2, -math.pi / 4, 0.0, math.pi / 4, math.pi / 2)
SENSOR_RANGE = 135.0
SENSOR_STEP = 4.0
MAX_SPEED = 4.6
TURN_RATE = 0.047

SAVE_PATH = Path("best_racer.npz")

# Pygame colours
GRASS = (35, 93, 58)
GRASS_DETAIL = (43, 108, 66)
ROAD = (48, 51, 59)
ROAD_EDGE = (182, 185, 178)
CENTRE_LINE = (105, 108, 113)
PANEL_BG = (19, 22, 32)
PANEL_LINE = (48, 54, 69)
TEXT = (235, 239, 246)
MUTED = (156, 165, 182)
POSITIVE = (63, 205, 174)
NEGATIVE = (243, 145, 88)
INPUT_COLOUR = (94, 164, 235)


# ---------------------------------------------------------------------------
# Track geometry and sensor casting
# ---------------------------------------------------------------------------

def track_radius(x: float, y: float) -> float:
    """Return normalized elliptical radius; the track boundaries are 0.61 and 1."""
    dx = (x - TRACK_CX) / TRACK_RX
    dy = (y - TRACK_CY) / TRACK_RY
    return math.sqrt(dx * dx + dy * dy)


def on_track(x: float, y: float) -> bool:
    radius = track_radius(x, y)
    return INNER_RATIO <= radius <= 1.0


def track_angle(x: float, y: float) -> float:
    """Angle around the track; increasing angle follows the intended direction."""
    return math.atan2((y - TRACK_CY) / TRACK_RY, (x - TRACK_CX) / TRACK_RX)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def cast_sensors(x: float, y: float, heading: float) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Return five normalized ray distances and their endpoints."""
    readings: list[float] = []
    endpoints: list[tuple[float, float]] = []

    for relative_angle in SENSOR_ANGLES:
        angle = heading + relative_angle
        last_distance = 0.0
        distance = SENSOR_RANGE

        d = SENSOR_STEP
        while d <= SENSOR_RANGE:
            test_x = x + math.cos(angle) * d
            test_y = y + math.sin(angle) * d
            if not on_track(test_x, test_y):
                distance = d
                break
            last_distance = d
            d += SENSOR_STEP

        # Use the last in-bounds point, so the sensor line stops at the boundary.
        actual_distance = min(last_distance, SENSOR_RANGE)
        readings.append(actual_distance / SENSOR_RANGE)
        endpoints.append((x + math.cos(angle) * actual_distance,
                          y + math.sin(angle) * actual_distance))

    return np.asarray(readings, dtype=np.float32), endpoints


# ---------------------------------------------------------------------------
# Neural network: 5 inputs -> 8 hidden neurons -> 2 outputs
# ---------------------------------------------------------------------------

def random_genome(rng: np.random.Generator) -> np.ndarray:
    """Create a random vector containing every weight and bias."""
    # Moderate initial weights keep tanh/sigmoid activations from saturating too often.
    return rng.normal(0.0, 0.75, size=GENOME_SIZE).astype(np.float32)


class NeuralNetwork:
    def __init__(self, genome: np.ndarray):
        self.genome = np.asarray(genome, dtype=np.float32).copy()
        p = 0

        self.w1 = self.genome[p:p + HIDDEN_COUNT * INPUT_COUNT].reshape(HIDDEN_COUNT, INPUT_COUNT)
        p += HIDDEN_COUNT * INPUT_COUNT
        self.b1 = self.genome[p:p + HIDDEN_COUNT]
        p += HIDDEN_COUNT
        self.w2 = self.genome[p:p + OUTPUT_COUNT * HIDDEN_COUNT].reshape(OUTPUT_COUNT, HIDDEN_COUNT)
        p += OUTPUT_COUNT * HIDDEN_COUNT
        self.b2 = self.genome[p:p + OUTPUT_COUNT]

    def forward(self, inputs: np.ndarray) -> tuple[float, float, np.ndarray]:
        hidden = np.tanh(self.w1 @ inputs + self.b1)
        raw_outputs = self.w2 @ hidden + self.b2

        steering = float(np.tanh(raw_outputs[0]))          # -1 = turn left, +1 = turn right
        throttle = float(1.0 / (1.0 + np.exp(-np.clip(raw_outputs[1], -30, 30))))
        return steering, throttle, hidden


# ---------------------------------------------------------------------------
# Car agent
# ---------------------------------------------------------------------------

CAR_COLOURS = [
    (90, 173, 255), (255, 142, 105), (157, 218, 119), (204, 147, 255),
    (255, 209, 95), (92, 224, 204), (255, 130, 185), (207, 215, 230),
]


@dataclass
class Car:
    genome: np.ndarray
    index: int
    start_angle: float

    def __post_init__(self) -> None:
        self.genome = np.asarray(self.genome, dtype=np.float32).copy()
        self.network = NeuralNetwork(self.genome)

        self.x = TRACK_CX + CENTER_RX * math.cos(self.start_angle)
        self.y = TRACK_CY + CENTER_RY * math.sin(self.start_angle)
        # Tangent to the elliptical centre line, following increasing track angle.
        self.heading = math.atan2(CENTER_RY * math.cos(self.start_angle),
                                  -CENTER_RX * math.sin(self.start_angle))
        self.speed = 1.0
        self.progress = 0.0
        self.steps = 0
        self.alive = True
        self.completed_lap = False
        self.bonus = 0.0

        self.sensor_values = np.zeros(INPUT_COUNT, dtype=np.float32)
        self.sensor_endpoints: list[tuple[float, float]] = []
        self.hidden_activations = np.zeros(HIDDEN_COUNT, dtype=np.float32)
        self.steering = 0.0
        self.throttle = 0.5
        self.last_death_reason = ""

    @property
    def fitness(self) -> float:
        # Progress around the circuit is the main reward. A small survival bonus
        # breaks ties without overwhelming actual driving progress.
        return max(0.0, self.progress) * 100.0 + self.steps * 0.02 + self.bonus

    def update(self) -> None:
        if not self.alive:
            return

        self.sensor_values, self.sensor_endpoints = cast_sensors(self.x, self.y, self.heading)
        self.steering, self.throttle, self.hidden_activations = self.network.forward(self.sensor_values)

        # Throttle controls acceleration; low throttle also allows the car to slow down.
        acceleration = self.throttle * 0.17 - 0.045
        self.speed = max(0.0, min(MAX_SPEED, self.speed + acceleration))

        # Steering has greater effect at speed, like a simple car model.
        speed_factor = 0.30 + 0.70 * (self.speed / MAX_SPEED)
        self.heading = wrap_angle(self.heading + self.steering * TURN_RATE * speed_factor)

        previous_angle = track_angle(self.x, self.y)
        self.x += math.cos(self.heading) * self.speed
        self.y += math.sin(self.heading) * self.speed
        self.steps += 1

        if not on_track(self.x, self.y):
            self.alive = False
            self.last_death_reason = "off track"
            return

        new_angle = track_angle(self.x, self.y)
        delta = wrap_angle(new_angle - previous_angle)
        self.progress += delta

        if self.progress >= 2.0 * math.pi:
            self.completed_lap = True
            self.alive = False
            self.bonus = 500.0
            self.last_death_reason = "lap completed"
        elif self.steps >= MAX_CAR_STEPS:
            self.alive = False
            self.last_death_reason = "time limit"


# ---------------------------------------------------------------------------
# Genetic algorithm / generation manager
# ---------------------------------------------------------------------------

class EvolutionSimulation:
    def __init__(self) -> None:
        self.rng = np.random.default_rng()
        self.generation = 1
        self.global_best_score = -1.0
        self.global_best_genome: np.ndarray | None = None
        self.last_generation_best = 0.0
        self.saved_message = ""
        self.genomes = [random_genome(self.rng) for _ in range(POPULATION_SIZE)]
        self.cars: list[Car] = []
        self._spawn_population()

    def _spawn_population(self) -> None:
        self.cars = []
        # Spread agents around the circuit so they are visible and encounter
        # different sections of the same track from the first generation.
        for i, genome in enumerate(self.genomes):
            theta = -math.pi / 2.0 + (2.0 * math.pi * i / POPULATION_SIZE)
            self.cars.append(Car(genome=genome, index=i, start_angle=theta))

    def update(self) -> None:
        for car in self.cars:
            car.update()

        if all(not car.alive for car in self.cars):
            self.next_generation()

    def _tournament_parent(self, ranked: list[Car]) -> np.ndarray:
        k = min(TOURNAMENT_SIZE, len(ranked))
        contestants = random.sample(ranked, k)
        return max(contestants, key=lambda car: car.fitness).genome

    def _crossover(self, parent_a: np.ndarray, parent_b: np.ndarray) -> np.ndarray:
        mask = self.rng.random(GENOME_SIZE) < 0.5
        return np.where(mask, parent_a, parent_b).astype(np.float32)

    def _mutate(self, genome: np.ndarray) -> np.ndarray:
        child = genome.copy()
        mask = self.rng.random(GENOME_SIZE) < 0.08
        noise = self.rng.normal(0.0, 0.32, size=GENOME_SIZE).astype(np.float32)
        child[mask] += noise[mask]
        # Occasional larger parameter changes encourage exploration.
        if self.rng.random() < 0.06:
            index = int(self.rng.integers(0, GENOME_SIZE))
            child[index] += float(self.rng.normal(0.0, 0.85))
        return np.clip(child, -3.0, 3.0).astype(np.float32)

    def next_generation(self) -> None:
        ranked = sorted(self.cars, key=lambda car: car.fitness, reverse=True)
        if not ranked:
            return

        champion = ranked[0]
        self.last_generation_best = champion.fitness
        if champion.fitness > self.global_best_score:
            self.global_best_score = champion.fitness
            self.global_best_genome = champion.genome.copy()
            try:
                np.savez(SAVE_PATH, genome=self.global_best_genome,
                         score=np.asarray([self.global_best_score]),
                         generation=np.asarray([self.generation]))
                self.saved_message = f"Best network saved to {SAVE_PATH}"
            except OSError:
                self.saved_message = "Could not save best network (check folder permissions)."

        new_genomes = [ranked[i].genome.copy() for i in range(min(ELITE_COUNT, len(ranked)))]
        while len(new_genomes) < POPULATION_SIZE:
            parent_a = self._tournament_parent(ranked)
            parent_b = self._tournament_parent(ranked)
            child = self._crossover(parent_a, parent_b)
            new_genomes.append(self._mutate(child))

        self.genomes = new_genomes
        self.generation += 1
        self._spawn_population()

    def reset(self) -> None:
        self.generation = 1
        self.global_best_score = -1.0
        self.global_best_genome = None
        self.last_generation_best = 0.0
        self.saved_message = ""
        self.genomes = [random_genome(self.rng) for _ in range(POPULATION_SIZE)]
        self._spawn_population()

    def force_next_generation(self) -> None:
        self.next_generation()

    def focus_car(self) -> Car:
        active = [car for car in self.cars if car.alive]
        if active:
            return max(active, key=lambda car: car.fitness)
        return max(self.cars, key=lambda car: car.fitness)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def make_fonts() -> tuple[pygame.font.Font, pygame.font.Font, pygame.font.Font]:
    return (
        pygame.font.SysFont("consolas", 24, bold=True),
        pygame.font.SysFont("consolas", 17),
        pygame.font.SysFont("consolas", 13),
    )


def draw_text(surface: pygame.Surface, font: pygame.font.Font, text: str,
              x: int, y: int, colour: tuple[int, int, int] = TEXT,
              *, center: bool = False) -> None:
    image = font.render(text, True, colour)
    rect = image.get_rect()
    if center:
        rect.center = (x, y)
    else:
        rect.topleft = (x, y)
    surface.blit(image, rect)


def draw_track(surface: pygame.Surface) -> None:
    surface.fill(GRASS)
    # Subtle grass stripes add a little visual texture without obscuring the cars.
    for x in range(15, PANEL_X, 48):
        pygame.draw.line(surface, GRASS_DETAIL, (x, 0), (x, SCREEN_HEIGHT), 1)

    outer = pygame.Rect(int(TRACK_CX - TRACK_RX), int(TRACK_CY - TRACK_RY),
                        int(2 * TRACK_RX), int(2 * TRACK_RY))
    inner_rx = TRACK_RX * INNER_RATIO
    inner_ry = TRACK_RY * INNER_RATIO
    inner = pygame.Rect(int(TRACK_CX - inner_rx), int(TRACK_CY - inner_ry),
                        int(2 * inner_rx), int(2 * inner_ry))

    pygame.draw.ellipse(surface, ROAD, outer)
    pygame.draw.ellipse(surface, ROAD_EDGE, outer, 4)
    pygame.draw.ellipse(surface, GRASS, inner)
    pygame.draw.ellipse(surface, ROAD_EDGE, inner, 4)

    # Dashed centre line.
    for i in range(64):
        if i % 2 == 0:
            theta1 = 2 * math.pi * i / 64
            theta2 = 2 * math.pi * (i + 0.75) / 64
            p1 = (int(TRACK_CX + CENTER_RX * math.cos(theta1)),
                  int(TRACK_CY + CENTER_RY * math.sin(theta1)))
            p2 = (int(TRACK_CX + CENTER_RX * math.cos(theta2)),
                  int(TRACK_CY + CENTER_RY * math.sin(theta2)))
            pygame.draw.line(surface, CENTRE_LINE, p1, p2, 2)

    # Checkered start/finish line across the road at the top of the circuit.
    outer_top = TRACK_CY - TRACK_RY + 2
    inner_top = TRACK_CY - inner_ry - 2
    tiles = 12
    tile_h = max(1, int((inner_top - outer_top) / tiles))
    for i in range(tiles):
        colour = (245, 245, 245) if i % 2 == 0 else (32, 34, 40)
        pygame.draw.rect(surface, colour,
                         pygame.Rect(int(TRACK_CX - 6), int(outer_top + i * tile_h),
                                     12, tile_h + 1))

    draw_text(surface, pygame.font.SysFont("consolas", 15, bold=True),
              "TRACK / LIVE AGENTS", 18, 18, (228, 238, 226))


def car_polygon(car: Car, length: float = 19.0, width: float = 11.0) -> list[tuple[int, int]]:
    local_points = [(length / 2, 0), (-length / 2, -width / 2),
                    (-length / 3, 0), (-length / 2, width / 2)]
    points = []
    c, s = math.cos(car.heading), math.sin(car.heading)
    for lx, ly in local_points:
        wx = car.x + lx * c - ly * s
        wy = car.y + lx * s + ly * c
        points.append((int(wx), int(wy)))
    return points


def draw_car(surface: pygame.Surface, car: Car, highlighted: bool = False) -> None:
    colour = (255, 244, 155) if highlighted else CAR_COLOURS[car.index % len(CAR_COLOURS)]
    points = car_polygon(car)
    if highlighted:
        pygame.draw.polygon(surface, (250, 250, 255), car_polygon(car, 25, 16))
    pygame.draw.polygon(surface, colour, points)
    pygame.draw.circle(surface, (22, 27, 32), (int(car.x), int(car.y)), 2)


def scale_activation(value: float, base: tuple[int, int, int]) -> tuple[int, int, int]:
    intensity = 0.30 + 0.70 * min(1.0, abs(float(value)))
    return tuple(max(0, min(255, int(channel * intensity))) for channel in base)


def draw_network(surface: pygame.Surface, focus: Car, sim: EvolutionSimulation,
                 fonts: tuple[pygame.font.Font, pygame.font.Font, pygame.font.Font],
                 paused: bool, steps_per_frame: int) -> None:
    title_font, body_font, small_font = fonts
    pygame.draw.rect(surface, PANEL_BG, pygame.Rect(PANEL_X, 0, SCREEN_WIDTH - PANEL_X, SCREEN_HEIGHT))
    pygame.draw.line(surface, PANEL_LINE, (PANEL_X, 0), (PANEL_X, SCREEN_HEIGHT), 2)

    draw_text(surface, title_font, "NEUROEVOLUTION RACER", PANEL_X + 26, 22)
    draw_text(surface, small_font,
              f"GEN {sim.generation:03d}   ACTIVE {sum(c.alive for c in sim.cars):02d}/{POPULATION_SIZE}   SPEED {steps_per_frame}x",
              PANEL_X + 28, 57, MUTED)
    draw_text(surface, small_font,
              f"FOCUS AGENT #{focus.index + 1:02d}   {'PAUSED' if paused else 'SIMULATING'}",
              PANEL_X + 28, 79, (255, 220, 115) if paused else POSITIVE)

    # A divider beneath the header.
    pygame.draw.line(surface, PANEL_LINE, (PANEL_X + 24, 108), (SCREEN_WIDTH - 24, 108), 1)

    x_input, x_hidden, x_output = 765, 980, 1170
    ys_input = [275, 333, 391, 449, 507]
    ys_hidden = [247, 289, 331, 373, 415, 457, 499, 541]
    ys_output = [365, 475]
    positions = [list(zip([x_input] * INPUT_COUNT, ys_input)),
                 list(zip([x_hidden] * HIDDEN_COUNT, ys_hidden)),
                 list(zip([x_output] * OUTPUT_COUNT, ys_output))]

    draw_text(surface, body_font, "INPUTS", x_input, 132, INPUT_COLOUR, center=True)
    draw_text(surface, body_font, "HIDDEN", x_hidden, 132, POSITIVE, center=True)
    draw_text(surface, body_font, "OUTPUTS", x_output, 132, NEGATIVE, center=True)
    draw_text(surface, small_font, "sensor readings", x_input, 154, MUTED, center=True)
    draw_text(surface, small_font, "learned features", x_hidden, 154, MUTED, center=True)
    draw_text(surface, small_font, "car controls", x_output, 154, MUTED, center=True)

    # Draw weighted connections first, so neuron circles sit on top.
    w1, w2 = focus.network.w1, focus.network.w2
    for i, p in enumerate(positions[0]):
        for j, q in enumerate(positions[1]):
            weight = float(w1[j, i])
            magnitude = min(1.0, abs(weight) / 2.0)
            base = POSITIVE if weight >= 0 else NEGATIVE
            colour = tuple(int(c * (0.25 + 0.75 * magnitude)) for c in base)
            pygame.draw.line(surface, colour, p, q, max(1, min(4, int(1 + abs(weight) * 1.05))) )
    for i, p in enumerate(positions[1]):
        for j, q in enumerate(positions[2]):
            weight = float(w2[j, i])
            magnitude = min(1.0, abs(weight) / 2.0)
            base = POSITIVE if weight >= 0 else NEGATIVE
            colour = tuple(int(c * (0.25 + 0.75 * magnitude)) for c in base)
            pygame.draw.line(surface, colour, p, q, max(1, min(4, int(1 + abs(weight) * 1.05))) )

    input_labels = ["Left 90°", "Left 45°", "Ahead", "Right 45°", "Right 90°"]
    for i, (x, y) in enumerate(positions[0]):
        val = float(focus.sensor_values[i])
        pygame.draw.circle(surface, (31, 39, 53), (x, y), 17)
        pygame.draw.circle(surface, scale_activation(val, INPUT_COLOUR), (x, y), 14)
        pygame.draw.circle(surface, (221, 231, 244), (x, y), 14, 1)
        label = small_font.render(input_labels[i], True, MUTED)
        surface.blit(label, (x - 75, y - label.get_height() // 2))
        value_image = small_font.render(f"{val:.2f}", True, (255, 255, 255))
        surface.blit(value_image, value_image.get_rect(center=(x, y)))

    for i, (x, y) in enumerate(positions[1]):
        val = float(focus.hidden_activations[i])
        base = POSITIVE if val >= 0 else NEGATIVE
        pygame.draw.circle(surface, (31, 39, 53), (x, y), 17)
        pygame.draw.circle(surface, scale_activation(val, base), (x, y), 14)
        pygame.draw.circle(surface, (221, 231, 244), (x, y), 14, 1)
        value_image = small_font.render(f"{val:+.1f}", True, (255, 255, 255))
        surface.blit(value_image, value_image.get_rect(center=(x, y)))

    output_values = [focus.steering, focus.throttle]
    output_names = ["STEERING", "THROTTLE"]
    for i, (x, y) in enumerate(positions[2]):
        val = float(output_values[i])
        base = POSITIVE if val >= 0 else NEGATIVE
        pygame.draw.circle(surface, (31, 39, 53), (x, y), 21)
        pygame.draw.circle(surface, scale_activation(val, base), (x, y), 18)
        pygame.draw.circle(surface, (241, 244, 250), (x, y), 18, 1)
        value_image = small_font.render(f"{val:+.2f}" if i == 0 else f"{val:.2f}", True, (255, 255, 255))
        surface.blit(value_image, value_image.get_rect(center=(x, y)))
        draw_text(surface, small_font, output_names[i], x + 30, y - 7, MUTED)

    pygame.draw.line(surface, PANEL_LINE, (PANEL_X + 24, 605), (SCREEN_WIDTH - 24, 605), 1)

    draw_text(surface, body_font, "LIVE AGENT STATUS", PANEL_X + 28, 623, TEXT)
    progress_fraction = max(0.0, min(1.0, focus.progress / (2.0 * math.pi)))
    bar_x, bar_y, bar_w, bar_h = PANEL_X + 28, 657, 335, 12
    pygame.draw.rect(surface, (44, 50, 64), pygame.Rect(bar_x, bar_y, bar_w, bar_h), border_radius=5)
    pygame.draw.rect(surface, POSITIVE,
                     pygame.Rect(bar_x, bar_y, int(bar_w * progress_fraction), bar_h), border_radius=5)
    draw_text(surface, small_font, f"LAP PROGRESS  {progress_fraction * 100:5.1f}%",
              bar_x, bar_y + 19, MUTED)
    draw_text(surface, small_font, f"FITNESS  {focus.fitness:7.2f}", PANEL_X + 410, 657, TEXT)
    draw_text(surface, small_font, f"SPEED  {focus.speed:4.2f}", PANEL_X + 410, 679, TEXT)
    draw_text(surface, small_font, f"STEPS  {focus.steps:4d}", PANEL_X + 410, 701, TEXT)

    # Legend and controls.
    pygame.draw.line(surface, PANEL_LINE, (PANEL_X + 24, 735), (SCREEN_WIDTH - 24, 735), 1)
    pygame.draw.line(surface, POSITIVE, (PANEL_X + 30, 755), (PANEL_X + 55, 755), 3)
    draw_text(surface, small_font, "positive weight", PANEL_X + 62, 747, MUTED)
    pygame.draw.line(surface, NEGATIVE, (PANEL_X + 190, 755), (PANEL_X + 215, 755), 3)
    draw_text(surface, small_font, "negative weight", PANEL_X + 222, 747, MUTED)
    draw_text(surface, small_font, "SPACE pause   F speed   N next gen   R reset   ESC quit",
              PANEL_X + 28, 782, (204, 211, 223))


def draw_scene(screen: pygame.Surface, sim: EvolutionSimulation,
               fonts: tuple[pygame.font.Font, pygame.font.Font, pygame.font.Font],
               paused: bool, steps_per_frame: int) -> None:
    draw_track(screen)
    focus = sim.focus_car()

    # Highlighted agent's sensor rays are drawn behind the cars.
    for p in focus.sensor_endpoints:
        pygame.draw.line(screen, (247, 213, 91), (int(focus.x), int(focus.y)),
                         (int(p[0]), int(p[1])), 2)
        pygame.draw.circle(screen, (255, 235, 133), (int(p[0]), int(p[1])), 3)

    for car in sim.cars:
        draw_car(screen, car, highlighted=(car is focus))

    # A small local status card over the track.
    card = pygame.Rect(18, SCREEN_HEIGHT - 86, 285, 60)
    pygame.draw.rect(screen, (20, 29, 35), card, border_radius=8)
    pygame.draw.rect(screen, (84, 105, 95), card, 1, border_radius=8)
    draw_text(screen, fonts[1], f"GENERATION {sim.generation:03d}", 30, SCREEN_HEIGHT - 77)
    draw_text(screen, fonts[2], f"Best this generation: {sim.last_generation_best:.1f}",
              30, SCREEN_HEIGHT - 48, (187, 211, 193))

    draw_network(screen, focus, sim, fonts, paused, steps_per_frame)


def main() -> None:
    pygame.init()
    pygame.display.set_caption("Neuroevolution Racer — Live Neural Network")
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    clock = pygame.time.Clock()
    fonts = make_fonts()

    sim = EvolutionSimulation()
    paused = False
    steps_per_frame = 1
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_f:
                    steps_per_frame = 5 if steps_per_frame == 1 else 1
                elif event.key == pygame.K_n:
                    sim.force_next_generation()
                elif event.key == pygame.K_r:
                    sim.reset()

        if not paused:
            for _ in range(steps_per_frame):
                sim.update()

        draw_scene(screen, sim, fonts, paused, steps_per_frame)
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
