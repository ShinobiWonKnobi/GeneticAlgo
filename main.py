"""
2D biped + genetic algorithm demo (Pygame + Pymunk).
Seminar Presentation Mode.

Controls:
  SPACE     Pause / resume replay
  E         Evolve one generation (uses CPU pool)
  A         Toggle auto-evolve (background thread)
  D         Toggle demo/show mode (auto-evolve + announcements)
  R         Reset replay from t=0
  [  ]      Decrease / increase replay speed (1x–8x)
  N         New run (reset population + history)
  H         Toggle help overlay
  I         Toggle info panel (GA concepts)
  P         Toggle population view (show many bipeds at once)
  T         Toggle timeline view (milestone comparison)
  ,  .      Cycle saved best genomes (milestones)
  1 2 3     GA presets: conservative / default / aggressive mutation
  S         Save best genome to best_genome.npy
  L         Load genome from best_genome.npy
  ESC       Quit
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pygame
import pymunk

import biped
from biped import BipedBodies, SIM_STEPS, build_for_view, get_state_into, run_episode
from brain import GENOME_SIZE, INPUT_DIM, forward_packed, random_genome, unpack
from config import POPULATION_SIZE
from evaluation import evaluate_population, make_pool
from ga import initial_population, next_generation

SAVE_PATH = Path(__file__).resolve().parent / "best_genome.npy"

REPLAY_SPEEDS = (1, 2, 4, 8)

# Population view settings
POP_VIEW_N = 40
POP_VIEW_COLS = 8

# GA preset tuning (demo-friendly)
PRESETS = {
    "1": {"name": "conservative", "sigma": 0.10, "gene_prob": 0.08},
    "2": {"name": "default", "sigma": 0.16, "gene_prob": 0.11},
    "3": {"name": "aggressive", "sigma": 0.24, "gene_prob": 0.16},
}

# ── Color Palette ───────────────────────────────────────────────
_COL_TORSO = (120, 160, 220)
_COL_THIGH = (80, 170, 120)
_COL_CALF = (220, 150, 100)
_COL_HEAD = (225, 200, 175)
_COL_OUTLINE = (28, 30, 38)
_COL_JOINT = (240, 240, 250)
_COL_CHART_BEST = (90, 220, 130)
_COL_CHART_MEAN = (100, 140, 230)
_COL_TEXT = (235, 235, 240)
_COL_TEXT_DIM = (160, 165, 180)
_COL_GOLD = (240, 210, 100)
_COL_GROUND_1 = (55, 82, 58)
_COL_GROUND_2 = (95, 130, 95)
_COL_RULER = (75, 110, 78)

# ── Camera ──────────────────────────────────────────────────────
CAM_LERP = 0.07

# ── Trail ───────────────────────────────────────────────────────
TRAIL_INTERVAL = 8
TRAIL_MAX = 25

# ── GA Educational Messages ─────────────────────────────────────────
GA_MESSAGES = [
    ("Tournament Selection", "Groups of 3 compete — fittest becomes a parent. Balances exploration vs exploitation.", _COL_CHART_BEST),
    ("Uniform Crossover",    "Each gene: 50% from parent A, 50% from parent B. Creates novel combinations.",             (100, 180, 255)),
    ("Gaussian Mutation",    "Random noise added to ~11% of genes. Explores nearby solutions.",                          (240, 140, 100)),
    ("Elitism",              "Top 3 individuals survive unchanged into the next generation.",                              _COL_GOLD),
    ("Neural Network",       "12 body sensors -> 16 hidden neurons (tanh) -> 4 motor commands.",                          (180, 140, 240)),
    ("Fitness Function",     "Rewards: forward velocity + staying upright + head height. Penalizes falling.",             _COL_CHART_MEAN),
]
MSG_CYCLE_SEC = 5

STATUS_TTL_SEC = 2.5


def _head_world(bodies: BipedBodies) -> pymunk.Vec2d:
    """World position of head center (accounts for torso rotation)."""
    return bodies.torso.local_to_world(pymunk.Vec2d(0, biped.TORSO_HH + 12))


def _body_color(shape: pymunk.Shape, bodies: BipedBodies, torso_color: tuple[int, int, int] | None = None) -> tuple[int, int, int]:
    b = shape.body
    if b == bodies.torso:
        return torso_color if torso_color else _COL_TORSO
    if b in (bodies.thigh_l, bodies.thigh_r):
        return _COL_THIGH
    if b in (bodies.calf_l, bodies.calf_r):
        return _COL_CALF
    return _COL_TORSO


def world_to_screen(p: pymunk.Vec2d, cam: pymunk.Vec2d, screen_h: int) -> tuple[int, int]:
    adj = p - cam
    return int(adj.x), int(screen_h - adj.y)

def world_to_screen_xform(
    p: pymunk.Vec2d,
    cam: pymunk.Vec2d,
    origin_x: float,
    origin_y: float,
    scale: float,
) -> tuple[int, int]:
    """World→screen with camera, plus origin offset and zoom."""
    adj = (p - cam) * scale
    return int(origin_x + adj.x), int(origin_y - adj.y)


def draw_sky(surface: pygame.Surface, w: int, h: int) -> None:
    # Important: clear the whole screen every frame.
    # If we only paint the top portion, old pixels remain and create streaks/stripes.
    surface.fill((18, 22, 38))
    for y in range(0, h, 3):
        t = y / max(h - 1, 1)
        c = (18 + int(22 * t), 22 + int(28 * t), 38 + int(45 * t))
        pygame.draw.rect(surface, c, (0, y, w, 3))


def draw_ground(surface: pygame.Surface, cam: pymunk.Vec2d, screen_h: int) -> None:
    a = world_to_screen(pymunk.Vec2d(-200, biped.GROUND_Y), cam, screen_h)
    b = world_to_screen(pymunk.Vec2d(biped.GROUND_LEN, biped.GROUND_Y), cam, screen_h)
    pygame.draw.line(surface, _COL_GROUND_1, a, b, 8)
    pygame.draw.line(surface, _COL_GROUND_2, a, b, 3)

def draw_ground_xform(
    surface: pygame.Surface,
    cam: pymunk.Vec2d,
    origin_x: float,
    origin_y: float,
    scale: float,
    lane_w: int,
) -> None:
    # Draw ground using the same transform as bodies so there's no “floating”.
    a = world_to_screen_xform(pymunk.Vec2d(-200, biped.GROUND_Y), cam, origin_x, origin_y, scale)
    b = world_to_screen_xform(pymunk.Vec2d(biped.GROUND_LEN, biped.GROUND_Y), cam, origin_x, origin_y, scale)
    pygame.draw.line(surface, _COL_GROUND_1, a, b, max(2, int(6 * scale)))
    pygame.draw.line(surface, _COL_GROUND_2, a, b, max(1, int(3 * scale)))

def draw_poly(
    surface: pygame.Surface,
    shape: pymunk.Shape,
    cam: pymunk.Vec2d,
    screen_h: int,
    color: tuple[int, int, int],
) -> None:
    body = shape.body
    verts = [world_to_screen(body.local_to_world(v), cam, screen_h) for v in shape.get_vertices()]
    if len(verts) >= 2:
        pygame.draw.polygon(surface, color, verts)
        pygame.draw.polygon(surface, _COL_OUTLINE, verts, 2)

def draw_poly_xform(
    surface: pygame.Surface,
    shape: pymunk.Shape,
    cam: pymunk.Vec2d,
    origin_x: float,
    origin_y: float,
    scale: float,
    color: tuple[int, int, int],
) -> None:
    body = shape.body
    verts = [
        world_to_screen_xform(body.local_to_world(v), cam, origin_x, origin_y, scale)
        for v in shape.get_vertices()
    ]
    if len(verts) >= 2:
        pygame.draw.polygon(surface, color, verts)
        pygame.draw.polygon(surface, _COL_OUTLINE, verts, max(1, int(2 * scale)))

def draw_head(surface: pygame.Surface, bodies: BipedBodies, cam: pymunk.Vec2d, screen_h: int) -> None:
    hp = _head_world(bodies)
    sp = world_to_screen(hp, cam, screen_h)
    pygame.draw.circle(surface, _COL_HEAD, sp, 9)
    pygame.draw.circle(surface, _COL_OUTLINE, sp, 9, 2)
    eye_local = pymunk.Vec2d(4, biped.TORSO_HH + 15)
    ep = world_to_screen(bodies.torso.local_to_world(eye_local), cam, screen_h)
    pygame.draw.circle(surface, _COL_OUTLINE, ep, 2)


def draw_head_xform(
    surface: pygame.Surface,
    bodies: BipedBodies,
    cam: pymunk.Vec2d,
    origin_x: float,
    origin_y: float,
    scale: float,
) -> None:
    hp = _head_world(bodies)
    sp = world_to_screen_xform(hp, cam, origin_x, origin_y, scale)
    r = max(2, int(9 * scale))
    pygame.draw.circle(surface, _COL_HEAD, sp, r)
    pygame.draw.circle(surface, _COL_OUTLINE, sp, r, max(1, int(2 * scale)))


def draw_joints(surface: pygame.Surface, bodies: BipedBodies, cam: pymunk.Vec2d, screen_h: int) -> None:
    t = bodies.torso
    for hip_x in (-biped.HIP_SPREAD, biped.HIP_SPREAD):
        p = pymunk.Vec2d(t.position.x + hip_x, t.position.y - biped.TORSO_HH)
        s = world_to_screen(p, cam, screen_h)
        pygame.draw.circle(surface, _COL_JOINT, s, 5, 2)

def draw_joints_xform(
    surface: pygame.Surface,
    bodies: BipedBodies,
    cam: pymunk.Vec2d,
    origin_x: float,
    origin_y: float,
    scale: float,
) -> None:
    t = bodies.torso
    for hip_x in (-biped.HIP_SPREAD, biped.HIP_SPREAD):
        p = pymunk.Vec2d(t.position.x + hip_x, t.position.y - biped.TORSO_HH)
        s = world_to_screen_xform(p, cam, origin_x, origin_y, scale)
        pygame.draw.circle(surface, _COL_JOINT, s, max(1, int(5 * scale)), max(1, int(2 * scale)))

def draw_space(
    surface: pygame.Surface,
    space: pymunk.Space,
    cam: pymunk.Vec2d,
    screen_h: int,
    bodies: BipedBodies,
    torso_color: tuple[int, int, int] | None = None,
) -> None:
    draw_ground(surface, cam, screen_h)
    for shape in space.shapes:
        if not shape.body or shape.body.body_type == pymunk.Body.STATIC:
            continue
        if isinstance(shape, pymunk.Poly):
            draw_poly(surface, shape, cam, screen_h, _body_color(shape, bodies, torso_color))
    draw_joints(surface, bodies, cam, screen_h)
    draw_head(surface, bodies, cam, screen_h)


def draw_ground_ruler(
    surface: pygame.Surface, cam: pymunk.Vec2d, screen_h: int,
    start_x: float, font: pygame.font.Font,
) -> None:
    """Tick marks every 100px showing distance from start."""
    for d in range(0, 1800, 100):
        wx = start_x + d
        sp = world_to_screen(pymunk.Vec2d(wx, biped.GROUND_Y), cam, screen_h)
        if -20 < sp[0] < surface.get_width() + 20:
            pygame.draw.line(surface, _COL_RULER, (sp[0], sp[1] - 6), (sp[0], sp[1] + 2), 2)
            if d % 200 == 0:
                lbl = font.render(str(d), True, _COL_RULER)
                surface.blit(lbl, (sp[0] - lbl.get_width() // 2, sp[1] + 4))


def draw_trail(
    surface: pygame.Surface, trail: list[tuple[float, float]],
    cam: pymunk.Vec2d, screen_h: int,
) -> None:
    n = len(trail)
    for i, (tx, ty) in enumerate(trail):
        t = (i + 1) / max(n, 1)
        brightness = 0.25 + 0.75 * t
        c = tuple(int(v * brightness) for v in _COL_TORSO)
        sp = world_to_screen(pymunk.Vec2d(tx, ty), cam, screen_h)
        r = max(2, int(4 * t))
        pygame.draw.circle(surface, c, sp, r)


def draw_distance_marker(
    surface: pygame.Surface, bodies: BipedBodies,
    cam: pymunk.Vec2d, screen_h: int, font: pygame.font.Font,
) -> None:
    sx = bodies.start_x
    dx = bodies.torso.position.x - sx
    # Start line
    sa = world_to_screen(pymunk.Vec2d(sx, biped.GROUND_Y), cam, screen_h)
    sb = world_to_screen(pymunk.Vec2d(sx, biped.GROUND_Y + 180), cam, screen_h)
    pygame.draw.line(surface, _COL_GOLD, sa, sb, 1)
    # Distance label near biped
    if dx > 10:
        tp = world_to_screen(
            pymunk.Vec2d(bodies.torso.position.x, biped.GROUND_Y + 22), cam, screen_h
        )
        lbl = font.render(f"{dx:.0f} px", True, _COL_GOLD)
        surface.blit(lbl, (tp[0] - lbl.get_width() // 2, tp[1]))


def draw_space_xform(
    surface: pygame.Surface,
    space: pymunk.Space,
    cam: pymunk.Vec2d,
    origin_x: float,
    origin_y: float,
    scale: float,
    lane_w: int,
    bodies: BipedBodies,
    torso_color: tuple[int, int, int] | None = None,
) -> None:
    draw_ground_xform(surface, cam, origin_x, origin_y, scale, lane_w)
    for shape in space.shapes:
        if not shape.body or shape.body.body_type == pymunk.Body.STATIC:
            continue
        if isinstance(shape, pymunk.Poly):
            draw_poly_xform(surface, shape, cam, origin_x, origin_y, scale, _body_color(shape, bodies, torso_color))
    draw_joints_xform(surface, bodies, cam, origin_x, origin_y, scale)
    draw_head_xform(surface, bodies, cam, origin_x, origin_y, scale)


def step_sim(
    space: pymunk.Space,
    bodies: BipedBodies,
    weights: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    step_index: int,
    state_buf: np.ndarray,
) -> None:
    w1, b1, w2, b2 = weights
    phase = biped.PHASE_SPEED * np.pi * step_index * biped.DT
    get_state_into(bodies, float(phase), state_buf)
    motor_cmds = forward_packed(w1, b1, w2, b2, state_buf)
    for m, cmd in zip(bodies.motors, motor_cmds):
        m.rate = float(cmd) * biped.MAX_MOTOR_RATE
    space.step(biped.DT)


class PopSim:
    __slots__ = ("space", "bodies", "weights", "state_buf", "step", "fitness")

    def __init__(self, genome: np.ndarray, fitness: float | None = None):
        self.space, self.bodies = build_for_view()
        self.weights = unpack(genome)
        self.state_buf = np.empty(INPUT_DIM, dtype=np.float64)
        self.step = 0
        self.fitness = fitness

    def tick(self) -> None:
        if self.step >= SIM_STEPS:
            # loop this mini-sim so you can keep watching variation
            self.space, self.bodies = build_for_view()
            self.step = 0
        step_sim(self.space, self.bodies, self.weights, self.step, self.state_buf)
        self.step += 1


def _make_population_sims(pop: np.ndarray, fits: np.ndarray | None) -> list[PopSim]:
    n = min(len(pop), POP_VIEW_N)
    if fits is None or len(fits) != len(pop):
        order = np.arange(len(pop))
    else:
        order = np.argsort(-fits)
    sims: list[PopSim] = []
    for i in range(n):
        idx = int(order[i])
        fit = float(fits[idx]) if fits is not None and len(fits) == len(pop) else None
        sims.append(PopSim(pop[idx], fitness=fit))
    return sims


def evolution_worker(
    result_queue: queue.Queue,
    cmd_queue: queue.Queue,
    rng_seed: int,
    executor,
    pop_init: np.ndarray,
    preset_key: str,
) -> None:
    rng = np.random.default_rng(rng_seed)
    pop = np.asarray(pop_init, dtype=np.float64)
    gen = 0
    seed_base = 0
    best_hist: list[float] = []
    p = PRESETS.get(preset_key, PRESETS["2"])

    while True:
        try:
            cmd = cmd_queue.get_nowait()
        except queue.Empty:
            cmd = None
        if cmd == "stop":
            break

        t0 = time.perf_counter()
        try:
            fits, best_fit, best_g = evaluate_population(pop, seed_base, executor)
            elapsed = time.perf_counter() - t0
            err: str | None = None
        except Exception as e:  # keep demo alive even if a worker explodes
            elapsed = time.perf_counter() - t0
            fits = np.zeros(len(pop), dtype=np.float64)
            best_fit = 0.0
            best_g = pop[0].copy()
            err = f"auto-evolve error: {type(e).__name__}"

        seed_base += len(pop) * 31
        best_hist.append(best_fit)
        if len(best_hist) > 120:
            best_hist = best_hist[-120:]
        gen += 1
        try:
            pop = next_generation(
                pop,
                fits,
                rng,
                mutation_sigma=p["sigma"],
                mutation_gene_prob=p["gene_prob"],
            )
        except Exception:
            pop = initial_population(POPULATION_SIZE, rng)
        result_queue.put(
            {
                "generation": gen,
                "best_fitness": best_fit,
                "mean_fitness": float(np.mean(fits)),
                "best_genome": best_g,
                "history": list(best_hist),
                "eval_seconds": elapsed,
                "error": err,
                "pop": pop,
                "fits": fits,
            }
        )


def main() -> None:
    try:
        pygame.init()
    except Exception as e:
        raise SystemExit(f"pygame init failed: {e}") from e

    w, h = 1280, 720
    screen = pygame.display.set_mode((w, h))
    pygame.display.set_caption("Genetic Algorithm — Biped Evolution Showcase")
    font = pygame.font.SysFont("consolas", 17)
    font_small = pygame.font.SysFont("consolas", 14)
    font_title = pygame.font.SysFont("consolas", 30, bold=True)
    font_announce = pygame.font.SysFont("consolas", 42, bold=True)
    font_announce_sub = pygame.font.SysFont("consolas", 20)

    # Pool can fail to start on some Windows setups; allow graceful fallback.
    try:
        pool = make_pool()
        pool_ok = True
    except Exception:
        pool = None
        pool_ok = False

    rng = np.random.default_rng(42)
    best_genome = random_genome(rng)
    pop = initial_population(POPULATION_SIZE, rng)
    last_fits: np.ndarray | None = None
    mean_history: list[float] = []
    best_snapshots: list[tuple[int, float, np.ndarray]] = []
    snapshot_idx: int | None = None
    preset_key = "2"
    show_help = False
    show_population = False
    run_seed = 42
    pop_sims: list[PopSim] = []

    def eval_one(g: np.ndarray) -> float:
        return float(run_episode(g, SIM_STEPS, seed=1))

    try:
        best_fitness = eval_one(best_genome)
    except Exception:
        best_fitness = 0.0
    mean_fitness_display = best_fitness
    gen_display = 0
    history: list[float] = [best_fitness]
    last_eval_sec = 0.0

    space: pymunk.Space | None = None
    bodies: BipedBodies | None = None
    replay_step = 0
    paused = False
    speed_idx = 0
    weights_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    genome_ref = None
    state_buf = np.empty(INPUT_DIM, dtype=np.float64)
    cam_pos: pymunk.Vec2d | None = None
    trail_positions: list[tuple[float, float]] = []

    result_q: queue.Queue = queue.Queue()
    cmd_q: queue.Queue = queue.Queue()
    evo_thread: threading.Thread | None = None
    auto_evolve = False
    show_info = False
    show_mode = False
    timeline_mode = False
    timeline_sims: list[tuple[int, float, PopSim]] = []
    show_title_card = True
    title_card_start = time.time()
    title_card_dur = 6.0

    # Announcement state
    announce_text = ""
    announce_sub = ""
    announce_start = 0.0
    announce_dur = 0.0

    clock = pygame.time.Clock()
    status_msg: str | None = None
    status_until = 0.0

    def announce(text: str, sub: str = "", duration: float = 2.5) -> None:
        nonlocal announce_text, announce_sub, announce_start, announce_dur
        announce_text = text
        announce_sub = sub
        announce_start = time.time()
        announce_dur = duration

    def set_status(msg: str) -> None:
        nonlocal status_msg, status_until
        status_msg = msg
        status_until = time.time() + STATUS_TTL_SEC

    def sync_weights() -> None:
        nonlocal weights_cache, genome_ref
        if genome_ref is not best_genome:
            try:
                weights_cache = unpack(best_genome)
                genome_ref = best_genome
            except Exception:
                weights_cache = None
                genome_ref = None
                set_status("bad genome (unpack failed)")

    def reset_replay() -> None:
        nonlocal space, bodies, replay_step, cam_pos
        try:
            space, bodies = build_for_view()
        except Exception:
            space, bodies = None, None
        replay_step = 0
        cam_pos = None
        trail_positions.clear()

    reset_replay()
    sync_weights()

    def snapshot_if_needed(gen: int, fit: float, genome: np.ndarray) -> None:
        # Save milestones for easy "progression" storytelling.
        milestones = {1, 2, 5, 10, 20, 40, 80, 120, 200}
        if gen in milestones or (len(best_snapshots) == 0):
            best_snapshots.append((gen, fit, genome.copy()))

    def apply_snapshot(index: int) -> None:
        nonlocal snapshot_idx, best_genome, best_fitness
        index = max(0, min(index, len(best_snapshots) - 1))
        g, f, genm = best_snapshots[index]
        snapshot_idx = index
        best_genome = genm
        best_fitness = f
        sync_weights()
        reset_replay()
        set_status(f"snapshot gen {g} (best {f:.2f})")

    def new_run(seed: int | None = None) -> None:
        nonlocal rng, best_genome, best_fitness, mean_fitness_display, gen_display, history, mean_history
        nonlocal pop, best_snapshots, snapshot_idx, run_seed, last_fits, pop_sims
        if seed is None:
            seed = int(time.time() * 1000) % 2**31
        run_seed = int(seed)
        rng = np.random.default_rng(run_seed)
        pop = initial_population(POPULATION_SIZE, rng)
        last_fits = None
        best_genome = random_genome(rng)
        try:
            best_fitness = eval_one(best_genome)
        except Exception:
            best_fitness = 0.0
        mean_fitness_display = best_fitness
        gen_display = 0
        history = [best_fitness]
        mean_history = [best_fitness]
        best_snapshots = []
        snapshot_idx = None
        snapshot_if_needed(0, best_fitness, best_genome)
        sync_weights()
        reset_replay()
        if show_population:
            pop_sims = _make_population_sims(pop, None)
        set_status(f"new run seed {run_seed}")

    snapshot_if_needed(0, best_fitness, best_genome)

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
                elif event.key == pygame.K_r:
                    reset_replay()
                elif event.key == pygame.K_LEFTBRACKET:
                    speed_idx = max(0, speed_idx - 1)
                elif event.key == pygame.K_RIGHTBRACKET:
                    speed_idx = min(len(REPLAY_SPEEDS) - 1, speed_idx + 1)
                elif event.key == pygame.K_h:
                    show_help = not show_help
                elif event.key == pygame.K_i:
                    show_info = not show_info
                    set_status(f"info panel {'ON' if show_info else 'OFF'}")
                elif event.key == pygame.K_t:
                    timeline_mode = not timeline_mode
                    if timeline_mode:
                        # Build timeline sims from snapshots
                        timeline_sims = []
                        # Take up to 6 milestones (first, last, and spread in between)
                        if best_snapshots:
                            indices = [0]
                            if len(best_snapshots) > 1:
                                if len(best_snapshots) <= 6:
                                    indices = list(range(len(best_snapshots)))
                                else:
                                    # Spread 4 in middle
                                    for m in range(1, 5):
                                        indices.append(int(m * (len(best_snapshots)-1) / 5))
                                    indices.append(len(best_snapshots)-1)
                            
                            for idx in sorted(list(set(indices))):
                                gen, fit, genome = best_snapshots[idx]
                                timeline_sims.append((gen, fit, PopSim(genome, fitness=fit)))
                        set_status("timeline mode ON")
                    else:
                        set_status("timeline mode OFF")
                elif event.key == pygame.K_d:
                    show_mode = not show_mode
                    if show_mode:
                        auto_evolve = True
                        show_info = True
                        announce("SHOW MODE ENABLED", "Live evolution with GA concepts", 4.0)
                        # The update loop will handle starting the thread if needed
                    else:
                        timeline_mode = False
                    set_status(f"show mode {'ON' if show_mode else 'OFF'}")
                elif event.key == pygame.K_n:
                    new_run()
                elif event.key == pygame.K_p:
                    show_population = not show_population
                    if show_population:
                        pop_sims = _make_population_sims(pop, last_fits)
                        set_status("population view ON")
                    else:
                        set_status("population view OFF")
                elif event.key == pygame.K_COMMA:
                    if best_snapshots:
                        apply_snapshot((snapshot_idx or 0) - 1)
                elif event.key == pygame.K_PERIOD:
                    if best_snapshots:
                        apply_snapshot((snapshot_idx or 0) + 1)
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    preset_key = chr(event.key)
                    set_status(f"preset: {PRESETS[preset_key]['name']}")
                elif event.key == pygame.K_s:
                    try:
                        np.save(SAVE_PATH, best_genome)
                        set_status(f"saved {SAVE_PATH.name}")
                    except Exception:
                        set_status("save failed")
                elif event.key == pygame.K_l:
                    if SAVE_PATH.is_file():
                        try:
                            loaded = np.load(SAVE_PATH)
                            loaded = np.asarray(loaded, dtype=np.float64).reshape(-1)
                            if loaded.shape != (GENOME_SIZE,):
                                raise ValueError("wrong genome size")
                            best_genome = loaded
                            best_fitness = eval_one(best_genome)
                            gen_display = max(gen_display, 1)
                            history.append(best_fitness)
                            if len(history) > 200:
                                history = history[-200:]
                            sync_weights()
                            reset_replay()
                            set_status(f"loaded {SAVE_PATH.name}")
                        except Exception:
                            set_status("load failed (bad file?)")
                elif event.key == pygame.K_e:
                    t0 = time.perf_counter()
                    try:
                        fits, bf, bg = evaluate_population(
                            pop,
                            int(time.time() * 1000) % 100000,
                            pool if pool_ok else None,
                        )
                        last_fits = fits
                        last_eval_sec = time.perf_counter() - t0
                        gen_display += 1
                        best_genome = bg
                        best_fitness = bf
                        mean_fitness_display = float(np.mean(fits))
                        history.append(best_fitness)
                        mean_history.append(mean_fitness_display)
                        if len(history) > 200:
                            history = history[-200:]
                            mean_history = mean_history[-200:]
                        snapshot_if_needed(gen_display, best_fitness, best_genome)

                        p = PRESETS[preset_key]
                        pop = next_generation(
                            pop,
                            fits,
                            rng,
                            mutation_sigma=p["sigma"],
                            mutation_gene_prob=p["gene_prob"],
                        )
                        if show_population:
                            pop_sims = _make_population_sims(pop, None)
                        sync_weights()
                        reset_replay()
                        if not pool_ok:
                            set_status("evolved (serial)")
                    except Exception:
                        last_eval_sec = time.perf_counter() - t0
                        set_status("evolve failed")
                elif event.key == pygame.K_a:
                    auto_evolve = not auto_evolve
                    if auto_evolve and (evo_thread is None or not evo_thread.is_alive()):
                        while not result_q.empty():
                            result_q.get_nowait()
                        while not cmd_q.empty():
                            try:
                                cmd_q.get_nowait()
                            except queue.Empty:
                                break
                        evo_thread = threading.Thread(
                            target=evolution_worker,
                            args=(
                                result_q,
                                cmd_q,
                                int(time.time() * 1000) % 2**31,
                                pool if pool_ok else None,
                                pop.copy(),
                                preset_key,
                            ),
                            daemon=True,
                        )
                        evo_thread.start()
                    elif not auto_evolve:
                        cmd_q.put("stop")
                
                # If show_mode is toggled on, we ensure thread is started
                if show_mode and auto_evolve and (evo_thread is None or not evo_thread.is_alive()):
                    # Re-trigger the start logic (could refactor, but for now duplicate is okay for simplicity)
                    evo_thread = threading.Thread(
                        target=evolution_worker,
                        args=(result_q, cmd_q, int(time.time() * 1000) % 2**31, pool if pool_ok else None, pop.copy(), preset_key),
                        daemon=True,
                    )
                    evo_thread.start()

        while not result_q.empty():
            try:
                msg = result_q.get_nowait()
            except queue.Empty:
                break
            best_genome = msg["best_genome"]
            best_fitness = msg["best_fitness"]
            mean_fitness_display = msg.get("mean_fitness", best_fitness)
            gen_display = msg["generation"]
            history = msg["history"]
            mean_history.append(mean_fitness_display)
            if len(mean_history) > 200:
                mean_history = mean_history[-200:]
            last_eval_sec = msg.get("eval_seconds", 0.0)
            if "pop" in msg:
                pop = np.asarray(msg["pop"], dtype=np.float64)
            last_fits = np.asarray(msg.get("fits"), dtype=np.float64) if msg.get("fits") is not None else last_fits
            err = msg.get("error")
            if err:
                set_status(err)
            
            # Show mode announcement & auto-timeline
            if show_mode:
                msg = f"GENERATION {gen_display} COMPLETE"
                sub = f"New Best Fitness: {best_fitness:.2f}"
                if gen_display > 0 and gen_display % 10 == 0:
                    timeline_mode = True
                    # Rebuild timeline sims (logic already below)
                    msg = "EVOLUTION MILESTONE"
                    sub = "Comparing progress across generations"
                    announce(msg, sub, 5.0)
                else:
                    announce(msg, sub)
            
            snapshot_if_needed(gen_display, best_fitness, best_genome)
            sync_weights()
            reset_replay()
            if show_population:
                pop_sims = _make_population_sims(pop, last_fits)
            
            # Update timeline sims if active
            if timeline_mode:
                # Refresh timeline sims to include latest snapshot if appropriate
                indices = [0]
                if len(best_snapshots) > 1:
                    if len(best_snapshots) <= 6:
                        indices = list(range(len(best_snapshots)))
                    else:
                        for m in range(1, 5):
                            indices.append(int(m * (len(best_snapshots)-1) / 5))
                        indices.append(len(best_snapshots)-1)
                timeline_sims = []
                for idx in sorted(list(set(indices))):
                    g, f, genome = best_snapshots[idx]
                    timeline_sims.append((g, f, PopSim(genome, fitness=f)))

        sync_weights()

        if timeline_mode:
            if not paused:
                for _, _, sim in timeline_sims:
                    sim.tick()
        elif show_population:
            if not paused and pop_sims:
                for sim in pop_sims:
                    sim.tick()
        else:
            if not paused and space and bodies and weights_cache:
                spd = REPLAY_SPEEDS[speed_idx]
                for _ in range(spd):
                    if replay_step < SIM_STEPS:
                        step_sim(space, bodies, weights_cache, replay_step, state_buf)
                        replay_step += 1
                        # Record trail dots
                        if replay_step % TRAIL_INTERVAL == 0:
                            trail_positions.append(
                                (float(bodies.torso.position.x), float(bodies.torso.position.y))
                            )
                            if len(trail_positions) > TRAIL_MAX:
                                trail_positions.pop(0)
                    else:
                        reset_replay()
                        break

        # ── RENDERING ─────────────────────────────────────────────
        draw_sky(screen, w, h)

        if timeline_mode and timeline_sims:
            # Grid layout for milestone comparison
            cols = 3
            rows = (len(timeline_sims) + cols - 1) // cols
            pad_x = 40
            pad_y = 120
            avail_w = w - 2 * pad_x
            avail_h = h - pad_y - 40
            lane_w = avail_w // cols
            lane_h = avail_h // rows
            scale = 0.45

            for i, (gen, fit, sim) in enumerate(timeline_sims):
                r, c = i // cols, i % cols
                ox = pad_x + c * lane_w + lane_w // 2
                oy = pad_y + r * lane_h + lane_h - 20
                cam = pymunk.Vec2d(sim.bodies.torso.position.x - 260.0, biped.GROUND_Y)
                draw_space_xform(screen, sim.space, cam, ox, oy, scale, lane_w, sim.bodies)
                
                # Label
                lbl = font.render(f"Gen {gen} | Fit: {fit:.1f}", True, _COL_TEXT)
                screen.blit(lbl, (ox - lbl.get_width() // 2, oy - lane_h + 30))
                # Border
                pygame.draw.rect(screen, (60, 70, 100), (ox - lane_w // 2 + 5, oy - lane_h + 20, lane_w - 10, lane_h - 10), 1, border_radius=4)

        elif show_population and pop_sims:
            # Grid for population view
            pad = 10
            top_y = 110
            bottom_y = h - 38
            avail_h = max(140, bottom_y - top_y)
            min_lane_w = 110
            lanes_per_row = max(6, min(len(pop_sims), max(1, (w - 2 * pad) // min_lane_w)))
            rows = max(1, (len(pop_sims) + lanes_per_row - 1) // lanes_per_row)
            lane_w = int((w - 2 * pad) / lanes_per_row)
            lane_h = int(avail_h / rows)
            scale = min(0.52, max(0.26, lane_w / 260.0))

            # Fitness bounds for color mapping
            fits = [s.fitness for s in pop_sims if s.fitness is not None]
            min_f = min(fits) if fits else 0
            max_f = max(fits) if fits else 100
            span_f = max(1.0, max_f - min_f)

            i_draw = 0
            for r in range(rows):
                origin_y = top_y + (r + 1) * lane_h - 10
                for c in range(lanes_per_row):
                    if i_draw >= len(pop_sims):
                        break
                    sim = pop_sims[i_draw]
                    origin_x = pad + c * lane_w + lane_w * 0.5
                    cam = pymunk.Vec2d(sim.bodies.torso.position.x - 260.0, biped.GROUND_Y)
                    
                    # Color based on fitness: poor (red) -> best (green)
                    t_col = _COL_TORSO
                    if sim.fitness is not None:
                        t = (sim.fitness - min_f) / span_f
                        # Smooth transition from (200, 80, 80) to (80, 200, 100)
                        t_col = (int(200 - 120 * t), int(80 + 120 * t), int(80 + 20 * t))

                    draw_space_xform(screen, sim.space, cam, origin_x, origin_y, scale, lane_w, sim.bodies, torso_color=t_col)
                    
                    if sim.fitness is not None:
                        txt_col = _COL_GOLD if i_draw < 3 else _COL_TEXT
                        txt = font_small.render(f"{sim.fitness:.0f}", True, txt_col)
                        screen.blit(txt, (int(origin_x - lane_w * 0.45), int(origin_y - lane_h + 8)))
                    
                    if i_draw < 3:
                        # Rank badge
                        bx, by = int(origin_x - lane_w * 0.40), int(origin_y - lane_h + 10)
                        labels = ["1", "2", "3"]
                        pygame.draw.circle(screen, _COL_GOLD, (bx, by), 7)
                        bt = font_small.render(labels[i_draw], True, (20, 20, 30))
                        screen.blit(bt, (bx - bt.get_width() // 2, by - bt.get_height() // 2))
                    i_draw += 1
                if i_draw >= len(pop_sims):
                    break
        else:
            if space and bodies:
                target_cam = bodies.torso.position - pymunk.Vec2d(w / 2, h * 0.55)
                if cam_pos is None:
                    cam_pos = target_cam
                else:
                    cam_pos = cam_pos + (target_cam - cam_pos) * CAM_LERP
                draw_trail(screen, trail_positions, cam_pos, h)
                draw_space(screen, space, cam_pos, h, bodies)
                draw_distance_marker(screen, bodies, cam_pos, h, font_small)
                draw_ground_ruler(screen, cam_pos, h, bodies.start_x, font_small)

        fps = clock.get_fps()

        # ── Styled HUD Panel ──────────────────────────────────────
        hud_h = 92
        hud_panel = pygame.Surface((w, hud_h), pygame.SRCALPHA)
        hud_panel.fill((15, 18, 32, 190))
        screen.blit(hud_panel, (0, 0))
        pygame.draw.line(screen, (60, 70, 100), (0, hud_h), (w, hud_h), 1)

        # Generation — large and prominent
        gen_surf = font_title.render(f"GENERATION {gen_display}", True, _COL_TEXT)
        screen.blit(gen_surf, (16, 8))

        # Fitness values — color coded
        best_surf = font.render(f"Best: {best_fitness:.1f}", True, _COL_CHART_BEST)
        mean_surf = font.render(f"Mean: {mean_fitness_display:.1f}", True, _COL_CHART_MEAN)
        screen.blit(best_surf, (16, 44))
        screen.blit(mean_surf, (16 + best_surf.get_width() + 20, 44))

        # Status line
        if timeline_mode:
            mode_str = f"Timeline View ({len(timeline_sims)} milestones)"
        elif show_population:
            mode_str = f"Population View ({len(pop_sims)}/{min(POPULATION_SIZE, POP_VIEW_N)})"
        else:
            mode_str = f"Replay {replay_step}/{SIM_STEPS}  x{REPLAY_SPEEDS[speed_idx]}"
        
        show_mode_tag = " [SHOW MODE]" if show_mode else ""
        state_str = "PAUSED" if paused else ("AUTO-EVOLVING" if auto_evolve else "Running")
        status_line = (
            f"{mode_str}  |  {state_str}{show_mode_tag}  |  Pop {POPULATION_SIZE}  "
            f"Genome {GENOME_SIZE}  |  Eval {last_eval_sec:.2f}s"
        )
        screen.blit(font_small.render(status_line, True, _COL_TEXT_DIM), (16, 68))

        preset_info = (
            f"Preset {preset_key}: {PRESETS[preset_key]['name']}  |  "
            f"Seed {run_seed}  |  {'Pool' if pool_ok else 'Serial'}"
        )
        pi_surf = font_small.render(preset_info, True, _COL_TEXT_DIM)
        screen.blit(pi_surf, (w - pi_surf.get_width() - 16, 68))

        # ── Educational Info Panel ─────────────────────────────────
        if show_info:
            ix, iy = 16, h - 130
            iw, ih = 420, 100
            info_panel = pygame.Surface((iw, ih), pygame.SRCALPHA)
            info_panel.fill((10, 12, 24, 210))
            screen.blit(info_panel, (ix, iy))
            pygame.draw.rect(screen, (70, 80, 120), (ix, iy, iw, ih), 1, border_radius=6)
            
            msg_idx = int(time.time() / MSG_CYCLE_SEC) % len(GA_MESSAGES)
            title, body, color = GA_MESSAGES[msg_idx]
            screen.blit(font.render(title, True, color), (ix + 12, iy + 10))
            
            words = body.split()
            lines = []; curr = ""
            for wrd in words:
                if font_small.size(curr + wrd)[0] < iw - 24:
                    curr += wrd + " "
                else:
                    lines.append(curr); curr = wrd + " "
            lines.append(curr)
            ty = iy + 36
            for l in lines:
                screen.blit(font_small.render(l, True, _COL_TEXT), (ix + 12, ty))
                ty += 20

        # ── Announcements (Fade Overlay) ──────────────────────────
        now = time.time()
        announce_elapsed = now - announce_start
        if announce_elapsed < announce_dur:
            alpha = 255; fade_time = 0.5
            if announce_elapsed < fade_time:
                alpha = int(255 * (announce_elapsed / fade_time))
            elif announce_elapsed > announce_dur - fade_time:
                alpha = int(255 * ((announce_dur - announce_elapsed) / fade_time))
            
            surf_big = font_announce.render(announce_text, True, (255, 255, 255))
            surf_sub = font_announce_sub.render(announce_sub, True, _COL_GOLD)
            surf_big.set_alpha(alpha); surf_sub.set_alpha(alpha)
            
            bx = w // 2 - surf_big.get_width() // 2
            by = h // 2 - 40
            screen.blit(surf_big, (bx, by))
            screen.blit(surf_sub, (w // 2 - surf_sub.get_width() // 2, by + 56))

        # ── Title Card Overlay ────────────────────────────────────
        title_elapsed = now - title_card_start
        if show_title_card and title_elapsed < title_card_dur:
            t_alpha = 255
            if title_elapsed > title_card_dur - 1.0:
                t_alpha = int(255 * (title_card_dur - title_elapsed))
            
            overlay = pygame.Surface((w, h), pygame.SRCALPHA)
            overlay.fill((10, 14, 28, t_alpha))
            screen.blit(overlay, (0, 0))
            
            title_surf = font_announce.render("GENETIC ALGORITHM", True, (255, 255, 255))
            sub_surf = font_announce_sub.render("Evolution of Bipedal Locomotion", True, _COL_GOLD)
            ctrl_surf = font_small.render("Press D for Seminar Show Mode  |  H for Help", True, _COL_TEXT_DIM)
            
            title_surf.set_alpha(t_alpha); sub_surf.set_alpha(t_alpha); ctrl_surf.set_alpha(t_alpha)
            
            screen.blit(title_surf, (w//2 - title_surf.get_width()//2, h//2 - 60))
            screen.blit(sub_surf, (w//2 - sub_surf.get_width()//2, h//2 + 5))
            screen.blit(ctrl_surf, (w//2 - ctrl_surf.get_width()//2, h - 60))
        elif show_title_card:
            show_title_card = False

        # ── Status bar (bottom) ────────────────────────────────────
        now = time.time()
        if status_msg and now < status_until:
            bar = pygame.Surface((w, 28), pygame.SRCALPHA)
            bar.fill((0, 0, 0, 160))
            screen.blit(bar, (0, h - 28))
            screen.blit(font_small.render(status_msg, True, (250, 240, 220)), (12, h - 24))

        # ── Improved Fitness Chart ─────────────────────────────────
        if len(history) >= 2:
            cw, ch = 300, 140
            cx = w - cw - 16
            cy = hud_h + 8
            # Background with border
            chart_rect = pygame.Rect(cx, cy, cw, ch)
            pygame.draw.rect(screen, (25, 30, 45), chart_rect, border_radius=8)
            pygame.draw.rect(screen, (60, 70, 100), chart_rect, 1, border_radius=8)

            pad_l, pad_r, pad_t, pad_b = 12, 12, 30, 16
            plot_x = cx + pad_l
            plot_y = cy + pad_t
            plot_w = cw - pad_l - pad_r
            plot_h = ch - pad_t - pad_b

            lo = min(history)
            hi = max(max(history), max(mean_history) if mean_history else max(history))
            span = max(hi - lo, 1e-6)

            # Grid lines (3 horizontal)
            for gi in range(4):
                gy = plot_y + int(gi * plot_h / 3)
                pygame.draw.line(screen, (40, 48, 65), (plot_x, gy), (plot_x + plot_w, gy), 1)
                val = hi - gi * span / 3
                lbl = font_small.render(f"{val:.0f}", True, (80, 90, 110))
                screen.blit(lbl, (plot_x - 2, gy - 6))

            # Best fitness line
            pts = []
            for i, v in enumerate(history):
                px = plot_x + int(i * plot_w / max(len(history) - 1, 1))
                py = plot_y + plot_h - int((v - lo) / span * plot_h)
                pts.append((px, py))
            if len(pts) >= 2:
                pygame.draw.lines(screen, _COL_CHART_BEST, False, pts, 2)

            # Mean fitness line
            if len(mean_history) >= 2:
                mpts = []
                for i, v in enumerate(mean_history[-len(history):]):
                    px = plot_x + int(i * plot_w / max(len(history) - 1, 1))
                    py = plot_y + plot_h - int((v - lo) / span * plot_h)
                    mpts.append((px, py))
                if len(mpts) >= 2:
                    pygame.draw.lines(screen, _COL_CHART_MEAN, False, mpts, 2)

            # Legend
            pygame.draw.line(screen, _COL_CHART_BEST, (cx + 12, cy + 10), (cx + 30, cy + 10), 2)
            screen.blit(font_small.render("Best", True, _COL_CHART_BEST), (cx + 34, cy + 4))
            pygame.draw.line(screen, _COL_CHART_MEAN, (cx + 80, cy + 10), (cx + 98, cy + 10), 2)
            screen.blit(font_small.render("Mean", True, _COL_CHART_MEAN), (cx + 102, cy + 4))

        if show_help:
            help_lines = [
                "SPACE pause | E evolve | A auto | N new run | H help",
                "P population view | [ ] replay speed | 1/2/3 mutation preset",
                ", . snapshots (milestones) | S save | L load | ESC quit",
            ]
            box_w, box_h = 560, 86
            x, y = 12, h - box_h - 36
            panel = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
            panel.fill((0, 0, 0, 165))
            screen.blit(panel, (x, y))
            ty = y + 10
            for hl in help_lines:
                screen.blit(font_small.render(hl, True, (235, 235, 240)), (x + 12, ty))
                ty += 22

        pygame.display.flip()
        clock.tick(60)

    if evo_thread and evo_thread.is_alive():
        cmd_q.put("stop")
        evo_thread.join(timeout=2.0)
    if pool is not None:
        try:
            pool.shutdown(wait=True)
        except Exception:
            pass
    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
