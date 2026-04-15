"""2D side-view biped in Pymunk: torso + two legs (thigh + calf each), four actuated hinges."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pymunk
from pymunk import Vec2d

from brain import INPUT_DIM, forward_packed, unpack
from config import (
    EARLY_EXIT_FALL_STREAK,
    FITNESS_HEAD_HEIGHT_WEIGHT,
    FITNESS_UPRIGHT_WEIGHT,
    FITNESS_VELOCITY_WEIGHT,
    PHASE_SPEED,
    SIM_STEPS,
    SPACE_ITERATIONS,
)

# Simulation units: ~pixels, gravity downward
GRAVITY_Y = -900.0
DT = 1.0 / 60.0

MAX_MOTOR_RATE = 14.0  # rad/s
MOTOR_MAX_FORCE = 8.0e6

# Geometry
TORSO_HW, TORSO_HH = 22.0, 44.0  # half-width, half-height
THIGH_HW, THIGH_HH = 7.0, 22.5
CALF_HW, CALF_HH = 6.0, 20.0
HIP_SPREAD = 16.0  # horizontal offset from torso center to each hip
GROUND_Y = 80.0
GROUND_LEN = 2000.0

_HEAD_CLEAR = GROUND_Y + 42.0


def _box_moment(mass: float, hw: float, hh: float) -> float:
    return pymunk.moment_for_box(mass, (hw * 2, hh * 2))


@dataclass
class BipedBodies:
    torso: pymunk.Body
    thigh_l: pymunk.Body
    calf_l: pymunk.Body
    thigh_r: pymunk.Body
    calf_r: pymunk.Body
    motors: list[pymunk.SimpleMotor]
    start_x: float


def _add_leg(
    space: pymunk.Space,
    torso: pymunk.Body,
    hip_world: Vec2d,
) -> tuple[pymunk.Body, pymunk.Body, pymunk.SimpleMotor, pymunk.SimpleMotor]:
    """Returns thigh, calf, hip motor, knee motor."""
    thigh_mass, calf_mass = 12.0, 8.0
    t_m = _box_moment(thigh_mass, THIGH_HW, THIGH_HH)
    c_m = _box_moment(calf_mass, CALF_HW, CALF_HH)

    thigh = pymunk.Body(thigh_mass, t_m)
    calf = pymunk.Body(calf_mass, c_m)

    # Vertical rest pose: thigh top at hip, calf top at knee
    thigh.position = hip_world + Vec2d(0, -THIGH_HH)
    knee_world = hip_world + Vec2d(0, -2 * THIGH_HH)
    calf.position = knee_world + Vec2d(0, -CALF_HH)

    thigh_shape = pymunk.Poly.create_box(thigh, (THIGH_HW * 2, THIGH_HH * 2))
    calf_shape = pymunk.Poly.create_box(calf, (CALF_HW * 2, CALF_HH * 2))
    thigh_shape.friction = 0.9
    calf_shape.friction = 1.1
    thigh_shape.filter = pymunk.ShapeFilter(group=1)
    calf_shape.filter = pymunk.ShapeFilter(group=1)

    space.add(thigh, thigh_shape, calf, calf_shape)

    # Hip pivot
    hip_p = pymunk.PivotJoint(torso, thigh, hip_world)
    hip_lim = pymunk.RotaryLimitJoint(torso, thigh, -math.pi * 0.95, math.pi * 0.95)
    hip_motor = pymunk.SimpleMotor(torso, thigh, 0.0)
    hip_motor.max_force = MOTOR_MAX_FORCE

    # Knee pivot
    knee_p = pymunk.PivotJoint(thigh, calf, knee_world)
    knee_lim = pymunk.RotaryLimitJoint(thigh, calf, -math.pi * 0.95, 0.2)
    knee_motor = pymunk.SimpleMotor(thigh, calf, 0.0)
    knee_motor.max_force = MOTOR_MAX_FORCE

    space.add(hip_p, hip_lim, hip_motor, knee_p, knee_lim, knee_motor)
    return thigh, calf, hip_motor, knee_motor


def build_space(start_x: float, start_y: float) -> tuple[pymunk.Space, BipedBodies]:
    space = pymunk.Space()
    space.gravity = (0.0, GRAVITY_Y)
    space.iterations = SPACE_ITERATIONS
    space.damping = 0.999

    static = space.static_body
    ground = pymunk.Segment(static, (-100.0, GROUND_Y), (GROUND_LEN, GROUND_Y), 4.0)
    ground.friction = 1.4
    ground.elasticity = 0.0
    space.add(ground)

    torso_mass = 42.0
    tm = _box_moment(torso_mass, TORSO_HW, TORSO_HH)
    torso = pymunk.Body(torso_mass, tm)
    torso.position = Vec2d(start_x, start_y)
    torso_shape = pymunk.Poly.create_box(torso, (TORSO_HW * 2, TORSO_HH * 2))
    torso_shape.friction = 0.6
    space.add(torso, torso_shape)

    hip_l = Vec2d(start_x - HIP_SPREAD, start_y - TORSO_HH)
    hip_r = Vec2d(start_x + HIP_SPREAD, start_y - TORSO_HH)

    thigh_l, calf_l, m_lh, m_lk = _add_leg(space, torso, hip_l)
    thigh_r, calf_r, m_rh, m_rk = _add_leg(space, torso, hip_r)

    motors = [m_lh, m_lk, m_rh, m_rk]

    bodies = BipedBodies(
        torso=torso,
        thigh_l=thigh_l,
        calf_l=calf_l,
        thigh_r=thigh_r,
        calf_r=calf_r,
        motors=motors,
        start_x=start_x,
    )
    return space, bodies


def get_state_into(b: BipedBodies, phase: float, out: np.ndarray) -> None:
    t = b.torso
    out[0] = b.thigh_l.angle - t.angle
    out[1] = b.calf_l.angle - b.thigh_l.angle
    out[2] = b.thigh_r.angle - t.angle
    out[3] = b.calf_r.angle - b.thigh_r.angle
    out[4] = b.thigh_l.angular_velocity - t.angular_velocity
    out[5] = b.calf_l.angular_velocity - b.thigh_l.angular_velocity
    out[6] = b.thigh_r.angular_velocity - t.angular_velocity
    out[7] = b.calf_r.angular_velocity - b.thigh_r.angular_velocity
    out[8] = t.angle
    out[9] = t.angular_velocity
    sp = math.sin(phase)
    cp = math.cos(phase)
    out[10] = sp
    out[11] = cp


def get_state(b: BipedBodies, phase: float) -> np.ndarray:
    out = np.empty(INPUT_DIM, dtype=np.float64)
    get_state_into(b, phase, out)
    return out


def run_episode(genome: np.ndarray, steps: int = SIM_STEPS, seed: int | None = None) -> float:
    """Headless rollout; returns fitness (higher is better)."""
    rng = np.random.default_rng(seed)
    start_x = 260.0 + float(rng.uniform(-5, 5))
    start_y = 260.0

    space, bodies = build_space(start_x, start_y)
    x0 = bodies.torso.position.x

    w1, b1, w2, b2 = unpack(genome)
    state_buf = np.empty(INPUT_DIM, dtype=np.float64)

    phase_scale = PHASE_SPEED * math.pi
    integrated = 0.0
    fall_streak = 0
    early = EARLY_EXIT_FALL_STREAK > 0

    n_steps = steps
    for i in range(steps):
        phase = phase_scale * i * DT
        get_state_into(bodies, phase, state_buf)
        motor_cmds = forward_packed(w1, b1, w2, b2, state_buf)
        for m, cmd in zip(bodies.motors, motor_cmds):
            m.rate = float(cmd) * MAX_MOTOR_RATE

        space.step(DT)

        torso = bodies.torso
        vx = float(torso.velocity.x)
        integrated += FITNESS_VELOCITY_WEIGHT * max(0.0, vx) * DT
        ang = float(torso.angle)
        upright = max(0.0, 1.0 - abs(ang) / 1.45)
        integrated += FITNESS_UPRIGHT_WEIGHT * upright * DT
        hy = float(torso.position.y)
        height_term = max(0.0, min(1.0, (hy - GROUND_Y) / 220.0))
        integrated += FITNESS_HEAD_HEIGHT_WEIGHT * height_term * DT

        if early:
            if hy < _HEAD_CLEAR or abs(ang) > 1.52:
                fall_streak += 1
            else:
                fall_streak = 0
            if fall_streak > EARLY_EXIT_FALL_STREAK:
                n_steps = i + 1
                break

    torso = bodies.torso
    dx = float(torso.position.x - x0)
    upright = abs(torso.angle) < 1.35
    high_enough = float(torso.position.y) > GROUND_Y + 40.0
    posture_mult = 1.0 if (upright and high_enough) else 0.38

    terminal = max(0.0, dx) * posture_mult
    posture_bonus = 0.18 * max(0.0, 1.0 - abs(float(torso.angle)) / 1.5)

    # Normalize integrated term scale roughly to terminal
    integrated_scaled = integrated * 0.85
    fitness = integrated_scaled + terminal + posture_bonus

    # Slight penalty if episode ended very early (collapsed immediately)
    if n_steps < steps * 0.15:
        fitness *= 0.65

    return float(fitness)


def build_for_view(start_x: float = 260.0, start_y: float = 260.0) -> tuple[pymunk.Space, BipedBodies]:
    """Fresh sim for pygame visualization."""
    return build_space(start_x, start_y)
