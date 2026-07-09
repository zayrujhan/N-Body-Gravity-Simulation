#!/usr/bin/env python3
"""
N-Body Gravitational Simulation with optional black-hole interaction.

Run:
    python nbody_sim.py                          # 50 random bodies, 2D
    python nbody_sim.py --bodies 100 --steps 3000
    python nbody_sim.py --preset solar --black-hole
    python nbody_sim.py --seed 42 --dt 0.01

CLI flags:
    --bodies N        Number of bodies (default: 50)
    --steps N         Integration steps (default: 2000)
    --dt FLOAT        Timestep (default: 0.02)
    --G FLOAT         Gravitational constant (default: 1.0)
    --softening FLOAT Force softening epsilon (default: 0.1)
    --seed INT        Random seed for reproducibility (default: None)
    --preset {random,solar}  Initial condition preset (default: random)
    --black-hole      Add a supermassive black hole at the origin
    --trail-length K  Number of trail points per body (default: 40)
    --interval MS     Animation frame interval in ms (default: 25)
    --no-rescale      Use fixed axis limits instead of dynamic rescaling
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.animation import FuncAnimation


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    """Top-level simulation parameters."""

    n_bodies: int = 50
    G: float = 1.0
    dt: float = 0.02
    softening: float = 0.1
    steps: int = 2000
    dims: int = 2  # 2D default; set to 3 to extend to 3D

    # Mass sampling for random initialization
    mass_min: float = 0.5
    mass_max: float = 5.0

    # Spatial extent for random bodies
    pos_range: float = 10.0
    vel_range: float = 1.0

    # Black hole parameters (scaled for visual effect, not real physics)
    black_hole_mass: float = 500.0
    speed_of_light: float = 50.0  # fictitious c so r_s is visible at sim scale

    # Visualization
    trail_length: int = 40
    animation_interval_ms: int = 25
    dynamic_rescale: bool = True
    axis_padding: float = 2.0


# ---------------------------------------------------------------------------
# Body state (vectorized NumPy arrays — no per-particle Python objects)
# ---------------------------------------------------------------------------

@dataclass
class BodyState:
    """
    Vectorized N-body state.

    All per-body properties are stored as NumPy arrays for performance.
    """

    positions: np.ndarray   # (N, D)
    velocities: np.ndarray  # (N, D)
    masses: np.ndarray      # (N,)
    is_black_hole: np.ndarray  # (N,) bool

    consumed_count: int = 0
    sim_time: float = 0.0

    @property
    def n(self) -> int:
        return len(self.masses)

    @property
    def dims(self) -> int:
        return self.positions.shape[1]

    def copy(self) -> "BodyState":
        return BodyState(
            positions=self.positions.copy(),
            velocities=self.velocities.copy(),
            masses=self.masses.copy(),
            is_black_hole=self.is_black_hole.copy(),
            consumed_count=self.consumed_count,
            sim_time=self.sim_time,
        )


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------

def compute_accelerations(
    positions: np.ndarray,
    masses: np.ndarray,
    G: float,
    softening: float,
) -> np.ndarray:
    """
    Vectorized pairwise Newtonian gravity with softening.

    For each pair (i, j), the force on i from j is:
        F_ij = G * m_i * m_j / r_soft^3 * r_vec_ij
    where r_vec_ij = pos_j - pos_i (vector from i toward j) and
    r_soft = sqrt(|r_vec_ij|^2 + epsilon^2).

    Acceleration on i: a_i = (1/m_i) * sum_{j!=i} F_ij
                      = G * sum_{j!=i} m_j * r_vec_ij / r_soft^3

    Implemented via broadcasting over all (i, j) pairs — O(N^2) but no
    Python-level nested loops.
    """
    # r_ij[i, j, :] = position_j - position_i  (vector from i to j)
    r_ij = positions[None, :, :] - positions[:, None, :]
    r_sq = np.sum(r_ij ** 2, axis=-1) + softening ** 2

    # 1 / r_soft^3; zero self-interaction on the diagonal
    inv_r3 = 1.0 / (r_sq ** 1.5)
    np.fill_diagonal(inv_r3, 0.0)

    # Sum contributions from all j for each i
    accel = G * np.sum(masses[None, :, None] * r_ij * inv_r3[:, :, None], axis=1)
    return accel


def velocity_verlet_step(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    G: float,
    softening: float,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Velocity Verlet (leapfrog) integration step.

    1. a(t)     = compute_accelerations(pos, ...)
    2. pos(t+dt)= pos + vel*dt + 0.5*a(t)*dt^2
    3. a(t+dt)  = compute_accelerations(pos_new, ...)
    4. vel(t+dt)= vel + 0.5*(a(t) + a(t+dt))*dt

    Symplectic integrator — much better energy conservation than Euler.
    """
    accel = compute_accelerations(positions, masses, G, softening)
    new_positions = positions + velocities * dt + 0.5 * accel * dt ** 2
    accel_new = compute_accelerations(new_positions, masses, G, softening)
    new_velocities = velocities + 0.5 * (accel + accel_new) * dt
    return new_positions, new_velocities


def total_energy(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    G: float,
    softening: float,
) -> float:
    """Kinetic + gravitational potential energy (softened) for sanity checks."""
    # Kinetic: 0.5 * m * v^2
    speeds_sq = np.sum(velocities ** 2, axis=1)
    kinetic = 0.5 * np.sum(masses * speeds_sq)

    # Potential: -G * sum_{i<j} m_i * m_j / r_soft_ij
    r_ij = positions[None, :, :] - positions[:, None, :]
    r_soft = np.sqrt(np.sum(r_ij ** 2, axis=-1) + softening ** 2)
    np.fill_diagonal(r_soft, np.inf)

    # Upper triangle only to avoid double counting
    potential_pairs = -G * masses[:, None] * masses[None, :]
    potential_pairs /= r_soft
    potential = np.sum(np.triu(potential_pairs, k=1))

    return kinetic + potential


def schwarzschild_radius(mass: float, G: float, c: float) -> float:
    """
    Schwarzschild radius (visual/gameplay scale, not full GR):
        r_s = 2 * G * M / c^2
    """
    return 2.0 * G * mass / (c ** 2)


def handle_black_hole_consumption(
    state: BodyState,
    config: SimConfig,
) -> BodyState:
    """
    Remove bodies that cross the black hole event horizon.

    When distance < r_s, the body is consumed: removed from arrays and its
    mass is accreted onto the black hole. Returns updated state.
    """
    bh_indices = np.where(state.is_black_hole)[0]
    if len(bh_indices) == 0:
        return state

    # Support at most one primary black hole for consumption logic
    bh_idx = bh_indices[0]
    bh_pos = state.positions[bh_idx]
    bh_mass = state.masses[bh_idx]
    r_s = schwarzschild_radius(bh_mass, config.G, config.speed_of_light)

    # Distances from all non-BH bodies to the black hole center
    non_bh_mask = ~state.is_black_hole
    if not np.any(non_bh_mask):
        return state

    deltas = state.positions[non_bh_mask] - bh_pos
    distances = np.sqrt(np.sum(deltas ** 2, axis=1))

    consumed_local = distances < r_s
    if not np.any(consumed_local):
        return state

    # Map local indices back to global indices
    non_bh_indices = np.where(non_bh_mask)[0]
    consumed_global = non_bh_indices[consumed_local]
    accreted_mass = np.sum(state.masses[consumed_global])

    # Build keep mask
    keep = np.ones(state.n, dtype=bool)
    keep[consumed_global] = False

    new_state = BodyState(
        positions=state.positions[keep],
        velocities=state.velocities[keep],
        masses=state.masses[keep],
        is_black_hole=state.is_black_hole[keep],
        consumed_count=state.consumed_count + len(consumed_global),
        sim_time=state.sim_time,
    )

    # Accrete mass onto black hole (re-find BH index after filtering)
    new_bh_idx = np.where(new_state.is_black_hole)[0][0]
    new_state.masses[new_bh_idx] += accreted_mass

    return new_state


# ---------------------------------------------------------------------------
# Initialization presets
# ---------------------------------------------------------------------------

def init_random_bodies(config: SimConfig, rng: np.random.Generator) -> BodyState:
    """Random positions, velocities, and masses within configured ranges."""
    n = config.n_bodies
    d = config.dims

    positions = rng.uniform(-config.pos_range, config.pos_range, size=(n, d))
    velocities = rng.uniform(-config.vel_range, config.vel_range, size=(n, d))
    masses = rng.uniform(config.mass_min, config.mass_max, size=n)
    is_black_hole = np.zeros(n, dtype=bool)

    return BodyState(positions, velocities, masses, is_black_hole)


def init_solar_system(config: SimConfig, rng: np.random.Generator) -> BodyState:
    """
    Solar-system-like preset: one heavy central body and lighter orbiting bodies.

    Orbital speed for a circular orbit at radius r:
        v = sqrt(G * M_central / r)  (tangential, perpendicular to radial)
    """
    n = config.n_bodies
    d = config.dims
    if n < 2:
        raise ValueError("Solar preset requires at least 2 bodies.")

    central_mass = config.mass_max * 20.0
    positions = np.zeros((n, d))
    velocities = np.zeros((n, d))
    masses = np.zeros(n)
    is_black_hole = np.zeros(n, dtype=bool)

    # Central star at origin
    positions[0] = 0.0
    velocities[0] = 0.0
    masses[0] = central_mass

    # Orbiting planets on circles in the xy-plane (2D) or xy-plane of 3D
    for i in range(1, n):
        radius = rng.uniform(3.0, config.pos_range * 0.8)
        angle = rng.uniform(0, 2 * np.pi)
        positions[i, 0] = radius * np.cos(angle)
        positions[i, 1] = radius * np.sin(angle)
        if d == 3:
            positions[i, 2] = rng.uniform(-0.5, 0.5)

        v_orb = np.sqrt(config.G * central_mass / radius)
        # Tangential velocity: perpendicular to radial in 2D
        velocities[i, 0] = -v_orb * np.sin(angle)
        velocities[i, 1] = v_orb * np.cos(angle)
        if d == 3:
            velocities[i, 2] = rng.uniform(-0.1, 0.1)

        masses[i] = rng.uniform(config.mass_min, config.mass_max * 0.5)

    return BodyState(positions, velocities, masses, is_black_hole)


def add_black_hole(state: BodyState, config: SimConfig) -> BodyState:
    """Insert a supermassive black hole at the origin (or replace central body)."""
    d = state.dims
    bh_pos = np.zeros(d)
    bh_vel = np.zeros(d)

    # Prepend black hole as first body
    positions = np.vstack([bh_pos, state.positions])
    velocities = np.vstack([bh_vel, state.velocities])
    masses = np.concatenate([[config.black_hole_mass], state.masses])
    is_black_hole = np.concatenate([[True], state.is_black_hole])

    return BodyState(positions, velocities, masses, is_black_hole)


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def apply_lensing_warp(
    points: np.ndarray,
    bh_pos: np.ndarray,
    lens_radius: float,
    strength: float = 0.6,
) -> np.ndarray:
    """
    Approximate gravitational lensing visual effect on trail points.

    Points within lens_radius of the black hole are displaced tangentially
    and radially to suggest light bending — not physically exact GR.
    """
    warped = points.copy()
    if len(warped) == 0:
        return warped

    delta = warped - bh_pos
    dist = np.sqrt(np.sum(delta ** 2, axis=1))
    mask = (dist > 1e-6) & (dist < lens_radius)

    if not np.any(mask):
        return warped

    d = delta[mask]
    r = dist[mask][:, None]
    # Tangential component (perpendicular to radial in 2D)
    if warped.shape[1] >= 2:
        tangent = np.column_stack([-d[:, 1], d[:, 0]])
        if warped.shape[1] == 3:
            tangent = np.column_stack([tangent, np.zeros(len(tangent))])
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9

        falloff = 1.0 - r[:, 0] / lens_radius
        warp_amount = strength * falloff ** 2
        warped[mask] += tangent * warp_amount[:, None] * (r * 0.15)

    return warped


def mass_to_marker_size(masses: np.ndarray, is_black_hole: np.ndarray) -> np.ndarray:
    """Scatter marker sizes on a log scale, with black holes larger."""
    sizes = 20.0 + 80.0 * np.log1p(masses)
    sizes[is_black_hole] *= 3.0
    return sizes


# ---------------------------------------------------------------------------
# Animation
# ---------------------------------------------------------------------------

class NBodyAnimator:
    """Manages matplotlib FuncAnimation for the N-body simulation."""

    def __init__(
        self,
        state: BodyState,
        config: SimConfig,
        steps_per_frame: int = 1,
    ):
        self.config = config
        self.steps_per_frame = steps_per_frame
        self.state = state.copy()
        self.trails: list[list[np.ndarray]] = [
            [] for _ in range(self.state.n)
        ]

        plt.style.use("dark_background")
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.fig.patch.set_facecolor("#0a0a12")
        self.ax.set_facecolor("#0a0a12")

        self.scatter = None
        self.trail_lines: list = []
        self.bh_glow = None
        self.bh_core = None
        self.accretion_patches: list = []
        self.horizon_circle = None
        self.stats_text = self.ax.text(
            0.02, 0.98, "", transform=self.ax.transAxes,
            va="top", ha="left", fontsize=10, family="monospace",
            color="#cccccc",
        )

        self._setup_artists()
        self.energy0 = total_energy(
            self.state.positions,
            self.state.velocities,
            self.state.masses,
            config.G,
            config.softening,
        )

    def _bh_index(self) -> Optional[int]:
        idx = np.where(self.state.is_black_hole)[0]
        return int(idx[0]) if len(idx) > 0 else None

    def _setup_artists(self):
        """Create or recreate scatter, trail, and black-hole artists."""
        self.ax.clear()
        self.ax.set_facecolor("#0a0a12")
        self.trail_lines = []
        self.accretion_patches = []

        speeds = np.sqrt(np.sum(self.state.velocities ** 2, axis=1))
        colors = speeds.copy()
        colors[self.state.is_black_hole] = -1.0  # distinct color for BH

        sizes = mass_to_marker_size(self.state.masses, self.state.is_black_hole)

        # Non-black-hole bodies
        non_bh = ~self.state.is_black_hole
        if np.any(non_bh):
            self.scatter = self.ax.scatter(
                self.state.positions[non_bh, 0],
                self.state.positions[non_bh, 1],
                s=sizes[non_bh],
                c=colors[non_bh],
                cmap="plasma",
                vmin=0,
                edgecolors="white",
                linewidths=0.3,
                alpha=0.9,
                zorder=5,
            )

        # Trail lines for non-BH bodies
        for i in range(self.state.n):
            if self.state.is_black_hole[i]:
                continue
            line, = self.ax.plot([], [], color="#6688cc", linewidth=0.8, alpha=0.4, zorder=3)
            self.trail_lines.append((i, line))

        # Black hole rendering
        bh_idx = self._bh_index()
        if bh_idx is not None:
            bh_pos = self.state.positions[bh_idx]
            bh_mass = self.state.masses[bh_idx]
            r_s = schwarzschild_radius(bh_mass, self.config.G, self.config.speed_of_light)

            # Accretion disk: concentric fading rings
            for frac, alpha in [(3.5, 0.08), (2.8, 0.12), (2.2, 0.18), (1.6, 0.25)]:
                ring = mpatches.Circle(
                    (bh_pos[0], bh_pos[1]),
                    r_s * frac,
                    fill=False,
                    edgecolor="#ff6600",
                    linewidth=1.5,
                    alpha=alpha,
                    zorder=2,
                )
                self.ax.add_patch(ring)
                self.accretion_patches.append(ring)

            # Event horizon
            self.horizon_circle = mpatches.Circle(
                (bh_pos[0], bh_pos[1]),
                r_s,
                fill=True,
                facecolor="#000000",
                edgecolor="#ff4400",
                linewidth=1.0,
                alpha=0.95,
                zorder=6,
            )
            self.ax.add_patch(self.horizon_circle)

            # Glow halo
            glow = mpatches.Circle(
                (bh_pos[0], bh_pos[1]),
                r_s * 1.8,
                fill=True,
                facecolor="#ff3300",
                alpha=0.15,
                zorder=4,
            )
            self.ax.add_patch(glow)
            self.bh_glow = glow

        self.stats_text = self.ax.text(
            0.02, 0.98, "", transform=self.ax.transAxes,
            va="top", ha="left", fontsize=10, family="monospace",
            color="#cccccc",
        )
        self.ax.set_aspect("equal", adjustable="datalim")
        self.ax.set_xlabel("x", color="#888888")
        self.ax.set_ylabel("y", color="#888888")
        self.ax.tick_params(colors="#666666")

    def _update_trails(self):
        """Append current positions to per-body trail buffers."""
        # Resize trail storage if bodies were consumed
        while len(self.trails) < self.state.n:
            self.trails.append([])
        while len(self.trails) > self.state.n:
            self.trails.pop()

        for i in range(self.state.n):
            if self.state.is_black_hole[i]:
                continue
            self.trails[i].append(self.state.positions[i].copy())
            if len(self.trails[i]) > self.config.trail_length:
                self.trails[i].pop(0)

    def _refresh_scatter(self):
        non_bh = ~self.state.is_black_hole
        if self.scatter is not None:
            self.scatter.remove()
            self.scatter = None

        if np.any(non_bh):
            speeds = np.sqrt(np.sum(self.state.velocities ** 2, axis=1))
            sizes = mass_to_marker_size(self.state.masses, self.state.is_black_hole)
            self.scatter = self.ax.scatter(
                self.state.positions[non_bh, 0],
                self.state.positions[non_bh, 1],
                s=sizes[non_bh],
                c=speeds[non_bh],
                cmap="plasma",
                vmin=0,
                edgecolors="white",
                linewidths=0.3,
                alpha=0.9,
                zorder=5,
            )

    def _refresh_bh_artists(self):
        """Update black hole position and horizon size after accretion."""
        bh_idx = self._bh_index()
        if bh_idx is None:
            return

        bh_pos = self.state.positions[bh_idx]
        bh_mass = self.state.masses[bh_idx]
        r_s = schwarzschild_radius(bh_mass, self.config.G, self.config.speed_of_light)

        if self.horizon_circle is not None:
            self.horizon_circle.center = (bh_pos[0], bh_pos[1])
            self.horizon_circle.set_radius(r_s)

        if self.bh_glow is not None:
            self.bh_glow.center = (bh_pos[0], bh_pos[1])
            self.bh_glow.set_radius(r_s * 1.8)

        for i, patch in enumerate(self.accretion_patches):
            fracs = [3.5, 2.8, 2.2, 1.6]
            if i < len(fracs):
                patch.center = (bh_pos[0], bh_pos[1])
                patch.set_radius(r_s * fracs[i])

    def init_animation(self):
        """FuncAnimation init callback."""
        self._update_trails()
        self._draw_trails()
        self._refresh_scatter()
        self._refresh_bh_artists()
        self._update_stats()
        self._update_axes()
        artists = self._collect_artists()
        return artists

    def update(self, frame: int):
        """FuncAnimation frame callback — integrate physics and redraw."""
        prev_n = self.state.n

        for _ in range(self.steps_per_frame):
            self.state.positions, self.state.velocities = velocity_verlet_step(
                self.state.positions,
                self.state.velocities,
                self.state.masses,
                self.config.G,
                self.config.softening,
                self.config.dt,
            )
            self.state.sim_time += self.config.dt
            self.state = handle_black_hole_consumption(self.state, self.config)

        # Rebuild artists if bodies were consumed (array sizes changed)
        if self.state.n != prev_n:
            self._setup_artists()

        self._update_trails()
        self._draw_trails()
        self._refresh_scatter()
        self._refresh_bh_artists()
        self._update_stats()
        self._update_axes()

        return self._collect_artists()

    def _draw_trails(self):
        """Render fading trails with optional lensing warp near black hole."""
        bh_idx = self._bh_index()
        bh_pos = None
        lens_radius = 0.0
        if bh_idx is not None:
            bh_pos = self.state.positions[bh_idx]
            r_s = schwarzschild_radius(
                self.state.masses[bh_idx],
                self.config.G,
                self.config.speed_of_light,
            )
            lens_radius = r_s * 8.0

        for i, line in self.trail_lines:
            if i >= len(self.trails) or len(self.trails[i]) < 2:
                line.set_data([], [])
                continue

            pts = np.array(self.trails[i])
            if bh_pos is not None and lens_radius > 0:
                pts = apply_lensing_warp(pts, bh_pos, lens_radius)

            # Fade alpha along trail via color alpha isn't easy in one line;
            # use mean alpha on the whole line, modulated by trail age
            alpha = 0.15 + 0.55 * (len(self.trails[i]) / self.config.trail_length)
            line.set_alpha(alpha)
            line.set_data(pts[:, 0], pts[:, 1])

    def _update_stats(self):
        energy = total_energy(
            self.state.positions,
            self.state.velocities,
            self.state.masses,
            self.config.G,
            self.config.softening,
        )
        drift = (energy - self.energy0) / abs(self.energy0) * 100 if self.energy0 != 0 else 0.0

        self.stats_text.set_text(
            f"Bodies: {self.state.n}\n"
            f"Consumed: {self.state.consumed_count}\n"
            f"Time: {self.state.sim_time:.2f}\n"
            f"Energy: {energy:.4f}\n"
            f"Energy drift: {drift:+.3f}%"
        )

    def _update_axes(self):
        if self.config.dynamic_rescale and self.state.n > 0:
            pos = self.state.positions
            margin = self.config.axis_padding
            self.ax.set_xlim(pos[:, 0].min() - margin, pos[:, 0].max() + margin)
            self.ax.set_ylim(pos[:, 1].min() - margin, pos[:, 1].max() + margin)
        else:
            lim = self.config.pos_range + self.config.axis_padding
            self.ax.set_xlim(-lim, lim)
            self.ax.set_ylim(-lim, lim)

    def _collect_artists(self) -> list:
        artists = [self.stats_text]
        if self.scatter is not None:
            artists.append(self.scatter)
        artists.extend(line for _, line in self.trail_lines)
        if self.horizon_circle is not None:
            artists.append(self.horizon_circle)
        if self.bh_glow is not None:
            artists.append(self.bh_glow)
        artists.extend(self.accretion_patches)
        return artists

    def run(self) -> FuncAnimation:
        """Start the animation."""
        anim = FuncAnimation(
            self.fig,
            self.update,
            init_func=self.init_animation,
            frames=self.config.steps,
            interval=self.config.animation_interval_ms,
            blit=False,  # blit=False for complex dynamic artist sets
            repeat=False,
        )
        plt.title("N-Body Gravitational Simulation", color="#dddddd", fontsize=14)
        plt.tight_layout()
        plt.show()
        return anim


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Newtonian N-body simulation with optional black hole.",
    )
    parser.add_argument("--bodies", type=int, default=50, help="Number of bodies")
    parser.add_argument("--steps", type=int, default=2000, help="Simulation steps")
    parser.add_argument("--dt", type=float, default=0.02, help="Timestep")
    parser.add_argument("--G", type=float, default=1.0, dest="gravity", help="Gravitational constant")
    parser.add_argument("--softening", type=float, default=0.1, help="Force softening epsilon")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument(
        "--preset", choices=["random", "solar"], default="random",
        help="Initial condition preset",
    )
    parser.add_argument("--black-hole", action="store_true", help="Add a black hole at origin")
    parser.add_argument("--trail-length", type=int, default=40, help="Trail history length")
    parser.add_argument("--interval", type=int, default=25, help="Animation interval (ms)")
    parser.add_argument("--no-rescale", action="store_true", help="Fixed axis limits")
    parser.add_argument(
        "--steps-per-frame", type=int, default=1,
        help="Physics steps per animation frame",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    config = SimConfig(
        n_bodies=args.bodies,
        G=args.gravity,
        dt=args.dt,
        softening=args.softening,
        steps=args.steps,
        trail_length=args.trail_length,
        animation_interval_ms=args.interval,
        dynamic_rescale=not args.no_rescale,
    )

    rng = np.random.default_rng(args.seed)

    if args.preset == "solar":
        state = init_solar_system(config, rng)
    else:
        state = init_random_bodies(config, rng)

    if args.black_hole:
        state = add_black_hole(state, config)

    animator = NBodyAnimator(state, config, steps_per_frame=args.steps_per_frame)
    animator.run()


if __name__ == "__main__":
    main()
