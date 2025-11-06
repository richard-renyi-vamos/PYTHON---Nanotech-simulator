# Nanotech-like particle simulator (2D) using Lennard-Jones interactions.
# This code will run a small demo simulation and display an animation using matplotlib.
# It's intentionally small (N=20) so it runs quickly in the notebook. You can modify parameters below.
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation

# --- Simulation parameters ---
N = 20                  # number of particles
rho = 0.8               # number density (particles per unit area)
L = np.sqrt(N / rho)    # box size (square)
dt = 0.005              # time step
steps = 1200            # total integration steps
save_every = 4          # frames to skip between animation frames

sigma = 1.0
epsilon = 1.0
mass = 1.0
rcut = 2.5 * sigma      # cutoff for LJ potential

# Langevin thermostat parameters (optional)
use_langevin = True
gamma = 1.0   # friction
kT = 1.0      # target temperature (in epsilon units)

np.random.seed(1)

# --- Initialize positions on a lattice + small noise ---
n_side = int(np.ceil(np.sqrt(N)))
grid = np.linspace(0, L, n_side, endpoint=False)
xx, yy = np.meshgrid(grid, grid)
pos = np.vstack([xx.ravel(), yy.ravel()]).T[:N]
pos += 0.1 * sigma * (np.random.rand(N, 2) - 0.5)

# --- Initialize velocities from Maxwell-Boltzmann ---
vel = np.random.normal(0, np.sqrt(kT / mass), size=(N, 2))
vel -= vel.mean(axis=0)  # zero net momentum

def minimum_image(dx, L):
    dx = dx - np.rint(dx / L) * L
    return dx

def compute_forces(positions):
    forces = np.zeros_like(positions)
    potential = 0.0
    # pairwise LJ with cutoff
    for i in range(N-1):
        for j in range(i+1, N):
            dx = positions[i] - positions[j]
            dx = minimum_image(dx, L)
            r2 = np.dot(dx, dx)
            if r2 < rcut**2:
                invr2 = 1.0 / r2
                invr6 = invr2**3
                # LJ force magnitude (shifted so potential is 0 at rcut)
                force_scalar = 48 * epsilon * invr6 * (invr6 - 0.5) * invr2
                forces[i] += force_scalar * dx
                forces[j] -= force_scalar * dx
                # potential (with simple cutoff shift)
                pot = 4 * epsilon * invr6 * (invr6 - 1)
                # shift
                rc2 = rcut**2
                invrc2 = 1.0 / rc2
                invrc6 = invrc2**3
                vcut = 4 * epsilon * invrc6 * (invrc6 - 1)
                potential += pot - vcut
    return forces, potential

# --- Velocity Verlet integrator with optional Langevin thermostat ---
def integrate(pos, vel, dt):
    forces, pot = compute_forces(pos)
    # half step velocities
    vel += 0.5 * forces / mass * dt
    # positions
    pos += vel * dt
    # periodic boundaries
    pos = pos % L
    # recompute forces
    forces_new, pot_new = compute_forces(pos)
    # complete velocity step
    vel += 0.5 * forces_new / mass * dt
    # Langevin thermostat (Ornstein-Uhlenbeck)
    if use_langevin:
        c1 = np.exp(-gamma * dt)
        sigma_v = np.sqrt(kT / mass * (1 - c1**2))
        vel = vel * c1 + sigma_v * np.random.normal(size=vel.shape)
    return pos, vel, pot + pot_new

# --- Run simulation and collect frames ---
positions_history = []
kinetic_history = []
potential_history = []

for step in range(steps):
    pos, vel, pot = integrate(pos, vel, dt)
    ke = 0.5 * mass * np.sum(vel**2)
    if step % save_every == 0:
        positions_history.append(pos.copy())
        kinetic_history.append(ke)
        potential_history.append(pot)
        
positions_history = np.array(positions_history)  # shape (frames, N, 2)

# --- Create animation ---
fig, ax = plt.subplots(figsize=(6,6))
ax.set_xlim(0, L)
ax.set_ylim(0, L)
ax.set_aspect('equal')
scat = ax.scatter(positions_history[0,:,0], positions_history[0,:,1], s=40)

title = ax.text(0.02, 1.02, "", transform=ax.transAxes)

def animate(i):
    data = positions_history[i]
    scat.set_offsets(data)
    title.set_text(f"Frame {i} / {len(positions_history)-1}")
    return scat, title

anim = animation.FuncAnimation(fig, animate, frames=len(positions_history), interval=30, blit=True)

# Show plot/animation inline (the notebook will display it)
plt.close(fig)
anim

