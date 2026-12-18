import freud
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def compute_closest_rdf(sim, bins=100, r_max=1.0):
    """Compute the RDF once from the simulation's current state.
    Returns the first non-zero bin, indicating the closest particles.

    Parameters
    ----------
    sim : hoomd.Simulation
        HOOMD simulation object to compute the RDF from.
    bins : int, default 100
        Number of bins for the RDF histogram.
    r_max : float, default 1.0
        Maximum radius for the RDF calculation.

    Returns
    -------
    radius : float
        first non-zero bin
    """
    rdf = freud.density.RDF(bins=bins, r_max=r_max)
    snap = sim.state.get_snapshot()
    rdf.compute(system=snap, reset=True)
    b = (rdf.rdf != 0).argmax()
    return rdf.bin_centers[b]


def random_walk_positions_from_bonds(
    bonds, n_particles, bond_length, box_lengths, buffer=0.0, rng=None
):
    """Random-walk coordinates using bond connectivity.

    Breadth-first search from the lowest-id particle in each connected component ("molecule").
    Each particle is placed exactly once, bond_length from the parent that
    discovered it; already-placed particles are never regenerated.

    Parameters
    ----------
    bonds : (n_bonds, 2) array-like of int, required
        Particle-id pairs, consistent with list(compound.particles()) order.
    n_particles : int, required
    bond_length : float, required
    box_lengths : float or (3,) array-like, required
    buffer : float, default 0.0
    rng : np.random.Generator, optional

    Returns
    -------
    positions : (n_particles, 3) ndarray, row i = position of particle id i.
    """
    if rng is None:
        rng = np.random.default_rng()

    bonds = np.asarray(bonds, dtype=np.int32)
    box_lengths = np.broadcast_to(
        np.asarray(box_lengths, dtype=float), (3,)
    ).copy()

    positions = np.empty((n_particles, 3), dtype=np.float64)
    if n_particles == 0:
        return positions

    if bonds.size == 0:
        positions[:] = rng.uniform(
            buffer, box_lengths - buffer, size=(n_particles, 3)
        )
        positions %= box_lengths
        positions -= box_lengths / 2
        return positions

    bonds = bonds.reshape(-1, 2)
    rows = np.concatenate([bonds[:, 0], bonds[:, 1]])
    cols = np.concatenate([bonds[:, 1], bonds[:, 0]])
    adj = coo_matrix(
        (np.ones(rows.shape[0], dtype=np.int8), (rows, cols)),
        shape=(n_particles, n_particles),
    ).tocsr()

    n_comp, labels = connected_components(adj, directed=False)
    roots = np.full(n_comp, n_particles, dtype=np.int32)
    np.minimum.at(roots, labels, np.arange(n_particles, dtype=np.int32))

    depth = np.full(n_particles, -1, dtype=np.int32)
    depth[roots] = 0
    positions[roots] = rng.uniform(
        buffer, box_lengths - buffer, size=(len(roots), 3)
    )

    indptr = adj.indptr
    indices = adj.indices
    frontier = roots
    d = 1

    while frontier.size > 0:
        starts = indptr[frontier]
        counts = indptr[frontier + 1] - starts
        total_edges = int(counts.sum())
        if total_edges == 0:
            break

        parents_rep = np.repeat(frontier, counts)
        group_starts = np.cumsum(counts, dtype=np.int64) - counts
        nbr_pos = np.repeat(starts - group_starts, counts) + np.arange(
            total_edges, dtype=np.int64
        )
        nbrs = indices[nbr_pos]

        unvisited = depth[nbrs] == -1
        if not np.any(unvisited):
            break

        cand_nbrs = nbrs[unvisited]
        cand_parents = parents_rep[unvisited]
        u_nbrs, first_idx = np.unique(cand_nbrs, return_index=True)
        u_parents = cand_parents[first_idx]

        depth[u_nbrs] = d
        n_step = len(u_nbrs)
        theta = rng.uniform(0.0, 2.0 * np.pi, size=n_step)
        cos_phi = rng.uniform(-1.0, 1.0, size=n_step)
        sin_phi = np.sqrt(1.0 - cos_phi * cos_phi)
        step = np.empty((n_step, 3), dtype=np.float64)
        step[:, 0] = sin_phi * np.cos(theta) * bond_length
        step[:, 1] = sin_phi * np.sin(theta) * bond_length
        step[:, 2] = cos_phi * bond_length

        positions[u_nbrs] = positions[u_parents] + step
        frontier = u_nbrs
        d += 1

    positions %= box_lengths
    positions -= box_lengths / 2
    return positions


class EnergyStationarity:
    """Stop criterion: every force's energy has stopped changing.

    Each call compares the per-particle energy of each force (averaged
    over the samples taken since the last call) with the previous call, and
    returns True once `consecutive` comparisons in a row changed by at most
    `tol` (relative). A non-finite energy restarts the count.

    Parameters
    ----------
    tol : float, default 0.02
        Largest allowed relative change, ``|new - old| / max(|new|, |old|)``.
    consecutive : int, default 2
        Passing comparisons in a row required.
    forces : list of hoomd.md.force.Force, optional
        Forces to monitor. Defaults to every force of the simulation.

    Notes
    -----
    ``history`` holds the energies compared at each call. Call `reset`
    before reusing an instance for another run.

    """

    def __init__(self, tol=0.02, consecutive=2, forces=None):
        if tol <= 0 or consecutive < 1:
            raise ValueError("tol must be positive and consecutive >= 1.")
        self.tol = tol
        self.consecutive = consecutive
        self.forces = forces
        self.reset()

    def reset(self):
        """Forget the energies, samples and passes seen so far."""
        self.history, self._samples, self._passes = [], [], 0

    def sample(self, sim):
        """Record the current energies; the next call averages them."""
        n = sim.state.N_particles
        forces = sim.forces if self.forces is None else self.forces
        self._samples.append([force.energy / n for force in forces])

    def __call__(self, sim):
        """Return True when the energies are stationary."""
        self.sample(sim)
        current = np.mean(self._samples, axis=0)
        self._samples = []
        if not np.all(np.isfinite(current)):
            self._passes = 0
        elif self.history and np.all(np.isfinite(self.history[-1])):
            old = self.history[-1]
            scale = np.maximum(np.abs(current), np.abs(old))
            change = np.abs(current - old) / np.maximum(scale, 1e-300)
            self._passes = self._passes + 1 if np.all(change <= self.tol) else 0
        self.history.append(current)
        return self._passes >= self.consecutive
