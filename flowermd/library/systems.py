"""Examples for the Systems class."""

import multiprocessing
import warnings
from concurrent.futures import ProcessPoolExecutor

import mbuild as mb
import numpy as np
import unyt as u
from scipy.spatial.distance import pdist

from flowermd.base.forcefield import BaseAllAtomDPDForcefield
from flowermd.base.system import System, _extract_compound_arrays
from flowermd.internal.local_boltzmann import LocalBoltzmannSampler
from flowermd.internal.placement import random_chain_conformation
from flowermd.utils import (
    get_target_box_mass_density,
    get_target_box_number_density,
    protect_stereochemistry,
    random_walk_positions_from_bonds,
)


class SingleChainSystem(System):
    """Builds a vacuum box around a single chain.

    The box lengths are chosen so they are at least as long as the largest particle distance.
    The maximum distance of the chain is calculated using scipy.spatial.distance.pdist().
    This distance multiplied by a buffer defines the box dimensions. The chain is centered in the box.

    Parameters
    ----------
    buffer : float, default 1.05
        A factor to multiply box dimensions. Must be greater than 1 so that the particles are inside the box.

    """

    def __init__(self, molecules, base_units={}, buffer=1.05):
        self.buffer = buffer
        super().__init__(molecules=molecules, base_units=base_units)

    def _build_system(self):
        if len(self.all_molecules) > 1:
            raise ValueError(
                "This system class only works for systems contianing a single molecule."
            )
        chain = self.all_molecules[0]
        eucl_dist = pdist(self.all_molecules[0].xyz)
        chain_length = np.max(eucl_dist)
        box = mb.Box(lengths=np.array([chain_length] * 3) * self.buffer)
        comp = mb.Compound()
        comp.add(chain)
        comp.box = box
        chain.translate_to((box.Lx / 2, box.Ly / 2, box.Lz / 2))
        return comp


class mbuildSystem(System):
    """Builds a system using mbuild box and mbuild positions.

    The box lengths and positions are read from the input mbuild compound. This is intended to be used with mbuild intialization methods,
    like translating polymer contiuents within the box, or a random walk cuboid constraint in mbuild 2.0.

    """

    def __init__(self, molecules, base_units={}):
        self.box_temp = molecules.box
        super().__init__(molecules=molecules, base_units=base_units)

    def _build_system(self):
        chain = self.all_molecules
        comp = mb.Compound()
        comp.add(chain)
        comp.box = self.box_temp
        return comp


def _build_replicated_topology(templates, counts, box):
    """Build a GMSO topology directly from replicated template arrays."""
    import gmso

    if hasattr(gmso.Topology, "from_replicated_arrays"):
        return gmso.Topology.from_replicated_arrays(templates, counts, box=box)
    from gmso.core.soa_topology import SoATopology

    return SoATopology.from_replicated_arrays(templates, counts, box=box)


def _topology_bond_array(top):
    """Return the (Nb, 2) int32 bond index array for a GMSO topology."""
    soa = getattr(top, "_soa", None)
    if soa is not None:
        return soa.bond_members
    if hasattr(top, "bond_members"):
        return top.bond_members
    idx_map = {s: i for i, s in enumerate(top.sites)}
    return np.array(
        [
            (idx_map[b.connection_members[0]], idx_map[b.connection_members[1]])
            for b in top.bonds
        ],
        dtype=np.int32,
    )


def _set_topology_positions(top, pos_nm):
    """Assign an (N, 3) position array in nm onto a GMSO topology."""
    pos_nm = np.ascontiguousarray(pos_nm, dtype=np.float64)
    soa = getattr(top, "_soa", None)
    if soa is not None:
        soa.positions = pos_nm
        return
    pos_prop = getattr(type(top), "positions", None)
    if isinstance(pos_prop, property) and pos_prop.fset is not None:
        top.positions = pos_nm
        return
    for site, pos in zip(top.sites, pos_nm):
        site.position = pos * u.nm


class RandomWalk(System):
    """Places molecules in the system using in a random walk.

    Parameters
    ----------
    molecules : Polymer or list of Polymer
        The molecule(s) to place in the system. All molecules must be identical.
    density : float or unyt_quantity
        The target density for the system (g/cm^3 or nm^-3).
    base_units : dict, default {}
        Base units for the system.
    seed : int, default 12345
        Random seed for reproducibility.
    unique_molecules : bool, default True
        If True, each molecule in the list is treated as unique.
        If False, the single molecule is replicated.
    **kwargs
        Additional keyword arguments passed to System.

    """

    def __init__(
        self,
        molecules,
        bond_length,
        density: float,
        base_units={},
        seed=12345,
        unique_molecules=True,
        **kwargs,
    ):
        if not isinstance(density, u.array.unyt_quantity):
            self.density = density * u.Unit("g") / u.Unit("cm**3")
            warnings.warn(
                "Units for density were not given, assuming units of g/cm**3."
            )
        else:
            self.density = density

        self.seed = seed
        self.unique_molecules = unique_molecules
        self.bond_length = bond_length
        super().__init__(
            molecules=molecules,
            base_units=base_units,
            **kwargs,
        )

    def _build_system(self, **kwargs):
        mass_density = u.Unit("kg") / u.Unit("m**3")
        number_density = u.Unit("nm**-3")

        if self.density.units.dimensions == mass_density.dimensions:
            target_box = get_target_box_mass_density(
                density=self.density, mass=self.mass
            ).to("nm")
        elif self.density.units.dimensions == number_density.dimensions:
            target_box = get_target_box_number_density(
                density=self.density, n_beads=self.n_particles
            ).to("nm")
        else:
            raise ValueError(
                f"Density dimensions of {self.density.units.dimensions} were given, "
                f"but only mass density ({mass_density.dimensions}) and "
                f"number density ({number_density.dimensions}) are supported."
            )

        box_lengths = target_box.to_value("nm")
        rng = np.random.default_rng(self.seed)

        if type(self)._walk_positions is RandomWalk._walk_positions:
            return self._build_soa_system(
                box_lengths=box_lengths,
                buffer=kwargs.get("buffer", 0.0),
                rng=rng,
            )

        system = mb.Compound()
        system.add(self.all_molecules)

        positions = self._walk_positions(system, box_lengths, rng)
        system.xyz = positions
        system.box = mb.box.Box(box_lengths)
        return system

    def _build_soa_system(self, box_lengths, buffer, rng):
        """Build the topology directly from template arrays and place beads via CSR BFS."""
        import gmso

        templates = [
            _extract_compound_arrays(tmpl) for tmpl, _ in self._template_specs
        ]
        counts = [count for _, count in self._template_specs]
        top = _build_replicated_topology(
            templates,
            counts,
            box=gmso.Box(box_lengths),
        )
        positions = random_walk_positions_from_bonds(
            bonds=_topology_bond_array(top),
            n_particles=top.n_sites,
            bond_length=self.bond_length,
            box_lengths=box_lengths,
            buffer=buffer,
            rng=rng,
        )
        _set_topology_positions(top, positions)
        if self.identify_connections:
            top.identify_connections()
        self.gmso_system = top
        return None

    def _walk_positions(self, system, box_lengths, rng):
        """Positions (nm) of every particle in `system`, one row each."""
        particles = list(system.particles())
        idx_map = {p: i for i, p in enumerate(particles)}
        bonds = np.array(
            [(idx_map[b[0]], idx_map[b[1]]) for b in system.bonds()], dtype=int
        )

        return random_walk_positions_from_bonds(
            bonds=bonds,
            n_particles=len(particles),
            bond_length=self.bond_length,
            box_lengths=box_lengths[0],
            rng=rng,
        )


class AtomisticRandomWalk(RandomWalk):
    """Places all-atom chains in the system as random coils.

    Box sizing, seeding and assembly are `RandomWalk`'s; only the walk
    differs. Each chain gets a random start and orientation and is grown
    rigid unit by rigid unit, with the torsion of each free bond
    chosen by `torsion_sampler` (see
    `flowermd.internal.placement.random_chain_conformation`). Bond lengths,
    bond angles and stereocenters stay as in the sampler's template, and
    chains overlap freely; relax them with `flowermd.library.PhantomWalk`.
    Positions are left unwrapped and wrapped with image flags in
    `hoomd_snapshot`.

    Parameters
    ----------
    molecules : flowermd.base.Polymer, required
        All-atom chains built from repeat units.
    density : float or unyt_quantity, required
        The target density for the system (g/cm^3 or nm^-3).
    torsion_sampler : object, optional
        Defaults to `flowermd.library.LocalBoltzmannSampler` at its default
        settings (Sage 2.3.0, 413 K), which turns every rotatable bond and
        needs OpenFF. `flowermd.library.UniformTorsion` turns only the bonds
        between repeat units and needs no force field, but its chain
        dimensions depend on how the repeat unit was built.
    n_workers : int, default 1
        Processes that place chains in parallel (forked, so Linux and
        macOS). Each chain has its own random stream, so a seed gives the
        same system with any number of workers.
    protect_stereo : bool, default True
        When `apply_forcefield` applies a
        `flowermd.base.BaseAllAtomDPDForcefield` (`UFF_DPD`, `OpenFF_DPD`,
        or `XML_DPD`), restrain every stereocenter with
        `flowermd.utils.protect_stereochemistry`, so that DPD does not
        invert it.
    **kwargs
        ``base_units``, ``seed`` and ``unique_molecules``, as in
        `RandomWalk`.

    """

    def __init__(
        self,
        molecules,
        density,
        torsion_sampler=None,
        n_workers=1,
        protect_stereo=True,
        **kwargs,
    ):
        self.torsion_sampler = torsion_sampler or LocalBoltzmannSampler()
        self.n_workers = n_workers
        self.protect_stereo = protect_stereo
        super().__init__(
            molecules=molecules,
            bond_length=None,
            density=density,
            **kwargs,
        )

    def apply_forcefield(self, r_cut, force_field=None, **kwargs):
        """Apply the force field as `System` does, then protect stereocenters.

        See `System.apply_forcefield` for the parameters, and
        `protect_stereo`.
        """
        super().apply_forcefield(r_cut=r_cut, force_field=force_field, **kwargs)
        if self.protect_stereo and isinstance(
            force_field, BaseAllAtomDPDForcefield
        ):
            protect_stereochemistry(self)

    def _create_hoomd_snapshot(self):
        """`System`'s snapshot, wrapped into the box with image flags.

        The walk leaves chains unwrapped; the image flags let them be put
        back together after the relaxation.
        """
        snap = super()._create_hoomd_snapshot()
        box = np.asarray(snap.configuration.box[:3])
        image = np.floor(snap.particles.position / box + 0.5)
        snap.particles.position = snap.particles.position - image * box
        snap.particles.image = image.astype(np.int32)
        return snap

    def _walk_positions(self, system, box_lengths, rng):
        """Unwrapped positions of every atom, chain after chain (nm)."""
        starts = rng.uniform(0, box_lengths, size=(len(self.all_molecules), 3))
        accepted = getattr(self.torsion_sampler, "accepted", [])
        before = len(accepted)
        streams = rng.spawn(len(starts))  # one random stream per chain
        _JOB["chains"] = (self.all_molecules, starts, streams)
        _JOB["sampler"] = self.torsion_sampler
        first, _ = _place_chain(0)  # also fills the sampler's caches
        positions = [first]
        if self.n_workers > 1:
            context = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(
                self.n_workers, mp_context=context
            ) as pool:
                placed = list(pool.map(_place_chain, range(1, len(starts))))
            positions += [x for x, _ in placed]
            accepted.extend(a for _, a in placed)  # recorded in the workers
        else:
            positions += [_place_chain(i)[0] for i in range(1, len(starts))]
        closest = [d for chain in accepted[before:] for d in chain]
        if closest:
            warnings.warn(
                f"{len(closest)} torsions in "
                f"{sum(map(bool, accepted[before:]))} of {len(positions)} "
                "chains were set at dead ends of the contact check, with "
                "heavy atoms closer than r_min (closest "
                f"{min(closest):.3f} nm); PhantomWalk relaxes them."
            )
        return np.concatenate(positions) - box_lengths / 2


_JOB = {}  # the chains and sampler being placed, shared with forked workers


def _place_chain(i):
    """Positions of chain `i` of `_JOB`, and its dead-end contacts."""
    chains, starts, streams = _JOB["chains"]
    sampler = _JOB["sampler"]
    x = random_chain_conformation(chains[i], starts[i], streams[i], sampler)
    accepted = getattr(sampler, "accepted", None)
    return x, accepted[-1] if accepted else []
