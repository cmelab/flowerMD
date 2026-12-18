"""Tests for in-place SoA RandomWalk, lazy Molecule templates, and CSR placement."""

import gmso
import mbuild as mb
import numpy as np
import unyt as u

from flowermd.library import LJChain, RandomWalk
from flowermd.utils.dpd_utils import random_walk_positions_from_bonds

REF_UNITS = {
    "length": 1.0 * u.Unit("nm"),
    "mass": 1.0 * u.Unit("amu"),
    "energy": 1.0 * u.Unit("kJ / mol"),
}


def _make_cg_dendrimer(generations: int = 3) -> mb.Compound:
    """Build a degree-3 CG dendrimer mBuild Compound."""
    comp = mb.Compound(name="cg_dendrimer")
    core = mb.Compound(name="_C", pos=[0.0, 0.0, 0.0], element=None)
    core.mass = 1.0
    comp.add(core)
    frontier = [core]
    for gen in range(1, generations + 1):
        next_frontier = []
        n_children = 3 if gen == 1 else 2
        bname = "_B" if gen < generations else "_A"
        for parent in frontier:
            for _ in range(n_children):
                bead = mb.Compound(
                    name=bname, pos=[0.0, 0.0, 0.0], element=None
                )
                bead.mass = 1.0
                comp.add(bead)
                comp.add_bond((parent, bead))
                next_frontier.append(bead)
        frontier = next_frontier
    return comp


def _make_branched_comb(
    backbone_len: int = 10, arm_len: int = 4
) -> mb.Compound:
    """Build a branched comb CG polymer with side arms on odd backbone beads."""
    comp = mb.Compound(name="cg_comb")
    backbone = []
    for _ in range(backbone_len):
        b = mb.Compound(name="_B", pos=[0.0, 0.0, 0.0], element=None)
        b.mass = 1.0
        comp.add(b)
        if backbone:
            comp.add_bond((backbone[-1], b))
        backbone.append(b)
    for idx in range(1, backbone_len - 1, 2):
        prev = backbone[idx]
        for _ in range(arm_len):
            side = mb.Compound(name="_A", pos=[0.0, 0.0, 0.0], element=None)
            side.mass = 1.0
            comp.add(side)
            comp.add_bond((prev, side))
            prev = side
    return comp


def _make_star_polymer(n_arms: int = 6, arm_len: int = 5) -> mb.Compound:
    """Build a star CG polymer with n_arms radiating from a central core."""
    comp = mb.Compound(name="cg_star")
    core = mb.Compound(name="_C", pos=[0.0, 0.0, 0.0], element=None)
    core.mass = 2.0
    comp.add(core)
    for _ in range(n_arms):
        prev = core
        for _ in range(arm_len):
            bead = mb.Compound(name="_A", pos=[0.0, 0.0, 0.0], element=None)
            bead.mass = 1.0
            comp.add(bead)
            comp.add_bond((prev, bead))
            prev = bead
    return comp


def _make_cyclic_ring(n_beads: int = 8) -> mb.Compound:
    """Build a cyclic CG ring polymer."""
    comp = mb.Compound(name=f"cg_ring_{n_beads}")
    beads = []
    for _ in range(n_beads):
        b = mb.Compound(name="_R", pos=[0.0, 0.0, 0.0], element=None)
        b.mass = 1.0
        comp.add(b)
        beads.append(b)
    for i in range(n_beads):
        comp.add_bond((beads[i], beads[(i + 1) % n_beads]))
    return comp


def _make_random_sequence_chain(seq: list[str], name: str) -> mb.Compound:
    """Build a linear CG chain with an arbitrary explicit bead sequence."""
    comp = mb.Compound(name=name)
    prev = None
    for bname in seq:
        b = mb.Compound(name=bname, pos=[0.0, 0.0, 0.0], element=None)
        b.mass = 1.0
        comp.add(b)
        if prev is not None:
            comp.add_bond((prev, b))
        prev = b
    return comp


def _assert_pbc_bond_lengths(snap, expected_length: float, atol: float = 1e-5):
    box = snap.configuration.box[:3]
    pos = snap.particles.position
    bonds = snap.bonds.group
    delta = pos[bonds[:, 1]] - pos[bonds[:, 0]]
    delta -= box * np.round(delta / box)
    lengths = np.linalg.norm(delta, axis=1)
    assert np.allclose(lengths, expected_length, atol=atol)


def test_ljchain_random_walk_unmodified_api_is_lazy():
    """Standard LJChain + RandomWalk avoids eager Compound cloning in place."""
    molecules = LJChain(
        num_mols=[50],
        lengths=[40],
        bead_sequence=["_A"],
        bead_mass={"_A": 1.0},
        bond_lengths={"_A-_A": 1.0},
        identify_connections=False,
    )
    assert molecules._molecules_cache is None
    assert molecules.n_particles == 2000
    assert molecules.n_bonds == 50 * 39

    system = RandomWalk(
        molecules=molecules,
        density=0.85 * u.Unit("nm**-3"),
        bond_length=1.0,
        base_units=REF_UNITS,
        seed=42,
    )
    assert molecules._molecules_cache is None
    assert system._all_molecules_cache is None
    assert system._system is None
    assert isinstance(system.gmso_system, gmso.Topology)

    snap = system.hoomd_snapshot
    assert snap.particles.N == 2000
    assert snap.bonds.N == 50 * 39
    assert list(snap.particles.types) == ["_A"]
    assert list(snap.bonds.types) == ["_A-_A"]
    _assert_pbc_bond_lengths(snap, 1.0)


def test_ljchain_polydisperse_and_identify_connections():
    """Polydisperse LJChain with identify_connections=True exports angles and dihedrals."""
    molecules = LJChain(
        num_mols=[4, 6],
        lengths=[10, 15],
        bead_sequence=["_A"],
        bead_mass={"_A": 1.0},
        bond_lengths={"_A-_A": 1.0},
        identify_connections=True,
    )
    system = RandomWalk(
        molecules=molecules,
        density=0.85 * u.Unit("nm**-3"),
        bond_length=1.0,
        base_units=REF_UNITS,
        seed=11,
    )
    snap = system.hoomd_snapshot
    assert snap.particles.N == 4 * 10 + 6 * 15
    assert snap.bonds.N == 4 * 9 + 6 * 14
    assert snap.angles.N == 4 * 8 + 6 * 13
    assert snap.dihedrals.N == 4 * 7 + 6 * 12
    _assert_pbc_bond_lengths(snap, 1.0)


def test_heterogeneous_bead_sequence_and_random_copolymers():
    """Heterogeneous LJChain sequences and per-chain random monomer sequences."""
    het = LJChain(
        num_mols=[10],
        lengths=[6],
        bead_sequence=["_A", "_B", "_C", "_A", "_B"],
        bead_mass={"_A": 1.0, "_B": 2.0, "_C": 3.0},
        bond_lengths={
            "_A-_B": 1.0,
            "_B-_C": 1.0,
            "_C-_A": 1.0,
            "_B-_A": 1.0,
        },
        identify_connections=False,
    )
    sys_het = RandomWalk(
        molecules=het,
        density=0.85 * u.Unit("nm**-3"),
        bond_length=1.0,
        base_units=REF_UNITS,
        seed=3,
    )
    snap_het = sys_het.hoomd_snapshot
    assert snap_het.particles.N == 10 * 30
    assert snap_het.bonds.N == 10 * 29
    assert sorted(snap_het.particles.types) == ["_A", "_B", "_C"]
    _assert_pbc_bond_lengths(snap_het, 1.0)

    # Distinct random monomer sequences per chain
    rng = np.random.default_rng(123)
    alphabet = ["_A", "_B", "_C", "_D"]
    random_chains = [
        _make_random_sequence_chain(
            rng.choice(alphabet, size=20).tolist(), name=f"rand_{i}"
        )
        for i in range(15)
    ]
    sys_rand = RandomWalk(
        molecules=random_chains,
        density=0.85 * u.Unit("nm**-3"),
        bond_length=1.0,
        base_units=REF_UNITS,
        seed=5,
    )
    snap_rand = sys_rand.hoomd_snapshot
    assert snap_rand.particles.N == 15 * 20
    assert snap_rand.bonds.N == 15 * 19
    assert sorted(snap_rand.particles.types) == alphabet
    _assert_pbc_bond_lengths(snap_rand, 1.0)


def test_template_tuple_and_branched_dendrimer_star_ring_mixture():
    """RandomWalk handles dendrimers (G3 and G8), combs, stars, rings, and solvent."""
    dend3 = _make_cg_dendrimer(generations=3)
    comb = _make_branched_comb(backbone_len=10, arm_len=4)
    star = _make_star_polymer(n_arms=6, arm_len=5)
    ring = _make_cyclic_ring(n_beads=8)
    solvent = mb.Compound(name="_S", pos=[0.0, 0.0, 0.0], element=None)
    solvent.mass = 1.0

    sys_mix = RandomWalk(
        molecules=[
            (dend3, 6),
            (comb, 5),
            (star, 4),
            (ring, 5),
            (solvent, 25),
        ],
        density=0.85 * u.Unit("nm**-3"),
        bond_length=1.0,
        base_units=REF_UNITS,
        seed=7,
    )
    snap = sys_mix.hoomd_snapshot
    expected_n = (
        6 * dend3.n_particles
        + 5 * comb.n_particles
        + 4 * star.n_particles
        + 5 * ring.n_particles
        + 25
    )
    expected_bonds = (
        6 * dend3.n_bonds
        + 5 * comb.n_bonds
        + 4 * star.n_bonds
        + 5 * ring.n_bonds
    )
    assert snap.particles.N == expected_n
    assert snap.bonds.N == expected_bonds
    assert sorted(snap.particles.types) == ["_A", "_B", "_C", "_R", "_S"]
    assert np.all(np.isfinite(snap.particles.position))

    # G8 dendrimer: 1 + 3 * (2^8 - 1) = 766 beads per molecule
    dend8 = _make_cg_dendrimer(generations=8)
    assert dend8.n_particles == 766
    sys_g8 = RandomWalk(
        molecules=(dend8, 10),
        density=0.85 * u.Unit("nm**-3"),
        bond_length=1.0,
        base_units=REF_UNITS,
        seed=9,
    )
    snap_g8 = sys_g8.hoomd_snapshot
    assert snap_g8.particles.N == 7660
    assert snap_g8.bonds.N == 7650
    _assert_pbc_bond_lengths(snap_g8, 1.0)


def test_lazy_system_materialization_and_no_use_soa_flag():
    """Accessing .system materializes mBuild Compound with matching positions; use_soa is removed."""
    molecules = LJChain(
        num_mols=[4],
        lengths=[10],
        bead_sequence=["_A"],
        bead_mass={"_A": 1.0},
        bond_lengths={"_A-_A": 1.0},
        identify_connections=False,
    )
    system = RandomWalk(
        molecules=molecules,
        density=0.85 * u.Unit("nm**-3"),
        bond_length=1.0,
        base_units=REF_UNITS,
        seed=42,
    )
    assert not hasattr(system, "use_soa")
    assert system._system is None
    comp = system.system
    assert isinstance(comp, mb.Compound)
    assert comp.n_particles == 40
    np.testing.assert_allclose(
        comp.xyz, system.gmso_system.positions.to_value("nm"), atol=1e-12
    )


def test_random_walk_positions_csr_cyclic_graph():
    """CSR random_walk_positions_from_bonds handles rings without infinite loops."""
    bonds = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]], dtype=np.int32)
    pos = random_walk_positions_from_bonds(
        bonds=bonds,
        n_particles=5,
        bond_length=1.0,
        box_lengths=20.0,
        rng=np.random.default_rng(0),
    )
    assert pos.shape == (5, 3)
    assert np.all(np.isfinite(pos))
