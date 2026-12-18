"""Tests for arbitrary-topology SoA RandomWalk and CSR random-walk placement."""

import mbuild as mb
import numpy as np
import unyt as u

from flowermd.library import LJChain, RandomWalk
from flowermd.utils.dpd_utils import random_walk_positions_from_bonds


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
                bead = mb.Compound(name=bname, pos=[0.0, 0.0, 0.0], element=None)
                bead.mass = 1.0
                comp.add(bead)
                comp.add_bond((parent, bead))
                next_frontier.append(bead)
        frontier = next_frontier
    return comp


def _make_branched_comb(backbone_len: int = 10, arm_len: int = 4) -> mb.Compound:
    """Build a branched comb CG polymer with side arms on even backbone beads."""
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


def _assert_pbc_bond_lengths(snap, expected_length: float, atol: float = 1e-5):
    box = snap.configuration.box[:3]
    pos = snap.particles.position
    bonds = snap.bonds.group
    delta = pos[bonds[:, 1]] - pos[bonds[:, 0]]
    delta -= box * np.round(delta / box)
    lengths = np.linalg.norm(delta, axis=1)
    assert np.allclose(lengths, expected_length, atol=atol)


def test_random_walk_soa_linear_cg():
    """Template-replicated SoA RandomWalk matches standard LJChain topology."""
    ref_units = {
        "length": 1.0 * u.Unit("nm"),
        "mass": 1.0 * u.Unit("amu"),
        "energy": 1.0 * u.Unit("kJ / mol"),
    }
    tmpl = LJChain(
        num_mols=[1],
        lengths=[25],
        bead_sequence=["_A"],
        bead_mass={"_A": 1.0},
        bond_lengths={"_A-_A": 1.0},
        identify_connections=False,
    )
    sys_soa = RandomWalk(
        molecules=(tmpl, 12),
        density=0.85 * u.Unit("nm**-3"),
        bond_length=1.0,
        base_units=ref_units,
        seed=42,
        use_soa=True,
    )
    snap = sys_soa.hoomd_snapshot
    assert snap.particles.N == 300
    assert snap.bonds.N == 12 * 24
    assert list(snap.particles.types) == ["_A"]
    assert list(snap.bonds.types) == ["_A-_A"]
    _assert_pbc_bond_lengths(snap, 1.0)


def test_random_walk_soa_branched_and_dendrimer():
    """SoA RandomWalk handles branched comb, dendrimer, and mixed CG melts."""
    ref_units = {
        "length": 1.0 * u.Unit("nm"),
        "mass": 1.0 * u.Unit("amu"),
        "energy": 1.0 * u.Unit("kJ / mol"),
    }
    dend = _make_cg_dendrimer(generations=3)
    comb = _make_branched_comb(backbone_len=10, arm_len=4)

    sys_mix = RandomWalk(
        molecules=[(dend, 8), (comb, 6)],
        density=0.85 * u.Unit("nm**-3"),
        bond_length=1.0,
        base_units=ref_units,
        seed=7,
        use_soa=True,
    )
    snap = sys_mix.hoomd_snapshot
    assert snap.particles.N == 8 * dend.n_particles + 6 * comb.n_particles
    assert snap.bonds.N == 8 * dend.n_bonds + 6 * comb.n_bonds
    assert sorted(snap.particles.types) == ["_A", "_B", "_C"]
    _assert_pbc_bond_lengths(snap, 1.0)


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
