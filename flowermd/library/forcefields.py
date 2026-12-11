"""All pre-defined forcefield classes for use in flowerMD."""

import itertools
import os

import hoomd
import numpy as np

from flowermd.assets import FF_DIR
from flowermd.base import (
    BaseAllAtomDPDForcefield,
    BaseHOOMDForcefield,
    BaseXMLForcefield,
)
from flowermd.internal.all_atom_dpd import (
    gmso_terms,
    openff_terms,
    rdkit_to_mbuild,
    uff_terms,
)


class GAFF(BaseXMLForcefield):
    """General Amber forcefield class."""

    def __init__(self, forcefield_files=f"{FF_DIR}/gaff.xml", gmso_xml=False):
        super().__init__(forcefield_files=forcefield_files, gmso_xml=gmso_xml)
        self.description = (
            "The General Amber Forcefield written in foyer XML format. "
            "The XML file was obtained from the antefoyer package: "
            "https://github.com/rsdefever/antefoyer/tree/master/antefoyer"
        )


class OPLS_AA(BaseXMLForcefield):
    """OPLS All Atom forcefield class."""

    def __init__(self, name="oplsaa", gmso_xml=False):
        super().__init__(name=name)
        self.description = "opls-aa forcefield found in the Foyer package."


class OPLS_AA_PPS(BaseXMLForcefield):
    """OPLS All Atom for PPS molecule forcefield class."""

    def __init__(
        self, forcefield_files=f"{FF_DIR}/pps_opls.xml", gmso_xml=False
    ):
        super().__init__(forcefield_files=forcefield_files, gmso_xml=gmso_xml)
        self.description = (
            "Based on flowermd.forcefields.OPLS_AA. "
            "Trimmed down to include only PPS parameters. "
            "One missing parameter was added manually: "
            "<Angle class1=CA class2=S class3=CA angle=1.805 k=627.6/> "
            "The equilibrium angle was determined from "
            "experimental PPS papers. "
            "The spring constant taken from the equivalent angle in GAFF."
        )


class OPLS_AA_BENZENE(BaseXMLForcefield):
    """OPLS All Atom for benzene molecule forcefield class."""

    def __init__(
        self, forcefield_files=f"{FF_DIR}/benzene_opls.xml", gmso_xml=False
    ):
        super().__init__(forcefield_files=forcefield_files, gmso_xml=gmso_xml)
        self.description = (
            "Based on flowermd.forcefields.OPLS_AA. "
            "Trimmed down to include only benzene parameters."
        )


class OPLS_AA_DIMETHYLETHER(BaseXMLForcefield):
    """OPLS All Atom for dimethyl ether molecule forcefield class."""

    def __init__(
        self,
        forcefield_files=f"{FF_DIR}/dimethylether_opls.xml",
        gmso_xml=False,
    ):
        super().__init__(forcefield_files=forcefield_files, gmso_xml=gmso_xml)
        self.description = (
            "Based on flowermd.forcefields.OPLS_AA. "
            "Trimmed down to include only dimethyl ether parameters."
        )


class Bead_Spring_DPD(BaseXMLForcefield):
    """Forcefield class for loading a forcefield from an XML file."""

    def __init__(
        self, forcefield_files=f"{FF_DIR}/hoomd-dpd-hhp.xml", gmso_xml=True
    ):
        super().__init__(forcefield_files=forcefield_files, gmso_xml=gmso_xml)
        self.description = "DPD forcefield loaded from an XML file."


class FF_from_file(BaseXMLForcefield):
    """Forcefield class for loading a forcefield from an XML file."""

    def __init__(self, forcefield_files, gmso_xml=False):
        super().__init__(forcefield_files=forcefield_files, gmso_xml=gmso_xml)
        self.description = "Forcefield loaded from an XML file. "


class UFF_DPD(BaseAllAtomDPDForcefield):
    """All-atom DPD forcefield with UFF bonded terms, written for a system.

    RDKit's UFF assigns the bond, angle and torsion parameters and the
    Lennard-Jones well depths that weight the DPD pair coefficients. UFF
    inversions are not included. See `flowermd.base.BaseAllAtomDPDForcefield`
    for the scaling, the pair force and the units. Requires RDKit.

    Parameters
    ----------
    system : flowermd.base.System or mbuild.Compound, required
        All-atom system with elements and explicit hydrogens.
    file_path : str, default "uff_dpd.xml"
        Where to write the XML file.
    **kwargs
        ``A``, ``gamma``, ``r_cut``, ``bonded_scale``, ``dihedral_scale``,
        ``epsilon_weighting``, ``pair_overrides`` and ``nlist_buffer``, as
        in `flowermd.base.BaseAllAtomDPDForcefield`.

    """

    def __init__(self, system, file_path="uff_dpd.xml", **kwargs):
        super().__init__(system, file_path, **kwargs)
        self.description = "All-atom DPD forcefield with UFF bonded terms."

    def _terms(self, mol):
        return uff_terms(mol)


class OpenFF_DPD(BaseAllAtomDPDForcefield):
    """All-atom DPD forcefield with SMIRNOFF bonded terms, written for a system.

    OpenFF Interchange assigns the bonded terms and well depths from a
    SMIRNOFF force field. The three trefoil terms of each SMIRNOFF improper
    are written as one term with their summed force constant, since GMSO
    keeps one improper per center. See
    `flowermd.base.BaseAllAtomDPDForcefield` for the scaling, the pair force
    and the units. Requires openff-toolkit and openff-interchange.

    Parameters
    ----------
    system : flowermd.base.System or mbuild.Compound, required
        All-atom system with elements and explicit hydrogens.
    file_path : str, default "openff_dpd.xml"
        Where to write the XML file.
    force_field : str, default "openff-2.3.0.offxml"
        SMIRNOFF force field name or path.
    **kwargs
        ``A``, ``gamma``, ``r_cut``, ``bonded_scale``, ``dihedral_scale``,
        ``epsilon_weighting``, ``pair_overrides`` and ``nlist_buffer``, as
        in `flowermd.base.BaseAllAtomDPDForcefield`.

    """

    def __init__(
        self,
        system,
        file_path="openff_dpd.xml",
        force_field="openff-2.3.0.offxml",
        **kwargs,
    ):
        self.force_field = force_field
        super().__init__(system, file_path, **kwargs)
        self.description = "All-atom DPD forcefield with SMIRNOFF terms."

    def _terms(self, mol):
        return openff_terms(mol, self.force_field)


class XML_DPD(BaseAllAtomDPDForcefield):
    """All-atom DPD forcefield with the bonded terms of an XML forcefield.

    Each distinct molecule is typed with `force_field` as
    `flowermd.base.System` types it (GMSO, impropers ignored), and its
    bonds, angles and dihedrals, with the atom types' Lennard-Jones well
    depths, become the scaled bonded terms and DPD weights. The force
    field's Lennard-Jones and Coulomb terms themselves are not used.
    Ryckaert-Bellemans and OPLS dihedrals are rewritten as periodic ones.
    See `flowermd.base.BaseAllAtomDPDForcefield` for the scaling, the pair
    force and the units.

    Parameters
    ----------
    system : flowermd.base.System or mbuild.Compound, required
        All-atom system with elements and explicit hydrogens.
    force_field : flowermd.base.BaseXMLForcefield or gmso.ForceField, required
        The forcefield to take the terms from, such as
        `flowermd.library.OPLS_AA` or ``FF_from_file("my_ff.xml")``.
    file_path : str, default "xml_dpd.xml"
        Where to write the XML file.
    **kwargs
        ``A``, ``gamma``, ``r_cut``, ``bonded_scale``, ``dihedral_scale``,
        ``epsilon_weighting``, ``pair_overrides`` and ``nlist_buffer``, as
        in `flowermd.base.BaseAllAtomDPDForcefield`.

    Notes
    -----
    OPLS-AA gives some hydrogens (on O, N and S) a zero well depth. With
    ``epsilon_weighting=True`` their pairs are weighted as if they had the
    smallest nonzero well depth in the system; set their repulsion with
    ``pair_overrides`` instead if needed.

    """

    def __init__(self, system, force_field, file_path="xml_dpd.xml", **kwargs):
        self.force_field = getattr(force_field, "gmso_ff", force_field)
        super().__init__(system, file_path, **kwargs)
        self.description = "All-atom DPD forcefield with XML bonded terms."

    def _terms(self, mol):
        return gmso_terms(rdkit_to_mbuild(mol), self.force_field)


class KremerGrestBeadSpring(BaseHOOMDForcefield):
    r"""Kremer-Grest Bead-Spring polymer coarse-grain model.

    Parameters
    ----------
    bond_k : float, required
        Spring constant in the FENE-WCA bond potential.
    bond_max : float, required
        Maximum bond length in the FENE-WCA bond potential.
    delta : float, optional, default 0.0
        The radial shift used in the FENE-WCA bond potential.
    sigma : float, optional, default 1.0
        Length scale in the 12-6 Lennard-Jones pair force.
    epsilon : float, optional, default 1.0
        Energy scale in the 12-6 Lennard-Jones pair force.
    bead_name : str, optional, default "A"
        Particle names in the bead-spring system.
    nlist : type, default hoomd.md.nlist.Cell
        A class (not an instance) of the HOOMD neighbor list
        to use for the pair force.
    nlist_buffer : float, default 0.40
        The buffer value (distance) used by the neighbor list.

    Notes
    -----
    Use this forcefield class with `flowermd.library.polymers.BeadSpring`.

    This forcefield class returns two types of interactions:

    1. 12-6 LJ pair potential with a cutoff of :math:`2^{(1/6)}\sigma`.
    2. Bond potential that includes a FENE spring and a WCA repulsive term.

    The `sigma` and `epsilon` parameters are used both for the repulsive LJ
    potential and the WCA part of the bond potential.

    """

    def __init__(
        self,
        bond_k,
        bond_max,
        radial_shift=0,
        sigma=1.0,
        epsilon=1.0,
        bead_name="A",
        nlist=hoomd.md.nlist.Cell,
        nlist_buffer=0.40,
    ):
        self.bond_k = bond_k
        self.bond_max = bond_max
        self.radial_shift = radial_shift
        self.sigma = sigma
        self.epsilon = epsilon
        self.bead_name = bead_name
        self.r_cut = 2 ** (1 / 6) * self.sigma
        self.bond_type = f"{self.bead_name}-{self.bead_name}"
        self.pair = (self.bead_name, self.bead_name)
        self.nlist = nlist
        self.nlist_buffer = nlist_buffer
        hoomd_forces = self._create_forcefield()
        super().__init__(hoomd_forces)

    def _create_forcefield(self):
        """Create the hoomd force objects."""
        forces = []
        # Create pair force:
        nlist = self.nlist(buffer=self.nlist_buffer, exclusions=["bond"])
        lj = hoomd.md.pair.LJ(nlist=nlist)
        lj.params[self.pair] = {"epsilon": self.epsilon, "sigma": self.sigma}
        lj.r_cut[self.pair] = self.r_cut
        forces.append(lj)
        # Create FENE bond force:
        fene_bond = hoomd.md.bond.FENEWCA()
        fene_bond.params[self.bond_type] = {
            "k": self.bond_k,
            "r0": self.bond_max,
            "epsilon": self.epsilon,
            "sigma": self.sigma,
            "delta": self.radial_shift,
        }
        forces.append(fene_bond)
        return forces


class BeadSpring(BaseHOOMDForcefield):
    """Bead-spring forcefield class.

    Given a dictionary of bead types, this class creates a list
    `hoomd.md.force.Force` objects to capture bonded and non-bonded
    interactions between the beads.
    For non-bonded interactions, a Lennard-Jones potential is used.
    For bonds and angles, a harmonic potential is used.
    For dihedrals, a periodic potential is used.

    Parameters
    ----------
    r_cut : float, required
        The cutoff radius for the LJ potential.
    beads : dict, required
        A dictionary of bead types. Each bead type should be a dictionary with
        the keys "epsilon" and "sigma" that correspond to the LJ parameters.
    bonds : dict, default None
        A dictionary of bond types separated by a dash. Each bond type should
        be a dictionary with the keys "r0" and "k" that correspond to the
        harmonic bond parameters.
    angles : dict, default None
        A dictionary of angle types separated by a dash. Each angle type should
        be a dictionary with the keys "t0" and "k" that correspond to the
        harmonic angle parameters.
    dihedrals : dict, default None
        A dictionary of dihedral types separated by a dash. Each dihedral type
        should be a dictionary with the keys "phi0", "k", "d", and "n" that
        correspond to the periodic dihedral parameters.
    nlist : type, default hoomd.md.nlist.Cell
        A class (not an instance) of the HOOMD neighbor list
        to use for the pair force.
    nlist_buffer : float, default 0.40
        The buffer value (distance) used by the neighbor list.
    exclusions : list, default ["bond", "1-3"]
        A list of exclusions to use in the neighbor list. The default is to
        exclude bonded and 1-3 interactions.

    Examples
    --------
    For a simple bead-spring model with two bead types A and B, the following
    code can be used:

    ::

        ff = BeadSpring(r_cut=2.5,
                beads={"A": dict(epsilon=1.0, sigma=1.0),
                       "B": dict(epsilon=2.0, sigma=2.0)},
                bonds={"A-A": dict(r0=1.1, k=300), "A-B": dict(r0=1.1, k=300)},
                angles={"A-A-A": dict(t0=2.0, k=200),
                        "A-B-A": dict(t0=2.0, k=200)},
                dihedrals={"A-A-A-A": dict(phi0=0.0, k=100, d=-1, n=1)})

    """

    def __init__(
        self,
        r_cut,
        beads,
        bonds=None,
        angles=None,
        dihedrals=None,
        nlist=hoomd.md.nlist.Cell,
        nlist_buffer=0.40,
        exclusions=["bond", "1-3"],
    ):
        self.beads = beads
        self.bonds = bonds
        self.angles = angles
        self.dihedrals = dihedrals
        self.r_cut = r_cut
        self.nlist = nlist
        self.nlist_buffer = nlist_buffer
        self.exclusions = exclusions
        hoomd_forces = self._create_forcefield()
        super().__init__(hoomd_forces)

    def _create_forcefield(self):
        """Create the hoomd force objects."""
        forces = []
        # Create pair force:
        nlist = self.nlist(buffer=self.nlist_buffer, exclusions=self.exclusions)
        lj = hoomd.md.pair.LJ(nlist=nlist)
        bead_types = [key for key in self.beads]
        all_pairs = list(itertools.combinations_with_replacement(bead_types, 2))
        for pair in all_pairs:
            epsilon0 = self.beads[pair[0]]["epsilon"]
            epsilon1 = self.beads[pair[1]]["epsilon"]
            pair_epsilon = (epsilon0 + epsilon1) / 2

            sigma0 = self.beads[pair[0]]["sigma"]
            sigma1 = self.beads[pair[1]]["sigma"]
            pair_sigma = (sigma0 + sigma1) / 2

            lj.params[pair] = {"epsilon": pair_epsilon, "sigma": pair_sigma}
            lj.r_cut[pair] = self.r_cut
        forces.append(lj)
        # Create bond-stretching force:
        if self.bonds:
            harmonic_bond = hoomd.md.bond.Harmonic()
            for bond_type in self.bonds:
                harmonic_bond.params[bond_type] = self.bonds[bond_type]
            forces.append(harmonic_bond)
        # Create bond-bending force:
        if self.angles:
            harmonic_angle = hoomd.md.angle.Harmonic()
            for angle_type in self.angles:
                harmonic_angle.params[angle_type] = self.angles[angle_type]
            forces.append(harmonic_angle)
        # Create torsion force:
        if self.dihedrals:
            periodic_dihedral = hoomd.md.dihedral.Periodic()
            for dih_type in self.dihedrals:
                periodic_dihedral.params[dih_type] = self.dihedrals[dih_type]
            forces.append(periodic_dihedral)
        return forces


class TableForcefield(BaseHOOMDForcefield):
    """Create a set of hoomd table potentials.

    This class provides an interface for creating hoomd table
    potentials either from arrays of energy and forces, or
    from files storing the tabulated energy and forces.

    In HOOMD-Blue, table potentials are available for:

        * Pairs: `hoomd.md.pair.Table`
        * Bonds: `hoomd.md.bond.Table`
        * Angles: `hoomd.md.angle.Table`
        * Dihedrals: `hoomd.md.dihedral.Table`

    Notes
    -----
    HOOMD table potentials are initialized using arrays of energy and forces.
    It may be most convenient to store tabulated data in files,
    in that case use the `from_files` method.

    Parameters
    ----------
    pairs: dict, optional, default None
    bonds: dict, optional, default None
    angles: dict, optional, default None
    dihedrals: dict, optional, default None
    r_min: float, optional, default None
        Sets the r_min value for hoomd.md.pair.Table parameters.
    r_max : float, optional, default None
        Sets the r cutoff value for hoomd.md.pair.Table parameters.
    nlist : type, default hoomd.md.nlist.Cell
        A class (not an instance) of the HOOMD neighbor list
        to use for the pair force.
    nlist_buffer : float, default 0.40
        The buffer value (distance) used by the neighbor list.
    exclusions : list of str, optional, default ["bond", "1-3"]
        Sets exclusions for hoomd.md.pair.Table neighbor list.

        See documentation for `hoomd.md.nlist <https://hoomd-blue.readthedocs.io/en/v4.2.0/module-md-nlist.html>`_ # noqa: E501

    """

    def __init__(
        self,
        pairs=None,
        bonds=None,
        angles=None,
        dihedrals=None,
        r_min=None,
        r_cut=None,
        nlist=hoomd.md.nlist.Cell,
        nlist_buffer=0.40,
        exclusions=["bond", "1-3"],
    ):
        self.pairs = pairs
        self.bonds = bonds
        self.angles = angles
        self.dihedrals = dihedrals
        self.r_min = r_min
        self.r_cut = r_cut
        self.exclusions = exclusions
        self.nlist = nlist
        self.nlist_buffer = nlist_buffer
        self.bond_width, self.angle_width, self.dih_width = self._check_widths()
        hoomd_forces = self._create_forcefield()
        super().__init__(hoomd_forces)

    @classmethod
    def from_files(
        cls,
        pairs=None,
        bonds=None,
        angles=None,
        dihedrals=None,
        exclusions=["bond", "1-3"],
        nlist=hoomd.md.nlist.Cell,
        nlist_buffer=0.40,
        **kwargs,
    ):
        """Create a table forefield from files.

        Parameters
        ----------
        pairs: dict, optional, default None
            Dictionary with keys of pair type and keys of file path
        bonds: dict, optional, default None
            Dictionary with keys of bond type and keys of file path
        angles: dict, optional, default None
            Dictionary with keys of angle type and keys of file path
        dihedrals: dict, optional, default None
            Dictionary with keys of dihedral type and keys of file path
        ``**kwargs`` : keyword arguments
            Key word arguments passed to `numpy.genfromtxt` or `numpy.load`

        Notes
        -----
        The parameters must use a `{"type": "file_path"}` mapping.

        Following HOOMD conventions, pair types must be given as a `tuple`
        of particles types while bonds, angles and dihedrals
        are given as a `str` of particle types separated by dashes.

        Example
        -------
        .. code-block:: python

            table_forcefield = TableForcefield.from_files(
                pairs = {
                    ("A", "A"): "A_pairs.txt"
                    ("B", "B"): "B_pairs.txt"
                    ("A", "B"): "AB_pairs.txt"
                },
                bonds = {"A-A": "A_bonds.txt", "B-B": "B_bonds.txt"},
                angles = {"A-A-A": "A_angles.txt", "B-B-B": "B_angles.txt"},
            )

        Warning
        -------
        It is assumed that the structure of the files are:
            * Column 1: Independent variable (e.g. distance, length, angle)
            * Column 2: Energy
            * Column 3: Force

        """

        def _load_file(file, **kwargs):
            """Call the correct numpy method."""
            if not os.path.exists(file):
                raise ValueError(f"Unable to load file {file}")
            if file.split(".")[-1] in ["txt", "csv"]:
                return np.genfromtxt(file, **kwargs)
            elif file.split(".")[-1] in ["npy", "npz"]:
                return np.load(file, **kwargs)
            else:
                raise ValueError(
                    "Creating table forcefields from files only supports "
                    "using numpy.genfromtxt() with .txt, and .csv files, "
                    "or using numpy.load() with .npy or npz files."
                )

        # Read pair files
        pair_dict = {}
        pair_r_min = set()
        pair_r_max = set()
        if pairs:
            for pair_type in pairs:
                table = _load_file(pairs[pair_type], **kwargs)
                r = table[:, 0]
                pair_r_min.add(r[0])
                pair_r_max.add(r[-1])
                pair_dict[pair_type] = {}
                pair_dict[pair_type]["U"] = table[:, 1]
                pair_dict[pair_type]["F"] = table[:, 2]
            if len(pair_r_min) != len(pair_r_max) != 1:
                raise ValueError(
                    "All pair files must have the same r-range values"
                )
        # Read bond files
        bond_dict = {}
        if bonds:
            for bond_type in bonds:
                table = _load_file(bonds[bond_type], **kwargs)
                r = table[:, 0]
                r_min = r[0]
                r_max = r[-1]
                bond_dict[bond_type] = {}
                bond_dict[bond_type]["r_min"] = r_min
                bond_dict[bond_type]["r_max"] = r_max
                bond_dict[bond_type]["U"] = table[:, 1]
                bond_dict[bond_type]["F"] = table[:, 2]
        # Read angle files
        angle_dict = {}
        if angles:
            for angle_type in angles:
                table = _load_file(angles[angle_type], **kwargs)
                thetas = table[:, 0]
                if thetas[0] != 0 or not np.allclose(
                    thetas[-1], np.pi, atol=1e-5
                ):
                    raise ValueError(
                        "Angle values must be evenly spaced and "
                        "range from 0 to Pi."
                    )
                angle_dict[angle_type] = {}
                angle_dict[angle_type]["U"] = table[:, 1]
                angle_dict[angle_type]["F"] = table[:, 2]
        # Read dihedral files
        dih_dict = {}
        if dihedrals:
            for dih_type in dihedrals:
                table = _load_file(dihedrals[dih_type], **kwargs)
                thetas = table[:, 0]
                if not np.allclose(
                    thetas[0], -np.pi, atol=1e-5
                ) or not np.allclose(thetas[-1], np.pi, atol=1e-5):
                    raise ValueError(
                        "Dihedral angle values must be evenly spaced and "
                        "range from -Pi to Pi."
                    )
                dih_dict[dih_type] = {}
                dih_dict[dih_type]["U"] = table[:, 1]
                dih_dict[dih_type]["F"] = table[:, 2]

        return cls(
            pairs=pair_dict,
            bonds=bond_dict,
            angles=angle_dict,
            dihedrals=dih_dict,
            r_min=next(iter(pair_r_min)),
            r_cut=next(iter(pair_r_max)),
            exclusions=exclusions,
            nlist=nlist,
            nlist_buffer=nlist_buffer,
        )

    def _create_forcefield(self):
        forces = []
        # Create pair forces
        if self.pairs:
            nlist = self.nlist(
                buffer=self.nlist_buffer, exclusions=self.exclusions
            )
            pair_table = hoomd.md.pair.Table(
                nlist=nlist, default_r_cut=self.r_cut
            )
            for pair_type in self.pairs:
                U = self.pairs[pair_type]["U"]
                F = self.pairs[pair_type]["F"]
                if len(U) != len(F):
                    raise ValueError(
                        "The energy and force arrays are not the same size."
                    )
                pair_table.params[tuple(pair_type)] = {
                    "r_min": self.r_min,
                    "U": U,
                    "F": F,
                }
            forces.append(pair_table)
        # Create bond forces
        if self.bonds:
            bond_table = hoomd.md.bond.Table(width=self.bond_width)
            for bond_type in self.bonds:
                bond_table.params[tuple(bond_type)] = {
                    "r_min": self.bonds[bond_type]["r_min"],
                    "r_max": self.bonds[bond_type]["r_max"],
                    "U": self.bonds[bond_type]["U"],
                    "F": self.bonds[bond_type]["F"],
                }
            forces.append(bond_table)
        # Create angle forces
        if self.angles:
            angle_table = hoomd.md.angle.Table(width=self.angle_width)
            for angle_type in self.angles:
                angle_table.params[angle_type] = {
                    "U": self.angles[angle_type]["U"],
                    "tau": self.angles[angle_type]["F"],
                }
            forces.append(angle_table)
        # Create dihedral forces
        if self.dihedrals:
            dih_table = hoomd.md.dihedral.Table(width=self.dih_width)
            for dih_type in self.dihedrals:
                dih_table.params[dih_type] = {
                    "U": self.dihedrals[dih_type]["U"],
                    "tau": self.dihedrals[dih_type]["F"],
                }
            forces.append(dih_table)
        return forces

    def _check_widths(self):
        """Check number of points for bonds, pairs and angles."""
        bond_width = None
        for bond_type in self.bonds:
            new_width = len(self.bonds[bond_type]["U"])
            if bond_width is None:
                bond_width = new_width
            else:
                if new_width != bond_width:
                    raise ValueError(
                        "All bond types must have the same "
                        "number of points for table energies and forces."
                    )

        angle_width = None
        for angle_type in self.angles:
            new_width = len(self.angles[angle_type]["U"])
            if angle_width is None:
                angle_width = new_width
            else:
                if new_width != angle_width:
                    raise ValueError(
                        "All angle types must have the same "
                        "number of points for table energies and forces."
                    )

        dih_width = None
        for dih_type in self.dihedrals:
            new_width = len(self.dihedrals[dih_type]["U"])
            if dih_width is None:
                dih_width = new_width
            else:
                if new_width != dih_width:
                    raise ValueError(
                        "All dihedral types must have the same "
                        "number of points for table energies and forces."
                    )
        return bond_width, angle_width, dih_width


class EllipsoidForcefield(BaseHOOMDForcefield):
    """A forcefield for modeling anisotropic bead polymers.

    Notes
    -----
    This is designed to be used with `flowermd.library.polymers.EllipsoidChain`
    and uses ghost particles of type "A" and "B" for intra-molecular
    interactions of bonds and two-body angles.
    Ellipsoid centers (type "R") are used in inter-molecular pair interations.

    The set of interactions are:
    1. `hoomd.md.bond.Harmonic`: Models ellipsoid bonds as tip-to-tip bonds
    2. `hoomd.md.angle.Harmonic`: Models angles of two neighboring ellipsoids.
    3. `hoomd.md.pair.aniso.GayBerne`" Model pair interactions between beads.

    Parameters
    ----------
    epsilon : float, required
        energy
    lpar: float, required
        Semi-axis length of the ellipsoid along the major axis.
    lperp : float, required
        Semi-axis length of the ellipsoid along the minor axis.
    r_cut : float, required
        Cut off radius for pair interactions
    angle_k : float, required
        Spring constant in harmonic angle.
    angle_theta0: float, required
        Equilibrium angle between 2 consecutive beads.
    bond_k : float, required
        Spring constant in harmonic bond.
    bond_r0: float, required
        Equilibrium distance between 2 ellipsoid tips.
    nlist : type, default hoomd.md.nlist.Cell
        A class (not an instance) of the HOOMD neighbor list
        to use for the pair force.
    nlist_buffer : float, default 0.40
        The buffer value (distance) used by the neighbor list.

    """

    def __init__(
        self,
        epsilon,
        lpar,
        lperp,
        r_cut,
        angle_k=None,
        angle_theta0=None,
        bond_k=100,
        bond_r0=0.1,
        nlist=hoomd.md.nlist.Cell,
        nlist_buffer=0.40,
    ):
        self.epsilon = epsilon
        self.lperp = lperp
        self.lpar = lpar
        self.r_cut = r_cut
        self.angle_k = angle_k
        self.angle_theta0 = angle_theta0
        self.bond_k = bond_k
        self.bond_r0 = bond_r0
        self.nlist = nlist
        self.nlist_buffer = nlist_buffer
        hoomd_forces = self._create_forcefield()
        super().__init__(hoomd_forces)

    def _create_forcefield(self):
        forces = []
        # Bonds
        bond = hoomd.md.bond.Harmonic()
        bond.params["T-T"] = {"k": self.bond_k, "r0": self.bond_r0}
        bond.params["A-X"] = {"k": 0, "r0": 0}
        forces.append(bond)
        # Angles
        if all([self.angle_k, self.angle_theta0]):
            angle = hoomd.md.angle.Harmonic()
            angle.params["X-A-X"] = {"k": self.angle_k, "t0": self.angle_theta0}
            angle.params["A-X-A"] = {"k": 0, "t0": 0}
            forces.append(angle)
        # Gay-Berne Pairs
        nlist = self.nlist(buffer=self.nlist_buffer, exclusions=["body"])
        gb = hoomd.md.pair.aniso.GayBerne(nlist=nlist, default_r_cut=self.r_cut)
        gb.params[("X", "X")] = {
            "epsilon": self.epsilon,
            "lperp": self.lperp,
            "lpar": self.lpar,
        }
        # Add zero pairs
        for pair in [
            ("R", "R"),
            ("T", "T"),
            ("T", "R"),
            ("A", "A"),
            ("A", "X"),
            ("A", "T"),
            ("A", "R"),
            ("X", "R"),
            ("X", "T"),
        ]:
            gb.params[pair] = {"epsilon": 0.0, "lperp": 0.0, "lpar": 0.0}
            gb.params[pair].r_cut = 0.0
        forces.append(gb)
        return forces


class EllipsoidFF_DPD(BaseHOOMDForcefield):
    """A DPD forcefield on anisotropic rigid bodies.

    Notes
    -----
    This is designed to be used with `flowermd.library.polymers.EllipsoidChainRand`
    and uses ghost particles of type "A" for intra-molecular
    interactions of bonds and two-body angles.
    Ellipsoid centers (type "R") are used in inter-molecular pair interations.
    The hoomd DPD forcefield is being used here with spherical rigid bodies of the flowerMD ellipsoid model for anchor points and orientation vectors to build back-mapping tools.
    Spherical dimensions of lpar = lperp = 0.5 are recommended, since DPD does not consider anisotropy and for mapping to number density.

    The set of interactions are:
    1. `hoomd.md.bond.Harmonic`: Models ellipsoid bonds as tip-to-tip bonds
    2. `hoomd.md.angle.Harmonic`: Models angles of two neighboring ellipsoids.
    3. `hoomd.md.pair.DPD`" Model pair interactions between beads. Does not consider anisotropic shapes.

    Parameters
    ----------
    epsilon : float, required
        energy
    lpar: float, required
        Semi-axis length of the ellipsoid along the major axis.
    lperp : float, required
        Semi-axis length of the ellipsoid along the minor axis.
    A : int, required
        DPD pair-wise drag force coefficient
    gamma : int, required
        DPD pair-wise random force coefficient
    kT : float, required
        Temperature used in pair-wise drag force
    r_cut : float, required
        Cut off radius for pair interactions
    angle_k : float, required
        Spring constant in harmonic angle.
    angle_theta0: float, required
        Equilibrium angle between 2 consecutive beads.
    bond_k : float, required
        Spring constant in harmonic bond.
    bond_r0: float, required
        Equilibrium distance between 2 ellipsoid tips.
    nlist : type, default hoomd.md.nlist.Cell
        A class (not an instance) of the HOOMD neighbor list
        to use for the pair force.
    nlist_buffer : float, default 0.40
        The buffer value (distance) used by the neighbor list.

    """

    def __init__(
        self,
        epsilon,
        lpar,
        lperp,
        A,
        gamma,
        kT,
        r_cut,
        angle_k=None,
        angle_theta0=None,
        bond_k=100,
        bond_r0=1.1,
        nlist=hoomd.md.nlist.Cell,
        nlist_buffer=0.40,
    ):
        self.epsilon = epsilon
        self.lpar = lpar
        self.lperp = lperp
        self.gamma = gamma
        self.A = A
        self.kT = kT
        self.r_cut = r_cut
        self.angle_k = angle_k
        self.angle_theta0 = angle_theta0
        self.bond_k = bond_k
        self.bond_r0 = bond_r0
        self.nlist = nlist
        self.nlist_buffer = nlist_buffer
        hoomd_forces = self._create_forcefield()
        super().__init__(hoomd_forces)

    def _create_forcefield(self):
        forces = []
        # Bonds
        bond = hoomd.md.bond.Harmonic()
        bond.params["T-T"] = {"k": self.bond_k, "r0": self.bond_r0}
        bond.params["A-X"] = {"k": 0, "r0": 0}
        forces.append(bond)
        # Angles
        if all([self.angle_k, self.angle_theta0]):
            angle = hoomd.md.angle.Harmonic()
            angle.params["X-A-X"] = {"k": self.angle_k, "t0": self.angle_theta0}
            angle.params["A-X-A"] = {"k": 0, "t0": 0}
            forces.append(angle)
        # DPD Pairs
        nlist = self.nlist(buffer=self.nlist_buffer, exclusions=["body"])
        dpd = hoomd.md.pair.DPD(
            nlist=nlist, kT=self.kT, default_r_cut=self.r_cut
        )
        dpd.params[("X", "X")] = {"A": self.A, "gamma": self.gamma}
        # Add zero pairs
        for pair in [
            ("R", "R"),
            ("T", "T"),
            ("T", "R"),
            ("A", "A"),
            ("A", "X"),
            ("A", "T"),
            ("A", "R"),
            ("X", "R"),
            ("X", "T"),
        ]:
            dpd.params[pair] = {"A": 0, "gamma": 0.1}
            dpd.params[pair].r_cut = 0.0
        forces.append(dpd)
        return forces


class DPD(BaseHOOMDForcefield):
    """A DPD forcefield to use with bead-spring systems.

    Notes
    -----
    This is designed to be used with `flowermd.library.polymers.LJChain`

    The set of interactions are:
    1. `hoomd.md.pair.DPD`
    2. `hoomd.md.bond.Harmonic`
    3. `hoomd.md.angle.Harmonic` (optional)
    4. `hoomd.md.dihedral.Periodic` (optional)

    Parameters
    ----------
    A : int, required
        DPD pair-wise drag force coefficient
    gamma : int, required
        DPD pair-wise random force coefficient
    kT : float, required
        Temperature used in pair-wise drag force
    r_cut : float, required
        Cut off radius for pair interactions
    beads : list, required
        A dictionary of string bead types.
    bonds : dict, default None
        A dictionary of bond types separated by a dash. Each bond type should
        be a dictionary with the keys "r0" and "k" that correspond to the
        harmonic bond parameters.
    angles : dict, default None
        A dictionary of angle types separated by a dash. Each angle type should
        be a dictionary with the keys "t0" and "k" that correspond to the
        harmonic angle parameters.
    dihedrals : dict, default None
        A dictionary of dihedral types separated by a dash. Each dihedral type
        should be a dictionary with the keys "phi0", "k", "d", and "n" that
        correspond to the periodic dihedral parameters.
    nlist : type, default hoomd.md.nlist.Cell
        A class (not an instance) of the HOOMD neighbor list
        to use for the pair force.
    nlist_buffer : float, default 0.40
        The buffer value (distance) used by the neighbor list.
    exclusions : list, default ["bond"]
        A list of exclusions to use in the neighbor list.

    Examples
    --------
    For a simple bead-spring model with two bead types A and B, the following
    code can be used:

    ::

        ff = BeadSpring(r_cut=2.5,
                beads=["A","B"],
                bonds={"A-A": dict(r0=1.1, k=300), "A-B": dict(r0=1.1, k=300)},
                angles={"A-A-A": dict(t0=2.0, k=200),
                        "A-B-A": dict(t0=2.0, k=200)},
                dihedrals={"A-A-A-A": dict(phi0=0.0, k=100, d=-1, n=1)})

    """

    def __init__(
        self,
        A,
        gamma,
        kT,
        r_cut,
        beads,
        bonds=None,
        angles=None,
        dihedrals=None,
        nlist=hoomd.md.nlist.Cell,
        nlist_buffer=0.40,
        exclusions=["bond"],
    ):
        self.A = A
        self.gamma = gamma
        self.kT = kT
        self.r_cut = r_cut
        self.beads = beads
        self.bonds = bonds
        self.angles = angles
        self.dihedrals = dihedrals
        self.nlist = nlist
        self.nlist_buffer = nlist_buffer
        self.exclusions = exclusions
        hoomd_forces = self._create_forcefield()
        super().__init__(hoomd_forces)

    def _create_forcefield(self):
        forces = []
        nlist = self.nlist(buffer=self.nlist_buffer, exclusions=self.exclusions)
        all_pairs = list(itertools.combinations_with_replacement(self.beads, 2))
        dpd = hoomd.md.pair.DPD(
            nlist=nlist, kT=self.kT, default_r_cut=self.r_cut
        )
        for pair in all_pairs:
            dpd.params[pair] = {"A": self.A, "gamma": self.gamma}
        forces.append(dpd)
        if self.bonds:
            harmonic_bond = hoomd.md.bond.Harmonic()
            for bond_type in self.bonds:
                harmonic_bond.params[bond_type] = self.bonds[bond_type]
            forces.append(harmonic_bond)
        if self.angles:
            harmonic_angle = hoomd.md.angle.Harmonic()
            for angle_type in self.angles:
                harmonic_angle.params[angle_type] = self.angles[angle_type]
            forces.append(harmonic_angle)
        if self.dihedrals:
            periodic_dihedral = hoomd.md.dihedral.Periodic()
            for dih_type in self.dihedrals:
                periodic_dihedral.params[dih_type] = self.dihedrals[dih_type]
            forces.append(periodic_dihedral)
        return forces
