"""System class for arranging Molecules into a box."""

import pickle
import warnings
from abc import ABC, abstractmethod
from contextlib import contextmanager

import gsd
import mbuild as mb
import numpy as np
import unyt as u
from gmso.external import from_mbuild, to_gsd_snapshot, to_hoomd_forcefield
from gmso.external.convert_hoomd import get_cell_nlist
from gmso.parameterization import apply

from flowermd.base.forcefield import BaseHOOMDForcefield, BaseXMLForcefield
from flowermd.base.molecule import Molecule
from flowermd.internal import check_return_iterable, validate_ref_value
from flowermd.internal.exceptions import ForceFieldError, MoleculeLoadError
from flowermd.utils import (
    get_target_box_mass_density,
    get_target_box_number_density,
    label_sites,
    site_order,
)


def _is_template_count_pair(obj):
    """Return True if ``obj`` is a ``(template, count)`` specification."""
    return (
        isinstance(obj, tuple)
        and len(obj) == 2
        and isinstance(obj[1], (int, np.integer))
    )


def _mass_in_amu(mass):
    """Convert a scalar or unyt mass value to a float in amu."""
    if mass is None:
        return np.nan
    if hasattr(mass, "to_value"):
        return float(mass.to_value("amu"))
    return float(mass)


def _extract_compound_arrays(template):
    """Extract flat SoA arrays from a Compound, Molecule, or array dict."""
    if isinstance(template, dict):
        return template
    if isinstance(template, Molecule):
        specs = template._template_specs()
        total_mols = sum(c for _, c in specs)
        if total_mols != 1:
            raise ValueError(
                "Template Molecule in a (template, count) pair must contain "
                f"exactly 1 prototype molecule, got {total_mols}."
            )
        comp = specs[0][0]
    elif isinstance(template, mb.Compound):
        comp = template
    else:
        raise MoleculeLoadError(
            msg=f"Unsupported template type {type(template)}. "
            "Expected mb.Compound, flowermd.Molecule, or array dict."
        )

    if hasattr(comp, "to_arrays"):
        arrs = comp.to_arrays()
        masses = arrs["masses"].copy()
        if np.any(np.isnan(masses)):
            for i, p in enumerate(comp.particles()):
                if np.isnan(masses[i]):
                    m = getattr(p, "mass", None)
                    if m is not None:
                        masses[i] = _mass_in_amu(m)
            arrs = dict(arrs)
            arrs["masses"] = masses
        return arrs

    particles = list(comp.particles())
    n = len(particles)
    positions = np.empty((n, 3), dtype=np.float64)
    name_ids = np.empty(n, dtype=np.int32)
    elements = np.zeros(n, dtype=np.uint8)
    charges = np.zeros(n, dtype=np.float32)
    masses = np.full(n, np.nan, dtype=np.float32)

    names = []
    name_to_id = {}
    idx_map = {}
    for i, p in enumerate(particles):
        idx_map[p] = i
        positions[i] = p._pos
        nid = name_to_id.get(p.name)
        if nid is None:
            nid = len(names)
            name_to_id[p.name] = nid
            names.append(p.name)
        name_ids[i] = nid
        el = p.element
        if el is not None:
            z = getattr(el, "atomic_number", 0) or 0
            if 0 < z < 256:
                elements[i] = z
            if getattr(el, "mass", None) is not None:
                masses[i] = _mass_in_amu(el.mass)
        if np.isnan(masses[i]) and getattr(p, "mass", None) is not None:
            masses[i] = _mass_in_amu(p.mass)
        if p.charge:
            charges[i] = float(p.charge)

    bond_pairs = [
        (idx_map[b[0]], idx_map[b[1]])
        for b in comp.bonds()
        if b[0] in idx_map and b[1] in idx_map
    ]
    bonds = (
        np.asarray(bond_pairs, dtype=np.int32)
        if bond_pairs
        else np.empty((0, 2), dtype=np.int32)
    )
    return {
        "positions": positions,
        "names": names,
        "name_ids": name_ids,
        "elements": elements,
        "charges": charges,
        "masses": masses,
        "bonds": bonds,
        "box": comp.box,
    }


def _template_n_particles(tmpl):
    """Return the number of particles in a Compound or array dict template."""
    if isinstance(tmpl, dict):
        return len(tmpl["name_ids"])
    return tmpl.n_particles


def _template_mass(tmpl):
    """Return the mass in amu of a Compound or array dict template."""
    if isinstance(tmpl, dict):
        return float(np.nansum(tmpl["masses"]))
    return float(tmpl.mass)


class System(ABC):
    """
    Base class from which other systems inherit.

    System class is used to create a system of molecules and arrange them into
    a box. If a force field is provided, the system will be parameterized.
    Two important properties of the system are `hoomd_snapshot`, which is the
    snapshot of the system in HOOMD format, and `hoomd_forcefield`, which is
    the list of HOOMD forces. These properties will be used to initialize the
    simulation object later.

    System class is used to create a system of molecules and arrange them into
    a box. If a force field is provided, the system will be parameterized.
    Two important properties of the system are `hoomd_snapshot`, which is the
    snapshot of the system in HOOMD format, and `hoomd_forcefield`, which is
    the list of HOOMD forces. These properties will be used to initialize the
    simulation object later.

    Parameters
    ----------
    molecules : flowermd.Molecule or a list of Molecule objects, required
        The molecules to be placed in the system.
    base_units : dict, optional
        Dictionary of base units to use for scaling.
        Dictionary keys are "length", "mass", and "energy". Values should be an
        unyt array of the desired base unit.
    kwargs
        See classes that inherit from System for kwargs

    Warnings
    --------
    The ``force_field`` parameter in ``System`` class must be initialized
    from the pre-defined force field classes in
    ``flowermd.library.forcefields`` module that are based on xml-based
    force fields.

    Forcefields defined as a list of `Hoomd.md.force.Force
    <https://hoomd-blue.readthedocs.io/en/stable/module-md-force.html>`_ objects
    must be directly passed to the ``flowermd.Simulation`` class.
    Please refer to the ``Simulation`` class documentation for more details.


    """

    def __init__(
        self,
        molecules,
        base_units: dict = None,  # noqa: RUF013
        **kwargs,
    ):
        if _is_template_count_pair(molecules):
            self._molecules = [molecules]
        else:
            self._molecules = check_return_iterable(molecules)
        first_mol = self._molecules[0]
        if _is_template_count_pair(first_mol):
            self.identify_connections = getattr(
                first_mol[0], "identify_connections", True
            )
        else:
            self.identify_connections = getattr(
                first_mol, "identify_connections", True
            )
        self._template_specs = []
        self._all_molecules_cache = None
        self._system = None
        self.gmso_system = None
        # a copy: System fills in the reference values it derives
        self._reference_values = (base_units or {}).copy()
        self._hoomd_snapshot = None
        self._hoomd_forcefield = []
        self._gmso_forcefields_dict = {}
        # Reference values used when last writing snapshot and forcefields
        self._ff_refs = {}
        self._snap_refs = {}
        self._ff_kwargs = {}
        self.auto_scale = False

        # Collecting all molecules without eager Compound cloning
        self.n_mol_types = 0
        self._mol_type_counts = []
        self._mol_type_idx_cache = None
        for mol_item in self._molecules:
            if _is_template_count_pair(mol_item):
                tmpl_obj, count = mol_item[0], int(mol_item[1])
                if isinstance(tmpl_obj, Molecule):
                    specs = tmpl_obj._template_specs()
                    total_mols = sum(c for _, c in specs)
                    if total_mols != 1:
                        raise ValueError(
                            "Template Molecule in a (template, count) pair must "
                            f"contain exactly 1 prototype molecule, got {total_mols}."
                        )
                    proto = specs[0][0]
                    self._template_specs.append((proto, count))
                    self._mol_type_counts.append(
                        (self.n_mol_types, proto.n_particles * count)
                    )
                    self._register_molecule_forcefield(tmpl_obj)
                elif isinstance(tmpl_obj, (mb.Compound, dict)):
                    self._template_specs.append((tmpl_obj, count))
                    self._mol_type_counts.append(
                        (
                            self.n_mol_types,
                            _template_n_particles(tmpl_obj) * count,
                        )
                    )
                else:
                    raise MoleculeLoadError(
                        msg=f"Unsupported template type {type(tmpl_obj)}. "
                        "Expected mb.Compound, flowermd.Molecule, or array dict."
                    )
                self.n_mol_types += 1
            elif isinstance(mol_item, Molecule):
                self._mol_type_counts.append(
                    (self.n_mol_types, mol_item.n_particles)
                )
                self._template_specs.extend(mol_item._template_specs())
                self._register_molecule_forcefield(mol_item)
                self.n_mol_types += 1
            elif isinstance(mol_item, mb.Compound):
                mol_item.name = str(self.n_mol_types)
                self._template_specs.append((mol_item, 1))
                self._mol_type_counts.append(
                    (self.n_mol_types, mol_item.n_particles)
                )
                self.n_mol_types += 1
            elif isinstance(mol_item, list):
                for sub_mol in mol_item:
                    if isinstance(sub_mol, mb.Compound):
                        sub_mol.name = str(self.n_mol_types)
                        self._template_specs.append((sub_mol, 1))
                        self._mol_type_counts.append(
                            (self.n_mol_types, sub_mol.n_particles)
                        )
                    else:
                        raise MoleculeLoadError(
                            msg=f"Unsupported compound type {type(sub_mol)}. "
                            f"Supported compound types are: "
                            f"{mb.Compound!s}"
                        )
                self.n_mol_types += 1

        # Create system and GMSO topology
        self._system = self._build_system(**kwargs)
        if self.gmso_system is None:
            self.gmso_system = self._convert_to_gmso()

    def _register_molecule_forcefield(self, mol_item):
        """Register forcefield attached to a Molecule instance."""
        if not mol_item.force_field:
            return
        if isinstance(mol_item.force_field, BaseHOOMDForcefield):
            self._hoomd_forcefield.extend(mol_item.force_field.hoomd_forces)
        elif isinstance(mol_item.force_field, BaseXMLForcefield):
            self._gmso_forcefields_dict[str(self.n_mol_types)] = (
                mol_item.force_field.gmso_ff
            )
        elif isinstance(mol_item.force_field, list):
            self._hoomd_forcefield.extend(mol_item.force_field)

    @property
    def _mol_type_idx(self):
        """Per-site molecule type index list, materialized lazily."""
        if self._mol_type_idx_cache is None:
            idx_list = []
            for mol_type, n_part in self._mol_type_counts:
                idx_list.extend([mol_type] * n_part)
            self._mol_type_idx_cache = idx_list
        return self._mol_type_idx_cache

    @_mol_type_idx.setter
    def _mol_type_idx(self, value):
        self._mol_type_idx_cache = value

    @property
    def all_molecules(self):
        """List of materialized mBuild Compound instances in the system."""
        if self._all_molecules_cache is None:
            mols = []
            for mol_item in self._molecules:
                if _is_template_count_pair(mol_item):
                    tmpl_obj, count = mol_item[0], int(mol_item[1])
                    if isinstance(tmpl_obj, Molecule):
                        proto = tmpl_obj.molecules[0]
                    elif isinstance(tmpl_obj, mb.Compound):
                        proto = tmpl_obj
                    else:
                        raise TypeError(
                            "Cannot materialize mb.Compound instances from a "
                            f"{type(tmpl_obj).__name__} template."
                        )
                    if count > 0:
                        mols.append(proto)
                        for _ in range(count - 1):
                            mols.append(mb.clone(proto))
                elif isinstance(mol_item, Molecule):
                    mols.extend(mol_item.molecules)
                elif isinstance(mol_item, mb.Compound):
                    mols.append(mol_item)
                elif isinstance(mol_item, list):
                    mols.extend(mol_item)
            self._all_molecules_cache = mols
        return self._all_molecules_cache

    @all_molecules.setter
    def all_molecules(self, value):
        self._all_molecules_cache = value

    @property
    def system(self):
        """The mBuild Compound representation of the system, built lazily if needed."""
        if self._system is None and self.gmso_system is not None:
            comp = mb.Compound()
            comp.add(self.all_molecules)
            if hasattr(self.gmso_system, "positions"):
                pos = self.gmso_system.positions
                if hasattr(pos, "to_value"):
                    pos = pos.to_value("nm")
                comp.xyz = pos
            if self.gmso_system.box is not None:
                comp.box = mb.Box(
                    lengths=self.gmso_system.box.lengths.to_value("nm"),
                    angles=self.gmso_system.box.angles.to_value("degree"),
                )
            self._system = comp
        return self._system

    @system.setter
    def system(self, value):
        self._system = value

    @abstractmethod
    def _build_system(self):
        """Abstract method to arrange molecules into a box."""

    @property
    def n_molecules(self):
        """Total number of molecules in the system."""
        if self._template_specs:
            return sum(count for _, count in self._template_specs)
        return len(self.all_molecules)

    @property
    def n_particles(self):
        """Total number of particles in the system."""
        if self.gmso_system is not None:
            return self.gmso_system.n_sites
        if self._template_specs:
            return sum(
                _template_n_particles(tmpl) * count
                for tmpl, count in self._template_specs
            )
        return sum(mol.n_particles for mol in self.all_molecules)

    @property
    def mass(self):
        """Total mass of the system in amu."""
        if self.gmso_system is not None:
            if hasattr(self.gmso_system, "masses"):
                masses = self.gmso_system.masses
                if hasattr(masses, "to_value"):
                    masses = masses.to_value("amu")
                return float(np.nansum(masses)) * u.Unit("amu")
            return sum(site.mass.to("amu") for site in self.gmso_system.sites)
        if self._template_specs:
            total = sum(
                _template_mass(tmpl) * count
                for tmpl, count in self._template_specs
            )
            return total * u.Unit("amu")
        return sum(mol.mass * u.Unit("amu") for mol in self.all_molecules)

    @property
    def net_charge(self):
        """Net charge of the system."""
        return sum(
            site.charge if site.charge else 0 for site in self.gmso_system.sites
        )

    @property
    def box(self):
        """The box of the system."""
        if self._system is not None:
            return self._system.box
        if self.gmso_system is not None and self.gmso_system.box is not None:
            return mb.Box(
                lengths=self.gmso_system.box.lengths.to_value("nm"),
                angles=self.gmso_system.box.angles.to_value("degree"),
            )
        return None

    @property
    def reference_length(self):
        """The reference length and unit of the system.

        If `auto_scale` is set to True, this is the length factor that is used
        to scale the system to reduced units. If `auto_scale` is set to False,
        the default value is 1.0 with the unit of nm.

        """
        return self._reference_values.get("length", None)

    @property
    def reference_mass(self):
        """The reference mass and unit of the system.

        If `auto_scale` is set to True, this is the mass factor that is used
        to scale the system to reduced units. If `auto_scale` is set to False,
        the default value is 1.0 with the unit of amu.

        """
        return self._reference_values.get("mass", None)

    @property
    def reference_energy(self):
        """The reference energy and unit of the system.

        If `auto_scale` is set to True, this is the energy factor that is used
        to scale the system to reduced units. If `auto_scale` is set to False,
        the default value is 1.0 with the unit of kJ/mol.
        """
        return self._reference_values.get("energy", None)

    @property
    def reference_values(self):
        """The reference values of the system in form of a dictionary."""
        return self._reference_values

    @reference_length.setter
    def reference_length(self, length):
        """Set the reference length of the system along with a unit of length.

        Parameters
        ----------
        length : string or unyt.unyt_quantity, required
            The reference length of the system.
            It can be provided in the following forms:
            1) A string with the format of "value unit", for example "1 nm".
            2) A unyt.unyt_quantity object with the correct dimension. For
            example, unyt.unyt_quantity(1, "nm").

        """
        if self.auto_scale:
            warnings.warn(
                "`auto_scale` was set to True for this system. "
                "Setting reference length manually disables auto "
                "scaling."
            )
        validated_length = validate_ref_value(length, u.dimensions.length)
        self._reference_values["length"] = validated_length

    @reference_energy.setter
    def reference_energy(self, energy):
        """Set the reference energy of the system along with a unit of energy.

        Parameters
        ----------
        energy : string or unyt.unyt_quantity, required
            The reference energy of the system.
            It can be provided in the following forms:
            1) A string with the format of "value unit", for example "1 kJ/mol".
            2) A unyt.unyt_quantity object with the correct dimension. For
            example, unyt.unyt_quantity(1, "kJ/mol").

        """
        if self.auto_scale:
            warnings.warn(
                "`auto_scale` was set to True for this system. "
                "Setting reference energy manually disables auto "
                "scaling."
            )
        validated_energy = validate_ref_value(energy, u.dimensions.energy)
        self._reference_values["energy"] = validated_energy

    @reference_mass.setter
    def reference_mass(self, mass):
        """Set the reference mass of the system along with a unit of mass.

        Parameters
        ----------
        mass : string or unyt.unyt_quantity, required
            The reference mass of the system.
            It can be provided in the following forms:
            1) A string with the format of "value unit", for example "1 amu".
            2) A unyt.unyt_quantity object with the correct dimension. For
            example, unyt.unyt_quantity(1, "amu").

        """
        if self.auto_scale:
            warnings.warn(
                "`auto_scale` was set to True for this system. "
                "Setting reference mass manually disables auto "
                "scaling."
            )
        validated_mass = validate_ref_value(mass, u.dimensions.mass)
        self._reference_values["mass"] = validated_mass

    @reference_values.setter
    def reference_values(self, ref_value_dict):
        """Set all the reference values of the system at once as a dictionary.

        Parameters
        ----------
        ref_value_dict : dict, required
            A dictionary of reference values. The keys of the dictionary must
            be "length", "mass", and "energy". The values of the dictionary
            should follow the same format as the values of the reference
            length, mass, and energy.

        """
        if self.auto_scale:
            warnings.warn(
                "`auto_scale` was set to True for this system. "
                "Setting reference values manually disables auto "
                "scaling."
            )

        ref_keys = ["length", "mass", "energy"]
        for k in ref_keys:
            if k not in ref_value_dict:
                raise ValueError(f"Missing reference for {k}.")
            self.__setattr__(f"reference_{k}", ref_value_dict[k])

    @property
    def hoomd_snapshot(self):
        """The snapshot of the system in form of a HOOMD snapshot."""
        if self._snap_refs != self.reference_values:
            self._hoomd_snapshot = self._create_hoomd_snapshot()
        if self._hoomd_snapshot is None:  # Hasn't been created yet
            self._hoomd_snapshot = self._create_hoomd_snapshot()
        return self._hoomd_snapshot

    @property
    def hoomd_forcefield(self):
        """List of HOOMD forces."""
        if (
            self._ff_refs != self.reference_values
            and self._gmso_forcefields_dict
        ):
            self._hoomd_forcefield = self._create_hoomd_forcefield(
                **self._ff_kwargs
            )
        return self._hoomd_forcefield

    def remove_hydrogens(self):
        """Call this method to remove hydrogen atoms from the system.

        The masses and charges of the hydrogens are absorbed into
        the heavy atoms they were bonded to.

        """
        # Try by element first:
        hydrogens = [
            site
            for site in self.gmso_system.sites
            if site.element.atomic_number == 1
        ]
        # If none found by element; try by mass
        if len(hydrogens) == 0:
            hydrogens = [
                site
                for site in self.gmso_system.sites
                if site.mass.to("amu").value == 1.008
            ]
            if len(hydrogens) == 0:
                warnings.warn(
                    "Hydrogen atoms could not be found by element or mass"
                )
        for h in hydrogens:
            # Find bond and other site in bond, add mass and charge
            for bond in self.gmso_system.iter_connections_by_site(
                site=h, connections=["bonds"]
            ):
                for site in bond.connection_members:
                    if site is not h:
                        site.mass += h.mass
                        site.charge += h.charge
            self.gmso_system.remove_site(site=h)
        # If a snapshot was already made, need to re-create it w/o hydrogens
        if self._hoomd_snapshot:
            self._create_hoomd_snapshot()

    def _scale_charges(self):
        """Scale charges to net zero.

        If the net charge does not sum to zero after applying the forcefield,
        this method equally shifts negative charges and positive charges
        across all particles to reach a net charge of zero.

        """
        charges = np.array(
            [
                site.charge if site.charge else 0
                for site in self.gmso_system.sites
            ]
        )
        net_charge = sum(charges)
        abs_charge = sum(abs(charges))
        if abs_charge != 0:
            for site in self.gmso_system.sites:
                site.charge -= abs(
                    site.charge if site.charge else 0 * u.Unit("C")
                ) * (net_charge / abs_charge)

    def pickle_forcefield(self, file_path="forcefield.pickle"):
        """Pickle the list of HOOMD forces.

        This method useful for saving the Hoomd force objects
        generated by System.apply_forcefield() which can then
        be used to initialize a Simulation at a later time.

        Parameters
        ----------
        file_path : str, default "forcefield.pickle"
            The path to save the pickle file to.

        """
        if not self.hoomd_forcefield:
            raise ValueError(
                "A forcefield has not yet been applied. "
                "See System.apply_forcefield()"
            )
        f = open(file_path, "wb")
        pickle.dump(self.hoomd_forcefield, f)

    def to_gsd(self, file_name):
        """Write the system's `hoomd_snapshot` to a GSD file."""
        with gsd.hoomd.open(file_name, "w") as traj:
            traj.append(self.hoomd_snapshot)

    def _convert_to_gmso(self):
        """Convert the mbuild system to a gmso system."""
        topology = from_mbuild(self.system)
        if self.identify_connections:
            topology.identify_connections()
        return topology

    def _create_hoomd_forcefield(self, r_cut, kT, nlist, pppm_kwargs):
        """Create a list of HOOMD forces."""
        force_list = []
        with _check_each_potential_once():
            ff, refs = to_hoomd_forcefield(  # noqa: RUF059
                top=self.gmso_system,
                r_cut=r_cut,
                kT=kT,
                nlist=nlist,
                pppm_kwargs=pppm_kwargs,
                auto_scale=False,
                base_units=(
                    self._reference_values if self._reference_values else None
                ),
            )
        for force in ff:
            force_list.extend(ff[force])
        self._ff_refs = self._reference_values.copy()
        return force_list

    def _create_hoomd_snapshot(self):
        """Create a HOOMD snapshot."""
        snap, refs = to_gsd_snapshot(  # noqa: RUF059
            top=self.gmso_system,
            auto_scale=False,
            base_units=(
                self._reference_values if self._reference_values else None
            ),
        )
        self._snap_refs = self._reference_values.copy()
        return snap

    def _validate_forcefield(self, input_forcefield):
        if input_forcefield is None and not self._gmso_forcefields_dict:
            raise ForceFieldError(
                "Forcefield is not provided. Valid forcefield "
                "must be provided either during Molecule "
                "initialization or when calling the "
                "`apply_forcefield` method of the System "
                "class."
            )

        if input_forcefield and self._gmso_forcefields_dict:
            raise ForceFieldError(
                "Forcefield is provided both during Molecule "
                "initialization and when calling the "
                "`apply_forcefield` method of the System "
                "class. Please provide the forcefield only "
                "once."
            )

        if input_forcefield:
            _force_field = check_return_iterable(input_forcefield)
            if not all(
                isinstance(ff, (BaseHOOMDForcefield, BaseXMLForcefield))
                for ff in _force_field
            ):
                raise ForceFieldError(
                    "Forcefield must be an instance of either "
                    " `BaseHOOMDForcefield` or "
                    "`BaseXMLForcefield`. \n"
                    "Please check "
                    "`flowermd.library.forcefields` for "
                    "examples of supported forcefields."
                )
            # Collecting all force-fields into a dict with mol_type index as key
            for i in range(self.n_mol_types):
                if not self._gmso_forcefields_dict.get(str(i)):
                    if i < len(_force_field):
                        # if there is a ff for each molecule type
                        ff_index = i
                    else:
                        # if there is only one ff for all molecule types
                        ff_index = 0
                    self._gmso_forcefields_dict[str(i)] = _force_field[
                        ff_index
                    ].gmso_ff

    def _assign_site_mol_type_idx(self):
        """Assign molecule type index to the gmso sites."""
        for i, site in enumerate(self.gmso_system.sites):
            site.group = str(self._mol_type_idx[i])

    def apply_forcefield(
        self,
        r_cut,
        force_field=None,
        kT=None,
        auto_scale=False,
        scale_charges=False,
        remove_charges=False,
        remove_hydrogens=False,
        pppm_resolution=(8, 8, 8),
        pppm_order=4,
        nlist=None,
        speedup_by_moltag=True,
        speedup_by_molgraph=False,
    ):
        """Apply the forcefield to the system.

        Parameters
        ----------
        r_cut : float, required
            The cutoff radius for the Lennard-Jones interactions.
        force_field : flowermd.ForceField or a list of ForceField objects, default=None
            The force field to be applied to the system for parameterization.
            If a list of force fields is provided, the length of the list must
            be equal to the number of molecule types in the system.
        auto_scale : bool, default=False
            Set to true to use reduced simulation units.
            distance, mass, and energy are scaled by the largest value
            present in the system for each.
        scale_charges : bool, default False
            Set to true to scale charges to net zero.
        remove_charges : bool, default False
            Set to true to remove charges from the system.
        remove_hydrogens : bool, default False
            Set to true to remove hydrogen atoms from the system.
            The masses and charges of the hydrogens are absorbed into
            the heavy atoms they were bonded to.
        pppm_resolution : tuple, default=(8, 8, 8)
            The resolution used in
            `hoomd.md.long_range.pppm.make_pppm_coulomb_force` representing
            number of grid points in the x, y, and z directions.
        ppmp_order : int, default=4
            The order used in
            `hoomd.md.long_range.pppm.make_pppm_coulomb_force` representing
            number of grid points in each direction to assign charges to.
        nlist : hoomd.md.nlist.Neighborlist, default None
            Neighborlist instance for simulation cell.
            If None, a cell nlist will be created by default using the
            exclusions set by the foyer/GMSO forcefield, and the
            forcefield's ``nlist_buffer`` if it has one.
            see gmso.externl.convert_hoomd.py
        speedup_by_molgraph: bool, optional, default=False
            A flag to determine whether or not to search the system for repeated disconnected
            structures, otherwise known as molecules and type each molecule only once.
            This option will be usefult to handle systems with many repeated small molecules,
            but may slow down system with large molecule, e.g., monolayer.
        speedup_by_moltag : bool, optional, default=False
            A flag to determine whether or not to look at the compound name to try to parameterize
            each molecule only once. This option requires that the names are correctly set for
            each kind of 'unique' molecule in the system. For example, a polydisperse system
            should have different molecule names for each polymer + length combination.

        """
        self.auto_scale = auto_scale
        self._validate_forcefield(force_field)

        import gmso

        if not isinstance(self.gmso_system, gmso.Topology):
            self.gmso_system = from_mbuild(self.system)
            if self.identify_connections:
                self.gmso_system.identify_connections()

        if self._gmso_forcefields_dict:
            # assign names to all the gmso sites based on mol_type to
            # match the keys in self._gmso_forcefields_dict before applying ff
            self._assign_site_mol_type_idx()
        self.gmso_system = apply(
            self.gmso_system,
            self._gmso_forcefields_dict,
            match_ff_by="group",
            identify_connections=self.identify_connections,
            speedup_by_moltag=speedup_by_moltag,
            speedup_by_molgraph=speedup_by_molgraph,
        )
        # GMSO keeps each force field's 1-4 scaling per molecule but builds
        # the snapshot's 1-4 pair lists, in O(N^2) time, from the global
        # scaling (0.5 unless set). Without 1-4 pairs in any molecule (as in
        # the all-atom DPD force fields), set the global scaling to match.
        per_molecule = list(self.gmso_system.molecule_scaling_factors.values())
        if per_molecule and not np.any(per_molecule):
            self.gmso_system.set_lj_scale([0.0, 0.0, 0.0])
            self.gmso_system.set_electrostatics_scale([0.0, 0.0, 0.0])

        if remove_charges:
            for site in self.gmso_system.sites:
                site.charge = 0

        if scale_charges and not remove_charges:
            self._scale_charges()

        site_params = self.gmso_system.sites[0].atom_type.parameters
        if not self._reference_values and "epsilon" not in site_params:
            # No Lennard-Jones (e.g. DPD only): nothing to infer units from,
            # so use the force field's own units.
            if self.auto_scale:
                warnings.warn(
                    "auto_scale needs Lennard-Jones atom types; using units "
                    "of kJ/mol, nm and amu instead."
                )
            self._reference_values.update(
                energy=1 * u.Unit("kJ/mol"), length=1 * u.nm, mass=1 * u.amu
            )
        if not self._reference_values:
            epsilons = [
                s.atom_type.parameters["epsilon"]
                for s in self.gmso_system.sites
            ]
            sigmas = [
                s.atom_type.parameters["sigma"] for s in self.gmso_system.sites
            ]
            masses = [s.mass for s in self.gmso_system.sites]

            energy_scale = np.max(epsilons) if self.auto_scale else 1.0
            length_scale = np.max(sigmas) if self.auto_scale else 1.0
            mass_scale = np.max(masses) if self.auto_scale else 1.0

            self._reference_values["energy"] = (
                energy_scale * epsilons[0].unit_array
            )
            self._reference_values["length"] = (
                length_scale * sigmas[0].unit_array
            )
            self._reference_values["mass"] = mass_scale * masses[0].unit_array

        if remove_hydrogens:
            self.remove_hydrogens()

        buffer = getattr(force_field, "nlist_buffer", None)
        if nlist is None and buffer is not None:
            nlist = get_cell_nlist(self.gmso_system, buffer=buffer)
        pppm_kwargs = {"resolution": pppm_resolution, "order": pppm_order}
        self._ff_kwargs = {
            "r_cut": r_cut,
            "kT": kT,
            "nlist": nlist,
            "pppm_kwargs": pppm_kwargs,
        }
        self._hoomd_forcefield = self._create_hoomd_forcefield(
            r_cut=r_cut, kT=kT, nlist=nlist, pppm_kwargs=pppm_kwargs
        )
        self._hoomd_snapshot = self._create_hoomd_snapshot()

    def update_positions(self, snapshot):
        """Push wrapped positions from a HOOMD snapshot onto system.all_molecules
        (mb.Compound.xyz) and system.gmso_system (gmso.Site.position).
        """
        positions = np.asarray(snapshot.particles.position, dtype=float)
        if not self._check_wrapped_positions(
            positions, snapshot.configuration.box
        ):
            raise ValueError(
                "Snapshot positions are not wrapped into the primary box image [-L/2, L/2)."
            )

        if self._all_molecules_cache is None:
            if self.n_particles != positions.shape[0]:
                raise ValueError(
                    f"Total particle count mismatch: molecules have "
                    f"{self.n_particles} beads, positions array has {positions.shape[0]}."
                )
            self._update_gmso_positions(positions=positions)
            return

        molecules = self.all_molecules
        n_particles = np.array([mol.n_particles for mol in molecules])
        if n_particles.sum() != positions.shape[0]:
            raise ValueError(
                f"Total particle count mismatch: molecules have "
                f"{n_particles.sum()} beads, positions array has {positions.shape[0]}."
            )

        self._update_gmso_positions(positions=positions)
        bounds = np.concatenate([[0], np.cumsum(n_particles)])
        for mol, start, end in zip(molecules, bounds[:-1], bounds[1:]):
            mol.xyz = positions[start:end]

    def _update_gmso_positions(self, positions, unit=u.nm):
        """Vectorized position update for a gmso.Topology."""
        gmso_system = self.gmso_system
        if gmso_system.n_sites != positions.shape[0]:
            raise ValueError(
                f"Site count mismatch: topology has {gmso_system.n_sites} sites, "
                f"positions array has {positions.shape[0]}."
            )
        unit = (
            self.reference_length if self.reference_length is not None else unit
        )
        soa = getattr(gmso_system, "_soa", None)
        if soa is not None:
            soa.positions = np.ascontiguousarray(
                (positions * unit).to_value("nm"), dtype=np.float64
            )
            return
        pos_prop = getattr(type(gmso_system), "positions", None)
        if isinstance(pos_prop, property) and pos_prop.fset is not None:
            gmso_system.positions = (positions * unit).to_value("nm")
            return
        for site, pos in zip(gmso_system.sites, positions):
            site.position = pos * unit

    @staticmethod
    def _box_params(box):
        """Get (Lx, Ly, Lz, xy, xz, yz) from a hoomd.Box, gsd/freud-style box, or array."""
        if hasattr(box, "Lx"):  # hoomd.Box or freud.box.Box
            return (box.Lx, box.Ly, box.Lz, box.xy, box.xz, box.yz)
        b = np.asarray(box, dtype=float).ravel()
        if b.size == 3:  # orthorhombic [Lx, Ly, Lz]
            return (*b, 0.0, 0.0, 0.0)
        if b.size == 6:  # gsd convention [Lx, Ly, Lz, xy, xz, yz]
            return tuple(b)
        raise ValueError(
            "box must be a Box object, [Lx,Ly,Lz], or [Lx,Ly,Lz,xy,xz,yz]"
        )

    @staticmethod
    def _check_wrapped_positions(positions, box, tol=0.0):
        """
        Check that every position lies in HOOMD's primary box image.

        """
        pos = np.atleast_2d(np.asarray(positions, dtype=float))
        if pos.shape[1] != 3:
            raise ValueError("positions must have shape (N, 3)")

        Lx, Ly, Lz, xy, xz, yz = System._box_params(box)
        x, y, z = pos.T

        s_x = (x - xy * y + (xy * yz - xz) * z) / Lx
        s_y = (y - yz * z) / Ly

        def inside(s):
            return np.all((s >= -0.5 - tol) & (s < 0.5 + tol))

        if Lz == 0:  # 2D: z must be 0
            in_z = np.all(np.abs(z) <= tol)
        else:
            in_z = inside(z / Lz)

        return bool(inside(s_x) and inside(s_y) and in_z)

    def remove_typing(self):
        """Remove typing from gmso.apply so that another forcefield can be applied to the system."""

        if self.gmso_system.is_typed():
            top = self.gmso_system
            for site in top.sites:
                site.atom_type = None
            for bond in top.bonds:
                bond.bond_type = None
            for angle in top.angles:
                angle.angle_type = None
            for dihedral in top.dihedrals:
                dihedral.dihedral_type = None
            for improper in top.impropers:
                improper.improper_type = None
            top.pairpotential_types.clear()
            self._gmso_forcefields_dict = {}

    def index_gmso_sites(self):
        """Label each gmso site with its original index."""
        return label_sites(self.gmso_system)

    def site_order_array(self):
        """Current order of gmso site labels."""
        return site_order(self.gmso_system)

    def verify_mol_id_order(self, reference_array):
        """True if the gmso site order matches reference_array."""
        return self.site_order_array() == list(reference_array)

    def visualize(self):
        """Visualize the system."""
        if self.system:
            self.system.visualize().show()
        else:
            raise ValueError(
                "The initial configuraiton has not been created yet."
            )


class Pack(System):
    """Uses PACKMOL via mbuild.packing.fill_box.

    The box used for packing is expanded to allow PACKMOL
    to more easily place all the molecules.

    Parameters
    ----------
    density : float, required
        The desired density of the system (g/cm^3). Used to set the
        target_box attribute. Can be useful when initializing
        systems at low density and running a shrink simulation
        to achieve a target density.
    packing_expand_factor : int, default 5
        The factor by which to expand the box for packing.
    edge : float, default 0.2
        The space (nm) between the edge of the box and the molecules.
    overlap : float, default 0.2
        Minimum separation (nm) between particles of different molecules.
    seed : int, default 12345
        Change seed to be passed to PACKMOL for different starting positions.
    unique_molecules : bool, default True
        Change to False if each compound to be initialized has identical configuration and chemical identity.
        Setting this to False can help improve packing performance for large systems without unique starting molecules.
    kwargs
        Arguments to be passed into mbuild.packing.fill_box


    .. warning::

        Note that the default `packing_expand_factor` for pack is 5, which means
        that the box density will not be the same as the specified density.
        This is because in some cases PACKMOL will not be able to fit all the
        molecules into the box if the target box is too small, therefore, we
        need to expand the box by a factor (default:5) to allow PACKMOL to fit
        all the molecules.

        In order to get the specified density there are two options:

        1. set the `packing_expand_factor` to 1, which will not expand the box.
        However, this may result in PACKMOL errors if the box is too small.

        2. Update the box volume after creating the simulation object to the
        target box length. This property is called `target_box`.

    """

    def __init__(
        self,
        molecules,
        density: float,
        base_units={},
        packing_expand_factor=5,
        edge=0.2,
        overlap=0.2,
        seed=12345,
        unique_molecules=True,
        fix_orientation=False,
        **kwargs,
    ):
        if not isinstance(density, u.array.unyt_quantity):
            self.density = density * u.Unit("g") / u.Unit("cm**3")
            warnings.warn(
                "Units for density were not given, assuming units of g/cm**3."
            )
        else:
            self.density = density
        self.packing_expand_factor = packing_expand_factor
        self.edge = edge
        self.overlap = overlap
        self.seed = seed
        self.unique_molecules = unique_molecules
        self.fix_orientation = fix_orientation
        super().__init__(molecules=molecules, base_units=base_units, **kwargs)

    def _build_system(self, **kwargs):
        mass_density = u.Unit("kg") / u.Unit("m**3")
        number_density = u.Unit("m**-3")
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
                f"Density dimensions of {self.density.units.dimensions} "
                "were given, but only mass density "
                f"({mass_density.dimensions}) and "
                f"number density ({number_density.dimensions}) are supported."
            )
        if not self.unique_molecules and len(self._molecules) > 1:
            raise ValueError(
                f"unique_molecules kwarg was set to {self.unique_molecules}"
                ", which doesn't match the length of molecules given: "
                f"{len(self._molecules)} molecules"
            )
        if (
            len(self._molecules) == 1
            and not self.unique_molecules
            and len(self._molecules[0].n_mols) > 1
        ):
            raise ValueError(
                f"unique_molecules kwarg was set to {self.unique_molecules}"
                ", which doesn't match the polydisperse system given: "
                f"{self._molecules[0].n_mols}"
            )
        compound = self.all_molecules
        n_compounds = [1 for i in self.all_molecules]
        if not self.unique_molecules:
            compound = self.all_molecules[0]
            n_compounds = len(self.all_molecules)

        system = mb.packing.fill_box(
            compound=compound,
            n_compounds=n_compounds,
            box=list(target_box * self.packing_expand_factor),
            overlap=self.overlap,
            seed=self.seed,
            edge=self.edge,
            fix_orientation=self.fix_orientation,
            **kwargs,
        )
        return system


class Lattice(System):
    """Places the molecules in a lattice configuration.

    Assumes two molecules per unit cell.

    Parameters
    ----------
    x : float, required
        The distance (nm) between lattice points in the x direction.
    y : float, required
        The distance (nm) between lattice points in the y direction.
    n : int, required
        The number of times to repeat the unit cell in x and y.
    basis_vector : array-like, default [0.5, 0.5, 0]
        The vector between points in the unit cell.

    Notes
    -----
    The system is built in a way that the long axis of the
    molecules is aligned with the z direction, and the
    lattice is made by repeating and translating in the
    x and y directions.

    See the `periodic_bond_axis` paramter in `flowermd.base.Polymer`
    if you wish to form head-tail bonds across the periodic boundary
    in the lattice.

    """

    def __init__(
        self,
        molecules,
        x: float,
        y: float,
        n: int,
        basis_vector=[0.5, 0.5, 0],
        base_units={},
    ):
        self.x = x
        self.y = y
        self.n = n
        self.basis_vector = basis_vector
        super().__init__(
            molecules=molecules,
            base_units=base_units,
        )

    def _build_system(self):
        for mol in self._molecules:
            mol._align_backbones_z_axis(heavy_atoms_only=True)
        next_idx = 0
        system = mb.Compound()
        for i in range(self.n):
            layer = mb.Compound()
            for j in range(self.n):
                try:
                    comp1 = self.all_molecules[next_idx]
                    comp2 = self.all_molecules[next_idx + 1]
                    comp2.translate(
                        self.basis_vector * np.array([self.x, self.y, 0])
                    )
                    # TODO: what if comp1 and comp2 have different names?
                    unit_cell = mb.Compound(
                        subcompounds=[comp1, comp2], name=comp1.name
                    )
                    unit_cell.translate((0, self.y * j, 0))
                    layer.add(unit_cell)
                    next_idx += 2
                except IndexError:
                    pass
            layer.translate((self.x * i, 0, 0))
            system.add(layer)
        bounding_box = system.get_boundingbox()
        # Add lattice constants to box lengths to account for boundaries
        x_len = bounding_box.lengths[0] + self.x
        y_len = bounding_box.lengths[1] + self.y
        z_len = bounding_box.lengths[2] + 0.2
        # Center the lattice in its box
        system.box = mb.box.Box(np.array([x_len, y_len, z_len]))
        system.translate_to(
            (system.box.Lx / 2, system.box.Ly / 2, system.box.Lz / 2)
        )
        return system


@contextmanager
def _check_each_potential_once():
    """Check each distinct potential once while GMSO converts a topology.

    GMSO gives every bond, angle and dihedral its own copy of its potential
    and checks each copy against HOOMD's templates, printing and simplifying
    its sympy expression every time, which takes minutes for systems of a
    few 10^4 atoms. Copies with the same expression, variables and
    parameter units get the same answer.
    """
    from gmso.utils import compatibility

    check, answers = compatibility._check_single_potential, {}

    def check_once(potential, accepted):
        key = (
            potential.expression,
            frozenset(potential.independent_variables),
            tuple(
                (name, value.units.dimensions)
                for name, value in sorted(potential.parameters.items())
            ),
            id(accepted),
        )
        if key not in answers:
            match = check(potential, accepted)
            answers[key] = next(iter(match.values())) if match else None
        return {potential: answers[key]} if answers[key] else False

    compatibility._check_single_potential = check_once
    try:
        yield
    finally:
        compatibility._check_single_potential = check
