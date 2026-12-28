# Copyright 2020 Joao Rodrigues. All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Unit tests for the Bio.PDB.SASA module: Surface Accessibility Calculations."""

import copy
import math
import pathlib
import unittest
import warnings

import numpy as np

from Bio.PDB import MMCIFParser
from Bio.PDB import PDBParser
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
from Bio.PDB.SASA import ShrakeRupley

DATADIR = pathlib.Path(__file__).parent / "PDB"


class TestShrakeRupley(unittest.TestCase):
    """Tests for SR algorithm."""

    # Expected values obtained with freesasa 2.0.3 and custom config file.
    # e.g. cmd: --shrake-rupley --resolution 100 -n-threads 1 --probe-radius 1.4

    @classmethod
    def setUpClass(cls):
        """One-time setup for all tests."""
        cls.parser = p = PDBParser(QUIET=1)
        with warnings.catch_warnings():
            structure = p.get_structure("X", DATADIR / "1LCD.pdb")
            model = structure[0]

            # Remove HETATM and Hs for simplicity/speed
            for r in list(model.get_residues()):
                if r.id[0] == " ":
                    for a in list(r):
                        if a.element == "H":
                            r.detach_child(a.name)
                else:
                    c = r.parent
                    c.detach_child(r.id)

            cls.model = model

    # General Parameters
    def test_default_algorithm(self):
        """Run Shrake-Rupley with default parameters."""
        m = copy.deepcopy(self.model)  # modifies atom.sasa

        sasa = ShrakeRupley()
        sasa.compute(m)

        result = [a.sasa for a in m.get_atoms()][:5]
        expected = [50.36, 31.40, 10.87, 12.86, 2.42]
        for a, b in zip(result, expected):
            self.assertAlmostEqual(a, b, places=2)

    def test_higher_resolution(self):
        """Run Shrake-Rupley with 960 points per sphere."""
        m = copy.deepcopy(self.model)  # modifies atom.sasa

        sasa = ShrakeRupley(n_points=960)
        sasa.compute(m)

        result = [a.sasa for a in m.get_atoms()][:5]
        expected = [51.90, 31.45, 12.45, 12.72, 3.02]
        for a, b in zip(result, expected):
            self.assertAlmostEqual(a, b, places=2)

    def test_custom_radii(self):
        """Run Shrake-Rupley with custom radii."""
        m = copy.deepcopy(self.model)  # modifies atom.sasa

        sasa = ShrakeRupley(radii_dict={"C": 5.00})
        sasa.compute(m)

        result = [a.sasa for a in m.get_atoms()][:5]
        expected = [0.0, 190.45, 41.18, 0.0, 36.03]
        for a, b in zip(result, expected):
            self.assertAlmostEqual(a, b, places=2)

    # Compute parameters
    def test_level_R(self):
        """Run Shrake-Rupley with level R."""
        m = copy.deepcopy(self.model)  # modifies atom.sasa

        sasa = ShrakeRupley()
        sasa.compute(m, level="R")

        for r in m.get_residues():
            atom_sum = sum(a.sasa for a in r)
            self.assertAlmostEqual(atom_sum, r.sasa, places=2)

    def test_level_C(self):
        """Run Shrake-Rupley with level C."""
        m = copy.deepcopy(self.model)  # modifies atom.sasa

        sasa = ShrakeRupley()
        sasa.compute(m, level="C")

        for c in m.get_chains():
            atom_sum = sum(a.sasa for a in c.get_atoms())
            self.assertAlmostEqual(atom_sum, c.sasa, places=2)

    def test_level_bottom_up_structure(self):
        """Aggregate correctly when residues were filled before joining a chain."""
        model = Model(0)
        # Both chains hold a residue 1 with a CA atom
        for chain_id, x in (("A", 0.0), ("B", 50.0)):
            residue = Residue((" ", 1, " "), "ALA", "")
            residue.add(Atom("CA", [x, 0.0, 0.0], 0, 1, " ", " CA ", 1, element="C"))
            if chain_id == "B":
                residue.add(
                    Atom("CB", [x + 1.5, 0.0, 0.0], 0, 1, " ", " CB ", 2, element="C")
                )
            chain = Chain(chain_id)
            chain.add(residue)
            model.add(chain)

        sasa = ShrakeRupley()
        for level in ("R", "C", "M"):
            sasa.compute(model, level=level)
            if level == "R":
                entities = list(model.get_residues())
            elif level == "C":
                entities = list(model)
            else:
                entities = [model]
            for entity in entities:
                atom_sum = sum(a.sasa for a in entity.get_atoms())
                self.assertAlmostEqual(atom_sum, entity.sasa, places=2)

    def test_level_copied_disordered_residues(self):
        """Give each residue a total when copies share a cached ID."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            structure = PDBParser().get_structure("X", DATADIR / "a_structure.pdb")
        model = Model(0)
        for chain_id in "XY":
            # This chain has point mutations. Renaming a copy resets the ID of
            # the selected residue at each, but not of the other one.
            chain = structure[1]["A"].copy()
            chain.id = chain_id
            model.add(chain)
        for residue in model.get_residues():
            if residue.is_disordered() == 2:
                selected = residue.get_resname()
                names = residue.disordered_get_id_list()
                residue.disordered_select(next(n for n in names if n != selected))

        ShrakeRupley(n_points=10).compute(model, level="R")
        for atom in model.get_atoms():
            residue = atom.get_parent()
            atom_sum = sum(a.sasa for a in residue.get_atoms())
            self.assertAlmostEqual(atom_sum, residue.sasa, places=2)

    # Exceptions
    def test_fail_probe_radius(self):
        """Raise exception on bad probe_radius parameter."""
        with self.assertRaisesRegex(ValueError, "must be a positive number"):
            sasa = ShrakeRupley(probe_radius=-1.40)

    def test_fail_n_points(self):
        """Raise exception on bad n_points parameter."""
        with self.assertRaisesRegex(ValueError, "must be larger than 1"):
            sasa = ShrakeRupley(n_points=0)

    def test_fail_compute_entity_type(self):
        """Raise exception on unsupported entity type."""
        with self.assertRaisesRegex(ValueError, "Invalid entity type"):
            sasa = ShrakeRupley()
            sasa.compute([1, 2, 3, 4, 5])

    def test_fail_compute_entity_level(self):
        """Raise exception on input Atom entity."""
        atom = list(self.model.get_atoms())[0]
        with self.assertRaisesRegex(ValueError, "Invalid entity type"):
            sasa = ShrakeRupley()
            sasa.compute(atom)

    def test_fail_compute_level_1(self):
        """Raise exception on invalid level parameter: X."""
        with self.assertRaisesRegex(ValueError, "Invalid level"):
            sasa = ShrakeRupley()
            sasa.compute(self.model, level="X")

    def test_fail_compute_level_2(self):
        """Raise exception on invalid level parameter: S > C."""
        chain = self.model["A"]
        with self.assertRaisesRegex(ValueError, "be equal or smaller than"):
            sasa = ShrakeRupley()
            sasa.compute(chain, level="S")  # Chain is a child of Structure.

    def test_fail_empty_entity(self):
        """Raise exception on invalid level parameter: S > C."""
        sasa = ShrakeRupley()

        r = copy.deepcopy(self.model["A"].child_list[0])
        for a in list(r):
            r.detach_child(a.name)  # empty residue

        self.assertEqual(len(r.child_list), 0)
        with self.assertRaisesRegex(ValueError, "Entity has no child atoms"):
            sasa.compute(r)

    def test_single_isolated_atom(self):
        """A single atom with no neighbors gets its full probe-expanded sphere area."""
        res = Residue((" ", 1, " "), "ALA", " ")
        atom = Atom("CA", np.array([0.0, 0.0, 0.0]), 0.0, 1.0, " ", " CA ", 1, "C")
        res.add(atom)

        sr = ShrakeRupley(probe_radius=1.4, n_points=100)
        sr.compute(res, level="R")

        r = sr.radii_dict["C"] + 1.4
        expected = 4.0 * math.pi * r * r
        self.assertAlmostEqual(atom.sasa, expected, places=6)
        self.assertAlmostEqual(res.sasa, expected, places=6)

    def test_non_overlapping_atoms(self):
        """Atoms separated beyond the sum of their expanded radii do not occlude each other."""
        res = Residue((" ", 1, " "), "ALA", " ")
        a1 = Atom("C1", np.array([0.0, 0.0, 0.0]), 0.0, 1.0, " ", " C1 ", 1, "C")
        a2 = Atom("O1", np.array([20.0, 0.0, 0.0]), 0.0, 1.0, " ", " O1 ", 2, "O")
        res.add(a1)
        res.add(a2)

        sr = ShrakeRupley(probe_radius=1.4, n_points=100)
        sr.compute(res, level="R")

        r1 = sr.radii_dict["C"] + 1.4
        r2 = sr.radii_dict["O"] + 1.4
        self.assertAlmostEqual(a1.sasa, 4.0 * math.pi * r1 * r1, places=6)
        self.assertAlmostEqual(a2.sasa, 4.0 * math.pi * r2 * r2, places=6)
        self.assertAlmostEqual(res.sasa, a1.sasa + a2.sasa, places=6)

    def test_coincident_atoms(self):
        """Coincident atoms give the same SASA as the KDTree distance test.

        With equal radii every sphere point lies exactly on the other atom's
        surface, so the result depends on how ties are resolved. Earlier
        releases gave 52 of 100 points exposed per atom here.
        """
        sr = ShrakeRupley(probe_radius=1.4, n_points=100)

        res_eq = Residue((" ", 1, " "), "ALA", " ")
        a1 = Atom("C1", np.array([1.0, 2.0, 3.0]), 0.0, 1.0, " ", " C1 ", 1, "C")
        a2 = Atom("C2", np.array([1.0, 2.0, 3.0]), 0.0, 1.0, " ", " C2 ", 2, "C")
        res_eq.add(a1)
        res_eq.add(a2)
        sr.compute(res_eq, level="R")
        self.assertAlmostEqual(a1.sasa, 62.79666723407565, places=6)
        self.assertAlmostEqual(a2.sasa, 62.79666723407565, places=6)
        self.assertAlmostEqual(res_eq.sasa, 125.5933344681513, places=6)

        # Different radii at identical coordinates: smaller atom fully
        # occluded, larger atom fully exposed.
        res_diff = Residue((" ", 2, " "), "ALA", " ")
        small = Atom("H1", np.array([1.0, 2.0, 3.0]), 0.0, 1.0, " ", " H1 ", 1, "H")
        large = Atom("S1", np.array([1.0, 2.0, 3.0]), 0.0, 1.0, " ", " S1 ", 2, "S")
        res_diff.add(small)
        res_diff.add(large)
        sr.compute(res_diff, level="R")
        r_large = sr.radii_dict["S"] + 1.4
        self.assertEqual(small.sasa, 0.0)
        self.assertAlmostEqual(large.sasa, 4.0 * math.pi * r_large * r_large, places=6)

    def test_duplicated_atoms_in_structure(self):
        """Model with duplicated atom positions matches earlier releases."""
        s = self.parser.get_structure("X", DATADIR / "a_structure.pdb")
        ShrakeRupley(n_points=500, probe_radius=0.5).compute(s[1], level="M")
        self.assertAlmostEqual(s[1].sasa, 8336.167464393144, places=6)

    def test_near_tie_sphere_point(self):
        """A sphere point on a neighbour's surface to ~1e-8 is classified as before."""
        s = MMCIFParser(QUIET=True).get_structure("X", DATADIR / "4ZHL.cif")
        ShrakeRupley(n_points=500, probe_radius=0.5).compute(s, level="S")
        atom = s[0]["U"][("W", 310, " ")]["O"]
        self.assertAlmostEqual(atom.sasa, 19.587362726145507, places=6)

    def test_translated_coincident_atoms(self):
        """Ties far from the origin are classified on the translated sphere."""
        res = Residue((" ", 1, " "), "ALA", " ")
        for name in ("C1", "C2"):
            res.add(Atom(name, np.array([1000.0, 0, 0]), 0, 1, " ", name, 1, "C"))
        ShrakeRupley(n_points=1).compute(res, level="A")
        for atom in res:
            self.assertAlmostEqual(atom.sasa, 120.76282160399161, places=6)

    def test_non_positive_radius(self):
        """An overlapping neighbour with a non-positive radius is rejected."""
        res = Residue((" ", 1, " "), "ALA", " ")
        res.add(Atom("C1", np.array([0.0, 0, 0]), 0, 1, " ", "C1", 1, "C"))
        res.add(Atom("O1", np.array([1.0, 0, 0]), 0, 1, " ", "O1", 2, "O"))
        sr = ShrakeRupley(radii_dict={"C": 1.7, "O": -1.4})
        with self.assertRaisesRegex(ValueError, "Radius must be positive"):
            sr.compute(res, level="A")


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
