# Copyright 2009-2011 by Eric Talevich.  All rights reserved.
# Revisions copyright 2009-2013 by Peter Cock.  All rights reserved.
# Revisions copyright 2013 Lenna X. Peterson. All rights reserved.
#
# Converted by Eric Talevich from an older unit test copyright 2002
# by Thomas Hamelryck.
#
# Merged related test files into one, by Joao Rodrigues (2020)
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Unit tests for the Bio.PDB exposure classes."""

import math
import unittest
import warnings
from fractions import Fraction
from unittest import mock

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install NumPy if you want to use Bio.PDB."
    ) from None

import support

from Bio.PDB import CaPPBuilder
from Bio.PDB import ExposureCN
from Bio.PDB import HSExposureCA
from Bio.PDB import HSExposureCB
from Bio.PDB import PDBParser
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.PDBExceptions import PDBConstructionWarning
from Bio.PDB.Polypeptide import Polypeptide
from Bio.PDB.Residue import Residue


class Exposure(unittest.TestCase):
    """Testing Bio.PDB.HSExposure."""

    def setUp(self):
        pdb_filename = support.DATA / "PDB" / "a_structure.pdb"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PDBConstructionWarning)
            structure = PDBParser(PERMISSIVE=True).get_structure("X", pdb_filename)
        structure[1].detach_child("B")
        self.model = structure[1]
        # Look at first chain only
        a_residues = list(self.model["A"].child_list)
        self.assertEqual(86, len(a_residues))
        self.assertEqual(a_residues[0].get_resname(), "CYS")
        self.assertEqual(a_residues[1].get_resname(), "ARG")
        self.assertEqual(a_residues[2].get_resname(), "CYS")
        self.assertEqual(a_residues[3].get_resname(), "GLY")
        # ...
        self.assertEqual(a_residues[-3].get_resname(), "TYR")
        self.assertEqual(a_residues[-2].get_resname(), "ARG")
        self.assertEqual(a_residues[-1].get_resname(), "CYS")
        self.a_residues = a_residues
        self.radius = 13.0

    def test_HSExposureCA(self):
        """HSExposureCA."""
        _ = HSExposureCA(self.model, self.radius)
        residues = self.a_residues
        self.assertEqual(0, len(residues[0].xtra))
        self.assertEqual(0, len(residues[1].xtra))
        self.assertEqual(3, len(residues[2].xtra))
        self.assertAlmostEqual(
            0.81250973133184456, residues[2].xtra["EXP_CB_PCB_ANGLE"]
        )
        self.assertEqual(14, residues[2].xtra["EXP_HSE_A_D"])
        self.assertEqual(14, residues[2].xtra["EXP_HSE_A_U"])
        self.assertEqual(3, len(residues[3].xtra))
        self.assertAlmostEqual(1.3383737, residues[3].xtra["EXP_CB_PCB_ANGLE"])
        self.assertEqual(13, residues[3].xtra["EXP_HSE_A_D"])
        self.assertEqual(16, residues[3].xtra["EXP_HSE_A_U"])
        # ...
        self.assertEqual(3, len(residues[-2].xtra))
        self.assertAlmostEqual(
            0.77124014456278489, residues[-2].xtra["EXP_CB_PCB_ANGLE"]
        )
        self.assertEqual(24, residues[-2].xtra["EXP_HSE_A_D"])
        self.assertEqual(24, residues[-2].xtra["EXP_HSE_A_U"])
        self.assertEqual(0, len(residues[-1].xtra))

    def test_HSExposureCB(self):
        """HSExposureCB."""
        _ = HSExposureCB(self.model, self.radius)
        residues = self.a_residues
        self.assertEqual(0, len(residues[0].xtra))
        self.assertEqual(2, len(residues[1].xtra))
        self.assertEqual(20, residues[1].xtra["EXP_HSE_B_D"])
        self.assertEqual(5, residues[1].xtra["EXP_HSE_B_U"])
        self.assertEqual(2, len(residues[2].xtra))
        self.assertEqual(10, residues[2].xtra["EXP_HSE_B_D"])
        self.assertEqual(18, residues[2].xtra["EXP_HSE_B_U"])
        self.assertEqual(2, len(residues[3].xtra))
        self.assertEqual(7, residues[3].xtra["EXP_HSE_B_D"])
        self.assertEqual(22, residues[3].xtra["EXP_HSE_B_U"])
        # ...
        self.assertEqual(2, len(residues[-2].xtra))
        self.assertEqual(14, residues[-2].xtra["EXP_HSE_B_D"])
        self.assertEqual(34, residues[-2].xtra["EXP_HSE_B_U"])
        self.assertEqual(2, len(residues[-1].xtra))
        self.assertEqual(23, residues[-1].xtra["EXP_HSE_B_D"])
        self.assertEqual(15, residues[-1].xtra["EXP_HSE_B_U"])

    def test_HSExposureCB_glycine_missing_backbone_atom(self):
        """One unusable glycine must cost one residue, not the whole model."""
        # Record what an intact model gives, then start over.
        HSExposureCB(self.model, self.radius)
        expected = [dict(residue.xtra) for residue in self.a_residues]
        for residue in self.a_residues:
            residue.xtra.clear()

        # A glycine has no CB, so its pseudo-CB is built from N, C and CA.
        # Take the N away and it cannot be built at all.
        glycine = self.a_residues[3]
        self.assertEqual(glycine.get_resname(), "GLY")
        glycine.detach_child("N")

        HSExposureCB(self.model, self.radius)

        self.assertEqual(glycine.xtra, {})
        for i, residue in enumerate(self.a_residues):
            if residue is not glycine:
                self.assertEqual(residue.xtra, expected[i])

    def test_HSExposureCB_cb_on_ca(self):
        """A CB atom on its CA atom gives no half spheres for that residue."""
        HSExposureCB(self.model, self.radius)
        expected = [dict(residue.xtra) for residue in self.a_residues]
        for residue in self.a_residues:
            residue.xtra.clear()

        residue = self.a_residues[2]
        residue["CB"].coord = residue["CA"].coord.copy()
        HSExposureCB(self.model, self.radius)

        self.assertEqual(residue.xtra, {})
        for i, other in enumerate(self.a_residues):
            if other is not residue:
                self.assertEqual(other.xtra, expected[i])

    def test_HSExposureCA_cb_on_ca(self):
        """A CB atom on its CA atom gives no CB-pCB angle, but keeps the HSE."""
        HSExposureCA(self.model, self.radius)
        expected = [dict(residue.xtra) for residue in self.a_residues]
        for residue in self.a_residues:
            residue.xtra.clear()

        residue = self.a_residues[2]
        residue["CB"].coord = residue["CA"].coord.copy()
        HSExposureCA(self.model, self.radius)

        self.assertIsNone(residue.xtra["EXP_CB_PCB_ANGLE"])
        self.assertEqual(residue.xtra["EXP_HSE_A_U"], expected[2]["EXP_HSE_A_U"])
        self.assertEqual(residue.xtra["EXP_HSE_A_D"], expected[2]["EXP_HSE_A_D"])
        for i, other in enumerate(self.a_residues):
            if other is not residue:
                self.assertEqual(other.xtra, expected[i])

    def test_HSExposureCA_straight_cas(self):
        """Three CA atoms on a straight line give no pseudo-CB, so no HSE."""
        before, residue, after = self.a_residues[1:4]
        # Put the CA atoms on whole numbers of angstroms, so that the two
        # flanking CA atoms are exactly opposite and the pseudo-CB is zero.
        ca = residue["CA"].coord.round()
        residue["CA"].coord = ca
        before["CA"].coord = ca - [3, 0, 0]
        after["CA"].coord = ca + [3, 0, 0]
        peptides = CaPPBuilder().build_peptides(self.model)
        self.assertTrue(
            any(
                pp[i : i + 3] == [before, residue, after]
                for pp in peptides
                for i in range(len(pp))
            )
        )

        HSExposureCA(self.model, self.radius)

        self.assertEqual(residue.xtra, {})
        self.assertIn("EXP_HSE_A_U", self.a_residues[10].xtra)

    def test_HSExposureCB_coincident_ca(self):
        """A CA atom on top of this residue's CA is in neither half sphere."""
        residue = self.a_residues[2]
        # Move residues 60 and 61 together, so that they stay one peptide
        # for CaPPBuilder, until the CA of residue 60 is on that of residue 2.
        shift = residue["CA"].coord - self.a_residues[60]["CA"].coord
        for other in self.a_residues[60:62]:
            for atom in other:
                atom.coord = atom.coord + shift
        other = self.a_residues[60]
        other["CA"].coord = residue["CA"].coord.copy()  # exactly, not to roundoff
        self.assertEqual(other["CA"] - residue["CA"], 0)
        peptides = CaPPBuilder().build_peptides(self.model)
        self.assertTrue(any(other in pp for pp in peptides))

        HSExposureCB(self.model, self.radius)

        # Every other CA atom within the radius is counted once, up or down,
        # apart from the one on top of this residue's CA.
        neighbours = 0
        for pp in peptides:
            for ro in pp:
                if ro is not residue and 0 < ro["CA"] - residue["CA"] < self.radius:
                    neighbours += 1
        hse = residue.xtra["EXP_HSE_B_U"] + residue.xtra["EXP_HSE_B_D"]
        self.assertEqual(hse, neighbours)

    def test_ExposureCN(self):
        """HSExposureCN."""
        _ = ExposureCN(self.model, self.radius)
        residues = self.a_residues
        self.assertEqual(0, len(residues[0].xtra))
        self.assertEqual(1, len(residues[1].xtra))
        self.assertEqual(25, residues[1].xtra["EXP_CN"])
        self.assertEqual(1, len(residues[2].xtra))
        self.assertEqual(28, residues[2].xtra["EXP_CN"])
        self.assertEqual(1, len(residues[3].xtra))
        self.assertEqual(29, residues[3].xtra["EXP_CN"])
        # ...
        self.assertEqual(1, len(residues[-2].xtra))
        self.assertEqual(48, residues[-2].xtra["EXP_CN"])
        self.assertEqual(1, len(residues[-1].xtra))
        self.assertEqual(38, residues[-1].xtra["EXP_CN"])

    def test_negative_offset(self):
        """A negative or NaN offset raises ValueError, not assert."""
        for cls in (HSExposureCA, HSExposureCB, ExposureCN):
            for offset in (-1, float("nan")):
                with self.subTest(cls=cls.__name__, offset=offset):
                    with self.assertRaisesRegex(
                        ValueError, "offset must not be negative"
                    ):
                        cls(self.model, self.radius, offset=offset)


def _counts_by_pairs(peptides, radius, offset):
    """Count neighbours one pair of residues at a time, by the definitions.

    Return the CN and the (up, down) HSE for the CA-CB vector of each residue
    with those atoms, keyed by residue number. The peptides need whole residues.
    """
    cn = {}
    hse = {}
    for pp1 in peptides:
        for i, residue in enumerate(pp1):
            ca1 = residue["CA"]
            others = [
                other["CA"]
                for pp2 in peptides
                for j, other in enumerate(pp2)
                if pp1 is not pp2 or abs(i - j) > offset
            ]
            number = residue.id[1]
            cn[number] = sum(1 for ca2 in others if ca2 - ca1 < radius)
            if not residue.has_id("CB"):
                continue
            pcb = residue["CB"].get_vector() - ca1.get_vector()
            up = down = 0
            for ca2 in others:
                d = ca2.get_vector() - ca1.get_vector()
                if d.norm() != 0 and d.norm() < radius:
                    if d.angle(pcb) < math.pi / 2:
                        up += 1
                    else:
                        down += 1
            hse[number] = (up, down)
    return cn, hse


class ExposureCounts(unittest.TestCase):
    """Check which CA atoms are counted, and on which side."""

    def read_chain(self):
        """Return a model of one chain."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PDBConstructionWarning)
            structure = PDBParser().get_structure(
                "X", support.DATA / "PDB" / "a_structure.pdb"
            )
        structure[1].detach_child("B")
        return structure[1]

    def make_model(self, *chains):
        """Return a model with a chain of ALA for each list of CA positions.

        The CB atom of each residue is 1.5 angstrom above its CA, along z.
        """
        model = Model(0)
        for name, positions in zip("ABC", chains):
            chain = Chain(name)
            model.add(chain)
            for number, position in enumerate(positions):
                residue = Residue((" ", number, " "), "ALA", "")
                chain.add(residue)
                ca = np.array(position, dtype=float)
                for atom, coord in (("CA", ca), ("CB", ca + [0, 0, 1.5])):
                    residue.add(Atom(atom, coord, 0, 1, " ", atom, 1, "C"))
        return model

    def check_by_pairs(self, model, radius, offset):
        """Compare the classes with counting the pairs one by one."""
        peptides = CaPPBuilder().build_peptides(model)
        cn, hse = _counts_by_pairs(peptides, radius, offset)
        found = ExposureCN(model, radius, offset)
        self.assertEqual({r.id[1]: n for r, n in found}, cn)
        found = HSExposureCB(model, radius, offset)
        self.assertEqual(
            {r.id[1]: value[:2] for r, value in found if r.has_id("CB")}, hse
        )

    def test_radius_types(self):
        """The radius compares as with one distance, whatever its type."""
        model = self.read_chain()
        residues = list(model["A"])
        # This single precision distance is in the data, and the second radius
        # differs from it in double precision only.
        distance = float(residues[10]["CA"] - residues[30]["CA"])
        for radius in (
            distance,
            distance * (1 + 1e-9),
            np.float32(12.4),
            np.float64(12.4),
            np.int8(13),
            13,
            Fraction(25, 2),
            0,
            float("nan"),
            float("inf"),
        ):
            with self.subTest(radius=radius, type=type(radius)):
                self.check_by_pairs(model, radius, 0)

    def test_offset_types(self):
        """The offset is a number of positions, and need not be an int."""
        model = self.read_chain()
        for offset in (0, 1, 2.5, np.int8(3), np.uint8(1), 1000, float("inf")):
            with self.subTest(offset=offset, type=type(offset)):
                self.check_by_pairs(model, 13.0, offset)

    def test_coordinate_types(self):
        """Each distance is calculated in the precision of its own two atoms."""
        model = self.read_chain()
        residues = list(model["A"])
        # These two atoms stay in single precision. In double precision they
        # are nearer than this, so would be counted.
        distance = float(residues[1]["CA"] - residues[3]["CA"])
        for atom in model.get_atoms():
            if atom.get_parent().id[1] % 3 == 0:
                atom.coord = atom.coord.astype(np.float64)
        self.check_by_pairs(model, distance, 0)
        # Integers, and a list among arrays, are left to Atom subtraction
        for atom in model.get_atoms():
            if atom.get_parent().id[1] % 3 == 0:
                atom.coord = atom.coord.round().astype(int)
        residues[20]["CA"].coord = residues[20]["CA"].coord.tolist()
        with self.assertRaises(TypeError):
            residues[20]["CA"] - residues[20]["CA"]
        self.check_by_pairs(model, 13.0, 1)

    def test_nan_coordinates(self):
        """A CA atom with a NaN coordinate is not near anything."""
        model = self.make_model(
            [(0, 0, 0), (3, 0, 1), (6, 0, 0)], [(0, 3, 1), (3, 3, 1), (6, 3, -1)]
        )
        residue = model["B"][1]
        before = {r.id: n for r, n in ExposureCN(model, 12) if r.parent.id == "A"}
        peptides = CaPPBuilder().build_peptides(model)
        residue["CA"].coord = np.array([np.nan, 3, 1])
        # CaPPBuilder would now break the chain at this residue
        with mock.patch.object(CaPPBuilder, "build_peptides", return_value=peptides):
            cn = ExposureCN(model, 12)
            hse = HSExposureCB(model, 12)
        self.assertEqual(before, {(" ", i, " "): 5 for i in range(3)})
        self.assertEqual([n for _, n in cn], [4, 4, 4, 4, 0, 4])
        self.assertEqual(hse["B", (" ", 1, " ")], (0, 0, 0.0))
        self.assertEqual(hse["A", (" ", 0, " ")], (2, 2, 0.0))

    def test_right_angle(self):
        """A CA atom at a right angle to the CB, or rounded to one, is down."""
        # The third CA of chain B is above the plane of the first of chain A,
        # but the angle rounds to pi / 2.
        model = self.make_model(
            [(0, 0, 0), (4, 0, 0)], [(0, 4, 0.01), (0, 4, 0), (0, 4, 1e-17)]
        )
        self.assertEqual(HSExposureCB(model)["A", (" ", 0, " ")], (1, 3, 0.0))

    def test_parallel(self):
        """A CA atom in line with the CB is up, if the cosine rounds above 1."""
        model = self.make_model([(0, 0, 0), (0, 0, -4)], [(2, 2, 2), (4, 4, 4)])
        model["A"][0]["CB"].coord = np.array([1.0, 1.0, 1.0])
        hse = HSExposureCB(model, offset=1)
        self.assertEqual(hse["A", (" ", 0, " ")], (2, 0, 0.0))

    def test_coincident_atoms(self):
        """A CA atom on this one counts in the CN, but in neither half."""
        model = self.make_model(
            [(0, 0, 0), (4, 0, 1)], [(4, 0, -1), (0, 0, 0), (0, 4, -1)]
        )
        self.assertEqual(ExposureCN(model)["A", (" ", 0, " ")], 4)
        self.assertEqual(HSExposureCB(model)["A", (" ", 0, " ")], (1, 2, 0.0))

    def test_positions_without_atoms(self):
        """The offset counts positions, also those of residues not counted."""
        model = self.make_model([(3 * i, 0, i) for i in range(5)])
        chain = model["A"]
        chain[1].detach_child("CA")
        chain[3].resname = "HOH"
        # CaPPBuilder never puts such residues in a peptide
        with mock.patch.object(
            CaPPBuilder, "build_peptides", return_value=[Polypeptide(chain)]
        ):
            for offset, expected in ((0, [2, 2, 2]), (1, [2, 2, 2]), (2, [1, 0, 1])):
                with self.subTest(offset=offset):
                    cn = ExposureCN(model, 100, offset)
                    self.assertEqual([r.id[1] for r, _ in cn], [0, 2, 4])
                    self.assertEqual([n for _, n in cn], expected)
            hse = HSExposureCB(model, 100, 1)
        # The residue called HOH has a CB, so it has an HSE, but is not counted.
        self.assertEqual(
            [(r.id[1], value) for r, value in hse],
            [(0, (2, 0, 0.0)), (2, (1, 1, 0.0)), (3, (0, 1, 0.0)), (4, (0, 2, 0.0))],
        )

    def test_result_structures(self):
        """The counts are ints, and keys, list and xtra have the old order."""
        model = self.make_model([(0, 0, 0), (3, 0, 1), (6, 0, 0)], [(0, 3, 1)] * 2)
        ids = [("A", (" ", i, " ")) for i in range(3)]
        ids += [("B", (" ", i, " ")) for i in range(2)]
        for cls, keys in (
            (HSExposureCA, ["EXP_HSE_A_U", "EXP_HSE_A_D", "EXP_CB_PCB_ANGLE"]),
            (HSExposureCB, ["EXP_HSE_B_U", "EXP_HSE_B_D"]),
            (ExposureCN, ["EXP_CN"]),
        ):
            with self.subTest(cls=cls.__name__):
                for residue in model.get_residues():
                    residue.xtra.clear()
                exposure = cls(model)
                # Only the middle residue of a peptide has a pseudo-CB
                expected = ids[1:2] if cls is HSExposureCA else ids
                self.assertEqual(exposure.keys(), expected)
                self.assertEqual(list(exposure.property_dict), expected)
                for key, (residue, value) in zip(expected, exposure):
                    self.assertIs(residue, model[key[0]][key[1]])
                    self.assertEqual(list(residue.xtra), keys)
                    counts = value[:2] if isinstance(value, tuple) else (value,)
                    for count, name in zip(counts, keys):
                        self.assertIs(type(count), int)
                        self.assertIs(type(residue.xtra[name]), int)

    def test_atoms_read_once(self):
        """The number of vectors made grows with the residues, not the pairs."""
        model = self.read_chain()
        residues = len(model["A"])
        for cls in (HSExposureCA, HSExposureCB):
            with (
                self.subTest(cls=cls.__name__),
                mock.patch.object(
                    Atom, "get_vector", autospec=True, side_effect=Atom.get_vector
                ) as get_vector,
            ):
                cls(model)
            self.assertLess(get_vector.call_count, 10 * residues)
        with mock.patch.object(
            Atom, "__sub__", autospec=True, side_effect=Atom.__sub__
        ) as subtract:
            ExposureCN(model)
        # CaPPBuilder compares each residue with the next
        self.assertLess(subtract.call_count, 2 * residues)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
