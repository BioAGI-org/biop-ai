# Copyright 2018 by Francesco Gastaldello. All rights reserved.
#
# Converted by Francesco Gastaldello from an older unit test copyright 2002
# by Thomas Hamelryck.
#
# Merged related test files into one, by Joao Rodrigues (2020)
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Unit tests for the Bio.PDB.ResidueDepth module."""

import os
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np
import support

from Bio import BiopythonWarning
from Bio.PDB import MMCIFParser
from Bio.PDB import PDBParser
from Bio.PDB import ResidueDepth
from Bio.PDB.Atom import Atom
from Bio.PDB.PDBExceptions import PDBConstructionWarning
from Bio.PDB.Residue import Residue
from Bio.PDB.ResidueDepth import _get_atom_radius
from Bio.PDB.ResidueDepth import _msms_command
from Bio.PDB.ResidueDepth import get_surface
from Bio.PDB.ResidueDepth import min_dist


class MSMS_tests(unittest.TestCase):
    """Test calling MSMS via Bio.PDB.ResidueDepth."""

    @classmethod
    def setUpClass(cls):
        # Check if MSMS is installed
        try:
            v = subprocess.check_output(
                ["msms", "-h"], text=True, stderr=subprocess.STDOUT
            )
        except OSError:
            raise unittest.SkipTest(
                "Install MSMS if you want to use it from Biopython."
            )

        cls.pdbparser = PDBParser()
        cls.cifparser = MMCIFParser()

    def check_msms(self, prot_file, first_100_residues):
        """Wrap calls to MSMS and the respective tests."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PDBConstructionWarning)
            s = self.pdbparser.get_structure("X", prot_file)

        model = s[0]
        rd = ResidueDepth(model)
        residues = []
        for item in rd.property_list[:100]:
            residues.append(item[0].get_resname())
        self.assertEqual("".join(residues), first_100_residues)

    # def test_ResidueDepth_2XHE(self):
    #     self.check_msms(
    #         "PDB/2XHE.pdb",
    #         "HISMETSERLEULYSSERALAVALLYSTHRVALLEUTHRASNSERLEUARGSERVALALAASPGLYGLYASPTR"
    #         "PLYSVALLEUVALVALASPLYSPROALALEUARGMETILESERGLUCYSALAARGMETSERGLUILELEUASPL"
    #         "EUGLYVALTHRVALVALGLUASPVALSERLYSGLNARGLYSVALLEUPROGLNPHEHISGLYVALTYRPHEILE"
    #         "GLUPROTHRGLUGLUASNLEUASPTYRVALILEARGASPPHEALAASPARGTHRPROTHRTYRGLUALAALAHI"
    #         "SLEU",
    #     )

    def test_ResidueDepth_2BEG(self):
        self.check_msms(
            support.DATA / "PDB" / "2BEG.pdb",
            "LEUVALPHEPHEALAGLUASPVALGLYSERASNLYSGLYALAILEILEGLYLEUMETVALGLYGLYVALVALIL"
            "EALALEUVALPHEPHEALAGLUASPVALGLYSERASNLYSGLYALAILEILEGLYLEUMETVALGLYGLYVALV"
            "ALILEALALEUVALPHEPHEALAGLUASPVALGLYSERASNLYSGLYALAILEILEGLYLEUMETVALGLYGLY"
            "VALVALILEALALEUVALPHEPHEALAGLUASPVALGLYSERASNLYSGLYALAILEILEGLYLEUMETVALGL"
            "YGLY",
        )

    def test_ResidueDepth_1LCD(self):
        self.check_msms(
            support.DATA / "PDB" / "1LCD.pdb",
            "METLYSPROVALTHRLEUTYRASPVALALAGLUTYRALAGLYVALSERTYRGLNTHRVALSERARGVALVALAS"
            "NGLNALASERHISVALSERALALYSTHRARGGLULYSVALGLUALAALAMETALAGLULEUASNTYRILEPROA"
            "SNARG",
        )

    def test_ResidueDepth_1A8O(self):
        self.check_msms(
            support.DATA / "PDB" / "1A8O.pdb",
            "MSEASPILEARGGLNGLYPROLYSGLUPROPHEARGASPTYRVALASPARGPHETYRLYSTHRLEUARGALAGL"
            "UGLNALASERGLNGLUVALLYSASNTRPMSETHRGLUTHRLEULEUVALGLNASNALAASNPROASPCYSLYST"
            "HRILELEULYSALALEUGLYPROGLYALATHRLEUGLUGLUMSEMSETHRALACYSGLNGLY",
        )


class ResidueDepth_tests(unittest.TestCase):
    """Tests for Bio.PDB.ResidueDepth, except for running MSMS itself."""

    def test_min_dist(self):
        """Test the distance to the nearest surface point."""
        surface = np.array([[3.0, 4.0, 0.0], [0.0, 2.0, 0.0], [9.0, 9.0, 9.0]])
        for dtype in (np.float64, np.float32, int):
            distance = min_dist((0.0, 0.0, 0.0), surface.astype(dtype))
            self.assertEqual(distance, 2.0)
            self.assertIsInstance(distance, np.float64)
        distance = min_dist(np.zeros(3, np.float32), surface.astype(np.float32))
        self.assertIsInstance(distance, np.float32)
        self.assertEqual(min_dist((0, 0, 0), surface.astype(int)), 2.0)
        with self.assertRaisesRegex(ValueError, "empty"):
            min_dist((0.0, 0.0, 0.0), np.zeros((0, 3)))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            min_dist((0.0, 0.0, 0.0), np.stack([surface, surface]))

    def test_min_dist_nan(self):
        """A NaN surface point is passed over, unless it is the first."""
        surface = np.array([[3.0, 4.0, 0.0], [0.0, 2.0, 0.0], [9.0, 9.0, 9.0]])
        surface[2, 0] = np.nan
        self.assertEqual(min_dist((0.0, 0.0, 0.0), surface), 2.0)
        self.assertTrue(np.isnan(min_dist((0.0, 0.0, 0.0), surface[::-1])))

    def test_pdb_to_xyzr(self):
        """Test generation of xyzr (atomic radii) file."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PDBConstructionWarning)
            p = PDBParser(PERMISSIVE=1)
            structure = p.get_structure("example", support.DATA / "PDB" / "1A8O.pdb")

        # Read radii produced with original shell script
        with open(support.DATA / "PDB" / "1A8O.xyzr") as handle:
            msms_radii = []
            for line in handle:
                fields = line.split()
                radius = float(fields[3])
                msms_radii.append(radius)

        model = structure[0]
        biopy_radii = []
        for atom in model.get_atoms():
            biopy_radii.append(_get_atom_radius(atom, rtype="united"))
        self.assertEqual(msms_radii, biopy_radii)

    @staticmethod
    def _make_atom(het, resname, name, element):
        residue = Residue((het, 1, " "), resname, "")
        atom = Atom(name, [0.0, 0.0, 0.0], 1.0, 1.0, " ", name, 1, element)
        residue.add(atom)
        return atom

    def test_atom_radius_rule_order(self):
        """Test radii where an earlier rule must win over a later one."""
        cases = [
            # het flag, residue, atom name, element, rtype, radius
            (" ", "ALA", "N", "N", "explicit", 1.54),
            (" ", "ALA", "N", "N", "united", 1.70),
            (" ", "ALA", "CA", "C", "united", 2.00),  # alpha carbon
            ("H_CA", "CA", "CA", "CA", "united", 1.97),  # calcium ion
            ("W", "HOH", "O", "O", "united", 1.60),  # water, not carbonyl O
            ("H_HEM", "HEM", "FE", "FE", "united", 1.30),  # heme iron
            ("H_FE2", "FE2", "FE", "FE", "united", 1.24),  # any other iron
        ]
        for het, resname, name, element, rtype, radius in cases:
            with self.subTest(resname=resname, name=name, rtype=rtype):
                atom = self._make_atom(het, resname, name, element)
                self.assertEqual(_get_atom_radius(atom, rtype=rtype), radius)

    def test_atom_radius_unknown(self):
        """Test the fallback for unknown atoms and the rtype check."""
        atom = self._make_atom("H_UNL", "UNL", "XX", "C")
        with self.assertWarns(BiopythonWarning):
            self.assertEqual(_get_atom_radius(atom), 0.01)
        with self.assertRaises(ValueError):
            _get_atom_radius(atom, rtype="bogus")

    def test_get_surface_without_shell(self):
        """Test get_surface invokes subprocess.run without shell=True."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PDBConstructionWarning)
            p = PDBParser(PERMISSIVE=1)
            structure = p.get_structure("example", support.DATA / "PDB" / "1A8O.pdb")

        def fake_run(cmd, **kwargs):
            self.assertFalse(kwargs.get("shell", False))
            self.assertEqual(kwargs.get("stdout"), subprocess.DEVNULL)
            out_prefix = cmd[cmd.index("-of") + 1]
            with open(out_prefix + ".vert", "w") as handle:
                handle.write("# header\n1.0 2.0 3.0 0.0 0.0 1.0 1 1 1\n")
            with open(out_prefix + ".face", "w") as handle:
                handle.write("# header\n")
            return subprocess.CompletedProcess(cmd, 0)

        with mock.patch("subprocess.run", side_effect=fake_run) as m:
            surface = get_surface(structure[0], MSMS="custom_msms")
            self.assertEqual(m.call_args[0][0][0], "custom_msms")
            self.assertEqual(surface.shape, (1, 3))

    @unittest.skipIf(os.name == "nt", "the stand-in for msms is a shell script")
    def test_get_surface_msms_argument(self):
        """MSMS can be a path with spaces, or a command with options."""
        residue = self._make_atom(" ", "ALA", "CA", "C").get_parent()
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = os.path.join(tmp, "my programs")
            os.mkdir(bin_dir)
            msms = os.path.join(bin_dir, "msms")
            log = os.path.join(tmp, "log")
            with open(msms, "w") as handle:
                # Log the options, then write a one-vertex surface to -of
                handle.write(f"""#!/bin/sh
echo "$@" > '{log}'
while [ "$1" != -of ]; do shift; done
echo "1.0 2.0 3.0 0.0 0.0 1.0 1 1 1" > "$2.vert"
""")
            os.chmod(msms, 0o700)
            path = os.pathsep.join([bin_dir, os.environ["PATH"]])
            injected = os.path.join(tmp, "injected")
            with mock.patch.dict(os.environ, {"PATH": path, "HOME": bin_dir}):
                for argument, options in (
                    ("msms", ""),
                    ("msms -density 3", "-density 3 "),
                    ("~/msms", ""),
                    ("~/msms -density 3", "-density 3 "),
                    (msms, ""),
                    (pathlib.Path(msms), ""),
                    (f"'{msms}' -density 3", "-density 3 "),
                    (f"msms ; touch {injected} ;", f"; touch {injected} ; "),
                ):
                    with self.subTest(MSMS=argument):
                        surface = get_surface(residue, MSMS=argument)
                        self.assertEqual(surface.tolist(), [[1.0, 2.0, 3.0]])
                        with open(log) as handle:
                            self.assertTrue(
                                handle.read().startswith(options + "-probe_radius 1.5 ")
                            )
            self.assertFalse(os.path.exists(injected))

    def test_msms_command_windows_path(self):
        """A quoted Windows path keeps its backslashes and loses its quotes."""
        with mock.patch("Bio.PDB.ResidueDepth.os.name", "nt"):
            command = _msms_command(r'"C:\Program Files\msms.exe" -density 3')
        self.assertEqual(command, [r"C:\Program Files\msms.exe", "-density", "3"])

    def test_get_surface_missing_msms(self):
        """A missing msms program raises RuntimeError, as a failed run does."""
        atom = self._make_atom(" ", "ALA", "CA", "C")
        for msms, message in (
            ("no-such-msms-program", "Failed to generate surface"),
            ("no-such-dir/msms -density 3", "Failed to generate surface"),
            ("msms '", "Cannot parse"),
        ):
            with self.subTest(msms=msms):
                with self.assertRaisesRegex(RuntimeError, message):
                    get_surface(atom.get_parent(), MSMS=msms)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
