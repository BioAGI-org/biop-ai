# Copyright (C) 2011 by Brandon Invergo (b.invergo@gmail.com)
# This code is part of the Biopython distribution and governed by its
# license. Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for PAML baseml module."""

import os
import os.path
import subprocess
import sys
import tempfile
import unittest

import support

import Bio
from Bio.Phylo.PAML import baseml
from Bio.Phylo.PAML._parse_baseml import parse_basics
from Bio.Phylo.PAML._parse_baseml import parse_parameters
from Bio.Phylo.PAML._paml import PamlError


class ModTest(unittest.TestCase):
    align_dir = support.DATA / "PAML" / "Alignments"
    tree_dir = support.DATA / "PAML" / "Trees"
    ctl_dir = support.DATA / "PAML" / "Control_files"
    results_dir = support.DATA / "PAML" / "Results"
    working_dir = support.DATA / "PAML" / "baseml_test"

    align_file = os.path.join(align_dir, "alignment.phylip")
    tree_file = os.path.join(tree_dir, "species.tree")
    bad_tree_file = os.path.join(tree_dir, "bad.tree")
    out_file = os.path.join(results_dir, "test.out")
    results_file = os.path.join(results_dir, "bad_results.out")
    bad_ctl_file1 = os.path.join(ctl_dir, "bad1.ctl")
    bad_ctl_file2 = os.path.join(ctl_dir, "bad2.ctl")
    ctl_file = os.path.join(ctl_dir, "baseml.ctl")

    def tearDown(self):
        """Just in case BASEML creates some junk files, do a clean-up."""
        del_files = [
            self.out_file,
            "2base.t",
            "in.basemlg",
            "baseml.ctl",
            "lnf",
            "rates",
            "rst",
            "rst1",
            "rub",
        ]
        for filename in del_files:
            if os.path.exists(filename):
                os.remove(filename)
        if os.path.exists(self.working_dir):
            for filename in os.listdir(self.working_dir):
                filepath = os.path.join(self.working_dir, filename)
                os.remove(filepath)
            os.rmdir(self.working_dir)

    def setUp(self):
        self.bml = baseml.Baseml()

    def testAlignmentFileIsValid(self):
        self.assertRaises(
            (AttributeError, TypeError, OSError), baseml.Baseml, alignment=[]
        )
        self.bml.alignment = []
        self.bml.tree = self.tree_file
        self.bml.out_file = self.out_file
        self.assertRaises((AttributeError, TypeError, OSError), self.bml.run)

    def testAlignmentExists(self):
        self.assertRaises(
            (EnvironmentError, IOError), baseml.Baseml, alignment="nonexistent"
        )
        self.bml.alignment = "nonexistent"
        self.bml.tree = self.tree_file
        self.bml.out_file = self.out_file
        self.assertRaises((EnvironmentError, IOError), self.bml.run)

    def testTreeFileValid(self):
        self.assertRaises((AttributeError, TypeError, OSError), baseml.Baseml, tree=[])
        self.bml.alignment = self.align_file
        self.bml.tree = []
        self.bml.out_file = self.out_file
        self.assertRaises((AttributeError, TypeError, OSError), self.bml.run)

    def testTreeExists(self):
        self.assertRaises(
            (EnvironmentError, IOError), baseml.Baseml, tree="nonexistent"
        )
        self.bml.alignment = self.align_file
        self.bml.tree = "nonexistent"
        self.bml.out_file = self.out_file
        self.assertRaises((EnvironmentError, IOError), self.bml.run)

    def testWorkingDirValid(self):
        self.bml.tree = self.tree_file
        self.bml.alignment = self.align_file
        self.bml.out_file = self.out_file
        self.bml.working_dir = []
        self.assertRaises((AttributeError, TypeError, OSError), self.bml.run)

    def testOptionExists(self):
        self.assertRaises((AttributeError, KeyError), self.bml.set_options, xxxx=1)
        self.assertRaises((AttributeError, KeyError), self.bml.get_option, "xxxx")

    def testAlignmentSpecified(self):
        self.bml.tree = self.tree_file
        self.bml.out_file = self.out_file
        self.assertRaises((AttributeError, ValueError), self.bml.run)

    def testTreeSpecified(self):
        self.bml.alignment = self.align_file
        self.bml.out_file = self.out_file
        self.assertRaises((AttributeError, ValueError), self.bml.run)

    def testOutputFileSpecified(self):
        self.bml.alignment = self.align_file
        self.bml.tree = self.tree_file
        self.assertRaises((AttributeError, ValueError), self.bml.run)

    def testPamlErrorsCaught(self):
        self.bml.alignment = self.align_file
        self.bml.tree = self.bad_tree_file
        self.bml.out_file = self.out_file
        self.assertRaises((EnvironmentError, PamlError), self.bml.run)

    def testCtlFileValidOnRun(self):
        self.bml.alignment = self.align_file
        self.bml.tree = self.tree_file
        self.bml.out_file = self.out_file
        self.assertRaises(
            (AttributeError, TypeError, OSError), self.bml.run, ctl_file=[]
        )

    def testCtlFileExistsOnRun(self):
        self.bml.alignment = self.align_file
        self.bml.tree = self.tree_file
        self.bml.out_file = self.out_file
        self.assertRaises(
            (EnvironmentError, IOError), self.bml.run, ctl_file="nonexistent"
        )

    def testCtlFileValidOnRead(self):
        self.assertRaises(
            (AttributeError, TypeError, OSError), self.bml.read_ctl_file, []
        )
        self.assertRaises(
            (AttributeError, KeyError), self.bml.read_ctl_file, self.bad_ctl_file1
        )
        self.assertRaises(AttributeError, self.bml.read_ctl_file, self.bad_ctl_file2)
        target_options = {
            "noisy": 0,
            "verbose": 0,
            "runmode": 0,
            "model": 6,
            "model_options": None,
            "Mgene": 1,
            "ndata": None,
            "clock": 0,
            "fix_kappa": 0,
            "kappa": 5,
            "fix_alpha": 0,
            "alpha": 0.5,
            "Malpha": 0,
            "ncatG": 5,
            "fix_rho": 1,
            "rho": 0,
            "nparK": 0,
            "nhomo": 0,
            "getSE": 0,
            "RateAncestor": 0,
            "Small_Diff": 7e-6,
            "cleandata": 1,
            "icode": None,
            "fix_blength": None,
            "method": 0,
        }
        self.bml.read_ctl_file(self.ctl_file)
        # Compare the dictionary keys:
        self.assertEqual(sorted(self.bml._options), sorted(target_options))
        for key in target_options:
            self.assertEqual(
                self.bml._options[key],
                target_options[key],
                f"{key}: {self.bml._options[key]!r} vs {target_options[key]!r}",
            )

    def testModelOptionsRoundTrip(self):
        """Keep the next option on its own line for custom models."""
        for model, model_options in (
            (9, "[1 (TC CT AG GA)]"),
            (10, "[5 (AC CA) (AG GA) (AT TA) (CG GC) (CT TC)]"),
        ):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                ctl_file = os.path.join(tmp, "baseml.ctl")
                bml = baseml.Baseml(
                    alignment=self.align_file,
                    tree=self.tree_file,
                    out_file=os.path.join(tmp, "result.out"),
                    working_dir=tmp,
                )
                bml.ctl_file = ctl_file
                bml.set_options(model=model, model_options=model_options, fix_kappa=0)
                bml.write_ctl_file()
                read_back = baseml.Baseml()
                read_back.read_ctl_file(ctl_file)
                self.assertEqual(read_back.get_option("model"), model)
                self.assertEqual(read_back.get_option("model_options"), model_options)
                self.assertEqual(read_back.get_option("fix_kappa"), 0)

    def testCtlFileExistsOnRead(self):
        self.assertRaises(IOError, self.bml.read_ctl_file, ctl_file="nonexistent")

    def testResultsValid(self):
        self.assertRaises((AttributeError, TypeError, OSError), baseml.read, [])

    def testResultsExist(self):
        self.assertRaises(IOError, baseml.read, "nonexistent")

    def testResultsParsable(self):
        self.assertRaises(ValueError, baseml.read, self.results_file)

    def testResultsLongRunLine(self):
        """Read a results file with a long run of dashes or digits quickly."""
        # The number pattern was once tried from every character of a run of
        # '-' or of digits, and each try scanned the rest of the run, so the
        # time grew as the square of the run length: 20,000 dashes took about
        # 18 s, 20,000 digits about 5 s. Run in a child process, so that a
        # regression fails, not hangs.
        code = r"""
import os, sys, tempfile
from Bio.Phylo.PAML import baseml
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "run.out")
    with open(path, "w") as handle:
        handle.write("BASEML (in paml version 4.9, March 2015)\n")
        handle.write(sys.argv[1] * 300000 + "\n")
    print(baseml.read(path)["version"])
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        for char in "-1":
            with self.subTest(char=char):
                try:
                    result = subprocess.run(
                        [sys.executable, "-c", code, char],
                        timeout=60,
                        capture_output=True,
                        text=True,
                        env=env,
                    )
                except subprocess.TimeoutExpired:
                    self.fail(f"baseml.read took over 60 s on 300,000 {char!r}")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, "4.9\n")

    def testParseAllVersions(self):
        folder = support.DATA / "PAML" / "Results" / "baseml" / "versions"
        for results_file in os.listdir(folder):
            file_path = os.path.join(folder, results_file)
            if os.path.isfile(file_path) and results_file[:6] == "baseml":
                results = baseml.read(file_path)
                self.assertEqual(len(results), 6)
                self.assertEqual(len(results["parameters"]), 7)

    def testParseModel(self):
        res_dir = os.path.join(self.results_dir, "baseml", "model")
        for results_file in os.listdir(res_dir):
            version = results_file.split("-")[1].split(".")[0]
            model = results_file[5]
            version_msg = "Improper parsing for model %s version %s" % (
                model,
                version.replace("_", "."),
            )
            results_path = os.path.join(res_dir, results_file)
            results = baseml.read(results_path)
            # There are 6 top-levels: parameters, tree, lnL, version,
            # tree length and lnL max
            self.assertEqual(len(results), 6, version_msg)
            self.assertIn("parameters", results, version_msg)
            params = results["parameters"]
            self.assertIn("alpha", params, version_msg)
            self.assertIn("rates", params, version_msg)
            self.assertIn("parameter list", params, version_msg)
            self.assertIn("rate frequencies", params, version_msg)
            if model in ["1", "3", "4", "5", "6"]:
                self.assertIn("kappa", params, version_msg)
            if model in ["7", "8"]:
                self.assertIn("base frequencies", params, version_msg)
                self.assertIn("rate parameters", params, version_msg)
                self.assertIn("Q matrix", params, version_msg)
                qmat = params["Q matrix"]
                self.assertEqual(len(qmat), 2, version_msg)
                self.assertIn("matrix", qmat)
                matrix = qmat["matrix"]
                self.assertEqual(len(matrix), 4, version_msg)
                self.assertEqual(len(matrix[0]), 4, version_msg)

    def testParseAlpha1Rho1(self):
        # Test the auto-discrete gamma model
        # Cannot test for baseml 4.3-4.5 due to bug in the program which
        # prevents this analysis from completing
        res_dir = os.path.join(self.results_dir, "baseml", "alpha1rho1")
        for results_file in os.listdir(res_dir):
            version = results_file.split("-")[1].split(".")[0]
            model = results_file[5]
            version_msg = "Improper parsing for model %s version %s" % (
                model,
                version.replace("_", "."),
            )
            results_path = os.path.join(res_dir, results_file)
            results = baseml.read(results_path)
            # There are 6 top-levels: parameters, tree, lnL, version,
            # tree length and lnL max
            self.assertEqual(len(results), 6, version_msg)
            self.assertIn("parameters", results, version_msg)
            params = results["parameters"]
            self.assertIn("rho", params, version_msg)
            self.assertIn("transition probs.", params, version_msg)
            trans_p = params["transition probs."]
            self.assertEqual(len(trans_p), 5, version_msg)
            self.assertEqual(len(trans_p[0]), 5, version_msg)

    def testParseNhomo(self):
        res_dir = os.path.join(self.results_dir, "baseml", "nhomo")
        for results_file in os.listdir(res_dir):
            version = results_file.split("-")[1].split(".")[0]
            n = results_file[5]
            version_msg = "Improper parsing for nhomo %s version %s" % (
                n,
                version.replace("_", "."),
            )
            results_path = os.path.join(res_dir, results_file)
            results = baseml.read(results_path)
            # There are 6 top-levels: parameters, tree, lnL, version,
            # tree length and lnL max
            self.assertEqual(len(results), 6, version_msg)
            self.assertIn("parameters", results, version_msg)
            params = results["parameters"]
            if n == "1":
                self.assertIn("base frequencies", params, version_msg)
            else:
                self.assertIn("nodes", params)
                nodes = params["nodes"]
                self.assertEqual(len(nodes), 8, version_msg)
                self.assertEqual(len(nodes[1]), 2, version_msg)

    def testParseSEs(self):
        res_dir = os.path.join(self.results_dir, "baseml", "SE")
        for results_file in os.listdir(res_dir):
            version = results_file.split("-")[1].split(".")[0]
            version_msg = f"Improper parsing for version {version.replace('_', '.')}"
            results_path = os.path.join(res_dir, results_file)
            results = baseml.read(results_path)
            # There are 6 top-levels: parameters, tree, lnL, version,
            # tree length and lnL max
            self.assertEqual(len(results), 6, version_msg)
            self.assertIn("parameters", results, version_msg)
            params = results["parameters"]
            self.assertIn("SEs", params, version_msg)

    def testParseParameterListOnlyAfterLnL(self):
        """Take the parameter list only from the line after the lnL line.

        The first line in the file with np numbers was once taken as the
        parameter list: with np 4 that was a base frequency row, with a nan
        in the real list it was the "rate:" line, and a match on the last
        line raised IndexError.
        """
        path = os.path.join(self.results_dir, "baseml", "model", "model0-4_7.out")
        with open(path) as handle:
            text = handle.read()
        real = (
            " 0.000004 0.000004 0.000004 0.004514 0.004515 0.000004 0.009061 999.000000"
        )
        self.assertIn(real, text)
        rate = "rate:   0.95611  0.98294  0.99967  1.01660  1.04468\n"
        nan_list = " 0.000004 nan 0.004514 0.004515 999.000000"
        cases = [
            ("np 4", "np:  4", " 0.000004 0.004514 0.004515 999.000000", None),
            ("nan in list", "np:  5", nan_list, None),
            ("match on last line", "np:  5", nan_list, rate),
        ]
        expected = {"np 4": "0.000004 0.004514 0.004515 999.000000"}
        with tempfile.TemporaryDirectory() as tmp:
            for label, np_text, param_list, last_line in cases:
                with self.subTest(label):
                    edited = text.replace("np:  8", np_text).replace(real, param_list)
                    if last_line:
                        edited = edited.rsplit("rate:", 1)[0] + last_line
                    out_file = os.path.join(tmp, "edited.out")
                    with open(out_file, "w") as handle:
                        handle.write(edited)
                    params = baseml.read(out_file)["parameters"]
                    self.assertEqual(params.get("parameter list"), expected.get(label))

    def testParseThreeDigitParameterCount(self):
        """Read np when ntime or np has 3 digits.

        PAML prints "lnL(ntime:%3d  np:%3d)", so at 100 or more there is no
        space after the colon. The count was then not read, and the
        parameter list and SEs were left out.
        """
        row = " ".join(["0.10000"] * 109)
        lines = [
            "lnL(ntime:107  np:109):   -100.000000      +0.000000\n",
            row + "\n",
            "SEs for parameters:\n",
            row + "\n",
        ]
        results, num_params = parse_basics(lines, {})
        self.assertEqual(num_params, 109)
        params = parse_parameters(lines, results, num_params)["parameters"]
        self.assertEqual(params["parameter list"], row)
        self.assertEqual(params["SEs"], row)

    def testParseSEsWithNan(self):
        """The line after "SEs for parameters:" is the SEs, even with a nan.

        With a nan in the row it has fewer than np numbers. The SEs flag
        then stayed set, and the "rate:" line was taken as the SEs.
        """
        lines = """\
lnL(ntime:  3  np:  3):   -100.000000      +0.000000
   4..1     4..2     4..3
  0.10000  0.20000  0.30000
SEs for parameters:
  0.01000      nan  0.03000

rate:   0.95611  0.98294  0.99967
""".splitlines(True)
        results, num_params = parse_basics(lines, {})
        params = parse_parameters(lines, results, num_params)["parameters"]
        self.assertEqual(params["parameter list"], "0.10000  0.20000  0.30000")
        self.assertEqual(params["SEs"], "0.01000      nan  0.03000")

    def testParseSEsAfterBlankLine(self):
        """A blank line after "SEs for parameters:" is skipped."""
        lines = """\
lnL(ntime:  3  np:  3):   -100.000000      +0.000000
   4..1     4..2     4..3
  0.10000  0.20000  0.30000
SEs for parameters:

  0.01000  0.02000  0.03000
""".splitlines(True)
        results, num_params = parse_basics(lines, {})
        params = parse_parameters(lines, results, num_params)["parameters"]
        self.assertEqual(params["SEs"], "0.01000  0.02000  0.03000")

    def testParseSEsMissing(self):
        """A line after "SEs for parameters:" that is not numbers is not SEs."""
        lines = """\
lnL(ntime:  3  np:  3):   -100.000000      +0.000000
   4..1     4..2     4..3
  0.10000  0.20000  0.30000
SEs for parameters:
rate:   0.95611  0.98294  0.99967
""".splitlines(True)
        results, num_params = parse_basics(lines, {})
        params = parse_parameters(lines, results, num_params)["parameters"]
        self.assertNotIn("SEs", params)

    def testParseSEsWithoutParameterList(self):
        """The SEs are read when the parameter list row is missing.

        "SEs for parameters:" right after the branch labels was taken as
        the parameter list candidate, so its SEs were skipped.
        """
        lines = """\
lnL(ntime:  3  np:  3):   -100.000000      +0.000000
   4..1     4..2     4..3
SEs for parameters:
  0.01000  0.02000  0.03000
""".splitlines(True)
        results, num_params = parse_basics(lines, {})
        params = parse_parameters(lines, results, num_params)["parameters"]
        self.assertNotIn("parameter list", params)
        self.assertEqual(params["SEs"], "0.01000  0.02000  0.03000")


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
