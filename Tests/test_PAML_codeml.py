# Copyright (C) 2011, 2015, 2016 by Brandon Invergo (b.invergo@gmail.com)
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for PAML codeml module."""

import itertools
import ntpath
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import support

import Bio
from Bio.Phylo.PAML import codeml
from Bio.Phylo.PAML._paml import _windows_command
from Bio.Phylo.PAML._paml import PamlError
from Bio.Phylo.PAML._parse_codeml import parse_model

SITECLASS_PARAMS = {0: 6, 1: 4, 2: 4, 3: 4, 7: 6, 8: 8, 22: 4}
SITECLASSES = {0: None, 1: 2, 2: 3, 3: 3, 7: 10, 8: 11, 22: 3}


class ModelParsingTests(unittest.TestCase):
    def test_missing_models(self):
        """Reject multi-model output truncated before the first model."""
        path = support.DATA / "PAML" / "Results" / "codeml" / "all_NSsites"
        text = (path / "all_NSsites-4_7.out").read_text()
        with tempfile.TemporaryDirectory() as directory:
            partial = pathlib.Path(directory) / "partial.out"
            partial.write_text(text[: text.index("Model 0:")])
            with self.assertRaisesRegex(ValueError, "Model"):
                codeml.read(partial)

    def test_incomplete_branch(self):
        """A branch with missing fields must not produce a partial dictionary."""
        with self.assertRaises(ValueError):
            parse_model(["  1..2  0.12  1.23  2.34\n"], {})

    def test_consecutive_tree_headers(self):
        """Each tree must retain its own label."""
        lines = ["dS tree:", "dN tree:", "(A:1,B:2);", "(A:3,B:4);"]
        result = parse_model(lines, {})
        self.assertEqual(result["dS tree"], lines[2])
        self.assertEqual(result["dN tree"], lines[3])


class ModTest(unittest.TestCase):
    align_dir = support.DATA / "PAML" / "Alignments"
    tree_dir = support.DATA / "PAML" / "Trees"
    ctl_dir = support.DATA / "PAML" / "Control_files"
    results_dir = support.DATA / "PAML" / "Results"
    working_dir = support.DATA / "PAML" / "codeml_test"

    align_file = os.path.join(align_dir, "alignment.phylip")
    tree_file = os.path.join(tree_dir, "species.tree")
    bad_tree_file = os.path.join(tree_dir, "bad.tree")
    out_file = os.path.join(results_dir, "test.out")
    results_file = os.path.join(results_dir, "bad_results.out")
    ctl_file = os.path.join(ctl_dir, "codeml", "codeml.ctl")

    def setUp(self):
        self.cml = codeml.Codeml()

    def tearDown(self):
        """Clean up any temporary files CODEML tests may create."""
        for filename in (
            self.out_file,
            "2NG.dN",
            "2NG.dS",
            "2NG.t",
            "codeml.ctl",
            "lnf",
            "rst",
            "rst1",
            "rub",
        ):
            if os.path.exists(filename):
                os.remove(filename)
        if os.path.exists(self.working_dir):
            for filename in os.listdir(self.working_dir):
                os.remove(os.path.join(self.working_dir, filename))
            os.rmdir(self.working_dir)

    def _configured_cml(self, cls=codeml.Codeml, working_dir=None, **overrides):
        kwargs = {
            "alignment": self.align_file,
            "tree": self.tree_file,
            "out_file": self.out_file,
            "working_dir": self.working_dir if working_dir is None else working_dir,
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    def _iter_results(self, subdir):
        res_dir = os.path.join(self.results_dir, "codeml", subdir)
        for results_file in sorted(os.listdir(res_dir)):
            version = results_file.split("-")[1].split(".")[0]
            msg = f"Improper parsing for version {version.replace('_', '.')}"
            yield version, msg, codeml.read(os.path.join(res_dir, results_file))

    def testInputAndOptionValidation(self):
        for attr, bad_val, exc in [
            ("alignment", [], (AttributeError, TypeError, OSError)),
            ("alignment", "nonexistent", (EnvironmentError, IOError)),
            ("tree", [], (AttributeError, TypeError, OSError)),
            ("tree", "nonexistent", (EnvironmentError, IOError)),
        ]:
            with self.subTest(init=attr, bad_val=bad_val):
                self.assertRaises(exc, codeml.Codeml, **{attr: bad_val})
                cml = self._configured_cml()
                setattr(cml, attr, bad_val)
                self.assertRaises(exc, cml.run)

        cml = self._configured_cml()
        cml.working_dir = []
        self.assertRaises((AttributeError, TypeError, OSError), cml.run)

        self.assertRaises((AttributeError, KeyError), self.cml.set_options, xxxx=1)
        self.assertRaises((AttributeError, KeyError), self.cml.get_option, "xxxx")

        for missing in ("alignment", "tree", "out_file"):
            with self.subTest(missing=missing):
                cml = self._configured_cml()
                setattr(cml, missing, None)
                self.assertRaises((AttributeError, ValueError), cml.run)

        cml = self._configured_cml(tree=self.bad_tree_file)
        self.assertRaises((EnvironmentError, PamlError), cml.run)

        cml = self._configured_cml()
        self.assertRaises((AttributeError, TypeError, OSError), cml.run, ctl_file=[])
        self.assertRaises((EnvironmentError, IOError), cml.run, ctl_file="nonexistent")
        self.assertRaises(
            (EnvironmentError, IOError), self.cml.read_ctl_file, ctl_file="nonexistent"
        )
        self.assertRaises((AttributeError, TypeError, OSError), codeml.read, [])
        self.assertRaises((EnvironmentError, IOError), codeml.read, "nonexistent")
        self.assertRaises(ValueError, codeml.read, self.results_file)

    def testRunCwdAndConcurrency(self):
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        cml = self._configured_cml()
        with self.assertRaises(FileNotFoundError):
            cml.run(command="no_such_paml_binary")
        self.assertEqual(os.getcwd(), cwd)
        with self.assertRaises(FileNotFoundError):
            cml.run(ctl_file="nonexistent")
        self.assertEqual(os.getcwd(), cwd)

        seen = []

        def fake_call(args, **kwargs):
            ctl = os.path.join(kwargs.get("cwd", ""), args[1])
            seen.append((os.getcwd(), os.path.isfile(ctl)))
            return 0

        with (
            mock.patch.object(os, "chdir") as chdir,
            mock.patch.object(subprocess, "call", fake_call),
        ):
            cml.run(parse=False)
        chdir.assert_not_called()
        self.assertEqual(seen, [(cwd, True)])
        self.assertEqual(os.getcwd(), cwd)

        # Overlapping runs in different threads (issue #569)
        barrier = threading.Barrier(2, timeout=30)
        t_seen = {}
        errors = []

        def threaded_call(args, cwd=None, **kwargs):
            barrier.wait()
            where = os.getcwd() if cwd is None else cwd
            t_seen[where] = (os.getcwd(), os.path.isfile(os.path.join(where, args[1])))
            barrier.wait()
            return 0

        def run_in(wdir):
            try:
                self._configured_cml(
                    out_file=os.path.join(wdir, "out.txt"), working_dir=wdir
                ).run(parse=False)
            except BaseException as err:  # noqa: BLE001
                barrier.abort()
                errors.append(err)

        with tempfile.TemporaryDirectory() as tmp:
            dirs = [os.path.join(tmp, "a"), os.path.join(tmp, "b")]
            threads = [threading.Thread(target=run_in, args=(d,)) for d in dirs]
            with mock.patch.object(subprocess, "call", threaded_call):
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
            self.assertEqual(errors, [])
            self.assertEqual(t_seen, dict.fromkeys(dirs, (cwd, True)))
        self.assertEqual(os.getcwd(), cwd)

    def testRelPathsOnAnotherDrive(self):
        cml = self._configured_cml()
        error = ValueError("path is on mount 'C:', start on mount 'D:'")
        with mock.patch.object(os.path, "relpath", side_effect=error):
            cml._set_rel_paths()
        self.assertEqual(cml._rel_alignment, os.path.abspath(self.align_file))
        self.assertEqual(cml._rel_tree, os.path.abspath(self.tree_file))
        self.assertEqual(cml._rel_out_file, os.path.abspath(self.out_file))

    def testRunSubclassWriteCtlFile(self):
        class MyCodeml(codeml.Codeml):
            def write_ctl_file(self):
                super().write_ctl_file()
                with open(self.ctl_file, "a") as handle:
                    handle.write("* written by MyCodeml\n")

        cml = self._configured_cml(cls=MyCodeml)
        seen = []

        def fake_call(args, cwd=None, **kwargs):
            with open(os.path.join(cwd, args[1])) as handle:
                seen.append(handle.read().endswith("* written by MyCodeml\n"))
            return 0

        with mock.patch.object(subprocess, "call", fake_call):
            cml.run(parse=False)
        self.assertEqual(seen, [True])
        self.assertEqual(cml.ctl_file, "codeml.ctl")
        self.assertFalse(os.path.exists("codeml.ctl"))

    def testRunCtlFileThroughSymlink(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = os.path.join(tmp.name, "work")
        target = os.path.join(tmp.name, "real", "sub")
        os.makedirs(work)
        os.makedirs(target)
        try:
            os.symlink(target, os.path.join(work, "link"))
        except (OSError, NotImplementedError):
            self.skipTest("cannot make a symbolic link here")
        new_name = os.path.join("link", os.pardir, "mine.ctl")

        class MyCodeml(codeml.Codeml):
            def write_ctl_file(self):
                self.ctl_file = new_name
                super().write_ctl_file()

        seen = []
        cml = self._configured_cml(cls=MyCodeml, working_dir=work)
        with mock.patch.object(
            subprocess,
            "call",
            lambda args, cwd=None, **kw: (
                seen.append(os.path.isfile(os.path.join(cwd, args[1]))),
                0,
            )[1],
        ):
            cml.run(parse=False)
        self.assertEqual(seen, [True])
        written, not_written = (
            (work, os.path.join(tmp.name, "real"))
            if os.name == "nt"
            else (os.path.join(tmp.name, "real"), work)
        )
        self.assertTrue(os.path.isfile(os.path.join(written, "mine.ctl")))
        self.assertFalse(os.path.exists(os.path.join(not_written, "mine.ctl")))

    def testRunSubclassChoosesCtlFile(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        with open("mine.ctl", "w") as handle:
            handle.write("caller's file\n")

        class MyCodeml(codeml.Codeml):
            def write_ctl_file(self):
                self.ctl_file = new_name
                super().write_ctl_file()

        for new_name in (os.path.join(self.working_dir, "mine.ctl"), "mine.ctl"):
            with self.subTest(new_name=new_name):
                seen = []
                os.makedirs(self.working_dir, exist_ok=True)
                ctl_path = os.path.join(self.working_dir, "mine.ctl")
                if os.path.exists(ctl_path):
                    os.remove(ctl_path)
                cml = self._configured_cml(cls=MyCodeml)
                with mock.patch.object(
                    subprocess,
                    "call",
                    lambda args, cwd=None, _seen=seen, **kw: (
                        _seen.append(os.path.isfile(os.path.join(cwd, args[1]))),
                        0,
                    )[1],
                ):
                    cml.run(parse=False)
                self.assertEqual(seen, [True])
                self.assertEqual(cml.ctl_file, new_name)
                self.assertTrue(os.path.isfile(ctl_path))
                with open("mine.ctl") as handle:
                    self.assertEqual(handle.read(), "caller's file\n")

    def testWindowsCommandResolution(self):
        wd = "C:\\work"
        with mock.patch.object(ntpath, "isfile", lambda p: p == "C:\\work\\codeml.exe"):
            for command, expected in [
                (".\\codeml.exe", "C:\\work\\.\\codeml.exe"),
                ("bin\\codeml.exe", "C:\\work\\bin\\codeml.exe"),
                ("D:\\paml\\codeml.exe", "D:\\paml\\codeml.exe"),
                ("codeml", "C:\\work\\codeml.exe"),
                ("codeml.exe", "C:\\work\\codeml.exe"),
                ("baseml", "baseml"),
                (pathlib.PureWindowsPath("codeml"), "C:\\work\\codeml.exe"),
                (b"codeml", "C:\\work\\codeml.exe"),
            ]:
                with self.subTest(command=command):
                    self.assertEqual(
                        _windows_command(command, wd, path=ntpath), expected
                    )
            self.assertEqual(
                _windows_command("codeml", b"C:\\work", path=ntpath),
                "C:\\work\\codeml.exe",
            )

        files = {
            "C:\\caller\\codeml.exe",
            "C:\\work\\codeml.exe",
            "C:\\bin\\codeml.exe",
            "C:\\caller\\baseml.exe",
            "C:\\bin\\baseml.exe",
            "C:\\work\\tools\\yn00.exe",
            "C:\\caller\\evolver.exe",
            "C:\\Program Files\\PAML\\mcmctree.exe",
        }
        path_env = 'C:\\bin;tools;"C:\\Program Files\\PAML"'
        with (
            mock.patch.object(ntpath, "isfile", files.__contains__),
            mock.patch.dict(os.environ, {"PATH": path_env}),
        ):
            for command, expected in [
                ("codeml", "C:\\work\\codeml.exe"),
                ("baseml", "C:\\bin\\baseml.exe"),
                ("yn00", "C:\\work\\tools\\yn00.exe"),
                ("evolver", "evolver"),
                ("mcmctree", "C:\\Program Files\\PAML\\mcmctree.exe"),
            ]:
                with self.subTest(path_command=command):
                    self.assertEqual(
                        _windows_command(command, wd, path=ntpath), expected
                    )

        os.makedirs(self.working_dir, exist_ok=True)
        with open(os.path.join(self.working_dir, "codeml.exe"), "w"):
            pass
        seen = []
        cml = self._configured_cml()
        with (
            mock.patch.object(
                subprocess, "call", lambda args, **kw: (seen.append(args[0]), 0)[1]
            ),
            mock.patch.object(os, "name", "nt"),
        ):
            cml.run(parse=False)
        self.assertEqual(seen, [os.path.join(self.working_dir, "codeml.exe")])

    def testCtlFileValidOnRead(self):
        self.assertRaises(
            (AttributeError, TypeError, OSError), self.cml.read_ctl_file, []
        )
        for bad_name, exc in [
            ("bad1.ctl", (AttributeError, KeyError)),
            ("bad2.ctl", AttributeError),
            ("bad3.ctl", TypeError),
        ]:
            self.assertRaises(
                exc, self.cml.read_ctl_file, os.path.join(self.ctl_dir, bad_name)
            )
        target_options = {
            "noisy": 0,
            "verbose": 0,
            "runmode": 0,
            "seqtype": 1,
            "CodonFreq": 2,
            "ndata": None,
            "clock": 0,
            "aaDist": None,
            "aaRatefile": None,
            "model": 0,
            "NSsites": [0],
            "icode": 0,
            "Mgene": 0,
            "fix_kappa": 0,
            "kappa": 4.54006,
            "fix_omega": 0,
            "omega": 1,
            "fix_alpha": 1,
            "alpha": 0,
            "Malpha": 0,
            "ncatG": None,
            "getSE": 0,
            "RateAncestor": 0,
            "Small_Diff": None,
            "cleandata": 1,
            "fix_blength": 1,
            "method": 0,
            "rho": None,
            "fix_rho": None,
        }
        self.cml.read_ctl_file(self.ctl_file)
        self.assertEqual(self.cml._options, target_options)

    def testResultsLongRunLine(self):
        """Read a results file with a long run of dashes or digits quickly."""
        code = (
            "import os, sys, tempfile\n"
            "from Bio.Phylo.PAML import codeml\n"
            "with tempfile.TemporaryDirectory() as tmp:\n"
            "    path = os.path.join(tmp, 'run.out')\n"
            "    with open(path, 'w') as h:\n"
            "        h.write('CODONML (in paml version 4.9, March 2015)\\n')\n"
            "        h.write(sys.argv[1] * 300000 + '\\n')\n"
            "    print(codeml.read(path)['version'])\n"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        for char in "-1":
            with self.subTest(char=char):
                result = subprocess.run(
                    [sys.executable, "-c", code, char],
                    check=False,
                    timeout=60,
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, "4.9\n")

    def testParseModelEdgeCases(self):
        """Edge cases for parse_model: parameter list, NaN, SEs, np=0, 3-digit np."""
        # Parameter list only taken after lnL; branches preserved
        lines = (
            "lnL(ntime:  5  np:  8):   -1000.000000      +0.000000\n"
            "   0.10000  0.20000  0.30000  0.40000  0.50000  2.00000  0.80000  0.30000\n"
            "   6..1      0.100   200.0    100.0   0.3000  0.0200  0.0700   4.0   7.0\n"
            "   6..2      0.200   200.0    100.0   0.3000  0.0400  0.1400   8.0  14.0\n"
        ).splitlines(True)
        params = parse_model(lines, {})["parameters"]
        self.assertEqual(
            params["parameter list"],
            "0.10000  0.20000  0.30000  0.40000  0.50000  2.00000  0.80000  0.30000",
        )
        self.assertEqual(list(params["branches"]), ["6..1", "6..2"])

        tree = "(1: 0.10000, 2: 0.20000, 3: 0.30000);"
        cases = [
            (
                "param_nan",
                f"lnL(ntime:  2  np:  3): -100.0 +0.0\n 4..1 4..2\n 0.10000 nan 0.30000\nSEs for parameters:\n 0.01000 0.02000 0.03000\n\n{tree}\n",
                None,
                "0.01000 0.02000 0.03000",
                tree,
            ),
            (
                "se_nan",
                f"lnL(ntime:  3  np:  3): -100.0 +0.0\n 4..1 4..2 4..3\n 0.10000 0.20000 0.30000\nSEs for parameters:\n 0.01000 nan 0.03000\n\n{tree}\n",
                "0.10000 0.20000 0.30000",
                "0.01000 nan 0.03000",
                tree,
            ),
            (
                "se_after_blank",
                f"lnL(ntime:  3  np:  3): -100.0 +0.0\n 4..1 4..2 4..3\n 0.10000 0.20000 0.30000\nSEs for parameters:\n\n 0.01000 0.02000 0.03000\n\n{tree}\n",
                "0.10000 0.20000 0.30000",
                "0.01000 0.02000 0.03000",
                tree,
            ),
            (
                "se_missing",
                f"lnL(ntime:  3  np:  3): -100.0 +0.0\n 4..1 4..2 4..3\n 0.10000 0.20000 0.30000\nSEs for parameters:\n{tree}\n",
                "0.10000 0.20000 0.30000",
                None,
                tree,
            ),
        ]
        for label, text, exp_plist, exp_ses, exp_tree in cases:
            with self.subTest(case=label):
                res = parse_model(text.splitlines(True), {})
                self.assertEqual(res["parameters"].get("parameter list"), exp_plist)
                self.assertEqual(res["parameters"].get("SEs"), exp_ses)
                self.assertEqual(res["tree"], exp_tree)

        # np == 0
        res = parse_model(
            (
                "lnL(ntime:  0  np:  0):   -100.000000      +0.000000\n\n"
                "Note: Branch length is defined as number of nucleotide substitutions per codon.\n\n"
                "tree length =   0.00000\n"
            ).splitlines(True),
            {},
        )
        self.assertNotIn("parameter list", res.get("parameters", {}))
        self.assertEqual(res["tree length"], 0.0)

        # 3-digit ntime and np
        row = " ".join(["0.10000"] * 109)
        params = parse_model(
            [
                "lnL(ntime:107  np:109):   -100.000000      +0.000000\n",
                row + "\n",
                "SEs for parameters:\n",
                row + "\n",
            ],
            {},
        )["parameters"]
        self.assertEqual(params["parameter list"], row)
        self.assertEqual(params["SEs"], row)

    def testParseNSsitesModels(self):
        """Parse SE, all_NSsites, NSsite3, branchsiteA, clademodelC, ngene/mgene, freeratio, m2a_rel."""
        # (subdir, top_len, model_nums, model_len, param_counts, extra_checks)
        specs = [
            ("SE", 4, [0], 5, {0: SITECLASS_PARAMS[0] + 1}, {"SEs": None}),
            (
                "all_NSsites",
                4,
                [0, 1, 2, 3, 7, 8],
                5,
                {m: SITECLASS_PARAMS[m] for m in (0, 1, 2, 3, 7, 8)},
                {"branches": 7},
            ),
            ("NSsite3", 5, [3], 5, {3: SITECLASS_PARAMS[3]}, {"site classes": 4}),
            (
                "branchsiteA",
                5,
                [2],
                5,
                {2: SITECLASS_PARAMS[2] - 1},
                {"site classes": SITECLASSES[2] + 1, "branch_types": 2},
            ),
            (
                "clademodelC",
                5,
                [2],
                5,
                {2: SITECLASS_PARAMS[2] - 1},
                {"site classes": SITECLASSES[2], "branch_types": 2},
            ),
            ("ngene2_mgene02", 4, [0], 5, {0: 4}, {"rates": 2}),
            ("ngene2_mgene34", 4, [0], 5, {0: 3}, {"rates": 2, "genes": 2}),
            (
                "freeratio",
                4,
                [0],
                8,
                {0: SITECLASS_PARAMS[0]},
                {"branches": 7, "omega": 7},
            ),
            ("m2a_rel", None, [22], 5, {22: SITECLASS_PARAMS[22]}, {}),
        ]
        for subdir, top_len, model_nums, model_len, param_counts, extra in specs:
            for version, msg, results in self._iter_results(subdir):
                with self.subTest(subdir=subdir, version=version):
                    if top_len is not None:
                        self.assertEqual(len(results), top_len, msg)
                    if subdir == "NSsite3":
                        self.assertEqual(results["site-class model"], "discrete", msg)
                    models = results["NSsites"]
                    self.assertEqual(len(models), len(model_nums), msg)
                    for m in model_nums:
                        model = models[m]
                        self.assertEqual(len(model), model_len, msg)
                        params = model["parameters"]
                        self.assertEqual(len(params), param_counts[m], msg)
                        if "SEs" in extra:
                            self.assertIn("SEs", params, msg)
                        for key in ("branches", "rates", "genes", "omega"):
                            if key in extra:
                                self.assertEqual(len(params[key]), extra[key], msg)
                        if "site classes" in extra:
                            sc = params["site classes"]
                            self.assertEqual(len(sc), extra["site classes"], msg)
                            if "branch_types" in extra:
                                for cls_num in range(extra["site classes"]):
                                    self.assertEqual(len(sc[cls_num]), 2, msg)
                                    self.assertEqual(
                                        len(sc[cls_num]["branch types"]),
                                        extra["branch_types"],
                                        msg,
                                    )
                        elif "site classes" in params:
                            self.assertEqual(
                                len(params["site classes"]), SITECLASSES[m], msg
                            )

        # Site-class omegas are floats (and M0 tree / M7 site classes check)
        res = codeml.read(
            os.path.join(
                self.results_dir, "codeml", "all_NSsites", "all_NSsites-4_7.out"
            )
        )
        sc = res["NSsites"][2]["parameters"]["site classes"]
        self.assertEqual(
            sc,
            {
                0: {"proportion": 1.0, "omega": 0.0},
                1: {"proportion": 0.0, "omega": 1.0},
                2: {"proportion": 0.0, "omega": 1.0},
            },
        )
        for item in sc.values():
            self.assertIsInstance(item["omega"], float)

    def testParseNgene2Mgene1AndBadGenes(self):
        for version, msg, results in self._iter_results("ngene2_mgene1"):
            self.assertEqual(len(results), 4, msg)
            genes = results["genes"]
            self.assertEqual(len(genes), 2, msg)
            self.assertEqual(len(genes[0]), 5, msg)
            self.assertEqual(len(genes[0]["parameters"]), SITECLASS_PARAMS[0], msg)

        results_path = os.path.join(
            self.results_dir, "codeml", "ngene2_mgene1", "ngene2_mgene1-4_5.out"
        )
        with open(results_path) as handle:
            text = handle.read()
        header, gene1, gene2 = (
            "(2 genes: separate data)",
            "\nGene  1  ls:",
            "\nGene  2  ls:",
        )
        cases = [
            (
                text.replace(header, "(100000 genes: separate data)"),
                "expected 100000 Gene blocks, found 2",
            ),
            (
                text.replace(header, "(1 genes: separate data)"),
                "expected 1 Gene blocks, found 2",
            ),
            (text[: text.index(gene1)], "expected 2 Gene blocks, found 0"),
            (text[: text.index(gene2)], "expected 2 Gene blocks, found 1"),
            (
                text.replace(gene2, "\nGene  0  ls:"),
                "expected Gene 2, found Gene 0",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_path = os.path.join(tmp_dir, "bad.out")
            for bad_text, message in cases:
                with self.subTest(message=message):
                    with open(bad_path, "w") as handle:
                        handle.write(bad_text)
                    with self.assertRaises(ValueError) as cm:
                        codeml.read(bad_path)
                    self.assertEqual(
                        str(cm.exception), f"Invalid results file: {message}"
                    )

    def testParsePairwiseAndAA(self):
        for version, msg, results in self._iter_results("pairwise"):
            self.assertEqual(len(results), 5, msg)
            pairwise = results["pairwise"]
            self.assertGreaterEqual(len(pairwise), 2, msg)
            for seq1, seq2 in itertools.combinations(pairwise, 2):
                for a, b in ((seq1, seq2), (seq2, seq1)):
                    params = pairwise[a][b]
                    self.assertEqual(len(params), 7, msg)
                    for key in ("t", "S", "N", "omega", "dN", "dS", "lnL"):
                        self.assertIsInstance(params[key], float)
                        if key != "lnL":
                            self.assertGreaterEqual(params[key], 0)

        for version, msg, results in self._iter_results("aa_model0"):
            self.assertIn("lnL max", results, msg)
            if version == "4_1":
                self.assertEqual(len(results), 4, msg)
            else:
                self.assertEqual(len(results), 5, msg)
                self.assertEqual(len(results["distances"]), 1, msg)
            if version == "4_7":
                self.assertIn("Homo_sapie: 0.00000", results["NSsites"][0]["tree"])

        for version, msg, results in self._iter_results("aa_pairwise"):
            self.assertEqual(len(results), 4, msg)
            self.assertIn("lnL max", results, msg)
            self.assertEqual(len(results["distances"]), 2, msg)

        results = codeml.read(
            os.path.join(self.results_dir, "codeml", "tree_regexp_versatility.out")
        )
        self.assertTrue(results["NSsites"][0]["tree"])


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
