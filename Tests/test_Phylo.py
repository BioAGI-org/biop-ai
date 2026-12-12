# Copyright (C) 2009 by Eric Talevich (eric.talevich@gmail.com)
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Unit tests for the Bio.Phylo module."""

import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
import warnings
from io import StringIO

import support

import Bio
from Bio import BiopythonWarning
from Bio import Phylo
from Bio.Nexus.Nexus import NexusError
from Bio.Phylo import Newick
from Bio.Phylo import PhyloXML
from Bio.Phylo.TreeConstruction import DistanceMatrix
from Bio.Phylo.TreeConstruction import DistanceTreeConstructor

EX_NEWICK = support.DATA / "Nexus" / "int_node_labels.nwk"
EX_NEWICK2 = support.DATA / "Nexus" / "test.new"
EX_NEXUS = support.DATA / "Nexus" / "test_Nexus_input.nex"
EX_NEXUS2 = support.DATA / "Nexus" / "bats.nex"
EX_NEWICK_BOM = support.DATA / "Nexus" / "ByteOrderMarkFile.nwk"

EX_APAF = support.DATA / "PhyloXML" / "apaf.xml"
EX_BCL2 = support.DATA / "PhyloXML" / "bcl_2.xml"
EX_DIST = support.DATA / "PhyloXML" / "distribution.xml"
EX_PHYLO = support.DATA / "PhyloXML" / "phyloxml_examples.xml"


def _phyloxml_two_clade(rooted, left_conf, right_conf, extra=""):
    return (
        '<phyloxml xmlns="http://www.phyloxml.org">'
        f'<phylogeny rooted="{rooted}"><clade>'
        f"<clade><branch_length>1</branch_length>{left_conf}"
        "<clade><name>A</name></clade><clade><name>B</name></clade></clade>"
        f"<clade><branch_length>1</branch_length>{right_conf}"
        "<clade><name>C</name></clade><clade><name>D</name></clade></clade>"
        f"{extra}</clade></phylogeny></phyloxml>"
    )


class IOTests(unittest.TestCase):
    """Tests for parsing and writing the supported formats."""

    MRBAYES_CONSENSUS = (
        "#NEXUS\nbegin trees;\n"
        "   translate 1 A, 2 B, 3 C;\n"
        "   tree con_50_majrule = [&U] "
        '(1[&prob=1.00000000e+00,prob_stddev=0.00000000e+00,prob(percent)="100"]'
        ":1.0e-01[&length_mean=1.0e-01,length_95%HPD={9.0e-02,1.1e-01}],"
        '(2[&prob=1.00000000e+00,prob_stddev=0.00000000e+00,prob(percent)="100"]'
        ":2.0e-01[&length_mean=2.0e-01,length_95%HPD={1.9e-01,2.1e-01}],"
        '3[&prob=1.00000000e+00,prob_stddev=0.00000000e+00,prob(percent)="100"]'
        ":3.0e-01[&length_mean=3.0e-01,length_95%HPD={2.9e-01,3.1e-01}])"
        '[&prob=9.5e-01,prob_stddev=1.0e-02,prob(percent)="95"]'
        ":4.0e-01[&length_mean=4.0e-01,length_95%HPD={3.9e-01,4.1e-01}]);\n"
        "end;\n"
    )

    def test_read_fixtures(self):
        """Read Newick and Nexus fixture files (single, BOM, multi-tree, comments)."""
        for path, fmt, n_tips in (
            (EX_NEWICK, "newick", 28),
            (EX_NEWICK2, "newick", 33),
            (EX_NEXUS2, "nexus", 658),
        ):
            with self.subTest(path=path.name):
                self.assertEqual(len(Phylo.read(path, fmt).get_terminals()), n_tips)

        tree = Phylo.read(EX_NEWICK2, "newick")
        self.assertEqual(tree.find_any("Homo sapiens").comment, "modern human")
        self.assertEqual(
            tree.find_any("Equus caballus").comment,
            "wild horse; also 'Equus ferus caballus'",
        )
        self.assertEqual(tree.root.confidence, 80)
        self.assertEqual(
            Phylo.read(
                EX_NEWICK2, "newick", comments_are_confidence=True
            ).root.confidence,
            100,
        )

        with open(EX_NEWICK_BOM, encoding="utf-8") as handle:
            self.assertEqual(len(Phylo.read(handle, "newick").get_terminals()), 3)

        trees = list(Phylo.parse(EX_NEXUS, "nexus"))
        self.assertEqual([len(t.get_terminals()) for t in trees], [9, 9, 9])

    def test_deep_trees(self):
        """Read Nexus and write Newick trees nested deeper than the recursion limit."""
        depth = 5000
        newick = "t1"
        for i in range(2, depth + 1):
            newick = f"({newick},t{i})"
        tree = Phylo.read(
            StringIO(f"#NEXUS\nbegin trees;\ntree deep = {newick};\nend;\n"), "nexus"
        )
        clade = tree.root
        for level in range(depth - 1):
            self.assertEqual(len(clade.clades), 2)
            self.assertEqual(clade.clades[1].name, f"t{depth - level}")
            clade = clade.clades[0]
        self.assertEqual((clade.clades, clade.name), ([], "t1"))

        newick_bl = "t1:1"
        for i in range(2, depth + 1):
            newick_bl = f"({newick_bl},t{i}:1):1"
        tree = Phylo.read(StringIO(newick_bl + ";"), "newick")
        out = StringIO()
        Phylo.write(tree, out, "newick")
        self.assertEqual(out.getvalue(), newick_bl + ";\n")
        out_plain = StringIO()
        Phylo.write(tree, out_plain, "newick", plain=True)
        self.assertEqual(out_plain.getvalue(), newick_bl.replace(":1", "") + ";\n")

    def test_nexus_read_values_and_comments(self):
        """Nexus values, negative zero, quoted numbers, comments, translate errors."""
        tree = Phylo.read(
            StringIO(
                "#NEXUS\nbegin trees;\n"
                "translate 1 'Homo sapiens', 2 Pan, 3 Gorilla;\n"
                "tree t = [&R] [&W 0.5] ((1:0.1[&rate=1.5],2)95:0.3,3)80;\nend;\n"
            ),
            "nexus",
        )
        self.assertEqual((tree.name, tree.rooted, tree.weight), ("t", True, 0.5))
        inner, gorilla = tree.root.clades
        human, pan = inner.clades
        self.assertEqual(
            [c.name for c in (human, pan, gorilla)],
            ["'Homo sapiens'", "Pan", "Gorilla"],
        )
        self.assertIsInstance(inner.confidence, float)
        self.assertEqual((inner.confidence, inner.branch_length), (95.0, 0.3))
        self.assertEqual((tree.root.branch_length, tree.root.confidence), (80.0, None))
        self.assertEqual((pan.branch_length, gorilla.branch_length), (0.0, 0.0))
        self.assertEqual((human.comment, human.branch_length), ("[&rate=1.5]", 0.1))

        # Negative zero branch length
        inner = Phylo.read(
            StringIO("#NEXUS\nbegin trees;\ntree t = ((a,b)-0.0,c);\nend;\n"), "nexus"
        ).root.clades[0]
        self.assertEqual(math.copysign(1, inner.branch_length), -1)

        # Quoted numeric internal labels stay names
        first, second = Phylo.read(
            StringIO(
                "#NEXUS\nbegin trees;\ntree t = ((a,b)'95',(c,d)'0.5':0.2);\nend;\n"
            ),
            "nexus",
        ).root.clades
        self.assertEqual(
            (first.name, first.confidence, first.branch_length), ("95", None, 0.0)
        )
        self.assertEqual(
            (second.name, second.confidence, second.branch_length), ("0.5", None, 0.2)
        )

        # Comment after colon (BEAST style) and inside number
        inner, c = Phylo.read(
            StringIO(
                "#NEXUS\nbegin trees;\ntranslate 1 A, 2 B, 3 C;\n"
                "tree t = ((1:[&rate=1.5]0.1,2)95:[&rate=0.5] 0.3,3);\nend;\n"
            ),
            "nexus",
        ).root.clades
        a, b = inner.clades
        self.assertEqual([a.name, b.name, c.name], ["A", "B", "C"])
        self.assertEqual((a.branch_length, a.comment), (0.1, "[&rate=1.5]"))
        self.assertEqual(
            (inner.confidence, inner.branch_length, inner.comment),
            (95.0, 0.3, "[&rate=0.5]"),
        )

        a, inner, d = Phylo.read(
            StringIO(
                "#NEXUS\nbegin trees;\n"
                "tree t = (a:-[&x]0.1,(b,c)9[&y]5:0.2,d:2[&z]e-1);\nend;\n"
            ),
            "nexus",
        ).root.clades
        self.assertEqual((a.name, a.branch_length, a.comment), ("a", -0.1, "[&x]"))
        self.assertEqual(
            (inner.confidence, inner.branch_length, inner.comment), (95.0, 0.2, "[&y]")
        )
        self.assertEqual((d.name, d.branch_length, d.comment), ("d", 0.2, "[&z]"))

        # Failed TRANSLATE lookup names the first missing taxon in preorder
        with self.assertRaisesRegex(NexusError, "Unable to substitute 3 "):
            Phylo.read(
                StringIO(
                    "#NEXUS\nbegin trees;\ntranslate 1 a, 2 b;\n"
                    "tree t = (1,(2,3),4);\nend;\n"
                ),
                "nexus",
            )

    def test_nexus_comments_round_trip(self):
        """MrBayes two-comment and BEAST one-comment NEXUS round-trip."""
        tree = Phylo.read(StringIO(self.MRBAYES_CONSENSUS), "nexus")
        a, inner = tree.root.clades
        b, c = inner.clades
        self.assertEqual([a.name, b.name, c.name], ["A", "B", "C"])
        self.assertEqual(
            [a.branch_length, inner.branch_length, b.branch_length, c.branch_length],
            [0.1, 0.4, 0.2, 0.3],
        )
        self.assertEqual(
            a.comment,
            '[&prob=1.00000000e+00,prob_stddev=0.00000000e+00,prob(percent)="100"]'
            "[&length_mean=1.0e-01,length_95%HPD={9.0e-02,1.1e-01}]",
        )
        self.assertEqual(
            inner.comment,
            '[&prob=9.5e-01,prob_stddev=1.0e-02,prob(percent)="95"]'
            "[&length_mean=4.0e-01,length_95%HPD={3.9e-01,4.1e-01}]",
        )
        self.assertIsNone(tree.root.comment)

        handle = StringIO()
        Phylo.write(tree, handle, "nexus")
        self.assertIn("A:0.1" + a.comment, handle.getvalue())
        handle.seek(0)
        tree2 = Phylo.read(handle, "nexus")
        self.assertEqual(
            [(n.name, n.branch_length, n.comment) for n in tree2.find_clades()],
            [(n.name, n.branch_length, n.comment) for n in tree.find_clades()],
        )

        # Single BEAST comment round-trips in NEXUS; Newick escapes brackets
        tree = Phylo.read(
            StringIO("#NEXUS\nbegin trees;\ntree t = (a[&rate=1.5]:0.1,b);\nend;\n"),
            "nexus",
        )
        handle = StringIO()
        Phylo.write(tree, handle, "nexus")
        handle.seek(0)
        self.assertEqual(
            Phylo.read(handle, "nexus").root.clades[0].comment, "[&rate=1.5]"
        )
        self.assertEqual(
            tree.format("newick").strip(), r"(a:0.1[\[&rate=1.5\]],b:0):0;"
        )

    def test_newick_write_confidences_and_comments(self):
        """Newick writing of internal labels, unnamed/named confidences, and comments."""
        # Internal node labels retained
        mem = StringIO()
        Phylo.write(Phylo.read(StringIO("(A,B,(C,D)E)F;"), "newick"), mem, "newick")
        mem.seek(0)
        tree2 = Phylo.read(mem, "newick")
        self.assertEqual(tree2.count_terminals(), 4)
        self.assertEqual({c.name for c in tree2.get_nonterminals()}, {"E", "F"})

        # Unnamed clade confidence written as label
        tree = Phylo.read(StringIO("((C:0.16,D:0.14)98:0.46,A:0.11);"), "newick")
        nwk = tree.format("newick").strip()
        self.assertEqual(nwk, "((C:0.16,D:0.14)98.00:0.46,A:0.11):0;")
        inner = Phylo.read(StringIO(nwk), "newick").root.clades[0]
        self.assertEqual([inner.name, inner.confidence], [None, 98.0])

        # Named clade confidence written as comment; round-trips with comments_are_confidence
        tree = Phylo.read(StringIO("(A:1,B:1)N1:0.5;"), "newick")
        tree.root.confidence = 0.9
        nwk = tree.format("newick").strip()
        self.assertEqual(nwk, "(A:1,B:1)N1:0.5[0.90];")
        root = Phylo.read(StringIO(nwk), "newick").root
        self.assertEqual(
            [root.name, root.confidence, root.comment], ["N1", None, "0.90"]
        )
        tree = Phylo.read(StringIO(nwk), "newick", comments_are_confidence=True)
        self.assertEqual([tree.root.name, tree.root.confidence], ["N1", 0.9])
        nex = StringIO()
        Phylo.write(tree, nex, "nexus")
        nex.seek(0)
        root = Phylo.read(nex, "nexus").root
        self.assertEqual([root.name, root.confidence], ["N1", None])

        # comments_are_confidence round-trip and changed confidence
        nwk = "(A:0.22,(B:0.12,(C:0.02,D:0.02)E:0.1[99])F:0.1[98]):0;"
        tree = Phylo.read(StringIO(nwk), "newick", comments_are_confidence=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(tree.format("newick").strip(), nwk)
            for clade in tree.get_nonterminals():
                if clade.confidence is not None:
                    clade.confidence /= 100
            self.assertEqual(
                tree.format("newick").strip(),
                "(A:0.22,(B:0.12,(C:0.02,D:0.02)E:0.1[0.99])F:0.1[0.98]):0;",
            )

        # Rerooting moves support values of Q and R, not stale comments
        tree = Phylo.read(
            StringIO(
                "((((A:0.1,B:0.1)P:0.1[91],C:0.1)Q:0.1[82],D:0.1)R:0.1[73],G:0.1);"
            ),
            "newick",
            comments_are_confidence=True,
        )
        tree.root_with_outgroup("A")
        tree = Phylo.read(
            StringIO(tree.format("newick").strip()),
            "newick",
            comments_are_confidence=True,
        )
        sup = {c.name: c.confidence for c in tree.get_nonterminals() if c.name}
        self.assertEqual([sup["Q"], sup["R"]], [91, 82])

        # Named clade with both confidence and comment
        root = Newick.Clade(
            branch_length=0.1,
            name="E",
            clades=[Newick.Clade(name="A"), Newick.Clade(name="B")],
            confidence=50,
            comment="note",
        )
        tree = Newick.Tree(root=root)
        with self.assertWarnsRegex(
            BiopythonWarning, "^Clade 'E' has a comment, so its confidence 50 was"
        ):
            self.assertEqual(tree.format("newick").strip(), "(A:0,B:0)E:0.1[note];")
        root.comment = "50"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(tree.format("newick").strip(), "(A:0,B:0)E:0.1[50];")
        root.comment = "40"
        with self.assertWarnsRegex(BiopythonWarning, "^Clade 'E' has a comment"):
            self.assertEqual(tree.format("newick").strip(), "(A:0,B:0)E:0.1[40];")

        # Numeric comment not read as confidence is preserved with warning
        tree = Phylo.read(
            StringIO("(A:1,B:1)N1:0.9[2024];"), "newick", values_are_confidence=True
        )
        self.assertEqual([tree.root.confidence, tree.root.comment], [0.9, "2024"])
        with self.assertWarnsRegex(BiopythonWarning, "^Clade 'N1' has a comment"):
            self.assertEqual(tree.format("newick").strip(), "(A:0,B:0)N1:0[2024];")
        tree = Phylo.read(StringIO("(A:1,B:1)N1:0.9[12.5];"), "newick")
        tree.root.confidence = 0.75
        with self.assertWarnsRegex(BiopythonWarning, "^Clade 'N1' has a comment"):
            self.assertEqual(tree.format("newick").strip(), "(A:1,B:1)N1:0.9[12.5];")

    def test_newick_parsing_and_formatting_details(self):
        """Sci-not, whitespace after colon, colons in quotes/comments, distances, quotes."""
        tree = Phylo.read(StringIO("(foo:1e-1,bar:0.1)"), "newick")
        self.assertEqual(tree.clade[0].name, "foo")
        self.assertAlmostEqual(tree.clade[0].branch_length, 0.1)

        tree = Phylo.read(
            StringIO("((a:  0.1,b:\t0.2)0.95 : \t0.3,c:\n    0.4);"), "newick"
        )
        inner, c = tree.root.clades
        a, b = inner.clades
        self.assertEqual([a.name, b.name, inner.name, c.name], ["a", "b", None, "c"])
        self.assertEqual(
            [a.branch_length, b.branch_length, inner.branch_length, c.branch_length],
            [0.1, 0.2, 0.3, 0.4],
        )
        self.assertEqual(inner.confidence, 0.95)
        for space in "\x1c\x1f\x85\xa0\u3000":
            with self.subTest(space=hex(ord(space))):
                a, _ = Phylo.read(StringIO(f"(a:{space}0.1,b);"), "newick").root.clades
                self.assertEqual([a.name, a.branch_length], ["a", 0.1])

        a, b = Phylo.read(StringIO("('a:  1':0.1,b[x:  2]:0.2);"), "newick").root.clades
        self.assertEqual([a.name, a.branch_length], ["a:  1", 0.1])
        self.assertEqual([b.name, b.comment, b.branch_length], ["b", "x:  2", 0.2])

        # Negative branch lengths and unnamed tips
        tree = Phylo.read(StringIO("(A:1, B:-2, (C:3, D:4):-2)"), "newick")
        self.assertEqual([tree.distance(x) for x in "ABCD"], [1, -2, 1, 2])
        tree = Phylo.read(StringIO("((A:1, B:-2):-5, (C:3, D:4):-2)"), "newick")
        self.assertEqual([tree.distance(x) for x in "ABCD"], [-4, -7, 1, 2])
        for nwk in (
            "((:1, B:-2):-5, (C:3, D:4):-2)",
            "((:\n1\n,\n B:-2):-5, (C:3, D:4):-2);",
        ):
            tree = Phylo.read(StringIO(nwk), "newick")
            self.assertEqual(
                sorted(int(tree.distance(x)) for x in tree.get_terminals()),
                [-7, -4, 1, 2],
            )

        # Custom branch-length format and small nonzero lengths
        mem = StringIO()
        Phylo.write(
            Phylo.read(StringIO("A:0.1;"), "newick"),
            mem,
            "newick",
            format_branch_length="%.0e",
        )
        self.assertEqual(mem.getvalue().strip(), f"A:{'%.0e' % 0.1};")

        mem = StringIO()
        Phylo.write(
            Phylo.read(StringIO("(A:0.000001,B:0.000002);"), "newick"), mem, "newick"
        )
        self.assertNotIn(":0.00000", mem.getvalue())
        self.assertIn(":1e-06", mem.getvalue())
        self.assertIn(":2e-06", mem.getvalue())

        # Numeric labels and escaped quotes
        tree = Phylo.read(
            StringIO("(((0:0.1,1:0.1)0.99:0.1,2:0.1)0.98:0.0);"), "newick"
        )
        self.assertEqual({leaf.name for leaf in tree.get_terminals()}, {"0", "1", "2"})

        tree = Phylo.read(StringIO("('Node''Name':0.00000)Root:0.00000;"), "newick")
        self.assertEqual(tree.get_terminals()[0].name, "Node'Name")

        qtree = Phylo.BaseTree.Tree(
            root=Phylo.BaseTree.Clade(
                name="Root", clades=[Phylo.BaseTree.Clade(name="Node'Name")]
            )
        )
        mem = StringIO()
        Phylo.write(qtree, mem, "newick")
        self.assertEqual(mem.getvalue(), "('Node''Name':0)Root:0;\n")

    def test_convert_and_phyloxml_io(self):
        """Convert between newick/nexus/phyloxml and write phyloxml handles/filenames."""
        m1, m2, m3 = StringIO(), StringIO(), StringIO()
        Phylo.convert(EX_NEWICK, "newick", m1, "nexus")
        m1.seek(0)
        Phylo.convert(m1, "nexus", m2, "phyloxml")
        m2.seek(0)
        Phylo.convert(m2, "phyloxml", m3, "newick")
        m3.seek(0)
        self.assertEqual(len(Phylo.read(m3, "newick").get_terminals()), 28)

        with tempfile.NamedTemporaryFile(mode="wb") as bin_h:
            self.assertRaises(
                TypeError,
                Phylo.write,
                Phylo.parse(EX_PHYLO, "phyloxml"),
                bin_h,
                "phyloxml",
            )
        with tempfile.NamedTemporaryFile(mode="w") as txt_h:
            self.assertEqual(
                Phylo.write(Phylo.parse(EX_PHYLO, "phyloxml"), txt_h, "phyloxml"), 14
            )
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "out.xml")
            self.assertEqual(
                Phylo.write(Phylo.parse(EX_PHYLO, "phyloxml"), out_path, "phyloxml"), 14
            )
            Phylo.write(
                Phylo.parse(EX_APAF, "phyloxml"),
                os.path.join(tmp, "apaf.nwk"),
                "newick",
                branch_length_only=True,
            )

        tree = list(Phylo.parse(EX_PHYLO, "phyloxml"))[2]
        self.assertEqual([tree.clade[0].name, tree.clade[0].confidence], ["AB", 89])
        handle = StringIO()
        Phylo.write(tree, handle, "newick")
        handle.seek(0)
        tree = Phylo.read(handle, "newick", comments_are_confidence=True)
        self.assertEqual([tree.clade[0].name, tree.clade[0].confidence], ["AB", 89])

    def test_newick_unclosed_comments_linear(self):
        """Unclosed comments/quotes with backslashes or many '[' finish quickly."""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        cases = [
            (
                "backslashes",
                (
                    "from io import StringIO\nfrom Bio import Phylo\n"
                    'for q in "[\'":\n'
                    '    print(Phylo.read(StringIO("(a" + q + "\\\\" * 60 + ");"), "newick").count_terminals())\n'
                ),
                "1\n1\n",
            ),
            (
                "many_unclosed",
                (
                    "from io import StringIO\nfrom Bio import Phylo\n"
                    "from Bio.Phylo.NewickIO import NewickError\n"
                    'try:\n    Phylo.read(StringIO("(" + "a[" * 100000), "newick")\n'
                    "except NewickError as e:\n    print(e)\n"
                ),
                "Mismatch, 1 open vs 0 close parentheses.\n",
            ),
        ]
        for label, code, expected in cases:
            with self.subTest(case=label):
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    check=False,
                    timeout=60,
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertEqual(result.stdout, expected, result.stderr)


class TreeTests(unittest.TestCase):
    """Tests for methods on BaseTree.Tree objects."""

    def test_randomized(self):
        for n in (2, 5, 20):
            tree = Phylo.BaseTree.Tree.randomized(n)
            self.assertEqual(tree.count_terminals(), n)
            self.assertEqual(tree.total_branch_length(), (n - 1) * 2)
            self.assertEqual(
                Phylo.BaseTree.Tree.randomized(
                    n, branch_length=2.0
                ).total_branch_length(),
                (n - 1) * 4,
            )
        self.assertEqual(
            Phylo.BaseTree.Tree.randomized(5, branch_stdev=0.5).count_terminals(), 5
        )

    def test_root_with_outgroup(self):
        tree = Phylo.read(EX_APAF, "phyloxml")
        orig_tips, orig_len = len(tree.get_terminals()), tree.total_branch_length()
        for targets, kwargs in (
            (("19_NEMVE", "20_NEMVE"), {}),
            (("1_BRAFL",), {}),
            (("2_BRAFL",), {"outgroup_branch_length": 0.5}),
            (("36_BRAFL", "37_BRAFL"), {"outgroup_branch_length": 0.5}),
        ):
            tree.root_with_outgroup(*targets, **kwargs)
            self.assertEqual(len(tree.get_terminals()), orig_tips)
            self.assertAlmostEqual(tree.total_branch_length(), orig_len)

        for small_nwk in (
            "(A,B,(C,D));",
            "((E,F),((G,H)),(I,J));",
            "((Q,R),(S,T),(U,V));",
            "(X,Y);",
        ):
            tree = Phylo.read(StringIO(small_nwk), "newick")
            orig_len = tree.total_branch_length()
            for node in list(tree.find_clades()):
                tree.root_with_outgroup(node)
                self.assertAlmostEqual(tree.total_branch_length(), orig_len)

        for nwk, exp_total, exp_ab in (
            ("(A:1.0,B:2.0);", 3.0, 3.0),
            ("(A:1.0,(B:1.0,C:1.0):1.0);", 4.0, 3.0),
        ):
            tree = Phylo.read(StringIO(nwk), "newick")
            tree.root_with_outgroup("A", outgroup_branch_length=0.5)
            self.assertAlmostEqual(tree.total_branch_length(), exp_total)
            self.assertAlmostEqual(tree.distance("A", "B"), exp_ab)

    def test_root_at_midpoint(self):
        for fname, fmt in (
            (EX_APAF, "phyloxml"),
            (EX_BCL2, "phyloxml"),
            (EX_NEWICK, "newick"),
        ):
            tree = Phylo.read(fname, fmt)
            orig_len = tree.total_branch_length()
            tree.root_at_midpoint()
            self.assertAlmostEqual(tree.total_branch_length(), orig_len)
            self.assertEqual(len(tree.root.clades), 2)
            self.assertAlmostEqual(
                max(tree.clade[0].depths().values()),
                max(tree.clade[1].depths().values()),
            )

        tree = Phylo.read(StringIO("(A:1.0,B:2.0);"), "newick")
        tree.root_at_midpoint()
        self.assertAlmostEqual(tree.total_branch_length(), 3.0)
        self.assertAlmostEqual(tree.distance("A", "B"), 3.0)
        self.assertEqual(
            [round(c.branch_length, 6) for c in tree.root.clades], [1.5, 1.5]
        )

        tree = Phylo.read(StringIO("(t3:0,(t0:0,t2:1):2);"), "newick")
        tree.root_at_midpoint()
        self.assertAlmostEqual(tree.total_branch_length(), 3.0)
        self.assertAlmostEqual(tree.distance("t0", "t3"), 2.0)
        self.assertAlmostEqual(tree.distance("t0", "t2"), 1.0)
        self.assertAlmostEqual(tree.distance("t2", "t3"), 3.0)

    def test_str(self):
        for source, count in zip((EX_APAF, EX_BCL2, EX_DIST), (386, 747, 15)):
            self.assertEqual(
                len(str(Phylo.read(source, "phyloxml")).splitlines()), count
            )


class RerootDistanceTests(unittest.TestCase):
    """Rerooting must not change any distance between two tips."""

    def random_tree(self, rng, n_tips):
        clades = [
            Newick.Clade(name=f"t{i}", branch_length=rng.choice([0.0, rng.random()]))
            for i in range(n_tips)
        ]
        stop = rng.choice([2, 3])
        while len(clades) > stop:
            rng.shuffle(clades)
            clades.append(
                Newick.Clade(
                    clades=[clades.pop(), clades.pop()],
                    branch_length=rng.choice([0.0, rng.random()]),
                )
            )
        return Newick.Tree(root=Newick.Clade(clades=clades), rooted=False)

    def tip_distances(self, tree):
        tips = sorted(tree.get_terminals(), key=lambda tip: tip.name)
        return {
            (a.name, b.name): tree.distance(a, b)
            for i, a in enumerate(tips)
            for b in tips[i + 1 :]
        }

    def assertDistancesKept(self, tree, total, distances, msg):
        self.assertAlmostEqual(tree.total_branch_length(), total, msg=msg)
        for pair, value in self.tip_distances(tree).items():
            self.assertAlmostEqual(value, distances[pair], msg=f"{msg} {pair}")

    def test_random_root_with_outgroup(self):
        rng = random.Random(5390)
        for _ in range(100):
            tree = self.random_tree(rng, rng.randint(4, 10))
            total, distances = tree.total_branch_length(), self.tip_distances(tree)
            newick = tree.format("newick").strip()
            for _ in range(10):
                clade = rng.choice(list(tree.find_clades()))
                blen = clade.branch_length or 0.0
                tree.root_with_outgroup(
                    clade,
                    outgroup_branch_length=rng.choice([None, rng.random() * blen]),
                )
                self.assertDistancesKept(tree, total, distances, newick)

    def test_random_root_at_midpoint(self):
        rng = random.Random(5390)
        for _ in range(300):
            tree = self.random_tree(rng, rng.randint(4, 10))
            total, distances = tree.total_branch_length(), self.tip_distances(tree)
            longest = max(distances.values())
            if not longest:
                continue
            newick = tree.format("newick").strip()
            tree.root_at_midpoint()
            self.assertDistancesKept(tree, total, distances, newick)
            self.assertEqual(len(tree.root.clades), 2, msg=newick)
            for child in tree.root.clades:
                self.assertAlmostEqual(
                    max(child.depths().values()), longest / 2, msg=newick
                )

    def test_distance_tree_root_at_midpoint(self):
        rng = random.Random(5390)
        names = [f"s{i}" for i in range(6)]
        constructor = DistanceTreeConstructor()
        for method in (constructor.nj, constructor.upgma):
            for _ in range(60):
                points = [[rng.random() for _ in range(3)] for _ in names]
                matrix = [
                    [math.dist(points[i], points[j]) for j in range(i + 1)]
                    for i in range(len(names))
                ]
                tree = method(DistanceMatrix(names, matrix))
                total, distances = tree.total_branch_length(), self.tip_distances(tree)
                newick = tree.format("newick").strip()
                tree.root_at_midpoint()
                self.assertDistancesKept(tree, total, distances, newick)


def newick_support(clade):
    return clade.confidence


def phyloxml_support(clade):
    return tuple((float(conf), conf.type) for conf in clade.confidences) or None


class RerootSupportTests(unittest.TestCase):
    """Rerooting moves support values with their branches (upstream #745)."""

    def split_supports(self, tree, get_support=newick_support):
        taxa = frozenset(leaf.name for leaf in tree.get_terminals())
        first = min(taxa)
        supports = {}
        for clade in tree.find_clades():
            if clade is tree.root:
                continue
            side = frozenset(leaf.name for leaf in clade.get_terminals())
            if first in side:
                side = taxa - side
            value = get_support(clade)
            if value is not None:
                self.assertEqual(supports.setdefault(side, value), value, side)
        return supports

    def assert_reroots_keep_splits(self, tree, get_support=newick_support):
        before = self.split_supports(tree, get_support)
        self.assertTrue(before)
        for outgroup_branch_length in (None, 0.25):
            for clade in list(tree.find_clades()):
                tree.root_with_outgroup(
                    clade, outgroup_branch_length=outgroup_branch_length
                )
                self.assertEqual(self.split_supports(tree, get_support), before)
                self.assertIsNone(get_support(tree.root))

    def assertWarnsDropped(self, kept, dropped, outgroup, **kwargs):
        with self.assertWarns(BiopythonWarning) as cm:
            self.tree.root_with_outgroup(*outgroup, **kwargs)
        self.assertIn(f"keeping {kept} and dropping {dropped}.", str(cm.warning))
        self.assertEqual(cm.filename, __file__)

    def assertNoWarning(self, outgroup, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.tree.root_with_outgroup(*outgroup, **kwargs)

    def test_reroot_moves_supports(self):
        """Support values move with reversed branches on report, Czech et al., internal, and midpoint trees."""
        tree = Phylo.read(StringIO("(((A,B)90:1,(C,D)80:1):1,E:1);"), "newick")
        before = self.split_supports(tree)
        self.assertEqual(before, {frozenset("CDE"): 90, frozenset("CD"): 80})
        tree.root_with_outgroup("A")
        self.assertEqual(self.split_supports(tree), before)
        self.assertIsNone(tree.common_ancestor("B", "C").confidence)
        self.assertEqual(tree.common_ancestor("C", "E").confidence, 90)
        self.assertIsNone(tree.root.confidence)

        tree = Phylo.read(
            StringIO(
                "((C:1.0,D:1.0)10:0.001,(A:1.0,(B:1.0,X:1.0)30:0.01)20:0.1,E:1.0)0:0.0;"
            ),
            "newick",
        )
        before = self.split_supports(tree)
        self.assertEqual(
            before, {frozenset("CD"): 10, frozenset("CDE"): 20, frozenset("BX"): 30}
        )
        tree.root_with_outgroup("X")
        self.assertEqual(self.split_supports(tree), before)
        self.assertEqual(tree.common_ancestor("C", "E").confidence, 20)
        self.assertIsNone(tree.root.confidence)

        # Internal outgroup becomes root
        tree = Phylo.read(StringIO("((A,B)90:1,(C,D)80:1,E:1)100;"), "newick")
        before = self.split_supports(tree)
        tree.root_with_outgroup("A", "B")
        self.assertIs(tree.root, tree.common_ancestor("A", "B"))
        self.assertIsNone(tree.root.confidence)
        self.assertEqual(tree.common_ancestor("C", "E").confidence, 90)
        self.assertEqual(self.split_supports(tree), before)

        # Split branch holds support on both halves
        tree = Phylo.read(StringIO("(((A,B)90:1,(C,D)80:1)70:1,E:1,F:1);"), "newick")
        before = self.split_supports(tree)
        tree.root_with_outgroup("A", "B", outgroup_branch_length=0.5)
        self.assertEqual([c.confidence for c in tree.root], [90, 90])
        self.assertEqual(tree.common_ancestor("E", "F").confidence, 70)
        self.assertEqual(self.split_supports(tree), before)

        # Midpoint rooting
        tree = Phylo.read(StringIO("((A:1,B:1)90:4,(C:1,D:1)80:1,E:1);"), "newick")
        before = self.split_supports(tree)
        tree.root_at_midpoint()
        self.assertEqual([c.confidence for c in tree.root], [90, 90])
        self.assertEqual(tree.common_ancestor("C", "D").confidence, 80)
        self.assertEqual(self.split_supports(tree), before)

        # Reroot everywhere
        for newick in (
            "((A,B)1,((C,D)2,(E,F)3)4,(G,H)5);",
            "(((A,B)1,((C,D)2,(E,F)3)4)6,(G,H));",
            "((A,B,C),(D,(E,F)2)3);",
        ):
            for rooted in (False, True):
                tree = Phylo.read(StringIO(newick), "newick", rooted=rooted)
                self.assert_reroots_keep_splits(tree)
                self.assertTrue(tree.rooted)

    def test_old_root_conflict_and_merge(self):
        """Merging old bifurcating root branches keeps ingroup support and warns on conflict."""
        for newick, outgroup, ingroup, kept in (
            ("((A,B)90:1,(C,D)80:1);", "A", ("C", "D"), 80),
            ("((A,B)90:1,(C,D)80:1);", "C", ("A", "B"), 90),
            ("((A,B)90:1,(C,D)0:1);", "A", ("C", "D"), 0),
        ):
            tree = Phylo.read(StringIO(newick), "newick")
            with self.assertWarns(BiopythonWarning):
                tree.root_with_outgroup(outgroup)
            self.assertEqual(tree.common_ancestor(*ingroup).confidence, kept)
            self.assertEqual(len(self.split_supports(tree)), 1)
            for clade in tree.root:
                self.assertIsNone(clade.confidence)

        for value in (90, 0):
            tree = Phylo.read(StringIO(f"((A,B){value}:1,(C,D):1);"), "newick")
            tree.root_with_outgroup("A")
            self.assertEqual(tree.common_ancestor("C", "D").confidence, value)
            self.assertIsNone(tree.common_ancestor("B", "C").confidence)

        for newick, outgroup, kwargs, kept, dropped in (
            ("((A,B)90:1,(C,D)80:1);", ("A",), {}, 80, 90),
            ("((A,B)90:1,(C,D)80:1);", ("C",), {}, 90, 80),
            ("((A,B)90:1,(C,D)80:1);", ("A", "B"), {}, 80, 90),
            (
                "((A,B)90:1,(C,D)80:1);",
                ("A", "B"),
                {"outgroup_branch_length": 0.5},
                80,
                90,
            ),
            ("((A,B)90:1,(C,D)0:1);", ("A",), {}, 0, 90),
            ("((A,B)0:1,(C,D)80:1);", ("A",), {}, 80, 0),
        ):
            self.tree = Phylo.read(StringIO(newick), "newick")
            self.assertWarnsDropped(kept, dropped, outgroup, **kwargs)

        for newick in (
            "((A,B)90:1,(C,D)90:1);",
            "((A,B)90:1,(C,D):1);",
            "((A,B):1,(C,D)90:1);",
            "((A,B)0:1,(C,D):1);",
            "((A,B):1,(C,D):1);",
        ):
            for outgroup, kwargs in (
                (("A",), {}),
                (("C",), {}),
                (("A", "B"), {}),
                (("A", "B"), {"outgroup_branch_length": 0.5}),
            ):
                self.tree = Phylo.read(StringIO(newick), "newick")
                self.assertNoWarning(outgroup, **kwargs)

        # Polytomous old root & repeated rerooting
        self.tree = Phylo.read(StringIO("((A,B)90:1,(C,D)80:1,E:1);"), "newick")
        self.assertNoWarning(("A",))
        self.tree = Phylo.read(StringIO("((A,B)90:1,(C,D)80:1);"), "newick")
        self.assertWarnsDropped(80, 90, ("A",))
        for outgroup in (("C",), ("B",), ("A", "B"), ("C", "D")):
            self.assertNoWarning(outgroup)
            self.assertNoWarning(outgroup, outgroup_branch_length=0.5)

        # NaN supports
        for left, right, warns in ((math.nan, math.nan, False), (math.nan, 0.9, True)):
            self.tree = Phylo.BaseTree.Tree(
                Phylo.BaseTree.Clade(
                    clades=[
                        Phylo.BaseTree.Clade(
                            branch_length=1,
                            confidence=left,
                            clades=[
                                Phylo.BaseTree.Clade(name="A"),
                                Phylo.BaseTree.Clade(name="B"),
                            ],
                        ),
                        Phylo.BaseTree.Clade(
                            branch_length=1,
                            confidence=right,
                            clades=[
                                Phylo.BaseTree.Clade(name="C"),
                                Phylo.BaseTree.Clade(name="D"),
                            ],
                        ),
                    ]
                )
            )
            if warns:
                self.assertWarnsDropped(right, left, ("A",))
            else:
                self.assertNoWarning(("A",))

        # Midpoint conflict warning & conflict-as-error leaves tree intact
        tree = Phylo.read(StringIO("((A:1,B:5)90:1,(C:1,D:1)80:1);"), "newick")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tree.root_at_midpoint()
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, BiopythonWarning)
        self.assertIn("keeping", str(caught[0].message))
        self.assertEqual(caught[0].filename, __file__)
        tree = Phylo.read(StringIO("((A:1,B:5)90:1,(C:1,D:1)90:1);"), "newick")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tree.root_at_midpoint()

        newick = "((A:1,B:5)90:1,(C:1,D:1)80:1);"
        for reroot in (
            lambda t: t.root_with_outgroup("A"),
            lambda t: t.root_with_outgroup("A", "B"),
            lambda t: t.root_with_outgroup("C", outgroup_branch_length=0.5),
            lambda t: t.root_at_midpoint(),
        ):
            tree = Phylo.read(StringIO(newick), "newick")
            with warnings.catch_warnings():
                warnings.simplefilter("error", BiopythonWarning)
                with self.assertRaises(BiopythonWarning):
                    reroot(tree)
            self.assertEqual(
                [tip.name for tip in tree.get_terminals()], ["A", "B", "C", "D"]
            )
            self.assertEqual(
                (tree.total_branch_length(), tree.distance("A", "D")), (10, 4)
            )
            self.assertEqual(tree.common_ancestor("A", "B").confidence, 90)
            self.assertEqual(tree.common_ancestor("C", "D").confidence, 80)

        # Direct-child outgroup branch length puts one value on both halves
        for outgroup, kept in ((("A", "B"), 80), (("C", "D"), 90)):
            tree = Phylo.read(StringIO("((A:1,B:1)90:1,(C:1,D:1)80:1);"), "newick")
            with self.assertWarns(BiopythonWarning):
                tree.root_with_outgroup(*outgroup, outgroup_branch_length=0.5)
            self.assertEqual([c.confidence for c in tree.root], [kept, kept])
        for nwk in ("((A:1,B:1)90:1,(C:1,D:1):1);", "((A:1,B:1):1,(C:1,D:1)90:1);"):
            tree = Phylo.read(StringIO(nwk), "newick")
            tree.root_with_outgroup("A", "B", outgroup_branch_length=0.5)
            self.assertEqual([c.confidence for c in tree.root], [90, 90])

    def test_phyloxml_supports(self):
        """PhyloXML confidence lists move, copy independently, and warn on conflicts."""
        b90 = '<confidence type="bootstrap">90</confidence>'
        b80 = '<confidence type="bootstrap">80</confidence>'
        p95 = '<confidence type="probability">0.95</confidence>'
        for right in (b90, ""):
            self.tree = Phylo.read(
                StringIO(_phyloxml_two_clade("true", b90, right)), "phyloxml"
            )
            self.assertNoWarning(("A",))
        for right, kept in (
            (b80, "[bootstrap 80.0]"),
            ('<confidence type="probability">90</confidence>', "[probability 90.0]"),
            (b90 + p95, "[bootstrap 90.0, probability 0.95]"),
        ):
            self.tree = Phylo.read(
                StringIO(_phyloxml_two_clade("true", b90, right)), "phyloxml"
            )
            self.assertWarnsDropped(kept, "[bootstrap 90.0]", ("A",))
        self.tree = Phylo.read(
            StringIO(_phyloxml_two_clade("true", b90 + p95, p95 + b90)), "phyloxml"
        )
        self.assertNoWarning(("A",))

        # Direct child outgroup_branch_length copies confidences into separate lists
        tree = Phylo.read(StringIO(_phyloxml_two_clade("true", b90, b80)), "phyloxml")
        with self.assertWarns(BiopythonWarning):
            tree.root_with_outgroup("A", "B", outgroup_branch_length=0.5)
        first, second = tree.root.clades
        self.assertEqual(phyloxml_support(first), ((80, "bootstrap"),))
        self.assertEqual(phyloxml_support(second), ((80, "bootstrap"),))
        self.assertIsNot(first.confidences, second.confidences)
        self.assertIsNot(first.confidences[0], second.confidences[0])

        # Multi-confidence list moves intact on unrooted PhyloXML
        xml = _phyloxml_two_clade(
            "false", b90 + p95, b80, "<clade><name>E</name></clade>"
        )
        tree = Phylo.read(StringIO(xml), "phyloxml")
        tree.root_with_outgroup("A")
        self.assertEqual(
            phyloxml_support(tree.common_ancestor("C", "E")),
            ((90, "bootstrap"), (0.95, "probability")),
        )
        self.assertEqual(tree.common_ancestor("B", "C").confidences, [])
        self.assertTrue(tree.rooted)

        tree = Phylo.read(StringIO(xml), "phyloxml")
        tree.root_with_outgroup("A", "B", outgroup_branch_length=0.5)
        first, second = tree.root.clades
        self.assertEqual(phyloxml_support(first), phyloxml_support(second))
        self.assertIsNot(first.confidences, second.confidences)
        self.assertIsNot(first.confidences[0], second.confidences[0])
        self.assertEqual(tree.root.confidences, [])

        # Full PhyloXML file
        self.assert_reroots_keep_splits(
            Phylo.read(EX_APAF, "phyloxml"), phyloxml_support
        )


class MixinTests(unittest.TestCase):
    """Tests for TreeMixin traversal, info, and manipulation methods."""

    def setUp(self):
        self.phylogenies = list(Phylo.parse(EX_PHYLO, "phyloxml"))

    def test_traversal_and_paths(self):
        matches = list(
            self.phylogenies[5].find_elements(PhyloXML.Taxonomy, code="OCTVU")
        )
        self.assertEqual(len(matches), 1)
        self.assertIsInstance(matches[0], PhyloXML.Taxonomy)
        self.assertEqual(matches[0].scientific_name, "Octopus vulgaris")

        for point, alt in zip(
            self.phylogenies[10].find_elements(geodetic_datum=r"WGS\d{2}"),
            (472, 10, 452),
        ):
            self.assertIsInstance(point, PhyloXML.Point)
            self.assertEqual(point.geodetic_datum, "WGS84")
            self.assertAlmostEqual(point.alt, alt)

        events = list(self.phylogenies[4].find_elements(PhyloXML.Events))
        self.assertEqual(
            (len(events), events[0].speciations, events[1].duplications), (2, 1, 1)
        )
        self.assertEqual(
            self.phylogenies[3].find_any("B. subtilis").scientific_name, "B. subtilis"
        )

        domains = list(Phylo.read(EX_APAF, "phyloxml").find_elements(start=5))
        self.assertEqual(len(domains), 8)
        self.assertTrue(all(d.start == 5 and d.value == "CARD" for d in domains))

        self.assertEqual(
            [c.name for c in self.phylogenies[10].find_clades(name=True)], list("ABCD")
        )
        octo = list(self.phylogenies[5].find_clades(code="OCTVU"))
        self.assertEqual((len(octo), octo[0].taxonomies[0].code), (1, "OCTVU"))
        self.assertEqual(next(self.phylogenies[10].find_clades("D")).name, "D")

        for tree, total, extern, intern in zip(
            self.phylogenies,
            (6, 6, 7, 18, 21, 27, 7, 9, 9, 19, 15, 9, 6),
            (3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3),
            (3,) * 13,
        ):
            self.assertEqual(len(list(tree.find_elements())), total)
            self.assertEqual(len(list(tree.find_elements(terminal=True))), extern)
            self.assertEqual(len(list(tree.find_elements(terminal=False))), intern)

        path = self.phylogenies[1].get_path("B")
        self.assertEqual((len(path), path[1].name), (2, "B"))
        self.assertAlmostEqual(path[0].branch_length, 0.06)
        self.assertAlmostEqual(path[1].branch_length, 0.23)

        trace = self.phylogenies[1].trace("A", "C")
        self.assertEqual((len(trace), trace[2].name), (3, "C"))
        self.assertAlmostEqual(trace[0].branch_length, 0.06)
        self.assertAlmostEqual(trace[2].branch_length, 0.4)
        with self.assertRaisesRegex(ValueError, "target 'Aaa' is not in this tree"):
            self.phylogenies[1].trace("Aaa", "C")

    def test_info_and_monophyly(self):
        t = self.phylogenies[1]
        self.assertEqual(t.common_ancestor("A", "B"), t.clade[0])
        self.assertEqual(t.common_ancestor("A", "C"), t.clade)
        self.assertEqual(
            self.phylogenies[10].common_ancestor("A", "B", "C"),
            self.phylogenies[10].clade[0],
        )
        for found, exp in zip(
            sorted(t.depths().values()), [0, 0.060, 0.162, 0.290, 0.400]
        ):
            self.assertAlmostEqual(found, exp)
        for args, exp in (
            (("A",), 0.162),
            (("B",), 0.29),
            (("C",), 0.4),
            (("A", "B"), 0.332),
            (("A", "C"), 0.562),
            (("B", "C"), 0.69),
        ):
            self.assertAlmostEqual(t.distance(*args), exp)
        self.assertAlmostEqual(t.total_branch_length(), 0.792)
        self.assertAlmostEqual(t.clade[0].total_branch_length(), 0.392)
        self.assertEqual(
            [tree.is_bifurcating() for tree in self.phylogenies[:13]],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1],
        )

        # Rooted monophyly
        tree = self.phylogenies[10]
        abcd = tree.get_terminals()
        abc = tree.clade[0].get_terminals()
        d = tree.clade[1].get_terminals()
        self.assertEqual(tree.is_monophyletic(abcd), tree.root)
        self.assertEqual(tree.is_monophyletic(*abcd), tree.root)
        self.assertEqual(tree.is_monophyletic(abc), tree.clade[0])
        self.assertFalse(tree.is_monophyletic(abc[:2]))
        self.assertEqual(tree.is_monophyletic(d), tree.clade[1])

        # Unrooted monophyly (biopython#589)
        tree = Phylo.read(StringIO("(A,(B,C),(D,(E,(F,G))));"), "newick")
        tips = {tip.name: tip for tip in tree.get_terminals()}

        def group(names):
            return [tips[name] for name in names]

        efg = tree.common_ancestor(group("EFG"))
        self.assertIs(tree.is_monophyletic(group("EFG")), efg)
        self.assertIs(tree.is_monophyletic(group("EFG"), unrooted=True), efg)
        self.assertIs(tree.is_monophyletic(*group("EFG"), unrooted=True), efg)
        self.assertIs(tree.is_monophyletic(group("A"), unrooted=True), tips["A"])
        self.assertIs(tree.is_monophyletic(group("ABC")), False)
        self.assertIs(
            tree.is_monophyletic(group("ABC"), unrooted=True),
            tree.common_ancestor(group("DEFG")),
        )
        self.assertEqual(
            sorted(
                n.name
                for n in tree.is_monophyletic(
                    group("ABCD"), unrooted=True
                ).get_terminals()
            ),
            list("EFG"),
        )
        self.assertIs(tree.is_monophyletic(group("BCDEFG"), unrooted=True), tips["A"])
        for names in ("AD", "BD", "ABD", "AEFG"):
            self.assertIs(tree.is_monophyletic(group(names)), False, names)
            self.assertIs(
                tree.is_monophyletic(group(names), unrooted=True), False, names
            )
        other = Phylo.read(StringIO("(A,B);"), "newick").get_terminals()[0]
        self.assertIs(
            tree.is_monophyletic(group("ABC") + [other], unrooted=True), False
        )
        self.assertIs(tree.is_monophyletic([], unrooted=True), False)
        right = tree.common_ancestor(group("DEFG"))
        self.assertIs(right.is_monophyletic(group("DE")), False)
        self.assertIs(
            right.is_monophyletic(group("DE"), unrooted=True),
            right.common_ancestor(group("FG")),
        )

    def test_collapse_ladderize_prune_split(self):
        # collapse
        parent = self.phylogenies[1].collapse(self.phylogenies[1].clade[0])
        self.assertEqual([c.name for c in parent], ["C", "A", "B"])
        for c, bl in zip(parent, (0.4, 0.162, 0.29)):
            self.assertAlmostEqual(c.branch_length, bl)

        # collapse_all (full and predicate) + without branch lengths
        tree = Phylo.read(EX_APAF, "phyloxml")
        d1 = tree.depths()
        tree.collapse_all()
        for clade, depth in tree.depths().items():
            self.assertAlmostEqual(d1[clade], depth)
        self.assertEqual(len(tree.get_terminals()), len(tree.clade))
        self.assertEqual(len(list(tree.find_clades(terminal=False))), 1)

        tree = Phylo.read(EX_APAF, "phyloxml")
        d1 = tree.depths()
        n_internal = len(tree.get_nonterminals())
        tree.collapse_all(lambda c: c.branch_length < 0.1)
        self.assertEqual(len(tree.get_nonterminals()), n_internal - 7)
        for clade, depth in tree.depths().items():
            self.assertAlmostEqual(d1[clade], depth)

        no_bl = Phylo.read(StringIO("(((A,B),C),D);"), "newick")
        no_bl.collapse_all()
        self.assertEqual(
            (len(no_bl.get_terminals()), len(no_bl.get_nonterminals())), (4, 1)
        )

        # ladderize
        tree = self.phylogenies[10]
        self.assertEqual([n.name for n in tree.get_terminals()], list("ABCD"))
        tree.ladderize()
        self.assertEqual([n.name for n in tree.get_terminals()], list("DABC"))
        tree.ladderize(reverse=True)
        self.assertEqual([n.name for n in tree.get_terminals()], list("ABCD"))

        # prune (trifurcation, bifurcation, direct child of root)
        parent = self.phylogenies[10].prune(name="B")
        self.assertEqual([c.name for c in parent.clades], ["A", "C"])
        self.assertEqual(
            (
                len(self.phylogenies[10].get_terminals()),
                len(self.phylogenies[10].get_nonterminals()),
            ),
            (3, 2),
        )
        parent = self.phylogenies[0].prune(name="A")
        self.assertEqual([c.name for c in parent], ["B", "C"])
        for c, bl in zip(parent, (0.29, 0.4)):
            self.assertAlmostEqual(c.branch_length, bl)
        # Re-read phylogenies[1] since collapse mutated it above
        t1 = list(Phylo.parse(EX_PHYLO, "phyloxml"))[1]
        parent = t1.prune(name="C")
        self.assertEqual((parent, t1.root.branch_length), (t1.root, 0.06))
        self.assertEqual([c.name for c in parent], ["A", "B"])
        self.phylogenies[13].prune(name="C")
        self.assertEqual(self.phylogenies[13].root.branch_length, 0.1)

        # split
        t0 = next(iter(Phylo.parse(EX_PHYLO, "phyloxml")))
        c = t0.clade[1]
        c.split()
        self.assertEqual(
            (len(c), len(t0.get_terminals()), len(t0.get_nonterminals())), (2, 4, 3)
        )
        c[0].split(3, 0.5)
        self.assertEqual((len(t0.get_terminals()), len(t0.get_nonterminals())), (6, 4))
        self.assertEqual(
            [(ch.name, ch.branch_length) for ch in c[0]],
            [("C00", 0.5), ("C01", 0.5), ("C02", 0.5)],
        )

    def test_resolve_polytomies(self):
        poly = Phylo.read(
            StringIO("(A:2,(B:1,C:2,D:4,(E:3,(F:2,G:3,H:1):2):1):5);\n"), "newick"
        )
        resolved = Phylo.read(
            StringIO("(A:2,((B:1,C:2):0,(D:4,(E:3,(F:2,(G:3,H:1):0):2):1):0):5);\n"),
            "newick",
        )
        self.assertFalse(poly.is_bifurcating())
        poly.resolve_polytomies(shuffle=False, recursive=True)
        self.assertTrue(poly.is_bifurcating())
        self.assertEqual(poly.format("newick"), resolved.format("newick"))

        # Wide star tree (> recursion limit)
        size = 1500
        tree = Phylo.read(
            StringIO("(" + ",".join(f"t{i}:1" for i in range(size)) + ");"), "newick"
        )
        tree.resolve_polytomies()
        self.assertTrue(tree.is_bifurcating())
        self.assertTrue(all(len(c.clades) <= 2 for c in tree.find_clades()))
        reread = Phylo.read(StringIO(tree.format("newick")), "newick")
        self.assertEqual(
            [leaf.name for leaf in reread.get_terminals()],
            [f"t{i}" for i in range(size)],
        )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
