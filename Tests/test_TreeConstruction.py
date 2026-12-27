# Copyright (C) 2013 by Yanbo Ye (yeyanbo289@gmail.com)
# This code is part of the Biopython distribution and governed by its
# license. Please see the LICENSE file that should have been included
# as part of this package.

"""Unit tests for the Bio.Phylo.TreeConstruction module."""

import os
import random
import tempfile
import unittest
from fractions import Fraction
from io import StringIO
from itertools import combinations
from unittest.mock import patch

import support

from Bio import Align
from Bio import AlignIO
from Bio import Phylo
from Bio.Phylo import BaseTree
from Bio.Phylo import Consensus
from Bio.Phylo import TreeConstruction
from Bio.Phylo.TreeConstruction import _Matrix
from Bio.Phylo.TreeConstruction import DistanceCalculator
from Bio.Phylo.TreeConstruction import DistanceMatrix
from Bio.Phylo.TreeConstruction import DistanceTreeConstructor
from Bio.Phylo.TreeConstruction import NNITreeSearcher
from Bio.Phylo.TreeConstruction import ParsimonyScorer
from Bio.Phylo.TreeConstruction import ParsimonyTreeConstructor
from Bio.Seq import Seq
from Bio.Seq import UndefinedSequenceError
from Bio.SeqFeature import SeqFeature
from Bio.SeqRecord import SeqRecord

temp_dir = tempfile.mkdtemp()


class DistanceMatrixTest(unittest.TestCase):
    """Test for DistanceMatrix construction and manipulation."""

    def setUp(self):
        self.names = ["Alpha", "Beta", "Gamma", "Delta"]
        self.matrix = [[0], [1, 0], [2, 3, 0], [4, 5, 6, 0]]

    def test_good_construction(self):
        dm = DistanceMatrix(self.names, self.matrix)
        self.assertIsInstance(dm, TreeConstruction.DistanceMatrix)
        self.assertEqual(dm.names[0], "Alpha")
        self.assertEqual(dm.matrix[2][1], 3)
        self.assertEqual(len(dm), 4)
        self.assertEqual(
            repr(dm),
            "DistanceMatrix(names=['Alpha', 'Beta', 'Gamma', 'Delta'], "
            "matrix=[[0], [1, 0], [2, 3, 0], [4, 5, 6, 0]])",
        )

    def test_bad_construction(self):
        self.assertRaises(
            TypeError,
            DistanceMatrix,
            ["Alpha", 100, "Gamma", "Delta"],
            [[0], [0.1, 0], [0.2, 0.3, 0], [0.4, 0.5, 0.6, 0]],
        )
        self.assertRaises(
            TypeError,
            DistanceMatrix,
            ["Alpha", "Beta", "Gamma", "Delta"],
            [[0], ["a"], [0.2, 0.3], [0.4, 0.5, 0.6]],
        )
        self.assertRaises(
            ValueError,
            DistanceMatrix,
            ["Alpha", "Alpha", "Gamma", "Delta"],
            [[0], [0.1], [0.2, 0.3], [0.4, 0.5, 0.6]],
        )
        self.assertRaises(
            ValueError,
            DistanceMatrix,
            ["Alpha", "Beta", "Gamma", "Delta"],
            [[0], [0.2, 0], [0.4, 0.5, 0.6]],
        )
        self.assertRaises(
            ValueError,
            DistanceMatrix,
            ["Alpha", "Beta", "Gamma", "Delta"],
            [[0], [0.1], [0.2, 0.3, 0.4], [0.4, 0.5, 0.6]],
        )

    def test_good_manipulation(self):
        dm = DistanceMatrix(self.names, self.matrix)
        # getitem
        self.assertEqual(dm[1], [1, 0, 3, 5])
        self.assertEqual(dm[2, 1], 3)
        self.assertEqual(dm[2][1], 3)
        self.assertEqual(dm[1, 2], 3)
        self.assertEqual(dm[1][2], 3)
        self.assertEqual(dm["Alpha"], [0, 1, 2, 4])
        self.assertEqual(dm["Gamma", "Delta"], 6)
        # setitem
        dm["Alpha"] = [0, 10, 20, 40]
        self.assertEqual(dm["Alpha"], [0, 10, 20, 40])
        # delitem insert item
        del dm[1]
        self.assertEqual(dm.names, ["Alpha", "Gamma", "Delta"])
        self.assertEqual(dm.matrix, [[0], [20, 0], [40, 6, 0]])
        dm.insert("Beta", [1, 0, 3, 5], 1)
        self.assertEqual(dm.names, self.names)
        self.assertEqual(dm.matrix, [[0], [1, 0], [20, 3, 0], [40, 5, 6, 0]])
        del dm["Alpha"]
        self.assertEqual(dm.names, ["Beta", "Gamma", "Delta"])
        self.assertEqual(dm.matrix, [[0], [3, 0], [5, 6, 0]])
        dm.insert("Alpha", [1, 2, 4, 0])
        self.assertEqual(dm.names, ["Beta", "Gamma", "Delta", "Alpha"])
        self.assertEqual(dm.matrix, [[0], [3, 0], [5, 6, 0], [1, 2, 4, 0]])

    def test_bad_manipulation(self):
        dm = DistanceMatrix(self.names, self.matrix)
        # getitem
        self.assertRaises(ValueError, dm.__getitem__, "A")
        self.assertRaises(ValueError, dm.__getitem__, ("Alpha", "A"))
        self.assertRaises(TypeError, dm.__getitem__, (1, "A"))
        self.assertRaises(TypeError, dm.__getitem__, (1, 1.2))
        self.assertRaises(IndexError, dm.__getitem__, 6)
        self.assertRaises(IndexError, dm.__getitem__, (10, 10))
        # setitem: item or index test
        self.assertRaises(ValueError, dm.__setitem__, "A", [1, 3, 4])
        self.assertRaises(ValueError, dm.__setitem__, ("Alpha", "A"), 4)
        self.assertRaises(TypeError, dm.__setitem__, (1, "A"), 3)
        self.assertRaises(TypeError, dm.__setitem__, (1, 1.2), 2)
        self.assertRaises(IndexError, dm.__setitem__, 6, [1, 3, 4])
        self.assertRaises(IndexError, dm.__setitem__, (10, 10), 1)
        # setitem: value test
        self.assertRaises(ValueError, dm.__setitem__, 0, [1, 2])
        self.assertRaises(TypeError, dm.__setitem__, ("Alpha", "Beta"), "a")
        self.assertRaises(TypeError, dm.__setitem__, "Alpha", ["a", "b", "c"])

    def test_format_phylip(self):
        dm = DistanceMatrix(self.names, self.matrix)
        handle = StringIO()
        dm.format_phylip(handle)
        lines = handle.getvalue().splitlines()
        self.assertEqual(len(lines), len(dm) + 1)
        self.assertTrue(lines[0].endswith(str(len(dm))))
        for name, line in zip(self.names, lines[1:]):
            self.assertTrue(line.startswith(name))

    def test_setitem_diagonal_zeroing(self):
        dm = DistanceMatrix(self.names, self.matrix)
        dm[1, 1] = 99
        self.assertEqual(dm[1, 1], 0)
        dm["Gamma", "Gamma"] = 42
        self.assertEqual(dm["Gamma", "Gamma"], 0)
        dm[2] = [7, 8, 99, 10]
        self.assertEqual(dm[2], [7, 8, 0, 10])
        dm[3, 1] = 15
        self.assertEqual(dm[3, 1], 15)
        self.assertEqual([dm[i, i] for i in range(len(dm))], [0, 0, 0, 0])

    def test_setitem_keeps_whole_diagonal_zero(self):
        # Every assignment zeroes the whole diagonal, as the class docstring
        # says, including negative indices and earlier direct edits.
        dm = DistanceMatrix(["a", "b", "c"])
        dm[-1, 1] = 5
        self.assertEqual(dm.matrix, [[0], [0, 0], [0, 0, 0]])
        dm[-1] = [1, 2, 3]
        self.assertEqual(dm.matrix, [[0], [0, 0], [0, 0, 0]])
        dm.matrix[1][1] = 9
        dm[2, 0] = 4
        self.assertEqual(dm.matrix, [[0], [0, 0], [4, 0, 0]])


class DistanceCalculatorTest(unittest.TestCase):
    """Test DistanceCalculator."""

    def test_known_matrices_msa(self):
        msa = AlignIO.read(support.DATA / "TreeConstruction" / "msa.phy", "phylip")

        calculator = DistanceCalculator("identity")
        dm = calculator.get_distance(msa)
        self.assertEqual(dm["Alpha", "Beta"], 1 - 10 / 13)

        calculator = DistanceCalculator("blastn")
        dm = calculator.get_distance(msa)
        self.assertEqual(dm["Alpha", "Beta"], 1 - 38 / 65)

        calculator = DistanceCalculator("trans")
        dm = calculator.get_distance(msa)
        self.assertEqual(dm["Alpha", "Beta"], 1 - 54 / 65)

        calculator = DistanceCalculator("blosum62")
        dm = calculator.get_distance(msa)
        self.assertEqual(dm["Alpha", "Beta"], 1 - 53 / 84)

    def test_known_matrices(self):
        aln = Align.read(support.DATA / "TreeConstruction" / "msa.phy", "phylip")

        calculator = DistanceCalculator("identity")
        dm = calculator.get_distance(aln)
        self.assertEqual(dm["Alpha", "Beta"], 1 - 10 / 13)

        calculator = DistanceCalculator("blastn")
        dm = calculator.get_distance(aln)
        self.assertEqual(dm["Alpha", "Beta"], 1 - 38 / 65)

        calculator = DistanceCalculator("trans")
        dm = calculator.get_distance(aln)
        self.assertEqual(dm["Alpha", "Beta"], 1 - 54 / 65)

        calculator = DistanceCalculator("blosum62")
        dm = calculator.get_distance(aln)
        self.assertEqual(dm["Alpha", "Beta"], 1 - 53 / 84)

    def test_nonmatching_seqs_msa(self):
        aln = AlignIO.read(StringIO(">Alpha\nA-A--\n>Gamma\n-Y-Y-"), "fasta")
        # With a proper scoring matrix -- no matches
        dmat = DistanceCalculator("blosum62").get_distance(aln)
        self.assertEqual(dmat["Alpha", "Alpha"], 0.0)
        self.assertEqual(dmat["Alpha", "Gamma"], 1.0)
        # Comparing characters only -- 4 misses, 1 match
        dmat = DistanceCalculator().get_distance(aln)
        self.assertEqual(dmat["Alpha", "Alpha"], 0.0)
        self.assertAlmostEqual(dmat["Alpha", "Gamma"], 4.0 / 5.0)

    def test_nonmatching_seqs(self):
        aln = Align.read(
            StringIO(">Alpha\nA-A--\n>Beta\nXXXXX\n>Gamma\n-Y-Y-"), "fasta"
        )
        # With a proper scoring matrix -- no matches
        dmat = DistanceCalculator("blosum62").get_distance(aln)
        self.assertEqual(dmat["Alpha", "Alpha"], 0.0)
        self.assertEqual(dmat["Alpha", "Gamma"], 1.0)
        # Comparing characters only -- 4 misses, 1 match
        dmat = DistanceCalculator().get_distance(aln)
        self.assertEqual(dmat["Alpha", "Alpha"], 0.0)
        self.assertAlmostEqual(dmat["Alpha", "Gamma"], 4.0 / 5.0)

    def test_matrix_distance_can_exceed_one(self):
        # A substitution-matrix distance is 1 - score / max_score, so it is
        # above 1 when the alignment score is negative and max_score is
        # positive, as here. This pins the
        # documented behaviour; capping at 1 (biopython/biopython#5348) was
        # not adopted (biopython/biopython#5341).
        for model, seq1, seq2, distance in (
            ("identity", "AAAA", "CCCC", 1.0),
            ("blastn", "AAAA", "CCCC", 1 + 16 / 20),
            ("megablast", "AAAA", "CCCC", 1 + 8 / 4),
            ("blosum62", "WWWW", "GGGG", 1 + 8 / 44),
        ):
            with self.subTest(model=model):
                fasta = f">one\n{seq1}\n>two\n{seq2}\n"
                aln = Align.read(StringIO(fasta), "fasta")
                dm = DistanceCalculator(model).get_distance(aln)
                self.assertAlmostEqual(dm["one", "two"], distance)

    def test_matrix_distance_negative_max_score(self):
        # Ambiguity codes score -1 against themselves in NUC.4.4 and
        # megablast, so max_score can be negative and the distance can be
        # below 0; a negative score then does not mean a distance above 1.
        for model, seq1, seq2, distance in (
            ("blastn", "SSSS", "WWWW", -3.0),
            ("megablast", "SSSS", "WWWW", -1.0),
            ("blastn", "SSSS", "SSSS", 0.0),
            ("blastn", "NNNN", "SSSS", 0.0),
        ):
            with self.subTest(model=model, seq1=seq1, seq2=seq2):
                fasta = f">one\n{seq1}\n>two\n{seq2}\n"
                aln = Align.read(StringIO(fasta), "fasta")
                dm = DistanceCalculator(model).get_distance(aln)
                self.assertAlmostEqual(dm["one", "two"], distance)

    def test_identity_skip_letters(self):
        # Identical sequences containing gap columns; skipped positions
        # must not inflate the distance (biopython/biopython#5332).
        aln = AlignIO.read(StringIO(">Alpha\nAC--GT\n>Gamma\nAC--GT"), "fasta")
        calculator = DistanceCalculator("identity", skip_letters=("-", "*"))
        self.assertEqual(calculator.get_distance(aln)["Alpha", "Gamma"], 0.0)
        # A gap column should count the same as no gap column.
        ungapped = AlignIO.read(StringIO(">Alpha\nACGT\n>Gamma\nACGA"), "fasta")
        gapped = AlignIO.read(StringIO(">Alpha\nAC--GT\n>Gamma\nAC--GA"), "fasta")
        self.assertEqual(
            calculator.get_distance(ungapped)["Alpha", "Gamma"],
            calculator.get_distance(gapped)["Alpha", "Gamma"],
        )

    def test_identity_skip_letters_gap_in_one_row(self):
        # A column with a gap in only one of the two rows is skipped for that
        # pair, with an Alignment as well as a MultipleSeqAlignment. Align.read
        # drops the columns that are gaps in every row, so the identical rows
        # above would not exercise skipping with an Alignment.
        calculator = DistanceCalculator("identity", skip_letters=("-", "*"))
        for fasta, distance in (
            (">Alpha\nAC--GT\n>Gamma\nACTTGT\n", 0.0),  # was 1 - 4/6
            (">Alpha\nAC--GA\n>Gamma\nACTTGT\n", 0.25),  # was 1 - 3/6
        ):
            for aln in (
                AlignIO.read(StringIO(fasta), "fasta"),
                Align.read(StringIO(fasta), "fasta"),
            ):
                with self.subTest(fasta=fasta, type=type(aln).__name__):
                    self.assertEqual(len(aln[0]), 6)
                    dm = calculator.get_distance(aln)
                    self.assertEqual(dm["Alpha", "Gamma"], distance)

    def test_bad_letter_raises_value_error(self):
        msa = AlignIO.read(StringIO(">Alpha\nACGT\n>Beta\nACZT\n"), "fasta")
        calc = DistanceCalculator("blastn")
        with self.assertRaisesRegex(
            ValueError, r"Bad letter 'Z' in sequence 'Beta' at position '2'"
        ):
            calc.get_distance(msa)

        # A bad letter paired only with skip letters is ignored
        msa_skipped = AlignIO.read(StringIO(">Alpha\nAC-T\n>Beta\nACZT\n"), "fasta")
        dm = calc.get_distance(msa_skipped)
        self.assertEqual(dm["Alpha", "Beta"], 0.0)

    def test_empty_sequences(self):
        from Bio.Align import MultipleSeqAlignment
        from Bio.Seq import Seq
        from Bio.SeqRecord import SeqRecord

        msa = MultipleSeqAlignment(
            [SeqRecord(Seq(""), id="Alpha"), SeqRecord(Seq(""), id="Beta")]
        )
        for model in ("identity", "blastn"):
            with self.subTest(model=model):
                dm = DistanceCalculator(model).get_distance(msa)
                self.assertEqual(dm["Alpha", "Beta"], 1)

    def test_asymmetric_scoring_matrix(self):
        import numpy as np

        from Bio.Align import substitution_matrices

        # Deliberately asymmetric 4x4 matrix over ACGT
        asym = substitution_matrices.Array(
            alphabet="ACGT",
            data=np.array(
                [
                    [4.0, 1.0, -2.0, 0.0],
                    [-1.0, 5.0, 0.0, 2.0],
                    [0.0, -3.0, 6.0, 1.0],
                    [2.0, 0.0, -1.0, 3.0],
                ]
            ),
        )
        calc = DistanceCalculator("identity")
        calc.scoring_matrix = asym
        calc.skip_letters = ("-",)

        fasta = ">S1\nAC-GTAC-GT\n>S2\nC-AGTC-AGT\n>S3\nTGAC-TGAC-\n"
        msa = AlignIO.read(StringIO(fasta), "fasta")
        dm_msa = calc.get_distance(msa)
        for i in range(len(msa)):
            for j in range(i + 1, len(msa)):
                self.assertEqual(
                    dm_msa[msa[i].id, msa[j].id], calc._pairwise(msa[i], msa[j])
                )

        aln = Align.read(StringIO(fasta), "fasta")
        dm_aln = calc.get_distance(aln)
        for i1 in range(len(aln)):
            for i2 in range(i1):
                self.assertEqual(
                    dm_aln[aln.sequences[i1].id, aln.sequences[i2].id],
                    calc._pairwise(aln[i1], aln[i2]),
                )

    def test_non_integer_scoring_matrix_exact(self):
        # The scores must be added in column order, as _pairwise does, or
        # they can differ in the last bit for matrices with non-integer
        # entries, and that last bit decides ties when building trees.
        fasta = ">S0\nVRAKVGTNSW\n>S1\nALLLKCNVRN\n>S2\nLENEFGSLDR\n>S3\nVR-KVGT-SW\n"
        msa = AlignIO.read(StringIO(fasta), "fasta")
        aln = Align.read(StringIO(fasta), "fasta")
        for model in ("gonnet1992", "dayhoff"):
            calc = DistanceCalculator(model)
            dm_msa = calc.get_distance(msa)
            dm_aln = calc.get_distance(aln)
            for i1 in range(len(msa)):
                for i2 in range(i1):
                    with self.subTest(model=model, i1=i1, i2=i2):
                        self.assertEqual(
                            dm_msa[i1, i2], calc._pairwise(msa[i2], msa[i1])
                        )
                        self.assertEqual(
                            dm_aln[i1, i2], calc._pairwise(aln[i1], aln[i2])
                        )

    def test_bytes_skip_letters_are_not_letters(self):
        # A letter of a sequence is a str, so it is never equal to bytes:
        # bytes in skip_letters skip nothing.
        # (five rows, so that numpy scores them)
        fasta = ">A\nNGNG-NR\n>B\nRCRGYRW\n>C\nACGT-AC\n>D\nACGT-AC\n>E\nACGTTAC\n"
        msa = AlignIO.read(StringIO(fasta), "fasta")
        calc = DistanceCalculator("identity", skip_letters=(b"-",))
        self.assertEqual(calc.get_distance(msa)["A", "B"], 0.8571428571428572)
        calc = DistanceCalculator("blosum62", skip_letters=(b"-",))
        with self.assertRaisesRegex(ValueError, "Bad letter '-'"):
            calc.get_distance(msa)

    def test_all_columns_skipped_gives_int_one(self):
        # As _pairwise, the distance is the int 1 when max_score is 0
        # (five rows, so that numpy scores them)
        fasta = ">A\n-T-\n>B\nT--\n>C\nTTA\n>D\nTAT\n>E\nATT\n"
        msa = AlignIO.read(StringIO(fasta), "fasta")
        dm = DistanceCalculator("identity", skip_letters="-N").get_distance(msa)
        self.assertIs(type(dm["A", "B"]), int)
        self.assertEqual(dm["A", "B"], 1)
        self.assertIs(type(dm["C", "B"]), float)
        dm = DistanceCalculator("blastn").get_distance(msa)
        self.assertIs(type(dm["A", "B"]), int)
        self.assertEqual(dm["A", "B"], 1)

    def test_alignment_rows_that_are_not_strings(self):
        # Rows are scored as the row accessor gives them: a gap in a
        # MutableSeq row is None, not "-", so it is not skipped, and a codon
        # alignment's rows differ in length.
        import numpy as np

        from Bio.Seq import MutableSeq
        from Bio.Seq import Seq
        from Bio.SeqRecord import SeqRecord

        seqs = [
            SeqRecord(MutableSeq("AC"), id="a"),
            SeqRecord(MutableSeq("AGC"), id="b"),
        ]
        aln = Align.Alignment(seqs, np.array([[0, 1, 1, 2], [0, 1, 2, 3]]))
        calc = DistanceCalculator("identity", skip_letters=("-",))
        self.assertEqual(calc.get_distance(aln)["a", "b"], 0.33333333333333337)

        aligner = Align.CodonAligner()
        aln = aligner.align(
            SeqRecord(Seq("MSR"), id="pro"), SeqRecord(Seq("ATGTCTCGT"), id="dna")
        )[0]
        self.assertEqual(
            DistanceCalculator("identity").get_distance(aln)["pro", "dna"], 1.0
        )

    def test_custom_scoring_matrices(self):
        # A matrix numpy cannot score exactly is scored by _pairwise
        import numpy as np

        from Bio.Align import substitution_matrices

        def distance(fasta, matrix):
            calc = DistanceCalculator("identity", skip_letters=("-",))
            calc.scoring_matrix = matrix
            return calc.get_distance(AlignIO.read(StringIO(fasta), "fasta"))["a", "b"]

        # A dict keyed by pairs of letters
        identity = {(x, y): int(x == y) for x in "ACGT" for y in "ACGT"}
        self.assertEqual(distance(">a\nAC-T\n>b\nAGCT\n", identity), 1 - 2 / 3)
        # int64 entries too large for float64 to hold exactly
        matrix = substitution_matrices.Array("ACGT", dims=2, dtype=np.int64)
        matrix["A", "A"] = 2**60 + 1
        matrix["C", "C"] = -(2**60) + 2
        matrix["A", "C"] = 1
        self.assertEqual(distance(">a\nAC\n>b\nCA\n", matrix), 1 - 1 / 3)
        # An infinite entry, only ever paired with a skipped letter
        matrix = substitution_matrices.Array("ACGT", dims=2)
        matrix["A", "A"] = 1
        matrix["G", "G"] = np.inf
        self.assertEqual(distance(">a\nAG\n>b\nA-\n", matrix), 0.0)

    def test_skip_letters_iterator(self):
        # As in _pairwise, an iterator is used up by the first lookups
        msa = AlignIO.read(StringIO(">a\nA-\n>b\nAC\n"), "fasta")
        calc = DistanceCalculator("identity", skip_letters=iter("-"))
        self.assertEqual(calc.get_distance(msa)["a", "b"], 0.5)


class DistanceTreeConstructorTest(unittest.TestCase):
    """Test DistanceTreeConstructor."""

    def setUp(self):
        self.msa = AlignIO.read(support.DATA / "TreeConstruction" / "msa.phy", "phylip")
        calculator = DistanceCalculator("blosum62")
        self.dm_msa = calculator.get_distance(self.msa)
        self.constructor_msa = DistanceTreeConstructor(calculator)
        self.alignment = Align.read(
            support.DATA / "TreeConstruction" / "msa.phy", "phylip"
        )
        calculator = DistanceCalculator("blosum62")
        self.dm = calculator.get_distance(self.alignment)
        self.constructor = DistanceTreeConstructor(calculator)
        # UPGMA and WPGMA give different trees for this matrix
        self.dm_abcde = DistanceMatrix(
            ["A", "B", "C", "D", "E"],
            [[0], [2, 0], [4, 4, 0], [5, 5, 11, 0], [10, 10, 10, 7.5, 0]],
        )

    def test_upgma_msa(self):
        tree = self.constructor.upgma(self.dm_msa)
        self.assertIsInstance(tree, BaseTree.Tree)
        # tree_file = StringIO()
        # Phylo.write(tree, tree_file, 'newick')
        ref_tree = Phylo.read(support.DATA / "TreeConstruction" / "upgma.tre", "newick")
        self.assertTrue(Consensus._equal_topology(tree, ref_tree))
        # ref_tree.close()

    def test_upgma(self):
        tree = self.constructor.upgma(self.dm)
        self.assertIsInstance(tree, BaseTree.Tree)
        # tree_file = StringIO()
        # Phylo.write(tree, tree_file, 'newick')
        ref_tree = Phylo.read(support.DATA / "TreeConstruction" / "upgma.tre", "newick")
        self.assertTrue(Consensus._equal_topology(tree, ref_tree))
        # check for equal distance of all terminal nodes from the root
        ref_tree.root_at_midpoint()
        for len1, len2 in combinations(
            [depth for node, depth in ref_tree.depths().items() if node.is_terminal()],
            2,
        ):
            self.assertAlmostEqual(len1, len2)

    def check_tree_distances(self, tree, expected):
        """Check the path length between each pair of terminals, given as "AB"."""
        for pair, distance in expected.items():
            with self.subTest(pair=pair):
                self.assertAlmostEqual(tree.distance(*pair), distance)

    def test_upgma_weights_by_cluster_size(self):
        # biopython/biopython#1208: upgma() used to average the distances of
        # the two clusters it merged, which is WPGMA, so that D joined E at
        # 7.5 here instead of joining ABC at 7.
        tree = self.constructor.upgma(self.dm_abcde)
        # A and B join at 2, and C joins them at 4. The mean distance from D to
        # A, B and C is (5 + 5 + 11) / 3 = 7, less than D to E (7.5), so D joins
        # them next, and E joins all four at (10 + 10 + 10 + 7.5) / 4 = 9.375.
        self.check_tree_distances(
            tree,
            {
                "AB": 2,
                "AC": 4,
                "BC": 4,
                "AD": 7,
                "BD": 7,
                "CD": 7,
                "AE": 9.375,
                "BE": 9.375,
                "CE": 9.375,
                "DE": 9.375,
            },
        )

    def test_wpgma(self):
        tree = self.constructor.wpgma(self.dm_abcde)
        # WPGMA puts D at (5 + 11) / 2 = 8 from the AB-C cluster, whatever the
        # cluster sizes, so D joins E at 7.5 first, and the two clusters join
        # at (10 + 8) / 2 = 9.
        self.check_tree_distances(
            tree,
            {
                "AB": 2,
                "AC": 4,
                "BC": 4,
                "DE": 7.5,
                "AD": 9,
                "BD": 9,
                "CD": 9,
                "AE": 9,
                "BE": 9,
                "CE": 9,
            },
        )
        for dm in (self.dm_msa, self.dm):
            tree = self.constructor.wpgma(dm)
            ref_tree = Phylo.read(
                support.DATA / "TreeConstruction" / "wpgma.tre", "newick"
            )
            self.assertTrue(Consensus._equal_topology(tree, ref_tree))

    def test_build_tree_upgma_wpgma(self):
        calculator = DistanceCalculator("blosum62")
        for method in ("upgma", "wpgma"):
            with self.subTest(method=method):
                constructor = DistanceTreeConstructor(calculator, method)
                tree = constructor.build_tree(self.alignment)
                ref_tree = Phylo.read(
                    support.DATA / "TreeConstruction" / f"{method}.tre", "newick"
                )
                self.assertTrue(Consensus._equal_topology(tree, ref_tree))

    def test_nj_msa(self):
        tree = self.constructor.nj(self.dm_msa)
        self.assertIsInstance(tree, BaseTree.Tree)
        # tree_file = StringIO()
        # Phylo.write(tree, tree_file, 'newick')
        ref_tree = Phylo.read(support.DATA / "TreeConstruction" / "nj.tre", "newick")
        self.assertTrue(Consensus._equal_topology(tree, ref_tree))
        # ref_tree.close()

        # create a matrix of length 2
        calculator = DistanceCalculator("blosum62")
        self.min_dm = calculator.get_distance(self.msa)
        for i in range(len(self.min_dm) - 2):
            del self.min_dm[len(self.min_dm) - 1]

        min_tree = self.constructor.nj(self.min_dm)
        self.assertIsInstance(min_tree, BaseTree.Tree)

        ref_min_tree = Phylo.read(
            support.DATA / "TreeConstruction" / "nj_min.tre", "newick"
        )
        self.assertTrue(Consensus._equal_topology(min_tree, ref_min_tree))

    def test_nj(self):
        tree = self.constructor.nj(self.dm)
        self.assertIsInstance(tree, BaseTree.Tree)
        # tree_file = StringIO()
        # Phylo.write(tree, tree_file, 'newick')
        ref_tree = Phylo.read(support.DATA / "TreeConstruction" / "nj.tre", "newick")
        self.assertTrue(Consensus._equal_topology(tree, ref_tree))
        # ref_tree.close()

        # create a matrix of length 2
        calculator = DistanceCalculator("blosum62")
        self.min_dm = calculator.get_distance(self.msa)
        for i in range(len(self.min_dm) - 2):
            del self.min_dm[len(self.min_dm) - 1]

        min_tree = self.constructor.nj(self.min_dm)
        self.assertIsInstance(min_tree, BaseTree.Tree)

        ref_min_tree = Phylo.read(
            support.DATA / "TreeConstruction" / "nj_min.tre", "newick"
        )
        self.assertTrue(Consensus._equal_topology(min_tree, ref_min_tree))

    def test_built_tree_msa(self):
        tree = self.constructor.build_tree(self.msa)
        self.assertIsInstance(tree, BaseTree.Tree)
        # tree_file = StringIO()
        # Phylo.write(tree, tree_file, 'newick')
        ref_tree = Phylo.read(support.DATA / "TreeConstruction" / "nj.tre", "newick")
        self.assertTrue(Consensus._equal_topology(tree, ref_tree))
        # ref_tree.close()

    def test_built_tree(self):
        tree = self.constructor.build_tree(self.alignment)
        self.assertIsInstance(tree, BaseTree.Tree)
        # tree_file = StringIO()
        # Phylo.write(tree, tree_file, 'newick')
        ref_tree = Phylo.read(support.DATA / "TreeConstruction" / "nj.tre", "newick")
        self.assertTrue(Consensus._equal_topology(tree, ref_tree))
        # ref_tree.close()

    def test_upgma_tie_breaking(self):
        # All off-diagonal distances equal: UPGMA uses >= in row-major order,
        # so the last pair (3, 2) = (D, C) merges first.
        dm = DistanceMatrix(
            ["A", "B", "C", "D"],
            [[0], [1.0, 0], [1.0, 1.0, 0], [1.0, 1.0, 1.0, 0]],
        )
        tree = self.constructor.upgma(dm)
        inner1 = tree.find_any(name="Inner1")
        self.assertEqual([c.name for c in inner1.clades], ["D", "C"])

    def test_nj_tie_breaking_and_single_taxon(self):
        # All off-diagonal distances equal: NJ uses > in row-major order,
        # so (1, 0) stays the minimum and keeps historical child order [A, B].
        dm = DistanceMatrix(
            ["A", "B", "C", "D"],
            [[0], [1.0, 0], [1.0, 1.0, 0], [1.0, 1.0, 1.0, 0]],
        )
        tree = self.constructor.nj(dm)
        inner1 = tree.find_any(name="Inner1")
        self.assertEqual([c.name for c in inner1.clades], ["A", "B"])

        # Single-taxon distance matrix
        dm1 = DistanceMatrix(["Solo"], [[0]])
        tree1 = self.constructor.nj(dm1)
        self.assertFalse(tree1.rooted)
        self.assertEqual(tree1.root.name, "Solo")

        # An empty distance matrix raises IndexError, as it always has
        with self.assertRaises(IndexError):
            self.constructor.nj(DistanceMatrix([]))

    def test_nj_ties_from_identity_distances(self):
        # Identity distances tie often, so the row sums of the distance
        # matrix must be added in the same order as before, or a tie in the
        # last bit breaks the other way and the topology changes.
        fasta = (
            ">S0\nCAAGTTCGCCCCCGTGCCCA\n"
            ">S1\nTAAGAGCACCTCCGTGCCAA\n"
            ">S2\nTAGGACCACCCCCGTGCTCA\n"
            ">S3\nTAAGACCTCCCCCGTGCCCA\n"
            ">S4\nTAAGACCACCCCCGGGCCCA\n"
            ">S5\nTAAGACCCGCCCCGTGACCA\n"
            ">S6\nTAAGACCACCCCCGTGCCCA\n"
            ">S7\nTAAGACCACCCCCGTGCCCA\n"
        )
        msa = AlignIO.read(StringIO(fasta), "fasta")
        dm = DistanceCalculator("identity").get_distance(msa)
        tree = self.constructor.nj(dm)
        self.assertEqual(
            format(tree, "newick").strip(),
            "(((S4:0.05,(((S5:0.125,S3:0.025)Inner1:0.005,S0:0.17)Inner2:0.0125,"
            "S1:0.1375)Inner3:0.0125)Inner4:5.5511151e-17,S2:0.1)Inner5:0,"
            "S6:0,S7:0)Inner6:0;",
        )
        self.assertEqual(
            [(c.name, c.branch_length) for c in tree.find_clades()],
            [
                ("Inner6", 0),
                ("Inner5", 0.0),
                ("Inner4", 5.551115123125783e-17),
                ("S4", 0.04999999999999999),
                ("Inner3", 0.012499999999999956),
                ("Inner2", 0.012499999999999997),
                ("Inner1", 0.004999999999999977),
                ("S5", 0.125),
                ("S3", 0.025000000000000022),
                ("S0", 0.17),
                ("S1", 0.1375),
                ("S2", 0.09999999999999998),
                ("S6", 0.0),
                ("S7", 0.0),
            ],
        )

    def test_wpgma_branch_lengths_exact(self):
        # A clade's height is the longest path to a tip, as a sum of branch
        # lengths, which is not always exactly half the merge distance.
        dm = DistanceMatrix(
            ["T0", "T1", "T2", "T3"],
            [
                [0],
                [0.9230769230769231, 0],
                [0.9230769230769231, 0.7692307692307693, 0],
                [0.6153846153846154, 0.23076923076923078, 0.9230769230769231, 0],
            ],
        )
        tree = self.constructor.wpgma(dm)
        self.assertEqual(
            tree.find_any(name="Inner2").branch_length, 0.057692307692307654
        )

    def test_distances_not_python_floats(self):
        # Distances other than finite Python ints and floats with a zero
        # diagonal are handled by the scalar code, in their own arithmetic.
        from fractions import Fraction

        import numpy as np

        f = np.float32
        dm = DistanceMatrix(["A", "B", "C"], [[0], [f(0.1), 0], [f(0.2), f(0.3), 0]])
        self.assertEqual(self.constructor.nj(dm).find_any(name="A").branch_length, 0)

        third = Fraction(1, 3)
        dm = DistanceMatrix(
            ["A", "B", "C", "D"],
            [
                [0],
                [third, 0],
                [2 * third, third + Fraction(1, 10**20), 0],
                [1, 1, 1, 0],
            ],
        )
        for method in (self.constructor.upgma, self.constructor.wpgma):
            inner1 = method(dm).find_any(name="Inner1")
            self.assertEqual([c.name for c in inner1.clades], ["B", "A"])

        # NJ adds the diagonal into its row sums
        dm = DistanceMatrix(
            ["A", "B", "C", "D"], [[0], [0.5, 0], [0.1, 0.2, 0], [0.4, 0.3, 0.6, 0]]
        )
        dm.matrix[2][2] = 5.0
        self.assertEqual(
            self.constructor.nj(dm).find_any(name="C").branch_length, 1.275
        )


class ParsimonyScorerTest(unittest.TestCase):
    """Test ParsimonyScorer."""

    def test_get_score_msa(self):
        aln = AlignIO.read(support.DATA / "TreeConstruction" / "msa.phy", "phylip")
        tree = Phylo.read(support.DATA / "TreeConstruction" / "upgma.tre", "newick")
        scorer = ParsimonyScorer()
        score = scorer.get_score(tree, aln)
        self.assertEqual(score, 2 + 1 + 2 + 2 + 1 + 1 + 1 + 3)

        alphabet = ["A", "T", "C", "G"]
        step_matrix = [[0], [2.5, 0], [2.5, 1, 0], [1, 2.5, 2.5, 0]]
        matrix = _Matrix(alphabet, step_matrix)
        scorer = ParsimonyScorer(matrix)
        score = scorer.get_score(tree, aln)
        self.assertEqual(score, 3.5 + 2.5 + 3.5 + 3.5 + 2.5 + 1 + 2.5 + 4.5)

        alphabet = [
            "A",
            "C",
            "D",
            "E",
            "F",
            "G",
            "H",
            "I",
            "K",
            "L",
            "M",
            "N",
            "P",
            "Q",
            "R",
            "1",
            "2",
            "T",
            "V",
            "W",
            "Y",
            "*",
            "-",
        ]
        step_matrix = [
            [0],
            [2, 0],
            [1, 2, 0],
            [1, 2, 1, 0],
            [2, 1, 2, 2, 0],
            [1, 1, 1, 1, 2, 0],
            [2, 2, 1, 2, 2, 2, 0],
            [2, 2, 2, 2, 1, 2, 2, 0],
            [2, 2, 2, 1, 2, 2, 2, 1, 0],
            [2, 2, 2, 2, 1, 2, 1, 1, 2, 0],
            [2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 0],
            [2, 2, 1, 2, 2, 2, 1, 1, 1, 2, 2, 0],
            [1, 2, 2, 2, 2, 2, 1, 2, 2, 1, 2, 2, 0],
            [2, 2, 2, 1, 2, 2, 1, 2, 1, 1, 2, 2, 1, 0],
            [2, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 2, 1, 1, 0],
            [1, 1, 2, 2, 1, 2, 2, 2, 2, 1, 2, 2, 1, 2, 2, 0],
            [2, 1, 2, 2, 2, 1, 2, 1, 2, 2, 2, 1, 2, 2, 1, 2, 0],
            [1, 2, 2, 2, 2, 2, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 0],
            [1, 2, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0],
            [2, 1, 2, 2, 2, 1, 2, 2, 2, 1, 2, 3, 2, 2, 1, 1, 2, 2, 2, 0],
            [2, 1, 1, 2, 1, 2, 1, 2, 2, 2, 3, 1, 2, 2, 2, 1, 2, 2, 2, 2, 0],
            [2, 1, 2, 1, 2, 1, 2, 2, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2, 1, 1, 0],
            [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0],
        ]

        matrix = _Matrix(alphabet, step_matrix)
        scorer = ParsimonyScorer(matrix)
        score = scorer.get_score(tree, aln)
        self.assertEqual(score, 3 + 1 + 3 + 3 + 2 + 1 + 2 + 5)

    def test_get_score(self):
        aln = Align.read(support.DATA / "TreeConstruction" / "msa.phy", "phylip")
        tree = Phylo.read(support.DATA / "TreeConstruction" / "upgma.tre", "newick")
        scorer = ParsimonyScorer()
        score = scorer.get_score(tree, aln)
        self.assertEqual(score, 2 + 1 + 2 + 2 + 1 + 1 + 1 + 3)

        alphabet = ["A", "T", "C", "G"]
        step_matrix = [[0], [2.5, 0], [2.5, 1, 0], [1, 2.5, 2.5, 0]]
        matrix = _Matrix(alphabet, step_matrix)
        scorer = ParsimonyScorer(matrix)
        score = scorer.get_score(tree, aln)
        self.assertEqual(score, 3.5 + 2.5 + 3.5 + 3.5 + 2.5 + 1 + 2.5 + 4.5)

        alphabet = [
            "A",
            "C",
            "D",
            "E",
            "F",
            "G",
            "H",
            "I",
            "K",
            "L",
            "M",
            "N",
            "P",
            "Q",
            "R",
            "1",
            "2",
            "T",
            "V",
            "W",
            "Y",
            "*",
            "-",
        ]
        step_matrix = [
            [0],
            [2, 0],
            [1, 2, 0],
            [1, 2, 1, 0],
            [2, 1, 2, 2, 0],
            [1, 1, 1, 1, 2, 0],
            [2, 2, 1, 2, 2, 2, 0],
            [2, 2, 2, 2, 1, 2, 2, 0],
            [2, 2, 2, 1, 2, 2, 2, 1, 0],
            [2, 2, 2, 2, 1, 2, 1, 1, 2, 0],
            [2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 0],
            [2, 2, 1, 2, 2, 2, 1, 1, 1, 2, 2, 0],
            [1, 2, 2, 2, 2, 2, 1, 2, 2, 1, 2, 2, 0],
            [2, 2, 2, 1, 2, 2, 1, 2, 1, 1, 2, 2, 1, 0],
            [2, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 2, 1, 1, 0],
            [1, 1, 2, 2, 1, 2, 2, 2, 2, 1, 2, 2, 1, 2, 2, 0],
            [2, 1, 2, 2, 2, 1, 2, 1, 2, 2, 2, 1, 2, 2, 1, 2, 0],
            [1, 2, 2, 2, 2, 2, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 0],
            [1, 2, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0],
            [2, 1, 2, 2, 2, 1, 2, 2, 2, 1, 2, 3, 2, 2, 1, 1, 2, 2, 2, 0],
            [2, 1, 1, 2, 1, 2, 1, 2, 2, 2, 3, 1, 2, 2, 2, 1, 2, 2, 2, 2, 0],
            [2, 1, 2, 1, 2, 1, 2, 2, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2, 1, 1, 0],
            [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0],
        ]

        matrix = _Matrix(alphabet, step_matrix)
        scorer = ParsimonyScorer(matrix)
        score = scorer.get_score(tree, aln)
        self.assertEqual(score, 3 + 1 + 3 + 3 + 2 + 1 + 2 + 5)

    def make_msa(self, *rows, names="ABCDEFGH"):
        """Return a MultipleSeqAlignment of the rows."""
        return Align.MultipleSeqAlignment(
            SeqRecord(Seq(row), id=name) for row, name in zip(rows, names)
        )

    def check_score(self, score, expected):
        """Check the value and the type of a score."""
        self.assertEqual(repr(score), repr(expected))

    def get_score(self, newick, alignment, matrix=None):
        """Return the score on a rooted tree."""
        tree = Phylo.read(StringIO(newick), "newick", rooted=True)
        return ParsimonyScorer(matrix).get_score(tree, alignment)

    def test_score_types(self):
        # An int if only ints of the matrix were added up, whatever its other
        # entries are; the first of equal minima decides
        newick = "((A,B),(C,D));"
        msa = self.make_msa("ACGA", "ACGC", "ATGC", "ATGA")
        self.check_score(self.get_score(newick, msa), 3)
        matrix = _Matrix(list("ACGT"), [[0], [2, 0], [1, 2, 0], [2, 1, 2, 0]])
        self.check_score(self.get_score(newick, msa, matrix), 5)
        matrix = _Matrix(list("ACGT"), [[0], [2, 0], [1, 2, 0], [2.5, 1, 2.5, 0]])
        self.check_score(self.get_score(newick, msa, matrix), 5)
        matrix = _Matrix(list("ACGT"), [[0], [2.0, 0], [1, 2, 0], [2.5, 1, 2.5, 0]])
        self.check_score(self.get_score(newick, msa, matrix), 5.0)
        msa = self.make_msa("A", "C")
        matrix = _Matrix(list("AC"), [[0], [1, 0.0]])
        self.check_score(self.get_score("(A,B);", msa, matrix), 1)
        matrix = _Matrix(list("CA"), [[0.0], [1, 0]])
        self.check_score(self.get_score("(A,B);", msa, matrix), 1.0)
        # Equal minima below an internal clade
        msa = self.make_msa("A", "C", "A")
        matrix = _Matrix(list("AC"), [[1], [1, 1.0]])
        self.check_score(self.get_score("((A,B),C);", msa, matrix), 4)
        # Adding the score 0 of a letter turns -0.0 into 0.0
        msa = self.make_msa("A", "C")
        matrix = _Matrix(list("AC"), [[-0.0], [-0.0, -0.0]])
        self.check_score(self.get_score("(A,B);", msa, matrix), 0.0)
        # No columns with different letters
        self.check_score(self.get_score("(A,B);", self.make_msa("A", "A"), matrix), 0)

    def test_score_float_order(self):
        # 0.1 + 0.2 + 0.3 depends on the order of the additions
        matrix = _Matrix(
            list("ACGT"), [[0.0], [0.1, 0.0], [0.2, 0.7, 0.0], [0.3, 0.7, 0.7, 0.0]]
        )
        msa = self.make_msa("AAA", "CGT")
        self.check_score(self.get_score("(A,B);", msa, matrix), 0.6000000000000001)
        msa = self.make_msa("AAA", "TGC")
        self.check_score(self.get_score("(A,B);", msa, matrix), 0.6)

    def test_score_infinite_cost(self):
        inf = float("inf")
        matrix = _Matrix(list("ACG"), [[0], [inf, 0], [1, 1, 0]])
        msa = self.make_msa("A", "C")
        self.check_score(self.get_score("(A,B);", msa, matrix), 2)
        matrix = _Matrix(list("AC"), [[0], [inf, 0]])
        self.check_score(self.get_score("(A,B);", msa, matrix), inf)
        msa = self.make_msa("A", "C", "A")
        self.check_score(self.get_score("((A,B),C);", msa, matrix), inf)

    def test_score_other_numbers(self):
        # Integers too large for a float, and Fraction
        msa = self.make_msa("A", "C")
        matrix = _Matrix(list("AC"), [[0], [2**60 + 1, 0]])
        self.check_score(self.get_score("(A,B);", msa, matrix), 2**60 + 1)
        matrix = _Matrix(list("AC"), [[0], [Fraction(1, 3), 0]])
        self.check_score(self.get_score("(A,B);", msa, matrix), Fraction(1, 3))

    def test_skipped_columns(self):
        # A column of one letter scores 0, even if the matrix has a non-zero
        # diagonal or does not have the letter
        matrix = _Matrix(["A", "C"], [[5], [1, 5]])
        msa = self.make_msa("AAN", "ACN", "AAN")
        self.check_score(self.get_score("((A,B),C);", msa, matrix), 8)
        msa = self.make_msa("AA", "AC", "AA")  # all letters are in the matrix
        self.check_score(self.get_score("((A,B),C);", msa, matrix), 8)

    def test_unusual_trees(self):
        # Of three clades below the root, only the first two are used
        msa = self.make_msa("A", "A", "C")
        matrix = _Matrix(["A", "C"], [[1], [3, 1]])
        self.check_score(self.get_score("(A,B,C);", msa), 0)
        self.check_score(self.get_score("(A,B,C);", msa, matrix), 2)
        # The same clade twice
        tree = Phylo.read(StringIO("((A,B),(C,D));"), "newick", rooted=True)
        tree.root.clades[1] = tree.root.clades[0]
        msa = self.make_msa("A", "C", "G", "T", names="AABB")
        self.check_score(ParsimonyScorer().get_score(tree, msa), 2)

    def test_letter_not_in_matrix(self):
        matrix = _Matrix(["A", "C"], [[0], [1, 0]])
        msa = self.make_msa("XAACa", "XACNA", "XARCA")
        with self.assertRaises(ValueError) as context:
            self.get_score("((A,B),C);", msa, matrix)
        with self.assertRaises(ValueError) as expected:
            matrix.names.index("R")  # the message depends on the Python version
        self.assertEqual(str(context.exception), str(expected.exception))
        self.check_score(self.get_score("((A,B),C);", msa), 4)

    def test_reverse_strand_alignment(self):
        rows = ["AC-GTTa", "ACTG--A", "GCTGTTA"]
        sequences, coordinates = Align.Alignment.parse_printed_alignment(
            [row.encode() for row in rows]
        )
        records = [
            SeqRecord(Seq(sequence), id=name)
            for sequence, name in zip(sequences, "ABC")
        ]
        records[1].seq = records[1].seq.reverse_complement()
        coordinates[1] = len(records[1]) - coordinates[1]
        alignment = Align.Alignment(records, coordinates)
        matrix = _Matrix(
            list("ACGT-a"),
            [
                [0],
                [2, 0],
                [1, 2, 0],
                [2, 1, 2, 0],
                [3, 3, 3, 3, 0],
                [0.5, 4, 4, 4, 4, 0],
            ],
        )
        for aln in (self.make_msa(*rows), alignment):
            self.check_score(self.get_score("((C,A),B);", aln), 5)
            self.check_score(self.get_score("((C,A),B);", aln, matrix), 10.5)

    def test_score_side_effects(self):
        # The alignment is sorted and the tree rooted, both in place
        rows = {"C": "AC", "A": "AG", "B": "CG"}
        msa = self.make_msa(*rows.values(), names=list(rows))
        for aln in (msa, self.make_msa(*rows.values(), names=list(rows)).alignment):
            tree = Phylo.read(StringIO("(A:1,B:2,C:4);"), "newick")
            self.check_score(ParsimonyScorer().get_score(tree, aln), 2)
            self.assertTrue(tree.rooted)
            self.assertEqual(len(tree.root), 2)
            records = aln if aln is msa else aln.sequences
            self.assertEqual([record.id for record in records], ["A", "B", "C"])

    def test_taxa_not_matching(self):
        msa = self.make_msa("AA", "CA", "CG")
        self.assertRaises(ValueError, self.get_score, "((A,B),D);", msa)
        # Only the names present in both the tree and the alignment are compared
        self.check_score(self.get_score("(A,B);", msa), 1)
        self.assertRaises(KeyError, self.get_score, "((A,B),(C,D));", msa)
        matrix = _Matrix(list("ACG"), [[0], [1, 0], [1, 1, 0]])
        self.assertRaises(IndexError, self.get_score, "(A,B);", msa, matrix)

    def test_matrix_with_own_lookup(self):
        class CountingMatrix(_Matrix):
            lookups = 0

            def __getitem__(self, item):
                self.lookups += 1
                return self.lookups

        matrix = CountingMatrix(["A", "C"], [[0], [1, 0]])
        score = self.get_score("(A,B);", self.make_msa("AA", "CC"), matrix)
        self.check_score(score, 26)

    def test_small_inputs(self):
        matrix = _Matrix(["A", "C"], [[0.0], [1.0, 0.0]])
        for m in (None, matrix):
            self.check_score(self.get_score("A;", self.make_msa("ACN"), m), 0)
            self.check_score(self.get_score("(A,B);", self.make_msa("", ""), m), 0)
            self.assertRaises(IndexError, self.get_score, "(A,B);", self.make_msa(), m)
        # Duplicate names
        msa = self.make_msa("AC", "CC", "AG", names="AAB")
        self.check_score(self.get_score("((A,A),B);", msa), 2)

    def test_many_letters(self):
        letters = bytes(range(33, 127)).decode()
        msa = self.make_msa(letters, letters[1:] + letters[0], letters[::-1])
        self.check_score(self.get_score("((A,B),C);", msa), 186)
        for size, expected in ((9, 16), (17, 32), (33, 64), (64, 126), (65, 128)):
            with self.subTest(size=size):
                part = letters[:size]
                msa = self.make_msa(part, part[1:] + part[0], part[::-1])
                self.check_score(self.get_score("((A,B),C);", msa), expected)

    def test_records_not_read_at_once(self):
        # These are left to the code that scores one column at a time
        msa = self.make_msa("ACG", "CCG", "CTG")
        for record in msa:
            record.features.append(SeqFeature())  # cannot be sliced
        self.check_score(self.get_score("((A,B),C);", msa), 2)
        self.check_score(self.get_score("((A,B),C);", msa.alignment), 2)

        class LowerSeq(Seq):
            def __getitem__(self, index):
                return super().__getitem__(index).lower()

        msa = self.make_msa("AC", "aC")
        msa[0].seq = LowerSeq("AC")
        self.check_score(self.get_score("(A,B);", msa), 1)
        msa[0].seq = Seq(None, length=2)
        with self.assertRaises(UndefinedSequenceError):
            self.get_score("(A,B);", msa)

    def test_many_columns(self):
        # Longer than one block of columns. The expected values are from the
        # code that scored one column at a time. In the first matrix, the only
        # floats are for the letter "-", which may occur in the last column.
        rng = random.Random(42)
        rows = [
            "".join("ACGT"[int(4 * rng.random())] for _ in range(7000))
            for _ in range(5)
        ]
        ints = [[0], [2, 0], [1, 2, 0], [2, 1, 2, 0], [1.5, 1.5, 1.5, 1.5, 0]]
        floats = [[0.0], [0.2, 0.0], [0.1, 0.3, 0.0], [0.7, 0.1, 0.2, 0.0]]
        floats.append([1.5, 1.5, 1.5, 1.5, 0.0])
        for matrix, last, expected in (
            (None, "A", 16647),
            (None, "-", 16648),
            (ints, "A", 26687),
            (ints, "-", 26688.5),
            (floats, "A", 3052.100000000025),
            (floats, "-", 3053.600000000025),
        ):
            with self.subTest(matrix=matrix, last=last):
                msa = self.make_msa(rows[0] + last, *(row + "A" for row in rows[1:]))
                if matrix:
                    matrix = _Matrix(list("ACGT-"), matrix)
                score = self.get_score("(((A,B),(C,D)),E);", msa, matrix)
                self.check_score(score, expected)
        # A float only in the first column
        msa = self.make_msa("-" + rows[0], *("A" + row for row in rows[1:]))
        matrix = _Matrix(list("ACGT-"), ints)
        score = self.get_score("(((A,B),(C,D)),E);", msa, matrix)
        self.check_score(score, 26688.5)

    def test_columns_not_read_one_by_one(self):
        msa = self.make_msa("ACGT" * 50, "CAGT" * 50, "CCGA" * 50)
        matrix = _Matrix(list("ACGT"), [[0], [2, 0], [1, 2, 0], [2, 1, 2, 0]])
        for aln in (msa, msa.alignment):
            for m, expected in ((None, 150), (matrix, 300)):
                with patch.object(
                    type(aln),
                    "__getitem__",
                    autospec=True,
                    side_effect=type(aln).__getitem__,
                ) as getitem:
                    self.check_score(self.get_score("((A,B),C);", aln, m), expected)
                self.assertLess(getitem.call_count, 5)


class NNITreeSearcherTest(unittest.TestCase):
    """Test NNITreeSearcher."""

    def test_get_neighbors(self):
        tree = Phylo.read(support.DATA / "TreeConstruction" / "upgma.tre", "newick")
        alphabet = ["A", "T", "C", "G"]
        step_matrix = [[0], [2.5, 0], [2.5, 1, 0], [1, 2.5, 2.5, 0]]
        matrix = _Matrix(alphabet, step_matrix)
        scorer = ParsimonyScorer(matrix)
        searcher = NNITreeSearcher(scorer)
        trees = searcher._get_neighbors(tree)
        self.assertEqual(len(trees), 2 * (5 - 3))
        Phylo.write(trees, os.path.join(temp_dir, "neighbor_trees.tre"), "newick")


class ParsimonyTreeConstructorTest(unittest.TestCase):
    """Test ParsimonyTreeConstructor."""

    def test_build_tree_msa(self):
        aln = AlignIO.read(support.DATA / "TreeConstruction" / "msa.phy", "phylip")
        tree1 = Phylo.read(support.DATA / "TreeConstruction" / "upgma.tre", "newick")
        tree2 = Phylo.read(support.DATA / "TreeConstruction" / "nj.tre", "newick")
        alphabet = ["A", "T", "C", "G"]
        step_matrix = [[0], [2.5, 0], [2.5, 1, 0], [1, 2.5, 2.5, 0]]
        matrix = _Matrix(alphabet, step_matrix)
        scorer = ParsimonyScorer(matrix)
        searcher = NNITreeSearcher(scorer)
        constructor = ParsimonyTreeConstructor(searcher, tree1)
        best_tree = constructor.build_tree(aln)
        Phylo.write(best_tree, os.path.join(temp_dir, "pars1.tre"), "newick")
        constructor.starting_tree = tree2
        best_tree = constructor.build_tree(aln)
        Phylo.write(best_tree, os.path.join(temp_dir, "pars2.tre"), "newick")
        constructor.starting_tree = None
        best_tree = constructor.build_tree(aln)
        Phylo.write(best_tree, os.path.join(temp_dir, "pars3.tre"), "newick")

    def test_build_tree(self):
        aln = Align.read(support.DATA / "TreeConstruction" / "msa.phy", "phylip")
        tree1 = Phylo.read(support.DATA / "TreeConstruction" / "upgma.tre", "newick")
        tree2 = Phylo.read(support.DATA / "TreeConstruction" / "nj.tre", "newick")
        alphabet = ["A", "T", "C", "G"]
        step_matrix = [[0], [2.5, 0], [2.5, 1, 0], [1, 2.5, 2.5, 0]]
        matrix = _Matrix(alphabet, step_matrix)
        scorer = ParsimonyScorer(matrix)
        searcher = NNITreeSearcher(scorer)
        constructor = ParsimonyTreeConstructor(searcher, tree1)
        best_tree = constructor.build_tree(aln)
        Phylo.write(best_tree, os.path.join(temp_dir, "pars1.tre"), "newick")
        constructor.starting_tree = tree2
        best_tree = constructor.build_tree(aln)
        Phylo.write(best_tree, os.path.join(temp_dir, "pars2.tre"), "newick")
        constructor.starting_tree = None
        best_tree = constructor.build_tree(aln)
        Phylo.write(best_tree, os.path.join(temp_dir, "pars3.tre"), "newick")


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
