# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for Array in the Bio.Align.substitution_matrices module."""

import math
import os
import pathlib
import pickle
import subprocess
import sys
import unittest
from collections import Counter

try:
    import numpy as np
except ImportError:
    from Bio import MissingExternalDependencyError

    raise MissingExternalDependencyError(
        "Install NumPy if you want to use Bio.Align.substitution_matrices."
    ) from None

import support

from Bio import SeqIO
from Bio.Align import PairwiseAligner
from Bio.Align import substitution_matrices
from Bio.Data import IUPACData

nucleotide_alphabet = IUPACData.unambiguous_dna_letters
protein_alphabet = IUPACData.protein_letters


class TestBasics(unittest.TestCase):
    @unittest.skipUnless(sys.implementation.name == "cpython", "requires CPython")
    def test_arraycore_import_preserves_references(self):
        extension = sys.modules["Bio.Align.substitution_matrices._arraycore"].__file__
        tests = (
            "ArrayCoreImportTests.test_successful_import",
            "ArrayCoreImportTests.test_missing_ndarray",
            "ArrayCoreImportTests.test_invalid_ndarray",
            "ArrayCoreImportTests.test_poisoned_retry",
        )
        for test in tests:
            with self.subTest(test=test):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "Tests.arraycore_import_tests",
                        test,
                        extension,
                    ],
                    check=True,
                    cwd=os.path.dirname(os.path.dirname(__file__)),
                )

    def test_basics_vector(self):
        """Test basic vector operations."""
        counts = substitution_matrices.Array("XYZ")
        self.assertEqual(str(counts), "X 0.0\nY 0.0\nZ 0.0\n")
        self.assertEqual(counts.alphabet, "XYZ")
        counts["X"] = -9
        counts[2] = 5.5
        self.assertEqual(str(counts), "X -9.0\nY  0.0\nZ  5.5\n")
        self.assertAlmostEqual(counts[0], -9)
        with self.assertRaises(IndexError):
            counts["U"]
        with self.assertRaises(IndexError):
            counts["V"] = 3.0
        with self.assertRaises(IndexError):
            counts[8]

    def test_basics_matrix(self):
        """Test basic matrix operations."""
        counts = substitution_matrices.Array("XYZ", dims=2)
        self.assertEqual(
            str(counts),
            "    X   Y   Z\nX 0.0 0.0 0.0\nY 0.0 0.0 0.0\nZ 0.0 0.0 0.0\n",
        )
        counts["X", "Z"] = 12.0
        counts[2, 1] = 3.0
        counts["Y", 0] = -2.0
        counts[0, "Y"] = 5.0
        self.assertEqual(
            str(counts),
            "     X   Y    Z\nX  0.0 5.0 12.0\nY -2.0 0.0  0.0\nZ  0.0 3.0  0.0\n",
        )
        with self.assertRaises(IndexError):
            counts["U", 1]
        with self.assertRaises(IndexError):
            counts["X", 5]
        self.assertEqual(str(counts["Y"]), "X -2.0\nY  0.0\nZ  0.0\n")
        self.assertEqual(str(counts[:, "Z"]), "X 12.0\nY  0.0\nZ  0.0\n")

    def test_read_write(self):
        """Test reading and writing substitution matrices."""
        path = support.DATA / "Align" / "hg38.chrom.sizes"
        sizes = substitution_matrices.read(path, np.int64)
        # Note that sum(sizes) below is larger than 2147483647, and won't
        # fit in an int on a 32-bits machine.
        self.assertEqual(len(sizes), 455)
        self.assertEqual(sizes["chr1"], 248956422)
        self.assertEqual(sizes["chr5"], 181538259)
        self.assertEqual(sum(sizes), 3209286105)
        lines = str(sizes).split("\n")
        self.assertEqual(lines[0], "chr1 248956422")
        self.assertEqual(lines[4], "chr5 181538259")

    def test_sequence_frequencies(self):
        """Test nucleotide and amino acid frequency calculations."""
        cases = [
            (
                "ecoli.fa",
                "ecoli.txt",
                nucleotide_alphabet,
                {
                    "A": 0.251621271,
                    "C": 0.228274968,
                    "G": 0.315175097,
                    "T": 0.204928664,
                },
            ),
            (
                "bsubtilis.fa",
                "bsubtilis.txt",
                nucleotide_alphabet,
                {
                    "A": 0.246945338,
                    "C": 0.234726688,
                    "G": 0.315755627,
                    "T": 0.202572347,
                },
            ),
            (
                "cow.fa",
                "cow.txt",
                protein_alphabet,
                {
                    "A": 0.069711538,
                    "L": 0.117788462,
                    "W": 0.015625000,
                    "Y": 0.031971154,
                },
            ),
            (
                "pig.fa",
                "pig.txt",
                protein_alphabet,
                {
                    "A": 0.070987178,
                    "L": 0.116020392,
                    "W": 0.015217055,
                    "Y": 0.031515526,
                },
            ),
        ]
        for fasta_name, txt_name, alphabet, expected_probs in cases:
            with self.subTest(fasta=fasta_name):
                counts = Counter()
                with SeqIO.parse(
                    support.DATA / "Align" / fasta_name, "fasta"
                ) as records:
                    for record in records:
                        counts.update(record.seq)
                self.assertEqual(sorted(counts.keys()), sorted(alphabet))
                txt_path = support.DATA / "Align" / txt_name
                frequencies = substitution_matrices.read(txt_path)
                self.assertEqual(frequencies.alphabet, alphabet)
                self.assertEqual(frequencies.shape, (len(alphabet),))
                for letter in alphabet:
                    self.assertAlmostEqual(frequencies[letter], counts[letter])
                self.assertEqual(frequencies.format("%d"), txt_path.read_text())
                total = sum(frequencies)
                self.assertAlmostEqual(total, sum(counts.values()))
                frequencies /= total
                self.assertEqual(frequencies.alphabet, alphabet)
                for letter, expected in expected_probs.items():
                    self.assertAlmostEqual(frequencies[letter], expected)

    def test_pickling(self):
        """Test pickling a substitution matrix."""
        matrix = substitution_matrices.load("BLOSUM62")
        loaded = pickle.loads(pickle.dumps(matrix))
        self.assertEqual(matrix.alphabet, loaded.alphabet)
        self.assertTrue(np.allclose(matrix, loaded))


class TestScoringMatrices(unittest.TestCase):
    def test_scoring_pipeline(self):
        """Test observed frequencies -> probabilities -> log-odds scores."""
        observed = substitution_matrices.Array(alphabet=protein_alphabet, dims=2)
        aligner = PairwiseAligner()
        aligner.mode = "local"
        aligner.open_gap_score = -12
        aligner.extend_gap_score = -1
        aligner.match = 6
        aligner.mismatch = -1
        cow_path = support.DATA / "Align" / "cow.fa"
        pig_path = support.DATA / "Align" / "pig.fa"
        with (
            SeqIO.parse(cow_path, "fasta") as cow_records,
            SeqIO.parse(pig_path, "fasta") as pig_records,
        ):
            for cow_record, pig_record in zip(cow_records, pig_records):
                alignments = aligner.align(cow_record.seq, pig_record.seq)
                self.assertEqual(len(alignments), 1)
                cow_aligned, pig_aligned = alignments[0].aligned
                for (cs, ce), (ps, pe) in zip(cow_aligned, pig_aligned):
                    for c1, c2 in zip(cow_record.seq[cs:ce], pig_record.seq[ps:pe]):
                        observed[c1, c2] += 1

        self.assertEqual(observed.alphabet, protein_alphabet)
        self.assertEqual(observed.shape, (20, 20))
        # Preserve the complete original counts as an independent reference.
        counts = np.loadtxt(support.DATA / "Align" / "cow_pig_counts.txt")
        np.testing.assert_array_equal(np.asarray(observed), counts)

        # Convert observed frequencies to probabilities
        observed[:, :] /= observed.sum()
        self.assertAlmostEqual(observed.sum(), 1.0)
        self.assertAlmostEqual(observed["A", "A"], 0.057491857)
        self.assertAlmostEqual(observed["Y", "Y"], 0.028664495)

        # Symmetrize probabilities
        observed[:, :] = 0.5 * (observed + observed.transpose())
        self.assertEqual(observed.alphabet, protein_alphabet)
        self.assertTrue(np.allclose(observed, observed.transpose()))
        self.assertAlmostEqual(observed["A", "C"], 0.000040717)
        self.assertAlmostEqual(observed["A", "S"], 0.002280130)

        # Marginal amino acid probabilities and expected pair probabilities
        probabilities = np.sum(observed, 0)
        self.assertEqual(probabilities.shape, (20,))
        self.assertAlmostEqual(probabilities.sum(), 1.0)
        self.assertAlmostEqual(probabilities["A"], 0.070358306)
        self.assertAlmostEqual(probabilities["L"], 0.117793160)
        self.assertAlmostEqual(probabilities["W"], 0.015390879)
        self.assertAlmostEqual(probabilities["Y"], 0.032125407)

        expected = np.dot(probabilities[:, None], probabilities[None, :])
        self.assertEqual(expected.alphabet, protein_alphabet)
        self.assertEqual(expected.shape, (20, 20))
        self.assertAlmostEqual(expected["A", "A"], 0.004950291)
        self.assertAlmostEqual(expected["Y", "Y"], 0.001032042)

        # Log-odds scores
        scores = np.log2(observed / expected)
        self.assertEqual(scores.alphabet, protein_alphabet)
        self.assertEqual(scores.shape, (20, 20))
        self.assertTrue(np.allclose(scores, scores.transpose()))
        self.assertTrue(np.all(np.diag(scores) > 0))
        # Use plain row totals to check the entire log-odds matrix, including
        # off-diagonal pairs that would pass a symmetry check alone.
        symmetric = counts + counts.T
        totals = symmetric.sum(axis=1)
        total = totals.sum()
        for i, a in enumerate(protein_alphabet):
            for j, b in enumerate(protein_alphabet):
                ratio = symmetric[i, j] * total / (totals[i] * totals[j])
                self.assertAlmostEqual(scores[a, b], math.log2(ratio), msg=(a, b))

    def test_ident(self):
        """Test calculating the +6/-1 matrix as an approximation of BLOSUM62."""
        from Bio.Data.IUPACData import protein_letters as alphabet

        m = substitution_matrices.load("BLOSUM62")
        self.assertEqual(alphabet, "ACDEFGHIKLMNPQRSTVWY")
        match_score = round(np.mean([m[c, c] for c in alphabet]))
        mismatch_score = round(
            np.mean([m[c1, c2] for c1 in alphabet for c2 in alphabet if c1 != c2])
        )
        self.assertAlmostEqual(match_score, 6.0)
        self.assertAlmostEqual(mismatch_score, -1.0)


class TestLoading(unittest.TestCase):
    def test_loading(self):
        """Confirm that all provided substitution matrices can be loaded."""
        for name in substitution_matrices.load():
            with self.subTest(name=name):
                self.assertIsNotNone(substitution_matrices.load(name))

    def test_loading_by_path(self):
        """Confirm that load accepts only the name of a provided matrix."""
        path = os.path.abspath(support.DATA / "Align" / "ecoli.txt")
        directory = os.path.dirname(os.path.realpath(substitution_matrices.__file__))
        depth = len(os.path.join(directory, "data").split(os.sep))
        relative = os.path.splitdrive(path)[1].lstrip(os.sep)
        for name in (
            path,
            pathlib.Path(path),
            os.path.join(*[os.pardir] * depth, relative),
            os.path.join(os.pardir, "data", "BLOSUM62"),
            os.path.join(directory, "data", "BLOSUM62"),
            os.pardir,
            os.curdir,
            "",
        ):
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as cm:
                    substitution_matrices.load(name)
                self.assertIn(
                    "is not the name of a substitution matrix", str(cm.exception)
                )
        matrix = substitution_matrices.load(pathlib.PurePath("BLOSUM62"))
        self.assertAlmostEqual(matrix["A", "A"], 4.0)
        with self.assertRaises(FileNotFoundError):
            substitution_matrices.load("NOSUCHMATRIX")

    def test_reading(self):
        """Confirm matrix reading works with filename or handle."""
        matrix_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "Bio",
            "Align",
            "substitution_matrices",
            "data",
            "BLOSUM62",
        )
        fname_matrix = substitution_matrices.read(matrix_path)
        self.assertAlmostEqual(fname_matrix["A"]["A"], 4.0)
        self.assertEqual(fname_matrix.shape, (24, 24))

        with open(matrix_path) as handle:
            handle_matrix = substitution_matrices.read(handle)
            self.assertFalse(handle.closed)
        self.assertTrue(handle.closed)
        self.assertAlmostEqual(handle_matrix["A"]["A"], 4.0)
        self.assertEqual(handle_matrix.shape, (24, 24))


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
