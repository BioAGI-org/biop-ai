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
from functools import partial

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

    def test_array_results(self):
        """Test when NumPy operations preserve the Array subclass."""
        matrix = substitution_matrices.load("BLOSUM62")
        array_type = substitution_matrices.Array

        self.assertTrue(np.isscalar(np.median(matrix)))
        median = np.median(matrix, axis=0)
        self.assertIsInstance(median, array_type)
        self.assertEqual(median.alphabet, matrix.alphabet)

        self.assertIs(type(matrix.flatten()), np.ndarray)
        self.assertIs(type(matrix.ravel()), np.ndarray)
        self.assertTrue(np.isscalar(np.argmax(matrix)))
        self.assertIs(type(np.unique(matrix)), np.ndarray)

        self.assertIs(type(matrix[:2, :]), np.ndarray)
        self.assertIsInstance(matrix["A"], array_type)
        self.assertIsInstance(matrix[0], array_type)
        self.assertIsInstance(np.round(matrix), array_type)
        self.assertIs(type(np.asarray(matrix)), np.ndarray)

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

    def test_dict_explicit_tuple_alphabet_pairwise(self):
        """Test dict initialization with explicit tuple alphabet in PairwiseAligner."""
        from Bio.Align import PairwiseAligner

        word_1 = ["b", "a", "n", "a", "n", "a", "s"]
        word_2 = ["b", "a", "h", "a", "m", "a", "s"]
        alphabet = tuple(sorted(set(word_1 + word_2)))
        distances = {
            (c1, c2): (2.0 if c1 == c2 else -1.0) for c1 in alphabet for c2 in alphabet
        }

        # Default behavior without alphabet remains a string alphabet
        default_matrix = substitution_matrices.Array(data=distances)
        self.assertEqual(default_matrix.alphabet, "abhmns")
        aligner_str = PairwiseAligner()
        aligner_str.substitution_matrix = default_matrix
        self.assertAlmostEqual(aligner_str.score("bananas", "bahamas"), 8.0)

        # Explicit tuple alphabet allows aligning lists of single-char strings
        tuple_matrix = substitution_matrices.Array(alphabet=alphabet, data=distances)
        self.assertEqual(tuple_matrix.alphabet, alphabet)
        self.assertIsInstance(tuple_matrix.alphabet, tuple)
        for (c1, c2), value in distances.items():
            self.assertAlmostEqual(tuple_matrix[c1, c2], value)

        aligner = PairwiseAligner()
        aligner.substitution_matrix = tuple_matrix
        self.assertAlmostEqual(aligner.score(word_1, word_2), 8.0)
        alignments = aligner.align(word_1, word_2)
        self.assertAlmostEqual(alignments.score, 8.0)
        alignment = alignments[0]
        self.assertEqual(alignment[0], word_1)
        self.assertEqual(alignment[1], word_2)
        counts = alignment.counts(aligner)
        self.assertEqual(counts.identities, 5)
        self.assertEqual(counts.mismatches, 2)
        self.assertAlmostEqual(counts.score, 8.0)

    def test_dict_explicit_alphabet_variants(self):
        """Test dict initialization with explicit string and tuple alphabets."""
        from Bio.Align import PairwiseAligner

        # Explicit string alphabet preserves order and fills omitted entries with 0.0
        sparse_2d = {("A", "A"): 2.0, ("T", "C"): -1.5}
        matrix = substitution_matrices.Array(alphabet="TCGA", data=sparse_2d)
        self.assertEqual(matrix.alphabet, "TCGA")
        self.assertEqual(matrix.shape, (4, 4))
        self.assertAlmostEqual(matrix["A", "A"], 2.0)
        self.assertAlmostEqual(matrix["T", "C"], -1.5)
        self.assertAlmostEqual(matrix["G", "G"], 0.0)
        self.assertAlmostEqual(matrix["C", "T"], 0.0)

        # Explicit tuple alphabet of multi-character strings
        codons = ("ATG", "TAA", "TGA")
        codon_matrix = substitution_matrices.Array(
            alphabet=codons,
            data={("ATG", "ATG"): 5.0, ("TAA", "TGA"): 1.0},
        )
        self.assertEqual(codon_matrix.alphabet, codons)
        self.assertAlmostEqual(codon_matrix["ATG", "ATG"], 5.0)
        self.assertAlmostEqual(codon_matrix["TAA", "TGA"], 1.0)
        self.assertAlmostEqual(codon_matrix["TGA", "ATG"], 0.0)

        # Explicit tuple alphabet of non-string hashable items
        int_matrix = substitution_matrices.Array(
            alphabet=(10, 20, 30),
            data={(10, 10): 2.0, (20, 20): 2.0, (30, 30): 2.0, (20, 30): -1.0},
        )
        self.assertEqual(int_matrix.alphabet, (10, 20, 30))
        self.assertAlmostEqual(int_matrix[0, 0], 2.0)
        self.assertAlmostEqual(int_matrix[1, 2], -1.0)
        aligner = PairwiseAligner()
        aligner.substitution_matrix = int_matrix
        self.assertAlmostEqual(aligner.score([10, 20, 30], [10, 30]), 3.0)

        # Explicit alphabet with 1-D dictionary (string and 1-tuple keys)
        vec_str = substitution_matrices.Array(alphabet="CAG", data={"A": 3.0, "G": 1.0})
        self.assertEqual(vec_str.alphabet, "CAG")
        self.assertEqual(vec_str.shape, (3,))
        self.assertAlmostEqual(vec_str["C"], 0.0)
        self.assertAlmostEqual(vec_str["A"], 3.0)
        self.assertAlmostEqual(vec_str["G"], 1.0)

        vec_tup = substitution_matrices.Array(
            alphabet=("a", "b", "c"), data={("a",): 2.5, ("c",): -1.0}
        )
        self.assertEqual(vec_tup.alphabet, ("a", "b", "c"))
        self.assertAlmostEqual(vec_tup["a"], 2.5)
        self.assertAlmostEqual(vec_tup["b"], 0.0)
        self.assertAlmostEqual(vec_tup["c"], -1.0)

    def test_dict_1d_without_alphabet(self):
        """Test 1-D dict initialization without an explicit alphabet."""
        cases = [
            ({"B": 2.5, "A": 1.5}, "AB", ("A", 1.5), ("B", 2.5)),
            ({("B",): 2.5, ("A",): 1.5}, "AB", ("A", 1.5), ("B", 2.5)),
            ({"BB": 2.0, "AA": 1.0}, ("AA", "BB"), ("AA", 1.0), ("BB", 2.0)),
            ({("BB",): 2.0, ("AA",): 1.0}, ("AA", "BB"), ("AA", 1.0), ("BB", 2.0)),
        ]
        for data, expected_alphabet, (k1, v1), (k2, v2) in cases:
            with self.subTest(data=data):
                vec = substitution_matrices.Array(data=data)
                self.assertEqual(vec.alphabet, expected_alphabet)
                self.assertEqual(vec.shape, (2,))
                self.assertAlmostEqual(vec[k1], v1)
                self.assertAlmostEqual(vec[k2], v2)

    def test_dict_with_every_value_given(self):
        """No default is needed, so any dtype can be used."""
        day = np.datetime64("2025-01-01")
        matrix = substitution_matrices.Array(
            data={("A", "A"): day}, dtype="datetime64[D]"
        )
        self.assertEqual(matrix["A", "A"], day)

    def test_dict_same_letter_twice(self):
        with self.assertRaisesRegex(ValueError, "same letter twice"):
            substitution_matrices.Array(data={"A": 1, ("A",): 2})

    def test_dict_validation_errors(self):
        """Test error handling for invalid alphabet and dict combinations."""
        cases = [
            (["A", "B"], {("A", "B"): 1.0}, "string or a tuple"),
            ("AA", {("A", "A"): 1.0}, "contains 'A' more than once"),
            (("a", "a"), {("a", "a"): 1.0}, "contains 'a' more than once"),
            (("a", "b"), {("a", "c"): 1.0}, "key 'c' not in alphabet"),
            ("AB", {"C": 1.0}, "key 'C' not in alphabet"),
            ("AB", {"AB": 1.0}, "key 'AB' not in alphabet"),
            ("AB", {("C",): 1.0}, "key 'C' not in alphabet"),
            ("AB", {"A": 1.0, ("A", "B"): 2.0}, "inconsistent dimensions"),
            (None, {"A": 1.0, ("A", "B"): 2.0}, "inconsistent dimensions"),
            ("AB", {("A", "B", "A"): 1.0}, r"1- or 2- dimensional \(found 3"),
            (None, {("A", "B", "A"): 1.0}, r"1- or 2- dimensional \(found 3"),
            ("AB", {}, "empty dictionary"),
            (None, {}, "empty dictionary"),
            (None, {1: 2.0}, "expected string or tuple"),
        ]
        for alphabet, data, pattern in cases:
            with self.subTest(alphabet=alphabet, data=data):
                with self.assertRaisesRegex(ValueError, pattern):
                    substitution_matrices.Array(alphabet=alphabet, data=data)
        with self.assertRaisesRegex(ValueError, "dims must be None if data is a dict"):
            substitution_matrices.Array(alphabet="AB", dims=2, data={("A", "B"): 1.0})


class TestNumpyFunctions(unittest.TestCase):
    """Test numpy operations that change the shape or the order of an Array.

    A result is labelled by letters only if these are the right letters. Any
    other result must be a plain numpy array, not an Array without alphabet.
    """

    @classmethod
    def setUpClass(cls):
        cls.matrix = substitution_matrices.load("BLOSUM62")
        cls.vector = cls.matrix["A"]
        cls.dna = substitution_matrices.Array(
            "ACGT",
            dims=2,
            data=np.array([[9, 1, 2, 3], [1, 8, 4, 5], [2, 4, 7, 5], [3, 5, 6, 0]]),
        )

    def check_plain(self, function, array):
        """Check that the result is the plain array found for plain input."""
        result = function(array)
        self.assertIs(type(result), np.ndarray)
        np.testing.assert_allclose(result, function(np.array(array)))
        str(result)
        np.testing.assert_array_equal(result, result)

    def check_labelled(self, function, array):
        """Check that the result has the values for plain input, and letters."""
        result = function(array)
        self.assertIs(type(result), substitution_matrices.Array)
        self.assertEqual(result.alphabet, array.alphabet)
        np.testing.assert_allclose(result, function(np.array(array)))
        return result

    def test_truncated_slices(self):
        """A part of a matrix must not be labelled by the full alphabet."""
        matrix = self.matrix
        row = matrix[1:2, :]
        self.assertIs(type(row), np.ndarray)
        # This returned -1, the score of R and A.
        with self.assertRaises(IndexError):
            row["A", "A"]
        functions = (
            lambda m: m[1:2],
            lambda m: m[:, 1:2],
            lambda m: m[[1]],
            lambda m: m[:, [1]],
            lambda m: m[1:2, 1:2],
            lambda m: m[:2, :2],
            lambda m: m[None],
            lambda m: np.take(m, [1], axis=0),
            lambda m: np.take(m, [1], axis=1),
            lambda m: m.compress([False, True], axis=0),
            lambda m: m.sum(axis=0, keepdims=True),
            lambda m: m.argmax(axis=1, keepdims=True),
            lambda m: np.median(m, axis=0, keepdims=True),
        )
        for array in (matrix, self.dna):
            for i, function in enumerate(functions):
                with self.subTest(size=len(array), i=i):
                    self.check_plain(function, array)
        self.check_plain(lambda v: v[:3], self.vector)

    def test_outer_product(self):
        """A vector turned into a row or a column keeps its alphabet."""
        for function in (
            lambda v: v[:, None],
            lambda v: v[None, :],
            lambda v: 2 * v[:, None],
            lambda v: v[:, None][:, 0],
            lambda v: v[:, None] * v[None, :],
            lambda v: v[:, None].dot(v[None, :]),
            lambda v: np.multiply.outer(v, v),
        ):
            self.check_labelled(function, self.vector)

    def test_changed_shape(self):
        """Results of another shape are plain arrays that can be printed."""
        for i, function in enumerate(
            (
                lambda m: m.reshape(-1),
                lambda m: np.reshape(m, -1),
                lambda m: m.flatten(),
                lambda m: m.ravel(),
                lambda m: np.ravel(m),
                lambda m: m.flat[:2],
                lambda m: m.view("u1"),
                lambda m: np.expand_dims(m, 0),
                lambda m: np.take(m, [0, 1, 2]),
                lambda m: np.take(m, [0, 1, 2], axis=0),
                lambda m: np.cumsum(m),
                lambda m: m.cumsum(),
                lambda m: np.repeat(m, 2, axis=0),
                lambda m: m.repeat(2),
                lambda m: np.argsort(m, axis=None),
                lambda m: np.sort(m, axis=None),
                lambda m: m.diagonal(1),
                lambda m: m.dot(np.ones((len(m), 3))),
                lambda m: m @ np.ones((len(m), 3)),
                lambda m: m + np.ones((2, 1, 1)),
                lambda m: np.concatenate([m, m]),
                lambda m: np.stack([m, m]),
                lambda m: np.unique(m),
                lambda m: np.add.reduceat(m, [0, 2]),
                lambda m: np.percentile(m, [25, 75]),
                lambda m: np.percentile(m, [25, 75], axis=0),
            )
        ):
            with self.subTest(i=i):
                self.check_plain(function, self.matrix)
        for part in np.split(self.matrix, 2):
            self.assertIs(type(part), np.ndarray)
        values, counts = np.unique(self.matrix, return_counts=True)
        self.assertIs(type(values), np.ndarray)
        self.assertEqual(counts.sum(), self.matrix.size)

    def test_coincidental_size(self):
        """A result with as many elements as letters may not be about letters."""
        for i, function in enumerate(
            (
                lambda m: m[m > 5],
                lambda m: m[..., m > 5],
                lambda m: m[m > 5, ...],
                lambda m: m.take([1, 6, 3, 2]),
                lambda m: m.flat[1:5],
                lambda m: m.compress([False, True, True, True, True]),
                lambda m: np.percentile(m, [0, 25, 50, 75]),
                lambda m: np.percentile(m, [0, 25, 50, 75], axis=0),
                lambda m: np.quantile(m[0], [0, 0.25, 0.5, 0.75]),
                lambda m: np.unique(m[0]),
                lambda m: np.roll(m[0], 1),
                lambda m: np.gradient(m[0]),
            )
        ):
            with self.subTest(i=i):
                self.assertEqual(function(self.dna).shape[0], 4)
                self.check_plain(function, self.dna)

    def test_full_reductions(self):
        """Reducing all axes returns a number, or a plain array with keepdims."""
        for function in (
            np.median,
            np.mean,
            np.std,
            np.var,
            np.sum,
            np.max,
            np.ptp,
            np.argmax,
            np.nanmedian,
            np.nanstd,
            lambda a, **kwargs: np.percentile(a, 30, **kwargs),
        ):
            for array in (self.matrix, self.vector):
                with self.subTest(function=function, ndim=array.ndim):
                    result = function(array)
                    self.assertTrue(np.isscalar(result))
                    self.assertAlmostEqual(result, function(np.array(array)))
                    self.check_plain(partial(function, keepdims=True), array)
        self.assertAlmostEqual(self.matrix.std(), np.array(self.matrix).std())
        self.assertAlmostEqual(self.matrix.var(), np.array(self.matrix).var())

    def test_labelled_results(self):
        """Results with one entry for each letter keep the alphabet."""
        for i, function in enumerate(
            (
                lambda m: np.median(m, axis=0),
                lambda m: np.median(a=m, axis=1),
                lambda m: np.percentile(m, 30, axis=0),
                lambda m: np.nanquantile(m, 0.3, axis=1),
                lambda m: m.std(axis=0),
                lambda m: np.sum(m, axis=1),
                lambda m: m.max(axis=0),
                lambda m: m / m.sum(axis=1, keepdims=True),
                lambda m: np.exp(m),
                lambda m: m + m.T,
                lambda m: m @ m,
                lambda m: np.diag(m),
                lambda m: m[0],
                lambda m: m[:],
                lambda m: m.copy(),
                lambda m: m.view(),
                lambda m: m.astype(int),
                lambda m: np.zeros_like(m),
                lambda m: m[0].flatten(),
                lambda m: m[0].ravel(),
                lambda m: m[0].reshape(-1),
            )
        ):
            with self.subTest(i=i):
                self.check_labelled(function, self.matrix)
        median = np.median(self.matrix, axis=0)
        self.assertEqual(median["W"], np.median([self.matrix[:, "W"]]))

    def test_out(self):
        """An array given as out is filled and returned."""
        expected = np.median(np.array(self.matrix), axis=0)
        for out in (
            np.zeros(len(expected)),
            substitution_matrices.Array(self.matrix.alphabet),
        ):
            self.assertIs(np.median(self.matrix, axis=0, out=out), out)
            np.testing.assert_array_equal(np.asarray(out), expected)

    def test_flat(self):
        """The elements can be read and assigned in order."""
        matrix = self.dna.copy()
        self.assertEqual(list(matrix.flat), list(np.array(matrix).flat))
        matrix.flat = range(16)
        self.assertEqual(matrix["C", "A"], 4)

    def test_unlabelled(self):
        """An Array for which the alphabet is not set yet remains an Array."""
        array = np.arange(3.0).view(substitution_matrices.Array).copy().view()
        array = array.reshape(3)
        self.assertIs(type(array), substitution_matrices.Array)
        array.alphabet = "XYZ"
        self.assertEqual(array["Z"], 2)

    def test_single_letter(self):
        """Numpy operations work for an alphabet of one letter."""
        matrix = substitution_matrices.Array("A", dims=2, data=np.array([[3.0]]))
        self.assertEqual(matrix.squeeze(), 3)
        self.assertEqual(np.nanstd(matrix), 0)
        self.assertEqual(matrix[0:1, :]["A", "A"], 3)

    def test_single_letter_keepdims(self):
        """A keepdims reduction is plain, though its shape fits one letter."""
        matrix = substitution_matrices.Array("A", dims=2, data=np.array([[3.0]]))
        for function in (
            np.sum,
            np.mean,
            np.std,
            np.max,
            np.all,
            np.argmax,
            np.nanargmin,
            np.nanstd,
            np.median,
            np.nanmedian,
            partial(np.percentile, q=30),
            substitution_matrices.Array.argmax,
            np.add.reduce,
        ):
            for array in (matrix, matrix[0]):
                with self.subTest(function=function, ndim=array.ndim):
                    result = function(array, keepdims=True)
                    self.assertIs(type(result), np.ndarray)
                    self.assertEqual(result.shape, array.shape)
        for name in ("argmax", "argmin"):
            with self.subTest(name=name):
                out = substitution_matrices.Array("A", dims=2, dtype=np.intp)
                self.assertIs(getattr(matrix, name)(out=out, keepdims=True), out)
        self.check_labelled(lambda m: np.sum(m, axis=0), matrix)
        self.check_labelled(lambda m: np.median(m, axis=0), matrix)
        self.check_labelled(lambda m: m / m.sum(axis=1, keepdims=True), matrix)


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
