# Copyright 2008 by Bartek Wilczynski.  All rights reserved.
# Revisions copyright 2019 by Victor Lin.
# Adapted from test_Mymodule.py by Jeff Chang.
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Tests for motifs module."""

import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from io import StringIO
from unittest import mock
from xml.etree import ElementTree
from xml.parsers import expat

try:
    import numpy as np
except ImportError:
    from Bio import MissingExternalDependencyError

    raise MissingExternalDependencyError(
        "Install numpy if you want to use Bio.motifs."
    ) from None

import support

import Bio
from Bio import _xml
from Bio import BiopythonWarning
from Bio import motifs
from Bio.motifs import mast
from Bio.motifs import meme
from Bio.motifs import xms
from Bio.motifs.matrix import PositionSpecificScoringMatrix
from Bio.motifs.matrix import PositionWeightMatrix
from Bio.motifs.thresholds import ScoreDistribution
from Bio.Seq import Seq


class TestBasic(unittest.TestCase):
    """Basic motif tests."""

    def test_weblogo_timeout(self):
        """A silent server must not block weblogo forever."""
        support.assert_client_times_out(
            self,
            """
            import os
            from urllib.request import urlopen
            from Bio import motifs
            from Bio.Seq import Seq
            motifs.urlopen = lambda request, **kwargs: urlopen(url, **kwargs)
            m = motifs.create([Seq("ACGT")])
            m.weblogo(os.devnull, timeout=0.5)
            """,
        )

    def test_format(self):
        m = motifs.create([Seq("ATATA")])
        m.name = "Foo"
        s1 = format(m, "pfm")
        expected_pfm = """  1.00   0.00   1.00   0.00  1.00
  0.00   0.00   0.00   0.00  0.00
  0.00   0.00   0.00   0.00  0.00
  0.00   1.00   0.00   1.00  0.00
"""
        s2 = format(m, "jaspar")
        expected_jaspar = """>None Foo
A [  1.00   0.00   1.00   0.00   1.00]
C [  0.00   0.00   0.00   0.00   0.00]
G [  0.00   0.00   0.00   0.00   0.00]
T [  0.00   1.00   0.00   1.00   0.00]
"""
        self.assertEqual(s2, expected_jaspar)
        s3 = format(m, "transfac")
        expected_transfac = """P0      A      C      G      T
01      1      0      0      0      A
02      0      0      0      1      T
03      1      0      0      0      A
04      0      0      0      1      T
05      1      0      0      0      A
XX
//
"""
        self.assertEqual(s3, expected_transfac)
        self.assertRaises(ValueError, format, m, "foo_bar")

    def test_relative_entropy(self):
        m = motifs.create([Seq("ATATA"), Seq("ATCTA"), Seq("TTGTA")])
        self.assertEqual(len(m.alignment), 3)
        self.assertEqual(m.background, {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25})
        self.assertEqual(m.pseudocounts, {"A": 0.0, "C": 0.0, "G": 0.0, "T": 0.0})
        self.assertTrue(
            np.allclose(
                m.relative_entropy,
                np.array([1.0817041659455104, 2.0, 0.4150374992788437, 2.0, 2.0]),
            )
        )
        m.background = {"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3}
        self.assertTrue(
            np.allclose(
                m.relative_entropy,
                np.array(
                    [
                        0.8186697601117167,
                        1.7369655941662063,
                        0.5419780939258206,
                        1.7369655941662063,
                        1.7369655941662063,
                    ]
                ),
            )
        )
        m.background = None
        self.assertEqual(m.background, {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25})
        pseudocounts = math.sqrt(len(m.alignment))
        m.pseudocounts = {
            letter: m.background[letter] * pseudocounts for letter in "ACGT"
        }
        self.assertTrue(
            np.allclose(
                m.relative_entropy,
                np.array(
                    [
                        0.3532586861097656,
                        0.7170228827697498,
                        0.11859369972847714,
                        0.7170228827697498,
                        0.7170228827697499,
                    ]
                ),
            )
        )
        m.background = {"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3}
        self.assertTrue(
            np.allclose(
                m.relative_entropy,
                np.array(
                    [
                        0.19727984803857979,
                        0.561044044698564,
                        0.20984910512125132,
                        0.561044044698564,
                        0.5610440446985638,
                    ]
                ),
            )
        )

    def test_reverse_complement(self):
        """Test if motifs can be reverse-complemented."""
        background = {"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3}
        pseudocounts = 0.5
        m = motifs.create([Seq("ATATA")])
        m.background = background
        m.pseudocounts = pseudocounts
        received_forward = format(m, "transfac")
        expected_forward = """\
P0      A      C      G      T
01      1      0      0      0      A
02      0      0      0      1      T
03      1      0      0      0      A
04      0      0      0      1      T
05      1      0      0      0      A
XX
//
"""
        self.assertEqual(received_forward, expected_forward)
        expected_forward_pwm = """\
        0      1      2      3      4
A:   0.50   0.17   0.50   0.17   0.50
C:   0.17   0.17   0.17   0.17   0.17
G:   0.17   0.17   0.17   0.17   0.17
T:   0.17   0.50   0.17   0.50   0.17
"""
        self.assertEqual(str(m.pwm), expected_forward_pwm)
        m = m.reverse_complement()
        received_reverse = format(m, "transfac")
        expected_reverse = """\
P0      A      C      G      T
01      0      0      0      1      T
02      1      0      0      0      A
03      0      0      0      1      T
04      1      0      0      0      A
05      0      0      0      1      T
XX
//
"""
        self.assertEqual(received_reverse, expected_reverse)
        expected_reverse_pwm = """\
        0      1      2      3      4
A:   0.17   0.50   0.17   0.50   0.17
C:   0.17   0.17   0.17   0.17   0.17
G:   0.17   0.17   0.17   0.17   0.17
T:   0.50   0.17   0.50   0.17   0.50
"""
        self.assertEqual(str(m.pwm), expected_reverse_pwm)
        # Same but for RNA motif.
        background_rna = {"A": 0.3, "C": 0.2, "G": 0.2, "U": 0.3}
        pseudocounts = 0.5
        m_rna = motifs.create([Seq("AUAUA")], alphabet="ACGU")
        m_rna.background = background_rna
        m_rna.pseudocounts = pseudocounts
        expected_forward_rna_counts = """\
        0      1      2      3      4
A:   1.00   0.00   1.00   0.00   1.00
C:   0.00   0.00   0.00   0.00   0.00
G:   0.00   0.00   0.00   0.00   0.00
U:   0.00   1.00   0.00   1.00   0.00
"""
        self.assertEqual(str(m_rna.counts), expected_forward_rna_counts)
        expected_forward_rna_pwm = """\
        0      1      2      3      4
A:   0.50   0.17   0.50   0.17   0.50
C:   0.17   0.17   0.17   0.17   0.17
G:   0.17   0.17   0.17   0.17   0.17
U:   0.17   0.50   0.17   0.50   0.17
"""
        self.assertEqual(str(m_rna.pwm), expected_forward_rna_pwm)
        expected_reverse_rna_counts = """\
        0      1      2      3      4
A:   0.00   1.00   0.00   1.00   0.00
C:   0.00   0.00   0.00   0.00   0.00
G:   0.00   0.00   0.00   0.00   0.00
U:   1.00   0.00   1.00   0.00   1.00
"""
        self.assertEqual(
            str(m_rna.reverse_complement().counts), expected_reverse_rna_counts
        )
        expected_reverse_rna_pwm = """\
        0      1      2      3      4
A:   0.17   0.50   0.17   0.50   0.17
C:   0.17   0.17   0.17   0.17   0.17
G:   0.17   0.17   0.17   0.17   0.17
U:   0.50   0.17   0.50   0.17   0.50
"""
        self.assertEqual(str(m_rna.reverse_complement().pwm), expected_reverse_rna_pwm)
        # Same thing, but now start with a motif calculated from a count matrix
        m = motifs.create([Seq("ATATA")])
        counts = m.counts
        m = motifs.Motif(counts=counts)
        m.background = background
        m.pseudocounts = pseudocounts
        received_forward = format(m, "transfac")
        self.assertEqual(received_forward, expected_forward)
        self.assertEqual(str(m.pwm), expected_forward_pwm)
        m = m.reverse_complement()
        received_reverse = format(m, "transfac")
        self.assertEqual(received_reverse, expected_reverse)
        self.assertEqual(str(m.pwm), expected_reverse_pwm)
        # Same, but for RNA count matrix
        m_rna = motifs.create([Seq("AUAUA")], alphabet="ACGU")
        counts = m_rna.counts
        m_rna = motifs.Motif(counts=counts, alphabet="ACGU")
        m_rna.background = background_rna
        m_rna.pseudocounts = pseudocounts
        self.assertEqual(str(m_rna.counts), expected_forward_rna_counts)
        self.assertEqual(str(m_rna.pwm), expected_forward_rna_pwm)
        self.assertEqual(
            str(m_rna.reverse_complement().counts), expected_reverse_rna_counts
        )
        self.assertEqual(str(m_rna.reverse_complement().pwm), expected_reverse_rna_pwm)

    def test_counts_and_alignment_both_given(self):
        m = motifs.create([Seq("ATATA")])
        with self.assertRaisesRegex(ValueError, "either counts or an alignment"):
            motifs.Motif(counts=m.counts, alignment=m.alignment)

    def test_xml_entity_declarations_use_shared_handler(self):
        """Test that the XMS and MEME/MAST parsers refuse entities via Bio._xml.

        One handler builds the error, so its wording cannot drift apart.
        """
        doc = b'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY e "x">]><r>&e;</r>'
        with mock.patch.object(
            _xml, "_refuse_entity_decl", side_effect=RuntimeError("shared")
        ):
            with self.assertRaisesRegex(RuntimeError, "shared"):
                xms.read(BytesIO(doc))
            with self.assertRaisesRegex(RuntimeError, "shared"):
                meme.read(BytesIO(doc))
            with self.assertRaisesRegex(RuntimeError, "shared"):
                mast.read(BytesIO(doc))


class TestDegenerateConsensus(unittest.TestCase):
    """Tests for degenerate_consensus on short alphabets and empty columns."""

    def test_three_letter_alphabet(self):
        """A three-letter alphabet has no fourth-ranked letter to inspect."""
        motif = motifs.create([Seq("A"), Seq("C"), Seq("G")], alphabet="ACG")
        # All three are equally common, so no rule before the fourth-ranked
        # count applies, and that count is the one an "ACG" motif does not
        # have.  Absent means zero, so the three-letter code V is correct.
        self.assertEqual(motif.degenerate_consensus, "V")

    def test_two_letter_alphabet(self):
        motif = motifs.create([Seq("AC"), Seq("AA")], alphabet="AC")
        self.assertEqual(motif.degenerate_consensus, "AM")

    def test_one_letter_alphabet(self):
        """A one-letter alphabet has no second-ranked letter either."""
        motif = motifs.create([Seq("AA"), Seq("AA")], alphabet="A")
        self.assertEqual(motif.degenerate_consensus, "AA")

    def test_four_letter_alphabet_is_unchanged(self):
        """Padding must not disturb the usual four-letter behaviour."""
        motif = motifs.create([Seq("AC"), Seq("CG"), Seq("GT"), Seq("TA")])
        self.assertEqual(motif.degenerate_consensus, "NN")

    def test_column_of_letters_outside_alphabet(self):
        """A column of N, gaps or Y counts nothing, so it is N, not V."""
        motif = motifs.create([Seq("ACGTN"), Seq("CGTAN")])
        self.assertEqual(motif.degenerate_consensus, "MSKWN")
        motif = motifs.create([Seq("A-Y"), Seq("A-Y")])
        self.assertEqual(motif.degenerate_consensus, "ANN")

    def test_all_zero_column_from_counts(self):
        counts = {"A": [5, 0], "C": [0, 0], "G": [0, 0], "T": [0, 0]}
        motif = motifs.Motif("ACGT", counts=counts)
        self.assertEqual(motif.degenerate_consensus, "AN")

    def test_all_zero_column_short_alphabet(self):
        """With fewer than four letters, an empty column names the alphabet.

        That is also the code for a column in which every letter is equally
        common, so a scoring-matrix column of zeros (letters at background
        frequency) agrees with the counts it came from.
        """
        counts = {"A": [3, 0], "C": [0, 0], "G": [0, 0]}
        motif = motifs.Motif("ACG", counts=counts)
        self.assertEqual(motif.degenerate_consensus, "AV")
        motif = motifs.create([Seq("AA"), Seq("CA"), Seq("GA")], alphabet="ACG")
        self.assertEqual(motif.degenerate_consensus, "VA")
        self.assertEqual(motif.pssm.degenerate_consensus, "VA")
        motif = motifs.create([Seq("AA"), Seq("CA")], alphabet="AC")
        self.assertEqual(motif.pssm.degenerate_consensus, "MA")
        motif = motifs.create([Seq("AA")], alphabet="A")
        self.assertEqual(motif.pssm.degenerate_consensus, "AA")

    def test_all_zero_column_in_alphabet_order(self):
        """The old answer for an empty column depended on the alphabet order."""
        counts = {"G": [5, 0], "A": [0, 0], "T": [0, 0], "C": [0, 0]}
        motif = motifs.Motif("GATC", counts=counts)
        self.assertEqual(motif.degenerate_consensus, "GN")

    def test_pssm_column_at_background_frequency(self):
        """Equal counts score zero under a uniform background, so give N."""
        motif = motifs.create(["AACGT", "CACGT", "GACGT", "TACGT"])
        self.assertEqual(motif.degenerate_consensus, "NACGT")
        self.assertEqual(motif.pssm.degenerate_consensus, "NACGT")
        motif.pseudocounts = 0.5
        self.assertEqual(motif.pssm.degenerate_consensus, "NACGT")

    def test_scores_summing_to_zero_are_not_an_empty_column(self):
        """Only a column of zeros is empty; log-odds may sum to zero."""
        pssm = PositionSpecificScoringMatrix(
            "ACGT",
            {"A": [1.0, 0.0], "C": [0.0, 0.0], "G": [0.0, 0.0], "T": [-1.0, 0.0]},
        )
        self.assertEqual(pssm.degenerate_consensus, "AN")


class TestCalculateConsensus(unittest.TestCase):
    """Tests for calculate_consensus edge cases."""

    def test_zero_counts_returns_undefined(self):
        """Test that all-zero counts produce undefined characters (bug #5000)."""
        # When a motif is initialized with wrong-case alphabet, all counts
        # are zero, which previously caused UnboundLocalError.
        from Bio.Align import Alignment

        alignment = Alignment(
            [Seq("acgt"), Seq("acgt")],
        )
        motif = motifs.Motif("ACGT", alignment)
        # All counts are zero because sequences are lowercase but alphabet
        # is uppercase. calculate_consensus should return undefined ("N")
        # for each position instead of raising UnboundLocalError.
        result = motif.counts.calculate_consensus()
        self.assertEqual(result, "NNNN")

    def test_zero_counts_with_identity(self):
        """Test that all-zero counts with identity parameter also works."""
        from Bio.Align import Alignment

        alignment = Alignment(
            [Seq("acgt"), Seq("acgt")],
        )
        motif = motifs.Motif("ACGT", alignment)
        result = motif.counts.calculate_consensus(identity=0.5)
        self.assertEqual(result, "NNNN")

    def test_normal_consensus_unchanged(self):
        """Test that normal consensus behavior is not affected by the fix."""
        motif = motifs.create([Seq("AAGC"), Seq("AAGC")])
        result = motif.counts.calculate_consensus()
        self.assertEqual(result, "AAGC")


class TestAlignAce(unittest.TestCase):
    """Testing parsing AlignAce output files."""

    def test_alignace_parsing(self):
        """Test if Bio.motifs can parse AlignAce output files."""
        with open(support.DATA / "motifs" / "alignace.out") as stream:
            record = motifs.parse(stream, "AlignAce")
        self.assertEqual(record.version, "AlignACE 4.0 05/13/04")
        self.assertEqual(record.command, "./AlignACE -i test.fa")
        self.assertEqual(
            record.parameters,
            {
                "expect": "10",
                "gcback": "0.38",
                "minpass": "200",
                "seed": "1227623309",
                "numcols": "10",
                "undersample": "1",
                "oversample": "1",
            },
        )
        self.assertEqual(len(record.sequences), 10)
        self.assertEqual(record.sequences[0], "SEQ1; M: CTCAATCGTAGA at 52")
        self.assertEqual(record.sequences[-1], "SEQ10; M: CTCAATCGTAGA at 3")
        expected = (
            (
                11,
                "TCTACGATTGAG",
                "TCTACGATTGAG",
                (1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1),
                57.9079,
            ),
            (
                22,
                "GCGAAGGAAGCAGCGCGTGTG",
                "CCTCGGATCGCTTGGGAAGAG",
                (1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1),
                19.6235,
            ),
            (
                18,
                "GTGCGCGAAGGAAGCAGCGCG",
                "GGGCCGTCAGCTCTCAAGTCT",
                (1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1),
                19.1804,
            ),
            (
                16,
                "GCCCCAAGCTTACCCAGGGAC",
                "GCACTTAGCAGCGTATCGTTA",
                (1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1),
                18.0097,
            ),
            (
                15,
                "CGGCACAGAGCTT",
                "CGACCTGGAGGCT",
                (1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1),
                16.8287,
            ),
            (
                18,
                "GTGCGCGAAGGAAGCAGCGCGTG",
                "GCATGGAGAGAGATCCGGAGGAG",
                (1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1),
                15.0441,
            ),
            (
                20,
                "GCGCGTGTGTGTAAC",
                "GGCCGTCAGCTCTCA",
                (1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1),
                13.3145,
            ),
            (
                20,
                "GAACCGAGGTCCGGTACGGGC",
                "GTAGATAACAGAGGTCGGGGG",
                (1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1),
                11.6098,
            ),
            (
                14,
                "CCGAGTAAAGGGCTG",
                "GAGTTCACATGGCTG",
                (1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1),
                11.2943,
            ),
            (
                18,
                "TAGAGGCGGTG",
                "TGGAGGCTTAG",
                (1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1),
                9.7924,
            ),
            (
                13,
                "GCACAGAGCTTAGCATTGAAC",
                "GGCCCTCGGATCGCTTGGGAA",
                (1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1),
                9.0139,
            ),
            (16, "GCCGTCCGTC", "AGTGCCCGAG", (1, 1, 1, 1, 1, 1, 1, 1, 1, 1), 7.5112),
            (
                16,
                "GCCGACGGGTGGTCATCGGG",
                "CCTGGAGGCTTAGACTTGGG",
                (1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1),
                5.6367,
            ),
            (
                15,
                "GCCGACGGGTGGTCATCGGG",
                "ATCCTCTGCGTCGCATGGCG",
                (1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1),
                3.8984,
            ),
            (
                14,
                "GAGGCTGTGTAT",
                "TAGGCGGGCCAT",
                (1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1),
                3.3344,
            ),
            (
                21,
                "CGGCTCAATCGTAGAGGC",
                "AGCCTCCAGGTCGCATGG",
                (1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1),
                1.0395,
            ),
        )
        self.assertEqual(len(record), len(expected))
        for motif, (n_seqs, first_seq, last_seq, mask, score) in zip(record, expected):
            self.assertEqual(motif.alphabet, "ACGT")
            self.assertEqual(len(motif.alignment.sequences), n_seqs)
            self.assertEqual(motif.alignment.sequences[0], first_seq)
            self.assertEqual(motif.alignment.sequences[-1], last_seq)
            self.assertEqual(motif.mask, mask)
            self.assertAlmostEqual(motif.score, score, places=4)
        sliced = record[0][2:-1]
        self.assertEqual(sliced.alphabet, "ACGT")
        self.assertEqual(sliced.mask, (0, 1, 1, 1, 1, 1, 0, 1, 1))
        self.assertEqual(sliced.alignment[0], "TACGATTGA")
        self.assertEqual(sliced.alignment[9], "AAAGATAGA")

    def test_alignace_malformed_motif_line(self):
        """Reject AlignACE output where a 'Motif' line is malformed."""
        # Line starts with "Motif" (passes the cheap prefix check) but the
        # first whitespace-delimited token is not exactly "Motif".
        bad_output = (
            "AlignACE 4.0 05/13/04\n"
            "./AlignACE -i test.fa\n"
            "Parameter values:\n"
            " expect = \t10\n"
            "\n"
            "Input sequences:\n"
            "#0\tSEQ1; M: ACGT at 1\n"
            "\n"
            "MotifX 1\n"
            "TCTACGATTGAG\t0\t51\t0\n"
        )
        handle = StringIO(bad_output)
        with self.assertRaisesRegex(ValueError, "Unexpected line format in AlignACE"):
            motifs.parse(handle, "AlignAce")


class TestClusterBuster(unittest.TestCase):
    """Testing parsing Cluster-Buster output files."""

    def test_clusterbuster_parsing_and_output(self):
        """Test if Bio.motifs can parse and output Cluster-Buster PFM files."""
        with open(support.DATA / "motifs" / "clusterbuster.pfm") as stream:
            record = motifs.parse(stream, "clusterbuster")
            self.assertEqual(len(record), 3)
            motif = record[0]
            self.assertEqual(motif.name, "MA0004.1")
            self.assertEqual(motif.alphabet, "GATC")
            self.assertEqual(motif.consensus, "CACGTG")
            self.assertEqual(motif.degenerate_consensus, "CACGTG")
            self.assertTrue(
                np.allclose(
                    motif.relative_entropy,
                    np.array(
                        [1.278071905112638, 1.7136030428840439, 2.0, 2.0, 2.0, 2.0]
                    ),
                )
            )
            self.assertEqual(motif[1:-2].consensus, "ACG")
            self.assertEqual(motif.length, 6)
            self.assertIsNone(motif.weight)
            self.assertIsNone(motif.gap)
            self.assertAlmostEqual(motif.counts["G", 0], 0.0)
            self.assertAlmostEqual(motif.counts["G", 1], 1.0)
            self.assertAlmostEqual(motif.counts["G", 2], 0.0)
            self.assertAlmostEqual(motif.counts["G", 3], 20.0)
            self.assertAlmostEqual(motif.counts["G", 4], 0.0)
            self.assertAlmostEqual(motif.counts["G", 5], 20.0)
            self.assertAlmostEqual(motif.counts["A", 0], 4.0)
            self.assertAlmostEqual(motif.counts["A", 1], 19.0)
            self.assertAlmostEqual(motif.counts["A", 2], 0.0)
            self.assertAlmostEqual(motif.counts["A", 3], 0.0)
            self.assertAlmostEqual(motif.counts["A", 4], 0.0)
            self.assertAlmostEqual(motif.counts["A", 5], 0.0)
            self.assertAlmostEqual(motif.counts["T", 0], 0.0)
            self.assertAlmostEqual(motif.counts["T", 1], 0.0)
            self.assertAlmostEqual(motif.counts["T", 2], 0.0)
            self.assertAlmostEqual(motif.counts["T", 3], 0.0)
            self.assertAlmostEqual(motif.counts["T", 4], 20.0)
            self.assertAlmostEqual(motif.counts["T", 5], 0.0)
            self.assertAlmostEqual(motif.counts["C", 0], 16.0)
            self.assertAlmostEqual(motif.counts["C", 1], 0.0)
            self.assertAlmostEqual(motif.counts["C", 2], 20.0)
            self.assertAlmostEqual(motif.counts["C", 3], 0.0)
            self.assertAlmostEqual(motif.counts["C", 4], 0.0)
            self.assertAlmostEqual(motif.counts["C", 5], 0.0)
            motif = record[1]
            self.assertEqual(motif.name, "MA0006.1")
            self.assertEqual(motif.alphabet, "GATC")
            self.assertEqual(motif.consensus, "TGCGTG")
            self.assertEqual(motif.degenerate_consensus, "YGCGTG")
            self.assertTrue(
                np.allclose(
                    motif.relative_entropy,
                    np.array(
                        [
                            0.28206397041108283,
                            1.7501177071668148,
                            1.7501177071668148,
                            1.7501177071668148,
                            2.0,
                            2.0,
                        ]
                    ),
                )
            )
            self.assertEqual(motif[1:-2].consensus, "GCG")
            self.assertEqual(motif.length, 6)
            self.assertIsNone(motif.weight)
            self.assertIsNone(motif.gap)
            self.assertAlmostEqual(motif.counts["G", 0], 2.0)
            self.assertAlmostEqual(motif.counts["G", 1], 23.0)
            self.assertAlmostEqual(motif.counts["G", 2], 0.0)
            self.assertAlmostEqual(motif.counts["G", 3], 23.0)
            self.assertAlmostEqual(motif.counts["G", 4], 0.0)
            self.assertAlmostEqual(motif.counts["G", 5], 24.0)
            self.assertAlmostEqual(motif.counts["A", 0], 3.0)
            self.assertAlmostEqual(motif.counts["A", 1], 0.0)
            self.assertAlmostEqual(motif.counts["A", 2], 0.0)
            self.assertAlmostEqual(motif.counts["A", 3], 0.0)
            self.assertAlmostEqual(motif.counts["A", 4], 0.0)
            self.assertAlmostEqual(motif.counts["A", 5], 0.0)
            self.assertAlmostEqual(motif.counts["T", 0], 11.0)
            self.assertAlmostEqual(motif.counts["T", 1], 1.0)
            self.assertAlmostEqual(motif.counts["T", 2], 1.0)
            self.assertAlmostEqual(motif.counts["T", 3], 1.0)
            self.assertAlmostEqual(motif.counts["T", 4], 24.0)
            self.assertAlmostEqual(motif.counts["T", 5], 0.0)
            self.assertAlmostEqual(motif.counts["C", 0], 8.0)
            self.assertAlmostEqual(motif.counts["C", 1], 0.0)
            self.assertAlmostEqual(motif.counts["C", 2], 23.0)
            self.assertAlmostEqual(motif.counts["C", 3], 0.0)
            self.assertAlmostEqual(motif.counts["C", 4], 0.0)
            self.assertAlmostEqual(motif.counts["C", 5], 0.0)
            motif = record[2]
            self.assertEqual(motif.name, "MA0008.1")
            self.assertEqual(motif.alphabet, "GATC")
            self.assertEqual(motif.consensus, "CAATTATT")
            self.assertEqual(motif.degenerate_consensus, "CAATTATT")
            self.assertTrue(
                np.allclose(
                    motif.relative_entropy,
                    np.array(
                        [
                            0.2549535827226545,
                            1.2358859454459725,
                            2.0,
                            2.0,
                            1.278071905112638,
                            1.7577078109175852,
                            1.7577078109175852,
                            1.5978208097977271,
                        ]
                    ),
                )
            )
            self.assertEqual(motif[1:-2].consensus, "AATTA")
            self.assertEqual(motif.length, 8)
            self.assertEqual(motif.weight, 3.0)
            self.assertEqual(motif.gap, 10.0)
            self.assertAlmostEqual(motif.counts["G", 0], 4.0)
            self.assertAlmostEqual(motif.counts["G", 1], 0.0)
            self.assertAlmostEqual(motif.counts["G", 2], 0.0)
            self.assertAlmostEqual(motif.counts["G", 3], 0.0)
            self.assertAlmostEqual(motif.counts["G", 4], 0.0)
            self.assertAlmostEqual(motif.counts["G", 5], 1.0)
            self.assertAlmostEqual(motif.counts["G", 6], 0.0)
            self.assertAlmostEqual(motif.counts["G", 7], 2.0)
            self.assertAlmostEqual(motif.counts["A", 0], 3.0)
            self.assertAlmostEqual(motif.counts["A", 1], 21.0)
            self.assertAlmostEqual(motif.counts["A", 2], 25.0)
            self.assertAlmostEqual(motif.counts["A", 3], 0.0)
            self.assertAlmostEqual(motif.counts["A", 4], 0.0)
            self.assertAlmostEqual(motif.counts["A", 5], 24.0)
            self.assertAlmostEqual(motif.counts["A", 6], 1.0)
            self.assertAlmostEqual(motif.counts["A", 7], 0.0)
            self.assertAlmostEqual(motif.counts["T", 0], 5.0)
            self.assertAlmostEqual(motif.counts["T", 1], 3.0)
            self.assertAlmostEqual(motif.counts["T", 2], 0.0)
            self.assertAlmostEqual(motif.counts["T", 3], 25.0)
            self.assertAlmostEqual(motif.counts["T", 4], 20.0)
            self.assertAlmostEqual(motif.counts["T", 5], 0.0)
            self.assertAlmostEqual(motif.counts["T", 6], 24.0)
            self.assertAlmostEqual(motif.counts["T", 7], 23.0)
            self.assertAlmostEqual(motif.counts["C", 0], 13.0)
            self.assertAlmostEqual(motif.counts["C", 1], 1.0)
            self.assertAlmostEqual(motif.counts["C", 2], 0.0)
            self.assertAlmostEqual(motif.counts["C", 3], 0.0)
            self.assertAlmostEqual(motif.counts["C", 4], 5.0)
            self.assertAlmostEqual(motif.counts["C", 5], 0.0)
            self.assertAlmostEqual(motif.counts["C", 6], 0.0)
            self.assertAlmostEqual(motif.counts["C", 7], 0.0)
            stream.seek(0)
            self.assertEqual(
                motifs.write(record, "clusterbuster").split(),
                stream.read().split(),
            )
            stream.seek(0)
            self.assertEqual(
                motifs.write(record, "clusterbuster", precision=2).split("\n"),
                [
                    (
                        line
                        if (line.startswith(">") or line.startswith("#"))
                        else "\t".join([f"{x}.00" for x in line.split()])
                    )
                    for line in stream.read().split("\n")
                ],
            )


class TestXMS(unittest.TestCase):
    """Testing parsing xms output files."""

    def test_xms_parsing(self):
        """Test if Bio.motifs can parse and output xms PFM files."""
        with open(support.DATA / "motifs" / "abdb.xms") as stream:
            record = motifs.parse(stream, "xms")
        self.assertEqual(len(record), 1)
        motif = record[0]
        self.assertEqual(motif.name, "Abd-B")
        self.assertEqual(motif.length, 14)
        self.assertEqual(motif.alphabet, "GATC")
        self.assertAlmostEqual(motif.counts["G", 0], 0.333333333)
        self.assertAlmostEqual(motif.counts["G", 1], 0.379310345)
        self.assertAlmostEqual(motif.counts["G", 2], 0.264705882)
        self.assertAlmostEqual(motif.counts["G", 3], 0.194444444)
        self.assertAlmostEqual(motif.counts["G", 4], 0.102564103)
        self.assertAlmostEqual(motif.counts["G", 5], 0.177777778)
        self.assertAlmostEqual(motif.counts["G", 6], 0.000000000)
        self.assertAlmostEqual(motif.counts["G", 7], 0.022222222)
        self.assertAlmostEqual(motif.counts["G", 8], 0.697674419)
        self.assertAlmostEqual(motif.counts["G", 9], 0.571428571)
        self.assertAlmostEqual(motif.counts["G", 10], 0.150000000)
        self.assertAlmostEqual(motif.counts["G", 11], 0.305555556)
        self.assertAlmostEqual(motif.counts["G", 12], 0.258064516)
        self.assertAlmostEqual(motif.counts["G", 13], 0.259259259)
        self.assertAlmostEqual(motif.counts["A", 0], 0.333333333)
        self.assertAlmostEqual(motif.counts["A", 1], 0.103448276)
        self.assertAlmostEqual(motif.counts["A", 2], 0.264705882)
        self.assertAlmostEqual(motif.counts["A", 3], 0.000000000)
        self.assertAlmostEqual(motif.counts["A", 4], 0.102564103)
        self.assertAlmostEqual(motif.counts["A", 5], 0.244444444)
        self.assertAlmostEqual(motif.counts["A", 6], 0.800000000)
        self.assertAlmostEqual(motif.counts["A", 7], 0.133333333)
        self.assertAlmostEqual(motif.counts["A", 8], 0.046511628)
        self.assertAlmostEqual(motif.counts["A", 9], 0.238095238)
        self.assertAlmostEqual(motif.counts["A", 10], 0.025000000)
        self.assertAlmostEqual(motif.counts["A", 11], 0.222222222)
        self.assertAlmostEqual(motif.counts["A", 12], 0.354838710)
        self.assertAlmostEqual(motif.counts["A", 13], 0.185185185)
        self.assertAlmostEqual(motif.counts["T", 0], 0.125000000)
        self.assertAlmostEqual(motif.counts["T", 1], 0.103448276)
        self.assertAlmostEqual(motif.counts["T", 2], 0.205882353)
        self.assertAlmostEqual(motif.counts["T", 3], 0.777777778)
        self.assertAlmostEqual(motif.counts["T", 4], 0.743589744)
        self.assertAlmostEqual(motif.counts["T", 5], 0.533333333)
        self.assertAlmostEqual(motif.counts["T", 6], 0.155555556)
        self.assertAlmostEqual(motif.counts["T", 7], 0.688888889)
        self.assertAlmostEqual(motif.counts["T", 8], 0.209302326)
        self.assertAlmostEqual(motif.counts["T", 9], 0.095238095)
        self.assertAlmostEqual(motif.counts["T", 10], 0.025000000)
        self.assertAlmostEqual(motif.counts["T", 11], 0.194444444)
        self.assertAlmostEqual(motif.counts["T", 12], 0.129032258)
        self.assertAlmostEqual(motif.counts["T", 13], 0.222222222)
        self.assertAlmostEqual(motif.counts["C", 0], 0.208333333)
        self.assertAlmostEqual(motif.counts["C", 1], 0.413793103)
        self.assertAlmostEqual(motif.counts["C", 2], 0.264705882)
        self.assertAlmostEqual(motif.counts["C", 3], 0.027777778)
        self.assertAlmostEqual(motif.counts["C", 4], 0.051282051)
        self.assertAlmostEqual(motif.counts["C", 5], 0.044444444)
        self.assertAlmostEqual(motif.counts["C", 6], 0.044444444)
        self.assertAlmostEqual(motif.counts["C", 7], 0.155555556)
        self.assertAlmostEqual(motif.counts["C", 8], 0.046511628)
        self.assertAlmostEqual(motif.counts["C", 9], 0.095238095)
        self.assertAlmostEqual(motif.counts["C", 10], 0.800000000)
        self.assertAlmostEqual(motif.counts["C", 11], 0.277777778)
        self.assertAlmostEqual(motif.counts["C", 12], 0.258064516)
        self.assertAlmostEqual(motif.counts["C", 13], 0.333333333)
        self.assertEqual(motif.consensus, "GCGTTTATGGCGAC")
        self.assertEqual(motif.degenerate_consensus, "NSNTTTATGGCNNN")
        self.assertTrue(
            np.allclose(
                motif.relative_entropy,
                np.array(
                    [
                        0.09689283163718865,
                        0.26557323997556864,
                        0.007815379142180268,
                        1.1150033950025815,
                        0.78848108520697,
                        0.3768768552773923,
                        1.125231003810913,
                        0.7023990165752877,
                        0.7536432192801433,
                        0.3995487907017483,
                        1.0658162802208113,
                        0.022422587676774776,
                        0.07979555429087543,
                        0.03400971806422712,
                    ]
                ),
            )
        )
        self.assertEqual(motif[3::2].consensus, "TTTGGC")
        self.assertEqual(motif[3::2].degenerate_consensus, "TTTGNN")
        self.assertTrue(
            np.allclose(
                motif[3::2].relative_entropy,
                np.array(
                    [
                        1.1150033950025815,
                        0.3768768552773923,
                        0.7023990165752877,
                        0.3995487907017483,
                        0.022422587676774776,
                        0.03400971806422712,
                    ]
                ),
            )
        )

    def test_xms_entity_declaration(self):
        """Test that an XML entity declaration raises ValueError.

        Declared entities can expand to far more nodes than the file holds
        ("billion laughs"), and XMS files have no use for them.
        """
        with open(support.DATA / "motifs" / "abdb.xms") as stream:
            data = stream.read()
        self.assertIn("<name>Abd-B</name>", data)
        data = '<!DOCTYPE motif [<!ENTITY name "Abd-B">]>\n' + data.replace(
            "<name>Abd-B</name>", "<name>&name;</name>"
        )
        with self.assertRaisesRegex(
            ValueError, "XML entity declarations are not allowed .found entity 'name'"
        ):
            motifs.parse(StringIO(data), "xms")

    def test_xms_malformed(self):
        """Test that malformed XML raises ValueError, not ExpatError."""
        with self.assertRaisesRegex(
            ValueError, "Improper XMS XML input file: no element found: line 1"
        ):
            motifs.parse(StringIO("<motifset><motif><name>x</name>"), "xms")


class TestJASPAR(unittest.TestCase):
    """Testing parsing JASPAR files."""

    def test_pfm_parsing(self):
        """Test if Bio.motifs can parse JASPAR-style pfm files."""
        with open(support.DATA / "motifs" / "SRF.pfm") as stream:
            m = motifs.read(stream, "pfm")
        self.assertEqual(m.length, 12)

    def test_pfm_inconsistent_lengths(self):
        """Test that pfm rows of unequal length raise ValueError."""
        stream = StringIO("1 2 3\n1 2\n1 2 3\n1 2 3\n")
        with self.assertRaisesRegex(ValueError, "data has inconsistent lengths"):
            motifs.read(stream, "pfm")

    def test_pfm_four_columns_parsing(self):
        """Test if Bio.motifs.pfm can parse motifs in position frequency matrix format (4 columns)."""
        with open(support.DATA / "motifs" / "fourcolumns.pfm") as stream:
            record = motifs.parse(stream, "pfm-four-columns")
        expected = (
            (
                "",
                8,
                "GATC",
                "TTATCACT",
                "TTATCACT",
                [0.009615, 0.009615, 0.971154, 0.009615],
                14.1257,
            ),
            (
                "ENSG00000197372",
                20,
                "GATC",
                "TGAACCGGATTAAGAGGACA",
                "WNRWNMGGATTANGAGGACA",
                [0.117054, 0.341303, 0.409215, 0.132427],
                26.1784,
            ),
            (
                "M1734_0.90",
                11,
                "GATC",
                "TAAACTAAAAG",
                "TAAACTARNNN",
                [0.083333, 0.25, 0.583333, 0.083333],
                9.3372,
            ),
            (
                "AbdA_Cell_FBgn0000014",
                7,
                "GATC",
                "TTAATTA",
                "TTAATKA",
                [0.0, 1.0, 14.0, 3.0],
                10.5213,
            ),
            (
                "ATGACTCATC AP-1(bZIP)/ThioMac-PU.1-ChIP-Seq(GSE21512)/Homer    6.049537    -1.782996e+03   0   9805.3,5781.0,3085.1,2715.0,0.00e+00",
                10,
                "GATC",
                "ATGACTCATC",
                "NTGASTCAKN",
                [0.277, 0.419, 0.028, 0.275],
                12.1503,
            ),
            (
                "AHR_si",
                9,
                "GATC",
                "GTTGCGTGC",
                "NTNGCGTGN",
                [56.412538, 40.513432, 38.773635, 18.259113],
                10.0093,
            ),
            (
                "",
                8,
                "GATC",
                "ATGACTCA",
                "ATGACTCA",
                [0.098612, 0.772949, 0.03886, 0.089579],
                10.8983,
            ),
            (
                "",
                11,
                "GATC",
                "CCAAAAAACTT",
                "BCMAAMNRMTT",
                [28.0, 0.0, 30.0, 40.0],
                12.5185,
            ),
        )
        self.assertEqual(len(record), len(expected))
        for motif, (name, length, alpha, cons, dcons, col0, re_sum) in zip(
            record, expected
        ):
            self.assertEqual(motif.name, name)
            self.assertEqual(motif.length, length)
            self.assertEqual(motif.alphabet, alpha)
            self.assertEqual(motif.consensus, cons)
            self.assertEqual(motif.degenerate_consensus, dcons)
            for base, val in zip(alpha, col0):
                self.assertAlmostEqual(motif.counts[base, 0], val, places=5)
            self.assertAlmostEqual(
                float(motif.relative_entropy.sum()), re_sum, places=3
            )
        self.assertEqual(record[0][1:-2].consensus, "TATCA")

    def test_pfm_four_columns_malformed_input(self):
        """Bad pfm-four-columns input raises ValueError naming its line (#539)."""
        for text, message in (
            ("Gene\nPos A C G T\n1 0.1 0.2 0.3 0.4\n", "Missing name in line: 'Gene'"),
            ("Motif\n1 0.1 0.2 0.3 0.4\n", "Missing name in line: 'Motif'"),
            (
                "Transcription factor binding site\n1 2 3 4\n",
                "Malformed count in row: 'Transcription factor binding site'",
            ),
            ("1 0.1 0.2 0.3 x\n", "Malformed count in row: '1 0.1 0.2 0.3 x'"),
        ):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    motifs.parse(StringIO(text), "pfm-four-columns")

    def test_pfm_four_rows_parsing(self):
        """Test if Bio.motifs.pfm can parse motifs in position frequency matrix format (4 rows)."""
        with open(support.DATA / "motifs" / "fourrows.pfm") as stream:
            record = motifs.parse(stream, "pfm-four-rows")
        expected = (
            ("", 6, "GATC", "GAAAGC", "GAAAKY", [5.0, 0.0, 0.0, 1.0], 7.6725),
            (
                "",
                15,
                "GATC",
                "AGCGGGGGGGGGAGC",
                "MGCNNNNNNNNNMGC",
                [0.0, 0.5, 0.0, 0.5],
                8.4489,
            ),
            (
                "",
                15,
                "GATC",
                "TGTTCGAGGAATTTT",
                "NKWTCGAGGAATNNN",
                [270.0, 92.0, 290.0, 138.0],
                13.6207,
            ),
            ("", 6, "GATC", "TCTAGA", "TCTAGA", [2.0, 9.0, 80.0, 9.0], 9.614),
            ("", 6, "GATC", "TCTAGA", "TCTAGA", [0.02, 0.09, 0.8, 0.09], 9.614),
            (
                "abd-A",
                8,
                "GATC",
                "GTAATTAA",
                "NYAATTAA",
                [0.455992, 0.218452, 0.235949, 0.089608],
                6.9663,
            ),
            (
                "MA0001.1 AGL3",
                10,
                "GATC",
                "CCATAAATAG",
                "CCAWAWATAG",
                [1.0, 0.0, 2.0, 94.0],
                10.5882,
            ),
            (
                "MA0001.1 AGL3",
                10,
                "GATC",
                "CCATAAATAG",
                "CCAWAWATAG",
                [1.0, 0.0, 2.0, 94.0],
                10.5882,
            ),
            (
                "",
                9,
                "GATC",
                "CAACAAAAT",
                "CAWCAWAAT",
                [0.016, 0.116, 0.15, 0.718],
                8.5268,
            ),
        )
        self.assertEqual(len(record), len(expected))
        for motif, (name, length, alpha, cons, dcons, col0, re_sum) in zip(
            record, expected
        ):
            self.assertEqual(motif.name, name)
            self.assertEqual(motif.length, length)
            self.assertEqual(motif.alphabet, alpha)
            self.assertEqual(motif.consensus, cons)
            self.assertEqual(motif.degenerate_consensus, dcons)
            for base, val in zip(alpha, col0):
                self.assertAlmostEqual(motif.counts[base, 0], val, places=5)
            self.assertAlmostEqual(
                float(motif.relative_entropy.sum()), re_sum, places=3
            )
        self.assertEqual(record[0][1:-1].consensus, "AAAG")
        # The first matrix has six observations per column and uniform background.
        first = record[0]
        pwm, pssm = first.pwm, first.pssm
        for base, row in {
            "A": [0, 5, 6, 5, 1, 0],
            "C": [1, 1, 0, 0, 0, 4],
            "G": [5, 0, 0, 0, 3, 0],
            "T": [0, 0, 0, 1, 2, 2],
        }.items():
            self.assertEqual(first.counts[base], row)
            np.testing.assert_allclose(pwm[base], np.array(row) / 6)
            scores = [math.log2(4 * n / 6) if n else -math.inf for n in row]
            np.testing.assert_allclose(pssm[base], scores)

    def test_pfm_four_rows_lines_without_numbers(self):
        """Lines with no numbers are not counted as rows (issue #422)."""
        rows = "A 1 2\nC 3 4\nG 5 6\nT 7 8\n"
        for text in ("Gene FBgn0000210\n" + rows, "A   x\n" + rows, rows + "end\n"):
            record = motifs.parse(StringIO(text), "pfm-four-rows")
            self.assertEqual(len(record), 1, text)
            self.assertEqual(record[0].counts["T"], [7.0, 8.0])
        # Lines that are all skipped mean the file is in another format
        # (issue #543), but an empty file still gives no motifs.
        with self.assertRaisesRegex(ValueError, "first unrecognised line: 'A x'"):
            motifs.parse(StringIO("A x\nC x\nG x\nT x\n"), "pfm-four-rows")
        with open(support.DATA / "motifs" / "alignace.out") as handle:
            with self.assertRaisesRegex(ValueError, "No pfm-four-rows matrix found"):
                motifs.parse(handle, "pfm-four-rows")
        self.assertEqual(len(motifs.parse(StringIO("\n\n"), "pfm-four-rows")), 0)
        # A letter and a digit with no separator is a header, not a row.
        for header in ("T7 promoter", "A1 site", "G4 quadruplex", "C2H2-ZFs"):
            with self.subTest(header=header):
                record = motifs.parse(StringIO(header + "\n" + rows), "pfm-four-rows")
                self.assertEqual(len(record), 1)
                self.assertEqual(record[0].counts["T"], [7.0, 8.0])
        for text in ("A 1 2\nA 3 4\nC 1 2\nG 1 2\n", rows + "1 2\n"):
            with self.assertRaises(ValueError):
                motifs.parse(StringIO(text), "pfm-four-rows")

    def test_pfm_four_rows_short_motif_before_header(self):
        """A motif not complete at the next header raises ValueError."""
        rows = "A 1 1\nC 1 1\nG 1 1\nT 1 1\n"
        for text in (
            ">m1\n1 2\n3 4\n>m2\n5 6\n7 8\n",
            ">m1\nA 1 2\nC 3 4\n>m2\nG 5 6\nT 7 8\n",
            ">m1\nA 1 2\nC 3 4\n>m2\nA 5 6\nC 7 8\nG 1 1\nT 1 1\n",
            # A fifth row in m1 starts a motif that is open at the m2 header.
            ">m1\n" + rows + "T 9 9\n>m2\n" + rows + ">m3\n" + rows,
            # A header with no rows at all before the next one.
            ">m1\n>m2\n" + rows,
            ">m1\n" + rows + ">m2\n>m3\n" + rows,
            # A header with no name is a header too.
            ">m1\n1 2\n3 4\n>\n5 6\n7 8\n",
        ):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "Motif has only . of its 4"):
                    motifs.parse(StringIO(text), "pfm-four-rows")

    def test_pfm_four_rows_short_last_motif(self):
        """A motif not complete at the end of the file raises ValueError."""
        rows = "A 1 1\nC 1 1\nG 1 1\nT 1 1\n"
        for text, message in (
            (">m1\n" + rows + ">m2\nA 1 1\n", r"^Last motif has only 1 of its 4 rows$"),
            # A header with no rows was dropped, or gave an empty result.
            (">m1\n" + rows + ">m2\n", r"^Last motif has only 0 of its 4 rows$"),
            (">m1\n", r"^Last motif has only 0 of its 4 rows$"),
            (">m1\n" + rows + ">\n", r"^Last motif has only 0 of its 4 rows$"),
        ):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    motifs.parse(StringIO(text), "pfm-four-rows")

    def test_pfm_four_rows_malformed_count(self):
        """A malformed count raises ValueError naming its row (issue #422)."""
        rows = "C 3 4\nG 5 6\nT 7 8\n"
        for row in (
            "A 1 2e",
            "A 1 e 2",
            "A [ 1 2e ]",
            "A | 1 2e",
            "1 2e",
            "A 2e",
            "A 1 2e0oops",
            "A [ 1 2foo ]",
            "1 2e0oops",
            # A count after a word was silently dropped (issue #540).
            "A 1 2 x 3",
            "1 2 x 3",
            "A [1 2] x 3",
            # "[" and "|" separate counts too, so "[3" holds a count (#540).
            "A 1 2 [3]",
            "A [1 2] [3]",
            "A 1 2 |3|",
        ):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, "Malformed count in row"):
                    motifs.parse(StringIO(row + "\n" + rows), "pfm-four-rows")
        # Words after the counts were ignored before, and still are.
        for row in (
            "A 1 2",
            "A [ 1 2 ]",
            "A  [1 2]",
            "A | 1 2",
            "1 2",
            "A 1 2e0",
            "A 1 2 x",
            "A [1 2] x",
            "A 1 2# comment",
        ):
            with self.subTest(row=row):
                record = motifs.parse(StringIO(row + "\n" + rows), "pfm-four-rows")
                self.assertEqual(record[0].counts["A"], [1.0, 2.0])

    def test_pfm_four_rows_long_malformed_count(self):
        """Test that a long malformed count is rejected in linear time."""
        # A count pattern that could split one run of digits between two
        # quantifiers took time quadratic in its length before it failed:
        # about 6 minutes for this row. Time it in a child process so the
        # timeout fails the test on such a pattern.
        code = """\
from io import StringIO
from Bio import motifs
row = "1 " + "1" * 100_000 + "x"
rows = "".join(f"{letter} {row}\\n" for letter in "ACGT")
try:
    motifs.parse(StringIO(rows), "pfm-four-rows")
except ValueError as error:
    print(str(error)[:30])
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            timeout=60,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout, "Malformed count in row: 'A 1 1\n", result.stderr
        )

    def test_sites_parsing(self):
        """Test if Bio.motifs can parse JASPAR-style sites files."""
        with open(support.DATA / "motifs" / "Arnt.sites") as stream:
            m = motifs.read(stream, "sites")
        self.assertEqual(m.length, 6)
        self.assertEqual(m.alignment.sequences[0], "CACGTG")
        self.assertEqual(m.alignment.sequences[1], "CACGTG")
        self.assertEqual(m.alignment.sequences[2], "CACGTG")
        self.assertEqual(m.alignment.sequences[3], "CACGTG")
        self.assertEqual(m.alignment.sequences[4], "CACGTG")
        self.assertEqual(m.alignment.sequences[5], "CACGTG")
        self.assertEqual(m.alignment.sequences[6], "CACGTG")
        self.assertEqual(m.alignment.sequences[7], "CACGTG")
        self.assertEqual(m.alignment.sequences[8], "CACGTG")
        self.assertEqual(m.alignment.sequences[9], "CACGTG")
        self.assertEqual(m.alignment.sequences[10], "CACGTG")
        self.assertEqual(m.alignment.sequences[11], "CACGTG")
        self.assertEqual(m.alignment.sequences[12], "CACGTG")
        self.assertEqual(m.alignment.sequences[13], "CACGTG")
        self.assertEqual(m.alignment.sequences[14], "CACGTG")
        self.assertEqual(m.alignment.sequences[15], "AACGTG")
        self.assertEqual(m.alignment.sequences[16], "AACGTG")
        self.assertEqual(m.alignment.sequences[17], "AACGTG")
        self.assertEqual(m.alignment.sequences[18], "AACGTG")
        self.assertEqual(m.alignment.sequences[19], "CGCGTG")
        self.assertAlmostEqual(m.counts["A", 0], 4)
        self.assertAlmostEqual(m.counts["A", 1], 19)
        self.assertAlmostEqual(m.counts["A", 2], 0)
        self.assertAlmostEqual(m.counts["A", 3], 0)
        self.assertAlmostEqual(m.counts["A", 4], 0)
        self.assertAlmostEqual(m.counts["A", 5], 0)
        self.assertAlmostEqual(m.counts["C", 0], 16)
        self.assertAlmostEqual(m.counts["C", 1], 0)
        self.assertAlmostEqual(m.counts["C", 2], 20)
        self.assertAlmostEqual(m.counts["C", 3], 0)
        self.assertAlmostEqual(m.counts["C", 4], 0)
        self.assertAlmostEqual(m.counts["C", 5], 0)
        self.assertAlmostEqual(m.counts["G", 0], 0)
        self.assertAlmostEqual(m.counts["G", 1], 1)
        self.assertAlmostEqual(m.counts["G", 2], 0)
        self.assertAlmostEqual(m.counts["G", 3], 20)
        self.assertAlmostEqual(m.counts["G", 4], 0)
        self.assertAlmostEqual(m.counts["G", 5], 20)
        self.assertAlmostEqual(m.counts["T", 0], 0)
        self.assertAlmostEqual(m.counts["T", 1], 0)
        self.assertAlmostEqual(m.counts["T", 2], 0)
        self.assertAlmostEqual(m.counts["T", 3], 0)
        self.assertAlmostEqual(m.counts["T", 4], 20)
        self.assertAlmostEqual(m.counts["T", 5], 0)
        self.assertEqual(m.consensus, "CACGTG")
        self.assertEqual(m.degenerate_consensus, "CACGTG")
        self.assertTrue(
            np.allclose(
                m.relative_entropy,
                np.array([1.278071905112638, 1.7136030428840439, 2.0, 2.0, 2.0, 2.0]),
            )
        )
        self.assertEqual(m[::2].consensus, "CCT")

    def test_jaspar_parsing(self):
        """Test if Bio.motifs can parse JASPAR-style matrix files."""
        stream = StringIO(
            ">MA0004.1 Arnt\n"
            "A  [ 4 19  0  0  0  0 ]\n"
            "C  [16  0 20  0  0  0 ]\n"
            "G  [ 0  1  0 20  0 20 ]\n"
            "T  [ 0  0  0  0 20  0 ]\n"
            ">MA0001.1 AGL3\n"
            "0\t3\t79\t40\n"
            "94\t75\t4\t3\n"
            "1\t0\t3\t4\n"
            "2\t19\t11\t50\n"
        )
        record = motifs.parse(stream, "jaspar")
        self.assertEqual(len(record), 2)
        m = record[0]
        self.assertEqual(m.matrix_id, "MA0004.1")
        self.assertEqual(m.name, "Arnt")
        self.assertEqual(m.counts["A"], [4, 19, 0, 0, 0, 0])
        self.assertEqual(m.counts["C"], [16, 0, 20, 0, 0, 0])
        self.assertEqual(m.counts["G"], [0, 1, 0, 20, 0, 20])
        self.assertEqual(m.counts["T"], [0, 0, 0, 0, 20, 0])
        m = record[1]
        self.assertEqual(m.matrix_id, "MA0001.1")
        self.assertEqual(m.name, "AGL3")
        self.assertEqual(m.counts["A"], [0, 3, 79, 40])
        self.assertEqual(m.counts["C"], [94, 75, 4, 3])
        self.assertEqual(m.counts["G"], [1, 0, 3, 4])
        self.assertEqual(m.counts["T"], [2, 19, 11, 50])

    def test_jaspar_row_without_closing_bracket(self):
        """Test that a JASPAR matrix row missing its ']' raises ValueError."""
        # The row pattern used to backtrack cubically over a run of
        # whitespace inside an unclosed bracket before it failed. Time it in
        # a child process: this row takes the old pattern over an hour and
        # the new one a millisecond, so the timeout fails the test on the
        # old pattern.
        code = """\
from io import StringIO
from Bio import motifs
stream = StringIO(
    ">MA0004.1 Arnt\\n"
    "A  [ 4 19  0  0  0  0 ]\\n"
    "C  [" + " " * 20_000 + "16  0 20  0  0  0\\n"
    "G  [ 0  1  0 20  0 20 ]\\n"
    "T  [ 0  0  0  0 20  0 ]\\n"
)
try:
    motifs.parse(stream, "jaspar")
except ValueError as error:
    print(error)
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            timeout=60,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(
            result.stdout, "JASPAR matrix row for C has no closing ']'\n", result.stderr
        )

        # A short row gives the error message.
        stream = StringIO(
            ">MA0004.1 Arnt\n"
            "A  [ 4 19  0  0  0  0 ]\n"
            "C  [16  0 20  0  0  0\n"
            "G  [ 0  1  0 20  0 20 ]\n"
            "T  [ 0  0  0  0 20  0 ]\n"
        )
        with self.assertRaisesRegex(
            ValueError, r"^JASPAR matrix row for C has no closing '\]'$"
        ):
            motifs.parse(stream, "jaspar")

    def test_jaspar_bad_rows(self):
        """Test that repeated, missing or stray JASPAR rows raise ValueError."""
        motif = ">MA0001.1 AGL3\nA [1 2]\nC [3 4]\nG [5 6]\nT [7 8]\n"
        incomplete = ">MA0002.1 RUNX1\nA [1 2]\nC [3 4]\n"
        for text, message in [
            (
                ">MA0001.1 AGL3\nA [1 2]\nA [9 9]\nC [3 4]\nG [5 6]\n",
                r"^Second row for A in one motif: 'A \[9 9\]'$",
            ),
            (motif + incomplete, r"^Last motif has only 2 of its 4 rows$"),
            (incomplete + motif, r"^Motif has only 2 of its 4 rows$"),
            # A header with no rows was dropped, or gave an empty Record.
            (">MA0002.1 RUNX1\n" + motif, r"^Motif has only 0 of its 4 rows$"),
            (motif + ">MA0002.1 RUNX1\n", r"^Last motif has only 0 of its 4 rows$"),
            (">MA0002.1 RUNX1\n", r"^Last motif has only 0 of its 4 rows$"),
            (
                ">MA0001.1 AGL3\nfoo\n1 2\n3 4\n5 6\n",
                r"^Not a JASPAR header or matrix row: 'foo'$",
            ),
        ]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    motifs.parse(StringIO(text), "jaspar")


class TestMEME(unittest.TestCase):
    def test_meme_parser_1(self):
        """Parsing motifs/meme.INO_up800.classic.oops.xml file."""
        with open(
            support.DATA / "motifs" / "meme.INO_up800.classic.oops.xml"
        ) as stream:
            record = motifs.parse(stream, "meme")
        self.assertEqual(record.version, "5.0.1")
        self.assertEqual(record.alphabet, "ACGT")
        self.assertEqual(len(record.sequences), 7)
        self.assertEqual(len(record), 2)
        for motif, mid, name, length, cons, evalue in (
            (record[0], "motif_1", "GSKGCATGTGAAA", 13, "GCGGCATGTGAAA", 0.19),
            (record[1], "motif_2", "TTGACWCYTGCYCWG", 15, "TTGACACCTGCTCTG", 54.0),
        ):
            self.assertEqual(motif.id, mid)
            self.assertEqual(motif.name, name)
            self.assertEqual(record[name], motif)
            self.assertEqual(motif.length, length)
            self.assertEqual(motif.consensus, cons)
            self.assertEqual(motif.evalue, evalue)
            self.assertEqual(len(motif.alignment.sequences), 7)
        self.assertEqual(record[1][1::2].consensus, "TAACGTT")
        self.assertEqual(record[0].background, dict.fromkeys("ACGT", 0.25))
        self.assertEqual(record[0].degenerate_consensus, "GSKGCATGTGAAA")
        self.assertEqual(record[1].degenerate_consensus, "TTGACWCYTGCYCNG")
        sites = [
            (site.sequence_name, site.strand, site.start, str(site), site.pvalue)
            for site in record[0].alignment.sequences
        ]
        self.assertEqual(
            sites,
            [
                ("INO1", "+", 620, "GCGGCATGTGAAA", 1.21e-8),
                ("FAS1", "-", 94, "GCGGCATGTGAAG", 1.87e-8),
                ("ACC1", "-", 82, "GGGCCATGTGAAG", 6.62e-8),
                ("CHO2", "-", 353, "GCGGCATGAGAAA", 1.05e-7),
                ("CHO1", "-", 639, "GGTCCATGTGAAA", 1.69e-7),
                ("FAS2", "-", 566, "GTAGCATGTGAAA", 5.62e-7),
                ("OPI3", "+", 585, "AGTGCATGTGGAA", 1.08e-6),
            ],
        )

    def test_meme_parser_2(self):
        """Parsing motifs/meme.adh.classic.oops.xml file."""
        with open(support.DATA / "motifs" / "meme.adh.classic.oops.xml") as stream:
            record = motifs.parse(stream, "meme")
        self.assertEqual(record.version, "5.0.1")
        self.assertEqual(record.datafile, "common/adh.s")
        self.assertEqual(record.alphabet, "ACDEFGHIKLMNPQRSTVWY")
        self.assertEqual(record.sequences, [f"sequence_{i}" for i in range(33)])
        self.assertEqual(len(record), 2)
        m0, m1 = record[0], record[1]
        self.assertEqual(
            (m0.id, m0.name, m0.alt_id), ("motif_1", "GKVALVTGAASGJGKATAKAL", "MEME-1")
        )
        self.assertEqual(record["GKVALVTGAASGJGKATAKAL"], m0)
        self.assertEqual(m0.num_occurrences, 33)
        self.assertAlmostEqual(m0.evalue, 4.0e-129, places=130)
        self.assertEqual(m0.consensus, "GKVALVTGAASGIGKATAKAL")
        self.assertAlmostEqual(m0.alignment.sequences[0].pvalue, 8.78e-18, places=20)
        self.assertEqual(
            (m1.id, m1.name, m1.alt_id),
            ("motif_2", "VGNPGASAYSASKAAVRGLTESLALELAP", "MEME-2"),
        )
        self.assertEqual(m1.num_occurrences, 33)
        self.assertAlmostEqual(m1.evalue, 3.1e-130, places=131)
        self.assertEqual(m1.consensus, "MGLPGASAYSASKAAVRGLTESLALELAP")

    def test_meme_parser_3(self):
        """Parsing motifs/meme.farntrans5.classic.anr.xml file."""
        with open(
            support.DATA / "motifs" / "meme.farntrans5.classic.anr.xml"
        ) as stream:
            record = motifs.parse(stream, "meme")
        self.assertEqual(record.version, "5.0.1")
        self.assertEqual(record.alphabet, "ACDEFGHIKLMNPQRSTVWY")
        self.assertEqual(len(record.sequences), 5)
        self.assertEqual(len(record), 2)
        self.assertEqual(record[0].name, "GGFGGRPGKEVDLCYTYCALAALAJLGSLD")
        self.assertEqual(record[0].num_occurrences, 24)
        self.assertEqual(record[0].consensus, "GGFGGRPGKEVDLCYTFCALAALALLGSLD")
        self.assertAlmostEqual(record[0].evalue, 2.2e-94, places=95)
        self.assertEqual(record[1].name, "JNKEKLLEYILSCQ")
        self.assertEqual(record[1].num_occurrences, 21)
        self.assertEqual(record[1].consensus, "INKEKLIEYILSCQ")
        self.assertAlmostEqual(record[1].evalue, 6.1e-21, places=22)

    def test_meme_parser_brief(self):
        """Parse motifs/meme.brief.classic.zoops.xml, which has no sites.

        MEME leaves the sequence names and motif sites out of its XML when it
        is given more sequences than its -brief option allows (1000 by
        default); this file is from a run on 1542 sequences. Reading it
        raised ValueError (biopython/biopython#3532).
        """
        with open(support.DATA / "motifs" / "meme.brief.classic.zoops.xml") as stream:
            record = motifs.parse(stream, "meme")
        self.assertEqual(record.version, "5.3.3")
        self.assertEqual(record.datafile, "/test.fasta")
        self.assertEqual(
            record.command, "meme /test.fasta -dna -nmotifs 5 -minw 5 -maxw 20 "
        )
        self.assertEqual(record.alphabet, "ACGT")
        self.assertEqual(record.sequences, [])
        self.assertEqual(
            [
                (motif.id, motif.name, motif.alt_id, len(motif), motif.num_occurrences)
                for motif in record
            ],
            [
                ("motif_1", "GDCSDBGDCGRBSATGATSW", "MEME-1", 20, 822),
                ("motif_2", "TGGTAGWTGTRSYAGT", "MEME-2", 16, 10),
                ("motif_3", "AGGTCGTGTCCGTAAAGTGC", "MEME-3", 20, 5),
                ("motif_4", "GYCGMCGATGCCGGTG", "MEME-4", 16, 13),
                ("motif_5", "CATGTGACCTTCTGACTGGT", "MEME-5", 20, 4),
            ],
        )
        # The E-value of motif_1, 5.7e-446, is too small for a float.
        self.assertEqual(
            [motif.evalue for motif in record[1:]], [4.0e-3, 0.27, 1.1, 450.0]
        )
        for motif in record:
            self.assertEqual(motif.alphabet, "ACGT")
            self.assertIsNone(motif.alignment)
            self.assertIsNone(motif.counts)
        self.assertIs(record["TGGTAGWTGTRSYAGT"], record[1])

    def test_meme_entity_declaration(self):
        """Test that an XML entity declaration raises ValueError.

        Declared entities can expand to far more elements than the file holds
        ("billion laughs"), and MEME output has no use for them.
        """
        path = support.DATA / "motifs" / "meme.INO_up800.classic.oops.xml"
        with open(path) as stream:
            data = stream.read()
        self.assertEqual(data.count("]>"), 1)
        self.assertIn('primary_sequences="common/INO_up800.s"', data)
        data = data.replace("]>", '<!ENTITY file "common/INO_up800.s">\n]>')
        data = data.replace(
            'primary_sequences="common/INO_up800.s"', 'primary_sequences="&file;"'
        )
        with self.assertRaisesRegex(
            ValueError, "XML entity declarations are not allowed .found entity 'file'"
        ):
            motifs.parse(StringIO(data), "meme")

    def test_meme_truncated(self):
        """Test that truncated MEME XML raises ValueError."""
        path = support.DATA / "motifs" / "meme.INO_up800.classic.oops.xml"
        with open(path) as stream:
            data = stream.read()
        with self.assertRaisesRegex(
            ValueError, r"Improper MEME XML input file: .*line \d+, column \d+"
        ) as cm:
            motifs.parse(StringIO(data[: len(data) // 2]), "meme")
        self.assertIsInstance(cm.exception.__cause__, expat.ExpatError)

    def test_minimal_meme_parser(self):
        """Parsing motifs/minimal_test.meme file."""
        with open(support.DATA / "motifs" / "minimal_test.meme") as stream:
            record = motifs.parse(stream, "minimal")
        self.assertEqual(record.version, "4")
        self.assertEqual(record.alphabet, "ACGT")
        self.assertEqual(
            record.background, {"A": 0.303, "C": 0.183, "G": 0.209, "T": 0.306}
        )
        self.assertEqual(len(record), 3)
        expected = (
            ("KRP", 19, "TGTGATCGAGGTCACACTT", 4.1e-9, 17),
            ("IFXA", 18, "TACTGTATATATATCCAG", 3.2e-35, 14),
            ("IFXA_no_nsites_no_evalue", 18, "TACTGTATATATATCCAG", 0.0, 20),
        )
        for motif, (name, length, cons, evalue, nsites) in zip(record, expected):
            self.assertEqual(motif.name, name)
            self.assertEqual(motif.length, length)
            self.assertEqual(motif.consensus, cons)
            self.assertEqual(motif.evalue, evalue)
            self.assertEqual(motif.num_occurrences, nsites)

    def test_minimal_meme_no_background_parser(self):
        """Parsing motifs/minimal_test_no_background.meme file."""
        with open(
            support.DATA / "motifs" / "minimal_test_no_background.meme"
        ) as stream:
            record = motifs.parse(stream, "minimal")
        self.assertEqual(record.version, "4")
        self.assertEqual(record.alphabet, "ACGT")
        self.assertEqual(
            record.background, {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}
        )
        self.assertEqual(len(record), 3)
        self.assertEqual(
            [m.name for m in record], ["KRP", "IFXA", "IFXA_no_nsites_no_evalue"]
        )
        self.assertEqual(record[0].consensus, "TGTGATCGAGGTCACACTT")
        self.assertEqual(record[1].consensus, "TACTGTATATATATCCAG")

    def test_minimal_meme_ends_after_alphabet(self):
        """Parse a minimal MEME file that ends right after the ALPHABET line."""
        stream = StringIO("MEME version 4\n\nALPHABET= ACGT\n")
        record = motifs.parse(stream, "minimal")
        self.assertEqual(record.version, "4")
        self.assertEqual(record.alphabet, "ACGT")
        self.assertEqual(len(record), 0)
        self.assertEqual(
            record.background, {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25}
        )

    def test_meme_parser_rna(self):
        """Parsing motifs/minimal_test_rna.meme file."""
        with open(support.DATA / "motifs" / "minimal_test_rna.meme") as stream:
            record = motifs.parse(stream, "minimal")
        self.assertEqual(record.version, "4")
        self.assertEqual(record.alphabet, "ACGU")
        self.assertEqual(
            record.background, {"A": 0.303, "C": 0.183, "G": 0.209, "U": 0.306}
        )
        self.assertEqual(len(record), 3)
        self.assertEqual(
            [m.name for m in record],
            ["KRP_fake_RNA", "IFXA_fake_RNA", "IFXA_no_nsites_no_evalue_fake_RNA"],
        )
        self.assertEqual(record[0].consensus, "UGUGAUCGAGGUCACACUU")
        self.assertEqual(record[1].consensus, "UACUGUAUAUAUAUCCAG")


class TestMAST(unittest.TestCase):
    """MAST format tests."""

    def test_mast_parser_1(self):
        """Parse motifs/mast.crp0.de.oops.txt.xml file."""
        with open(support.DATA / "motifs" / "mast.crp0.de.oops.txt.xml") as stream:
            record = motifs.parse(stream, "MAST")
        self.assertEqual(record.version, "5.0.1")
        self.assertEqual(record.database, "common/crp0.s")
        self.assertEqual(record.alphabet, "DNA")
        self.assertEqual(len(record), 2)
        self.assertEqual(len(record.sequences), 18)
        self.assertEqual(record.sequences[0], "lac")
        self.assertEqual(record.sequences[1], "bglr1")
        self.assertEqual(record.sequences[2], "tdc")
        self.assertEqual(record.sequences[3], "deop2")
        self.assertEqual(record.sequences[4], "pbr322")
        self.assertEqual(record.sequences[5], "malk")
        self.assertEqual(record.sequences[6], "tnaa")
        self.assertEqual(record.sequences[7], "male")
        self.assertEqual(record.sequences[8], "ara")
        self.assertEqual(record.sequences[9], "cya")
        self.assertEqual(record.sequences[10], "ompa")
        self.assertEqual(record.sequences[11], "ilv")
        self.assertEqual(record.sequences[12], "gale")
        self.assertEqual(record.sequences[13], "malt")
        self.assertEqual(record.sequences[14], "crp")
        self.assertEqual(record.sequences[15], "ce1cg")
        self.assertEqual(record.sequences[16], "trn9cat")
        self.assertEqual(record.sequences[17], "uxu1")
        self.assertEqual(record.diagrams["lac"], "[+1]-2-[-2]-79")
        self.assertEqual(record.diagrams["bglr1"], "79-[+2]-14")
        self.assertEqual(record.diagrams["tdc"], "30-[+1]-39-[+2]-12")
        self.assertEqual(record.diagrams["deop2"], "19-[+1]-74")
        self.assertEqual(record.diagrams["pbr322"], "58-[-2]-35")
        self.assertEqual(record.diagrams["malk"], "32-[+2]-61")
        self.assertEqual(record.diagrams["tnaa"], "105")
        self.assertEqual(record.diagrams["male"], "105")
        self.assertEqual(record.diagrams["ara"], "105")
        self.assertEqual(record.diagrams["cya"], "105")
        self.assertEqual(record.diagrams["ompa"], "105")
        self.assertEqual(record.diagrams["ilv"], "105")
        self.assertEqual(record.diagrams["gale"], "105")
        self.assertEqual(record.diagrams["malt"], "105")
        self.assertEqual(record.diagrams["crp"], "105")
        self.assertEqual(record.diagrams["ce1cg"], "105")
        self.assertEqual(record.diagrams["trn9cat"], "105")
        self.assertEqual(record.diagrams["uxu1"], "105")
        motif = record[0]
        self.assertIs(record["1"], motif)
        self.assertEqual(motif.name, "1")
        self.assertEqual(motif.alphabet, "DNA")
        self.assertEqual(motif.length, 12)
        self.assertEqual(motif[1:-2].length, 9)
        motif = record[1]
        self.assertIs(record["2"], motif)
        self.assertEqual(motif.name, "2")
        self.assertEqual(motif.alphabet, "DNA")
        self.assertEqual(motif.length, 12)
        self.assertEqual(motif[1:40:3].length, 4)

    def test_mast_parser_2(self):
        """Parse motifs/mast.adh.de.oops.html.xml file."""
        with open(support.DATA / "motifs" / "mast.adh.de.oops.html.xml") as stream:
            record = motifs.parse(stream, "MAST")
        self.assertEqual(record.version, "5.0.1")
        self.assertEqual(record.database, "common/adh.s")
        self.assertEqual(record.alphabet, "Protein")
        self.assertEqual(len(record.sequences), 33)
        self.assertEqual(record.sequences[0], "ENTA_ECOLI")
        self.assertEqual(record.sequences[1], "DHII_HUMAN")
        self.assertEqual(record.sequences[2], "YINL_LISMO")
        self.assertEqual(record.sequences[3], "FIXR_BRAJA")
        self.assertEqual(record.sequences[4], "HDHA_ECOLI")
        self.assertEqual(record.sequences[5], "BUDC_KLETE")
        self.assertEqual(record.sequences[6], "AP27_MOUSE")
        self.assertEqual(record.sequences[7], "FVT1_HUMAN")
        self.assertEqual(record.sequences[8], "YRTP_BACSU")
        self.assertEqual(record.sequences[9], "DHMA_FLAS1")
        self.assertEqual(record.sequences[10], "HDE_CANTR")
        self.assertEqual(record.sequences[11], "3BHD_COMTE")
        self.assertEqual(record.sequences[12], "BDH_HUMAN")
        self.assertEqual(record.sequences[13], "2BHD_STREX")
        self.assertEqual(record.sequences[14], "BA72_EUBSP")
        self.assertEqual(record.sequences[15], "RIDH_KLEAE")
        self.assertEqual(record.sequences[16], "DHGB_BACME")
        self.assertEqual(record.sequences[17], "PCR_PEA")
        self.assertEqual(record.sequences[18], "RFBB_NEIGO")
        self.assertEqual(record.sequences[19], "BPHB_PSEPS")
        self.assertEqual(record.sequences[20], "DHB2_HUMAN")
        self.assertEqual(record.sequences[21], "NODG_RHIME")
        self.assertEqual(record.sequences[22], "MAS1_AGRRA")
        self.assertEqual(record.sequences[23], "DHCA_HUMAN")
        self.assertEqual(record.sequences[24], "DHES_HUMAN")
        self.assertEqual(record.sequences[25], "DHB3_HUMAN")
        self.assertEqual(record.sequences[26], "HMTR_LEIMA")
        self.assertEqual(record.sequences[27], "ADH_DROME")
        self.assertEqual(record.sequences[28], "YURA_MYXXA")
        self.assertEqual(record.sequences[29], "LIGD_PSEPA")
        self.assertEqual(record.sequences[30], "FABI_ECOLI")
        self.assertEqual(record.sequences[31], "GUTD_ECOLI")
        self.assertEqual(record.sequences[32], "CSGA_MYXXA")
        self.assertEqual(record.diagrams["ENTA_ECOLI"], "[1]-[2]-224")
        self.assertEqual(record.diagrams["DHII_HUMAN"], "29-[1]-[2]-239")
        self.assertEqual(record.diagrams["YINL_LISMO"], "[1]-[2]-224")
        self.assertEqual(record.diagrams["FIXR_BRAJA"], "43-[2]-149-[1]-62")
        self.assertEqual(record.diagrams["HDHA_ECOLI"], "6-[1]-[2]-144-[1]-69")
        self.assertEqual(record.diagrams["BUDC_KLETE"], "9-[2]-53-[1]-81-[1]-62")
        self.assertEqual(record.diagrams["AP27_MOUSE"], "2-[1]-[2]-138-[1]-68")
        self.assertEqual(record.diagrams["FVT1_HUMAN"], "39-[2]-150-[1]-119")
        self.assertEqual(record.diagrams["YRTP_BACSU"], "1-[1]-[2]-145-[1]-56")
        self.assertEqual(record.diagrams["DHMA_FLAS1"], "9-[1]-[2]-147-[1]-78")
        self.assertEqual(record.diagrams["HDE_CANTR"], "3-[1]-[2]-290-[1]-[2]-565")
        self.assertEqual(record.diagrams["3BHD_COMTE"], "1-[1]-[2]-50-[1]-166")
        self.assertEqual(record.diagrams["BDH_HUMAN"], "50-[1]-[2]-269")
        self.assertEqual(record.diagrams["2BHD_STREX"], "1-[1]-[2]-142-[1]-76")
        self.assertEqual(record.diagrams["BA72_EUBSP"], "1-[1]-[2]-125-[2]-10-[1]-65")
        self.assertEqual(record.diagrams["RIDH_KLEAE"], "9-[1]-[2]-216")
        self.assertEqual(record.diagrams["DHGB_BACME"], "2-[1]-[2]-149-[1]-75")
        self.assertEqual(record.diagrams["PCR_PEA"], "81-[1]-[2]-108-[1]-174")
        self.assertEqual(record.diagrams["RFBB_NEIGO"], "1-[1]-[2]-321")
        self.assertEqual(record.diagrams["BPHB_PSEPS"], "[1]-[2]-251")
        self.assertEqual(record.diagrams["DHB2_HUMAN"], "77-[1]-[2]-286")
        self.assertEqual(record.diagrams["NODG_RHIME"], "1-[1]-[2]-142-[1]-66")
        self.assertEqual(record.diagrams["MAS1_AGRRA"], "252-[2]-36-[1]-164")
        self.assertEqual(record.diagrams["DHCA_HUMAN"], "11-[2]-54-[1]-101-[1]-74")
        self.assertEqual(record.diagrams["DHES_HUMAN"], "9-[2]-108-[1]-186")
        self.assertEqual(record.diagrams["DHB3_HUMAN"], "55-[2]-146-[1]-85")
        self.assertEqual(record.diagrams["HMTR_LEIMA"], "24-[2]-172-[1]-67")
        self.assertEqual(record.diagrams["ADH_DROME"], "13-[2]-217-[1]-1")
        self.assertEqual(record.diagrams["YURA_MYXXA"], "94-[2]-69-[1]-71")
        self.assertEqual(record.diagrams["LIGD_PSEPA"], "1-[1]-[2]-280")
        self.assertEqual(record.diagrams["FABI_ECOLI"], "1-[1]-161-[1]-76")
        self.assertEqual(record.diagrams["GUTD_ECOLI"], "147-[2]-10-[1]-78")
        self.assertEqual(record.diagrams["CSGA_MYXXA"], "12-[1]-53-[2]-77")
        self.assertEqual(len(record), 2)
        motif = record[0]
        self.assertIs(record["1"], motif)
        self.assertEqual(motif.alphabet, "Protein")
        self.assertEqual(motif.length, 12)
        self.assertEqual(motif.name, "1")
        self.assertEqual(motif[1:-2].length, 9)
        motif = record[1]
        self.assertIs(record["2"], motif)
        self.assertEqual(motif.alphabet, "Protein")
        self.assertEqual(motif.length, 12)
        self.assertEqual(motif.name, "2")
        self.assertEqual(motif[-20:-2].length, 10)

    def test_mast_parser_3(self):
        """Parse motifs/mast.Klf1-200.cd.oops.xml.xml file."""
        with open(support.DATA / "motifs" / "mast.Klf1-200.cd.oops.xml.xml") as stream:
            record = motifs.parse(stream, "MAST")
        self.assertEqual(record.version, "5.0.1")
        self.assertEqual(record.database, "common/Klf1-200.fa")
        self.assertEqual(record.alphabet, "DNA")
        self.assertEqual(len(record.sequences), 113)
        self.assertEqual(record.sequences[0], "chr3:104843905-104844405")
        self.assertEqual(record.sequences[-1], "chr7:16507689-16508189")
        self.assertEqual(len(record.diagrams), 113)
        self.assertEqual(
            record.diagrams["chr3:104843905-104844405"], "115-[-1]-209-[-2]-126"
        )
        self.assertEqual(record.diagrams["chr7:16507689-16508189"], "231-[+2]-239")
        self.assertEqual(
            [(m.id, m.name, m.length) for m in record],
            [
                ("RGMWGGGTGTGGCYNSNKNN", "1", 20),
                ("TNVHHBCTBNYYBNHHYYYCTTVTCTCTGB", "2", 30),
            ],
        )

    def test_mast_unsupported_strand_handling(self):
        """Test that an unsupported strand_handling raises NotImplementedError."""
        with open(support.DATA / "motifs" / "mast.crp0.de.oops.txt.xml") as stream:
            data = stream.read()
        self.assertIn('strand_handling="combine"', data)
        data = data.replace('strand_handling="combine"', 'strand_handling="separate"')
        with self.assertRaisesRegex(
            NotImplementedError, "Strand handling option separate not parsable"
        ):
            motifs.parse(StringIO(data), "MAST")

    def test_mast_entity_declaration(self):
        """Test that an XML entity declaration raises ValueError.

        Declared entities can expand to far more elements than the file holds
        ("billion laughs"), and MAST output has no use for them.
        """
        with open(support.DATA / "motifs" / "mast.crp0.de.oops.txt.xml") as stream:
            data = stream.read()
        declaration, body = data.split("\n", 1)
        self.assertTrue(declaration.startswith("<?xml "))
        self.assertIn('source="common/crp0.s"', body)
        body = body.replace('source="common/crp0.s"', 'source="&db;"')
        data = f'{declaration}\n<!DOCTYPE mast [<!ENTITY db "common/crp0.s">]>\n{body}'
        with self.assertRaisesRegex(
            ValueError, "XML entity declarations are not allowed .found entity 'db'"
        ):
            motifs.parse(StringIO(data), "MAST")

    def test_mast_truncated(self):
        """Test that truncated MAST XML raises ValueError."""
        with open(support.DATA / "motifs" / "mast.crp0.de.oops.txt.xml") as stream:
            data = stream.read()
        with self.assertRaisesRegex(
            ValueError, r"Improper MAST XML input file: .*line \d+, column \d+"
        ) as cm:
            motifs.parse(StringIO(data[: len(data) // 2]), "MAST")
        self.assertIsInstance(cm.exception.__cause__, expat.ExpatError)


class TestTransfac(unittest.TestCase):
    """Transfac format tests."""

    def test_transfac_parser(self):
        """Parse motifs/transfac.dat file."""
        with open(support.DATA / "motifs" / "transfac.dat") as stream:
            record = motifs.parse(stream, "TRANSFAC")
        motif = record[0]
        self.assertEqual(motif["ID"], "motif1")
        self.assertEqual(len(motif.counts), 4)
        self.assertEqual(motif.counts.length, 12)
        self.assertEqual(motif.counts["A", 0], 1)
        self.assertEqual(motif.counts["A", 1], 2)
        self.assertEqual(motif.counts["A", 2], 3)
        self.assertEqual(motif.counts["A", 3], 0)
        self.assertEqual(motif.counts["A", 4], 5)
        self.assertEqual(motif.counts["A", 5], 0)
        self.assertEqual(motif.counts["A", 6], 0)
        self.assertEqual(motif.counts["A", 7], 0)
        self.assertEqual(motif.counts["A", 8], 0)
        self.assertEqual(motif.counts["A", 9], 0)
        self.assertEqual(motif.counts["A", 10], 0)
        self.assertEqual(motif.counts["A", 11], 1)
        self.assertEqual(motif.counts["C", 0], 2)
        self.assertEqual(motif.counts["C", 1], 1)
        self.assertEqual(motif.counts["C", 2], 0)
        self.assertEqual(motif.counts["C", 3], 5)
        self.assertEqual(motif.counts["C", 4], 0)
        self.assertEqual(motif.counts["C", 5], 0)
        self.assertEqual(motif.counts["C", 6], 1)
        self.assertEqual(motif.counts["C", 7], 0)
        self.assertEqual(motif.counts["C", 8], 0)
        self.assertEqual(motif.counts["C", 9], 1)
        self.assertEqual(motif.counts["C", 10], 2)
        self.assertEqual(motif.counts["C", 11], 0)
        self.assertEqual(motif.counts["G", 0], 2)
        self.assertEqual(motif.counts["G", 1], 2)
        self.assertEqual(motif.counts["G", 2], 1)
        self.assertEqual(motif.counts["G", 3], 0)
        self.assertEqual(motif.counts["G", 4], 0)
        self.assertEqual(motif.counts["G", 5], 4)
        self.assertEqual(motif.counts["G", 6], 4)
        self.assertEqual(motif.counts["G", 7], 0)
        self.assertEqual(motif.counts["G", 8], 5)
        self.assertEqual(motif.counts["G", 9], 2)
        self.assertEqual(motif.counts["G", 10], 0)
        self.assertEqual(motif.counts["G", 11], 3)
        self.assertEqual(motif.counts["T", 0], 0)
        self.assertEqual(motif.counts["T", 1], 0)
        self.assertEqual(motif.counts["T", 2], 1)
        self.assertEqual(motif.counts["T", 3], 0)
        self.assertEqual(motif.counts["T", 4], 0)
        self.assertEqual(motif.counts["T", 5], 1)
        self.assertEqual(motif.counts["T", 6], 0)
        self.assertEqual(motif.counts["T", 7], 5)
        self.assertEqual(motif.counts["T", 8], 0)
        self.assertEqual(motif.counts["T", 9], 2)
        self.assertEqual(motif.counts["T", 10], 3)
        self.assertEqual(motif.counts["T", 11], 1)
        self.assertEqual(motif.degenerate_consensus, "SRACAGGTGKYG")
        self.assertTrue(
            np.allclose(
                motif.relative_entropy,
                np.array(
                    [
                        0.4780719051126377,
                        0.4780719051126377,
                        0.6290494055453314,
                        2.0,
                        2.0,
                        1.278071905112638,
                        1.278071905112638,
                        2.0,
                        2.0,
                        0.4780719051126377,
                        1.0290494055453312,
                        0.6290494055453314,
                    ]
                ),
            )
        )
        self.assertEqual(motif[1:-2].degenerate_consensus, "RACAGGTGK")
        self.assertTrue(
            np.allclose(
                motif[1:-2].relative_entropy,
                np.array(
                    [
                        0.4780719051126377,
                        0.6290494055453314,
                        2.0,
                        2.0,
                        1.278071905112638,
                        1.278071905112638,
                        2.0,
                        2.0,
                        0.4780719051126377,
                    ]
                ),
            )
        )
        motif = record[1]
        self.assertEqual(motif["ID"], "motif2")
        self.assertEqual(len(motif.counts), 4)
        self.assertEqual(motif.counts.length, 10)
        self.assertEqual(motif.counts["A", 0], 2)
        self.assertEqual(motif.counts["A", 1], 1)
        self.assertEqual(motif.counts["A", 2], 0)
        self.assertEqual(motif.counts["A", 3], 3)
        self.assertEqual(motif.counts["A", 4], 0)
        self.assertEqual(motif.counts["A", 5], 5)
        self.assertEqual(motif.counts["A", 6], 0)
        self.assertEqual(motif.counts["A", 7], 0)
        self.assertEqual(motif.counts["A", 8], 0)
        self.assertEqual(motif.counts["A", 9], 0)
        self.assertEqual(motif.counts["C", 0], 1)
        self.assertEqual(motif.counts["C", 1], 2)
        self.assertEqual(motif.counts["C", 2], 5)
        self.assertEqual(motif.counts["C", 3], 0)
        self.assertEqual(motif.counts["C", 4], 0)
        self.assertEqual(motif.counts["C", 5], 0)
        self.assertEqual(motif.counts["C", 6], 1)
        self.assertEqual(motif.counts["C", 7], 0)
        self.assertEqual(motif.counts["C", 8], 0)
        self.assertEqual(motif.counts["C", 9], 2)
        self.assertEqual(motif.counts["G", 0], 2)
        self.assertEqual(motif.counts["G", 1], 2)
        self.assertEqual(motif.counts["G", 2], 0)
        self.assertEqual(motif.counts["G", 3], 1)
        self.assertEqual(motif.counts["G", 4], 4)
        self.assertEqual(motif.counts["G", 5], 0)
        self.assertEqual(motif.counts["G", 6], 4)
        self.assertEqual(motif.counts["G", 7], 5)
        self.assertEqual(motif.counts["G", 8], 0)
        self.assertEqual(motif.counts["G", 9], 0)
        self.assertEqual(motif.counts["T", 0], 0)
        self.assertEqual(motif.counts["T", 1], 0)
        self.assertEqual(motif.counts["T", 2], 0)
        self.assertEqual(motif.counts["T", 3], 1)
        self.assertEqual(motif.counts["T", 4], 1)
        self.assertEqual(motif.counts["T", 5], 0)
        self.assertEqual(motif.counts["T", 6], 0)
        self.assertEqual(motif.counts["T", 7], 0)
        self.assertEqual(motif.counts["T", 8], 5)
        self.assertEqual(motif.counts["T", 9], 3)
        self.assertEqual(motif.degenerate_consensus, "RSCAGAGGTY")
        self.assertTrue(
            np.allclose(
                motif.relative_entropy,
                np.array(
                    [
                        0.4780719051126377,
                        0.4780719051126377,
                        2.0,
                        0.6290494055453314,
                        1.278071905112638,
                        2.0,
                        1.278071905112638,
                        2.0,
                        2.0,
                        1.0290494055453312,
                    ]
                ),
            )
        )
        self.assertEqual(motif[::2].degenerate_consensus, "RCGGT")
        self.assertTrue(
            np.allclose(
                motif[::2].relative_entropy,
                np.array(
                    [0.4780719051126377, 2.0, 1.278071905112638, 1.278071905112638, 2.0]
                ),
            )
        )

    def test_permissive_transfac_parser(self):
        """Parse the TRANSFAC-like file motifs/MA0056.1.transfac."""
        # The test file MA0056.1.transfac was obtained from the JASPAR database
        # in a TRANSFAC-like format.
        # Khan, A. et al. JASPAR 2018: update of the open-access database of
        # transcription factor binding profiles and its web framework.
        # Nucleic Acids Res. 2018; 46:D260-D266,
        path = support.DATA / "motifs" / "MA0056.1.transfac"
        with open(path) as stream:
            self.assertRaises(ValueError, motifs.parse, stream, "TRANSFAC")
        with open(path) as stream:
            records = motifs.parse(stream, "TRANSFAC", strict=False)
        motif = records[0]
        self.assertEqual(sorted(motif.keys()), ["AC", "DE", "ID"])
        self.assertEqual(motif["AC"], "MA0056.1")
        self.assertEqual(motif["DE"], "MA0056.1 MZF1 ; From JASPAR 2018")
        self.assertEqual(motif["ID"], "MZF1")
        self.assertEqual(motif.counts.length, 6)
        self.assertEqual(len(motif.counts), 4)
        self.assertEqual(motif.counts["A", 0], 3.0)
        self.assertEqual(motif.counts["A", 1], 0.0)
        self.assertEqual(motif.counts["A", 2], 2.0)
        self.assertEqual(motif.counts["A", 3], 0.0)
        self.assertEqual(motif.counts["A", 4], 0.0)
        self.assertEqual(motif.counts["A", 5], 18.0)
        self.assertEqual(motif.counts["C", 0], 5.0)
        self.assertEqual(motif.counts["C", 1], 0.0)
        self.assertEqual(motif.counts["C", 2], 0.0)
        self.assertEqual(motif.counts["C", 3], 0.0)
        self.assertEqual(motif.counts["C", 4], 0.0)
        self.assertEqual(motif.counts["C", 5], 0.0)
        self.assertEqual(motif.counts["G", 0], 4.0)
        self.assertEqual(motif.counts["G", 1], 19.0)
        self.assertEqual(motif.counts["G", 2], 18.0)
        self.assertEqual(motif.counts["G", 3], 19.0)
        self.assertEqual(motif.counts["G", 4], 20.0)
        self.assertEqual(motif.counts["G", 5], 2.0)
        self.assertEqual(motif.counts["T", 0], 8.0)
        self.assertEqual(motif.counts["T", 1], 1.0)
        self.assertEqual(motif.counts["T", 2], 0.0)
        self.assertEqual(motif.counts["T", 3], 1.0)
        self.assertEqual(motif.counts["T", 4], 0.0)
        self.assertEqual(motif.counts["T", 5], 0.0)
        self.assertEqual(motif.consensus, "TGGGGA")
        self.assertEqual(motif.degenerate_consensus, "NGGGGA")
        self.assertTrue(
            np.allclose(
                motif.relative_entropy,
                np.array(
                    [
                        0.09629830394265171,
                        1.7136030428840439,
                        1.5310044064107189,
                        1.7136030428840439,
                        2.0,
                        1.5310044064107189,
                    ]
                ),
            )
        )
        self.assertEqual(motif[1:-3].degenerate_consensus, "GG")
        self.assertTrue(
            np.allclose(
                motif[1:-3].relative_entropy,
                np.array([1.7136030428840439, 1.5310044064107189]),
            )
        )

    def test_TFoutput(self):
        """Ensure that we can write proper TransFac output files."""
        m = motifs.create([Seq("ATATA")])
        with tempfile.TemporaryFile("w") as stream:
            stream.write(format(m, "transfac"))


class MotifTestPWM(unittest.TestCase):
    """PWM motif tests."""

    with open(support.DATA / "motifs" / "SRF.pfm") as stream:
        m = motifs.read(stream, "pfm")

    s = Seq("ACGTGTGCGTAGTGCGT")

    def test_getitem(self):
        counts = self.m.counts
        python_integers = range(13)
        numpy_integers = np.array(python_integers)
        integers = {"python": python_integers, "numpy": numpy_integers}
        for int_type in ("python", "numpy"):
            i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12 = integers[int_type]
            msg = f"using {int_type} integers as indices"
            # slice, slice
            d = counts[i1::i2, i2:i12:i3]
            self.assertIsInstance(d, dict, msg=msg)
            self.assertEqual(len(d), 2, msg=msg)
            self.assertEqual(len(d["C"]), 4, msg=msg)
            self.assertEqual(len(d["T"]), 4, msg=msg)
            self.assertAlmostEqual(d["C"][i0], 45.0, msg=msg)
            self.assertAlmostEqual(d["C"][i1], 1.0, msg=msg)
            self.assertAlmostEqual(d["C"][i2], 0.0, msg=msg)
            self.assertAlmostEqual(d["C"][i3], 1.0, msg=msg)
            self.assertAlmostEqual(d["T"][i0], 0.0, msg=msg)
            self.assertAlmostEqual(d["T"][i1], 42.0, msg=msg)
            self.assertAlmostEqual(d["T"][i2], 3.0, msg=msg)
            self.assertAlmostEqual(d["T"][i3], 0.0, msg=msg)
            # slice, int
            d = counts[i1::i2, i4]
            self.assertIsInstance(d, dict, msg=msg)
            self.assertEqual(len(d), 2, msg=msg)
            self.assertAlmostEqual(d["C"], 1.0, msg=msg)
            self.assertAlmostEqual(d["T"], 13.0, msg=msg)
            # int, slice
            t = counts[i2, i3:i12:i2]
            self.assertIsInstance(t, tuple, msg=msg)
            self.assertAlmostEqual(t[i0], 0.0, msg=msg)
            self.assertAlmostEqual(t[i1], 0.0, msg=msg)
            self.assertAlmostEqual(t[i2], 0.0, msg=msg)
            self.assertAlmostEqual(t[i3], 0.0, msg=msg)
            self.assertAlmostEqual(t[i4], 43.0, msg=msg)
            # int, int
            v = counts[i1, i5]
            self.assertAlmostEqual(v, 1.0, msg=msg)
            # tuple, slice
            d = counts[(i0, i3), i3:i12:i2]
            self.assertIsInstance(d, dict, msg=msg)
            self.assertEqual(len(d), 2, msg=msg)
            self.assertEqual(len(d["A"]), 5, msg=msg)
            self.assertEqual(len(d["T"]), 5, msg=msg)
            self.assertAlmostEqual(d["A"][i0], 1.0, msg=msg)
            self.assertAlmostEqual(d["A"][i1], 3.0, msg=msg)
            self.assertAlmostEqual(d["A"][i2], 1.0, msg=msg)
            self.assertAlmostEqual(d["A"][i3], 15.0, msg=msg)
            self.assertAlmostEqual(d["A"][i4], 2.0, msg=msg)
            self.assertAlmostEqual(d["T"][i0], 0.0, msg=msg)
            self.assertAlmostEqual(d["T"][i1], 42.0, msg=msg)
            self.assertAlmostEqual(d["T"][i2], 45.0, msg=msg)
            self.assertAlmostEqual(d["T"][i3], 30.0, msg=msg)
            self.assertAlmostEqual(d["T"][i4], 0.0, msg=msg)
            # tuple, int
            d = counts[(i0, i3), i5]
            self.assertIsInstance(d, dict, msg=msg)
            self.assertEqual(len(d), 2, msg=msg)
            self.assertAlmostEqual(d["A"], 3.0, msg=msg)
            self.assertAlmostEqual(d["T"], 42.0, msg=msg)
            # str, slice
            t = counts["C", i2:i12:i4]
            self.assertIsInstance(t, tuple, msg=msg)
            self.assertAlmostEqual(t[i0], 45.0, msg=msg)
            self.assertAlmostEqual(t[i1], 0.0, msg=msg)
            self.assertAlmostEqual(t[i2], 0.0, msg=msg)
            # str, int
            self.assertAlmostEqual(counts["T", i4], 13.0, msg=msg)

    def test_simple(self):
        """Test if Bio.motifs PWM scoring works."""
        counts = self.m.counts
        pwm = counts.normalize(pseudocounts=0.25)
        pssm = pwm.log_odds()
        result = pssm.calculate(self.s)
        self.assertEqual(6, len(result))
        # The fast C-code in Bio/motifs/_pwm.c stores all results as 32-bit
        # floats; the slower Python code in Bio/motifs/__init__.py uses 64-bit
        # doubles. The C-code and Python code results will therefore not be
        # exactly equal. Test the first 5 decimal places only to avoid either
        # the C-code or the Python code to inadvertently fail this test.
        self.assertAlmostEqual(result[0], -29.18363571, places=5)
        self.assertAlmostEqual(result[1], -38.3365097, places=5)
        self.assertAlmostEqual(result[2], -29.17756271, places=5)
        self.assertAlmostEqual(result[3], -38.04542542, places=5)
        self.assertAlmostEqual(result[4], -20.3014183, places=5)
        self.assertAlmostEqual(result[5], -25.18009186, places=5)

    def test_with_mixed_case(self):
        """Test if Bio.motifs PWM scoring works with mixed case."""
        counts = self.m.counts
        pwm = counts.normalize(pseudocounts=0.25)
        pssm = pwm.log_odds()
        result = pssm.calculate(Seq("AcGTgTGCGtaGTGCGT"))
        self.assertEqual(6, len(result))
        self.assertAlmostEqual(result[0], -29.18363571, places=5)
        self.assertAlmostEqual(result[1], -38.3365097, places=5)
        self.assertAlmostEqual(result[2], -29.17756271, places=5)
        self.assertAlmostEqual(result[3], -38.04542542, places=5)
        self.assertAlmostEqual(result[4], -20.3014183, places=5)
        self.assertAlmostEqual(result[5], -25.18009186, places=5)

    def test_with_bad_char(self):
        """Test if Bio.motifs PWM scoring works with unexpected letters like N."""
        counts = self.m.counts
        pwm = counts.normalize(pseudocounts=0.25)
        pssm = pwm.log_odds()
        result = pssm.calculate(Seq("ACGTGTGCGTAGTGCGTN"))
        self.assertEqual(7, len(result))
        self.assertAlmostEqual(result[0], -29.18363571, places=5)
        self.assertAlmostEqual(result[1], -38.3365097, places=5)
        self.assertAlmostEqual(result[2], -29.17756271, places=5)
        self.assertAlmostEqual(result[3], -38.04542542, places=5)
        self.assertAlmostEqual(result[4], -20.3014183, places=5)
        self.assertAlmostEqual(result[5], -25.18009186, places=5)
        self.assertTrue(math.isnan(result[6]), f"Expected nan, not {result[6]!r}")

    def test_calculate_pseudocounts(self):
        pseudocounts = motifs.jaspar.calculate_pseudocounts(self.m)
        self.assertAlmostEqual(pseudocounts["A"], 1.695582495781317, places=5)
        self.assertAlmostEqual(pseudocounts["C"], 1.695582495781317, places=5)
        self.assertAlmostEqual(pseudocounts["G"], 1.695582495781317, places=5)
        self.assertAlmostEqual(pseudocounts["T"], 1.695582495781317, places=5)


class TestDistPearson(unittest.TestCase):
    """Tests of dist_pearson, with the motif of the Tutorial's motifs chapter."""

    instances = [
        Seq(s) for s in ("TACAA", "TACGC", "TACAC", "TACCC", "AACCC", "AATGC", "AATGC")
    ]

    def make_pssm(self, pseudocounts=True):
        """Return the Tutorial motif's PSSM, with its pseudocounts by default."""
        motif = motifs.create(self.instances)
        if pseudocounts:
            motif.pseudocounts = {"A": 0.6, "C": 0.4, "G": 0.4, "T": 0.6}
        motif.background = {"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3}
        return motif.pssm

    def test_self(self):
        """A motif matches itself best with no offset."""
        # Not true of every motif: if its first and last columns are the same,
        # overlapping just those also scores a correlation of 1.
        pssm = self.make_pssm()
        self.assertEqual(pssm.dist_pearson(pssm), (0.0, 0))

    def test_tutorial_pair(self):
        """Compare the Tutorial motif with REB1, as the Tutorial does."""
        with open(support.DATA / "motifs" / "REB1.pfm") as stream:
            reb1 = motifs.read(stream, "pfm")
        reb1.pseudocounts = {"A": 0.6, "C": 0.4, "G": 0.4, "T": 0.6}
        reb1.background = {"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3}
        distance, offset = self.make_pssm().dist_pearson(reb1.pssm)
        self.assertAlmostEqual(distance, 0.239244, places=6)
        self.assertEqual(offset, -2)

    def test_zero_counts_without_pseudocounts(self):
        """Zero counts give -inf log-odds, which raise (biopython/biopython#555)."""
        pssm = self.make_pssm(pseudocounts=False)
        self.assertEqual(pssm["G", 0], -math.inf)
        # This raised UnboundLocalError, as every offset's correlation was nan.
        with self.assertRaisesRegex(ValueError, "pseudocounts"):
            pssm.dist_pearson(pssm)

    def test_zero_background(self):
        """A zero background frequency gives +inf log-odds, which raise."""
        motif = motifs.create(self.instances)
        motif.pseudocounts = 0.5
        motif.background = {"A": 0.5, "C": 0.0, "G": 0.0, "T": 0.5}
        pssm = motif.pssm
        self.assertEqual(pssm["C", 0], math.inf)
        with self.assertRaisesRegex(ValueError, "background frequency is zero"):
            pssm.dist_pearson(pssm)

    def test_one_non_finite_value(self):
        """One infinite or NaN value in either matrix raises (biopython/biopython#555)."""
        # These gave a wrong distance and offset, skipping each offset that
        # overlapped the bad value, such as (1.13, 4) for a matrix against
        # itself.
        good = self.make_pssm()
        for value in (-math.inf, math.inf, math.nan):
            bad = self.make_pssm()
            bad["G"][1] = value
            for first, second in ((bad, bad), (bad, good), (good, bad)):
                with self.subTest(
                    value=value, first=first is bad, second=second is bad
                ):
                    with self.assertRaisesRegex(ValueError, "pseudocounts"):
                        first.dist_pearson(second)


class TestScoreDistribution(unittest.TestCase):
    """Tests of the score distribution that pssm.distribution approximates."""

    # Uniform, so that normalising it in pssm.distribution changes nothing.
    background = dict.fromkeys("ACGT", 0.25)

    def setUp(self):
        # Most tests here compare bins for a background other than the
        # PSSM's own, which warns.
        catcher = warnings.catch_warnings()
        catcher.__enter__()
        self.addCleanup(catcher.__exit__, None, None, None)
        warnings.filterwarnings("ignore", "The background is not", BiopythonWarning)

    def make_pssm(self):
        with open(support.DATA / "motifs" / "REB1.pfm") as stream:
            motif = motifs.read(stream, "pfm")
        motif.pseudocounts = 0.5
        return motif.pssm

    def make_hand_made_pssm(self):
        """Return a matrix whose columns' scores each have one sign."""
        values = {
            "A": [5.0, -10.0],
            "C": [10.0, -9.0],
            "G": [6.0, -9.5],
            "T": [7.0, -9.2],
        }
        return PositionSpecificScoringMatrix("ACGT", values)

    def columns(self, pssm, background=None):
        """Yield each column's scores, motif and background probabilities."""
        if background is None:
            background = self.background
        for position in range(pssm.length):
            scores = pssm[:, position]
            mo_probs = {k: 2**v * background[k] for k, v in scores.items()}
            yield scores, mo_probs, background

    def start(self, distribution):
        """Return the density before the first column: all of it at score 0."""
        density = [0.0] * distribution.n_points
        density[-distribution._index_diff(distribution.min_score)] = 1.0
        return density

    def per_bin_loop(self, distribution, columns):
        """Return the densities as computed one bin at a time in Python."""
        n = distribution.n_points
        mo_density = self.start(distribution)
        bg_density = self.start(distribution)
        for scores, mo_probs, bg_probs in columns:
            mo_new = [0.0] * n
            bg_new = [0.0] * n
            for letter, score in scores.items():
                d = distribution._index_diff(score)
                for i in range(n):
                    j = max(0, min(n - 1, i + d))
                    mo_new[j] += mo_density[i] * mo_probs[letter]
                    bg_new[j] += bg_density[i] * bg_probs[letter]
            mo_density, bg_density = mo_new, bg_new
        return mo_density, bg_density

    def count_python_calls(self, function, *args, **kwargs):
        """Return what function returns, and its Python calls in thresholds.py.

        Only calls of functions in Bio/motifs/thresholds.py are counted: how
        many Python calls numpy makes inside differs between CPython and
        PyPy, where more of numpy is written in Python.
        """
        filename = sys.modules[ScoreDistribution.__module__].__file__
        calls = 0

        def profile(frame, event, arg):
            nonlocal calls
            if event == "call" and frame.f_code.co_filename == filename:
                calls += 1

        previous = sys.getprofile()
        sys.setprofile(profile)
        try:
            result = function(*args, **kwargs)
        finally:
            sys.setprofile(previous)
        return result, calls

    def test_python_calls_do_not_grow_with_bins(self):
        """The work for each score bin is done by numpy, not in Python.

        Each column used to make two Python calls per bin and letter, with
        1000 bins per column at the default precision, so the time grew with
        the square of the motif length read from the file: 90 seconds for a
        160-column motif.
        """
        pssm = self.make_pssm()
        distribution, calls = self.count_python_calls(
            pssm.distribution, background=self.background
        )
        self.assertLess(calls, distribution.n_points)
        _, calls = self.count_python_calls(
            distribution.modify, *next(self.columns(pssm))
        )
        self.assertLess(calls, distribution.n_points)

    def assert_same_as_per_bin_loop(self, pssm, precision, background, direct=False):
        """Assert that distribution() and modify() give the per-bin loop's.

        The densities must hold the same values, to the last bit, and values
        of the same types, as the threshold methods sum them in their types.
        With direct, the background goes to ScoreDistribution as it is, not
        normalised by pssm.distribution.
        """
        if direct:
            distribution = ScoreDistribution(
                precision=precision, pssm=pssm, background=background
            )
        else:
            distribution = pssm.distribution(background, precision)
        columns = list(self.columns(pssm, background))
        expected = self.per_bin_loop(distribution, columns)
        results = [(distribution.mo_density, distribution.bg_density)]
        # modify() adds one column at a time; replay the matrix through it.
        distribution.mo_density = self.start(distribution)
        distribution.bg_density = self.start(distribution)
        for column in columns:
            distribution.modify(*column)
        results.append((distribution.mo_density, distribution.bg_density))
        for densities in results:
            self.assertEqual(densities, expected)
            for density, expected_density in zip(densities, expected):
                self.assertEqual(
                    [type(value) for value in density],
                    [type(value) for value in expected_density],
                )

    def test_same_as_per_bin_loop(self):
        """The densities are those of the per-bin loop, to the last bit.

        In REB1, rounding moves some probability past both ends of the bins,
        where it piles up in the end bin. In the hand-made matrix, its first
        column moves every bin past the top end.
        """
        for pssm, precision in (
            (self.make_pssm(), 10**3),
            (self.make_hand_made_pssm(), 10),
        ):
            self.assert_same_as_per_bin_loop(pssm, precision, self.background)

    def test_float32_background(self):
        """A float32 background gives the per-bin loop's thresholds.

        With NumPy 2, that loop summed float32 probabilities in float32, and
        the threshold methods then summed its float32 densities in float32
        as well. Here 0.7 + 0.1 is 0.8 in float32 but just under it in
        float64, so summing in float64 made threshold_fpr(0.8) pass the
        score of 1 and give -1 instead of 1. NumPy 1 promotes a float32 and
        a Python float to float64, so there the loop gave -1 too.
        """
        pssm = PositionSpecificScoringMatrix(
            "ACGT", {"A": [1.0], "C": [1.0], "G": [-1.0], "T": [-1.0]}
        )
        background = dict(zip("ACGT", np.array([0.7, 0.1, 0.1, 0.1], np.float32)))
        distribution = pssm.distribution(background)
        # The threshold from the per-bin loop's densities, for the background
        # normalised as pssm.distribution normalises it
        total = sum(background.values())
        normalised = {letter: value / total for letter, value in background.items()}
        reference = pssm.distribution(background)
        reference.bg_density = self.per_bin_loop(
            reference, self.columns(pssm, normalised)
        )[1]
        self.assertEqual(distribution.threshold_fpr(0.8), reference.threshold_fpr(0.8))
        # The hand-made matrix's last column leaves its top bins unreached, and
        # the per-bin loop left them as Python floats among float32 values.
        background = dict.fromkeys("ACGT", np.float32(0.25))
        for pssm, precision in (
            (self.make_pssm(), 10**2),
            (self.make_hand_made_pssm(), 10),
        ):
            self.assert_same_as_per_bin_loop(pssm, precision, background)

    def test_mixed_background_types(self):
        """A background mixing value types gives the per-bin loop's results.

        That loop multiplied and summed each letter's value in the type
        that Python and numpy give it, so each bin has its own type, and
        bins that no letter reaches stay Python floats. Promoting a whole
        column to the values' combined type rounded differently: with A
        and C in float32 and G and T in float64, 0.7 + 0.1 for A and C is
        0.8 in float32 but just under it in float64, so threshold_fpr(0.8)
        passed the score of 1 and gave -1.
        """
        pssm = PositionSpecificScoringMatrix(
            "ACGT", {"A": [1.0], "C": [1.0], "G": [-1.0], "T": [-1.0]}
        )
        background = {
            "A": np.float32(0.7),
            "C": np.float32(0.1),
            "G": np.float64(0.1),
            "T": np.float64(0.1),
        }
        distribution = ScoreDistribution(pssm=pssm, background=background)
        columns = self.columns(pssm, background)
        distribution.bg_density = self.per_bin_loop(distribution, columns)[1]
        expected = distribution.threshold_fpr(0.8)
        distribution = ScoreDistribution(pssm=pssm, background=background)
        self.assertEqual(distribution.threshold_fpr(0.8), expected)
        self.assert_same_as_per_bin_loop(pssm, 1000, background, direct=True)
        for values in (
            (0.3, np.float32(0.2), np.float64(0.2), np.float32(0.3)),
            (np.float64(0.3), 0.2, np.float32(0.2), 0.3),
        ):
            background = dict(zip("ACGT", values))
            for pssm, precision in (
                (self.make_pssm(), 10**2),
                (self.make_hand_made_pssm(), 10),
            ):
                self.assert_same_as_per_bin_loop(
                    pssm, precision, background, direct=True
                )

    def test_underflow_under_errstate_raise(self):
        """A product too small for a float is zero, as in the per-bin loop.

        That loop multiplied Python floats, which round such a product to
        zero whatever numpy.seterr says. With numpy set to raise on
        underflow, the numpy work raised FloatingPointError instead.
        """
        pssm = PositionSpecificScoringMatrix(
            "ACGT",
            {"A": [1.0, 1.0], "C": [-1.0, -1.0], "G": [0.0, 0.0], "T": [0.5, 0.5]},
        )
        # Two A's in a row have a probability of 1e-400, which underflows.
        background = {"A": 1e-200, "C": 0.3, "G": 0.3, "T": 0.4}
        with np.errstate(under="raise"):
            self.assert_same_as_per_bin_loop(pssm, 10, background)
            distribution = pssm.distribution(background, 10)
            # The threshold that the per-bin loop gave
            self.assertEqual(distribution.threshold_fpr(0.1), 0.9473684210526314)

    def test_underflow_of_numpy_scalars_raises(self):
        """With numpy set to raise on underflow, numpy scalars raise.

        The per-bin loop multiplied numpy scalars, which follow
        numpy.seterr, so a NumPy scalar background whose products underflow
        raised FloatingPointError there; the caller's setting must not be
        overridden. The float64 products underflow with any NumPy. NumPy 1
        multiplies a float32 and a Python float in float64, where the
        float32 background's products do not underflow, so the per-bin
        loop decides what to expect.
        """
        pssm = PositionSpecificScoringMatrix(
            "ACGT",
            {"A": [1.0, 1.0], "C": [-1.0, -1.0], "G": [0.0, 0.0], "T": [0.5, 0.5]},
        )
        for value_type, tiny in ((np.float64, 1e-200), (np.float32, 1e-30)):
            background = {"A": tiny, "C": 0.3, "G": 0.3, "T": 0.4}
            background = {k: value_type(v) for k, v in background.items()}
            distribution = ScoreDistribution(
                precision=10, pssm=pssm, background=background
            )
            columns = list(self.columns(pssm, background))
            with self.subTest(value_type=value_type), np.errstate(under="raise"):
                try:
                    self.per_bin_loop(distribution, columns)
                except FloatingPointError:
                    with self.assertRaises(FloatingPointError):
                        pssm.distribution(background, 10)
                    with self.assertRaises(FloatingPointError):
                        ScoreDistribution(
                            precision=10, pssm=pssm, background=background
                        )
                else:
                    self.assertIs(value_type, np.float32)
                    self.assert_same_as_per_bin_loop(pssm, 10, background, direct=True)

    def test_threshold_rates_out_of_range(self):
        """Rates of 1 stay in the score range; rates outside [0, 1] raise.

        Here the densities add up to 0.9999999999999999, so the loops ran
        past the end bin: threshold_fnr(1.0) raised IndexError and
        threshold_fpr(1.0) wrapped round to below min_score.
        """
        motif = motifs.create([Seq("ACGT"), Seq("ACGA"), Seq("TCGT")])
        motif.pseudocounts = 0.5
        motif.background = {"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3}
        distribution = motif.pssm.distribution(motif.background, precision=1000)
        lowest = distribution.min_score
        highest = lowest + (distribution.n_points - 1) * distribution.step
        self.assertEqual(distribution.threshold_fpr(1.0), lowest)
        self.assertEqual(distribution.threshold_fnr(1.0), highest)
        self.assertEqual(distribution.threshold_balanced(1e-20), lowest)
        for rate in (-0.1, 1.5, 2.5, math.nan):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    distribution.threshold_fpr(rate)
                with self.assertRaises(ValueError):
                    distribution.threshold_fnr(rate)
        for rate_proportion in (0, -1, math.nan, math.inf):
            with self.subTest(rate_proportion=rate_proportion):
                with self.assertRaises(ValueError):
                    distribution.threshold_balanced(rate_proportion)

    def test_threshold_patser_negative_expected_score(self):
        """threshold_patser gives min_score when the expected score is negative.

        With a background other than the PSSM's own, ic can be below 0, so
        2**-ic is above 1; this raised "fpr must be between 0 and 1" (#538).
        """
        motif = motifs.create([Seq("AAAA"), Seq("AAAA"), Seq("AAAT")])
        motif.pseudocounts = 0.5
        background = {"A": 0.1, "C": 0.3, "G": 0.3, "T": 0.3}
        distribution = motif.pssm.distribution(background, precision=100)
        self.assertLess(distribution.ic, 0)
        self.assertEqual(distribution.threshold_patser(), distribution.min_score)
        # Rounding made the density add up to 1 above the lowest bin, so
        # threshold_fpr(1) stopped there, at -0.323 instead of -1.322.
        pwm = PositionWeightMatrix("ACGT", {"A": [1], "C": [2], "G": [3], "T": [4]})
        background = {"A": 1e-17, "C": 1, "G": 1e-17, "T": 1e-17}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonWarning)
            distribution = pwm.log_odds().distribution(background, precision=100)
        self.assertLess(distribution.ic, 0)
        self.assertEqual(distribution.threshold_patser(), distribution.min_score)

    def test_mismatched_background_warns(self):
        """A background other than the PSSM's own gives a warning.

        The motif density is built as 2**score * background, which adds up
        to 1 only with the background the PSSM was built with; with a
        uniform one it added up to 1.068 here, and the FNR thresholds were
        silently wrong.
        """
        motif = motifs.create([Seq("TACAA"), Seq("TACGC"), Seq("AATGC")])
        motif.pseudocounts = 0.5
        motif.background = {"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3}
        pssm = motif.pssm
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            distribution = pssm.distribution(motif.background)
        self.assertAlmostEqual(sum(distribution.mo_density), 1)
        for background in (
            {"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25},
            {"A": 0.1, "C": 0.4, "G": 0.4, "T": 0.1},
        ):
            with self.subTest(background=background):
                with self.assertWarnsRegex(BiopythonWarning, "background"):
                    pssm.distribution(background)
        # Without a stored background, the column totals give it away.
        unknown = PositionSpecificScoringMatrix("ACGT", pssm)
        with self.assertWarnsRegex(BiopythonWarning, "background"):
            unknown.distribution()

    def test_mismatched_background_warning_location(self):
        """The background warning names the caller's line, not thresholds.py.

        It named Bio/motifs/thresholds.py, so the default filter showed it
        only once per process, whichever call had the wrong background.
        """
        motif = motifs.create([Seq("ACGT"), Seq("ACGA"), Seq("TCGT")])
        motif.pseudocounts = 0.5
        pssm = motif.pssm
        background = {"A": 0.4, "C": 0.1, "G": 0.1, "T": 0.4}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pssm.distribution(background, precision=100)
            ScoreDistribution(pssm=pssm, background=background, precision=100)
        self.assertEqual(len(caught), 2)
        for warning in caught:
            self.assertEqual(warning.filename, __file__)

    def test_stored_background(self):
        """The PSSM keeps its background, as the default and to check against.

        log_odds dropped the background, so distribution() defaulted to a
        uniform one, and a wrong background whose column totals of
        2**score * background still came to 1 gave wrong FNR thresholds
        with no warning (#535).
        """
        motif = motifs.create([Seq(letter) for letter in "ACCGGGTTTT"])
        pssm = motif.pssm  # built with a uniform background
        # 2**score * background adds up to 0.14 + 0.04 + 0.42 + 0.40 = 1.
        background = {"A": 0.35, "C": 0.05, "G": 0.35, "T": 0.25}
        with self.assertWarnsRegex(BiopythonWarning, "background"):
            pssm.distribution(background, precision=100)
        motif.background = background
        pssm = motif.pssm
        self.assertEqual(pssm.background, background)
        rc = pssm.reverse_complement()
        self.assertEqual(rc.background, {"A": 0.25, "C": 0.35, "G": 0.05, "T": 0.35})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            distribution = pssm.distribution(precision=100)
            expected = pssm.distribution(background, precision=100)
            rc.distribution(precision=100)
        self.assertEqual(distribution.mo_density, expected.mo_density)
        self.assertEqual(distribution.bg_density, expected.bg_density)

    def test_sliced_pssm_keeps_background(self):
        """A slice of a PSSM that is itself a PSSM keeps the background.

        With a list alphabet, a full-alphabet slice is a PSSM; it had no
        background, so its distribution used a uniform one, and the motif
        density added up to 1.686 here.
        """
        background = {"A": 0.1, "C": 0.4, "G": 0.4, "T": 0.1}
        counts = {"A": [1, 2], "C": [2, 1], "G": [3, 1], "T": [4, 6]}
        pwm = PositionWeightMatrix(list("ACGT"), counts)
        sliced = pwm.log_odds(background)[:, 1:]
        self.assertIsInstance(sliced, PositionSpecificScoringMatrix)
        self.assertEqual(sliced.background, background)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            distribution = sliced.distribution(precision=100)
        self.assertAlmostEqual(sum(distribution.mo_density), 1)

    def test_motif_background_changed_in_place(self):
        """ScoreDistribution(motif=...) uses the background the PSSM was built with.

        It reread motif.background, which an in-place change leaves
        unnormalised, while the PSSM normalises it; the densities then
        added up to more than 1, with a mismatch warning.
        """
        motif = motifs.create([Seq("ACGT"), Seq("ACGA"), Seq("TCGT")])
        motif.pseudocounts = 0.5
        motif.background["A"] = 0.4
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            distribution = ScoreDistribution(motif=motif, precision=100)
            expected = motif.pssm.distribution(precision=100)
        self.assertEqual(distribution.mo_density, expected.mo_density)
        self.assertEqual(distribution.bg_density, expected.bg_density)
        self.assertAlmostEqual(sum(distribution.bg_density), 1)

    def test_infinite_score_raises(self):
        """An infinite log-odds score raises a ValueError naming the cause.

        This failed with "cannot convert float NaN to integer", as the bins
        span pssm.max - pssm.min, which is infinite (#421).
        """
        motif = motifs.create([Seq("ACGT"), Seq("ACGA")])
        # A zero count without pseudocounts gives -inf.
        self.assertEqual(motif.pssm.min, -math.inf)
        with self.assertRaisesRegex(ValueError, "pseudocounts"):
            motif.pssm.distribution()
        # A zero background frequency gives +inf.
        motif.pseudocounts = 0.5
        motif.background = {"A": 0.5, "C": 0.5, "G": 0.0, "T": 0.0}
        self.assertEqual(motif.pssm.max, math.inf)
        with self.assertRaisesRegex(ValueError, "background frequency is zero"):
            motif.pssm.distribution()

    def test_infinite_score_raises_direct(self):
        """ScoreDistribution(pssm=...) itself rejects an infinite score.

        Built directly, without pssm.distribution, this failed with "cannot
        convert float NaN to integer" (#536).
        """
        motif = motifs.create([Seq("ACGT"), Seq("ACGA")])
        with self.assertRaisesRegex(ValueError, "pseudocounts"):
            ScoreDistribution(pssm=motif.pssm, background=self.background)
        motif.pseudocounts = 0.5
        motif.background = {"A": 0.5, "C": 0.5, "G": 0.0, "T": 0.0}
        with self.assertRaisesRegex(ValueError, "background frequency is zero"):
            ScoreDistribution(pssm=motif.pssm, background=motif.background)

    def test_default_arguments(self):
        """ScoreDistribution(motif=...) and (pssm=...) match pssm.distribution.

        motif= called methods of the old Bio.Motif API, so it raised
        AttributeError, and pssm= without a background raised TypeError, as
        only pssm.distribution filled in the uniform default (#537).
        """
        motif = motifs.create([Seq("ACGT"), Seq("ACGA"), Seq("TCGT")])
        motif.pseudocounts = 0.5
        motif.background = {"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3}
        pssm = motif.pssm
        for distribution, expected in (
            (ScoreDistribution(motif=motif), pssm.distribution(motif.background)),
            (ScoreDistribution(pssm=pssm), pssm.distribution()),
        ):
            self.assertEqual(distribution.mo_density, expected.mo_density)
            self.assertEqual(distribution.bg_density, expected.bg_density)
            self.assertEqual(
                distribution.threshold_fpr(0.01), expected.threshold_fpr(0.01)
            )
        # Equal counts with a uniform background make every score 0, a
        # point mass at 0; the bins had zero width, so this divided by zero.
        motif = motifs.create([Seq("ACGT"), Seq("CGTA"), Seq("GTAC"), Seq("TACG")])
        distribution = ScoreDistribution(motif=motif, precision=100)
        self.assertEqual(distribution.bg_density[0], 1)
        self.assertEqual(distribution.mo_density[0], 1)
        self.assertEqual(distribution.threshold_fpr(0.01), 0)
        self.assertEqual(distribution.threshold_fnr(0.01), 0)
        self.assertEqual(distribution.threshold_patser(), 0)
        # A single bin (one column, precision 1) gave n_points - 1 == 0,
        # although the scores span a nonzero interval. All the density is
        # in that bin, the one for the lowest score.
        motif = motifs.create([Seq("A"), Seq("A"), Seq("C"), Seq("G"), Seq("T")])
        motif.pseudocounts = 0.5
        distribution = ScoreDistribution(motif=motif, precision=1)
        self.assertGreater(distribution.interval, 0)
        self.assertEqual(distribution.bg_density, [1])
        self.assertEqual(len(distribution.mo_density), 1)
        self.assertAlmostEqual(distribution.mo_density[0], 1)
        self.assertEqual(distribution.min_score, motif.pssm.min)
        self.assertEqual(distribution.threshold_fpr(0.01), distribution.min_score)
        self.assertEqual(distribution.threshold_fnr(0.01), distribution.min_score)


# Run only while the GIL is off. A free-threaded build turns it back on when
# an undeclared extension is imported, unless PYTHON_GIL=0 is set.
@unittest.skipIf(
    getattr(sys, "_is_gil_enabled", lambda: True)(), "requires the GIL to be disabled"
)
class ConcurrentCalculate(unittest.TestCase):
    """Concurrent PSSM scoring of a shared sequence matches serial scoring."""

    def test_threads_match_serial(self):
        with open(support.DATA / "motifs" / "SRF.pfm") as stream:
            pssm = motifs.read(stream, "pfm").pssm
        rng = random.Random(0)
        # Mixed case and N, so every branch of the C scoring loop is taken.
        sequence = Seq("".join(rng.choice("ACGTacgtN") for _ in range(100_000)))
        expected = pssm.calculate(sequence)

        def work(_):
            return pssm.calculate(sequence)

        with ThreadPoolExecutor(max_workers=4) as executor:
            for scores in executor.map(work, range(32)):
                np.testing.assert_array_equal(scores, expected)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
