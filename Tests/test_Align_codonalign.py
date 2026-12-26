# Copyright (C) 2013 by Zheng Ruan (zruan1991@gmail.com)
# This code is part of the Biopython distribution and governed by its
# license. Please see the LICENSE file that should have been included
# as part of this package.

"""Unit tests for CodonAligner and Bio.Align.analysis."""

import math
import os
import subprocess
import sys
import sysconfig
import unittest

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align."
    ) from None


import support

from Bio import Align
from Bio import BiopythonWarning
from Bio import SeqIO
from Bio.Align import Alignment
from Bio.Align import codon_align
from Bio.Align import CodonAligner
from Bio.Align.analysis import calculate_dn_ds
from Bio.Align.analysis import calculate_dn_ds_matrix
from Bio.Align.analysis import mktest
from Bio.Data import CodonTable
from Bio.Seq import MutableSeq
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


class TestBasic(unittest.TestCase):
    def test_aligner(self):
        aligner = CodonAligner()
        self.assertEqual(
            str(aligner),
            """\
Codon aligner with parameters
  wildcard: 'X'
  match_score: 1.0
  mismatch_score: 0.0
  frameshift_minus_two_score: -3.0
  frameshift_minus_one_score: -3.0
  frameshift_plus_one_score: -3.0
  frameshift_plus_two_score: -3.0
""",
        )
        aligner.wildcard = "Y"
        aligner.match_score = 2.0
        aligner.mismatch_score = -1.0
        aligner.frameshift_score = -5.0
        aligner.frameshift_two_score = -2.0
        aligner.frameshift_minus_score = -4.0
        self.assertEqual(
            str(aligner),
            """\
Codon aligner with parameters
  wildcard: 'Y'
  match_score: 2.0
  mismatch_score: -1.0
  frameshift_minus_two_score: -4.0
  frameshift_minus_one_score: -4.0
  frameshift_plus_one_score: -5.0
  frameshift_plus_two_score: -2.0
""",
        )
        self.assertEqual(aligner.wildcard, "Y")
        self.assertAlmostEqual(aligner.match_score, 2.0)
        self.assertAlmostEqual(aligner.mismatch_score, -1.0)
        self.assertAlmostEqual(aligner.frameshift_minus_two_score, -4.0)
        self.assertAlmostEqual(aligner.frameshift_minus_one_score, -4.0)
        self.assertAlmostEqual(aligner.frameshift_plus_one_score, -5.0)
        self.assertAlmostEqual(aligner.frameshift_plus_two_score, -2.0)

    def test_too_short(self):
        # Fewer than 3 nucleotides used to free an uninitialised pointer.
        aligner = CodonAligner()
        for seqB in ("", "A", "AC"):
            # Report the length of the input, not that of the reading frames.
            message = (
                "^at least 3 nucleotides are needed for a codon alignment; "
                f"{len(seqB)} received$"
            )
            with self.subTest(seqB=seqB):
                with self.assertRaisesRegex(ValueError, message):
                    aligner.score("M", seqB)
                with self.assertRaisesRegex(ValueError, message):
                    aligner.align("M", seqB)

    def test_score_and_align_accept_the_same_inputs(self):
        aligner = CodonAligner(frameshift_score=-3.0)
        protein = "MLGSNESRVCPKLSPS"
        dna = "ATGCTGGGCTCGAACGAGTCCGTGTATGCCCTAAGCTGAGCCCGTCG"
        expected = aligner.align(protein, dna)
        self.assertEqual(expected.score, 13.0)
        for convert in (str, Seq, MutableSeq, lambda s: SeqRecord(Seq(s), id="x")):
            seqA = convert(protein)
            seqB = convert(dna)
            with self.subTest(seqA=type(seqA).__name__):
                self.assertEqual(aligner.score(seqA, seqB), expected.score)
                alignments = aligner.align(seqA, seqB)
                self.assertEqual(alignments.score, expected.score)
                alignment = alignments[0]
                np.testing.assert_array_equal(
                    alignment.coordinates, expected[0].coordinates
                )
                self.assertIs(alignment.sequences[0], seqA)
                self.assertIs(alignment.sequences[1], seqB)
        message = "^seqA must be a string, Seq, MutableSeq, or SeqRecord object$"
        for seqA in (protein.encode(), list(protein)):
            with self.subTest(seqA=type(seqA).__name__):
                with self.assertRaisesRegex(ValueError, message):
                    aligner.score(seqA, dna)
                with self.assertRaisesRegex(ValueError, message):
                    aligner.align(seqA, dna)

    def test_protein_and_dna_types_mix(self):
        # The nucleotide branch used to test isinstance(seqA, str), so a str
        # nucleotide sequence was rejected unless the protein was a str too.
        aligner = CodonAligner(frameshift_score=-3.0)
        protein = "MLGSNESRVCPKLSPS"
        dna = "ATGCTGGGCTCGAACGAGTCCGTGTATGCCCTAAGCTGAGCCCGTCG"
        expected = aligner.align(protein, dna)
        self.assertEqual(expected.score, 13.0)
        converters = (str, Seq, MutableSeq, lambda s: SeqRecord(Seq(s), id="x"))
        for convertA in converters:
            for convertB in converters:
                seqA = convertA(protein)
                seqB = convertB(dna)
                with self.subTest(seqA=type(seqA).__name__, seqB=type(seqB).__name__):
                    self.assertEqual(aligner.score(seqA, seqB), expected.score)
                    alignments = aligner.align(seqA, seqB)
                    self.assertEqual(alignments.score, expected.score)
                    alignment = alignments[0]
                    np.testing.assert_array_equal(
                        alignment.coordinates, expected[0].coordinates
                    )
                    self.assertIs(alignment.sequences[0], seqA)
                    self.assertIs(alignment.sequences[1], seqB)
        message = "^seqB must be a string, Seq, MutableSeq, or SeqRecord object$"
        for convertA in converters:
            seqA = convertA(protein)
            for seqB in (dna.encode(), list(dna)):
                with self.subTest(seqA=type(seqA).__name__, seqB=type(seqB).__name__):
                    with self.assertRaisesRegex(ValueError, message):
                        aligner.score(seqA, seqB)
                    with self.assertRaisesRegex(ValueError, message):
                        aligner.align(seqA, seqB)

    def test_delete_every_property(self):
        # Deleting used to reach the setter with a NULL value: wildcard
        # crashed, and the scores raised ValueError or TypeError.
        from Bio.Align import _codonaligner

        names = [
            name
            for name, value in vars(_codonaligner.CodonAligner).items()
            # PyPy lists __dict__ and __weakref__ here as well
            if type(value).__name__ == "getset_descriptor" and not name.startswith("__")
        ]
        self.assertIn("wildcard", names)
        self.assertIn("frameshift_score", names)
        aligner = CodonAligner()
        aligner.match_score = 2.0
        aligner.mismatch_score = -3.0
        aligner.epsilon = 1e-4
        aligner.wildcard = "N"
        aligner.frameshift_score = -4.0  # so every frameshift getter works
        for name in names:
            with self.subTest(name=name):
                before = getattr(aligner, name)
                with self.assertRaises(AttributeError) as cm:
                    delattr(aligner, name)
                self.assertEqual(
                    str(cm.exception),
                    f"cannot delete attribute '{name}' of 'CodonAligner' object",
                )
                self.assertEqual(getattr(aligner, name), before)

    def test_align_out_of_memory(self):
        # When allocating a row of the trace matrix failed, align() released
        # its path generator twice.  Fail each allocation in turn, in a child
        # process using the C allocator, so that AddressSanitizer (which the
        # CI sanitizer job preloads) sees the second release; Python's own
        # allocator would hide it.
        try:
            import _testcapi
        except ImportError:
            self.skipTest("needs _testcapi")
        if not hasattr(_testcapi, "set_nomemory"):
            self.skipTest("needs _testcapi.set_nomemory")
        code = """\
import _testcapi
from Bio.Align import _codonaligner
aligner = _codonaligner.CodonAligner()
args = (b"MK", b"ABC", b"ABC", b"ABC")
score = aligner.align(*args)[0]
outcomes = []
for start in range(40):
    _testcapi.set_nomemory(start, start + 1)
    try:
        outcome = "ok" if aligner.align(*args)[0] == score else "wrong"
    except MemoryError:
        outcome = "MemoryError"
    finally:
        # Disarm before anything else allocates, such as outcomes growing.
        _testcapi.remove_mem_hooks()
    outcomes.append(outcome)
print(" ".join(outcomes))
"""
        env = dict(os.environ)
        if not sysconfig.get_config_var("Py_GIL_DISABLED"):
            # The free-threaded build rejects PYTHONMALLOC=malloc.
            env["PYTHONMALLOC"] = "malloc"
        child = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True
        )
        self.assertEqual(child.returncode, 0, child.stderr)
        outcomes = child.stdout.split()
        # The path generator, the row pointers, one row per residue plus one
        # (three here), and the score row can each fail.
        failures = outcomes.count("MemoryError")
        self.assertGreaterEqual(failures, 6, outcomes)
        self.assertEqual(outcomes[failures:], ["ok"] * (40 - failures), outcomes)

    def test_alignments(self):
        aligner = CodonAligner()
        aligner.frameshift_score = -1.0
        dna = SeqRecord(Seq("TTTAAAAAAAAATTT"), id="dna")
        pro = SeqRecord(Seq("FKKKF"), id="pro")
        alignments = aligner.align(pro, dna)
        self.assertEqual(len(alignments), 1)
        self.assertAlmostEqual(alignments.score, 5.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               0 TTTAAAAAAAAATTT 15
""",
        )
        dna = SeqRecord(Seq("TTTAAAAAAAATTT"), id="dna")
        score = aligner.score(pro, dna)
        self.assertAlmostEqual(score, 4.0)
        alignments = aligner.align(pro, dna)
        self.assertEqual(len(alignments), 2)
        self.assertAlmostEqual(alignments.score, 4.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K   3
dna               0 TTTAAAAAA 9

pro               3 K  F    5
dna               8 AAATTT 14
""",
        )
        alignment = alignments[1]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K   2
dna               0 TTTAAA 6

pro               2 K  K  F    5
dna               5 AAAAAATTT 14
""",
        )
        dna = SeqRecord(Seq("TTTAAAAAAATTT"), id="dna")
        score = aligner.score(pro, dna)
        self.assertAlmostEqual(score, 4.0)
        alignments = aligner.align(pro, dna)
        self.assertEqual(len(alignments), 2)
        self.assertAlmostEqual(alignments.score, 4.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K   3
dna               0 TTTAAAAAA 9

pro               3 K  F    5
dna               7 AAATTT 13
""",
        )
        alignment = alignments[1]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K   2
dna               0 TTTAAA 6

pro               2 K  K  F    5
dna               4 AAAAAATTT 13
""",
        )
        dna = SeqRecord(Seq("TTTAAAAAATTT"), id="dna")
        score = aligner.score(pro, dna)
        self.assertAlmostEqual(score, 3.0)
        alignments = aligner.align(pro, dna)
        self.assertEqual(len(alignments), 2)
        self.assertAlmostEqual(alignments.score, 3.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K   2
dna               0 TTTAAA 6

pro               2 K   3
dna               5 AAA 8

pro               3 K  F    5
dna               6 AAATTT 12
""",
        )
        alignment = alignments[1]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K   2
dna               0 TTTAAA 6

pro               2 K   3
dna               4 AAA 7

pro               3 K  F    5
dna               6 AAATTT 12
""",
        )
        dna = SeqRecord(Seq("TTTAAAAATTT"), id="dna")
        score = aligner.score(pro, dna)
        self.assertAlmostEqual(score, 3.0)
        alignments = aligner.align(pro, dna)
        self.assertEqual(len(alignments), 1)
        self.assertAlmostEqual(alignments.score, 3.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K   2
dna               0 TTTAAA 6

pro               2 K   3
dna               4 AAA 7

pro               3 K  F    5
dna               5 AAATTT 11
""",
        )
        dna = SeqRecord(Seq("TTTAAAAAAAAAATTT"), id="dna")
        alignments = aligner.align(pro, dna)
        self.assertEqual(len(alignments), 6)
        self.assertAlmostEqual(alignments.score, 4.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               0 TTTAAAAAAAAAATT 15
""",
        )
        alignment = alignments[1]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               1 TTAAAAAAAAAATTT 16
""",
        )
        alignment = alignments[2]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  -K  K  K  F    5
dna               0 TTTAAAAAAAAAATTT 16
""",
        )
        alignment = alignments[3]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  -K  K  F    5
dna               0 TTTAAAAAAAAAATTT 16
""",
        )
        alignment = alignments[4]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  -K  F    5
dna               0 TTTAAAAAAAAAATTT 16
""",
        )
        alignment = alignments[5]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  -F    5
dna               0 TTTAAAAAAAAAATTT 16
""",
        )
        dna = SeqRecord(Seq("TTTAAAAAAAAAAATTT"), id="dna")
        alignments = aligner.align(pro, dna)
        self.assertEqual(len(alignments), 6)
        self.assertAlmostEqual(alignments.score, 4.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               0 TTTAAAAAAAAAAAT 15
""",
        )
        alignment = alignments[1]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               2 TAAAAAAAAAAATTT 17
""",
        )
        alignment = alignments[2]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  --K  K  K  F    5
dna               0 TTTAAAAAAAAAAATTT 17
""",
        )
        alignment = alignments[3]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  --K  K  F    5
dna               0 TTTAAAAAAAAAAATTT 17
""",
        )
        alignment = alignments[4]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  --K  F    5
dna               0 TTTAAAAAAAAAAATTT 17
""",
        )
        alignment = alignments[5]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  --F    5
dna               0 TTTAAAAAAAAAAATTT 17
""",
        )
        dna = SeqRecord(Seq("TTTAAAAAAAAAAAATTT"), id="dna")
        alignments = aligner.align(pro, dna)
        self.assertEqual(len(alignments), 2)
        self.assertAlmostEqual(alignments.score, 4.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               0 TTTAAAAAAAAAAAA 15
""",
        )
        alignment = alignments[1]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               3 AAAAAAAAAAAATTT 18
""",
        )

    def test_convenience_functions(self):
        dna = SeqRecord(Seq("TTTAAAAAAAAATTT"), id="dna")
        pro = SeqRecord(Seq("FKKKF"), id="pro")
        alignments = codon_align(pro, dna, frameshift_score=-1.0)
        self.assertEqual(len(alignments), 1)
        self.assertAlmostEqual(alignments.score, 5.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               0 TTTAAAAAAAAATTT 15
""",
        )
        dna = SeqRecord(Seq("TTTAAAAAAAATTT"), id="dna")
        alignments = codon_align(pro, dna, frameshift_score=-1.0)
        self.assertEqual(len(alignments), 2)
        self.assertAlmostEqual(alignments.score, 4.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K   3
dna               0 TTTAAAAAA 9

pro               3 K  F    5
dna               8 AAATTT 14
""",
        )
        alignment = alignments[1]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K   2
dna               0 TTTAAA 6

pro               2 K  K  F    5
dna               5 AAAAAATTT 14
""",
        )
        dna = SeqRecord(Seq("TTTAAAAAAATTT"), id="dna")
        alignments = codon_align(pro, dna, frameshift_score=-1.0)
        self.assertEqual(len(alignments), 2)
        self.assertAlmostEqual(alignments.score, 4.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K   3
dna               0 TTTAAAAAA 9

pro               3 K  F    5
dna               7 AAATTT 13
""",
        )
        alignment = alignments[1]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K   2
dna               0 TTTAAA 6

pro               2 K  K  F    5
dna               4 AAAAAATTT 13
""",
        )
        dna = SeqRecord(Seq("TTTAAAAAATTT"), id="dna")
        alignments = codon_align(pro, dna, frameshift_score=-1.0)
        self.assertEqual(len(alignments), 2)
        self.assertAlmostEqual(alignments.score, 3.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K   2
dna               0 TTTAAA 6

pro               2 K   3
dna               5 AAA 8

pro               3 K  F    5
dna               6 AAATTT 12
""",
        )
        alignment = alignments[1]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K   2
dna               0 TTTAAA 6

pro               2 K   3
dna               4 AAA 7

pro               3 K  F    5
dna               6 AAATTT 12
""",
        )
        dna = SeqRecord(Seq("TTTAAAAATTT"), id="dna")
        alignments = codon_align(pro, dna, frameshift_score=-1.0)
        self.assertEqual(len(alignments), 1)
        self.assertAlmostEqual(alignments.score, 3.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K   2
dna               0 TTTAAA 6

pro               2 K   3
dna               4 AAA 7

pro               3 K  F    5
dna               5 AAATTT 11
""",
        )
        dna = SeqRecord(Seq("TTTAAAAAAAAAATTT"), id="dna")
        alignments = codon_align(pro, dna, frameshift_score=-1.0)
        self.assertEqual(len(alignments), 6)
        self.assertAlmostEqual(alignments.score, 4.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               0 TTTAAAAAAAAAATT 15
""",
        )
        alignment = alignments[1]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               1 TTAAAAAAAAAATTT 16
""",
        )
        alignment = alignments[2]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  -K  K  K  F    5
dna               0 TTTAAAAAAAAAATTT 16
""",
        )
        alignment = alignments[3]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  -K  K  F    5
dna               0 TTTAAAAAAAAAATTT 16
""",
        )
        alignment = alignments[4]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  -K  F    5
dna               0 TTTAAAAAAAAAATTT 16
""",
        )
        alignment = alignments[5]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  -F    5
dna               0 TTTAAAAAAAAAATTT 16
""",
        )
        dna = SeqRecord(Seq("TTTAAAAAAAAAAATTT"), id="dna")
        alignments = codon_align(pro, dna, frameshift_score=-1.0)
        self.assertEqual(len(alignments), 6)
        self.assertAlmostEqual(alignments.score, 4.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               0 TTTAAAAAAAAAAAT 15
""",
        )
        alignment = alignments[1]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               2 TAAAAAAAAAAATTT 17
""",
        )
        alignment = alignments[2]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  --K  K  K  F    5
dna               0 TTTAAAAAAAAAAATTT 17
""",
        )
        alignment = alignments[3]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  --K  K  F    5
dna               0 TTTAAAAAAAAAAATTT 17
""",
        )
        alignment = alignments[4]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  --K  F    5
dna               0 TTTAAAAAAAAAAATTT 17
""",
        )
        alignment = alignments[5]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  --F    5
dna               0 TTTAAAAAAAAAAATTT 17
""",
        )
        dna = SeqRecord(Seq("TTTAAAAAAAAAAAATTT"), id="dna")
        alignments = codon_align(pro, dna, frameshift_score=-1.0)
        self.assertEqual(len(alignments), 2)
        self.assertAlmostEqual(alignments.score, 4.0)
        alignment = alignments[0]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               0 TTTAAAAAAAAAAAA 15
""",
        )
        alignment = alignments[1]
        self.assertEqual(
            str(alignment),
            """\
pro               0 F  K  K  K  F    5
dna               3 AAAAAAAAAAAATTT 18
""",
        )

    def test_convenience_function_alignment(self):
        # codon_align given a protein Alignment should align each pair with
        # the same codon table and parameters as the pairwise form does.
        def pairwise(protein_alignment, nucleotide_sequences, **kwargs):
            aligner = CodonAligner(**kwargs)
            alignments = [
                aligner.align(pro_seq, nuc_seq)[0]
                for pro_seq, nuc_seq in zip(
                    protein_alignment.sequences, nucleotide_sequences
                )
            ]
            return protein_alignment.mapall(alignments)

        # In the vertebrate mitochondrial code TGA codes for W, not a stop.
        table = CodonTable.generic_by_id[2]
        protein_alignment = Alignment(["DWKMW", "DWKMW"])
        nucleotide_sequences = ["GATTGGAAAATGTGG", "GATTGAAAAAATGTGG"]
        standard = codon_align(protein_alignment, nucleotide_sequences)
        alignment = codon_align(
            protein_alignment, nucleotide_sequences, codon_table=table
        )
        self.assertNotEqual(str(alignment), str(standard))
        self.assertEqual(
            str(alignment),
            str(pairwise(protein_alignment, nucleotide_sequences, codon_table=table)),
        )
        self.assertEqual(
            str(standard), str(pairwise(protein_alignment, nucleotide_sequences))
        )

        protein_alignment = Alignment(["KPPGGG", "KPPGGG"])
        nucleotide_sequences = ["AAACCCCCCGGGGGGGGG", "AAACCCCCCGGGGGGCCGGG"]
        default = codon_align(protein_alignment, nucleotide_sequences)
        alignment = codon_align(
            protein_alignment, nucleotide_sequences, frameshift_score=-1.0
        )
        self.assertNotEqual(str(alignment), str(default))
        self.assertEqual(
            str(alignment),
            str(
                pairwise(protein_alignment, nucleotide_sequences, frameshift_score=-1.0)
            ),
        )

    def test_convenience_function_alignment_count_mismatch(self):
        protein_alignment = Alignment(["MSR", "MSR"])
        message = (
            "^the protein alignment has 2 sequences, "
            "but %d nucleotide sequences were given$"
        )
        for nucleotide_sequences in (["ATGTCTCGT"], ["ATGTCTCGT"] * 3):
            n = len(nucleotide_sequences)
            with self.subTest(n=n):
                with self.assertRaisesRegex(ValueError, message % n):
                    codon_align(protein_alignment, nucleotide_sequences)

    def test_convenience_function_alignment_returns_alignment(self):
        protein_alignment = Alignment(["MSR", "MSR"])
        alignment = codon_align(protein_alignment, ["ATGTCTCGT", "ATGTCCCGT"])
        self.assertIsInstance(alignment, Alignment)
        self.assertEqual(alignment.sequences, ["ATGTCTCGT", "ATGTCCCGT"])

    def test_convenience_function_alignment_iterator(self):
        # seqB may be any iterable, such as the generator SeqIO.parse returns.
        protein_alignment = Alignment(["MSR", "MSR"])
        nucleotide_sequences = ["ATGTCTCGT", "ATGTCCCGT"]
        records = (SeqRecord(Seq(s), id=s) for s in nucleotide_sequences)
        alignment = codon_align(protein_alignment, records)
        self.assertEqual(
            [str(record.seq) for record in alignment.sequences], nucleotide_sequences
        )
        records = (SeqRecord(Seq(s), id=s) for s in nucleotide_sequences[:1])
        message = (
            "^the protein alignment has 2 sequences, "
            "but 1 nucleotide sequences were given$"
        )
        with self.assertRaisesRegex(ValueError, message):
            codon_align(protein_alignment, records)


def read_mapped_coordinates(name):
    """Load the reference mapall coordinate matrix for a fixture."""
    path = support.DATA / "codonalign" / f"{name}_mapped_coordinates.txt"
    return np.loadtxt(path, dtype=np.intp)


class TestBuildAndIO(unittest.TestCase):
    def _check_codon_build(
        self,
        pro_file,
        nucl_file,
        expected_coords,
        expected_mapped_shape,
        expected_mapped_coords,
        indexed=False,
    ):
        aligner = CodonAligner()
        protein_alignment = Align.read(
            support.DATA / "codonalign" / pro_file, "clustal"
        )
        self.assertEqual(len(protein_alignment.sequences), len(expected_coords))
        codon_alignments = []
        if indexed:
            nucleotide_records = SeqIO.index(
                support.DATA / "codonalign" / nucl_file, "fasta"
            )
            try:
                pairs = [
                    (protein_record, nucleotide_records[protein_record.id])
                    for protein_record in protein_alignment.sequences
                ]
                for (protein_record, nucleotide_record), (
                    expected_id,
                    coords,
                ) in zip(pairs, expected_coords, strict=True):
                    self.assertEqual(protein_record.id, expected_id)
                    self.assertEqual(nucleotide_record.id, protein_record.id)
                    alignments = aligner.align(protein_record, nucleotide_record)
                    self.assertEqual(len(alignments), 1)
                    alignment = next(alignments)
                    self.assertTrue(
                        np.array_equal(alignment.coordinates, np.array(coords))
                    )
                    codon_alignments.append(alignment)
                mapped = protein_alignment.mapall(codon_alignments)
            finally:
                nucleotide_records.close()
        else:
            with SeqIO.parse(
                support.DATA / "codonalign" / nucl_file, "fasta"
            ) as nucleotide_records:
                for (
                    protein_record,
                    nucleotide_record,
                    (
                        expected_id,
                        coords,
                    ),
                ) in zip(
                    protein_alignment.sequences,
                    nucleotide_records,
                    expected_coords,
                    strict=True,
                ):
                    self.assertEqual(protein_record.id, expected_id)
                    self.assertEqual(nucleotide_record.id, protein_record.id)
                    alignments = aligner.align(protein_record, nucleotide_record)
                    self.assertEqual(len(alignments), 1)
                    alignment = next(alignments)
                    self.assertTrue(
                        np.array_equal(alignment.coordinates, np.array(coords))
                    )
                    codon_alignments.append(alignment)
                mapped = protein_alignment.mapall(codon_alignments)

        self.assertEqual(mapped.shape, expected_mapped_shape)
        np.testing.assert_array_equal(mapped.coordinates, expected_mapped_coords)
        return codon_alignments, mapped

    def test1(self):
        codon_alignments, mapped = self._check_codon_build(
            "pro1.aln",
            "nucl1.fa",
            [
                ("isotig69710", [[0, 183], [0, 549]]),
                ("ENSG00000108691:ENST00000580907", [[0, 65], [0, 195]]),
                ("ENSG00000108691:ENST00000225831", [[0, 99], [9, 306]]),
            ],
            expected_mapped_shape=(3, 555),
            expected_mapped_coords=[
                [0, 42, 126, 126, 231, 333, 549],
                [0, 0, 84, 90, 195, 195, 195],
                [9, 9, 93, 99, 204, 306, 306],
            ],
        )
        self.assertTrue(
            str(codon_alignments[0]).startswith(
                "isotig697         0 R  G  D  Q  R  S  N  F  Q  L  S  P  S  T  M  Q  I  S  T  G  \n"
                "isotig697         0 AGAGGCGATCAACGCAGCAACTTCCAGCTGTCTCCCTCCACCATGCAGATCTCCACAGGG\n"
            )
        )
        self.assertTrue(
            format(mapped, "clustal").startswith(
                "isotig69710                         AGAGGCGATCAACGCAGCAACTTCCAGCTGTCTCCCTCCACCATGCAGAT\n"
                "ENSG00000108691:ENST0000058090      ------------------------------------------ATGAAAGT\n"
            )
        )

    def test2(self):
        self._check_codon_build(
            "pro2.aln",
            "nucl2.fa",
            [
                ("isotig35100", [[0, 1094], [0, 3282]]),
                ("isotig35101", [[0, 1104], [0, 3312]]),
                ("ENSG00000176953:ENST00000320805", [[0, 419], [0, 1257]]),
            ],
            expected_mapped_shape=(3, 3444),
            expected_mapped_coords=read_mapped_coordinates("pro2"),
        )

    def test3(self):
        expected = [
            ("ENSG00000166888:ENST00000300134", [[0, 847], [0, 2541]]),
            ("ENSG00000166888:ENST00000543873", [[0, 847], [0, 2541]]),
            ("ENSG00000166888:ENST00000556155", [[0, 847], [0, 2541]]),
            ("ENSG00000166888:ENST00000454075", [[0, 847], [0, 2541]]),
            ("ENSG00000166888:ENST00000538913", [[0, 737], [0, 2211]]),
            ("ENSG00000166888:ENST00000537215", [[0, 737], [0, 2211]]),
            ("ENSG00000166888:ENST00000535201", [[0, 737], [0, 2211]]),
            ("isotig46679", [[0, 1021], [0, 3063]]),
            ("isotig12565", [[0, 806], [0, 2418]]),
            ("isotig12566", [[0, 796], [0, 2388]]),
        ]
        self._check_codon_build(
            "pro3.aln",
            "nucl3.fa",
            expected,
            (10, 3366),
            read_mapped_coordinates("pro3_pro4"),
            indexed=True,
        )

    def test4(self):
        expected = [
            ("ENSG00000166888:ENST00000300134", [[0, 847], [0, 2541]]),
            ("ENSG00000166888:ENST00000543873", [[0, 847], [0, 2541]]),
            ("ENSG00000166888:ENST00000556155", [[0, 847], [0, 2541]]),
            ("ENSG00000166888:ENST00000454075", [[0, 847], [0, 2541]]),
            ("ENSG00000166888:ENST00000538913", [[0, 737], [0, 2211]]),
            ("ENSG00000166888:ENST00000537215", [[0, 737], [0, 2211]]),
            ("ENSG00000166888:ENST00000535201", [[0, 737], [0, 2211]]),
            ("isotig46679", [[0, 1021], [0, 3063]]),
            ("isotig12565", [[0, 806], [0, 2418]]),
            ("isotig12566", [[0, 796], [0, 2388]]),
        ]
        self._check_codon_build(
            "pro4.aln",
            "nucl4.fa",
            expected,
            (10, 3366),
            read_mapped_coordinates("pro3_pro4"),
            indexed=True,
        )

    def test5(self):
        self._check_codon_build(
            "pro5.aln",
            "nucl5.fa",
            [
                ("isotig69710", [[0, 183], [0, 549]]),
                ("ENSG00000108691:ENST00000580907", [[0, 65], [0, 195]]),
                ("ENSG00000108691:ENST00000225831", [[0, 99], [9, 306]]),
            ],
            expected_mapped_shape=(3, 555),
            expected_mapped_coords=[
                [0, 42, 126, 126, 231, 333, 549],
                [0, 0, 84, 90, 195, 195, 195],
                [9, 9, 93, 99, 204, 306, 306],
            ],
        )


class Test_build(unittest.TestCase):
    def test_build1(self):
        aligner = CodonAligner()
        codon_alignments = []
        seq1 = SeqRecord(
            Seq(
                "TCAGGGACTGCGAGAACCAAGCTACTGCTGCTGCTGGCTGCGCTCTGCGCCGCAGGTGGGGCGCTGGAG"
            ),
            id="pro1",
        )
        seq2 = SeqRecord(
            Seq("TCAGGGACTTCGAGAACCAAGCGCTCCTGCTGCTGGCTGCGCTCGGCGCCGCAGGTGGAGCACTGGAG"),
            id="pro2",
        )
        pro1 = SeqRecord(Seq("SGTARTKLLLLLAALCAAGGALE"), id="pro1")
        pro2 = SeqRecord(Seq("SGTSRTKRLLLLAALGAAGGALE"), id="pro2")
        alignments = aligner.align(pro1, seq1)
        self.assertEqual(len(alignments), 1)
        alignment = next(alignments)
        codon_alignments.append(alignment)
        self.assertTrue(
            np.array_equal(alignment.coordinates, np.array([[0, 23], [0, 69]]))
        )
        self.assertEqual(
            str(alignment),
            "pro1              0 S  G  T  A  R  T  K  L  L  L  L  L  A  A  L  C  A  A  G  G  \n"
            "pro1              0 TCAGGGACTGCGAGAACCAAGCTACTGCTGCTGCTGGCTGCGCTCTGCGCCGCAGGTGGG\n"
            "\n"
            "pro1             20 A  L  E   23\n"
            "pro1             60 GCGCTGGAG 69\n",
        )
        alignments = aligner.align(pro2, seq2)
        self.assertEqual(len(alignments), 1)
        alignment = next(alignments)
        codon_alignments.append(alignment)
        self.assertTrue(
            np.array_equal(
                alignment.coordinates, np.array([[0, 8, 8, 23], [0, 24, 23, 68]])
            )
        )
        self.assertEqual(
            str(alignment),
            """\
pro2              0 S  G  T  S  R  T  K  R   8
pro2              0 TCAGGGACTTCGAGAACCAAGCGC 24

pro2              8 L  L  L  L  A  A  L  G  A  A  G  G  A  L  E   23
pro2             23 CTCCTGCTGCTGGCTGCGCTCGGCGCCGCAGGTGGAGCACTGGAG 68
""",
        )
        alignment = Alignment([pro1, pro2])
        alignment = alignment.mapall(codon_alignments)
        self.assertTrue(
            np.array_equal(
                alignment.coordinates,
                # fmt: off
                np.array([[0, 24, 24, 69],
                          [0, 24, 23, 68]])
                # fmt: on
            )
        )
        self.assertEqual(
            str(alignment),
            """\
pro1              0 TCAGGGACTGCGAGAACCAAGCTA 24
                  0 |||||||||.||||||||||||..
pro2              0 TCAGGGACTTCGAGAACCAAGCGC 24

pro1             24 CTGCTGCTGCTGGCTGCGCTCTGCGCCGCAGGTGGGGCGCTGGAG 69
                 24 ||.||||||||||||||||||.|||||||||||||.||.|||||| 69
pro2             23 CTCCTGCTGCTGGCTGCGCTCGGCGCCGCAGGTGGAGCACTGGAG 68
""",
        )

    def test_build2(self):
        aligner = CodonAligner()
        codon_alignments = []
        seq1 = SeqRecord(
            Seq(
                "ATGAAAAAGCACGAGTTACTTTGCCAAGGGACAAGTAACAAGCTCACCCAGTTGGGCACTTTTGAAGACCACTTTCTGAGCCTACAGAGGATGTTCAACAACTGTGAGGTGGTCCTTGGGAATTTGGAAATTACCTACATGCAGAGTAGTTACAACCTTTCTTTTCTCAAGACCATCCAGGAGGTTGCCGGCTATGTACTCATTGCCCTC"
            ),
            id="pro1",
        )
        seq2 = SeqRecord(
            Seq(
                "ATGAAAAAGCACGAGTTCTTTGCCAAGGGACAAGTAACAAGCTCACCCAGTTGGGCACTTTTGAAGACCACTTTCTGAGCCTACAGAGGATGTTCAACAATGTGAGGTGGTCCTTGGGAATTTGGAAATTACCTACATGCAGAGTAGTTACAACCTTTCTTTTCTCAAGACCATCCAGGAGGTTGCCGGCTATGTACTCATTGCCCTC"
            ),
            id="pro2",
        )
        seq3 = SeqRecord(
            Seq(
                "ATGAAAAAGCACGAGTTACTTTGCCAAGGGACAAGTAACAAGCTCACCCTTGGGCACTTTTGAAGACCACTTTCTGAGCCTACAGAGGATGTTCAACAACTGTGAGGTGGTCCTTGGGAATTTGGAAATTACCTACATGCAGAGTAGTTACAACCTTTCTTTTCTCAAGACCATCCAGGAGGTTGCCGGCTATGTACTCATTGCCCTC"
            ),
            id="pro3",
        )
        pro1 = SeqRecord(
            Seq(
                "MKKHELLCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYMQSSYNLSFLKTIQEVAGYVLIAL"
            ),
            id="pro1",
        )
        pro2 = SeqRecord(
            Seq(
                "MKKHEFLCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYMQSSYNLSFLKTIQEVAGYVLIAL"
            ),
            id="pro2",
        )
        pro3 = SeqRecord(
            Seq(
                "MKKHELLCQGTSNKLTLLGTFEDHFLSLQRMFNNCEVVLGNLEITYMQSSYNLSFLKTIQEVAGYVLIAL"
            ),
            id="pro3",
        )
        alignments = aligner.align(pro1, seq1)
        self.assertEqual(len(alignments), 1)
        alignment = next(alignments)
        codon_alignments.append(alignment)
        self.assertTrue(
            np.array_equal(alignment.coordinates, np.array([[0, 70], [0, 210]]))
        )
        self.assertEqual(
            str(alignment),
            "pro1              0 M  K  K  H  E  L  L  C  Q  G  T  S  N  K  L  T  Q  L  G  T  \n"
            "pro1              0 ATGAAAAAGCACGAGTTACTTTGCCAAGGGACAAGTAACAAGCTCACCCAGTTGGGCACT\n"
            "\n"
            "pro1             20 F  E  D  H  F  L  S  L  Q  R  M  F  N  N  C  E  V  V  L  G  \n"
            "pro1             60 TTTGAAGACCACTTTCTGAGCCTACAGAGGATGTTCAACAACTGTGAGGTGGTCCTTGGG\n"
            "\n"
            "pro1             40 N  L  E  I  T  Y  M  Q  S  S  Y  N  L  S  F  L  K  T  I  Q  \n"
            "pro1            120 AATTTGGAAATTACCTACATGCAGAGTAGTTACAACCTTTCTTTTCTCAAGACCATCCAG\n"
            "\n"
            "pro1             60 E  V  A  G  Y  V  L  I  A  L    70\n"
            "pro1            180 GAGGTTGCCGGCTATGTACTCATTGCCCTC 210\n",
        )
        alignments = aligner.align(pro2, seq2)
        self.assertEqual(len(alignments), 1)
        alignment = next(alignments)
        codon_alignments.append(alignment)
        self.assertTrue(
            np.array_equal(
                alignment.coordinates,
                np.array([[0, 6, 6, 34, 34, 70], [0, 18, 17, 101, 100, 208]]),
            )
        )
        self.assertEqual(
            str(alignment),
            "pro2              0 M  K  K  H  E  F   6\n"
            "pro2              0 ATGAAAAAGCACGAGTTC 18\n"
            "\n"
            "pro2              6 L  C  Q  G  T  S  N  K  L  T  Q  L  G  T  F  E  D  H  F  L  \n"
            "pro2             17 CTTTGCCAAGGGACAAGTAACAAGCTCACCCAGTTGGGCACTTTTGAAGACCACTTTCTG\n"
            "\n"
            "pro2             26 S  L  Q  R  M  F  N  N   34\n"
            "pro2             77 AGCCTACAGAGGATGTTCAACAAT 101\n"
            "\n"
            "pro2             34 C  E  V  V  L  G  N  L  E  I  T  Y  M  Q  S  S  Y  N  L  S  \n"
            "pro2            100 TGTGAGGTGGTCCTTGGGAATTTGGAAATTACCTACATGCAGAGTAGTTACAACCTTTCT\n"
            "\n"
            "pro2             54 F  L  K  T  I  Q  E  V  A  G  Y  V  L  I  A  L    70\n"
            "pro2            160 TTTCTCAAGACCATCCAGGAGGTTGCCGGCTATGTACTCATTGCCCTC 208\n",
        )
        alignments = aligner.align(pro3, seq3)
        self.assertEqual(len(alignments), 1)
        alignment = next(alignments)
        codon_alignments.append(alignment)
        self.assertTrue(
            np.array_equal(
                alignment.coordinates, np.array([[0, 17, 17, 70], [0, 51, 49, 208]])
            )
        )
        self.assertEqual(
            str(alignment),
            "pro3              0 M  K  K  H  E  L  L  C  Q  G  T  S  N  K  L  T  L   17\n"
            "pro3              0 ATGAAAAAGCACGAGTTACTTTGCCAAGGGACAAGTAACAAGCTCACCCTT 51\n"
            "\n"
            "pro3             17 L  G  T  F  E  D  H  F  L  S  L  Q  R  M  F  N  N  C  E  V  \n"
            "pro3             49 TTGGGCACTTTTGAAGACCACTTTCTGAGCCTACAGAGGATGTTCAACAACTGTGAGGTG\n"
            "\n"
            "pro3             37 V  L  G  N  L  E  I  T  Y  M  Q  S  S  Y  N  L  S  F  L  K  \n"
            "pro3            109 GTCCTTGGGAATTTGGAAATTACCTACATGCAGAGTAGTTACAACCTTTCTTTTCTCAAG\n"
            "\n"
            "pro3             57 T  I  Q  E  V  A  G  Y  V  L  I  A  L    70\n"
            "pro3            169 ACCATCCAGGAGGTTGCCGGCTATGTACTCATTGCCCTC 208\n",
        )
        alignment = Alignment([pro1, pro2, pro3])
        alignment = alignment.mapall(codon_alignments)
        self.assertEqual(
            str(alignment),
            """\
pro1              0 ATGAAAAAGCACGAGTTA 18
pro2              0 ATGAAAAAGCACGAGTTC 18
pro3              0 ATGAAAAAGCACGAGTTA 18

pro1             18 CTTTGCCAAGGGACAAGTAACAAGCTCACCCAG 51
pro2             17 CTTTGCCAAGGGACAAGTAACAAGCTCACCCAG 50
pro3             18 CTTTGCCAAGGGACAAGTAACAAGCTCACCCTT 51

pro1             51 TTGGGCACTTTTGAAGACCACTTTCTGAGCCTACAGAGGATGTTCAACAAC 102
pro2             50 TTGGGCACTTTTGAAGACCACTTTCTGAGCCTACAGAGGATGTTCAACAAT 101
pro3             49 TTGGGCACTTTTGAAGACCACTTTCTGAGCCTACAGAGGATGTTCAACAAC 100

pro1            102 TGTGAGGTGGTCCTTGGGAATTTGGAAATTACCTACATGCAGAGTAGTTACAACCTTTCT
pro2            100 TGTGAGGTGGTCCTTGGGAATTTGGAAATTACCTACATGCAGAGTAGTTACAACCTTTCT
pro3            100 TGTGAGGTGGTCCTTGGGAATTTGGAAATTACCTACATGCAGAGTAGTTACAACCTTTCT

pro1            162 TTTCTCAAGACCATCCAGGAGGTTGCCGGCTATGTACTCATTGCCCTC 210
pro2            160 TTTCTCAAGACCATCCAGGAGGTTGCCGGCTATGTACTCATTGCCCTC 208
pro3            160 TTTCTCAAGACCATCCAGGAGGTTGCCGGCTATGTACTCATTGCCCTC 208
""",
        )
        self.assertTrue(
            np.array_equal(
                alignment.coordinates,
                # fmt: off
                np.array([[0, 18, 18, 51, 51, 102, 102, 210],
                          [0, 18, 17, 50, 50, 101, 100, 208],
                          [0, 18, 18, 51, 49, 100, 100, 208]])
                # fmt: on
            )
        )

    def test_build3(self):
        # use Yeast mitochondrial codon table
        codon_table = CodonTable.unambiguous_dna_by_id[3]
        aligner = CodonAligner(codon_table=codon_table)
        codon_alignments = []
        seq1 = SeqRecord(
            Seq(
                "ATGGCAAGGGACCACCCAGTTGGGCACTGATATGATCGGGTGTATTTGCAGAGTAGTAACCTTTCTTTTCTCAAGACCATCCAG"
            ),
            id="pro1",
        )
        seq2 = SeqRecord(
            Seq(
                "ATGGCAAGGCACCATCCAGTTGAGCACTGATATGATCGGGTGTATTTGCAGAGTAGTAACGTGTCTCTGCTCAAGACCATCCAG"
            ),
            id="pro2",
        )
        seq3 = SeqRecord(
            Seq(
                "ATGGCAGGGGACCACCCAGTTGGGCACTGATATGATCGTGTGTATCTGCAGAGTAGTAACCACTCTTTTCTCATGACCATCCAG"
            ),
            id="pro3",
        )
        pro1 = SeqRecord(Seq("MARDHPVGHWYDRVYLQSSNTSFTKTIQ"), id="pro1")
        pro2 = SeqRecord(Seq("MARHHPVEHWYDRVYLQSSNVSTTKTIQ"), id="pro2")
        pro3 = SeqRecord(Seq("MAGDHPVGHWYDRVYTQSSNHSFTMTIQ"), id="pro3")
        alignments = aligner.align(pro1, seq1)
        self.assertEqual(len(alignments), 1)
        alignment = next(alignments)
        codon_alignments.append(alignment)
        self.assertTrue(
            np.array_equal(alignment.coordinates, np.array([[0, 28], [0, 84]]))
        )
        self.assertEqual(
            str(alignment),
            "pro1              0 M  A  R  D  H  P  V  G  H  W  Y  D  R  V  Y  L  Q  S  S  N  \n"
            "pro1              0 ATGGCAAGGGACCACCCAGTTGGGCACTGATATGATCGGGTGTATTTGCAGAGTAGTAAC\n"
            "\n"
            "pro1             20 T  S  F  T  K  T  I  Q   28\n"
            "pro1             60 CTTTCTTTTCTCAAGACCATCCAG 84\n",
        )
        alignments = aligner.align(pro2, seq2)
        self.assertEqual(len(alignments), 1)
        alignment = next(alignments)
        codon_alignments.append(alignment)
        self.assertTrue(
            np.array_equal(alignment.coordinates, np.array([[0, 28], [0, 84]]))
        )
        self.assertEqual(
            str(alignment),
            "pro2              0 M  A  R  H  H  P  V  E  H  W  Y  D  R  V  Y  L  Q  S  S  N  \n"
            "pro2              0 ATGGCAAGGCACCATCCAGTTGAGCACTGATATGATCGGGTGTATTTGCAGAGTAGTAAC\n"
            "\n"
            "pro2             20 V  S  T  T  K  T  I  Q   28\n"
            "pro2             60 GTGTCTCTGCTCAAGACCATCCAG 84\n",
        )
        alignments = aligner.align(pro3, seq3)
        self.assertEqual(len(alignments), 1)
        alignment = next(alignments)
        codon_alignments.append(alignment)
        self.assertTrue(
            np.array_equal(alignment.coordinates, np.array([[0, 28], [0, 84]]))
        )
        self.assertEqual(
            str(alignment),
            "pro3              0 M  A  G  D  H  P  V  G  H  W  Y  D  R  V  Y  T  Q  S  S  N  \n"
            "pro3              0 ATGGCAGGGGACCACCCAGTTGGGCACTGATATGATCGTGTGTATCTGCAGAGTAGTAAC\n"
            "\n"
            "pro3             20 H  S  F  T  M  T  I  Q   28\n"
            "pro3             60 CACTCTTTTCTCATGACCATCCAG 84\n",
        )
        alignment = Alignment([pro1, pro2, pro3])
        alignment = alignment.mapall(codon_alignments)
        self.assertTrue(
            np.array_equal(
                alignment.coordinates,
                # fmt: off
                np.array([[0, 84],
                          [0, 84],
                          [0, 84]])
                # fmt: on
            )
        )
        self.assertEqual(
            str(alignment),
            """\
pro1              0 ATGGCAAGGGACCACCCAGTTGGGCACTGATATGATCGGGTGTATTTGCAGAGTAGTAAC
pro2              0 ATGGCAAGGCACCATCCAGTTGAGCACTGATATGATCGGGTGTATTTGCAGAGTAGTAAC
pro3              0 ATGGCAGGGGACCACCCAGTTGGGCACTGATATGATCGTGTGTATCTGCAGAGTAGTAAC

pro1             60 CTTTCTTTTCTCAAGACCATCCAG 84
pro2             60 GTGTCTCTGCTCAAGACCATCCAG 84
pro3             60 CACTCTTTTCTCATGACCATCCAG 84
""",
        )


class Test_dn_ds(unittest.TestCase):
    def test_dn_ds(self):
        aligner = CodonAligner()
        protein_alignment = Align.read(
            support.DATA / "codonalign" / "egfr_pro.aln", "clustal"
        )
        pairs = [
            (
                "gi|17136534|ref|NP_476758.1|",
                "gi|24657088|ref|NM_057410.3|",
                [[0, 1377], [84, 4215]],
            ),
            (
                "gi|17136536|ref|NP_476759.1|",
                "gi|24657104|ref|NM_057411.3|",
                [[0, 1426], [22, 4300]],
            ),
            (
                "gi|302179501|gb|ADK98534.1|",
                "gi|302179500|gb|HM749883.1|",
                [[0, 1185], [0, 3555]],
            ),
            (
                "gi|47522840|ref|NP_999172.1|",
                "gi|47522839|ref|NM_214007.1|",
                [[0, 1209], [126, 3753]],
            ),
            (
                "gi|29725609|ref|NP_005219.2|",
                "gi|41327737|ref|NM_005228.3|",
                [[0, 1210], [246, 3876]],
            ),
            (
                "gi|6478868|gb|AAF14008.1|",
                "gi|6478867|gb|M37394.2|RATEGFR",
                [[0, 1209], [153, 3780]],
            ),
        ]
        self.assertEqual(len(protein_alignment.sequences), len(pairs))
        nucleotide_records = SeqIO.index(
            support.DATA / "codonalign" / "egfr_nucl.fa", "fasta"
        )
        try:
            codon_alignments = []
            for protein_record, (pid, nid, coords) in zip(
                protein_alignment.sequences, pairs, strict=True
            ):
                self.assertEqual(protein_record.id, pid)
                alignments = aligner.align(protein_record, nucleotide_records[nid])
                self.assertEqual(len(alignments), 1)
                alignment = next(alignments)
                self.assertTrue(np.array_equal(alignment.coordinates, np.array(coords)))
                codon_alignments.append(alignment)
            alignment = protein_alignment.mapall(codon_alignments)
            np.testing.assert_array_equal(
                alignment.coordinates, read_mapped_coordinates("egfr")
            )
            clustal_path = support.DATA / "codonalign" / "egfr_mapped.aln"
            expected_clustal = clustal_path.read_text() + "\n\n"
            self.assertEqual(format(alignment, "clustal"), expected_clustal)
            pairwise_alignment = alignment[:2]
            dN, dS = calculate_dn_ds(pairwise_alignment, method="NG86")
            self.assertAlmostEqual(dN, 0.0209, places=4)
            self.assertAlmostEqual(dS, 0.0178, places=4)
            dN, dS = calculate_dn_ds(pairwise_alignment, method="LWL85")
            self.assertAlmostEqual(dN, 0.0211, places=4)
            self.assertAlmostEqual(dS, 0.0170, places=4)

            try:
                import scipy
            except ImportError:
                # Silently skip the rest of the test
                return

            # This should be present:
            from scipy.linalg import expm

            dN, dS = calculate_dn_ds(pairwise_alignment, method="YN00")
            # as PAML's yn00
            self.assertAlmostEqual(dN, 0.0201, places=4)
            self.assertAlmostEqual(dS, 0.0208, places=4)

            try:
                # New in scipy v0.11
                from scipy.optimize import minimize

                dN, dS = calculate_dn_ds(pairwise_alignment, method="ML")
                self.assertAlmostEqual(dN, 0.0194, places=4)
                self.assertAlmostEqual(dS, 0.0217, places=4)
            except ImportError:
                pass

            # NG86 method with default codon table
            dn_correct = [
                0,
                0.02090783050583131,
                0,
                0.6115239249238438,
                0.6102203266798018,
                0,
                0.6140350835631757,
                0.6040168621204747,
                0.041180350405913294,
                0,
                0.6141532531400524,
                0.6018263135601294,
                0.06701051445629494,
                0.061470360954086874,
                0,
                0.6187088340904762,
                0.6068687248870475,
                0.07386903034833081,
                0.07357890927918581,
                0.05179847072570129,
                0,
            ]
            ds_correct = [
                0,
                0.01783718763890243,
                0,
                2.9382055377913687,
                3.0375115405379267,
                0,
                2.008913071877126,
                2.0182088023715616,
                0.5638033197005285,
                0,
                2.771425931736778,
                2.7353083173058295,
                0.6374483799734671,
                0.723542095485497,
                0,
                # Too many synonymous differences between the rat and the
                # fly sequences for NG86 to correct; this was -1
                math.nan,
                math.nan,
                0.953865978141643,
                1.182154857347706,
                0.843182957978177,
                0,
            ]
            with self.assertWarnsRegex(
                BiopythonWarning,
                r"^gi\|6478867\|gb\|M37394\.2\|RATEGFR and "
                r"gi\|24657088\|ref\|NM_057410\.3\|: NG86 cannot",
            ):
                dn, ds = calculate_dn_ds_matrix(alignment)
            dn_list = []
            for i in dn.matrix:
                dn_list.extend(i)
            for dn_cal, dn_corr in zip(dn_list, dn_correct):
                self.assertAlmostEqual(dn_cal, dn_corr, places=4)
            ds_list = []
            for i in ds.matrix:
                ds_list.extend(i)
            for ds_cal, ds_corr in zip(ds_list, ds_correct):
                if math.isnan(ds_corr):
                    self.assertTrue(math.isnan(ds_cal))
                else:
                    self.assertAlmostEqual(ds_cal, ds_corr, places=4)
            # LWL85 method with user specified codon table
            dn_correct = [
                0,
                0.02040017274543761,
                0,
                0.6357565704110552,
                0.6350555099061804,
                0,
                0.6326332180170293,
                0.6235817405000689,
                0.046368959735469464,
                0,
                0.6475034783787625,
                0.6372033288345671,
                0.07344045228462681,
                0.07223785142164467,
                0,
                0.6399664487237698,
                0.6278036887068891,
                0.08310311966390273,
                0.08568698005598897,
                0.059944126284334445,
                0,
            ]
            ds_correct = [
                0,
                0.019580765877653315,
                0,
                2.031857057230179,
                2.0668216131397137,
                0,
                1.699660630564657,
                1.698605472271965,
                0.5209710723015657,
                0,
                1.8622121922473729,
                1.8344006980089567,
                0.5748202364140963,
                0.6201527130491078,
                0,
                2.3594491316933413,
                2.4291632003286447,
                0.8077681072185632,
                0.9491264436707163,
                0.7334848415191596,
                0,
            ]
            dn, ds = calculate_dn_ds_matrix(
                alignment,
                method="LWL85",
                codon_table=CodonTable.unambiguous_dna_by_id[3],
            )
            dn_list = []
            for i in dn.matrix:
                dn_list.extend(i)
            for dn_cal, dn_corr in zip(dn_list, dn_correct):
                self.assertAlmostEqual(dn_cal, dn_corr, places=4)
            ds_list = []
            for i in ds.matrix:
                ds_list.extend(i)
            for ds_cal, ds_corr in zip(ds_list, ds_correct):
                self.assertAlmostEqual(ds_cal, ds_corr, places=4)
            # YN00 method: the values are those of the yn00 program of PAML
            # 4.10.10, run with weighting = 1 on each pair. yn00 prints four decimal
            # places and stops iterating at a coarser tolerance, so they agree to
            # within 1e-4. This raised "ValueError: math domain error".
            dn_yn00 = [
                [0.0201],
                [0.5653, 0.5633],
                [0.5554, 0.5443, 0.0389],
                [0.5616, 0.5480, 0.0653, 0.0589],
                [0.5733, 0.5591, 0.0718, 0.0712, 0.0513],
            ]
            ds_yn00 = [
                [0.0208],
                [4.9068, 4.9042],
                [4.8692, 4.8612, 0.6970],
                [4.9004, 4.8908, 0.6427, 0.8678],
                [4.9226, 4.9138, 0.9766, 2.6007, 0.8877],
            ]
            dn, ds = calculate_dn_ds_matrix(alignment, method="YN00")
            for i, (dn_row, ds_row) in enumerate(zip(dn_yn00, ds_yn00), 1):
                for j, (dn_corr, ds_corr) in enumerate(zip(dn_row, ds_row)):
                    self.assertAlmostEqual(dn[i, j], dn_corr, delta=1e-4)
                    self.assertAlmostEqual(ds[i, j], ds_corr, delta=1e-4)
        finally:
            nucleotide_records.close()


class Test_MK(unittest.TestCase):
    def test_mk(self):
        aligner = CodonAligner()
        nucleotide_records = SeqIO.index(
            support.DATA / "codonalign" / "drosophila.fasta", "fasta"
        )
        protein_alignment = Align.read(
            support.DATA / "codonalign" / "adh.aln", "clustal"
        )
        self.assertEqual(len(protein_alignment.sequences), 27)
        try:
            codon_alignments = []
            for protein_record in protein_alignment.sequences:
                nucleotide_record = nucleotide_records[protein_record.id]
                self.assertEqual(nucleotide_record.id, protein_record.id)
                alignments = aligner.align(protein_record, nucleotide_record)
                self.assertEqual(len(alignments), 1)
                alignment = next(alignments)
                self.assertTrue(
                    np.array_equal(
                        alignment.coordinates, np.array([[0, 256], [0, 768]])
                    )
                )
                codon_alignments.append(alignment)
            alignment = protein_alignment.mapall(codon_alignments)
        finally:
            nucleotide_records.close()

        unique_species = [
            "Drosophila simulans",
            "Drosophila yakuba",
            "D.melanogaster",
        ]
        species = []
        for record in alignment.sequences:
            description = record.description
            for s in unique_species:
                if s in description:
                    break
            else:
                self.fail(f"Failed to find species for {description}")
            species.append(s)
        pvalue = mktest(alignment, species)
        # The contingency table is [syn_fix, nonsyn_fix, syn_poly,
        # nonsyn_poly] = [18, 7, 38, 1].  Recomputed independently of
        # Bio.Align.analysis: the minimum spanning tree over the codons at
        # each site was found with Kruskal's algorithm, cross checked against
        # an exhaustive enumeration of every spanning tree wherever a site had
        # at most five distinct codons, and the p value follows from
        # G = 2 sum(O ln(O/E)) against a chi-square distribution with one
        # degree of freedom, whose upper tail probability is erfc(sqrt(G/2)).
        # The value before the _prim fix was 0.0020645725725430097, from an
        # inflated table with extra substitutions at every site with three or
        # more distinct codons.
        self.assertAlmostEqual(pvalue, 0.0023196627124160174)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
