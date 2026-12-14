# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for mapping pairwise alignments."""

import unittest

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align.Alignment.map."
    ) from None

import support

from Bio import Align
from Bio import SeqIO
from Bio.Align import Alignment
from Bio.Align import PairwiseAligner
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


def _make_aligner():
    aligner = PairwiseAligner()
    aligner.open_internal_gap_score = -1
    aligner.extend_internal_gap_score = -0.0
    aligner.match_score = +1
    aligner.mismatch_score = -1
    aligner.mode = "local"
    return aligner


class TestSimple(unittest.TestCase):
    aligner = _make_aligner()

    def test_simple_cases(self):
        # (name, chrom, transcript, seq, strand1, strand2, expected_coords, expected_psl)
        cases = [
            (
                "internal",
                "AAAAAAAAAAAAGGGGGGGCCCCCGGGGGGAAAAAAAAAA",
                "GGGGGGGCCCCCGGGGGGA",
                "GGCCCCCGGG",
                "+",
                "+",
                [[17, 27], [0, 10]],
                "10\t0\t0\t0\t0\t0\t0\t0\t+\tsequence\t10\t0\t10\tchromosome\t40\t17\t27\t1\t10,\t0,\t17,\n",
            ),
            (
                "left_overhang",
                "GGGCCCCCGGGGGGAAAAAAAAAA",
                "AGGGGGCCCCCGGGGGGA",
                "GGGGGCCCCCGGG",
                "+",
                "+",
                [[0, 11], [2, 13]],
                "11\t0\t0\t0\t0\t0\t0\t0\t+\tsequence\t13\t2\t13\tchromosome\t24\t0\t11\t1\t11,\t2,\t0,\n",
            ),
            (
                "right_overhang",
                "AAAAAAAAAAAAGGGGGGGCCCCCGGG",
                "GGGGGGGCCCCCGGGGGGA",
                "GGCCCCCGGGGG",
                "+",
                "+",
                [[17, 27], [0, 10]],
                "10\t0\t0\t0\t0\t0\t0\t0\t+\tsequence\t12\t0\t10\tchromosome\t27\t17\t27\t1\t10,\t0,\t17,\n",
            ),
            (
                "reverse_transcript",
                "AAAAAAAAAAAAGGGGGGGCCCCCGGGGGGAAAAAAAAAA",
                "TCCCCCCGGGGGCCCCCCC",
                "GGCCCCCGGG",
                "-",
                "-",
                [[17, 27], [0, 10]],
                "10\t0\t0\t0\t0\t0\t0\t0\t+\tsequence\t10\t0\t10\tchromosome\t40\t17\t27\t1\t10,\t0,\t17,\n",
            ),
            (
                "reverse_sequence",
                "AAAAAAAAAAAAGGGGGGGCCCCCGGGGGGAAAAAAAAAA",
                "GGGGGGGCCCCCGGGGGGA",
                "CCCGGGGGCC",
                "+",
                "-",
                [[17, 27], [10, 0]],
                "10\t0\t0\t0\t0\t0\t0\t0\t-\tsequence\t10\t0\t10\tchromosome\t40\t17\t27\t1\t10,\t0,\t17,\n",
            ),
            (
                "reverse_transcript_sequence",
                "AAAAAAAAAAAAGGGGGGGCCCCCGGGGGGAAAAAAAAAA",
                "TCCCCCCGGGGGCCCCCCC",
                "CCCGGGGGCC",
                "-",
                "+",
                [[17, 27], [10, 0]],
                "10\t0\t0\t0\t0\t0\t0\t0\t-\tsequence\t10\t0\t10\tchromosome\t40\t17\t27\t1\t10,\t0,\t17,\n",
            ),
        ]
        for name, chrom_s, trans_s, seq_s, s1, s2, coords, psl in cases:
            with self.subTest(name=name):
                chromosome = Seq(chrom_s)
                chromosome.id = "chromosome"
                transcript = Seq(trans_s)
                transcript.id = "transcript"
                sequence = Seq(seq_s)
                sequence.id = "sequence"
                aln1 = self.aligner.align(chromosome, transcript, strand=s1)[0]
                aln2 = self.aligner.align(transcript, sequence, strand=s2)[0]
                mapped = aln1.map(aln2)
                self.assertTrue(np.array_equal(mapped.coordinates, np.array(coords)))
                self.assertEqual(format(mapped, "psl"), psl)


class TestComplex(unittest.TestCase):
    aligner = _make_aligner()

    def test_complex_cases(self):
        cases = [
            (
                "case1",
                "GCCTACCGTATAACAATGGTTATAATACAAGGCGGTCATAATTAAAGGGAGTGCAGCAACGGCCTGCTCTCCAAAAAAACAGGTTTTATGAAAAGAAAGTGCATTAACTGTTAAAGCCGTCATATCGGTGGGTTCTGCCAGTCACCGGCATACGTCCTGGGACAAAGACTTTTTACTACAATGCCAGGCGGGAGAGTCACCCGCCGCGGTGTCGACCCAGGGGACAGCGGGAAGATGTCGTGGTTTCCTTGTCATTAACCAACTCCATCTTAAAAGCTCCTCTAGCCATGGCATGGTACGTTGCGCGCACCCTTTTATCGGTAAGGCGCGGTGACTCTCTCCCAAAACAGTGCCATAATGGTTCGCTTCCTACCTAAGGCACTTACGGCCAATTAATGCGCAAGCGAGCGGAAGGTCTAACAGGGCACCGAATTCGATTA",
                "GGAATTTTAGCAGCCAAAGGACGGATCCTCCAAGGGGCCCCAGCACAGCACATTTTTAACGCGAACTAAGCGGGAGCGCATGTGGGACAGTTGATCCCATCCGCCTCAAAATTTCTCGCAATATCGGTTGGGGCACAGGTCCACTTTACGAATTCATACCGTGGTAGAGACCTTTATTAGATAGATATGACTGTTTGATTGCGGCATAGTACGACGAAGCAAGGGGATGGACGTTTCGGTTGCATTCGACCGGGTTGGGTCGAAAAACAGGTTTTATGAAAAGAAAGTGCATTAACTGTTAAAGCCGTCATATCGGTGGGTTC",
                "TCCAAGGGGCCCCAGCACAGCACATTTTTAACGCGGGGACAGTTGATCCCATCCGCCTTTTACGAATTCATACCGTGGTAGGCGGCATAGTACGACGAAGCGGTTGGGTCGAAAAACAGGTTGCCGTCATATCGGTGGGTTC",
                (164, 12),
                "96\t10\t0\t0\t11\t36\t27\t294\t+\tsequence\t142\t0\t142\tchromosome\t440\t35\t435\t37\t2,6,1,5,4,3,4,1,6,2,2,2,1,1,2,6,3,2,1,4,3,3,3,2,1,2,2,10,3,1,2,1,3,6,2,1,3,\t0,2,8,12,17,21,24,28,29,35,41,43,45,46,47,49,55,58,63,67,71,81,84,87,90,95,99,108,118,121,122,124,125,129,136,138,139,\t35,43,52,53,63,78,83,88,95,129,131,135,139,141,144,148,155,248,250,251,257,302,306,315,317,318,320,339,359,366,403,408,414,417,423,429,432,\n",
            ),
            (
                "case2",
                "CTAATGCGCCTTGGTTTTGGCTTAACTAGAAGCAACCTGTAAGATTGCCAATTCTTCAGTCGAAGTAAATCTTCAATGTTTTGGACTCTTAGCGGATATGCGGCTGAGAAGTACGACATGTGTACATTCATACCTGCGTGACGGTCAGCCTCCCCCGGGACCTCATTGGGCGAATCTAGGTGTGATAATTGACACACTCTTGGTAAGAAGCACTCTTTACCCGATCTCCAAGTACCGACGCCAAGGCCAAGCTCTGCGATCTAAAGCTGCCGATCGTAGATCCAAGTCCTCAGCAAGCTCGCACGAATACGCAGTTCGAAGGCTGGGTGTTGTACGACGGTACGGTTGCTATAGCACTTTCGCGGTCTCGCTATTTTCAGTTTGACTCACCAGTCAGTATTGTCATCGACCAACTTGGAATAGTGTAACGCAGCGCTTGA",
                "CACCGGCGTCGGTACCAGAGGGCGTGAGTACCTTGTACTAGTACTCATTGGAATAATGCTCTTAGAAGTCATCTAAAAGTGACAACGCCTGTTTGGTTATGACGTTCACGACGCGTCTTAACAGACTAGCATTAGACCGACGGGTTGAGGCGTCTGGGTTGATACAGCCGTTTGCATCAGTGTATCTAACACTCTGAGGGATAATTGATGAACCGTGTTTTCCGATAGGTATGTACAGTACCACCACGCACGACTAAGGACCATTTTCTGCGTGCGACGGTTAAAATAACCTCAATCACT",
                "TCCCCTTCTAATGGAATCCCCCTCCGAAGGTCGCAGAAGCGGCCACGCCGGAGATACCAGTTCCACGCCTCAGGTTGGACTTGTCACACTTGTACGCGAT",
                (126, 66),
                "61\t6\t0\t0\t14\t32\t28\t260\t+\tsequence\t100\t0\t99\tchromosome\t440\t10\t337\t35\t2,2,1,2,1,1,4,1,2,1,1,1,2,2,3,2,3,1,1,4,2,2,2,3,2,1,2,1,2,3,3,2,1,1,3,\t0,3,6,7,9,10,11,21,22,24,27,28,29,35,37,42,44,49,50,52,57,61,63,68,74,76,77,79,82,84,87,90,94,95,96,\t10,35,37,53,63,74,81,124,127,132,133,135,137,139,146,151,154,157,167,183,194,197,210,212,216,222,231,235,285,301,305,323,325,328,334,\n",
            ),
        ]
        for name, chrom_s, trans_s, seq_s, (c1, c2), expected_psl in cases:
            with self.subTest(name=name):
                chromosome = Seq(chrom_s)
                chromosome.id = "chromosome"
                transcript = Seq(trans_s)
                transcript.id = "transcript"
                sequence = Seq(seq_s)
                sequence.id = "sequence"
                aln1 = self.aligner.align(chromosome, transcript)[0]
                self.assertEqual(aln1.coordinates.shape[1], c1)
                aln2 = self.aligner.align(transcript, sequence)[0]
                self.assertEqual(aln2.coordinates.shape[1], c2)
                mapped = aln1.map(aln2)
                self.assertEqual(format(mapped, "psl"), expected_psl)


class TestZeroGaps(unittest.TestCase):
    def test_zero_gap_cases(self):
        cases = [
            (
                (9, 9, 9),
                [[0, 3, 6, 9], [0, 3, 6, 9]],
                [[0, 9], [0, 9]],
                [[0, 3, 6, 9], [0, 3, 6, 9]],
            ),
            (
                (69, 69, 68),
                [[0, 69], [0, 69]],
                [[0, 24, 24, 69], [0, 24, 24, 69]],
                [[0, 24, 69], [0, 24, 69]],
            ),
            (
                (69, 69, 68),
                [[0, 69], [0, 69]],
                [[0, 24, 24, 69], [0, 24, 23, 68]],
                [[0, 24, 24, 69], [0, 24, 23, 68]],
            ),
            (
                (210, 210, 208),
                [[0, 210], [0, 210]],
                [[0, 18, 18, 102, 102, 210], [0, 18, 17, 101, 100, 208]],
                [[0, 18, 18, 102, 102, 210], [0, 18, 17, 101, 100, 208]],
            ),
            (
                (210, 210, 208),
                [[0, 210], [0, 210]],
                [[0, 51, 51, 210], [0, 51, 49, 208]],
                [[0, 51, 51, 210], [0, 51, 49, 208]],
            ),
        ]
        for (lg, lm, lt), coords1, coords2, expected in cases:
            with self.subTest(expected=expected):
                aln1 = Alignment(
                    [
                        SeqRecord(Seq(None, lg), id="genome"),
                        SeqRecord(Seq(None, lm), id="mRNA"),
                    ],
                    np.array(coords1),
                )
                aln2 = Alignment(
                    [
                        SeqRecord(Seq(None, lm), id="mRNA"),
                        SeqRecord(Seq(None, lt), id="tag"),
                    ],
                    np.array(coords2),
                )
                self.assertTrue(
                    np.array_equal(aln1.map(aln2).coordinates, np.array(expected))
                )


class TestLiftOver(unittest.TestCase):
    def _load_target_record(self, filename, length):
        record = SeqIO.read(support.DATA / "Blat" / filename, "fasta")
        _, start_end = record.id.split(":")
        start = int(start_end.split("-")[0])
        return SeqRecord(Seq({start: str(record.seq)}, length=length), id="chr1")

    def test_chimp(self):
        chain = Align.read(
            support.DATA / "Blat" / "panTro5ToPanTro6.over.chain", "chain"
        )
        alignment = Align.read(support.DATA / "Blat" / "est.panTro5.psl", "psl")
        self.assertEqual(chain.target.id, alignment.target.id)
        self.assertEqual(len(chain.target.seq), len(alignment.target.seq))
        chain = chain[::-1]
        est = SeqIO.read(support.DATA / "Blat" / "est.fa", "fasta")
        self.assertEqual(est.id, alignment.query.id)
        self.assertEqual(len(est.seq), len(alignment.query.seq))
        alignment.query = est.seq
        target_len = len(alignment.target.seq)
        alignment.target = self._load_target_record("panTro5.fa", target_len)

        orig_counts = alignment.counts()
        self.assertEqual((orig_counts.identities, orig_counts.mismatches), (311, 1))
        self.assertIn(
            "AGAGATTATTTTGCAGAGGATGATGGGGAGATGGTACCCAGAACGAGTCACACAGCAGGT",
            str(alignment),
        )

        lifted = chain.map(alignment)
        self.assertTrue(
            np.array_equal(
                lifted.coordinates,
                np.array(
                    [
                        [
                            111982717,
                            111982775,
                            111987921,
                            111988073,
                            112009200,
                            112009302,
                        ],
                        [32, 90, 90, 242, 242, 344],
                    ]
                ),
            )
        )
        lifted.target = self._load_target_record("panTro6.fa", target_len)
        lifted_counts = lifted.counts()
        self.assertEqual((lifted_counts.identities, lifted_counts.mismatches), (311, 1))
        self.assertIn(
            "chr1      111982717 AGAGATTATTTTGCAGAGGATGATGGGGAGATGGTACCCAGAACGAGTCACACAGCAGGT",
            str(lifted),
        )
        self.assertIn("chr1      112009297 ACATC 112009302", str(lifted))


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
