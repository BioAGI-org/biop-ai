# Copyright 2022 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Align.psl module."""

import unittest
from io import StringIO

import align_tests_common
import support

from Bio import Align
from Bio import SeqIO
from Bio.Align import Alignment
from Bio.Seq import Seq
from Bio.SeqFeature import CompoundLocation
from Bio.SeqFeature import ExactPosition
from Bio.SeqFeature import SimpleLocation
from Bio.SeqRecord import SeqRecord

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align.psl."
    ) from None


class TestAlign_dna_rna(unittest.TestCase):
    # The PSL file dna_rna.psl was generated using this command:
    # blat -mask=lower hg38.2bit rna.fa dna_rna.unsorted.psl
    # pslSort dirs dna_rna.psl . dna_rna.unsorted.psl

    def setUp(self):
        self.dna, self.rna = align_tests_common.load_blat_dna_rna()

    def test_reading(self):
        """Test parsing dna_rna.psl."""
        path = support.DATA / "Blat" / "dna_rna.psl"
        align_tests_common.assert_parse_lifecycle(
            self, path, "psl", self.check_alignments, check_tempfile=True
        )

    def check_alignments(self, alignments):
        self.assertEqual(alignments.metadata["psLayout version"], "3")
        expected = [
            (
                "NR_046654.1",
                181,
                (2, 1711),
                (175, 0, 6, 0),
                [
                    [42530895, 42530958, 42532020, 42532095, 42532563, 42532606],
                    [181, 118, 118, 43, 43, 0],
                ],
                (181, 175, 6, 1530),
            ),
            (
                "NR_046654.1_modified",
                190,
                (2, 1714),
                (172, 1, 6, 0),
                [
                    [
                        42530895,
                        42530922,
                        42530922,
                        42530958,
                        42532020,
                        42532037,
                        42532039,
                        42532095,
                        42532563,
                        42532606,
                    ],
                    [185, 158, 155, 119, 119, 102, 102, 46, 46, 3],
                ],
                (179, 172, 7, 1535),
            ),
            (
                "NR_111921.1",
                216,
                (2, 5407),
                (165, 0, 39, 0),
                [
                    [48663767, 48663813, 48665640, 48665722, 48669098, 48669174],
                    [0, 46, 46, 128, 128, 204],
                ],
                (204, 165, 39, 5203),
            ),
            (
                "NR_111921.1_modified",
                220,
                (2, 5409),
                (162, 2, 39, 0),
                [
                    [
                        48663767,
                        48663795,
                        48663796,
                        48663813,
                        48665640,
                        48665716,
                        48665716,
                        48665722,
                        48669098,
                        48669174,
                    ],
                    [3, 31, 31, 48, 48, 124, 126, 132, 132, 208],
                ],
                (203, 162, 41, 5206),
            ),
        ]
        for query_id, qlen, shape, stats, coords, counts_tuple in expected:
            alignment = next(alignments)
            self.assertEqual(alignment.target.id, "chr3")
            self.assertEqual(alignment.query.id, query_id)
            self.assertEqual(len(alignment.target.seq), 198295559)
            self.assertEqual(len(alignment.query.seq), qlen)
            self.assertEqual(alignment.shape, shape)
            self.assertEqual(
                (
                    alignment.matches,
                    alignment.misMatches,
                    alignment.repMatches,
                    alignment.nCount,
                ),
                stats,
            )
            self.assertTrue(np.array_equal(alignment.coordinates, np.array(coords)))
            alignment.target.seq = Seq(self.dna, length=len(alignment.target))
            alignment.query.seq = self.rna[alignment.query.id]
            subst = alignment.substitutions
            self.assertEqual(subst.alphabet, "ACGTacgt")
            matches = sum(subst[c, c] for c in subst.alphabet)
            rep_matches = sum(subst[c, c.swapcase()] for c in subst.alphabet)
            self.assertEqual(matches, alignment.matches)
            self.assertEqual(rep_matches, alignment.repMatches)
            align_tests_common.assert_counts_summary(self, alignment, *counts_tuple)
        self.assertRaises(StopIteration, next, alignments)

    def test_writing(self):
        """Test writing the alignments in dna_rna.psl."""
        path = support.DATA / "Blat" / "dna_rna.psl"
        with open(path) as stream:
            original_data = stream.read()
        stream = StringIO()
        with Align.parse(path, "psl") as alignments:
            n = Align.write(alignments, stream, "psl")
        self.assertEqual(n, 4)
        self.assertEqual(original_data, stream.getvalue())
        # Strip stats and attach sequences so the writer recalculates them.
        alignments = []
        with Align.parse(path, "psl") as original_alignments:
            for alignment in original_alignments:
                del alignment.matches
                del alignment.misMatches
                del alignment.repMatches
                del alignment.nCount
                alignment.target.seq = Seq(self.dna, length=len(alignment.target))
                alignment.query.seq = self.rna[alignment.sequences[1].id]
                alignments.append(alignment)
        stream = StringIO()
        n = Align.write(alignments, stream, "psl", mask="lower")
        self.assertEqual(n, 4)
        self.assertEqual(original_data, stream.getvalue())


class TestAlign_dna(unittest.TestCase):
    with SeqIO.parse(support.DATA / "Blat" / "fasta_34.fa", "fasta") as records:
        queries = {record.id: str(record.seq) for record in records}

    def check_psl_and_pslx(
        self, dataset, expected_count, first_expected, last_expected, *, has_header=True
    ):
        """Verify PSL and PSLX files parse identically and PSLX populates sequences."""
        with Align.parse(
            support.DATA / "Blat" / f"psl_{dataset}.psl", "psl"
        ) as psl_stream:
            if has_header:
                self.assertEqual(psl_stream.metadata["psLayout version"], "3")
            else:
                self.assertFalse(hasattr(psl_stream, "metadata"))
            psl_records = list(psl_stream)
        with Align.parse(
            support.DATA / "Blat" / f"pslx_{dataset}.pslx", "psl"
        ) as pslx_stream:
            if has_header:
                self.assertEqual(pslx_stream.metadata["psLayout version"], "3")
            else:
                self.assertFalse(hasattr(pslx_stream, "metadata"))
            pslx_records = list(pslx_stream)
        self.assertEqual(len(psl_records), expected_count)
        self.assertEqual(len(pslx_records), expected_count)
        for idx, (a_psl, a_pslx) in enumerate(zip(psl_records, pslx_records)):
            align_tests_common.assert_psl_alignment_equal(
                self, a_psl, a_pslx, msg=f"{dataset}[{idx}]"
            )
            # In PSLX, aligned query blocks match the reference FASTA sequence.
            expected_query = self.queries[a_pslx.query.id]
            self.assertEqual(len(a_pslx.query.seq), len(expected_query))
            self.assertGreater(len(a_pslx.target.seq.defined_ranges), 0)
            self.assertGreater(len(a_pslx.query.seq.defined_ranges), 0)
            for start, end in a_pslx.query.seq.defined_ranges:
                self.assertEqual(
                    str(a_pslx.query.seq[start:end]).upper(),
                    expected_query[start:end].upper(),
                )
        if expected_count > 0:
            first = psl_records[0]
            self.assertEqual(
                (first.target.id, first.query.id, first.matches, first.misMatches),
                first_expected,
            )
            last = psl_records[-1]
            self.assertEqual((last.target.id, last.query.id), last_expected)

    def check_writing(self, dataset, expected_count, *, header=True):
        path = support.DATA / "Blat" / f"psl_{dataset}.psl"
        with open(path) as stream:
            original_data = stream.read()
        stream = StringIO()
        with Align.parse(path, "psl") as alignments:
            n = Align.write(alignments, stream, "psl", header=header)
        self.assertEqual(n, expected_count)
        self.assertEqual(original_data, stream.getvalue())

    def test_reading_psl_34_001(self):
        """Test parsing psl_34_001.psl and pslx_34_001.pslx."""
        self.check_psl_and_pslx(
            "34_001", 22, ("chr4", "hg18_dna", 16, 0), ("chr1", "hg19_dna")
        )

    def test_writing_psl_34_001(self):
        """Test writing the alignments in psl_34_001.psl."""
        self.check_writing("34_001", 22)

    def test_reading_psl_34_002(self):
        """Test parsing empty psl_34_002.psl and pslx_34_002.pslx."""
        self.check_psl_and_pslx("34_002", 0, None, None)

    def test_writing_psl_34_002(self):
        """Test writing the alignments in psl_34_002.psl."""
        self.check_writing("34_002", 0)

    def test_reading_psl_34_003(self):
        """Test parsing psl_34_003.psl and pslx_34_003.pslx."""
        self.check_psl_and_pslx(
            "34_003", 3, ("chr4", "hg18_dna", 16, 0), ("chr2", "hg18_dna")
        )

    def test_writing_psl_34_003(self):
        """Test writing the alignments in psl_34_003.psl."""
        self.check_writing("34_003", 3)

    def test_reading_psl_34_004(self):
        """Test parsing psl_34_004.psl and pslx_34_004.pslx."""
        self.check_psl_and_pslx(
            "34_004", 19, ("chr9", "hg19_dna", 38, 3), ("chr1", "hg19_dna")
        )

    def test_writing_psl_34_004(self):
        """Test writing the alignments in psl_34_004.psl."""
        self.check_writing("34_004", 19)

    def test_reading_psl_34_005(self):
        """Test parsing headerless psl_34_005.psl and pslx_34_005.pslx."""
        self.check_psl_and_pslx(
            "34_005",
            22,
            ("chr4", "hg18_dna", 16, 0),
            ("chr1", "hg19_dna"),
            has_header=False,
        )

    def test_writing_psl_34_005(self):
        """Test writing the alignments in headerless psl_34_005.psl."""
        self.check_writing("34_005", 22, header=False)


class TestAlign_dnax_prot(unittest.TestCase):
    def check_protein_recalculation(self, dataset, dna_name, expected_count):
        """Round-trip write dnax-prot PSL and verify recalculated match counts."""
        path = support.DATA / "Blat" / f"psl_{dataset}.psl"
        with open(path) as stream:
            original_data = stream.read()
        stream = StringIO()
        with Align.parse(path, "psl") as alignments:
            n = Align.write(alignments, stream, "psl")
        self.assertEqual(n, expected_count)
        self.assertEqual(original_data, stream.getvalue())

        protein = SeqIO.read(support.DATA / "Blat" / "CAG33136.1.fasta", "fasta")
        protein_alignments = []
        with Align.parse(path, "psl") as alignments:
            for alignment in alignments:
                alignment.sequences[0].seq = align_tests_common.read_blat_dna(
                    dna_name, alignment.sequences[0]
                )
                self.assertEqual(alignment.sequences[1].id, protein.id)
                alignment.sequences[1].seq = protein.seq
                if alignment.coordinates[0, 0] > alignment.coordinates[0, -1]:
                    alignment.coordinates[0, :] = (
                        len(alignment.sequences[0].seq) - alignment.coordinates[0, :]
                    )
                    alignment.sequences[0].seq = alignment.sequences[
                        0
                    ].seq.reverse_complement()
                self.assertLess(
                    alignment.coordinates[1, 0], alignment.coordinates[1, -1]
                )
                aligned_dna = "".join(
                    str(alignment.sequences[0].seq[start:end])
                    for start, end in alignment.aligned[0]
                )
                aligned_protein = "".join(
                    str(alignment.sequences[1].seq[start:end])
                    for start, end in alignment.aligned[1]
                )
                translated = Seq(aligned_dna).translate()
                protein_seq = Seq(aligned_protein)
                records = [
                    SeqRecord(translated, id=alignment.sequences[0].id),
                    SeqRecord(protein_seq, id=alignment.sequences[1].id),
                ]
                coordinates = np.array([[0, len(translated)], [0, len(protein_seq)]])
                protein_alignments.append(Alignment(records, coordinates))

        stream = StringIO()
        n = Align.write(protein_alignments, stream, "psl", wildcard="X")
        self.assertEqual(n, expected_count)
        stream.seek(0)
        with Align.parse(path, "psl") as alignments:
            recalculated = list(Align.parse(stream, "psl"))
            for alignment, protein_alignment in zip(alignments, recalculated):
                self.assertEqual(alignment.matches, protein_alignment.matches)
                self.assertEqual(alignment.misMatches, protein_alignment.misMatches)
                self.assertEqual(alignment.repMatches, protein_alignment.repMatches)
                self.assertEqual(alignment.nCount, protein_alignment.nCount)

    def test_reading_psl_35_001(self):
        """Test parsing psl_35_001.psl and pslx_35_001.pslx."""
        with Align.parse(support.DATA / "Blat" / "psl_35_001.psl", "psl") as psl_stream:
            psl_records = list(psl_stream)
        with Align.parse(
            support.DATA / "Blat" / "pslx_35_001.pslx", "psl"
        ) as pslx_stream:
            pslx_records = list(pslx_stream)
        self.assertEqual(len(psl_records), 8)
        self.assertEqual(len(pslx_records), 8)
        for a_psl, a_pslx in zip(psl_records, pslx_records):
            align_tests_common.assert_psl_alignment_equal(self, a_psl, a_pslx)
            self.assertEqual(a_psl.query.id, "CAG33136.1")
            self.assertEqual(len(a_pslx.target.features), 1)
            self.assertEqual(a_pslx.target.features[0].type, "CDS")
        self.assertEqual(psl_records[0].target.id, "chr13")
        self.assertEqual(psl_records[0].matches, 52)
        self.assertEqual(psl_records[-1].target.id, "chr4")

    def test_writing_psl_35_001(self):
        """Test writing the alignments in psl_35_001.psl."""
        self.check_protein_recalculation("35_001", "hg38", 8)

    def test_reading_psl_35_002(self):
        """Test parsing psl_35_002.psl and pslx_35_002.pslx with CDS features."""
        dna = {}
        with SeqIO.parse(support.DATA / "Blat" / "balAcu1.fa", "fasta") as records:
            for record in records:
                name, start_end = record.id.split(":")
                start, end = (int(x) for x in start_end.split("-"))
                dna[name] = Seq({start: str(record.seq)}, length=end)
        for fmt in ("psl", "pslx"):
            path = support.DATA / "Blat" / f"{fmt}_35_002.{fmt}"
            with Align.parse(path, "psl") as alignments:
                self.assertEqual(alignments.metadata["psLayout version"], "3")
                records = list(alignments)
            self.assertEqual(len(records), 3)
            first = records[0]
            self.assertEqual(
                (first.target.id, first.query.id, first.matches, first.misMatches),
                ("KI537979", "CAG33136.1", 210, 3),
            )
            self.assertEqual(len(first.target.seq), 14052872)
            self.assertEqual(len(first.query.seq), 230)
            self.assertTrue(
                np.array_equal(
                    first.coordinates,
                    np.array(
                        [
                            [
                                9712654,
                                9712786,
                                9715941,
                                9716097,
                                9716445,
                                9716532,
                                9718374,
                                9718422,
                                9739264,
                                9739339,
                                9743706,
                                9743766,
                                9744511,
                                9744592,
                            ],
                            [
                                17,
                                61,
                                61,
                                113,
                                113,
                                142,
                                142,
                                158,
                                158,
                                183,
                                183,
                                203,
                                203,
                                230,
                            ],
                        ]
                    ),
                )
            )
            # Third record is on the reverse strand of the DNA target.
            self.assertGreater(
                records[2].coordinates[0, 0], records[2].coordinates[0, -1]
            )
            if fmt == "pslx":
                for rec in records:
                    self.assertEqual(len(rec.target.seq.defined_ranges), 0)
                    self.assertEqual(len(rec.target.features), 1)
                    feature = rec.target.features[0]
                    self.assertEqual(feature.type, "CDS")
                    cds = feature.extract(dna[rec.target.id]).translate()
                    self.assertEqual(feature.qualifiers["translation"][0], cds)
                self.assertEqual(
                    first.target.features[0].location,
                    CompoundLocation(
                        [
                            SimpleLocation(
                                ExactPosition(9712654), ExactPosition(9712786), strand=1
                            ),
                            SimpleLocation(
                                ExactPosition(9715941), ExactPosition(9716097), strand=1
                            ),
                            SimpleLocation(
                                ExactPosition(9716445), ExactPosition(9716532), strand=1
                            ),
                            SimpleLocation(
                                ExactPosition(9718374), ExactPosition(9718422), strand=1
                            ),
                            SimpleLocation(
                                ExactPosition(9739264), ExactPosition(9739339), strand=1
                            ),
                            SimpleLocation(
                                ExactPosition(9743706), ExactPosition(9743766), strand=1
                            ),
                            SimpleLocation(
                                ExactPosition(9744511), ExactPosition(9744592), strand=1
                            ),
                        ],
                        operator="join",
                    ),
                )

    def test_writing_psl_35_002(self):
        """Test writing the alignments in psl_35_002.psl."""
        self.check_protein_recalculation("35_002", "balAcu1", 3)


class TestAlign_strand(unittest.TestCase):
    def test_format(self):
        """Test alignment with the target on the opposite strand."""
        sequences = ["AACAGCAGCGTGTCG", "CAGCTAGCGAA"]
        coordinates = np.array(
            [[0, 2, 2, 3, 4, 6, 6, 9, 10, 12, 15], [11, 11, 9, 8, 8, 6, 5, 2, 2, 0, 0]]
        )
        alignment = Alignment(sequences, coordinates)
        alignment.score = 8
        line = "8\t0\t0\t0\t1\t1\t2\t2\t-\tquery\t11\t0\t9\ttarget\t15\t2\t12\t4\t1,2,3,2,\t2,3,6,9,\t2,4,6,10,\n"
        self.assertEqual(format(alignment, "psl"), line)
        alignment.coordinates = alignment.coordinates[:, ::-1]
        self.assertEqual(format(alignment, "psl"), line)
        alignment.coordinates = alignment.coordinates[:, ::-1]
        rc_line = "8\t0\t0\t0\t1\t1\t2\t2\t-\tquery\t11\t2\t11\ttarget\t15\t3\t13\t4\t2,3,2,1,\t0,2,6,8,\t3,6,9,12,\n"
        alignment = alignment.reverse_complement()
        self.assertEqual(format(alignment, "psl"), rc_line)
        alignment.coordinates = alignment.coordinates[:, ::-1]
        self.assertEqual(format(alignment, "psl"), rc_line)


class TestAlign_bad_block_sizes(unittest.TestCase):
    def test_negative_block_size(self):
        """Test that a negative block size raises ValueError."""
        # A positive block followed by a negative one; and a single negative
        # block, which used to read silently as reverse strand on both rows.
        mixed = (
            "5\t0\t0\t0\t0\t0\t0\t0\t+\tq\t10\t0\t3\tt\t10\t0\t3\t2\t5,-2,\t0,5,\t0,5,"
        )
        single = "5\t0\t0\t0\t0\t0\t0\t0\t+\tq\t10\t5\t3\tt\t10\t5\t3\t1\t-2,\t5,\t5,"
        for line in (
            mixed,
            mixed + "\tAAAAA,AA,\tAAAAA,AA,",
            single,
            single + "\tAA,\tAA,",
        ):
            with (
                self.subTest(line=line),
                self.assertRaisesRegex(ValueError, "Negative block size -2"),
            ):
                next(Align.parse(StringIO(line + "\n"), "psl"))

    def test_zero_block_size(self):
        """Test that zero-size blocks are dropped, as UCSC tools accept them."""
        # An empty block between two adjacent blocks used to be counted as a
        # query insertion; an empty first block was dropped on writing.
        middle = "20\t0\t0\t0\t0\t0\t0\t0\t+\tq\t30\t0\t20\tt\t30\t0\t20\t3\t10,0,10,\t0,10,10,\t0,10,10,"
        first = "10\t0\t0\t0\t0\t0\t0\t0\t+\tq\t30\t0\t10\tt\t30\t0\t10\t2\t0,10,\t0,0,\t0,0,"
        pslx = middle + "\tAAAAAAAAAA,,CCCCCCCCCC,\tAAAAAAAAAA,,CCCCCCCCCC,"
        for line, coordinates in (
            (middle, [[0, 10, 20], [0, 10, 20]]),
            (first, [[0, 10], [0, 10]]),
            (pslx, [[0, 10, 20], [0, 10, 20]]),
        ):
            with self.subTest(line=line):
                alignment = next(Align.parse(StringIO(line + "\n"), "psl"))
                self.assertEqual(alignment.coordinates.tolist(), coordinates)
                text = format(alignment, "psl")
                self.assertNotIn(",0,", text)
                alignment = next(Align.parse(StringIO(text), "psl"))
                self.assertEqual(alignment.coordinates.tolist(), coordinates)
        alignment = next(Align.parse(StringIO(pslx + "\n"), "psl"))
        self.assertEqual(alignment[0], "AAAAAAAAAACCCCCCCCCC")
        # Dropping this empty block merges two query insertions into one
        off_path = "20\t0\t0\t0\t2\t10\t1\t10\t+\tq\t40\t0\t30\tt\t40\t0\t30\t3\t10,0,10,\t0,15,20,\t0,10,20,"
        with self.assertRaisesRegex(ValueError, "Inconsistent qNumInsert found"):
            next(Align.parse(StringIO(off_path + "\n"), "psl"))
        empty = "0\t0\t0\t0\t0\t0\t0\t0\t+\tq\t30\t0\t0\tt\t30\t0\t0\t1\t0,\t0,\t0,"
        with self.assertRaisesRegex(ValueError, "No block of positive size"):
            next(Align.parse(StringIO(empty + "\n"), "psl"))


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
