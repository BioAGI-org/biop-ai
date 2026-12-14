# Copyright 2022 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Align.bed module."""

import tempfile
import unittest
from io import StringIO

import align_tests_common
import numpy as np
import support

from Bio import Align
from Bio.Align import Alignment
from Bio.Seq import Seq


class TestAlign_dna_rna(unittest.TestCase):
    # The BED file dna_rna.bed was generated using this command:
    # pslToBed dna_rna.psl dna_rna.bed

    def setUp(self):
        dna_dict, self.rna = align_tests_common.load_blat_dna_rna()
        self.dna = Seq(dna_dict, length=198295559)  # hg38 chr3

    def check_alignments(self, alignments):
        expected = [
            (
                "NR_046654.1",
                1000.0,
                (2, 1711),
                [
                    [42530895, 42530958, 42532020, 42532095, 42532563, 42532606],
                    [181, 118, 118, 43, 43, 0],
                ],
                (181, 175, 6, 1530),
            ),
            (
                "NR_046654.1_modified",
                978.0,
                (2, 1711),
                [
                    [
                        42530895,
                        42530922,
                        42530958,
                        42532020,
                        42532037,
                        42532039,
                        42532095,
                        42532563,
                        42532606,
                    ],
                    [179, 152, 116, 116, 99, 99, 43, 43, 0],
                ],
                (179, 0, 0, 1532),
            ),
            (
                "NR_111921.1",
                1000.0,
                (2, 5407),
                [
                    [48663767, 48663813, 48665640, 48665722, 48669098, 48669174],
                    [0, 46, 46, 128, 128, 204],
                ],
                (204, 165, 39, 5203),
            ),
            (
                "NR_111921.1_modified",
                972.0,
                (2, 5407),
                [
                    [
                        48663767,
                        48663795,
                        48663796,
                        48663813,
                        48665640,
                        48665716,
                        48665722,
                        48669098,
                        48669174,
                    ],
                    [0, 28, 28, 45, 45, 121, 127, 127, 203],
                ],
                (203, 0, 0, 5204),
            ),
        ]
        for query_id, score, shape, coords, counts_tuple in expected:
            alignment = next(alignments)
            self.assertEqual(alignment.target.id, "chr3")
            self.assertEqual(alignment.query.id, query_id)
            self.assertEqual(alignment.score, score)
            self.assertEqual(alignment.shape, shape)
            self.assertTrue(np.array_equal(alignment.coordinates, np.array(coords)))
            # BED does not retain insertions in the modified RNA sequences,
            # so the original RNA cannot be attached to those rows.
            if not query_id.endswith("_modified"):
                alignment.target.seq = self.dna
                alignment.query.seq = self.rna[query_id]
                self.assertEqual(alignment.substitutions.alphabet, "ACGTacgt")
            align_tests_common.assert_counts_summary(self, alignment, *counts_tuple)
        self.assertRaises(StopIteration, next, alignments)

    def test_reading(self):
        """Test parsing dna_rna.bed."""
        path = support.DATA / "Blat" / "dna_rna.bed"
        align_tests_common.assert_parse_lifecycle(
            self, path, "bed", self.check_alignments, check_tempfile=True
        )

    def test_writing(self):
        """Test writing the alignments in dna_rna.bed."""
        path = support.DATA / "Blat" / "dna_rna.bed"
        with open(path) as stream:
            original_data = stream.read()
        stream = StringIO()
        with Align.parse(path, "bed") as alignments:
            n = Align.write(alignments, stream, "bed")
        self.assertEqual(n, 4)
        self.assertEqual(original_data, stream.getvalue())


class _BlatBedTests(unittest.TestCase):
    def check_blocks(self, path, records):
        """Compare all mapped blocks with the BED12 source, including reverse hits."""
        for row, (line, record) in enumerate(
            zip(path.read_text().splitlines(), records, strict=True), start=1
        ):
            with self.subTest(row=row):
                fields = line.split("\t")
                start, end = map(int, fields[1:3])
                sizes = [int(x) for x in fields[10].rstrip(",").split(",")]
                offsets = [int(x) for x in fields[11].rstrip(",").split(",")]
                blocks = [
                    [start + offset, start + offset + size]
                    for offset, size in zip(offsets, sizes, strict=True)
                ]
                self.assertEqual(len(record), 2)
                self.assertEqual(record.aligned[0].tolist(), blocks)
                self.assertEqual(record.query.id, fields[3])
                self.assertEqual(record.target.id, fields[0])
                self.assertEqual(record.score, float(fields[4]))
                length = sum(sizes)
                bounds = [0, length] if fields[5] == "+" else [length, 0]
                self.assertEqual(record.coordinates[1, [0, -1]].tolist(), bounds)
                counts = record.counts()
                self.assertEqual(counts.aligned, length)
                self.assertEqual(counts.gaps, end - start - length)

    def check_writing(self, dataset, expected_count):
        path = support.DATA / "Blat" / f"psl_{dataset}.bed"
        with open(path) as stream:
            original_data = stream.read()
        stream = StringIO()
        with Align.parse(path, "bed") as alignments:
            n = Align.write(alignments, stream, "bed")
        self.assertEqual(n, expected_count)
        self.assertEqual(original_data, stream.getvalue())


class TestAlign_dna(_BlatBedTests):
    def check_reading(self, dataset, expected_count, first_expected, last_expected):
        path = support.DATA / "Blat" / f"psl_{dataset}.bed"
        with Align.parse(path, "bed") as alignments:
            records = list(alignments)
        self.check_blocks(path, records)
        self.assertEqual(len(records), expected_count)
        first = records[0]
        self.assertEqual((first.target.id, first.query.id, first.score), first_expected)
        last = records[-1]
        self.assertEqual((last.target.id, last.query.id), last_expected)

    def test_reading_psl_34_001(self):
        """Test parsing psl_34_001.bed."""
        self.check_reading(
            "34_001", 22, ("chr4", "hg19_dna", 1000.0), ("chr1", "hg19_dna")
        )

    def test_writing_psl_34_001(self):
        """Test writing the alignments in psl_34_001.bed."""
        self.check_writing("34_001", 22)

    def test_reading_psl_34_003(self):
        """Test parsing psl_34_003.bed."""
        self.check_reading(
            "34_003", 3, ("chr4", "hg18_dna", 1000.0), ("chr2", "hg18_dna")
        )

    def test_writing_psl_34_003(self):
        """Test writing the alignments in psl_34_003.bed."""
        self.check_writing("34_003", 3)

    def test_reading_psl_34_004(self):
        """Test parsing psl_34_004.bed."""
        self.check_reading(
            "34_004", 19, ("chr9", "hg19_dna", 854.0), ("chr1", "hg19_dna")
        )

    def test_writing_psl_34_004(self):
        """Test writing the alignments in psl_34_004.bed."""
        self.check_writing("34_004", 19)

    def test_reading_psl_34_005(self):
        """Test parsing psl_34_005.bed."""
        self.check_reading(
            "34_005", 22, ("chr4", "hg19_dna", 1000.0), ("chr1", "hg19_dna")
        )

    def test_writing_psl_34_005(self):
        """Test writing the alignments in psl_34_005.bed."""
        self.check_writing("34_005", 22)


class TestAlign_dnax_prot(_BlatBedTests):
    def test_reading_psl_35_001(self):
        """Test parsing psl_35_001.bed."""
        path = support.DATA / "Blat" / "psl_35_001.bed"
        with Align.parse(path, "bed") as alignments:
            records = list(alignments)
        self.check_blocks(path, records)
        self.assertEqual(len(records), 8)
        self.assertEqual(
            (records[0].target.id, records[0].query.id, records[0].score),
            ("chr13", "CAG33136.1", 1000.0),
        )
        self.assertEqual(
            (records[-1].target.id, records[-1].query.id),
            ("chr4", "CAG33136.1"),
        )

    def test_writing_psl_35_001(self):
        """Test writing the alignments in psl_35_001.bed."""
        self.check_writing("35_001", 8)

    def test_reading_psl_35_002(self):
        """Test parsing psl_35_002.bed."""
        path = support.DATA / "Blat" / "psl_35_002.bed"
        with Align.parse(path, "bed") as alignments:
            records = list(alignments)
        self.check_blocks(path, records)
        self.assertEqual(len(records), 3)
        self.assertEqual(
            (records[0].target.id, records[0].query.id, records[0].score),
            ("KI537979", "CAG33136.1", 972.0),
        )
        self.assertEqual(records[2].target.id, "KI537194")
        # Third record is on the reverse strand of the query relative to target.
        self.assertGreater(records[2].coordinates[1, 0], records[2].coordinates[1, -1])

    def test_writing_psl_35_002(self):
        """Test writing the alignments in psl_35_002.bed."""
        self.check_writing("35_002", 3)


class TestAlign_bed12(unittest.TestCase):
    def test_reading(self):
        """Test parsing alignments in file formats BED3 through BED12."""
        for bedN in (3, 4, 5, 6, 7, 8, 9, 12):
            filename = f"bed{bedN}.bed"
            path = support.DATA / "Blat" / filename
            with self.subTest(bedN=bedN):
                with Align.parse(path, "bed") as alignments:
                    records = list(alignments)
                self.assertEqual(len(records), 2)
                aln0, aln1 = records
                self.assertEqual(aln0.target.id, "chr22")
                self.assertEqual(aln1.target.id, "chr22")
                if bedN == 12:
                    self.assertTrue(
                        np.array_equal(
                            aln0.coordinates,
                            np.array([[1000, 1567, 4512, 5000], [0, 567, 567, 1055]]),
                        )
                    )
                    self.assertTrue(
                        np.array_equal(
                            aln1.coordinates,
                            np.array([[2000, 2433, 5601, 6000], [832, 399, 399, 0]]),
                        )
                    )
                else:
                    self.assertTrue(
                        np.array_equal(
                            aln0.coordinates, np.array([[1000, 5000], [0, 4000]])
                        )
                    )
                    if bedN >= 6:
                        self.assertTrue(
                            np.array_equal(
                                aln1.coordinates, np.array([[2000, 6000], [4000, 0]])
                            )
                        )
                    else:
                        self.assertTrue(
                            np.array_equal(
                                aln1.coordinates, np.array([[2000, 6000], [0, 4000]])
                            )
                        )
                if bedN >= 4:
                    self.assertEqual(aln0.query.id, "mRNA1")
                    self.assertEqual(aln1.query.id, "mRNA2")
                if bedN >= 5:
                    self.assertEqual(aln0.score, 960.0)
                    self.assertEqual(aln1.score, 900.0)
                if bedN >= 7:
                    self.assertEqual(aln0.thickStart, 1200)
                    self.assertEqual(aln1.thickStart, 2300)
                if bedN >= 8:
                    self.assertEqual(aln0.thickEnd, 4900)
                    self.assertEqual(aln1.thickEnd, 5960)
                if bedN >= 9:
                    self.assertEqual(aln0.itemRgb, "255,0,0")
                    self.assertEqual(aln1.itemRgb, "0,255,0")

    def test_writing(self):
        """Test writing the alignments in bed12.bed as BED3 through BED12."""
        for bedN in (3, 4, 5, 6, 7, 8, 9, 12):
            filename = f"bed{bedN}.bed"
            path = support.DATA / "Blat" / filename
            with open(path) as stream:
                original_data = stream.read()
            stream = StringIO()
            with Align.parse(path, "bed") as alignments:
                n = Align.write(alignments, stream, "bed", bedN=bedN)
            self.assertEqual(n, 2, msg=filename)
            self.assertEqual(original_data, stream.getvalue(), msg=filename)


class TestAlign_strand(unittest.TestCase):
    def test_format(self):
        """Test alignment with the target on the opposite strand."""
        sequences = ["AACAGCAGCGTGTCG", "CAGCTAGCGAA"]
        coordinates = np.array(
            [[0, 2, 2, 3, 4, 6, 6, 9, 10, 12, 15], [11, 11, 9, 8, 8, 6, 5, 2, 2, 0, 0]]
        )
        alignment = Alignment(sequences, coordinates)
        alignment.score = 8
        line = "target\t2\t12\tquery\t8\t-\t2\t12\t0\t4\t1,2,3,2,\t0,2,4,8,\n"
        self.assertEqual(format(alignment, "bed"), line)
        alignment.coordinates = alignment.coordinates[:, ::-1]
        self.assertEqual(format(alignment, "bed"), line)
        alignment.coordinates = alignment.coordinates[:, ::-1]
        rc_line = "target\t3\t13\tquery\t0\t-\t3\t13\t0\t4\t2,3,2,1,\t0,3,6,9,\n"
        alignment = alignment.reverse_complement()
        self.assertEqual(format(alignment, "bed"), rc_line)
        alignment.coordinates = alignment.coordinates[:, ::-1]
        self.assertEqual(format(alignment, "bed"), rc_line)


class TestAlign_inverse_indices(unittest.TestCase):
    def test_unknown_target_length(self):
        """Test inverse_indices when BED leaves the target length unknown."""
        stream = StringIO("chr1\t100\t110\tread1\t0\t+\n")
        alignment = next(Align.parse(stream, "bed"))
        with self.assertRaisesRegex(ValueError, "length of a sequence is unknown"):
            alignment.inverse_indices
        alignment.sequences[0] = Seq(None, length=200)
        inverse_indices = alignment.inverse_indices
        self.assertEqual(inverse_indices[0][99], -1)
        self.assertEqual(inverse_indices[0][100], 0)
        self.assertEqual(inverse_indices[1].tolist(), list(range(10)))


class TestAlign_searching(unittest.TestCase):
    path = support.DATA / "Blat" / "bigbedtest.bed"

    def check_alignments(self, alignments):
        expected = [
            ("chr1", "name1", 1.0, [[10, 100], [0, 90]]),
            ("chr1", "name2", 2.0, [[29, 39], [10, 0]]),
            ("chr1", "name3", 3.0, [[200, 300], [0, 100]]),
            ("chr2", "name4", 6.0, [[50, 50], [0, 0]]),
            ("chr2", "name5", 4.0, [[100, 110], [0, 10]]),
            ("chr2", "name6", 5.0, [[200, 210], [0, 10]]),
            ("chr2", "name7", 6.0, [[220, 220], [0, 0]]),
            ("chr3", "name8", 7.0, [[0, 0], [0, 0]]),
        ]
        records = list(alignments)
        self.assertEqual(len(records), len(expected))
        for rec, (chrom, name, score, coords) in zip(records, expected):
            self.assertEqual(
                (rec.target.id, rec.query.id, rec.score), (chrom, name, score)
            )
            self.assertTrue(np.array_equal(rec.coordinates, np.array(coords)))

    def test_reading(self):
        """Test reading bigbedtest.bed."""
        with Align.parse(self.path, "bed") as alignments:
            self.check_alignments(alignments)

    def test_writing(self):
        """Test writing bigbedtest.bed."""
        with tempfile.TemporaryFile("w+t") as output:
            with Align.parse(self.path, "bed") as alignments:
                Align.write(alignments, output, "bed", bedN=6)
            output.seek(0)
            with Align.parse(output, "bed") as alignments:
                self.check_alignments(alignments)


class TestAlign_bad_block_sizes(unittest.TestCase):
    def test_negative_block_size(self):
        """Test that a negative block size raises ValueError."""
        line = "chr1\t100\t106\tq1\t0\t+\t100\t106\t0\t2\t5,-2,\t0,8,\n"
        with self.assertRaisesRegex(ValueError, "Negative block size -2"):
            next(Align.parse(StringIO(line), "bed"))


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
