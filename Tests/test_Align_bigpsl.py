# Copyright 2022 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Align.bigpsl module."""

import struct
import tempfile
import unittest
import zlib
from io import BytesIO

import align_tests_common
import support

from Bio import Align
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqFeature import BeforePosition
from Bio.SeqFeature import ExactPosition
from Bio.SeqFeature import SeqFeature
from Bio.SeqFeature import SimpleLocation

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align.bigpsl."
    ) from None


class TestAlign_declaration(unittest.TestCase):
    def test_declaration(self):
        with open(support.DATA / "Blat" / "bigPsl.as") as stream:
            declaration = stream.read()
        self.assertEqual(str(Align.bigpsl.declaration), declaration)


class TestAlign_dna_rna(unittest.TestCase):
    # The bigPsl file dna_rna.psl.bb was generated using these commands:
    # pslToBigPsl dna_rna.psl stdout | sort -k1,1 -k2,2n > dna_rna.bigPslInput
    # bedToBigBed -type=bed12+13 -tab -as=bigPsl.as dna_rna.bigPslInput hg38.chrom.sizes dna_rna.psl.bb

    path = support.DATA / "Blat" / "dna_rna.psl.bb"

    def setUp(self):
        self.dna, self.rna = align_tests_common.load_blat_dna_rna()

    def test_reading(self):
        """Test parsing dna_rna.psl.bb."""
        align_tests_common.assert_parse_lifecycle(
            self, self.path, "bigpsl", self.check_alignments
        )

    def test_writing(self):
        """Test writing dna_rna.psl.bb."""
        with tempfile.TemporaryFile() as output:
            with Align.parse(self.path, "bigpsl") as alignments:
                Align.write(alignments, output, "bigpsl")
            output.flush()
            output.seek(0)
            with Align.parse(output, "bigpsl") as alignments:
                self.check_alignments(alignments)

    def check_alignments(self, alignments):
        self.assertEqual(alignments.declaration, Align.bigpsl.declaration)
        self.assertEqual(
            [(t.id, len(t)) for t in alignments.targets], [("chr3", 198295559)]
        )
        self.assertEqual(len(alignments), 4)
        with Align.parse(support.DATA / "Blat" / "dna_rna.psl", "psl") as ref_stream:
            ref_records = list(ref_stream)
        bb_records = list(alignments)
        self.assertEqual(len(bb_records), len(ref_records))
        for idx, (bb_aln, ref_aln) in enumerate(zip(bb_records, ref_records)):
            align_tests_common.assert_psl_alignment_equal(
                self, bb_aln, ref_aln, msg=f"dna_rna[{idx}]"
            )
            self.assertEqual(bb_aln.score, 1000)
            self.assertEqual(bb_aln.itemRgb, "0")
            self.assertEqual(bb_aln.thickStart, int(bb_aln.coordinates[0, 0]))
            self.assertEqual(bb_aln.thickEnd, int(bb_aln.coordinates[0, -1]))
            bb_aln.target.seq = Seq(self.dna, length=len(bb_aln.target))
            bb_aln.query.seq = self.rna[bb_aln.query.id]
            subst = bb_aln.substitutions
            self.assertEqual(subst.alphabet, "ACGTacgt")
            self.assertEqual(sum(subst[c, c] for c in subst.alphabet), bb_aln.matches)


class TestAlign_dna(unittest.TestCase):
    def check_dataset(self, dataset, expected_count):
        bb_path = support.DATA / "Blat" / f"psl_{dataset}.psl.bb"
        psl_path = support.DATA / "Blat" / f"psl_{dataset}.psl"
        with Align.parse(psl_path, "psl") as ref_stream:
            ref_records = sorted(ref_stream, key=align_tests_common.alignment_sort_key)

        def check(alignments):
            self.assertEqual(alignments.declaration, Align.bigpsl.declaration)
            self.assertEqual(len(alignments), expected_count)
            bb_records = list(alignments)
            self.assertEqual(len(bb_records), expected_count)
            # bigPsl files are sorted by (chrom, chromStart).
            sorted_bb = sorted(bb_records, key=align_tests_common.alignment_sort_key)
            for idx, (bb_aln, ref_aln) in enumerate(zip(sorted_bb, ref_records)):
                align_tests_common.assert_psl_alignment_equal(
                    self, bb_aln, ref_aln, msg=f"psl_{dataset}[{idx}]"
                )
                self.assertEqual(bb_aln.score, 1000)
                self.assertEqual(bb_aln.itemRgb, "0")

        with Align.parse(bb_path, "bigpsl") as alignments:
            check(alignments)
        with tempfile.TemporaryFile() as output:
            with Align.parse(bb_path, "bigpsl") as alignments:
                Align.write(alignments, output, "bigpsl")
            output.flush()
            output.seek(0)
            with Align.parse(output, "bigpsl") as alignments:
                check(alignments)

    def test_psl_34_001(self):
        """Test reading and writing psl_34_001.psl.bb."""
        self.check_dataset("34_001", 22)

    def test_psl_34_003(self):
        """Test reading and writing psl_34_003.psl.bb."""
        self.check_dataset("34_003", 3)

    def test_psl_34_004(self):
        """Test reading and writing psl_34_004.psl.bb."""
        self.check_dataset("34_004", 19)

    def test_psl_34_005(self):
        """Test reading and writing psl_34_005.psl.bb."""
        self.check_dataset("34_005", 22)


class TestAlign_dnax_prot(unittest.TestCase):
    def test_psl_35_001(self):
        """Test reading and writing psl_35_001.psl.bb."""
        bb_path = support.DATA / "Blat" / "psl_35_001.psl.bb"
        psl_path = support.DATA / "Blat" / "psl_35_001.psl"
        with Align.parse(psl_path, "psl") as ref_stream:
            ref_records = sorted(ref_stream, key=align_tests_common.alignment_sort_key)

        def check(alignments):
            self.assertEqual(alignments.declaration, Align.bigpsl.declaration)
            self.assertEqual(len(alignments), 8)
            bb_records = sorted(alignments, key=align_tests_common.alignment_sort_key)
            for idx, (bb_aln, ref_aln) in enumerate(zip(bb_records, ref_records)):
                align_tests_common.assert_psl_alignment_equal(
                    self, bb_aln, ref_aln, msg=f"psl_35_001[{idx}]"
                )

        with Align.parse(bb_path, "bigpsl") as alignments:
            check(alignments)
        with tempfile.TemporaryFile() as output:
            with Align.parse(bb_path, "bigpsl") as alignments:
                Align.write(alignments, output, "bigpsl")
            output.flush()
            output.seek(0)
            with Align.parse(output, "bigpsl") as alignments:
                check(alignments)

    def test_psl_35_002(self):
        """Test reading and writing psl_35_002.psl.bb (with fa=True)."""
        # psl_35_002.psl.bb excludes KI538594 (negative gap) and embeds query FASTA.
        bb_path = support.DATA / "Blat" / "psl_35_002.psl.bb"
        psl_path = support.DATA / "Blat" / "psl_35_002.psl"
        protein = SeqIO.read(support.DATA / "Blat" / "CAG33136.1.fasta", "fasta")
        with Align.parse(psl_path, "psl") as ref_stream:
            ref_records = sorted(
                (a for a in ref_stream if a.target.id != "KI538594"),
                key=align_tests_common.alignment_sort_key,
            )

        def check(alignments):
            self.assertEqual(alignments.declaration, Align.bigpsl.declaration)
            self.assertEqual(len(alignments), 2)
            bb_records = sorted(alignments, key=align_tests_common.alignment_sort_key)
            for idx, (bb_aln, ref_aln) in enumerate(zip(bb_records, ref_records)):
                align_tests_common.assert_psl_alignment_equal(
                    self, bb_aln, ref_aln, msg=f"psl_35_002[{idx}]"
                )
                self.assertEqual(bb_aln.query.seq, protein.seq)

        with Align.parse(bb_path, "bigpsl") as alignments:
            check(alignments)
        with tempfile.TemporaryFile() as output:
            with Align.parse(bb_path, "bigpsl") as alignments:
                Align.write(alignments, output, "bigpsl", fa=True)
            output.flush()
            output.seek(0)
            with Align.parse(output, "bigpsl") as alignments:
                check(alignments)


class TestAlign_bigpsl(unittest.TestCase):
    # The bigPsl file bigPsl.bb was generated from the UCSC example files using:
    # pslToBigPsl bigPsl.psl -cds=bigPsl.cds stdout | sort -k1,1 -k2,2n > bigPsl.txt
    # bedToBigBed -as=bigPsl.as -type=bed12+13 -tab bigPsl.txt hg38.chrom.sizes bigPsl.bb

    path = support.DATA / "Blat" / "bigPsl.bb"

    def check_alignments(self, alignments):
        self.assertEqual(alignments.declaration, Align.bigpsl.declaration)
        self.assertEqual(
            [(t.id, len(t)) for t in alignments.targets], [("chr1", 248956422)]
        )
        self.assertEqual(len(alignments), 100)
        records = list(alignments)
        self.assertEqual(len(records), 100)
        # Aggregate invariants across all 100 alignments
        for rec in records:
            self.assertEqual(rec.target.id, "chr1")
            self.assertEqual(len(rec.target.seq), 248956422)
            self.assertEqual(rec.score, 1000)
            self.assertEqual(rec.itemRgb, "0")
        self.assertEqual(sum(1 for rec in records if rec.query.features), 15)
        # Representative records: ExactPosition CDS and BeforePosition CDS
        rec0 = records[0]
        self.assertEqual(rec0.query.id, "mAM992877")
        self.assertEqual(
            (rec0.matches, rec0.misMatches, rec0.repMatches, rec0.nCount),
            (1579, 25, 0, 0),
        )
        self.assertEqual((rec0.thickStart, rec0.thickEnd), (12622, 13259))
        self.assertTrue(
            np.array_equal(
                rec0.coordinates,
                np.array(
                    [
                        [11873, 12227, 12612, 12721, 13220, 14361],
                        [0, 354, 354, 463, 463, 1604],
                    ]
                ),
            )
        )
        self.assertEqual(
            rec0.query.features,
            [
                SeqFeature(
                    SimpleLocation(ExactPosition(364), ExactPosition(502), strand=1),
                    type="CDS",
                )
            ],
        )
        align_tests_common.assert_counts_summary(self, rec0, 1604, 0, 0, 884)
        rec1 = records[1]
        self.assertEqual(rec1.query.id, "mAM992881")
        self.assertEqual(
            rec1.query.features,
            [
                SeqFeature(
                    SimpleLocation(ExactPosition(382), ExactPosition(718), strand=1),
                    type="CDS",
                )
            ],
        )
        rec9 = records[9]
        self.assertEqual(rec9.query.id, "mAM992873")
        self.assertEqual(
            rec9.query.features,
            [
                SeqFeature(
                    SimpleLocation(BeforePosition(436), ExactPosition(706), strand=1),
                    type="CDS",
                )
            ],
        )
        return records

    def test_reading(self):
        """Test parsing bigPsl.bb."""
        with Align.parse(self.path, "bigpsl") as alignments:
            self.check_alignments(alignments)

    def test_writing(self):
        """Test writing bigPsl.bb with CDS features and verifying all 100 records."""
        with Align.parse(self.path, "bigpsl") as original_stream:
            original = list(original_stream)
        with tempfile.TemporaryFile() as output:
            with Align.parse(self.path, "bigpsl") as alignments:
                Align.write(alignments, output, "bigpsl", cds=True)
            output.flush()
            output.seek(0)
            with Align.parse(output, "bigpsl") as alignments:
                roundtripped = self.check_alignments(alignments)
        for idx, (orig, rt) in enumerate(zip(original, roundtripped)):
            align_tests_common.assert_psl_alignment_equal(
                self,
                orig,
                rt,
                check_bed_fields=True,
                check_features=True,
                msg=f"bigPsl.bb[{idx}]",
            )


class TestAlign_searching(align_tests_common.BigBedSearchTestsMixin, unittest.TestCase):
    search_path = support.DATA / "Blat" / "bigbedtest.psl.bb"
    search_fmt = "bigpsl"

    def test_search_chromosome(self):
        with Align.parse(self.search_path, self.search_fmt) as alignments:
            self.assertEqual(alignments.declaration, Align.bigpsl.declaration)
        super().test_search_chromosome()


class TestAlign_bad_block_sizes(unittest.TestCase):
    def test_negative_block_size(self):
        """Test that a negative block size raises ValueError."""
        # An item for chr1:11873-11879 whose blocks 5,-2 at 0,8 end at 11879,
        # and on the query at 0,5 end at 3.
        words = [
            "q", "1000", "+", "11873", "11879", "0", "2", "5,-2,", "0,8,",
            "0", "3", "+", "20", "0,5,", "", "", "248956422",
            "0", "0", "0", "0", "0",
        ]  # fmt: skip
        rest = "\t".join(words).encode() + b"\x00"
        path = support.DATA / "Blat" / "bigPsl.bb"
        with (
            Align.parse(path, "bigpsl") as alignments,
            self.assertRaisesRegex(ValueError, "Negative block size -2"),
        ):
            alignments._create_alignment(0, 11873, 11879, rest, 0, len(rest))


class TestAlign_chromId_not_in_index(unittest.TestCase):
    def test_chromId_not_in_index(self):
        """Test that an item whose chromId is not indexed raises ValueError."""
        # dna_rna.psl.bb has one chromosome, chr3, so its only chromId is 0.
        # The root of its R tree index (after the 48-byte index header, whose
        # offset is at byte 24 of the file header) is a leaf holding its one
        # compressed data block; the offset and size of the block are the
        # last 16 of the 4 + 32 bytes of the leaf. Give the first item of the
        # block chromId 7 and append the block, recompressed, to the file.
        with open(support.DATA / "Blat" / "dna_rna.psl.bb", "rb") as stream:
            data = bytearray(stream.read())
        (index_offset,) = struct.unpack_from("<Q", data, 24)
        offset, size = struct.unpack_from("<QQ", data, index_offset + 48 + 20)
        items = bytearray(zlib.decompress(data[offset : offset + size]))
        chromStart, chromEnd = struct.unpack_from("<II", items, 4)
        struct.pack_into("<I", items, 0, 7)
        block = zlib.compress(bytes(items))
        struct.pack_into("<QQ", data, index_offset + 48 + 20, len(data), len(block))
        data += block
        message = (
            f"The item at {chromStart}-{chromEnd} has chromId 7, which is not "
            "in the chromosome index (number of chromosomes: 1)"
        )
        with Align.parse(BytesIO(bytes(data)), "bigpsl") as alignments:
            with self.assertRaises(ValueError) as cm:
                next(alignments)
            self.assertEqual(str(cm.exception), message)
            with self.assertRaises(ValueError) as cm:
                next(alignments.search())
            self.assertEqual(str(cm.exception), message)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
