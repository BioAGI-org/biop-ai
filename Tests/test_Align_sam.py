# Copyright 2022 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Align.sam module."""

import re
import unittest
from io import StringIO

import support

from Bio import Align
from Bio import SeqIO
from Bio.Align import Alignment
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align.sam."
    ) from None


class TestAlign_dna_rna(unittest.TestCase):
    # The SAM file dna_rna.sam was generated using these commands:
    # twoBitToFa hg38.2bit stdout | samtools dict -a hg38 -s "Homo sapiens" | grep -v chrUn | grep -v alt | grep -v random > dna_rna.sam
    # psl2sam.pl dna_rna.psl >> dna_rna.sam
    # The CIGAR string was then edited to replace D by N for introns and H by S
    # where appropriate.
    # The alignment scores (AS tag) were copied from the BED file dna_rna.bed.

    EXPECTED = (
        {
            "shape": (2, 1711),
            "score": 1000,
            "flag": 16,
            "mapq": 0,
            "query_id": "NR_046654.1",
            "query_len": 181,
            "annotations": {"NM": 0},
            "coordinates": [
                [42530895, 42530958, 42532020, 42532095, 42532563, 42532606],
                [181, 118, 118, 43, 43, 0],
            ],
            "defined_ranges": (
                (42530895, 42530958),
                (42532020, 42532095),
                (42532563, 42532606),
            ),
            "counts": (181, 181, 0, 0, 1530),
        },
        {
            "shape": (2, 1714),
            "score": 978,
            "flag": 16,
            "mapq": 0,
            "query_id": "NR_046654.1_modified",
            "query_len": 190,
            "annotations": {"NM": 6},
            "coordinates": [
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
            "defined_ranges": (
                (42530895, 42530958),
                (42532020, 42532095),
                (42532563, 42532606),
            ),
            "counts": (179, 178, 1, 3, 1532),
        },
        {
            "shape": (2, 5407),
            "score": 1000,
            "flag": 0,
            "mapq": 0,
            "query_id": "NR_111921.1",
            "query_len": 204,
            "annotations": {"NM": 0},
            "coordinates": [
                [48663767, 48663813, 48665640, 48665722, 48669098, 48669174],
                [0, 46, 46, 128, 128, 204],
            ],
            "defined_ranges": (
                (48663767, 48663813),
                (48665640, 48665722),
                (48669098, 48669174),
            ),
            "counts": (204, 204, 0, 0, 5203),
        },
        {
            "shape": (2, 5409),
            "score": 972,
            "flag": 0,
            "mapq": 0,
            "query_id": "NR_111921.1_modified",
            "query_len": 208,
            "annotations": {"NM": 5},
            "coordinates": [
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
            "defined_ranges": (
                (48663767, 48663813),
                (48665640, 48665722),
                (48669098, 48669174),
            ),
            "counts": (203, 201, 2, 2, 5204),
        },
    )

    def setUp(self):
        data = {}
        with SeqIO.parse(support.DATA / "Blat" / "dna.fa", "fasta") as records:
            for record in records:
                name, start_end = record.id.split(":")
                assert name == "chr3"
                start, end = start_end.split("-")
                start = int(start)
                end = int(end)
                sequence = str(record.seq).upper()
                assert len(sequence) == end - start
                data[start] = sequence
        self.dna = Seq(data, length=198295559)
        with SeqIO.parse(support.DATA / "Blat" / "rna.fa", "fasta") as records:
            self.rna = {record.id: record.seq for record in records}
        self.rna["NR_111921.1"] = self.rna["NR_111921.1"][:-12]
        self.rna["NR_111921.1_modified"] = self.rna["NR_111921.1_modified"][:-12]
        # Last 12 nucleotides were clipped by Blat as the poly(A) tail

    def check_alignments(self, alignments):
        """Check the alignments."""
        self.assertEqual(list(alignments.metadata), ["HD"])
        self.assertEqual(alignments.metadata["HD"], {"VN": "1.0", "SO": "unsorted"})
        self.assertEqual(len(alignments.targets), 25)
        # Check the full reference dictionary, in order, even after writing.
        path = support.DATA / "Blat" / "dna_rna.sam"
        headers = [
            line for line in path.read_text().splitlines() if line.startswith("@SQ\t")
        ]
        for target, line in zip(alignments.targets, headers, strict=True):
            fields = dict(field.split(":", 1) for field in line.split("\t")[1:])
            with self.subTest(reference=fields["SN"]):
                self.assertEqual(target.id, fields["SN"])
                self.assertEqual(len(target), int(fields["LN"]))
                self.assertEqual(
                    target.annotations,
                    {
                        "MD5": fields["M5"],
                        "assembly": "hg38",
                        "species": "Homo sapiens",
                    },
                )

        for expected in self.EXPECTED:
            alignment = next(alignments)
            self.assertEqual(alignment.shape, expected["shape"])
            self.assertEqual(len(alignment), 2)
            self.assertIs(alignment.sequences[0], alignment.target)
            self.assertIs(alignment.sequences[1], alignment.query)
            self.assertEqual(alignment.target.id, "chr3")
            self.assertEqual(len(alignment.target.seq), 198295559)
            self.assertEqual(alignment.query.id, expected["query_id"])
            self.assertEqual(len(alignment.query.seq), expected["query_len"])
            self.assertEqual(alignment.query.seq, self.rna[expected["query_id"]])
            self.assertEqual(alignment.score, expected["score"])
            self.assertEqual(alignment.flag, expected["flag"])
            self.assertEqual(alignment.mapq, expected["mapq"])
            self.assertEqual(alignment.annotations, expected["annotations"])
            self.assertEqual(
                alignment.target.seq.defined_ranges, expected["defined_ranges"]
            )
            for start, end in expected["defined_ranges"]:
                self.assertEqual(alignment.target.seq[start:end], self.dna[start:end])
            self.assertTrue(
                np.array_equal(alignment.coordinates, np.array(expected["coordinates"]))
            )
            aligned, identities, mismatches, insertions, deletions = expected["counts"]
            counts = alignment.counts()
            self.assertEqual(counts.aligned, aligned)
            self.assertEqual(counts.identities, identities)
            self.assertEqual(counts.mismatches, mismatches)
            self.assertEqual(counts.insertions, insertions)
            self.assertEqual(counts.deletions, deletions)
            self.assertEqual(counts.gaps, insertions + deletions)
        self.assertRaises(StopIteration, next, alignments)

    def test_reading(self):
        """Test parsing dna_rna.sam."""
        path = support.DATA / "Blat" / "dna_rna.sam"
        with Align.parse(path, "sam") as alignments:
            self.check_alignments(alignments)
            alignments = iter(alignments)
            self.check_alignments(alignments)
        with Align.parse(path, "sam") as alignments:
            self.check_alignments(alignments)
        with self.assertRaises(AttributeError):
            alignments._stream
        with Align.parse(path, "sam") as alignments:
            pass
        with self.assertRaises(AttributeError):
            alignments._stream

    def test_reading_psl_comparison(self):
        """Test parsing dna_rna.sam and comparing to dna_rna.psl."""
        path = support.DATA / "Blat" / "dna_rna.sam"
        with Align.parse(path, "sam") as sam_alignments:
            path = support.DATA / "Blat" / "dna_rna.psl"
            with Align.parse(path, "psl") as psl_alignments:
                for sam_alignment, psl_alignment in zip(sam_alignments, psl_alignments):
                    self.assertEqual(sam_alignment.target.id, psl_alignment.target.id)
                    self.assertEqual(sam_alignment.query.id, psl_alignment.query.id)
                    self.assertTrue(
                        np.array_equal(
                            sam_alignment.coordinates, psl_alignment.coordinates
                        )
                    )

    def test_writing(self):
        """Test writing the alignments in dna_rna.sam."""
        stream = StringIO()
        path = support.DATA / "Blat" / "dna_rna.sam"
        with Align.parse(path, "sam") as alignments:
            n = Align.write(alignments, stream, "sam", md=True)
        self.assertEqual(n, 4)
        stream.seek(0)
        alignments = Align.parse(stream, "sam")
        self.check_alignments(alignments)
        stream.close()


class TestAlign_dna(unittest.TestCase):
    # The SAM files were generated using these commands:
    # twoBitInfo hg19.2bit stdout | grep -v chrUn | grep -v _random | grep -v _hap | sort -n -k 2 -r > hg19.chrom.sizes
    # psl2sam.pl psl_34_001.psl | samtools view -h -t hg19.chrom.sizes - > psl_34_001.sam
    # psl2sam.pl psl_34_003.psl | samtools view -h -t hg19.chrom.sizes - > psl_34_003.sam
    # psl2sam.pl psl_34_004.psl | samtools view -h -t hg19.chrom.sizes - > psl_34_004.sam
    # psl2sam.pl psl_34_005.psl | samtools view -h -t hg19.chrom.sizes - > psl_34_005.sam
    # Note that psl_34_002 was not included as the SAM format no longer allows an empty SAM file.
    # Hard clipping symbols H were replaced by soft clipping symbols S in psl_34_005.sam.

    CASES = (
        (
            "psl_34_001.sam",
            {
                "count": 22,
                "samples": [
                    (
                        0,
                        (2, 16),
                        16,
                        0,
                        "chr4",
                        "hg18_dna",
                        16,
                        [[61646095, 61646111], [0, 16]],
                    ),
                    (
                        6,
                        (2, 48),
                        27,
                        0,
                        "chr2",
                        "hg19_dna",
                        48,
                        [[183925984, 183925990, 183925990, 183926028], [0, 6, 10, 48]],
                    ),
                    (
                        -1,
                        (2, 34),
                        30,
                        16,
                        "chr1",
                        "hg19_dna",
                        34,
                        [[220325687, 220325721], [34, 0]],
                    ),
                ],
            },
        ),
        (
            "psl_34_003.sam",
            {
                "count": 3,
                "samples": [
                    (
                        0,
                        (2, 16),
                        16,
                        0,
                        "chr4",
                        "hg18_dna",
                        16,
                        [[61646095, 61646111], [0, 16]],
                    ),
                    (
                        -1,
                        (2, 17),
                        17,
                        16,
                        "chr2",
                        "hg18_dna",
                        17,
                        [[53575980, 53575997], [17, 0]],
                    ),
                ],
            },
        ),
        (
            "psl_34_004.sam",
            {
                "count": 19,
                "samples": [
                    (
                        0,
                        (2, 41),
                        29,
                        0,
                        "chr9",
                        "hg19_dna",
                        41,
                        [[85737865, 85737906], [0, 41]],
                    ),
                    (
                        3,
                        (2, 48),
                        27,
                        0,
                        "chr2",
                        "hg19_dna",
                        48,
                        [[183925984, 183925990, 183925990, 183926028], [0, 6, 10, 48]],
                    ),
                    (
                        -1,
                        (2, 34),
                        30,
                        16,
                        "chr1",
                        "hg19_dna",
                        34,
                        [[220325687, 220325721], [34, 0]],
                    ),
                ],
            },
        ),
        (
            "psl_34_005.sam",
            {
                "count": 22,
                "samples": [
                    (
                        0,
                        (2, 16),
                        16,
                        0,
                        "chr4",
                        "hg18_dna",
                        33,
                        [[61646095, 61646111], [11, 27]],
                    ),
                    (
                        6,
                        (2, 48),
                        27,
                        0,
                        "chr2",
                        "hg19_dna",
                        50,
                        [[183925984, 183925990, 183925990, 183926028], [1, 7, 11, 49]],
                    ),
                    (
                        -1,
                        (2, 34),
                        30,
                        16,
                        "chr1",
                        "hg19_dna",
                        50,
                        [[220325687, 220325721], [47, 13]],
                    ),
                ],
            },
        ),
    )

    def check_sam_file(self, filename, spec):
        path = support.DATA / "Blat" / filename
        source_lines = path.read_text().splitlines()
        targets = []
        for line in source_lines:
            if line.startswith("@SQ\t"):
                _, name, length = line.split("\t")
                targets.append(
                    (name.removeprefix("SN:"), int(length.removeprefix("LN:")))
                )
        with Align.parse(path, "sam") as alignments:
            self.assertEqual(list(alignments.metadata), ["PG"])
            self.assertEqual(
                [(target.id, len(target.seq)) for target in alignments.targets], targets
            )
            records = list(alignments)
        self.assertEqual(len(records), spec["count"])
        rows = [line.split("\t") for line in source_lines if not line.startswith("@")]
        for alignment, row in zip(records, rows, strict=True):
            self.assertEqual(alignment.query.id, row[0])
            self.assertEqual(alignment.flag, int(row[1]))
            self.assertEqual(alignment.target.id, row[2])
            self.assertEqual(alignment.coordinates[0, 0], int(row[3]) - 1)
            self.assertEqual(alignment.mapq, int(row[4]))
            # These psl2sam fixtures omit SEQ. Its length is encoded in CIGAR.
            self.assertEqual(row[9], "*")
            query_length = sum(int(n) for n in re.findall(r"(\d+)[MIS=X]", row[5]))
            self.assertEqual(len(alignment.query.seq), query_length)
            self.assertEqual(alignment.query.seq.defined_ranges, ())
            self.assertEqual(alignment.score, int(row[11].removeprefix("AS:i:")))
            self.assertEqual(len(alignment), 2)
            self.assertIs(alignment.sequences[0], alignment.target)
            self.assertIs(alignment.sequences[1], alignment.query)
        for idx, shape, score, flag, tid, qid, qlen, coords in spec["samples"]:
            alignment = records[idx]
            self.assertEqual(alignment.shape, shape)
            self.assertEqual(alignment.score, score)
            self.assertEqual(alignment.flag, flag)
            self.assertEqual(alignment.mapq, 0)
            self.assertEqual(alignment.target.id, tid)
            self.assertEqual(alignment.query.id, qid)
            self.assertEqual(len(alignment.query.seq), qlen)
            self.assertTrue(np.array_equal(alignment.coordinates, np.array(coords)))

        # Round-trip through Align.write and verify header, targets, and every alignment.
        stream = StringIO()
        with Align.parse(path, "sam") as alignments:
            n = Align.write(alignments, stream, "sam")
        self.assertEqual(n, spec["count"])
        # The writer emits an empty description for each @SQ lacking one.
        self.assertEqual(
            [
                line.removesuffix("\tDS:") if line.startswith("@SQ\t") else line
                for line in stream.getvalue().splitlines()
            ],
            source_lines,
        )
        stream.seek(0)
        with Align.parse(stream, "sam") as reparsed:
            self.assertEqual(list(reparsed.metadata), ["PG"])
            self.assertEqual(len(reparsed.targets), 25)
            reparsed_records = list(reparsed)
        self.assertEqual(len(reparsed_records), len(records))
        for orig, copy in zip(records, reparsed_records):
            self.assertEqual(copy.target.id, orig.target.id)
            self.assertEqual(copy.query.id, orig.query.id)
            self.assertEqual(len(copy.query.seq), len(orig.query.seq))
            self.assertEqual(copy.score, orig.score)
            self.assertEqual(copy.flag, orig.flag)
            self.assertTrue(np.array_equal(copy.coordinates, orig.coordinates))

    def test_psl_34_sam_files(self):
        """Test reading and writing psl_34_001/003/004/005 SAM files."""
        for filename, spec in self.CASES:
            with self.subTest(filename=filename):
                self.check_sam_file(filename, spec)


class TestAlign_sambam(unittest.TestCase):
    # fmt: off
    EX1_LAST_QUAL = (
        18, 11, 11, 11, 28, 28, 28, 21, 28, 28, 28, 27, 28, 28, 28, 27, 26,
        28, 28, 28, 28, 28, 12, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28,
    )
    SAM1_LAST_QUAL = (
        33, 30, 16, 32, 35, 35, 35, 35, 32, 37, 37, 37, 35, 36, 38, 37, 36, 38, 39, 36,
        36, 35, 30, 35, 30, 36, 33, 27, 36, 38, 33, 26, 37, 29, 37, 39, 40, 29, 38, 36,
        33, 39, 36, 37, 31, 31, 27, 33, 37, 29, 35, 30, 37, 27, 37, 33, 28, 34, 29, 37,
        26, 34, 31, 37, 34, 22, 31, 28, 26, 28, 36, 28, 22, 28, 30, 31, 26, 26, 26, 23,
        20, 21, 30, 31, 26, 26, 26, 26, 20, 20, 24, 7, 11, 11, 20, 30, 18, 29, 20, 29, 31,
    )
    # fmt: on

    def test_inverse_indices_without_sq_header(self):
        """Test inverse_indices when no @SQ header gives the target length."""
        stream = StringIO(
            "r1\t0\tchr1\t5\t60\t4M\t*\t0\t0\tACGT\t*\n"
            "r2\t0\tchr1\t1\t60\t4I\t*\t0\t0\tACGT\t*\n"
        )
        alignments = list(Align.parse(stream, "sam"))
        for alignment in alignments:
            with (
                self.subTest(query=alignment.query.id),
                self.assertRaisesRegex(ValueError, "length of a sequence is unknown"),
            ):
                alignment.inverse_indices
        alignment = alignments[0]
        alignment.sequences[0] = Seq(None, length=10)
        inverse_indices = alignment.inverse_indices
        self.assertEqual(inverse_indices[0].tolist(), [-1] * 4 + [0, 1, 2, 3, -1, -1])
        self.assertEqual(inverse_indices[1].tolist(), [0, 1, 2, 3])

    def check_ex1_records(self, alignments, path, has_header):
        rows = [
            line.split("\t")
            for line in path.read_text().splitlines()
            if not line.startswith("@")
        ]
        self.assertEqual(len(rows), 3270)
        for alignment, row in zip(alignments, rows, strict=True):
            self.assertEqual(alignment.query.id, row[0])
            flag = int(row[1])
            self.assertEqual(alignment.flag, flag)
            if row[9] != "*":
                sequence = Seq(row[9])
                if flag & 16 and not flag & 4:
                    sequence = sequence.reverse_complement()
                self.assertEqual(alignment.query.seq, sequence)
            if row[10] != "*":
                self.assertEqual(
                    alignment.query.letter_annotations["phred_quality"],
                    [ord(letter) - 33 for letter in row[10]],
                )
        self.assertEqual(alignment.sequences[0].id, "chr2")
        if has_header:
            self.assertEqual(len(alignment.sequences[0].seq), 1584)
        self.assertEqual(alignment.sequences[1].id, "EAS114_26:7:37:79:581")
        self.assertEqual(
            alignment.sequences[1].seq, "TTTTCTGGCATGAAAAAAAAAAAAAAAAAAAAAAA"
        )
        self.assertEqual(alignment.flag, 83)
        self.assertEqual(alignment.mapq, 68)
        self.assertTrue(
            np.array_equal(alignment.coordinates, np.array([[1532, 1567], [35, 0]]))
        )
        self.assertEqual(alignment.rnext, "chr2")
        self.assertEqual(alignment.pnext, 1348)
        self.assertEqual(alignment.tlen, -219)
        self.assertEqual(
            alignment.sequences[1].letter_annotations["phred_quality"],
            list(self.EX1_LAST_QUAL),
        )
        self.assertEqual(
            alignment.annotations,
            {"MF": 18, "Aq": 27, "NM": 2, "UQ": 23, "H0": 0, "H1": 1},
        )

    def test_ex1(self):
        path = support.DATA / "SamBam" / "ex1.sam"
        with Align.parse(path, "sam") as alignments:
            self.check_ex1_records(alignments, path, has_header=False)

    def test_ex1_header(self):
        path = support.DATA / "SamBam" / "ex1_header.sam"
        with Align.parse(path, "sam") as alignments:
            self.assertEqual(
                alignments.metadata["HD"], {"VN": "1.3", "SO": "coordinate"}
            )
            self.assertEqual(len(alignments.targets), 2)
            self.assertEqual(alignments.targets[0].id, "chr1")
            self.assertEqual(len(alignments.targets[0].seq), 1575)
            self.assertEqual(alignments.targets[1].id, "chr2")
            self.assertEqual(len(alignments.targets[1].seq), 1584)
            self.check_ex1_records(alignments, path, has_header=True)

    def test_sam1(self):
        with Align.parse(support.DATA / "SamBam" / "sam1.sam", "sam") as alignments:
            self.assertEqual(len(alignments.targets), 1)
            self.assertEqual(alignments.targets[0].id, "1")
            self.assertEqual(len(alignments.targets[0].seq), 239940)
            self.assertEqual(
                alignments.metadata["PG"][0],
                {"ID": "bwa", "PN": "bwa", "VN": "0.6.2-r126"},
            )
            n = 0
            for alignment in alignments:
                n += 1
            self.assertEqual(n, 200)
            self.assertIsNone(alignment.sequences[0])
            self.assertEqual(
                alignment.sequences[1].id, "HWI-1KL120:88:D0LRBACXX:1:1101:5516:2195"
            )
            self.assertEqual(
                alignment.sequences[1].seq,
                "GGCCCAACCGTCCTATATGAGATGTAGCATGGTACAGAACAAACTGCTTACACAGGTCTCACTAGTTAGAAACCTGTGGGCCATGGAGGTCAGACATCCAT",
            )
            self.assertEqual(alignment.flag, 141)
            self.assertEqual(alignment.mapq, 0)
            self.assertIsNone(alignment.coordinates)
            self.assertEqual(
                alignment.sequences[1].letter_annotations["phred_quality"],
                list(self.SAM1_LAST_QUAL),
            )

    def test_sam2(self):
        expected_mapped = {
            8: (
                ((132615, 132716),),
                "HWI-1KL120:88:D0LRBACXX:1:1101:2205:2204",
                83,
                60,
                [[132615, 132716], [101, 0]],
                "1",
                132490,
                -226,
                {
                    "XT": "U",
                    "NM": 3,
                    "SM": 37,
                    "AM": 37,
                    "X0": 1,
                    "X1": 0,
                    "XM": 3,
                    "XO": 0,
                    "XG": 0,
                },
            ),
            9: (
                ((132490, 132591),),
                "HWI-1KL120:88:D0LRBACXX:1:1101:2205:2204",
                163,
                60,
                [[132490, 132591], [0, 101]],
                "1",
                132615,
                226,
                {
                    "XT": "U",
                    "NM": 1,
                    "SM": 37,
                    "AM": 37,
                    "X0": 1,
                    "X1": 0,
                    "XM": 1,
                    "XO": 0,
                    "XG": 0,
                },
            ),
            100: (
                ((137538, 137639),),
                "HWI-1KL120:88:D0LRBACXX:1:1101:4673:2125",
                97,
                37,
                [[137538, 137639], [0, 101]],
                "1",
                135649,
                -1788,
                {
                    "XT": "U",
                    "NM": 2,
                    "SM": 37,
                    "AM": 37,
                    "X0": 1,
                    "X1": 0,
                    "XM": 2,
                    "XO": 0,
                    "XG": 0,
                },
            ),
            101: (
                ((135649, 135750),),
                "HWI-1KL120:88:D0LRBACXX:1:1101:4673:2125",
                145,
                37,
                [[135649, 135750], [101, 0]],
                "1",
                137538,
                1788,
                {
                    "XT": "U",
                    "NM": 2,
                    "SM": 37,
                    "AM": 37,
                    "X0": 1,
                    "X1": 0,
                    "XM": 2,
                    "XO": 0,
                    "XG": 0,
                },
            ),
        }
        with Align.parse(support.DATA / "SamBam" / "sam2.sam", "sam") as alignments:
            self.assertEqual(len(alignments.targets), 1)
            self.assertEqual(alignments.targets[0].id, "1")
            self.assertEqual(len(alignments.targets[0].seq), 239940)
            self.assertEqual(
                alignments.metadata["PG"][0],
                {"ID": "bwa", "PN": "bwa", "VN": "0.6.2-r126"},
            )
            n = 0
            for alignment in alignments:
                if n in expected_mapped:
                    ranges, qid, flag, mapq, coords, rnext, pnext, tlen, ann = (
                        expected_mapped[n]
                    )
                    self.assertEqual(alignment.sequences[0].id, "1")
                    self.assertEqual(len(alignment.sequences[0].seq), 239940)
                    self.assertEqual(alignment.sequences[0].seq.defined_ranges, ranges)
                    self.assertEqual(alignment.sequences[1].id, qid)
                    self.assertEqual(len(alignment.sequences[1].seq), 101)
                    self.assertEqual(
                        len(alignment.sequences[1].letter_annotations["phred_quality"]),
                        101,
                    )
                    self.assertEqual(alignment.flag, flag)
                    self.assertEqual(alignment.mapq, mapq)
                    self.assertTrue(
                        np.array_equal(alignment.coordinates, np.array(coords))
                    )
                    self.assertEqual(alignment.rnext, rnext)
                    self.assertEqual(alignment.pnext, pnext)
                    self.assertEqual(alignment.tlen, tlen)
                    self.assertEqual(alignment.annotations, ann)
                else:
                    self.assertIsNone(alignment.sequences[0])
                    self.assertEqual(alignment.mapq, 0)
                    self.assertIsNone(alignment.coordinates)
                n += 1
            self.assertEqual(n, 200)


class TestAlign_tlen(unittest.TestCase):
    def test_preserve_tlen(self):
        """Test writing an explicit TLEN value."""
        target = SeqRecord(Seq("N" * 100), id="target")
        query = SeqRecord(Seq("ATGCATGCAT"), id="read")
        coordinates = np.array([[10, 20], [0, 10]])
        alignment = Alignment([target, query], coordinates)
        alignment.flag = 99
        alignment.rnext = "target"
        alignment.pnext = 30
        alignment.tlen = 30
        self.assertEqual(
            alignment.format("sam"),
            "read\t99\ttarget\t11\t255\t10M\t=\t31\t30\tATGCATGCAT\t*\n",
        )

    def test_calculate_tlen(self):
        """Test calculating TLEN for paired alignments."""
        target = SeqRecord(Seq("N" * 100), id="target")
        query1 = SeqRecord(Seq("ATGCATGCAT"), id="read")
        query2 = SeqRecord(Seq("ATGCATGCAT"), id="read")
        coordinates1 = np.array([[10, 20], [0, 10]])
        coordinates2 = np.array([[30, 40], [10, 0]])
        alignment1 = Alignment([target, query1], coordinates1)
        alignment1.flag = 99
        alignment1.rnext = "target"
        alignment1.pnext = 30
        alignment2 = Alignment([target, query2], coordinates2)
        alignment2.flag = 147
        alignment2.rnext = "target"
        alignment2.pnext = 10
        stream = StringIO()
        n = Align.write([alignment1, alignment2], stream, "sam")
        self.assertEqual(n, 2)
        self.assertEqual(
            stream.getvalue(),
            "read\t99\ttarget\t11\t255\t10M\t=\t31\t30\tATGCATGCAT\t*\n"
            "read\t147\ttarget\t31\t255\t10M\t=\t11\t-30\tATGCATGCAT\t*\n",
        )
        stream.seek(0)
        alignments = Align.parse(stream, "sam")
        alignment1 = next(alignments)
        alignment2 = next(alignments)
        self.assertEqual(alignment1.tlen, 30)
        self.assertEqual(alignment2.tlen, -30)


class TestAlign_clipping(unittest.TestCase):
    CASES = (
        (
            "6M",
            "AAAAAAAACCCCCC",
            "CCCCCC",
            [[8, 14], [0, 6]],
            "query\t0\ttarget\t9\t255\t6M\t*\t0\t0\tCCCCCC\t*\n",
            (6, 6, 0, 0),
        ),
        (
            "8D6M_ex1",
            "AAAAAAAACCCCCC",
            "CCCCCC",
            [[0, 8, 14], [0, 0, 6]],
            "query\t0\ttarget\t1\t255\t8D6M\t*\t0\t0\tCCCCCC\t*\n",
            (6, 6, 0, 8),
        ),
        (
            "8D6M_ex2",
            "GGGGAAAAAAAACCCCCC",
            "CCCCCC",
            [[4, 12, 18], [0, 0, 6]],
            "query\t0\ttarget\t5\t255\t8D6M\t*\t0\t0\tCCCCCC\t*\n",
            (6, 6, 0, 8),
        ),
        (
            "8I6M_ex1",
            "CCCCCC",
            "AAAAAAAACCCCCC",
            [[0, 0, 6], [0, 8, 14]],
            "query\t0\ttarget\t1\t255\t8I6M\t*\t0\t0\tAAAAAAAACCCCCC\t*\n",
            (6, 6, 8, 0),
        ),
        (
            "8I6M_ex2",
            "GGGGCCCCCC",
            "AAAAAAAACCCCCC",
            [[4, 4, 10], [0, 8, 14]],
            "query\t0\ttarget\t5\t255\t8I6M\t*\t0\t0\tAAAAAAAACCCCCC\t*\n",
            (6, 6, 8, 0),
        ),
        (
            "8S6M",
            "CCCCCC",
            "AAAAAAAACCCCCC",
            [[0, 6], [8, 14]],
            "query\t0\ttarget\t1\t255\t8S6M\t*\t0\t0\tAAAAAAAACCCCCC\t*\n",
            (6, 6, 0, 0),
        ),
        (
            "4S8D6M",
            "AAAAAAAACCCCCC",
            "GGGGCCCCCC",
            [[0, 8, 14], [4, 4, 10]],
            "query\t0\ttarget\t1\t255\t4S8D6M\t*\t0\t0\tGGGGCCCCCC\t*\n",
            (6, 6, 0, 8),
        ),
        (
            "4I8D6M",
            "AAAAAAAACCCCCC",
            "GGGGCCCCCC",
            [[0, 0, 8, 14], [0, 4, 4, 10]],
            "query\t0\ttarget\t1\t255\t4I8D6M\t*\t0\t0\tGGGGCCCCCC\t*\n",
            (6, 6, 4, 8),
        ),
        (
            "4S6M",
            "AAAAAAAACCCCCC",
            "GGGGCCCCCC",
            [[8, 14], [4, 10]],
            "query\t0\ttarget\t9\t255\t4S6M\t*\t0\t0\tGGGGCCCCCC\t*\n",
            (6, 6, 0, 0),
        ),
        (
            "4D8I6M",
            "GGGGCCCCCC",
            "AAAAAAAACCCCCC",
            [[0, 4, 4, 10], [0, 0, 8, 14]],
            "query\t0\ttarget\t1\t255\t4D8I6M\t*\t0\t0\tAAAAAAAACCCCCC\t*\n",
            (6, 6, 8, 4),
        ),
        (
            "4S8I6M",
            "CCCCCC",
            "GGGGAAAAAAAACCCCCC",
            [[0, 0, 6], [4, 12, 18]],
            "query\t0\ttarget\t1\t255\t4S8I6M\t*\t0\t0\tGGGGAAAAAAAACCCCCC\t*\n",
            (6, 6, 8, 0),
        ),
    )

    def test_clipping_and_leading_indels(self):
        """Test SAM formatting and parsing with leading clips, insertions, and deletions."""
        for (
            name,
            target_seq,
            query_seq,
            coords,
            expected_line,
            expected_counts,
        ) in self.CASES:
            with self.subTest(case=name):
                target = SeqRecord(Seq(target_seq), id="target")
                query = SeqRecord(Seq(query_seq), id="query")
                coordinates = np.array(coords)
                alignment = Alignment([target, query], coordinates)
                line = alignment.format("sam")
                self.assertEqual(line, expected_line)
                aligned, identities, insertions, deletions = expected_counts
                counts = alignment.counts()
                self.assertEqual(counts.aligned, aligned)
                self.assertEqual(counts.identities, identities)
                self.assertEqual(counts.mismatches, 0)
                self.assertEqual(counts.insertions, insertions)
                self.assertEqual(counts.deletions, deletions)
                reparsed = next(Align.parse(StringIO(line), "sam"))
                self.assertTrue(np.array_equal(reparsed.coordinates, coordinates))


class TestMissingFields(unittest.TestCase):
    def test_no_mate_reference(self):
        """A missing mate reference remains missing when the target is unnamed."""
        records = [SeqRecord(Seq("ACGT"), id=name) for name in ("*", "q1")]
        alignment = Alignment(records)
        self.assertEqual(format(alignment, "sam").split("\t")[6], "*")

    def test_unmapped_without_sequence(self):
        """An unmapped read need not supply a sequence or CIGAR string."""
        line = "r\t4\t*\t0\t0\t*\t*\t0\t0\t*\t*\n"
        alignment = Align.read(StringIO(line), "sam")
        self.assertIsNone(alignment.target)
        self.assertEqual(len(alignment.query), 0)

    def test_no_aligned_letters(self):
        """Write "*" for a missing CIGAR or SEQ, and keep the strand."""
        for flag, cigar, seq in (
            (0, "*", "*"),
            (16, "*", "*"),
            (0, "4H", "*"),
            (0, "4D", "*"),
            (0, "4S", "AACC"),
            (16, "4S", "AACC"),
        ):
            line = f"r\t{flag}\tt\t1\t1\t{cigar}\t*\t0\t0\t{seq}\t*\n"
            with self.subTest(line=line):
                alignment = Align.read(StringIO(line), "sam")
                self.assertEqual(format(alignment, "sam"), line)

    def test_empty_quality(self):
        """An empty list of quality scores is written as "*"."""
        query = SeqRecord(Seq(""), id="q", letter_annotations={"phred_quality": []})
        target = SeqRecord(Seq("ACGT"), id="t")
        alignment = Alignment([target, query], np.array([[0, 4], [0, 0]]))
        self.assertEqual(
            format(alignment, "sam"), "q\t0\tt\t1\t255\t4D\t*\t0\t0\t*\t*\n"
        )


class TestAlign_strand(unittest.TestCase):
    def test_format(self):
        """Test alignment with the target on the opposite strand."""
        sequences = ["AACAGCAGCGTGTCG", "CAGCTAGCGAA"]
        coordinates = np.array(
            [[0, 2, 2, 3, 4, 6, 6, 9, 10, 12, 15], [11, 11, 9, 8, 8, 6, 5, 2, 2, 0, 0]]
        )
        alignment = Alignment(sequences, coordinates)
        alignment.score = 8
        line = """\
query	16	target	1	255	2D2I1M1D2M1I3M1D2M3D	*	0	0	TTCGCTAGCTG	*	AS:i:8
"""
        self.assertEqual(
            str(alignment),
            """\
target            0 AA--CAGC-AGCGTGTCG 15
                  0 ----|-||-|||-||--- 18
query            11 --TTC-GCTAGC-TG---  0
""",
        )
        self.assertEqual(format(alignment, "sam"), line)
        alignment.coordinates = alignment.coordinates[:, ::-1]
        self.assertEqual(
            str(alignment),
            """\
target           15 CGACACGCT-GCTG--TT  0
                  0 ---||-|||-||-|---- 18
query             0 ---CA-GCTAGC-GAA-- 11
""",
        )
        self.assertEqual(format(alignment, "sam"), line)
        alignment.coordinates = alignment.coordinates[:, ::-1]
        line = """\
query	16	target	1	255	3D2M1D3M1I2M1D1M2I2D	*	0	0	CAGCTAGCGAA	*
"""
        alignment = alignment.reverse_complement()
        self.assertEqual(
            str(alignment),
            """\
target            0 CGACACGCT-GCTG--TT 15
                  0 ---||-|||-||-|---- 18
query            11 ---CA-GCTAGC-GAA--  0
""",
        )
        self.assertEqual(format(alignment, "sam"), line)
        alignment.coordinates = alignment.coordinates[:, ::-1]
        self.assertEqual(
            str(alignment),
            """\
target           15 AA--CAGC-AGCGTGTCG  0
                  0 ----|-||-|||-||--- 18
query             0 --TTC-GCTAGC-TG--- 11
""",
        )
        self.assertEqual(format(alignment, "sam"), line)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
