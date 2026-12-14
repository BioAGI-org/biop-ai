# Copyright 2008-2014 by Peter Cock.  All rights reserved.
#
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Bio.Align.emboss module."""

import json
import unittest
from io import StringIO
from tempfile import NamedTemporaryFile

import support

from Bio import Align
from Bio.Align import substitution_matrices

substitution_matrix = substitution_matrices.load("BLOSUM62")

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align.emboss."
    ) from None


# (filename, expected_metadata, expected_records)
# Each record: (shape, ids, start_ends, score, counts=(aligned, id, mis, gaps))
EMBOSS_FIXTURES = [
    (
        "water.txt",
        {
            "Program": "water",
            "Align_format": "srspair",
            "Rundate": "Wed Jan 16 17:23:19 2002",
            "Report_file": "stdout",
        },
        [
            (
                (2, 131),
                ["IXI_234", "IXI_235"],
                [(0, 131), (0, 112)],
                591.5,
                (112, 112, 0, 19),
            )
        ],
    ),
    (
        "water2.txt",
        {
            "Program": "water",
            "Align_format": "srspair",
            "Rundate": "Sat Apr 04 2009 22:08:44",
            "Report_file": "stdout",
        },
        [((2, 18), ["asis", "asis"], [(78, 95), (0, 18)], 75.0, (17, 17, 0, 1))],
    ),
    (
        "matcher_simple.txt",
        {
            "Program": "matcher",
            "Align_format": "simple",
            "Rundate": "Tue  8 Dec 2009 11:48:35",
            "Report_file": "matcher_simple.txt",
        },
        [
            (
                (2, 16),
                ["AF069992_1", "CAA85685.1"],
                [(72, 88), (46, 62)],
                29.0,
                (16, 7, 9, 0),
            )
        ],
    ),
    (
        "matcher_pair.txt",
        {
            "Program": "matcher",
            "Align_format": "pair",
            "Rundate": "Tue  8 Dec 2009 12:01:34",
            "Report_file": "matcher_pair.txt",
        },
        [
            (
                (2, 145),
                ["HBA_HUMAN", "HBB_HUMAN"],
                [(2, 141), (3, 146)],
                264.0,
                (137, 63, 74, 8),
            ),
            (
                (2, 13),
                ["HBA_HUMAN", "HBB_HUMAN"],
                [(60, 73), (131, 144)],
                32.0,
                (13, 6, 7, 0),
            ),
            (
                (2, 18),
                ["HBA_HUMAN", "HBB_HUMAN"],
                [(90, 108), (17, 35)],
                28.0,
                (18, 7, 11, 0),
            ),
            (
                (2, 10),
                ["HBA_HUMAN", "HBB_HUMAN"],
                [(80, 90), (68, 78)],
                23.0,
                (10, 6, 4, 0),
            ),
            (
                (2, 10),
                ["HBA_HUMAN", "HBB_HUMAN"],
                [(10, 20), (126, 136)],
                23.0,
                (10, 6, 4, 0),
            ),
        ],
    ),
    (
        "needle_nobrief_multiple.pair",
        {
            "Program": "needle",
            "Align_format": "srspair",
            "Rundate": "Fri 23 Jul 2021 22:45:41",
            "Report_file": "stdout",
        },
        [
            (
                (2, 131),
                ["IXI_234", "IXI_235"],
                [(0, 131), (0, 112)],
                591.5,
                (112, 112, 0, 19),
            ),
            (
                (2, 131),
                ["IXI_234", "IXI_236"],
                [(0, 131), (0, 127)],
                618.0,
                (127, 120, 7, 4),
            ),
            (
                (2, 131),
                ["IXI_234", "IXI_237"],
                [(0, 131), (0, 124)],
                609.0,
                (124, 119, 5, 7),
            ),
        ],
    ),
    (
        "needle.txt",
        {
            "Program": "needle",
            "Align_format": "srspair",
            "Rundate": "Sun 27 Apr 2007 17:20:35",
            "Report_file": "ref_rec .needle",
        },
        [
            (
                (2, 124),
                ["ref_rec", "gi|94968718|receiver"],
                [(0, 111), (0, 120)],
                112.0,
                (107, 32, 75, 17),
            ),
            (
                (2, 119),
                ["ref_rec", "gi|94968761|receiver"],
                [(0, 111), (0, 118)],
                154.0,
                (110, 34, 76, 9),
            ),
            (
                (2, 120),
                ["ref_rec", "gi|94967506|receiver"],
                [(0, 111), (0, 120)],
                121.0,
                (111, 29, 82, 9),
            ),
            (
                (2, 118),
                ["ref_rec", "gi|94970045|receiver"],
                [(0, 111), (0, 116)],
                126.0,
                (109, 30, 79, 9),
            ),
            (
                (2, 125),
                ["ref_rec", "gi|94970041|receiver"],
                [(0, 111), (0, 121)],
                156.5,
                (107, 35, 72, 18),
            ),
        ],
    ),
    (
        "needle_overhang.txt",
        {"Program": "needle", "Align_format": "srspair", "Report_file": "stdout"},
        [
            (
                (2, 667),
                ["asis", "asis"],
                [(0, 615), (0, 311)],
                561.0,
                (259, 210, 49, 408),
            )
        ],
    ),
    (
        "needle_asis.txt",
        {"Program": "needle", "Align_format": "srspair", "Report_file": "stdout"},
        [
            (
                (2, 3653),
                ["asis", "asis"],
                [(0, 3546), (0, 2558)],
                10155.0,
                (2451, 2296, 155, 1202),
            )
        ],
    ),
    (
        "water_reverse1.txt",
        {
            "Program": "water",
            "Align_format": "srspair",
            "Report_file": "water_reverse1.txt",
        },
        [((2, 121), ["seqA", "seqB"], [(121, 0), (0, 32)], 159.911, (32, 32, 0, 89))],
    ),
    (
        "water_reverse2.txt",
        {
            "Program": "water",
            "Align_format": "srspair",
            "Report_file": "water_reverse2.txt",
        },
        [((2, 121), ["seqA", "seqB"], [(0, 121), (32, 0)], 159.911, (32, 32, 0, 89))],
    ),
    (
        "water_reverse3.txt",
        {
            "Program": "water",
            "Align_format": "srspair",
            "Report_file": "water_reverse3.txt",
        },
        [((2, 19), ["seqA", "seqB"], [(20, 2), (2, 19)], 77.5, (16, 16, 0, 3))],
    ),
    (
        "water_reverse4.txt",
        {
            "Program": "water",
            "Align_format": "srspair",
            "Report_file": "water_reverse4.txt",
        },
        [((2, 19), ["seqA", "seqB"], [(2, 20), (19, 2)], 77.5, (16, 16, 0, 3))],
    ),
    (
        "emboss_pair_aln_full_blank_line.txt",
        {"Program": "stretcher", "Align_format": "pair", "Report_file": "stdout"},
        [
            (
                (2, 1450),
                [
                    "hg38_chrX_131691529_131830643_47210_48660",
                    "mm10_chrX_50555743_50635321_27140_27743",
                ],
                [(0, 1450), (0, 603)],
                -2623.0,
                (603, 441, 162, 847),
            )
        ],
    ),
]


class TestEmboss(unittest.TestCase):
    def _assert_alignment_invariants(
        self, alignment, shape, ids, start_ends, score, counts_exp
    ):
        self.assertEqual(len(alignment), 2)
        self.assertEqual(alignment.shape, shape)
        self.assertEqual([s.id for s in alignment.sequences], ids)
        self.assertEqual(
            [
                (int(alignment.coordinates[r, 0]), int(alignment.coordinates[r, -1]))
                for r in range(2)
            ],
            start_ends,
        )
        self.assertAlmostEqual(alignment.annotations["Score"], score)
        arr = np.array(alignment, "U")
        self.assertEqual(arr.shape, shape)
        for row in range(2):
            self.assertEqual("".join(arr[row]), alignment[row])
        _, identities, _, gaps = counts_exp
        counts = alignment.counts()
        self.assertEqual(
            (counts.aligned, counts.identities, counts.mismatches, counts.gaps),
            counts_exp,
        )
        self.assertEqual(alignment.annotations["Identity"], identities)
        self.assertEqual(alignment.annotations["Gaps"], gaps)

    def test_all_fixtures(self):
        directory = support.DATA / "Emboss"
        expectations = json.loads(
            (directory / "expected_alignment_content.json").read_text()
        )
        for filename, expected_meta, expected_records in EMBOSS_FIXTURES:
            with self.subTest(filename=filename):
                path = directory / filename
                expected = expectations[filename]
                with Align.parse(path, "emboss") as alignments:
                    for key, value in expected_meta.items():
                        self.assertEqual(alignments.metadata[key], value)
                    self.assertEqual(
                        alignments.metadata.get("Command line"),
                        expected["command_line"],
                    )
                    records = list(alignments)
                    with self.assertRaises(StopIteration):
                        next(alignments)
                self.assertEqual(len(records), len(expected_records))
                for alignment, invariants, consensus in zip(
                    records, expected_records, expected["consensus"], strict=True
                ):
                    self._assert_alignment_invariants(alignment, *invariants)
                    self.assertEqual(
                        alignment.column_annotations["emboss_consensus"], consensus
                    )

    def test_representative_details(self):
        # water.txt: coordinates, consensus, and BLOSUM62 counts
        with Align.parse(support.DATA / "Emboss" / "water.txt", "emboss") as alignments:
            aln = next(alignments)
        self.assertEqual(aln.annotations["Matrix"], "EBLOSUM62")
        self.assertAlmostEqual(aln.annotations["Gap_penalty"], 10.0)
        self.assertAlmostEqual(aln.annotations["Extend_penalty"], 0.5)
        self.assertTrue(
            np.array_equal(
                aln.coordinates,
                np.array([[0, 15, 24, 74, 84, 131], [0, 15, 15, 65, 65, 112]]),
            )
        )
        counts = aln.counts(substitution_matrix)
        self.assertEqual(counts.positives, 112)
        self.assertEqual(counts.internal_deletions, 19)
        self.assertIn("substitution score = 620.0", repr(counts))

        # water2.txt: local alignment with partially defined Seq and str(alignment)
        with Align.parse(
            support.DATA / "Emboss" / "water2.txt", "emboss"
        ) as alignments:
            aln = next(alignments)
        self.assertEqual(
            repr(aln.sequences[0].seq),
            "Seq({78: 'CGTTTGAGTCTGGGATG'}, length=95)",
        )
        self.assertEqual(
            aln.column_annotations["emboss_consensus"], "||||||||| ||||||||"
        )
        self.assertEqual(
            str(aln),
            "asis             78 CGTTTGAGT-CTGGGATG 95\n"
            "                  0 |||||||||-|||||||| 18\n"
            "asis              0 CGTTTGAGTACTGGGATG 18\n",
        )

        # needle_nobrief_multiple.pair: -nobrief annotations
        with Align.parse(
            support.DATA / "Emboss" / "needle_nobrief_multiple.pair", "emboss"
        ) as alignments:
            alns = list(alignments)
        self.assertEqual(alns[0].annotations["Longest_Identity"], "100.00%")
        self.assertEqual(alns[0].annotations["Shortest_Identity"], "85.50%")
        self.assertEqual(alns[2].annotations["Longest_Similarity"], "100.00%")
        self.assertEqual(alns[2].annotations["Shortest_Similarity"], "94.66%")

        # water_reverse3.txt / water_reverse4.txt: reverse-strand coordinates
        with Align.parse(
            support.DATA / "Emboss" / "water_reverse3.txt", "emboss"
        ) as alignments:
            aln = next(alignments)
        self.assertTrue(
            np.array_equal(
                aln.coordinates,
                np.array([[20, 13, 11, 10, 10, 2], [2, 9, 9, 10, 11, 19]]),
            )
        )
        self.assertEqual(aln[0], "TTTTTTTAAA-CCGGGCCC")
        self.assertEqual(aln[1], "TTTTTTT--ACCCGGGCCC")

    def test_stream_and_context_manager(self):
        path = support.DATA / "Emboss" / "matcher_pair.txt"
        with open(path) as stream:
            alignments = Align.parse(stream, "emboss")
            self.assertEqual(len(list(alignments)), 5)
            self.assertEqual(len(list(iter(alignments))), 5)
        with Align.parse(path, "emboss") as alignments:
            self.assertEqual(len(list(alignments)), 5)
        with self.assertRaises(AttributeError):
            alignments._stream
        with Align.parse(path, "emboss") as alignments:
            pass
        with self.assertRaises(AttributeError):
            alignments._stream
        data = path.read_text()
        with NamedTemporaryFile("w+t") as stream:
            stream.write(data)
            stream.seek(0)
            self.assertEqual(len(list(Align.parse(stream, "emboss"))), 5)

    def test_unexpected_line(self):
        """A malformed file raises ValueError naming the bad line."""
        header = "#" * 40 + "\n# Program: needle\n" + "#" * 40 + "\n"
        metadata = "#" + "=" * 39 + "\n"
        for text, line in (
            ("hello\n", "hello"),
            ("#" * 40 + "\nbad\n", "bad"),
            # before the alignment metadata block
            (header + "bad\n", "bad"),
            # inside the alignment metadata block
            (header + metadata + "bad\n", "bad"),
            # in the sequence identifiers after Aligned_sequences
            (header + metadata + "# Aligned_sequences: 2\nbad\n", "bad"),
        ):
            with self.assertRaisesRegex(ValueError, f"^Unexpected line: {line}$"):
                list(Align.parse(StringIO(text), "emboss"))


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
