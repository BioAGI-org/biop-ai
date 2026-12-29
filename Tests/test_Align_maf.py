# Copyright 2021 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Align.maf module."""

import unittest
from io import StringIO

import align_tests_common
import support

from Bio import Align

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align.maf."
    ) from None


class TestAlign_reading(unittest.TestCase):
    def check_bundle_first_alignment(self, alignment, target_id):
        """Check the shared first alignment of bundle_without_target / mm9_chr10."""
        self.assertEqual(alignment.score, 6441)
        self.assertEqual(len(alignment.sequences), 2)
        self.assertEqual(alignment.sequences[0].id, target_id)
        self.assertEqual(alignment.sequences[1].id, "oryCun1.scaffold_133159")
        self.assertEqual(len(alignment.sequences[0].seq), 129993255)
        self.assertEqual(len(alignment.sequences[1].seq), 13221)
        self.assertEqual(
            alignment.sequences[0].seq[3009319 : 3009319 + 162],
            "TCATAGGTATTTATTTTTAAATATGGTTTGCTTTATGGCTAGAACACACCGATTACTTAAAATAGGATTAACCCCCATACACTTTAAAAATGATTAAACAACATTTCTGCTGCTCGCTCACATTCTTCATAGAAGATGACATAATGTATTTTCCTTTTGGTT",
        )
        self.assertEqual(
            alignment.sequences[1].seq[11087 : 11087 + 164],
            "TCACAGATATTTACTATTAAATATGGTTTGTTATATGGTTACGGTTCATAGGTTACTTGGAATTGGATTAACCTTCTTATTCATTGCAGAATTGGTTACACTGTGTTCTTGACCTTTGCTTGTTTTCTCCATGGAAACTGATGTCAAATACTTTCCCTTTGGTT",
        )
        self.assertEqual(
            alignment[0],
            "TCATAGGTATTTATTTTTAAATATGGTTTGCTTTATGGCTAGAACACACCGATTACTTAAAATAGGATTAACC--CCCATACACTTTAAAAATGATTAAACAACATTTCTGCTGCTCGCTCACATTCTTCATAGAAGATGACATAATGTATTTTCCTTTTGGTT",
        )
        self.assertEqual(
            alignment[1],
            "TCACAGATATTTACTATTAAATATGGTTTGTTATATGGTTACGGTTCATAGGTTACTTGGAATTGGATTAACCTTCTTATTCATTGCAGAATTGGTTACACTGTGTTCTTGACCTTTGCTTGTTTTCTCCATGGAAACTGATGTCAAATACTTTCCCTTTGGTT",
        )
        self.assertEqual(
            alignment.sequences[1].annotations["quality"],
            "99569899999998999999999999999999999999999999999999999999999999999999999757878999975999999999999999979999999999997899999999999997997999999869999996999988997997999999",
        )
        self.assertEqual(alignment.sequences[1].annotations["leftStatus"], "N")
        self.assertEqual(alignment.sequences[1].annotations["leftCount"], 0)
        self.assertEqual(alignment.sequences[1].annotations["rightStatus"], "N")
        self.assertEqual(alignment.sequences[1].annotations["rightCount"], 0)
        self.assertTrue(
            np.array_equal(
                alignment.coordinates,
                np.array(
                    [
                        [3009319, 3009392, 3009392, 3009481],
                        [11087, 11160, 11162, 11251],
                    ]
                ),
            )
        )
        align_tests_common.assert_counts_summary(self, alignment, 162, 108, 54, 2)

    def test_reading_bundle_without_target(self):
        """Test parsing bundle_without_target.maf."""
        path = support.DATA / "MAF" / "bundle_without_target.maf"
        with Align.parse(path, "maf") as alignments:
            self.assertEqual(alignments.metadata["MAF Version"], "1")
            self.assertEqual(alignments.metadata["Scoring"], "autoMZ.v1")
            alignment = next(alignments)
            self.assertRaises(StopIteration, next, alignments)
            self.check_bundle_first_alignment(alignment, "mm8.chr10")
            self.assertEqual(
                str(alignment),
                """\
mm8.chr10   3009319 TCATAGGTATTTATTTTTAAATATGGTTTGCTTTATGGCTAGAACACACCGATTACTTAA
                  0 |||.||.||||||.|.||||||||||||||.|.|||||.||.....||..|.||||||..
oryCun1.s     11087 TCACAGATATTTACTATTAAATATGGTTTGTTATATGGTTACGGTTCATAGGTTACTTGG

mm8.chr10   3009379 AATAGGATTAACC--CCCATACACTTTAAAAATGATTAAACAACATTTCTGCTGCTCGCT
                 60 |||.|||||||||--|..||.||.|..|.||.||.|||.||....||..||....|.|||
oryCun1.s     11147 AATTGGATTAACCTTCTTATTCATTGCAGAATTGGTTACACTGTGTTCTTGACCTTTGCT

mm8.chr10   3009437 CACATTCTTCATAGAAGATGACATAATGTATTTTCCTTTTGGTT 3009481
                120 ....||||.|||.|||..|||..|.|..||.|||||.|||||||     164
oryCun1.s     11207 TGTTTTCTCCATGGAAACTGATGTCAAATACTTTCCCTTTGGTT   11251
""",
            )
            self.assertEqual(
                format(alignment, "maf"),
                """\
a score=6441.000000
s mm8.chr10               3009319 162 + 129993255 TCATAGGTATTTATTTTTAAATATGGTTTGCTTTATGGCTAGAACACACCGATTACTTAAAATAGGATTAACC--CCCATACACTTTAAAAATGATTAAACAACATTTCTGCTGCTCGCTCACATTCTTCATAGAAGATGACATAATGTATTTTCCTTTTGGTT
s oryCun1.scaffold_133159   11087 164 +     13221 TCACAGATATTTACTATTAAATATGGTTTGTTATATGGTTACGGTTCATAGGTTACTTGGAATTGGATTAACCTTCTTATTCATTGCAGAATTGGTTACACTGTGTTCTTGACCTTTGCTTGTTTTCTCCATGGAAACTGATGTCAAATACTTTCCCTTTGGTT
q oryCun1.scaffold_133159                         99569899999998999999999999999999999999999999999999999999999999999999999757878999975999999999999999979999999999997899999999999997997999999869999996999988997997999999
i oryCun1.scaffold_133159 N 0 N 0

""",
            )

    def check_reading_ucsc_mm9_chr10(self, alignments):
        self.assertEqual(alignments.metadata["MAF Version"], "1")
        self.assertEqual(alignments.metadata["Scoring"], "autoMZ.v1")
        records = list(alignments)
        self.assertEqual(len(records), 48)
        # Aggregate invariants across all 48 alignments
        prev_end = 0
        for rec in records:
            self.assertEqual(rec.sequences[0].id, "mm9.chr10")
            self.assertEqual(len(rec.sequences[0].seq), 129993255)
            start = int(rec.coordinates[0, 0])
            end = int(rec.coordinates[0, -1])
            self.assertGreaterEqual(start, prev_end)
            self.assertGreater(end, start)
            prev_end = end
        # Representative record [0]: first block (q & i annotations, no empty)
        self.check_bundle_first_alignment(records[0], "mm9.chr10")
        self.assertNotIn("empty", records[0].annotations)
        # Representative record [5]: multi-species with reverse strand, q, i, and e lines
        rec5 = records[5]
        self.assertAlmostEqual(rec5.score, 98097.0)
        self.assertEqual(rec5.shape, (7, 254))
        self.assertEqual(
            [s.id for s in rec5.sequences[:3]],
            ["mm9.chr10", "cavPor2.scaffold_290371", "hg18.chr6"],
        )
        self.assertTrue(
            any(
                rec5.coordinates[r, 0] > rec5.coordinates[r, -1]
                for r in range(len(rec5.sequences))
            )
        )
        self.assertEqual(len(rec5.annotations["empty"]), 1)
        # Representative record [6]: single-sequence block with empty annotations
        rec6 = records[6]
        self.assertAlmostEqual(rec6.score, 0.0)
        self.assertEqual(rec6.shape, (1, 219))
        self.assertEqual(len(rec6.annotations["empty"]), 6)
        # Representative record [13]: negative score, 9 species
        rec13 = records[13]
        self.assertAlmostEqual(rec13.score, -12243.0)
        self.assertEqual(rec13.shape, (9, 64))
        self.assertEqual(int(rec13.coordinates[0, 0]), 3014795)
        self.assertEqual(int(rec13.coordinates[0, -1]), 3014842)
        # Representative record [47]: final block
        rec47 = records[47]
        self.assertAlmostEqual(rec47.score, 15763.0)
        self.assertEqual(rec47.shape, (6, 46))
        self.assertEqual(int(rec47.coordinates[0, 0]), 3021494)
        self.assertEqual(int(rec47.coordinates[0, -1]), 3021536)
        self.assertEqual(len(rec47.annotations["empty"]), 6)

    def test_reading_ucsc_mm9_chr10(self):
        """Test parsing MAF file ucsc_mm9_chr10.maf."""
        path = support.DATA / "MAF" / "ucsc_mm9_chr10.maf"
        align_tests_common.assert_parse_lifecycle(
            self,
            path,
            "maf",
            self.check_reading_ucsc_mm9_chr10,
            check_tempfile=True,
            check_slice=True,
        )

    def test_reading_missing_signature(self):
        """Test parsing MAF file ucsc_mm9_chr10_big.maf with missing signature."""
        path = support.DATA / "MAF" / "ucsc_mm9_chr10_big.maf"
        with self.assertRaises(ValueError) as cm, Align.parse(path, "maf"):
            pass
        self.assertEqual(str(cm.exception), "header line does not start with ##maf")

    def test_reading_ucsc_mm9_chr10_bad(self):
        """Test parsing MAF file ucsc_mm9_chr10_bad.maf with incorrect sequence size."""
        path = support.DATA / "MAF" / "ucsc_mm9_chr10_bad.maf"
        with Align.parse(path, "maf") as alignments:
            self.assertEqual(alignments.metadata["MAF Version"], "1")
            self.assertEqual(alignments.metadata["Scoring"], "autoMZ.v1")
            for _ in range(6):
                next(alignments)
            with self.assertRaises(ValueError) as cm:
                next(alignments)
        self.assertEqual(
            str(cm.exception), "sequence size is incorrect (found 219, expected 319)"
        )

    def test_reading_i_q_line_not_after_s_line(self):
        """Test that an 'i' or 'q' line must follow an 's' line."""
        # Without an 's' line before them, these used to raise
        # UnboundLocalError. After an 'e' line for the same sequence, they
        # annotated the record of the 'e' line.
        s_line = "s hg18.chr1 0 3 + 100 ACG\n"
        e_line = "e hg18.chr1 10 5 + 200 I\n"
        for before in ("", e_line, s_line + e_line):
            for line in ("i hg18.chr1 C 0 C 0\n", "q hg18.chr1 999\n"):
                with self.subTest(before=before, line=line):
                    data = f"##maf version=1\n\na score=1\n{before}{line}{s_line}\n"
                    with self.assertRaises(ValueError) as cm:
                        next(Align.parse(StringIO(data), "maf"))
                    self.assertEqual(
                        str(cm.exception),
                        f"Found '{line[0]}' line that does not follow an 's' "
                        f"line:\n{line}",
                    )

    def test_reading_length_coords_mismatch(self):
        """Test parsing inconsistent MAF file length_coords_mismatch.maf."""
        path = support.DATA / "MAF" / "length_coords_mismatch.maf"
        with Align.parse(path, "maf") as alignments:
            self.assertEqual(alignments.metadata["MAF Version"], "1")
            self.assertEqual(alignments.metadata["Scoring"], "autoMZ.v1")
            alignment = next(alignments)
            self.check_bundle_first_alignment(alignment, "mm8.chr10")
            with self.assertRaises(ValueError) as cm:
                next(alignments)
        self.assertEqual(
            str(cm.exception), "sequence size is incorrect (found 219, expected 319)"
        )

    def test_reading_bug2453(self):
        """Test parsing bug2453.maf."""
        path = support.DATA / "MAF" / "bug2453.maf"
        with Align.parse(path, "maf") as alignments:
            self.assertEqual(len(alignments.metadata), 3)
            self.check_ucsc_test_alignments(alignments)

    def test_reading_ucsc_test(self):
        """Test parsing ucsc_test.maf."""
        path = support.DATA / "MAF" / "ucsc_test.maf"

        def check(alignments):
            self.check_ucsc_test_header(alignments)
            self.check_ucsc_test_alignments(alignments)

        align_tests_common.assert_parse_lifecycle(self, path, "maf", check)

    def check_ucsc_test_header(self, alignments):
        self.assertEqual(len(alignments.metadata), 9)
        self.assertEqual(alignments.metadata["name"], "euArc")
        self.assertEqual(alignments.metadata["visibility"], "pack")
        self.assertEqual(alignments.metadata["mafDot"], "off")
        self.assertEqual(alignments.metadata["frames"], "multiz28wayFrames")
        self.assertEqual(
            alignments.metadata["speciesOrder"],
            ["hg16", "panTro1", "baboon", "mm4", "rn3"],
        )
        self.assertEqual(alignments.metadata["description"], "A sample alignment")

    def check_ucsc_test_alignments(self, alignments):
        self.assertEqual(alignments.metadata["MAF Version"], "1")
        self.assertEqual(alignments.metadata["Scoring"], "tba.v8")
        self.assertEqual(
            alignments.metadata["Comments"],
            [
                "tba.v8 (((human chimp) baboon) (mouse rat))",
                "multiz.v7",
                "maf_project.v5 _tba_right.maf3 mouse _tba_C",
                "single_cov2.v4 single_cov2 /dev/stdin",
            ],
        )
        expected = [
            (
                23262.0,
                ["hg16.chr7", "panTro1.chr6", "baboon", "mm4.chr6", "rn3.chr4"],
                [158545518, 161576975, 4622798, 151104725, 187371129],
                [
                    "AAA-GGGAATGTTAACCAAATGA---ATTGTCTCTTACGGTG",
                    "AAA-GGGAATGTTAACCAAATGA---ATTGTCTCTTACGGTG",
                    "AAA-GGGAATGTTAACCAAATGA---GTTGTCTCTTATGGTG",
                    "-AATGGGAATGTTAAGCAAACGA---ATTGTCTCTCAGTGTG",
                    "-AA-GGGGATGCTAAGCCAATGAGTTGTTGTCTCTCAATGTG",
                ],
                [
                    [
                        27578828,
                        27578829,
                        27578831,
                        27578831,
                        27578850,
                        27578850,
                        27578866,
                    ],
                    [
                        28741140,
                        28741141,
                        28741143,
                        28741143,
                        28741162,
                        28741162,
                        28741178,
                    ],
                    [116834, 116835, 116837, 116837, 116856, 116856, 116872],
                    [
                        53215344,
                        53215344,
                        53215346,
                        53215347,
                        53215366,
                        53215366,
                        53215382,
                    ],
                    [
                        81344243,
                        81344243,
                        81344245,
                        81344245,
                        81344264,
                        81344267,
                        81344283,
                    ],
                ],
                (373, 324, 49, 22),
            ),
            (
                5062.0,
                ["hg16.chr7", "panTro1.chr6", "baboon", "mm4.chr6", "rn3.chr4"],
                [158545518, 161576975, 4622798, 151104725, 187371129],
                ["TAAAGA", "TAAAGA", "TAAAGA", "TAAAGA", "taagga"],
                [
                    [27699739, 27699745],
                    [28862317, 28862323],
                    [241163, 241169],
                    [53303881, 53303887],
                    [81444246, 81444252],
                ],
                (60, 36, 24, 0),
            ),
            (
                6636.0,
                ["hg16.chr7", "panTro1.chr6", "baboon", "mm4.chr6"],
                [158545518, 161576975, 4622798, 151104725],
                ["gcagctgaaaaca", "gcagctgaaaaca", "gcagctgaaaaca", "ACAGCTGAAAATA"],
                [
                    [27707221, 27707234],
                    [28869787, 28869800],
                    [249182, 249195],
                    [53310102, 53310115],
                ],
                (78, 39, 39, 0),
            ),
        ]
        for idx, (score, ids, lengths, rows, coords, counts_tuple) in enumerate(
            expected
        ):
            alignment = next(alignments)
            self.assertAlmostEqual(alignment.score, score)
            self.assertEqual([s.id for s in alignment.sequences], ids)
            self.assertEqual([len(s) for s in alignment.sequences], lengths)
            self.assertEqual([alignment[i] for i in range(len(alignment))], rows)
            self.assertTrue(np.array_equal(alignment.coordinates, np.array(coords)))
            align_tests_common.assert_counts_summary(self, alignment, *counts_tuple)
            if idx == 0:
                self.assertEqual(
                    str(alignment),
                    """\
hg16.chr7  27578828 AAA-GGGAATGTTAACCAAATGA---ATTGTCTCTTACGGTG 27578866
panTro1.c  28741140 AAA-GGGAATGTTAACCAAATGA---ATTGTCTCTTACGGTG 28741178
baboon       116834 AAA-GGGAATGTTAACCAAATGA---GTTGTCTCTTATGGTG   116872
mm4.chr6   53215344 -AATGGGAATGTTAAGCAAACGA---ATTGTCTCTCAGTGTG 53215382
rn3.chr4   81344243 -AA-GGGGATGCTAAGCCAATGAGTTGTTGTCTCTCAATGTG 81344283
""",
                )
                self.assertEqual(
                    format(alignment, "maf"),
                    """\
a score=23262.000000
s hg16.chr7    27578828 38 + 158545518 AAA-GGGAATGTTAACCAAATGA---ATTGTCTCTTACGGTG
s panTro1.chr6 28741140 38 + 161576975 AAA-GGGAATGTTAACCAAATGA---ATTGTCTCTTACGGTG
s baboon         116834 38 +   4622798 AAA-GGGAATGTTAACCAAATGA---GTTGTCTCTTATGGTG
s mm4.chr6     53215344 38 + 151104725 -AATGGGAATGTTAAGCAAACGA---ATTGTCTCTCAGTGTG
s rn3.chr4     81344243 40 + 187371129 -AA-GGGGATGCTAAGCCAATGAGTTGTTGTCTCTCAATGTG

""",
                )
        self.assertRaises(StopIteration, next, alignments)


class TestAlign_writing(unittest.TestCase):
    def test_short_quality(self):
        """A missing quality character raises the original indexing error."""
        path = support.DATA / "MAF" / "ucsc_test.maf"
        with Align.parse(path, "maf") as alignments:
            alignment = next(alignments)
        alignment.sequences[0].annotations["quality"] = "9"
        with self.assertRaises(IndexError):
            format(alignment, "maf")

    def test_writing_ucsc_test(self):
        """Test reading and writing ucsc_test.maf."""
        path = support.DATA / "MAF" / "ucsc_test.maf"
        output = StringIO()
        with Align.parse(path, "maf") as alignments:
            n = Align.write(alignments, output, "maf")
        self.assertEqual(n, 3)
        output.seek(0)
        with open(path) as stream:
            line1 = next(output)
            line2 = next(stream)
            self.assertEqual(
                line1,
                'track name=euArc visibility=pack mafDot=off frames=multiz28wayFrames speciesOrder="hg16 panTro1 baboon mm4 rn3" description="A sample alignment"\n',
            )
            self.assertEqual(
                line2,
                'track name=euArc visibility=pack mafDot=off frames="multiz28wayFrames" speciesOrder="hg16 panTro1 baboon mm4 rn3" description="A sample alignment"\n',
            )
            for line1, line2 in zip(output, stream):
                if line1.startswith("a score="):
                    prefix1, score1 = line1.split("=")
                    prefix2, score2 = line2.split("=")
                    self.assertEqual(prefix1, prefix2)
                    self.assertAlmostEqual(float(score1), float(score2))
                else:
                    self.assertEqual(line1.strip(), line2.strip())

    def test_writing_bug2453(self):
        """Test reading and writing bug2453.maf."""
        path = support.DATA / "MAF" / "bug2453.maf"
        output = StringIO()
        with Align.parse(path, "maf") as alignments:
            n = Align.write(alignments, output, "maf")
        self.assertEqual(n, 3)
        output.seek(0)
        with open(path) as stream:
            for line1, line2 in zip(output, stream):
                if line1.startswith("a score="):
                    prefix1, score1 = line1.split("=")
                    prefix2, score2 = line2.split("=")
                    self.assertEqual(prefix1, prefix2)
                    self.assertAlmostEqual(float(score1), float(score2))
                else:
                    self.assertEqual(line1.strip(), line2.strip())

    def test_writing_bundle_without_target(self):
        """Test reading and writing bundle_without_target.maf."""
        path = support.DATA / "MAF" / "bundle_without_target.maf"
        output = StringIO()
        with Align.parse(path, "maf") as alignments:
            n = Align.write(alignments, output, "maf")
        self.assertEqual(n, 1)
        output.seek(0)
        with open(path) as stream:
            for line1, line2 in zip(output, stream):
                self.assertEqual(line1, line2)

    def test_writing_ucsc_mm9_chr10(self):
        """Test reading and writing ucsc_mm9_chr10.maf."""
        path = support.DATA / "MAF" / "ucsc_mm9_chr10.maf"
        output = StringIO()
        with Align.parse(path, "maf") as alignments:
            n = Align.write(alignments, output, "maf")
        self.assertEqual(n, 48)
        output.seek(0)
        with open(path) as stream:
            for line1, line2 in zip(output, stream):
                words1 = line1.split()
                words2 = line2.split()
                if line1.startswith("e "):
                    (
                        prefix1,
                        name1,
                        start1,
                        size1,
                        strand1,
                        length1,
                        status1,
                    ) = words1
                    (
                        prefix2,
                        name2,
                        start2,
                        size2,
                        strand2,
                        length2,
                        status2,
                    ) = words2
                    size1 = int(size1)
                    size2 = int(size2)
                    if size1 == 0 and strand1 != strand2:
                        start1 = int(start1)
                        start2 = int(start2)
                        length1 = int(length1)
                        length2 = int(length2)
                        self.assertEqual(prefix1, "e")
                        self.assertEqual(prefix2, "e")
                        self.assertEqual(name1, name2)
                        self.assertEqual(status1, status2)
                        self.assertEqual(size1, size2)
                        self.assertEqual(length1, length2)
                        self.assertEqual(start1, length2 - start2 - size2)
                        self.assertEqual(start2, length1 - start1 - size1)
                        continue
                self.assertEqual(words1, words2)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
