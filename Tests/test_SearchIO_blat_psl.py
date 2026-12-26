# Copyright 2012 by Wibowo Arindrarto.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for SearchIO BlatIO parsers."""

import unittest
from io import StringIO

import support

from Bio import Align
from Bio import BiopythonParserWarning
from Bio.SearchIO import parse
from Bio.SearchIO import read
from Bio.SearchIO import write
from Bio.SearchIO._model import Hit
from Bio.SearchIO._model import HSP
from Bio.SearchIO._model import QueryResult

TEST_DIR = support.DATA / "Blat"
FMT = "blat-psl"

# Shared expected PSL/PSLX query specs:
# query: (id, seq_len, n_hits, [(hit_idx, hit_id, hit_len, n_hsps, [(hsp_idx, stats, q_ranges, h_ranges, seqs)])])
# stats: (match, rep, mism, n, q_go, q_g, h_go, h_g, q_strand, q_start, q_end, h_start, h_end)
_HG18 = (
    "hg18_dna",
    33,
    3,
    [
        (
            0,
            "chr4",
            191154276,
            1,
            [
                (
                    0,
                    (16, 0, 0, 0, 0, 0, 0, 0, 1, 11, 27, 61646095, 61646111),
                    [(11, 27)],
                    [(61646095, 61646111)],
                    [("aggtaaactgccttca", "aggtaaactgccttca")],
                )
            ],
        ),
        (
            1,
            "chr1",
            249250621,
            1,
            [
                (
                    0,
                    (33, 0, 0, 0, 0, 0, 0, 0, 1, 0, 33, 10271783, 10271816),
                    [(0, 33)],
                    [(10271783, 10271816)],
                    [
                        (
                            "atgagcttccaaggtaaactgccttcaagattc",
                            "atgagcttccaaggtaaactgccttcaagattc",
                        )
                    ],
                )
            ],
        ),
        (
            2,
            "chr2",
            243199373,
            1,
            [
                (
                    0,
                    (17, 0, 0, 0, 0, 0, 0, 0, -1, 8, 25, 53575980, 53575997),
                    [(8, 25)],
                    [(53575980, 53575997)],
                    [("aaggcagtttaccttgg", "aaggcagtttaccttgg")],
                )
            ],
        ),
    ],
)

_HG19 = (
    "hg19_dna",
    50,
    10,
    [
        (
            0,
            "chr9",
            141213431,
            1,
            [
                (
                    0,
                    (38, 0, 3, 0, 0, 0, 0, 0, 1, 9, 50, 85737865, 85737906),
                    [(9, 50)],
                    [(85737865, 85737906)],
                    [
                        (
                            "acaaaggggctgggcgtggtggctcacacctgtaatcccaa",
                            "acaaaggggctgggcgcagtggctcacgcctgtaatcccaa",
                        )
                    ],
                )
            ],
        ),
        (
            1,
            "chr8",
            146364022,
            1,
            [
                (
                    0,
                    (41, 0, 0, 0, 0, 0, 0, 0, 1, 8, 49, 95160479, 95160520),
                    [(8, 49)],
                    [(95160479, 95160520)],
                    [
                        (
                            "cacaaaggggctgggcgtggtggctcacacctgtaatccca",
                            "cacaaaggggctgggcgtggtggctcacacctgtaatccca",
                        )
                    ],
                )
            ],
        ),
        (
            2,
            "chr22",
            51304566,
            2,
            [
                (
                    0,
                    (33, 0, 3, 0, 0, 0, 0, 0, 1, 11, 47, 42144400, 42144436),
                    [(11, 47)],
                    [(42144400, 42144436)],
                    [
                        (
                            "aaaggggctgggcgtggtggctcacacctgtaatcc",
                            "aaaggggctgggcgtggtagctcatgcctgtaatcc",
                        )
                    ],
                ),
                (
                    1,
                    (35, 0, 2, 0, 0, 0, 0, 0, -1, 12, 49, 48997405, 48997442),
                    [(12, 49)],
                    [(48997405, 48997442)],
                    [
                        (
                            "tgggattacaggtgtgagccaccacgcccagcccctt",
                            "tgggattacaggcgggagccaccacgcccagcccctt",
                        )
                    ],
                ),
            ],
        ),
        (
            3,
            "chr2",
            243199373,
            2,
            [
                (
                    0,
                    (43, 0, 1, 0, 1, 4, 0, 0, 1, 1, 49, 183925984, 183926028),
                    [(1, 7), (11, 49)],
                    [(183925984, 183925990), (183925990, 183926028)],
                    [
                        ("aaaaat", "aaaaat"),
                        (
                            "aaaggggctgggcgtggtggctcacacctgtaatccca",
                            "aaaggggctgggcgtggtggctcacgcctgtaatccca",
                        ),
                    ],
                ),
                (
                    1,
                    (35, 0, 1, 0, 0, 0, 0, 0, -1, 13, 49, 120641740, 120641776),
                    [(13, 49)],
                    [(120641740, 120641776)],
                    [
                        (
                            "tgggattacaggtgtgagccaccacgcccagcccct",
                            "tgggattacaggcgtgagccaccacgcccagcccct",
                        )
                    ],
                ),
            ],
        ),
        (
            4,
            "chr19",
            59128983,
            3,
            [
                (
                    0,
                    (34, 0, 2, 0, 0, 0, 1, 134, 1, 10, 46, 35483340, 35483510),
                    [(10, 35), (35, 46)],
                    [(35483340, 35483365), (35483499, 35483510)],
                    [
                        ("caaaggggctgggcgtggtggctca", "caaaggggctgggcgtagtggctga"),
                        ("cacctgtaatc", "cacctgtaatc"),
                    ],
                ),
                (
                    1,
                    (39, 0, 0, 0, 0, 0, 0, 0, -1, 10, 49, 54017130, 54017169),
                    [(10, 49)],
                    [(54017130, 54017169)],
                    [
                        (
                            "tgggattacaggtgtgagccaccacgcccagcccctttg",
                            "tgggattacaggtgtgagccaccacgcccagcccctttg",
                        )
                    ],
                ),
                (
                    2,
                    (36, 0, 3, 0, 0, 0, 0, 0, -1, 10, 49, 553742, 553781),
                    [(10, 49)],
                    [(553742, 553781)],
                    [
                        (
                            "tgggattacaggtgtgagccaccacgcccagcccctttg",
                            "tgggatgacaggggtgaggcaccacgcccagcccctttg",
                        )
                    ],
                ),
            ],
        ),
    ],
)

_CAG_35_001 = (
    "CAG33136.1",
    230,
    2,
    [
        (
            0,
            "chr13",
            114364328,
            6,
            [
                (
                    0,
                    (52, 0, 0, 0, 0, 0, 0, 0, 0, 61, 113, 75566694, 75566850),
                    [(61, 113)],
                    [(75566694, 75566850)],
                    None,
                )
            ],
        )
    ],
)

_CAG_35_002 = (
    "CAG33136.1",
    230,
    3,
    [
        (
            -1,
            "KI537194",
            37111980,
            1,
            [
                (
                    -1,
                    (204, 0, 6, 0, 1, 20, 1, 1, 0, 0, 230, 20872390, 20873021),
                    [(0, 183), (203, 230)],
                    [(20872472, 20873021), (20872390, 20872471)],
                    None,
                )
            ],
        )
    ],
)


class BlatPslCases(unittest.TestCase):
    """Tests for BLAT PSL and PSLX parsing."""

    def _check_file(self, filename, expected_queries, pslx=False):
        qresults = list(parse(TEST_DIR / filename, FMT, pslx=pslx))
        self.assertEqual(len(expected_queries), len(qresults))
        for qresult in qresults:
            for hit in qresult:
                self.assertEqual(qresult.id, hit.query_id)
                for hsp in hit:
                    self.assertEqual((hit.id, qresult.id), (hsp.hit_id, hsp.query_id))
        for qresult, (q_id, q_len, n_hits, hit_specs) in zip(
            qresults, expected_queries
        ):
            self.assertEqual(
                (q_id, "blat", q_len, n_hits),
                (qresult.id, qresult.program, qresult.seq_len, len(qresult)),
            )
            for hit_i, hit_id, hit_len, n_hsps, hsp_specs in hit_specs:
                hit = qresult[hit_i]
                self.assertEqual(
                    (hit_id, hit_len, n_hsps), (hit.id, hit.seq_len, len(hit.hsps))
                )
                for hsp_i, stats, q_ranges, h_ranges, seqs in hsp_specs:
                    hsp = hit.hsps[hsp_i]
                    actual_stats = (
                        hsp.match_num,
                        hsp.match_rep_num,
                        hsp.mismatch_num,
                        hsp.n_num,
                        hsp.query_gapopen_num,
                        hsp.query_gap_num,
                        hsp.hit_gapopen_num,
                        hsp.hit_gap_num,
                        hsp[0].query_strand,
                        hsp.query_start,
                        hsp.query_end,
                        hsp.hit_start,
                        hsp.hit_end,
                    )
                    self.assertEqual(stats, actual_stats)
                    self.assertEqual(len(q_ranges), len(hsp))
                    self.assertEqual(q_ranges, hsp.query_range_all)
                    self.assertEqual(h_ranges, hsp.hit_range_all)
                    self.assertEqual([e - s for s, e in q_ranges], hsp.query_span_all)
                    self.assertEqual([e - s for s, e in h_ranges], hsp.hit_span_all)
                    self.assertEqual([s for s, _ in q_ranges], hsp.query_start_all)
                    self.assertEqual([e for _, e in q_ranges], hsp.query_end_all)
                    self.assertEqual([s for s, _ in h_ranges], hsp.hit_start_all)
                    self.assertEqual([e for _, e in h_ranges], hsp.hit_end_all)
                    if pslx and seqs is not None:
                        self.assertEqual(
                            seqs,
                            [
                                (str(q.seq), str(h.seq))
                                for q, h in zip(hsp.query_all, hsp.hit_all)
                            ],
                        )
        return qresults

    def test_psl_and_pslx_cases(self):
        """Test parsing BLAT 34/35 PSL and PSLX output variants."""
        cases = [
            ("psl_34_001.psl", [_HG18, _HG19], False),
            ("psl_34_002.psl", [], False),
            ("psl_34_003.psl", [_HG18], False),
            ("psl_34_004.psl", [_HG19], False),
            ("psl_34_005.psl", [_HG18, _HG19], False),
            ("psl_35_001.psl", [_CAG_35_001], False),
            ("psl_35_002.psl", [_CAG_35_002], False),
            ("pslx_34_001.pslx", [_HG18, _HG19], True),
            ("pslx_34_002.pslx", [], True),
            ("pslx_34_003.pslx", [_HG18], True),
            ("pslx_34_004.pslx", [_HG19], True),
            ("pslx_34_005.pslx", [_HG18, _HG19], True),
        ]
        for filename, expected, pslx in cases:
            with self.subTest(filename=filename, pslx=pslx):
                qresults = self._check_file(filename, expected, pslx=pslx)
                if filename == "psl_35_002.psl":
                    self.assertEqual(-1, qresults[0][-1].hsps[-1][0].hit_strand)

    def test_pslx_35_002(self):
        """Test parsing protein-vs-translated-DNA PSLX output (pslx_35_002.pslx)."""
        qresults = self._check_file("pslx_35_002.pslx", [_CAG_35_002], pslx=True)
        hsp = qresults[0][-1].hsps[0]
        self.assertEqual(-1, hsp[0].hit_strand)
        self.assertEqual(
            "MEGQRWLPLEANPEVTNQFLKQLGLHPNWQFVDVY", hsp.query_all[0].seq[:35]
        )
        self.assertEqual(
            "ETSAHEGQTEAPSIDEKVDLHFIALVHVDGHLYEL", hsp.query_all[0].seq[-35:]
        )
        self.assertEqual("DAIEVCKKFMERDPDELRFNAIALSAA", hsp.query_all[1].seq)
        self.assertEqual("MESQRWLPLEANPEVTNQFLKQLGLHPNWQCVDVY", hsp.hit_all[0].seq[:35])
        self.assertEqual(
            "ETSAHEGQTEAPNIDEKVDLHFIALVHVDGHLYEL", hsp.hit_all[0].seq[-35:]
        )
        self.assertEqual("DAIEVCKKFMERDPDELRFNAIALSAA", hsp.hit_all[1].seq)


class BlatPslBackwardsBlocks(unittest.TestCase):
    """A real BLAT -prot row whose query blocks run backwards (biopython#4196)."""

    path = TEST_DIR / "psl_backwards_blocks.psl"

    def setUp(self):
        with open(self.path) as handle:
            self.row = handle.read().splitlines()[-1]

    def read(self, text, column):
        """Parse one PSL row, checking it warns about column, return its HSP."""
        with self.assertWarns(BiopythonParserWarning) as cm:
            self.qresult = read(StringIO(text), FMT)
        message = str(cm.warning)
        self.assertIn("blocks that run backwards", message)
        self.assertTrue(message.endswith(": " + column), message)
        return self.qresult[0][0]

    def write(self):
        """Write the parsed row back out as PSL and return it."""
        handle = StringIO()
        write(self.qresult, handle, FMT)
        return handle.getvalue().rstrip("\n")

    def assert_same_blocks(self, hsp, text):
        """Check Bio.Align reads the same blocks and columns from the row."""
        alignment = next(Align.parse(StringIO(text), "psl"))
        hit_blocks, query_blocks = alignment.aligned
        self.assertEqual(len(hsp), len(query_blocks))
        for fragment, hit_block, query_block in zip(hsp, hit_blocks, query_blocks):
            self.assertEqual(fragment.hit_range, tuple(sorted(hit_block)))
            self.assertEqual(fragment.query_range, tuple(sorted(query_block)))
        self.assertEqual(format(alignment, "psl").rstrip("\n"), text)

    def test_plus_strand(self):
        hsp = self.read(self.row, "qEnd 1072 but HSP.query_end 1073")
        self.assertEqual(len(hsp), 18)
        self.assertEqual((hsp.query_range, hsp.hit_range), ((188, 1073), (188, 1509)))
        self.assertEqual(
            (set(hsp.query_strand_all), set(hsp.hit_strand_all)), ({1}, {1})
        )
        self.assertEqual(
            (hsp[15].query_range, hsp[-1].query_range), ((994, 1073), (1041, 1072))
        )
        self.assertEqual(
            hsp.query_span_all,
            [33, 133, 22, 61, 41, 100, 19, 32, 68, 71, 28, 34, 76, 30, 103, 79, 90, 31],
        )
        self.assertEqual(hsp.query_span_all, hsp.hit_span_all)
        self.assertEqual(hsp.query_gap_num, -167)
        sliced = hsp[15:17]
        self.assertEqual(
            (sliced.query_range, sliced.hit_range), ((951, 1073), (1244, 1439))
        )
        self.assertEqual(self.write(), self.row)
        self.assert_same_blocks(hsp, self.row)

    def test_minus_strand(self):
        cols = self.row.split("\t")
        cols[8] = "-"
        cols[11:13] = ["80", "964"]
        row = "\t".join(cols)
        hsp = self.read(row, "qStart 80 but HSP.query_start 79")
        self.assertEqual(hsp.query_range, (79, 964))
        self.assertEqual(set(hsp.query_strand_all), {-1})
        self.assertEqual(
            (hsp[0].query_range, hsp[15].query_range), ((931, 964), (79, 158))
        )
        self.assertEqual(self.write(), row)
        self.assert_same_blocks(hsp, row)

    def test_reversed_columns_refused(self):
        with open(TEST_DIR / "psl_34_004.psl") as handle:
            row = handle.read().splitlines()[8]
        cols = row.split("\t")
        self.assertEqual(cols[18:21], ["6,38,", "1,11,", "183925984,183925990,"])
        cols[11:13] = ["11", "7"]
        cols[15:17] = ["183925990", "183925990"]
        cols[18:21] = ["38,6,", "11,1,", "183925990,183925984,"]
        with self.assertRaisesRegex(ValueError, "has qStart 11, but its blocks"):
            read(StringIO("\t".join(cols)), FMT)

    def test_write_reordered_fragments(self):
        qresult = next(parse(TEST_DIR / "psl_34_004.psl", FMT))
        hit = qresult["chr4"]
        hsp = hit[0]
        self.assertEqual((len(hsp), hsp[0].query_strand), (2, -1))
        reordered = HSP(list(reversed(hsp.fragments)))
        for attr in (
            "match_num",
            "mismatch_num",
            "match_rep_num",
            "n_num",
            "query_gapopen_num",
            "query_gap_num",
            "hit_gapopen_num",
            "hit_gap_num",
            "_has_hit_strand",
        ):
            setattr(reordered, attr, getattr(hsp, attr))
        new_hit = Hit([reordered])
        new_hit.seq_len = hit.seq_len
        new_qresult = QueryResult([new_hit], qresult.id)
        new_qresult.seq_len = qresult.seq_len
        handle = StringIO()
        write(new_qresult, handle, FMT)
        cols = handle.getvalue().splitlines()[-1].split("\t")
        self.assertEqual(
            cols[8:17],
            [
                "-",
                "hg19_dna",
                "50",
                "11",
                "49",
                "chr4",
                "191154276",
                "37558157",
                "37558191",
            ],
        )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
