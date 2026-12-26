# Copyright 2012 by Wibowo Arindrarto.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for SearchIO BlastIO parsers."""

import unittest

import support

from Bio.SearchIO import parse
from Bio.SearchIO.BlastIO.blast_tab import _LONG_SHORT_MAP as all_fields

TEST_DIR = support.DATA / "Blast"
FMT = "blast-tab"

_STD_FIELDS = (
    "ident_pct",
    "aln_span",
    "mismatch_num",
    "gapopen_num",
    "query_start",
    "query_end",
    "hit_start",
    "hit_end",
    "evalue",
    "bitscore",
)
_EXT_FIELDS = (
    "bitscore_raw",
    "ident_num",
    "pos_num",
    "gap_num",
    "pos_pct",
    "query_frame",
    "hit_frame",
)

# Shared expected records for the tblastn 2.2.26+ fixture family (001..013).
# Query: (q_id, n_hits, q_len, [(hit_idx, hit_id, n_hsps, hit_len, [(hsp_idx, std, ext, seqs)])])
_TBLASTN_QUERIES = {
    "q0": ("random_s00", 0, None, []),
    "q1": (
        "gi|16080617|ref|NP_391444.1|",
        3,
        102,
        [
            (
                0,
                "gi|145479850|ref|XM_001425911.1|",
                1,
                4632,
                [
                    (
                        0,
                        (34.88, 43, 28, 0, 30, 73, 1743, 1872, 1e-05, 34.7),
                        (78, 15, 26, 0, 60.47, 0, 1),
                        (
                            "PDSNIETKEGTYVGLADTHTIEVTVDNEPVSLDITEESTSDLD",
                            "PKTATGTKKGTIIGLLSIHTILFILTSHALSLEVKEQT*KDID",
                        ),
                    )
                ],
            ),
            (
                -1,
                "gi|115975252|ref|XM_001180111.1|",
                1,
                None,
                [
                    (
                        0,
                        (33.90, 59, 31, 1, 43, 94, 1056, 1233, 1e-04, 31.6),
                        (70.0, 20, 29, 8, 49.15, 0, 1),
                        (
                            "GLADTHTIEVTVDNEPVSLDITEESTSDLDKFNSG--------DKVTITYEKNDEGQLL",
                            "GLVPDHTLILPVGHYQSMLDLTEEVQTELDQFKSALRKYYLSKGKTCVIYERNFRTQHL",
                        ),
                    )
                ],
            ),
        ],
    ),
    "q2": (
        "gi|11464971:4-101",
        5,
        98,
        [
            (
                0,
                "gi|350596019|ref|XM_003360601.2|",
                2,
                772,
                [
                    (
                        0,
                        (95.92, 98, 4, 0, 0, 98, 94, 388, 2e-67, 199),
                        (506.0, 94, 96, 0, 97.96, 0, 2),
                        (
                            "KRIREGYLVKKGSVFNTWKPMWVVLLEDGIEFYKKKSDNSPKGMIPLKGSTLTSPCQDFGKRMFVLKITTTKQQDHFFQAAFLEERDAWVRDIKKAIK",
                            "KRIREGYLVKKGSMFNTWKPMWVILLEDGIEFYKKKSDNSPKGMIPLKGSTLTSPCQDFGKRMFVFKITTTKQQDHFFQAAFLEERDGWVRDIKKAIK",
                        ),
                    ),
                    (
                        -1,
                        (29.58, 71, 46, 2, 29, 96, 541, 754, 4e-05, 32.7),
                        (73.0, 21, 33, 4, 46.48, 0, 2),
                        (
                            "IEFYKKKSDNSPKGMIPLKGSTLTS-PCQDFGKRMFVLK---ITTTKQQDHFFQAAFLEERDAWVRDIKKA",
                            "LHYYDPAGGEDPLGAIHLRGCVVTSVESNTDGKNGFLWERAXXITADEVHYFLQAANPKERTEWIKAIQVA",
                        ),
                    ),
                ],
            )
        ],
    ),
}

_COMMENTED = {
    "program": "tblastn",
    "target": "db/minirefseq_mrna",
    "version": "2.2.26+",
}
_UNKNOWN = {
    "program": "<unknown program>",
    "target": "<unknown target>",
    "version": "<unknown version>",
}


class BlastTabCases(unittest.TestCase):
    """Tests for the tab-separated BLAST parser."""

    def test_tab_2228_tblastn_001(self):
        """Test parsing TBLASTN 2.2.28+ tabular output with custom fields."""
        qresults = list(
            parse(
                TEST_DIR / "tab_2228_tblastn_001.txt",
                FMT,
                fields=["evalue", "sallseqid", "qseqid"],
                comments=True,
            )
        )
        self.assertEqual(1, len(qresults))
        self.assertEqual(10, len(qresults[0].hits))
        self.assertEqual(
            qresults[0]["gi|148227873|ref|NM_001095167.1|"],
            qresults[0]["gi|55250552|gb|BC086280.1|"],
        )
        self.assertEqual(
            (0.0, 8e-173), (qresults[0][0][0].evalue, qresults[0][-1][0].evalue)
        )

    def test_tab_2228_tblastx_001(self):
        """Test parsing TBLASTX 2.2.28+ tabular output with all fields."""
        qresults = list(
            parse(
                TEST_DIR / "tab_2228_tblastx_001.txt",
                FMT,
                fields=list(all_fields.values()),
                comments=True,
            )
        )
        self.assertEqual(
            (1, 192, 243),
            (len(qresults), len(qresults[0].hits), sum(len(x) for x in qresults[0])),
        )
        self.assertEqual(
            qresults[0]["gi|31126987|gb|AY255526.2|"],
            qresults[0]["gi|31342050|ref|NM_181083.2|"],
        )
        hit = qresults[0][0]
        self.assertEqual(["NM_001183135", "EF059095"], hit.accession_all)
        self.assertEqual(["32630", "559292"], hit.tax_ids)
        self.assertEqual(
            (["N/A", "N/A"], ["N/A", "N/A"], ["N/A"], ["N/A"]),
            (hit.sci_names, hit.com_names, hit.blast_names, hit.super_kingdoms),
        )
        self.assertEqual("Saccharomyces cerevisiae S288c Mon2p (MON2), mRNA", hit.title)
        self.assertEqual(
            [
                "Saccharomyces cerevisiae S288c Mon2p (MON2), mRNA",
                "Synthetic construct Saccharomyces cerevisiae clone FLH203015.01X MON2, complete sequence",
            ],
            hit.title_all,
        )
        self.assertEqual(("N/A", 100.0), (hit.strand, hit.query_coverage))
        self.assertEqual(
            [99.0, 99.0, 99.0, 99.0], [hsp.query_coverage for hsp in hit[:4]]
        )
        self.assertEqual((73.0, 12.0), (hit[5].query_coverage, hit[6].query_coverage))

    def test_tab_2226_tblastn_005_comments_false(self):
        """Test parsing commented TBLASTN output raises ValueError when comments=False."""
        with self.assertRaises(ValueError):
            next(parse(TEST_DIR / "tab_2226_tblastn_005.txt", FMT))

    def test_tab_2226_tblastn_cases(self):
        """Test parsing TBLASTN 2.2.26+ tabular output variants (001..013)."""
        rid_meta = {
            "program": "tblastn",
            "target": "refseq_rna",
            "version": "2.2.26+",
            "rid": "X76FDCG9016",
        }
        cases = [
            (
                "tab_2226_tblastn_001.txt",
                {},
                ["q1", "q2"],
                None,
                _STD_FIELDS,
                False,
                False,
            ),
            ("tab_2226_tblastn_002.txt", {}, [], None, (), False, False),
            ("tab_2226_tblastn_003.txt", {}, ["q1"], None, _STD_FIELDS, False, False),
            ("tab_2226_tblastn_004.txt", {}, ["q2"], None, _STD_FIELDS, False, False),
            (
                "tab_2226_tblastn_005.txt",
                {"comments": True},
                ["q0", "q1", "q2"],
                _COMMENTED,
                _STD_FIELDS,
                False,
                False,
            ),
            (
                "tab_2226_tblastn_006.txt",
                {"comments": True},
                ["q0"],
                _COMMENTED,
                (),
                False,
                False,
            ),
            (
                "tab_2226_tblastn_007.txt",
                {"comments": True},
                ["q1"],
                _COMMENTED,
                _STD_FIELDS,
                False,
                False,
            ),
            (
                "tab_2226_tblastn_008.txt",
                {"comments": True},
                ["q2"],
                _COMMENTED,
                _STD_FIELDS,
                False,
                False,
            ),
            (
                "tab_2226_tblastn_009.txt",
                {"fields": ("qseqid", "sseqid")},
                ["q1", "q2"],
                _UNKNOWN,
                (),
                False,
                False,
            ),
            (
                "tab_2226_tblastn_010.txt",
                {"comments": True},
                ["q0", "q1", "q2"],
                _COMMENTED,
                ("evalue", "bitscore"),
                False,
                False,
            ),
            (
                "tab_2226_tblastn_011.txt",
                {"comments": True},
                ["q0", "q1", "q2"],
                _COMMENTED,
                _STD_FIELDS + _EXT_FIELDS,
                True,
                True,
            ),
            (
                "tab_2226_tblastn_012.txt",
                {"comments": True},
                ["q0", "q1", "q2"],
                rid_meta,
                None,
                False,
                False,
            ),
            (
                "tab_2226_tblastn_013.txt",
                {"fields": "qseq std sseq"},
                ["q1"],
                _UNKNOWN,
                _STD_FIELDS,
                True,
                False,
            ),
        ]
        for filename, kwargs, qkeys, meta, fields, check_seqs, check_ext in cases:
            with self.subTest(filename=filename):
                qresults = list(parse(TEST_DIR / filename, FMT, **kwargs))
                self.assertEqual(len(qkeys), len(qresults))
                for qresult, qkey in zip(qresults, qkeys):
                    q_id, n_hits, q_len, hit_specs = _TBLASTN_QUERIES[qkey]
                    for attr, val in (meta or {}).items():
                        self.assertEqual(val, getattr(qresult, attr))
                    self.assertEqual((q_id, n_hits), (qresult.id, len(qresult)))
                    if check_ext and q_len is not None:
                        self.assertEqual(
                            (q_id, q_id, "0", q_len),
                            (
                                qresult.accession,
                                qresult.accession_version,
                                qresult.gi,
                                qresult.seq_len,
                            ),
                        )
                    if fields is None:
                        continue
                    for hit_i, hit_id, n_hsps, hit_len, hsp_specs in hit_specs:
                        hit = qresult[hit_i]
                        self.assertEqual(
                            (hit_id, q_id, n_hsps), (hit.id, hit.query_id, len(hit))
                        )
                        if check_ext:
                            self.assertEqual(
                                (hit_id, hit_id), (hit.accession, hit.accession_version)
                            )
                            if hit_len is not None:
                                self.assertEqual(
                                    ([hit_id], "0", "0", hit_len),
                                    (hit.id_all, hit.gi, hit.gi_all, hit.seq_len),
                                )
                        for hsp_i, std_vals, ext_vals, (qseq, hseq) in hsp_specs:
                            hsp = hit.hsps[hsp_i]
                            self.assertEqual((hit_id, q_id), (hsp.hit_id, hsp.query_id))
                            expected = dict(
                                zip(_STD_FIELDS + _EXT_FIELDS, std_vals + ext_vals)
                            )
                            self.assertEqual(
                                [expected[f] for f in fields],
                                [getattr(hsp, f) for f in fields],
                            )
                            if check_seqs:
                                self.assertEqual(
                                    (qseq, hseq), (hsp.query.seq, hsp.hit.seq)
                                )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
