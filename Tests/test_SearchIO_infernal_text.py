# Copyright 2024 by Samuel Prince. All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Tests for SearchIO InfernalIO infernal-text parser."""

import io
import os
import unittest

import support
from search_tests_common import run_python

from Bio.SearchIO import parse

TEST_DIR = support.DATA / "Infernal"
FMT = "infernal-text"

_U2_Q = (
    "U2",
    193,
    "RF00004",
    "U2 spliceosomal RNA",
    "cmsearch",
    "1.1.4",
    "GCA_000146045.2.fasta",
)
_5S_Q = (
    "5S_rRNA",
    119,
    "RF00001",
    "5S ribosomal RNA",
    "cmsearch",
    "1.1.4",
    "GCA_000146045.2.fasta",
)

# Fragment tuples: (qstart, qend, hstart, hend, strand, qseq, hseq, aln_dict)
_U2_FRAGS = [
    (
        1,
        112,
        681763,
        681858,
        -1,
        "AUacCUUCucgGCcUUUUgGCuaaGAUCAAGUGUAGUAUCUGUUCUUauCAGUuUAAuAuCUGauAuggcccccAuugggggccaau-uauaUUAaauuaAUUUUUggaacua",
        "AUC---UCUUUGCCUUUUGGCUUAGAUCAAGUGUAGUAUCUGUUCUUUUCAGUGUAACAACUGAAAUGA-CCUCAAUGAGGCUCAUUaCCUUUUAAUUUG-------------",
        {
            "PP": "***...************************************************************999.****************86555555555443.............",
            "NC": "                                                                     v           v                               ",
            "CS": "::::::<<<-<<<<____>>>>->>>,,,,,,,,,,,,,,,,,,,,<<<<<<________>>>>>>,<<<<<<<___>>>>>>>,,,.,,,,,,,,,,,,,,,,,,,,,,,,,",
            "similarity": "AU+   UCU+:GCCUUUUGGC:+AGAUCAAGUGUAGUAUCUGUUCUU:UCAGU+UAA+A+CUGA:AUG: CC:CA+UG:GG+:CA+U   U+UUAA+UU              ",
        },
    ),
    (
        186,
        193,
        681747,
        681754,
        -1,
        "Acccuuu",
        "ACAUUUU",
        {"PP": "*******", "NC": "       ", "CS": ":::::::", "similarity": "AC +UUU"},
    ),
]
_5S_FRAG = (
    1,
    119,
    459676,
    459796,
    0,
    "gccuGcggcCAUAccagcgcgaAagcACcgGauCCCAUCcGaACuCc-gAAguUAAGcgcgcUugggCcagggUA-GUAcuagGaUGgGuGAcCuCcUGggAAgaccagGugccgCaggcc",
    "GGUUGCGGCCAUAUCUACCAGAAAGCACCGUUUCCCGUCCGAUCAACuGUAGUUAAGCUGGUAAGAGCCUGACCGaGUAGUGUAGUGGGUGACCAUACGCGAAACUCAGGUGCUGCAAUCU",
    {
        "PP": "***********************************************99***********************8756***************************9*****************",
        "NC": "                                                                               vv                  vv                    ",
        "CS": "(((((((((,,,,<<-<<<<<---<<--<<<<<<______>>-->>>.>-->>---->>>>>-->><<<-<<---.-<-<<-----<<____>>----->>->-->>->>>))))))))):",
        "similarity": "G::UGC:GCCAUA:C :C::GAAAGCACCG :UCCC+UCCGA C: C G AGUUAAGC::G: +G:GCC G:    GUA  +  +UGGGUGACC+   G  AA  :CAGGUGC:GCA::C+",
    },
)


class _InfernalCheckMixin:
    def _check_qresult(self, qr, expected, n_hits):
        self.assertEqual(len(qr), n_hits)
        self.assertEqual(
            (
                qr.id,
                qr.seq_len,
                qr.accession,
                qr.description,
                qr.program,
                qr.version,
                qr.target,
            ),
            expected,
        )

    def _check_hsp(self, hsp, expected, n_frags):
        # expected: (model, trunc, gc, evalue, bitscore, bias, inc, qs, qe, qet, hs, he, het, acc)
        self.assertEqual(len(hsp), n_frags)
        actual = (
            hsp.model,
            hsp.truncated,
            hsp.gc,
            hsp.evalue,
            hsp.bitscore,
            hsp.bias,
            hsp.is_included,
            hsp.query_start,
            hsp.query_end,
            hsp.query_endtype,
            hsp.hit_start,
            hsp.hit_end,
            hsp.hit_endtype,
            hsp.avg_acc,
        )
        self.assertEqual(actual, expected)

    def _check_frags(self, hsp, specs):
        for frag, (qs, qe, hs, he, strand, qseq, hseq, aln) in zip(hsp, specs):
            self.assertEqual(
                (
                    frag.query_start,
                    frag.query_end,
                    frag.hit_start,
                    frag.hit_end,
                    frag.hit_strand,
                ),
                (qs, qe, hs, he, strand),
            )
            if qseq is not None:
                self.assertEqual((frag.query.seq, frag.hit.seq), (qseq, hseq))
            for k, v in (aln or {}).items():
                self.assertEqual(frag.aln_annotation[k], v)


class CmscanCases(_InfernalCheckMixin, unittest.TestCase):
    """Test parsing cmscan output."""

    def test_cmscan(self):
        """Test parsing infernal-text, cmscan, multiple queries."""
        qresults = list(parse(TEST_DIR / "cmscan_115_IRES_5S_U2_Yeast.txt", FMT))
        self.assertEqual(
            [q.id for q in qresults],
            [
                "ENA|BK006935|BK006935.2",
                "ENA|BK006936|BK006936.2",
                "ENA|BK006937|BK006937.2",
            ],
        )
        q0 = qresults[0]
        self.assertEqual(
            (len(q0), q0.seq_len, q0.description, q0.program, q0.version, q0.target),
            (1, 230218, "<unknown description>", "cmscan", "1.1.5", "IRES_5S_U2.cm"),
        )
        hit = q0[0]
        self.assertEqual(
            (len(hit), hit.id, hit.description, hit.query_id),
            (2, "U2", "U2 spliceosomal RNA", q0.id),
        )
        self._check_hsp(
            hit[0],
            (
                "cm",
                "no",
                0.44,
                0.91,
                13.5,
                0.0,
                False,
                1,
                193,
                "[]",
                52929,
                53083,
                "..",
                0.80,
            ),
            2,
        )
        self._check_frags(
            hit[0],
            [
                (1, 46, 52929, 52974, 0, None, None, None),
                (84, 193, 52977, 53083, 0, None, None, None),
            ],
        )
        self.assertEqual(
            (hit[1].query_start, hit[1].query_end, hit[1].hit_start, hit[1].hit_end),
            (1, 193, 196389, 196571),
        )
        h1 = qresults[1][0]
        self.assertEqual(
            (len(qresults[1]), len(h1), h1.id, h1[0].hit_start, h1[0].hit_end),
            (1, 1, "U2", 681747, 681858),
        )


class CmsearchCases(_InfernalCheckMixin, unittest.TestCase):
    """Test parsing cmsearch output."""

    def test_cmsearch_1q_0m(self):
        """Test parsing cmsearch with one query and no hits."""
        qresults = list(parse(TEST_DIR / "cmsearch_114_IRES_Yeast.txt", FMT))
        self.assertEqual(len(qresults), 1)
        self._check_qresult(
            qresults[0],
            (
                "IRES_HCV",
                352,
                "RF00061",
                "Hepatitis C virus internal ribosome entry site",
                "cmsearch",
                "1.1.4",
                "GCA_000146045.2.fasta",
            ),
            0,
        )

    def test_cmsearch_u2_wrapped_and_notextw(self):
        """Test parsing cmsearch U2 single hit (wrapped and --notextw)."""
        hsp_exp = (
            "cm",
            "no",
            0.33,
            5.9e-20,
            98.7,
            0.1,
            True,
            1,
            193,
            "[]",
            681747,
            681858,
            "..",
            0.91,
        )
        for filename in (
            "cmsearch_114_U2_Yeast.txt",
            "cmsearch_114_U2_Yeast_notextw.txt",
        ):
            with self.subTest(filename=filename):
                qresults = list(parse(TEST_DIR / filename, FMT))
                self.assertEqual(len(qresults), 1)
                self._check_qresult(qresults[0], _U2_Q, 1)
                hit = qresults[0][0]
                self.assertEqual(
                    (len(hit), hit.id, hit.query_id),
                    (1, "ENA|BK006936|BK006936.2", "U2"),
                )
                self._check_hsp(hit[0], hsp_exp, 2)
                self._check_frags(hit[0], _U2_FRAGS)

    def test_cmsearch_u2_full_and_shuffled(self):
        """Test parsing multi-hit cmsearch output (full and shuffled non-consecutive hits)."""
        qr = next(parse(TEST_DIR / "cmsearch_114_U2_Yeast_full.txt", FMT))
        self._check_qresult(qr, _U2_Q, 5)
        self.assertEqual((len(qr[1]), qr[1].id), (1, "ENA|BK006948|BK006948.2"))
        self._check_hsp(
            qr[1][0],
            (
                "cm",
                "no",
                0.39,
                0.49,
                19.8,
                0.0,
                False,
                1,
                193,
                "[]",
                737324,
                737498,
                "..",
                0.96,
            ),
            3,
        )
        self._check_frags(
            qr[1][0],
            [
                (
                    1,
                    52,
                    737448,
                    737498,
                    -1,
                    "AUacCUUCucgGCcUUUUgGCuaaGAUCAAGUGUAGUAUCUGUUCUUauCAG",
                    "AUCCCAUAUUUGCCAUC-GGCAUAUAUUAAGUAUAUUAGCAGUUCUAAUUAC",
                    {
                        "PP": "**************999.*******************************996",
                        "CS": "::::::<<<-<<<<____>>>>->>>,,,,,,,,,,,,,,,,,,,,<<<<<<",
                    },
                ),
                (
                    60,
                    112,
                    737334,
                    737360,
                    -1,
                    "CUGauAuggcccccAuugggggccaauuauaUUAaauuaAUUUUUggaacua",
                    "GUAGUUGGAAGGAUACUAUCCUUUAU--------------------------",
                    {"PP": "69999999999999999999999987.........................."},
                ),
                (
                    186,
                    193,
                    737324,
                    737331,
                    -1,
                    "Acccuuu",
                    "AUCCCCU",
                    {
                        "PP": "*******",
                        "NC": "       ",
                        "CS": ":::::::",
                        "similarity": "A CC++U",
                    },
                ),
            ],
        )
        self._check_hsp(
            qr[2][0],
            (
                "cm",
                "no",
                0.39,
                5.7,
                15.3,
                0.0,
                False,
                1,
                193,
                "[]",
                266059,
                266208,
                "..",
                0.91,
            ),
            2,
        )
        self._check_frags(
            qr[2][0],
            [
                (
                    1,
                    36,
                    266059,
                    266097,
                    0,
                    "AUacCU-UCu-cgGCcUUUUgGCuaaGAUCAA-GUGUAG",
                    "AUGUUGaUCUaUCGUCAAUUGACCCAGAUGAUaGUGUAG",
                    None,
                ),
                (84, 193, 266098, 266208, 0, None, None, None),
            ],
        )

        shuf = list(parse(TEST_DIR / "cmsearch_114_U2_Yeast_full_shuffled.txt", FMT))
        self.assertEqual(len(shuf), 1)
        self._check_qresult(shuf[0], _U2_Q[:-1] + ("BK006936_7-8.fasta",), 2)
        self.assertEqual(
            [(h.id, [(x.hit_start, x.hit_end) for x in h]) for h in shuf[0]],
            [
                (
                    "ENA|BK006936|BK006936.2",
                    [(681747, 681858), (1370418, 1370563), (1079243, 1079392)],
                ),
                (
                    "ENA|BK006948|BK006948.2",
                    [(737324, 737498), (425490, 425693), (1073786, 1073950)],
                ),
            ],
        )

    def test_cmsearch_5s_and_mq(self):
        """Test parsing 5S multi-HSP single-query and multi-query cmsearch files."""
        hsp_5s = (
            "cm",
            "no",
            0.52,
            1.6e-18,
            88.8,
            0.0,
            True,
            1,
            119,
            "[]",
            459676,
            459796,
            "..",
            0.99,
        )
        q5s = list(parse(TEST_DIR / "cmsearch_114_5S_Yeast.txt", FMT))
        self.assertEqual(len(q5s), 1)
        self._check_qresult(q5s[0], _5S_Q, 1)
        self.assertEqual((len(q5s[0][0]), q5s[0][0].id), (6, "ENA|BK006945|BK006945.2"))
        self._check_hsp(q5s[0][0][0], hsp_5s, 1)
        self._check_frags(q5s[0][0][0], [_5S_FRAG])

        mq = list(parse(TEST_DIR / "cmsearch_114_IRES_5S_U2_Yeast.txt", FMT))
        self.assertEqual([len(q) for q in mq], [0, 3, 5])
        self._check_qresult(mq[1], _5S_Q, 3)
        self._check_hsp(mq[1][0][0], hsp_5s, 1)
        self._check_hsp(
            mq[1][-1][0],
            (
                "cm",
                "no",
                0.41,
                6.6,
                16.7,
                0.3,
                False,
                1,
                119,
                "[]",
                6968,
                7085,
                "..",
                0.91,
            ),
            1,
        )
        self._check_frags(mq[1][-1][0], [(1, 119, 6968, 7085, -1, None, None, None)])

    def test_cmsearch_noali_and_hmmonly(self):
        """Test parsing --noali (single/multi-HSP, inclusion threshold) and --hmmonly files."""
        # (filename, qmeta, n_hits, [(hit_i, hit_id, n_hsps, hsp_i, (gc, evalue, bitscore, bias, inc, hs, he, strand))])
        noali_cases = [
            (
                "cmsearch_114_U2_Yeast_noali.txt",
                _U2_Q,
                1,
                [
                    (
                        0,
                        "ENA|BK006936|BK006936.2",
                        1,
                        0,
                        (0.33, 5.9e-20, 98.7, 0.1, True, 681747, 681858, -1),
                    )
                ],
            ),
            (
                "cmsearch_114_5S_Yeast_noali.txt",
                _5S_Q,
                1,
                [
                    (
                        0,
                        "ENA|BK006945|BK006945.2",
                        6,
                        0,
                        (0.52, 1.6e-18, 88.8, 0.0, True, 459676, 459796, 0),
                    ),
                    (
                        0,
                        "ENA|BK006945|BK006945.2",
                        6,
                        -1,
                        (0.53, 4.4e-17, 83.2, 0.0, True, 485697, 485817, 0),
                    ),
                ],
            ),
            (
                "cmsearch_114_U2_Yeast_full_noali.txt",
                _U2_Q,
                5,
                [
                    (
                        0,
                        "ENA|BK006936|BK006936.2",
                        1,
                        0,
                        (0.33, 5.9e-20, 98.7, 0.1, True, 681747, 681858, -1),
                    ),
                    (
                        1,
                        "ENA|BK006948|BK006948.2",
                        1,
                        0,
                        (0.39, 0.49, 19.8, 0.0, False, 737324, 737498, -1),
                    ),
                    (
                        -1,
                        "ENA|BK006939|BK006939.2",
                        1,
                        0,
                        (0.41, 7.1, 14.9, 0.0, False, 190882, 191043, 0),
                    ),
                ],
            ),
        ]
        for filename, qmeta, n_hits, checks in noali_cases:
            with self.subTest(filename=filename):
                qresults = list(parse(TEST_DIR / filename, FMT))
                self.assertEqual(len(qresults), 1)
                self._check_qresult(qresults[0], qmeta, n_hits)
                for hit_i, hit_id, n_hsps, hsp_i, exp in checks:
                    hit = qresults[0][hit_i]
                    self.assertEqual((hit.id, len(hit)), (hit_id, n_hsps))
                    hsp = hit[hsp_i]
                    self.assertEqual(
                        (len(hsp), hsp.model, hsp.truncated), (1, "cm", "no")
                    )
                    self.assertEqual(
                        (
                            hsp.gc,
                            hsp.evalue,
                            hsp.bitscore,
                            hsp.bias,
                            hsp.is_included,
                            hsp.hit_start,
                            hsp.hit_end,
                            hsp[0].hit_strand,
                        ),
                        exp,
                    )

        hmm = list(parse(TEST_DIR / "cmsearch_114_U2_Yeast_hmmonly.txt", FMT))
        self.assertEqual(len(hmm), 1)
        self._check_hsp(
            hmm[0][0][0],
            (
                "hmm",
                "-",
                0.35,
                1.5e-19,
                73.1,
                2.7,
                True,
                7,
                100,
                "..",
                681762,
                681855,
                "..",
                0.74,
            ),
            1,
        )
        self._check_frags(
            hmm[0][0][0],
            [
                (
                    7,
                    100,
                    681762,
                    681855,
                    -1,
                    "UCucgGCcUUUUGGCUaaGAUCAAGUGUAGUAUCUGUUCUUuuCAGUuUAAuAuCUGauAuugucucuAuugggggccaau-uauaUUAaauuaA",
                    "UCUUUGCCUUUUGGCUUAGAUCAAGUGUAGUAUCUGUUCUUUUCAGUGUAACAACUGAAAUGACCUCAAU-GAGGCUCAUUaCCUUUUAAUUUGU",
                    {
                        "PP": "999*********************************************************7777666666.777776666544444444433221",
                        "CS": "<<<-<<<<____>>>>->>>,,,,,,,,,,,,,,,,,,,,<<<<<<________>>>>>>,<<<<<<<___>>>>>>>,,,.,,,,,,,,,,,,,",
                        "similarity": "UCu+ GCcUUUUGGCU+aGAUCAAGUGUAGUAUCUGUUCUUuuCAGU+UAA+A+CUGa+Au+ +cuc Au g+gg  ca+u   u+UUAa+uu  ",
                    },
                )
            ],
        )

    def test_cmsearch_local_end_zero_residues(self):
        """Test parsing a local end that emits no residues, *[ 0]* in the hit line."""
        text = (TEST_DIR / "cmsearch_114_U2_Yeast_full.txt").read_text()
        old = "GUGUAG*[ 1]*-GUU"
        self.assertEqual(text.count(old), 1)
        hsp = next(parse(io.StringIO(text.replace(old, "GUGUAG*[ 0]*-GUU")), FMT))[
            "ENA|BK006947|BK006947.3"
        ][0]
        self.assertEqual(
            [(f.hit_start, f.hit_end) for f in hsp],
            [(266059, 266097), (266097, 266207)],
        )
        self.assertEqual(
            [(f.query_start, f.query_end) for f in hsp], [(1, 36), (84, 193)]
        )

    def test_cmsearch_truncated_alignment(self):
        """Test a file that ends inside the hit alignments section."""
        lines = (TEST_DIR / "cmsearch_114_5S_Yeast.txt").read_text().splitlines(True)
        for n in (39, 45):
            with (
                self.subTest(lines=n),
                self.assertRaisesRegex(ValueError, "Unexpected end of file"),
            ):
                list(parse(io.StringIO("".join(lines[:n])), FMT))

    def test_cmsearch_mq_stray_lines(self):
        """Test stray lines between '//' and next query, before '[ok]', or containing '[ok]'."""
        base = (TEST_DIR / "cmsearch_114_IRES_5S_U2_Yeast.txt").read_text()
        old = "//\nQuery:       5S_rRNA"
        self.assertEqual(base.count(old), 1)
        self.assertTrue(base.endswith("//\n[ok]\n"))
        first = base.index("//\n") + len("//\n")
        for label, text in (
            (
                "between_queries",
                base.replace(old, "//\nStray line\nQuery:       5S_rRNA"),
            ),
            ("before_ok", base.removesuffix("[ok]\n") + "Stray line\n[ok]\n" + base),
            (
                "containing_ok",
                base[:first]
                + "Stray line\nValidation recorded [ok] for previous query\n"
                + base[first:],
            ),
        ):
            with self.subTest(label=label):
                qresults = list(parse(io.StringIO(text), FMT))
                self.assertEqual(
                    [(q.id, q.seq_len, len(q)) for q in qresults],
                    [("IRES_HCV", 352, 0), ("5S_rRNA", 119, 3), ("U2", 193, 5)],
                )
                self.assertEqual({hit.query_id for hit in qresults[1]}, {"5S_rRNA"})

    def test_cmsearch_query_line_without_id(self):
        """Test that a 'Query:' line with no query ID raises ValueError."""
        with self.assertRaises(ValueError) as cm:
            list(
                parse(
                    io.StringIO(
                        "# cmsearch :: search CM(s) against a sequence database\nQuery:\n//\n"
                    ),
                    FMT,
                )
            )
        self.assertEqual(str(cm.exception), "'Query:' line has no query ID")

    def test_cmsearch_long_alignment(self):
        """Parse an alignment of 8 million residues in 80-column blocks."""
        filename = os.fspath(TEST_DIR / "cmsearch_114_5S_Yeast.txt")
        code = f"""\
from io import StringIO
from Bio.SearchIO import read
with open({filename!r}) as handle:
    lines = handle.readlines()
end = next(i for i, line in enumerate(lines) if line.startswith("Internal"))
text = "".join(lines[:32] + lines[32:39] * 100_000 + lines[39:46] + lines[end:])
hsp = read(StringIO(text), {FMT!r})[0][0]
print(len(hsp.query), len(hsp.hit), *map(len, hsp.aln_annotation.values()))
"""
        result = run_python(code)
        self.assertEqual(
            result.stdout,
            "8000041 8000041 8000041 8000041 8000041 8000041\n",
            result.stderr,
        )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
