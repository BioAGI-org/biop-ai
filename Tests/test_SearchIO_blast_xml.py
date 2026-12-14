# Copyright 2012 by Wibowo Arindrarto.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for SearchIO BlastIO parsers."""

import os
import subprocess
import sys
import unittest
import warnings
from io import BytesIO
from xml.etree import ElementTree

import support
from search_tests_common import run_python

import Bio
from Bio import BiopythonParserWarning
from Bio.SearchIO import parse

# test case files are in the Blast directory
TEST_DIR = support.DATA / "Blast"
FMT = "blast-xml"

REFERENCE = (
    "Altschul, Stephen F., Thomas L. Madden, Alejandro A. Schäffer, "
    "Jinghui Zhang, Zheng Zhang, Webb Miller, and David J. Lipman (1997), "
    '"Gapped BLAST and PSI-BLAST: a new generation of protein database '
    'search programs", Nucleic Acids Res. 25:3389-3402.'
)


def get_file(filename):
    """Return the path of a test file."""
    return TEST_DIR / filename


class BlastXmlCases(unittest.TestCase):
    # Each entry:
    # (filename, n_qresults, program, version, first_id, first_len,
    #  hits_per_q, hsps_per_q, sample)
    # where sample = (q_idx, hit_id, hit_len, n_hsps, bitscore, raw, evalue,
    #                 q_range, h_range, q_frame, h_frame, ident, gaps, span)
    CASES = (
        (
            "xml_2212L_blastn_001.xml",
            1,
            "blastn",
            "2.2.12",
            "gi|1348916|gb|G26684.1|G26684",
            285,
            [2],
            [2],
            (
                0,
                "gi|9950606|gb|AE004854.1|",
                11884,
                1,
                38.1576,
                19,
                1.0598,
                (67, 86),
                (6011, 6030),
                1,
                1,
                19,
                0,
                19,
            ),
        ),
        (
            "xml_2226_blastn_001.xml",
            3,
            "blastn",
            "2.2.26+",
            "random_s00",
            128,
            [0, 5, 5],
            [0, 5, 6],
            (
                1,
                "gi|356995852|ref|NM_013633.3|",
                1353,
                1,
                905.979,
                490,
                0.0,
                (0, 490),
                (0, 490),
                1,
                1,
                490,
                0,
                490,
            ),
        ),
        (
            "xml_2226_blastn_002.xml",
            1,
            "blastn",
            "2.2.26+",
            "random_s00",
            128,
            [0],
            [0],
            None,
        ),
        (
            "xml_2226_blastn_003.xml",
            1,
            "blastn",
            "2.2.26+",
            "gi|356995852:1-490",
            490,
            [5],
            [5],
            (
                0,
                "gi|356995852|ref|NM_013633.3|",
                1353,
                1,
                905.979,
                490,
                0.0,
                (0, 490),
                (0, 490),
                1,
                1,
                490,
                0,
                490,
            ),
        ),
        (
            "xml_2226_blastn_004.xml",
            1,
            "blastn",
            "2.2.26+",
            "hg19_dna",
            66,
            [5],
            [6],
            (
                0,
                "gi|94721341|ref|NM_001040441.1|",
                7333,
                2,
                115.613,
                62,
                5.52066e-29,
                (4, 66),
                (3676, 3738),
                1,
                1,
                62,
                0,
                62,
            ),
        ),
        (
            "xml_2226_blastn_005.xml",
            3,
            "blastn",
            "2.2.26+",
            "random_s00",
            128,
            [0, 5, 5],
            [0, 5, 6],
            (
                1,
                "gi|356995852|ref|NM_013633.3|",
                1353,
                1,
                905.979,
                490,
                0.0,
                (0, 490),
                (0, 490),
                1,
                1,
                490,
                0,
                490,
            ),
        ),
        (
            "xml_2212L_blastp_001.xml",
            1,
            "blastp",
            "2.2.12",
            "gi|49176427|ref|NP_418280.3|",
            103,
            [212],
            [212],
            (
                0,
                "gi|49176427|ref|NP_418280.3|",
                103,
                1,
                185.267,
                469,
                4.20576e-46,
                (0, 103),
                (0, 103),
                0,
                0,
                103,
                0,
                103,
            ),
        ),
        (
            "xml_2218_blastp_001.xml",
            1,
            "blastp",
            "2.2.18+",
            "31493",
            70,
            [10],
            [14],
            (
                0,
                "gi|151942244|gb|EDN60600.1|",
                330,
                1,
                33.113,
                74,
                0.0185319,
                (14, 62),
                (113, 163),
                0,
                0,
                16,
                2,
                50,
            ),
        ),
        (
            "xml_2218_blastp_002.xml",
            2,
            "blastp",
            "2.2.18+",
            "gi|585505|sp|Q08386|MOPB_RHOCA",
            270,
            [0, 0],
            [0, 0],
            None,
        ),
        ("xml_2218L_blastp_001.xml", 1, "blastp", "2.2.18", "Fake", 9, [0], [0], None),
        (
            "xml_2222_blastp_001.xml",
            4,
            "blastp",
            "2.2.22+",
            "1",
            107,
            [10, 10, 10, 10],
            [10, 10, 10, 10],
            (
                0,
                "gi|3298468|dbj|BAA31520.1|",
                107,
                1,
                204.912011757068,
                520,
                1.77242652875017e-51,
                (0, 107),
                (0, 107),
                0,
                0,
                107,
                0,
                107,
            ),
        ),
        (
            "xml_2226_blastp_001.xml",
            3,
            "blastp",
            "2.2.26+",
            "random_s00",
            32,
            [0, 5, 5],
            [0, 5, 10],
            (
                1,
                "gi|308175296|ref|YP_003922001.1|",
                100,
                1,
                139.428,
                350,
                1.99275e-46,
                (0, 102),
                (0, 100),
                0,
                0,
                69,
                2,
                102,
            ),
        ),
        (
            "xml_2226_blastp_002.xml",
            1,
            "blastp",
            "2.2.26+",
            "random_s00",
            32,
            [0],
            [0],
            None,
        ),
        (
            "xml_2226_blastp_003.xml",
            1,
            "blastp",
            "2.2.26+",
            "gi|16080617|ref|NP_391444.1|",
            102,
            [5],
            [5],
            (
                0,
                "gi|308175296|ref|YP_003922001.1|",
                100,
                1,
                139.428,
                350,
                1.99275e-46,
                (0, 102),
                (0, 100),
                0,
                0,
                69,
                2,
                102,
            ),
        ),
        (
            "xml_2226_blastp_004.xml",
            1,
            "blastp",
            "2.2.26+",
            "gi|11464971:4-101",
            98,
            [5],
            [10],
            (
                0,
                "gi|11464971|ref|NP_062422.1|",
                350,
                2,
                205.682,
                522,
                2.24956e-69,
                (0, 98),
                (3, 101),
                0,
                0,
                98,
                0,
                98,
            ),
        ),
        (
            "xml_2226_blastp_005.xml",
            3,
            "blastp",
            "2.2.26+",
            "random_s00",
            32,
            [0, 5, 5],
            [0, 5, 10],
            (
                1,
                "gi|16080617|ref|NP_391444.1|",
                102,
                1,
                205.297,
                521,
                1.45285e-66,
                (0, 102),
                (0, 102),
                0,
                0,
                102,
                0,
                102,
            ),
        ),
        (
            "xml_2212L_blastx_001.xml",
            1,
            "blastx",
            "2.2.12",
            "gi|1347369|gb|G25137.1|G25137",
            556,
            [78],
            [84],
            (
                0,
                "gi|12654095|gb|AAH00859.1|",
                319,
                1,
                247.284,
                630,
                1.69599e-64,
                (0, 399),
                (155, 288),
                1,
                0,
                122,
                0,
                133,
            ),
        ),
        (
            "xml_2222_blastx_001.xml",
            7,
            "blastx",
            "2.2.22+",
            "1",
            1002,
            [1, 10, 0, 10, 10, 10, 10],
            [1, 20, 0, 10, 11, 10, 10],
            (
                0,
                "gi|149390769|gb|ABR25402.1|",
                26,
                1,
                54.2989775733826,
                129,
                1.83262460293058e-05,
                (910, 988),
                (0, 26),
                2,
                0,
                24,
                0,
                26,
            ),
        ),
        (
            "xml_2226_blastx_001.xml",
            2,
            "blastx",
            "2.2.26+",
            "random_s00",
            128,
            [0, 5],
            [0, 17],
            (
                1,
                "gi|332258565|ref|XP_003278367.1|",
                132,
                2,
                121.709,
                304,
                2.9522e-38,
                (15, 300),
                (24, 119),
                -3,
                0,
                69,
                0,
                95,
            ),
        ),
        (
            "xml_2226_blastx_002.xml",
            1,
            "blastx",
            "2.2.26+",
            "random_s00",
            128,
            [0],
            [0],
            None,
        ),
        (
            "xml_2226_blastx_003.xml",
            1,
            "blastx",
            "2.2.26+",
            "hg19_dna",
            485,
            [5],
            [17],
            (
                0,
                "gi|332258565|ref|XP_003278367.1|",
                132,
                2,
                121.709,
                304,
                2.9522e-38,
                (15, 300),
                (24, 119),
                -3,
                0,
                69,
                0,
                95,
            ),
        ),
        (
            "xml_2226_blastx_004.xml",
            2,
            "blastx",
            "2.2.26+",
            "random_s00",
            128,
            [0, 5],
            [0, 9],
            (
                1,
                "gi|332258565|ref|XP_003278367.1|",
                132,
                2,
                121.709,
                304,
                2.02642e-32,
                (15, 300),
                (24, 119),
                -3,
                0,
                69,
                0,
                95,
            ),
        ),
        (
            "xml_2212L_tblastn_001.xml",
            1,
            "tblastn",
            "2.2.12",
            "gi|729325|sp|P39483|DHG2_BACME",
            261,
            [100],
            [127],
            (
                0,
                "gi|58264321|ref|XM_569317.1|",
                904,
                1,
                148.288,
                373,
                1.46834e-35,
                (4, 250),
                (15, 762),
                0,
                1,
                84,
                9,
                252,
            ),
        ),
        (
            "xml_2226_tblastn_001.xml",
            3,
            "tblastn",
            "2.2.26+",
            "random_s00",
            32,
            [0, 3, 5],
            [0, 3, 9],
            (
                1,
                "gi|145479850|ref|XM_001425911.1|",
                4632,
                1,
                34.6538,
                78,
                1.08241e-05,
                (30, 73),
                (1743, 1872),
                0,
                1,
                15,
                0,
                43,
            ),
        ),
        (
            "xml_2226_tblastn_002.xml",
            1,
            "tblastn",
            "2.2.26+",
            "random_s00",
            32,
            [0],
            [0],
            None,
        ),
        (
            "xml_2226_tblastn_003.xml",
            1,
            "tblastn",
            "2.2.26+",
            "gi|16080617|ref|NP_391444.1|",
            102,
            [3],
            [3],
            (
                0,
                "gi|145479850|ref|XM_001425911.1|",
                4632,
                1,
                34.6538,
                78,
                1.08241e-05,
                (30, 73),
                (1743, 1872),
                0,
                1,
                15,
                0,
                43,
            ),
        ),
        (
            "xml_2226_tblastn_004.xml",
            1,
            "tblastn",
            "2.2.26+",
            "gi|11464971:4-101",
            98,
            [5],
            [9],
            (
                0,
                "gi|350596019|ref|XM_003360601.2|",
                772,
                2,
                199.519,
                506,
                1.57249e-67,
                (0, 98),
                (94, 388),
                0,
                2,
                94,
                0,
                98,
            ),
        ),
        (
            "xml_2226_tblastn_005.xml",
            3,
            "tblastn",
            "2.2.26+",
            "random_s00",
            32,
            [0, 3, 5],
            [0, 3, 10],
            (
                1,
                "gi|145479850|ref|XM_001425911.1|",
                4632,
                1,
                34.6538,
                78,
                0.755176,
                (30, 73),
                (1743, 1872),
                0,
                1,
                15,
                0,
                43,
            ),
        ),
        (
            "xml_2212L_tblastx_001.xml",
            1,
            "tblastx",
            "2.2.12",
            "gi|1348853|gb|G26621.1|G26621",
            615,
            [10],
            [102],
            (
                0,
                "gi|18072170|gb|AC010333.7|",
                159870,
                13,
                329.561,
                661,
                5.29552e-90,
                (1, 355),
                (44323, 44677),
                -3,
                -3,
                117,
                0,
                118,
            ),
        ),
        (
            "xml_2226_tblastx_001.xml",
            2,
            "tblastx",
            "2.2.26+",
            "random_s00",
            128,
            [0, 5],
            [0, 37],
            (
                1,
                "gi|296147483|ref|NM_001183135.1|",
                4911,
                8,
                289.739,
                626,
                2.35531e-81,
                (1, 349),
                (1, 349),
                2,
                2,
                116,
                0,
                116,
            ),
        ),
        (
            "xml_2226_tblastx_002.xml",
            1,
            "tblastx",
            "2.2.26+",
            "random_s00",
            128,
            [0],
            [0],
            None,
        ),
        (
            "xml_2226_tblastx_003.xml",
            1,
            "tblastx",
            "2.2.26+",
            "gi|296147483:1-350",
            350,
            [5],
            [37],
            (
                0,
                "gi|296147483|ref|NM_001183135.1|",
                4911,
                8,
                289.739,
                626,
                2.35531e-81,
                (1, 349),
                (1, 349),
                2,
                2,
                116,
                0,
                116,
            ),
        ),
        (
            "xml_2226_tblastx_004.xml",
            2,
            "tblastx",
            "2.2.26+",
            "random_s00",
            128,
            [0, 5],
            [0, 23],
            (
                1,
                "gi|296147483|ref|NM_001183135.1|",
                4911,
                7,
                289.739,
                626,
                1.05874e-76,
                (1, 349),
                (1, 349),
                2,
                2,
                116,
                0,
                116,
            ),
        ),
    )

    def test_blast_xml_cases(self):
        """Test SearchIO blast-xml parsing across blastn, blastp, blastx, tblastn, and tblastx."""
        for (
            filename,
            n_qresults,
            program,
            version,
            first_id,
            first_len,
            hits_per_q,
            hsps_per_q,
            sample,
        ) in self.CASES:
            with self.subTest(filename=filename):
                qresults = list(parse(get_file(filename), FMT))
                self.assertEqual(len(qresults), n_qresults)
                xml = ElementTree.parse(get_file(filename))
                for result in qresults:
                    self.assertEqual(result.target, xml.findtext("BlastOutput_db"))
                hsps = (hsp for result in qresults for hit in result for hsp in hit)
                for hsp, node in zip(hsps, xml.iter("Hsp"), strict=True):
                    self.assertEqual(hsp.evalue, float(node.findtext("Hsp_evalue")))
                    self.assertEqual(str(hsp.query.seq), node.findtext("Hsp_qseq"))
                    self.assertEqual(str(hsp.hit.seq), node.findtext("Hsp_hseq"))
                    self.assertEqual(
                        hsp.aln_annotation["similarity"], node.findtext("Hsp_midline")
                    )
                    positive = node.findtext("Hsp_positive")
                    if positive is not None:
                        self.assertEqual(hsp.pos_num, int(positive))
                q0 = qresults[0]
                self.assertEqual(q0.program, program)
                self.assertEqual(q0.version, version)
                self.assertEqual(q0.id, first_id)
                self.assertEqual(q0.seq_len, first_len)
                self.assertEqual([len(q) for q in qresults], hits_per_q)
                self.assertEqual([sum(len(h) for h in q) for q in qresults], hsps_per_q)
                if sample is not None:
                    (
                        q_idx,
                        hit_id,
                        hit_len,
                        n_hsps,
                        bitscore,
                        raw,
                        evalue,
                        q_range,
                        h_range,
                        q_frame,
                        h_frame,
                        ident,
                        gaps,
                        span,
                    ) = sample
                    hit = qresults[q_idx][0]
                    self.assertEqual(hit.id, hit_id)
                    self.assertEqual(hit.seq_len, hit_len)
                    self.assertEqual(len(hit), n_hsps)
                    self.assertRaises(IndexError, hit.__getitem__, n_hsps)
                    hsp = hit.hsps[0]
                    self.assertAlmostEqual(hsp.bitscore, bitscore)
                    self.assertEqual(hsp.bitscore_raw, raw)
                    self.assertEqual(hsp.evalue, evalue)
                    self.assertEqual(hsp.query_range, q_range)
                    self.assertEqual(hsp.hit_range, h_range)
                    self.assertEqual(hsp.query_frame, q_frame)
                    self.assertEqual(hsp.hit_frame, h_frame)
                    self.assertEqual(hsp.ident_num, ident)
                    self.assertEqual(hsp.gap_num, gaps)
                    self.assertEqual(hsp.aln_span, span)
                    self.assertEqual(len(hsp.aln_annotation["similarity"]), span)

    def test_alternative_hit_descriptions(self):
        """A multi-query file can list multiple identifiers for a hit."""
        results = list(parse(get_file("xml_2226_tblastx_004.xml"), FMT))
        result = results[1]
        self.assertEqual(result.param_matrix, "BLOSUM62")
        self.assertEqual(result.param_filter, "L;")
        self.assertEqual(result.stat_eff_space, 0)
        hit = result[0]
        alternative = "gi|116616412|gb|EF059095.1|"
        self.assertIs(result[alternative], hit)
        self.assertEqual(hit.id_all[1], alternative)
        self.assertEqual(
            hit.description_all[1],
            "Synthetic construct Saccharomyces cerevisiae clone FLH203015.01X MON2, complete sequence",
        )

    def test_blastn_header_params_and_stats(self):
        """Test BlastOutput header, parameters, and statistics on xml_2212L_blastn_001.xml."""
        qresult = next(parse(get_file("xml_2212L_blastn_001.xml"), FMT))
        self.assertEqual(REFERENCE, qresult.reference)
        self.assertEqual(10.0, qresult.param_evalue_threshold)
        self.assertEqual(1, qresult.param_score_match)
        self.assertEqual(-3, qresult.param_score_mismatch)
        self.assertEqual(5, qresult.param_gap_open)
        self.assertEqual(2, qresult.param_gap_extend)
        self.assertEqual(371021, qresult.stat_db_num)
        self.assertEqual(1233631384, qresult.stat_db_len)
        self.assertEqual(0.710603, qresult.stat_kappa)
        self.assertEqual(1.37406, qresult.stat_lambda)
        self.assertEqual(1.30725, qresult.stat_entropy)


class BlastXmlSpecialCases(unittest.TestCase):
    def test_xml_2226_blastn_006(self):
        xml_file = get_file("xml_2226_blastn_006.xml")
        qresults = parse(xml_file, FMT)

        exp_warning = 1
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", BiopythonParserWarning)
            qresult = next(qresults)
            self.assertEqual(
                exp_warning,
                len(w),
                f"Expected {exp_warning} warning(s), got {len(w)}",
            )

        self.assertEqual(qresult.blast_id, "Query_1")
        hit1 = qresult[0]
        hit2 = qresult[1]
        self.assertEqual("gnl|BL_ORD_ID|18", hit1.blast_id)
        self.assertEqual("gi|347972582|ref|XM_309352.4|", hit1.id)
        self.assertEqual(
            "Anopheles gambiae str. PEST AGAP011294-PA (DEFI_ANOGA) mRNA, complete cds",
            hit1.description,
        )
        self.assertEqual("gnl|BL_ORD_ID|17", hit2.blast_id)
        self.assertEqual("gnl|BL_ORD_ID|17", hit2.id)
        self.assertEqual(
            "gi|347972582|ref|XM_309352.4| Anopheles gambiae str. PEST AGAP011294-PA (DEFI_ANOGA) mRNA, complete cds",
            hit2.description,
        )

    def test_xml_2226_blastn_006_use_raw_hit_ids(self):
        xml_file = get_file("xml_2226_blastn_006.xml")
        qresults = parse(xml_file, FMT, use_raw_hit_ids=True)

        exp_warning = 0
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", BiopythonParserWarning)
            qresult = next(qresults)
            self.assertEqual(
                exp_warning,
                len(w),
                f"Expected {exp_warning} warning(s), got {len(w)}",
            )

        self.assertEqual(qresult.blast_id, "Query_1")
        hit1 = qresult[0]
        hit2 = qresult[1]
        self.assertEqual("gnl|BL_ORD_ID|18", hit1.blast_id)
        self.assertEqual("gnl|BL_ORD_ID|18", hit1.id)
        self.assertEqual(
            "gi|347972582|ref|XM_309352.4| Anopheles gambiae str. PEST AGAP011294-PA (DEFI_ANOGA) mRNA, complete cds",
            hit1.description,
        )
        self.assertEqual("gnl|BL_ORD_ID|17", hit2.blast_id)
        self.assertEqual("gnl|BL_ORD_ID|17", hit2.id)
        self.assertEqual(
            "gi|347972582|ref|XM_309352.4| Anopheles gambiae str. PEST AGAP011294-PA (DEFI_ANOGA) mRNA, complete cds",
            hit2.description,
        )

    def test_xml_2226_blastn_006_use_raw_query_ids(self):
        xml_file = get_file("xml_2226_blastn_006.xml")
        qresults = parse(xml_file, FMT, use_raw_query_ids=True)

        exp_warning = 1
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", BiopythonParserWarning)
            qresult = next(qresults)
            self.assertEqual(
                exp_warning,
                len(w),
                f"Expected {exp_warning} warning(s), got {len(w)}",
            )

        self.assertEqual(qresult.id, "Query_1")
        self.assertEqual(
            qresult.description,
            "gi|347972582|ref|XM_309352.4| Anopheles gambiae str. PEST AGAP011294-PA (DEFI_ANOGA) mRNA, complete cds",
        )
        self.assertEqual(qresult.blast_id, "Query_1")


class BlastXmlErrorTests(unittest.TestCase):
    def test_entity_declaration(self):
        """Check an XML entity declaration raises ValueError."""
        data = b"""\
<?xml version="1.0"?>
<!DOCTYPE BlastOutput [<!ENTITY a "aaaaaaaaaa">]>
<BlastOutput><BlastOutput_program>&a;&a;&a;</BlastOutput_program></BlastOutput>
"""
        with self.assertRaisesRegex(ValueError, "^XML entity declarations are not"):
            list(parse(BytesIO(data), FMT))

    def test_version_without_number(self):
        """Check a version text with no x.y.z number is kept, and fast."""
        template = """\
<?xml version="1.0"?>
<BlastOutput>
  <BlastOutput_program>blastn</BlastOutput_program>
  <BlastOutput_version>%s</BlastOutput_version>
  <BlastOutput_iterations>
    <Iteration>
      <Iteration_iter-num>1</Iteration_iter-num>
      <Iteration_query-ID>q</Iteration_query-ID>
      <Iteration_query-def>d</Iteration_query-def>
      <Iteration_query-len>10</Iteration_query-len>
      <Iteration_hits></Iteration_hits>
    </Iteration>
  </BlastOutput_iterations>
</BlastOutput>
"""
        qresult = next(parse(BytesIO(template.encode() % b"BLASTN"), FMT))
        self.assertEqual(qresult.version, "BLASTN")
        # A long run of digits took quadratic time in the version regex
        # (about 4 s for 40,000 digits), so parse it in a child process.
        code = f"""\
from io import BytesIO
from xml.etree import ElementTree
from Bio.SearchIO import parse
data = {template!r} % ("1" * 300_000)
print(len(next(parse(BytesIO(data.encode()), "blast-xml")).version))
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        try:
            result = subprocess.run(
                [sys.executable, "-c", code],
                timeout=60,
                capture_output=True,
                text=True,
                env=env,
            )
        except subprocess.TimeoutExpired:
            self.fail("Parsing a 300,000 digit version took over 60 seconds")
        self.assertEqual(result.stdout, "300000\n", result.stderr)

    def test_hit_def_with_long_space_run(self):
        """Check a long run of spaces in Hit_def is split correctly, and fast."""
        # A run of spaces not followed by '>' took quadratic time in the
        # regex that splits ID-description pairs: 1.5 s for 50,000 spaces,
        # 6 s for 100,000. It still split correctly, so time it in a child
        # process: with 1,000,000 spaces the old pattern would take about
        # 10 minutes and the new one takes milliseconds, so the 20 second
        # timeout fails the test on the old pattern.
        code = """\
from Bio.SearchIO.BlastIO.blast_xml import _extract_ids_and_descs
raw_def = "x" + " " * 1_000_000 + "y >B z"
ids, descs, _ = _extract_ids_and_descs("gi|1|ref|A|", raw_def)
print(ids, [len(d) for d in descs])
"""
        result = run_python(code)
        self.assertEqual(
            result.stdout, "['gi|1|ref|A|', 'B'] [1000002, 1]\n", result.stderr
        )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
