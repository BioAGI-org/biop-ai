# Copyright 2012 by Wibowo Arindrarto.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for SearchIO HmmerIO parsers."""

import os
import subprocess
import sys
import unittest
from io import StringIO

import support
from search_tests_common import run_python

import Bio
from Bio.SearchIO import parse

TEST_DIR = support.DATA / "Hmmer"
FMT = "hmmer3-text"


def get_file(filename):
    """Return the path of a test file."""
    return TEST_DIR / filename


def _run_stdin_python(code, stdin_text):
    """Run code in a child Python with this checkout's Bio on PYTHONPATH."""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
        )
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        input=stdin_text,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )


class Hmmer3TextCases(unittest.TestCase):
    """Tests for hmmscan, hmmsearch, and phmmer hmmer3-text parsing."""

    def test_all_fixture_files(self):
        """Test parsing all 22 HMMER 3.0/3.1b1/3.1b2 hmmscan, hmmsearch, and phmmer files."""
        # (filename, n_qresults, q_idx, (q_id, program, version, seq_len, n_hits),
        #  hit_spec_or_None: (hit_idx, hit_id, is_inc, evalue, bitscore, n_hsps,
        #                     (dom_idx, bitscore, evalue, q_range, h_range, acc_avg)))
        cases = [
            (
                "text_31b1_hmmscan_001.out",
                5,
                0,
                ("random_s00", "hmmscan", "3.1b1", 22, 0),
                None,
            ),
            (
                "text_31b1_hmmscan_001.out",
                5,
                -1,
                ("gi|125490392|ref|NP_038661.2|", "hmmscan", "3.1b1", 352, 5),
                (
                    0,
                    "Pou",
                    True,
                    7.6e-37,
                    124.8,
                    1,
                    (1, 123.9, 1.5e-36, (132, 205), (2, 75), 0.97),
                ),
            ),
            (
                "text_30_hmmscan_001.out",
                5,
                -1,
                ("gi|125490392|ref|NP_038661.2|", "hmmscan", "3.0", 352, 5),
                (
                    0,
                    "Pou",
                    True,
                    7e-37,
                    124.8,
                    1,
                    (1, 123.9, 1.4e-36, (132, 205), (2, 75), 0.97),
                ),
            ),
            (
                "text_30_hmmscan_002.out",
                1,
                0,
                ("random_s00", "hmmscan", "3.0", 32, 0),
                None,
            ),
            (
                "text_30_hmmscan_003.out",
                1,
                0,
                ("gi|4885477|ref|NP_005359.1|", "hmmscan", "3.0", 154, 1),
                (
                    0,
                    "Globin",
                    True,
                    6e-21,
                    74.6,
                    1,
                    (1, 74.0, 9.2e-21, (6, 112), (0, 107), 0.97),
                ),
            ),
            (
                "text_30_hmmscan_004.out",
                1,
                0,
                ("gi|126362951:116-221", "hmmscan", "3.0", 106, 2),
                (
                    0,
                    "Ig_3",
                    True,
                    1.4e-09,
                    38.2,
                    1,
                    (1, 37.6, 2.1e-09, (8, 84), (0, 73), 0.94),
                ),
            ),
            (
                "text_30_hmmscan_005.out",
                1,
                0,
                ("gi|22748937|ref|NP_065801.1|", "hmmscan", "3.0", 1204, 2),
                (
                    0,
                    "Xpo1",
                    True,
                    7.8e-34,
                    116.6,
                    2,
                    (1, 116.1, 1.1e-33, (109, 271), (1, 148), 0.98),
                ),
            ),
            (
                "text_30_hmmscan_006.out",
                1,
                0,
                ("gi|125490392|ref|NP_038661.2|", "hmmscan", "3.0", 352, 5),
                (
                    0,
                    "Pou",
                    True,
                    7e-37,
                    124.8,
                    1,
                    (1, 123.9, 1.4e-36, (132, 205), (2, 75), 0.97),
                ),
            ),
            (
                "text_30_hmmscan_007.out",
                1,
                0,
                ("gi|125490392|ref|NP_038661.2|", "hmmscan", "3.0", 352, 5),
                (
                    0,
                    "Pou",
                    True,
                    7e-37,
                    124.8,
                    1,
                    (1, 123.9, 1.4e-36, (132, 205), (2, 75), 0.97),
                ),
            ),
            (
                "text_30_hmmscan_008.out",
                1,
                0,
                ("gi|22748937|ref|NP_065801.1|", "hmmscan", "3.0", 1204, 2),
                (
                    0,
                    "Xpo1",
                    True,
                    7.8e-34,
                    116.6,
                    2,
                    (1, 116.1, 1.1e-33, (109, 271), (1, 148), 0.98),
                ),
            ),
            (
                "text_30_hmmscan_009.out",
                1,
                0,
                ("SCO3574", "hmmscan", "3.0", 354, 5),
                (
                    0,
                    "Abhydrolase_1",
                    True,
                    1.4e-19,
                    70.2,
                    1,
                    (1, 65.1, 4.9e-18, (76, 346), (0, 230), 0.87),
                ),
            ),
            (
                "text_30_hmmscan_010.out",
                3,
                0,
                ("bpsA", "hmmscan", "3.0", 3165, 14),
                (
                    0,
                    "AMP-binding",
                    True,
                    0.0,
                    1080.2,
                    3,
                    (1, 360.7, 1.7e-110, (35, 428), (0, 418), 0.96),
                ),
            ),
            (
                "text_30_hmmscan_010.out",
                3,
                -1,
                ("bpsC", "hmmscan", "3.0", 1858, 14),
                (
                    0,
                    "CXglyc",
                    True,
                    4.2e-188,
                    614.8,
                    2,
                    (1, 38.8, 1.1e-12, (44, 309), (30, 301), 0.79),
                ),
            ),
            (
                "text_30_hmmscan_011.out",
                2,
                -1,
                ("6FR3", "hmmscan", "3.1b2", 244, 29),
                (
                    0,
                    "human_B",
                    True,
                    1.1e-43,
                    139.2,
                    1,
                    (1, 138.2, 2.4e-43, (1, 114), (0, 127), 0.98),
                ),
            ),
            (
                "text_31b2_hmmsearch_001.out",
                1,
                0,
                ("infile_sto", "hmmsearch", "3.1b2", 46, 10),
                (
                    0,
                    "KYH38259.1",
                    False,
                    0.017,
                    20.1,
                    1,
                    (1, 19.3, 0.03, (4, 27), (48, 71), 0.91),
                ),
            ),
            (
                "text_31b2_hmmsearch_002.out",
                2,
                -1,
                ("infile_sto2", "hmmsearch", "3.1b2", 46, 10),
                (
                    0,
                    "KYH38259.1",
                    False,
                    0.017,
                    20.1,
                    1,
                    (1, 19.3, 0.03, (4, 27), (48, 71), 0.91),
                ),
            ),
            (
                "text_31b2_hmmscan_001.out",
                1,
                0,
                ("sp|P37569|MCSA_BACSU", "hmmscan", "3.1b2", 185, 108),
                (
                    0,
                    "1e52_A",
                    True,
                    1e-06,
                    29.3,
                    1,
                    (1, 28.6, 1.8e-06, (138, 173), (6, 41), 0.94),
                ),
            ),
            (
                "text_31b1_hmmsearch_001.out",
                2,
                -1,
                ("Pkinase", "hmmsearch", "3.1b1", 260, 4),
                (
                    0,
                    "sp|Q9WUT3|KS6A2_MOUSE",
                    True,
                    8.5e-147,
                    492.3,
                    2,
                    (1, 241.2, 3.6e-70, (0, 260), (58, 318), 0.95),
                ),
            ),
            (
                "text_30_hmmsearch_001.out",
                1,
                0,
                ("globins4", "hmmsearch", "3.0", 149, 0),
                None,
            ),
            (
                "text_30_hmmsearch_002.out",
                1,
                0,
                ("Pkinase", "hmmsearch", "3.0", 260, 7),
                (
                    0,
                    "sp|Q9WUT3|KS6A2_MOUSE",
                    True,
                    8.4e-147,
                    492.3,
                    2,
                    (1, 241.2, 3.5e-70, (0, 260), (58, 318), 0.95),
                ),
            ),
            (
                "text_30_hmmsearch_003.out",
                1,
                0,
                ("Pkinase", "hmmsearch", "3.0", 260, 7),
                (
                    0,
                    "sp|Q9WUT3|KS6A2_MOUSE",
                    True,
                    8.4e-147,
                    492.3,
                    2,
                    (1, 241.2, 3.5e-70, (0, 260), (58, 318), 0.95),
                ),
            ),
            (
                "text_30_hmmsearch_004.out",
                1,
                0,
                ("Pkinase", "hmmsearch", "3.0", 260, 7),
                (
                    0,
                    "sp|Q9WUT3|KS6A2_MOUSE",
                    True,
                    8.4e-147,
                    492.3,
                    2,
                    (1, 241.2, 3.5e-70, (0, 260), (58, 318), 0.95),
                ),
            ),
            (
                "text_30_hmmsearch_005.out",
                2,
                -1,
                ("Pkinase", "hmmsearch", "3.0", 260, 7),
                (
                    0,
                    "sp|Q9WUT3|KS6A2_MOUSE",
                    True,
                    8.4e-147,
                    492.3,
                    2,
                    (1, 241.2, 3.5e-70, (0, 260), (58, 318), 0.95),
                ),
            ),
            (
                "text_31b2_phmmer_001.out",
                2,
                0,
                ("sp|Q6GZX4|001R_FRG3G", "phmmer", "3.1b2", 256, 13),
                (
                    0,
                    "sp|Q6GZX4|001R_FRG3G",
                    True,
                    1.1e-176,
                    590.0,
                    1,
                    (1, 589.9, 1.3e-176, (0, 256), (0, 256), 1.0),
                ),
            ),
            (
                "text_31b2_phmmer_001.out",
                2,
                -1,
                ("sp|Q197F7|003L_IIV3", "phmmer", "3.1b2", 156, 6),
                (
                    0,
                    "sp|Q197F7|003L_IIV3",
                    True,
                    2.4e-107,
                    360.9,
                    1,
                    (1, 360.8, 2.7e-107, (0, 156), (0, 156), 1.0),
                ),
            ),
        ]
        for filename, n_qr, q_idx, q_exp, hit_spec in cases:
            with self.subTest(filename=filename, q_idx=q_idx):
                qresults = list(parse(get_file(filename), FMT))
                self.assertEqual(n_qr, len(qresults))
                qr = qresults[q_idx]
                self.assertEqual(
                    q_exp, (qr.id, qr.program, qr.version, qr.seq_len, len(qr))
                )
                if hit_spec is not None:
                    hi, hid, is_inc, ev, bs, n_hsps, hsp_exp = hit_spec
                    hit = qr[hi]
                    self.assertEqual(
                        (hid, is_inc, ev, bs, n_hsps),
                        (hit.id, hit.is_included, hit.evalue, hit.bitscore, len(hit)),
                    )
                    hsp = hit.hsps[0]
                    self.assertEqual(
                        hsp_exp,
                        (
                            hsp.domain_index,
                            hsp.bitscore,
                            hsp.evalue,
                            hsp.query_range,
                            hsp.hit_range,
                            hsp.acc_avg,
                        ),
                    )

    def test_detailed_domain_and_annotations(self):
        """Test full domain attributes, sequences, and PP/CS/similarity annotations."""
        qr = list(parse(get_file("text_31b1_hmmscan_001.out"), FMT))[-1]
        self.assertEqual("/home/bow/db/hmmer/protdb/Pfam-A.hmm", qr.target)
        # Included hit
        hit = qr[0]
        self.assertEqual(
            (0.5, 1.5, 1), (hit.bias, hit.domain_exp_num, hit.domain_obs_num)
        )
        hsp = hit[0]
        self.assertEqual(
            (True, 0.5, 5e-40, ".]", "..", 130, 205, ".."),
            (
                hsp.is_included,
                hsp.bias,
                hsp.evalue_cond,
                hsp.hit_endtype,
                hsp.query_endtype,
                hsp.env_start,
                hsp.env_end,
                hsp.env_endtype,
            ),
        )
        self.assertEqual(
            "eldleeleefakefkqrrikLgltqadvgsalgalyGkefsqttIcrFEalqLslknmckLkpllekWLeeae",
            hsp.hit.seq,
        )
        self.assertEqual(
            "KALQKELEQFAKLLKQKRITLGYTQADVGLTLGVLFGKVFSQTTICRFEALQLSLKNMCKLRPLLEKWVEEAD",
            hsp.query.seq,
        )
        self.assertEqual(
            "67899******************************************************************96",
            hsp.aln_annotation["PP"],
        )
        self.assertEqual(
            "++ ++ele+fak +kq+ri+Lg+tqadvg +lg+l+Gk+fsqttIcrFEalqLslknmckL+pllekW+eea+",
            hsp.aln_annotation["similarity"],
        )
        # Non-included hit
        self.assertFalse(qr[4].is_included)
        self.assertFalse(qr[4][0].is_included)

        # CS annotation in hmmscan_003
        globin_hsp = next(parse(get_file("text_30_hmmscan_003.out"), FMT))[0][0]
        self.assertIn("CS", globin_hsp.aln_annotation)
        self.assertEqual(len(globin_hsp.query), len(globin_hsp.aln_annotation["CS"]))

    def test_hmmsearch_and_phmmer_annotations(self):
        """Check search descriptions and domain details in both programs."""
        qr = next(parse(get_file("text_30_hmmsearch_004.out"), FMT))
        self.assertEqual("PF00069.17", qr.accession)
        self.assertEqual("Protein kinase domain", qr.description)
        hit = qr[0]
        self.assertEqual(
            "Ribosomal protein S6 kinase alpha-2 OS=Mus musculus GN=Rps6ka2 PE=2 SV=1",
            hit.description,
        )
        self.assertEqual(
            [(4.6e-75, (58, 318)), (1.5e-77, (414, 672))],
            [(hsp.evalue_cond, (hsp.env_start, hsp.env_end)) for hsp in hit],
        )

        # In search output the model is the query, unlike hmmscan.
        self.assertEqual(hit[0].query.seq[:23], "yelleklGsGsfGkVykakk...")
        self.assertEqual(hit[0].hit.seq[:23], "FELLKVLGQGSYGKVFLVRKvtg")

        qr = next(parse(get_file("text_31b2_phmmer_001.out"), FMT))
        hit = qr[0]
        self.assertEqual(
            "Putative transcription factor 001R OS=Frog virus 3 (isolate Goorha) GN=FV3-001R PE=4 SV=1",
            hit.description,
        )
        self.assertEqual(
            (1.4, 3e-181, (0, 256)),
            (hit[0].bias, hit[0].evalue_cond, (hit[0].env_start, hit[0].env_end)),
        )

        self.assertEqual(hit[0].query.seq[:20], "mafsaedvlkeydrrrrmea")
        self.assertEqual(hit[0].hit.seq[:20], "MAFSAEDVLKEYDRRRRMEA")

    def test_30_hmmscan_001_truncated_hit_table(self):
        """Parsing hmmscan 3.0 (text_30_hmmscan_001) cut off in a hit table."""
        with open(get_file("text_30_hmmscan_001.out")) as handle:
            lines = handle.readlines()
        self.assertIn("Globin   Globin", lines[45])
        for end in (43, 45, 46, 48):
            with self.subTest(end=end):
                qresults = parse(StringIO("".join(lines[:end])), FMT)
                self.assertEqual("random_s00", next(qresults).id)
                with self.assertRaisesRegex(ValueError, "ended in the hit table"):
                    next(qresults)

    def test_30_hmmscan_001_orphan_end_line(self):
        """Parsing hmmscan 3.0 (text_30_hmmscan_001) with '//' before any Query."""
        with open(get_file("text_30_hmmscan_001.out")) as handle:
            text = "".join(handle.readlines()[:11]) + "\n//\n[ok]\n"
        with self.assertRaisesRegex(
            ValueError, "Found a '//' line before any 'Query:' line"
        ):
            list(parse(StringIO(text), FMT))

    def test_30_hmmscan_002_padded_query_line(self):
        """Parsing hmmscan 3.0 (text_30_hmmscan_002) after a padded Query line."""
        text = get_file("text_30_hmmscan_002.out").read_text()
        query = "Query:       random_s00  [L=32]\n"
        self.assertIn(query, text)
        text = text.replace(query, "Query: " + " " * 10_000 + "x\n" + query, 1)
        code = f"import sys\nfrom Bio.SearchIO import parse\nfor q in parse(sys.stdin, {FMT!r}): print(q.id, q.seq_len)\n"
        try:
            result = _run_stdin_python(code, text)
        except subprocess.TimeoutExpired:
            self.fail("parsing the file took over 60 seconds")
        self.assertEqual("random_s00 32\n", result.stdout, result.stderr)
        qresults = list(parse(StringIO(text), FMT))
        self.assertEqual([("random_s00", 32)], [(q.id, q.seq_len) for q in qresults])

    def test_30_hmmscan_003_long_blank_aln_lines(self):
        """Parsing hmmscan 3.0 (text_30_hmmscan_003) with long runs of spaces."""
        text = get_file("text_30_hmmscan_003.out").read_text()
        header = "  == domain 1"
        self.assertIn(header, text)
        head, tail = text.split(header, 1)
        header += tail[: tail.index("\n") + 1]
        tail = tail[tail.index("\n") + 1 :]
        spaces = " " * 200_000
        text = head + header + spaces + "\n" + "  x 1 a" + spaces + "\n" + tail
        code = f"import sys\nfrom Bio.SearchIO import parse\nfor q in parse(sys.stdin, {FMT!r}):\n for h in q:\n  for x in h: print(x.hit.seq, x.query.seq)\n"
        try:
            result = _run_stdin_python(code, text)
        except subprocess.TimeoutExpired:
            self.fail("parsing the file took over 60 seconds")
        expected = "".join(
            f"{hsp.hit.seq} {hsp.query.seq}\n"
            for qresult in parse(get_file("text_30_hmmscan_003.out"), FMT)
            for hit in qresult
            for hsp in hit
        )
        self.assertEqual(expected, result.stdout, result.stderr)

    def test_long_alignment(self):
        """Parse a domain alignment of 8 million residues in 82-column blocks."""
        filename = os.fspath(get_file("text_30_hmmscan_003.out"))
        code = f"""\
from io import StringIO
from Bio.SearchIO import read
with open({filename!r}) as handle:
    lines = handle.readlines()
text = "".join(lines[:29] + lines[29:35] * 100_000 + lines[41:])
hsp = read(StringIO(text), {FMT!r})[0][0]
print(len(hsp.query), len(hsp.hit), *map(len, hsp.aln_annotation.values()))
"""
        result = run_python(code)
        self.assertEqual(
            result.stdout, "8200000 8200000 8200000 8200000 8200000\n", result.stderr
        )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
