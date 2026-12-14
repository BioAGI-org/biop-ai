# Copyright 2012 by Wibowo Arindrarto.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for SearchIO FastaIO parsers."""

import os
import re
import tempfile
import unittest
from io import StringIO

import support
from search_tests_common import run_python

from Bio import SearchIO
from Bio.SearchIO import parse

TEST_DIR = support.DATA / "Fasta"
FMT = "fasta-m10"


def get_file(filename):
    """Return the path of a test file."""
    return TEST_DIR / filename


class EndOfFileGuard(StringIO):
    """Text handle that fails if the parser keeps reading at end of file."""

    def __init__(self, text):
        """Initialize the handle with the text to read."""
        super().__init__(text)
        self.reads_at_end = 0

    def readline(self, *args):
        """Read a line, failing after many reads at end of file."""
        line = super().readline(*args)
        if not line:
            self.reads_at_end += 1
            if self.reads_at_end > 100:
                raise AssertionError("parser kept reading at end of file")
        return line


def truncated(filename, n):
    """Return a handle on the first n lines of a test file."""
    with open(get_file(filename)) as handle:
        lines = handle.readlines()
    return EndOfFileGuard("".join(lines[:n]))


def look_up(text, query_id):
    """Write text to a file, index it and return the record for query_id."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cut.m10")
        with open(path, "w", newline="") as handle:
            handle.write(text)
        index = SearchIO.index(path, FMT)
        try:
            return index[query_id]
        finally:
            index.close()


class FastaM10Cases(unittest.TestCase):
    """Tests for FASTA 34, 35, and 36 -m 10 output parsing."""

    def test_all_fixture_files(self):
        """Test parsing all 16 FASTA 34/35/36 m10 fixture files (output001..016)."""
        # (filename, n_qr, q_idx, (q_id, program, version, target, seq_len, n_hits),
        #  hit_spec_or_None: (hit_id, hit_len, n_hsps,
        #                     (bitscore, evalue, aln_span, q_range, h_range, q_strand, h_strand, has_sim)))
        cases = [
            (
                "output001.m10",
                3,
                0,
                (
                    "gi|10955263|ref|NP_052604.1|",
                    "fasta",
                    "35.03",
                    "NC_009649.faa",
                    107,
                    2,
                ),
                (
                    "gi|152973457|ref|YP_001338508.1|",
                    931,
                    1,
                    (25.3, 0.43, 108, (4, 103), (95, 195), 0, 0, False),
                ),
            ),
            (
                "output002.m10",
                3,
                0,
                (
                    "gi|10955263|ref|NP_052604.1|",
                    "fasta",
                    "34.26",
                    "NC_002695.faa",
                    107,
                    2,
                ),
                (
                    "gi|162139799|ref|NP_309634.2|",
                    207,
                    1,
                    (26.5, 1.2, 88, (4, 89), (15, 103), 0, 0, False),
                ),
            ),
            (
                "output003.m10",
                5,
                0,
                (
                    "gi|152973837|ref|YP_001338874.1|",
                    "fasta",
                    "34.26",
                    "NC_002127.faa",
                    183,
                    1,
                ),
                (
                    "gi|10955263|ref|NP_052604.1|",
                    107,
                    1,
                    (17.7, 0.26, 55, (86, 141), (17, 69), 0, 0, False),
                ),
            ),
            (
                "output004.m10",
                3,
                0,
                ("ref|NC_002127.1|:413-736", "fasta", "35.04", "NC_002695.ffn", 324, 0),
                None,
            ),
            (
                "output004.m10",
                3,
                1,
                (
                    "ref|NC_002127.1|:c1351-971",
                    "fasta",
                    "35.04",
                    "NC_002695.ffn",
                    381,
                    1,
                ),
                (
                    "ref|NC_002695.1|:1970775-1971404",
                    630,
                    1,
                    (35.2, 0.045, 102, (3, 105), (312, 414), 1, 1, True),
                ),
            ),
            (
                "output005.m10",
                3,
                1,
                (
                    "gi|10955264|ref|NP_052605.1|",
                    "ssearch",
                    "35.03",
                    "NC_002128.faa",
                    126,
                    1,
                ),
                (
                    "gi|10955282|ref|NP_052623.1|",
                    163,
                    1,
                    (26.0, 0.025, 110, (11, 114), (38, 148), 0, 0, False),
                ),
            ),
            (
                "output006.m10",
                1,
                0,
                ("query", "fasta", "35.04", "orchid_cds.txt", 131, 1),
                (
                    "gi|116660610|gb|EG558221.1|EG558221",
                    573,
                    1,
                    (139.6, 7.2e-38, 131, (0, 131), (359, 490), -1, 1, True),
                ),
            ),
            (
                "output007.m10",
                3,
                0,
                (
                    "gi|10955263|ref|NP_052604.1|",
                    "fasta",
                    "36.3.4",
                    "NC_009649.faa",
                    107,
                    3,
                ),
                (
                    "gi|152973457|ref|YP_001338508.1|",
                    931,
                    1,
                    (28.5, 0.048, 108, (4, 103), (95, 195), 0, 0, True),
                ),
            ),
            (
                "output008.m10",
                4,
                1,
                (
                    "sp|Q9NSY1|BMP2K_HUMAN",
                    "tfastx",
                    "36.3.4",
                    "rhodopsin_nucs.fasta",
                    1161,
                    2,
                ),
                (
                    "gi|283855822|gb|GQ290312.1|",
                    983,
                    1,
                    (28.0, 0.026, 65, (452, 514), (122, 317), 0, 0, True),
                ),
            ),
            (
                "output009.m10",
                3,
                1,
                ("gi|255708421:1-99", "fasta", "36.3.5c", "mrnalib.fasta", 99, 1),
                (
                    "gi|23308614|ref|NM_152952.1|",
                    5188,
                    1,
                    (23.6, 1.4, 22, (7, 29), (3483, 3505), -1, 1, False),
                ),
            ),
            (
                "output010.m10",
                1,
                0,
                ("random_s00", "fasta", "36.3.5c", "mrnalib.fasta", 15, 0),
                None,
            ),
            (
                "output011.m10",
                1,
                0,
                ("gi|255708421:1-99", "fasta", "36.3.5c", "mrnalib.fasta", 99, 5),
                (
                    "gi|284005422|ref|NM_001171502.1|",
                    429,
                    1,
                    (23.6, 1.4, 42, (33, 75), (11, 52), 1, 1, False),
                ),
            ),
            (
                "output012.m10",
                1,
                0,
                ("gi|156718121:2361-2376", "fasta", "36.3.5c", "mrnalib.fasta", 16, 8),
                (
                    "gi|77681427|ref|NM_001016495.2|",
                    554,
                    1,
                    (21.0, 1.4, 15, (1, 16), (529, 544), 1, 1, False),
                ),
            ),
            (
                "output013.m10",
                3,
                1,
                ("sp|Q9Y2H6|68-133", "fasta", "36.3.5c", "protlib.fasta", 66, 1),
                (
                    "gi|291391832|ref|XP_002712264.1|",
                    33406,
                    1,
                    (30.2, 0.43, 71, (0, 66), (10704, 10775), 0, 0, False),
                ),
            ),
            (
                "output014.m10",
                1,
                0,
                ("random_s00", "fasta", "36.3.5c", "protlib.fasta", 16, 0),
                None,
            ),
            (
                "output015.m10",
                1,
                0,
                ("sp|Q9Y2H6|68-133", "fasta", "36.3.5c", "protlib.fasta", 66, 2),
                (
                    "gi|194762369|ref|XP_001963317.1|",
                    1761,
                    1,
                    (26.0, 0.42, 71, (5, 66), (128, 195), 0, 0, False),
                ),
            ),
            (
                "output016.m10",
                1,
                0,
                ("sp|Q9Y2H6|265-345", "fasta", "36.3.5c", "protlib.fasta", 81, 17),
                (
                    "gi|167518632|ref|XP_001743656.1|",
                    1145,
                    1,
                    (26.1, 0.32, 23, (56, 79), (424, 447), 0, 0, False),
                ),
            ),
        ]
        for filename, n_qr, q_idx, q_exp, hit_spec in cases:
            with self.subTest(filename=filename, q_idx=q_idx):
                qresults = list(parse(get_file(filename), FMT))
                self.assertEqual(n_qr, len(qresults))
                self.check_hsp_statistics(filename, qresults)
                for qr in qresults:
                    for hit in qr:
                        self.assertEqual(qr.id, hit.query_id)
                        for hsp in hit:
                            self.assertEqual(
                                (hit.id, qr.id), (hsp.hit_id, hsp.query_id)
                            )
                qr = qresults[q_idx]
                self.assertEqual(
                    q_exp,
                    (qr.id, qr.program, qr.version, qr.target, qr.seq_len, len(qr)),
                )
                if hit_spec is not None:
                    hid, hlen, nhsps, hsp_exp = hit_spec
                    hit = qr[0]
                    self.assertEqual(
                        (hid, hlen, nhsps), (hit.id, hit.seq_len, len(hit))
                    )
                    hsp = hit[0]
                    self.assertEqual(
                        hsp_exp,
                        (
                            hsp.bitscore,
                            hsp.evalue,
                            hsp.aln_span,
                            hsp.query_range,
                            hsp.hit_range,
                            hsp.query_strand,
                            hsp.hit_strand,
                            "similarity" in hsp.aln_annotation,
                        ),
                    )

    def check_hsp_statistics(self, filename, qresults):
        """Compare scores and identity, grouping repeated hits on opposite strands."""
        expected = {}
        for line in get_file(filename).read_text().splitlines():
            if line.startswith(">>>"):
                query_id = line[3:].split(",")[0]
            elif line.startswith(">>"):
                hit_id = line[2:].split()[0]
            elif re.match(r"; \w+_bits:", line):
                bits = float(line.split()[-1])
            elif re.match(r"; \w+_expect:", line):
                evalue = float(line.split()[-1])
            elif re.match(r"; \w+_ident:", line):
                identity = float(line.split()[-1]) * 100
                expected.setdefault((query_id, hit_id), []).append(
                    (bits, evalue, identity)
                )
        actual = {
            (query.id, hit.id): [
                (hsp.bitscore, hsp.evalue, hsp.ident_pct) for hsp in hit
            ]
            for query in qresults
            for hit in query
        }
        self.assertEqual(actual, expected)

    def test_detailed_scores_and_sequences(self):
        """Test detailed FASTA score fields, sequences, and al_cons similarity."""
        qr34 = next(parse(get_file("output002.m10"), FMT))
        hsp34 = qr34[0][0]
        self.assertEqual(
            (55, 55, 77, 110.8, 77),
            (
                hsp34.initn_score,
                hsp34.init1_score,
                hsp34.opt_score,
                hsp34.z_score,
                hsp34.sw_score,
            ),
        )
        self.assertAlmostEqual(28.4, hsp34.ident_pct)
        self.assertAlmostEqual(54.5, hsp34.pos_pct)
        self.assertEqual("SGSNTRRRAISRPVR--LTAEE", hsp34.query.seq[:22])
        self.assertEqual(88, len(hsp34.query))

        qr36 = next(parse(get_file("output007.m10"), FMT))
        hsp36 = qr36[0][0]
        self.assertEqual(len(hsp36.query), len(hsp36.aln_annotation["similarity"]))


class TruncatedCases(unittest.TestCase):
    """A file cut off part way through raises ValueError, not a hang."""

    def test_empty_file(self):
        """Test an empty file, which holds no query results."""
        self.assertEqual(list(parse(EndOfFileGuard(""), FMT)), [])

    def test_cut_in_preamble(self):
        """Test a file that ends before the 'Query' line of its preamble."""
        for name, handle in (
            ("output001.m10, 1 line", truncated("output001.m10", 1)),
            ("output001.m10, 3 lines", truncated("output001.m10", 3)),
            ("output001.m10, 6 lines", truncated("output001.m10", 6)),
            ("output002.m10, 6 lines", truncated("output002.m10", 6)),
            ("FASTA sequence", EndOfFileGuard(">seq1\nACGT\n")),
        ):
            with self.subTest(name):
                with self.assertRaises(ValueError) as cm:
                    list(parse(handle, FMT))
                self.assertEqual(
                    str(cm.exception),
                    "File ended before the 'Query' line of the FASTA preamble",
                )

    def test_cut_in_version_line(self):
        """Test a file that ends part way through its ' version' line."""
        lines = get_file("output001.m10").read_text().splitlines(True)
        self.assertEqual(lines[2], " version 35.03 Feb. 18, 2008\n")
        for n in range(len(lines[2])):
            text = "".join(lines[:2]) + lines[2][:n]
            with self.subTest(cut=lines[2][:n]):
                with self.assertRaises(ValueError) as cm:
                    list(parse(EndOfFileGuard(text), FMT))
                if n == len(" version"):
                    self.assertEqual(
                        str(cm.exception),
                        "Expected a version number on the FASTA version line:\n' version'",
                    )

    def test_blank_version(self):
        """Test a complete file whose ' version' line has only spaces after it."""
        lines = get_file("output001.m10").read_text().splitlines(True)
        for version_line in (" version \n", " version  \n", " version\n"):
            text = "".join(lines[:2] + [version_line] + lines[3:])
            with self.subTest(line=version_line):
                with self.assertRaises(ValueError) as cm:
                    list(parse(StringIO(text), FMT))
                self.assertEqual(
                    str(cm.exception),
                    "Expected a version number on the FASTA version line:\n"
                    + repr(version_line),
                )

    def test_blank_target_library(self):
        """Test a target library line with only spaces after its label."""
        for filename, n, blank in (
            ("output002.m10", 10, " vs \n"),
            ("output002.m10", 10, " vs  \n"),
            ("output001.m10", 8, "Library: \n"),
        ):
            lines = get_file(filename).read_text().splitlines(True)
            text = "".join(lines[:n] + [blank] + lines[n + 1 :])
            with (
                self.subTest(filename=filename, line=blank),
                self.assertRaisesRegex(
                    ValueError, "^Expected the target library line after"
                ),
            ):
                list(parse(StringIO(text), FMT))

    def test_cut_near_first_query_line(self):
        """Test a file that ends just before or after its first query line."""
        no_query = (
            "File ended before the first query line '>>>ID DESCRIPTION - LENGTH aa'"
        )
        no_target = (
            "Expected the target library line after the query line"
            " of query 'gi|10955263|ref|NP_052604.1|', found:\n''"
        )
        for filename, n, message in (
            ("output002.m10", 7, no_query),
            ("output002.m10", 8, no_query),
            ("output002.m10", 9, no_query),
            ("output001.m10", 7, no_query),
            ("output002.m10", 10, no_target),
            ("output001.m10", 8, no_target),
        ):
            with self.subTest(filename=filename, lines=n):
                with self.assertRaises(ValueError) as cm:
                    list(parse(truncated(filename, n), FMT))
                self.assertEqual(str(cm.exception), message)

    def test_cut_before_query_alignments(self):
        """Test a file that ends between a query's library line and its hits."""
        first = "gi|10955263|ref|NP_052604.1|"
        for filename, n, query_id in (
            ("output001.m10", 9, first),
            ("output001.m10", 20, first),
            ("output002.m10", 11, first),
            ("output002.m10", 30, first),
            ("output007.m10", 12, first),
            ("output004.m10", 26, "ref|NC_002127.1|:c1351-971"),
        ):
            message = f"File ended before the '>>><<<' end marker of query {query_id!r}"
            with self.subTest(filename=filename, lines=n, via="parse"):
                with self.assertRaises(ValueError) as cm:
                    list(parse(truncated(filename, n), FMT))
                self.assertEqual(str(cm.exception), message)
            with self.subTest(filename=filename, lines=n, via="index"):
                with self.assertRaises(ValueError) as cm:
                    look_up(truncated(filename, n).getvalue(), query_id)
                self.assertEqual(str(cm.exception), message)

    def test_query_end_before_first_hit(self):
        """Test a query whose alignments end before its first '>>' hit line."""
        lines = get_file("output002.m10").read_text().splitlines(True)
        message = (
            "Expected a '>>' hit line in the alignments of query"
            " 'gi|10955263|ref|NP_052604.1|', found:\n"
        )
        for n in (81, 94):
            for rest in ([">>><<<\n"], lines[157:]):
                text = "".join(lines[:n] + rest)
                with self.subTest(lines=n, next=rest[0], via="parse"):
                    with self.assertRaises(ValueError) as cm:
                        list(parse(StringIO(text), FMT))
                    self.assertEqual(str(cm.exception), message + repr(rest[0]))
                with self.subTest(lines=n, next=rest[0], via="index"):
                    with self.assertRaises(ValueError) as cm:
                        look_up(text, "gi|10955263|ref|NP_052604.1|")
                    self.assertEqual(str(cm.exception), message + repr(">>><<<\n"))

    def test_hit_description_with_query_mark(self):
        """Test a '>>' hit line whose description holds '>>>'."""
        original = get_file("output002.m10").read_text().splitlines(True)
        query_id = "gi|10955263|ref|NP_052604.1|"
        hits = (
            (94, "gi|162139799|ref|NP_309634.2|", "23S rRNA pseudouridine synthase E"),
            (126, "gi|15831859|ref|NP_310632.1|", "trehalose-6-phosphate phosphatase"),
        )
        for i, (n, hit_id, name) in enumerate(hits):
            lines = original.copy()
            description = f"{name} [Escherichia coli O157:H7 str. Sakai]"
            self.assertEqual(lines[n], f">>{hit_id} {description}\n")
            lines[n] = f">>{hit_id} {description} >>> annotation\n"
            text = "".join(lines)
            qresults = list(parse(StringIO(text), FMT))
            self.assertEqual([len(q) for q in qresults], [2, 2, 2])
            for via, qresult in (
                ("parse", qresults[0]),
                ("index", look_up(text, query_id)),
            ):
                with self.subTest(line=n + 1, via=via):
                    self.assertEqual(qresult.id, query_id)
                    self.assertEqual(qresult.hit_keys, [hit[1] for hit in hits])
                    self.assertEqual(
                        qresult[i].description, f"{description} >>> annotation"
                    )

    def test_malformed_hit_lines(self):
        """Test malformed ';' attribute line, bare '>>' hit line, and hit block before query."""
        lines = get_file("output002.m10").read_text().splitlines(True)
        bad_attr = lines.copy()
        bad_attr[95] = "; bogus line\n"
        with self.assertRaises(ValueError) as cm:
            list(parse(StringIO("".join(bad_attr)), FMT))
        self.assertEqual(str(cm.exception), "Unexpected line: '; bogus line\\n'")

        bare = lines.copy()
        bare[94] = ">>\n"
        for aligned in (lines[116], "> ..\n"):
            bare[116] = aligned
            with self.subTest(aligned=aligned):
                with self.assertRaises(ValueError) as cm:
                    list(parse(StringIO("".join(bare)), FMT))
                self.assertEqual(
                    str(cm.exception), "Hit line with no identifier: '>>\\n'"
                )

        lines1 = get_file("output001.m10").read_text().splitlines(True)
        with self.assertRaises(ValueError) as cm:
            list(parse(StringIO("".join(lines1[:7] + lines1[23:])), FMT))
        self.assertEqual(
            str(cm.exception),
            "Expected a query line '>>>ID DESCRIPTION - LENGTH aa'"
            " before the first hit block, found:\n" + repr(lines1[23]),
        )

    def test_cut_before_first_hit(self):
        """Test a query whose alignments end before the first '>>' hit."""
        for n, query_id in (
            (24, "gi|10955263|ref|NP_052604.1|"),
            (30, "gi|10955263|ref|NP_052604.1|"),
            (39, "gi|10955263|ref|NP_052604.1|"),
            (121, "gi|10955264|ref|NP_052605.1|"),
        ):
            with self.subTest(lines=n):
                with self.assertRaises(ValueError) as cm:
                    list(parse(truncated("output001.m10", n), FMT))
                self.assertEqual(
                    str(cm.exception),
                    f"File ended before the first '>>' hit line of query {query_id!r}",
                )

    def test_cut_inside_hits(self):
        """Test a query whose alignments end part way through its hits."""
        for filename, n in (
            ("output001.m10", 40),
            ("output001.m10", 50),
            ("output001.m10", 52),
            ("output001.m10", 60),
            ("output001.m10", 70),
            ("output001.m10", 92),
            ("output001.m10", 105),
            ("output007.m10", 75),
            ("output007.m10", 77),
        ):
            with self.subTest(filename=filename, lines=n):
                with self.assertRaises(ValueError) as cm:
                    list(parse(truncated(filename, n), FMT))
                self.assertEqual(
                    str(cm.exception),
                    "File ended inside the alignments of query 'gi|10955263|ref|NP_052604.1|'",
                )

    def test_end_marker_inside_hsp(self):
        """Test a '>>><<<' end marker part way through an HSP block."""
        lines = get_file("output002.m10").read_text().splitlines(True)
        for n, block in (
            (95, "query"),
            (106, "query"),
            (112, "query"),
            (116, "hit"),
            (119, "hit"),
        ):
            text = "".join(lines[:n]) + ">>><<<\n"
            message = (
                "^Incomplete HSP alignment block for hit"
                rf" 'gi\|162139799\|ref\|NP_309634\.2\|': {block} block is missing"
            )
            with (
                self.subTest(lines=n, via="parse"),
                self.assertRaisesRegex(ValueError, message),
            ):
                list(parse(StringIO(text), FMT))
            with (
                self.subTest(lines=n, via="index"),
                self.assertRaisesRegex(ValueError, message),
            ):
                look_up(text, "gi|10955263|ref|NP_052604.1|")
        text = "".join(lines[:94]) + ">>\n>>><<<\n"
        message = "^Hit line with no identifier: '>>\\\\n'$"
        with (
            self.subTest(lines="bare '>>'", via="parse"),
            self.assertRaisesRegex(ValueError, message),
        ):
            list(parse(StringIO(text), FMT))
        with (
            self.subTest(lines="bare '>>'", via="index"),
            self.assertRaisesRegex(ValueError, message),
        ):
            look_up(text, "gi|10955263|ref|NP_052604.1|")


class LongLineCases(unittest.TestCase):
    """Long query and sequence lines are parsed in linear time."""

    def test_query_line_without_length(self):
        """Test a query line without its '- <length> aa' ending."""
        filename = os.fspath(get_file("output001.m10"))
        code = f"""\
from io import StringIO
from Bio.SearchIO import parse
with open({filename!r}) as handle:
    lines = handle.readlines()
line = lines[7].replace(" - 107 aa\\n", " " * 2400 + "\\n")
try:
    list(parse(StringIO("".join(lines[:7]) + line), "fasta-m10"))
except ValueError:
    print("ValueError")
"""
        result = run_python(code)
        self.assertEqual(result.stdout, "ValueError\n", result.stderr)
        lines = get_file("output001.m10").read_text().splitlines(True)
        line = lines[7].replace(" - 107 aa\n", " " * 600 + "\n")
        with self.assertRaises(ValueError) as cm:
            list(parse(EndOfFileGuard("".join(lines[:7]) + line), FMT))
        self.assertEqual(
            str(cm.exception),
            "Expected a query line '>>>ID DESCRIPTION - LENGTH aa' (or nt),"
            f" found:\n{line!r}",
        )

    def test_long_run_of_gaps(self):
        """Test an aligned sequence that starts with a long run of gaps."""
        filename = os.fspath(get_file("output001.m10"))
        code = f"""\
from io import StringIO
from Bio.SearchIO import parse
with open({filename!r}) as handle:
    text = handle.read()
flank = "\\n" + "-" * 26 + "MTKRSGSNT"
text = text.replace(flank, "\\n" + "-" * 400_000 + flank[1:])
print(next(parse(StringIO(text), "fasta-m10")).hsps[0].query_range)
"""
        result = run_python(code)
        self.assertEqual(result.stdout, "(4, 103)\n", result.stderr)
        text = get_file("output001.m10").read_text()
        flank = "\n" + "-" * 26 + "MTKRSGSNT"
        self.assertEqual(text.count(flank), 1)
        padded = text.replace(flank, "\n" + "-" * 40000 + flank[1:])
        expected = [q.hsps for q in parse(StringIO(text), FMT)]
        found = [q.hsps for q in parse(EndOfFileGuard(padded), FMT)]
        self.assertEqual([len(h) for h in found], [len(h) for h in expected])
        for hsps, hsps_exp in zip(found, expected):
            for hsp, hsp_exp in zip(hsps, hsps_exp):
                self.assertEqual(
                    (hsp.query.seq, hsp.hit.seq, hsp.query_range, hsp.hit_range),
                    (
                        hsp_exp.query.seq,
                        hsp_exp.hit.seq,
                        hsp_exp.query_range,
                        hsp_exp.hit_range,
                    ),
                )

    def test_long_alignment(self):
        """Test an alignment of 10 million residues in 50-residue lines."""
        filename = os.fspath(get_file("output001.m10"))
        code = f"""\
from io import StringIO
from Bio.SearchIO import parse
with open({filename!r}) as handle:
    head = "".join(handle.readlines()[:39])
n = 10_000_000
coords = f"; sq_offset: 1\\n; sq_type: p\\n; al_start: 1\\n; al_stop: {{n}}\\n"
coords += "; al_display_start: 1\\n"
block = ("A" * 50 + "\\n") * (n // 50)
text = (
    head
    + ">>hit1 desc\\n; sw_overlap: 1\\n"
    + f">gi|10955263| ..\\n; sq_len: {{n}}\\n" + coords + block
    + f">hit1 ..\\n; sq_len: {{n}}\\n" + coords + block
    + "; al_cons:\\n" + block.replace("A", ":")
    + ">>><<<\\n"
)
hsp = next(parse(StringIO(text), "fasta-m10")).hsps[0]
print(len(hsp.query), len(hsp.hit), len(hsp.aln_annotation["similarity"]))
print(hsp.query.seq == hsp.hit.seq == "A" * n)
"""
        result = run_python(code)
        self.assertEqual(
            result.stdout, "10000000 10000000 10000000\nTrue\n", result.stderr
        )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
