# Copyright 2004 by Frank Kauff.  All rights reserved.
# Revisions copyright 2008-2013 by Peter Cock. All rights reserved.
# Revisions copyright 2009-2009 by Michiel de Hoon. All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for Ace module."""

import re
import unittest
from io import StringIO
from unittest import mock

import support

from Bio import SeqIO
from Bio.Sequencing import Ace

# Per contig, store the CT count and the first and last read's RT and WR counts.
ACE_FIXTURES = (
    (
        "contig1.ace",
        2,
        16,
        [
            (
                "phrap_params",
                "phrap",
                "040203:114710",
                [
                    "phrap 304_nuclsu.fasta.screen -new_ace -retain_duplicates",
                    "phrap version 0.990329",
                ],
            )
        ],
        ((1, (4, 1), (0, 0)), (2, (0, 0), (0, 1))),
    ),
    ("seq.cap.ace", 1, 6, None, ((0, (0, 0), (0, 0)),)),
    (
        "consed_sample.ace",
        1,
        8,
        [
            (
                "phrap_params",
                "phrap",
                "990621:161947",
                [
                    "/usr/local/genome/bin/phrap standard.fasta.screen -new_ace -view",
                    "phrap version 0.990319",
                ],
            )
        ],
        ((3, (0, 0), (0, 0)),),
    ),
)


class AceFixtureTests(unittest.TestCase):
    """Data-driven tests for Ace.read and Ace.parse across phrap, CAP3, and CONSED files."""

    def _assert_contig_source(self, contig, source):
        """Compare all reads, clipping, qualities and placements with the fixture."""
        consensus, qualities, _ = re.split(r"\n[ \t]*\n", source, maxsplit=2)
        header, sequence = consensus.split("\n", 1)
        name, nbases, nreads, nsegments, uorc = header.split()
        self.assertEqual(
            (contig.name, contig.nbases, contig.nreads, contig.nsegments, contig.uorc),
            (name, int(nbases), int(nreads), int(nsegments), uorc),
        )
        self.assertEqual(contig.sequence, "".join(sequence.split()))
        self.assertEqual(len(contig.sequence), int(nbases))
        self.assertEqual(contig.quality, list(map(int, qualities.split()[1:])))
        self.assertEqual(
            [(entry.name, entry.coru, entry.padded_start) for entry in contig.af],
            [
                (name, strand, int(start))
                for name, strand, start in (
                    line.split()
                    for line in re.findall(r"^AF (.+)$", source, re.MULTILINE)
                )
            ],
        )
        self.assertEqual(
            [(entry.padded_start, entry.padded_end, entry.name) for entry in contig.bs],
            [
                (int(start), int(end), name)
                for start, end, name in (
                    line.split()
                    for line in re.findall(r"^BS (.+)$", source, re.MULTILINE)
                )
            ],
        )
        reads = re.split(r"^RD ", source, flags=re.MULTILINE)[1:]
        self.assertEqual(len(contig.reads), len(reads))
        for read, read_source in zip(contig.reads, reads, strict=True):
            header, sequence = re.split(r"\n[ \t]*\n", read_source, maxsplit=1)[
                0
            ].split("\n", 1)
            name, padded, info, tags = header.split()
            with self.subTest(read=name):
                self.assertEqual(
                    (
                        read.rd.name,
                        read.rd.padded_bases,
                        read.rd.info_items,
                        read.rd.read_tags,
                    ),
                    (name, int(padded), int(info), int(tags)),
                )
                self.assertEqual(read.rd.sequence, "".join(sequence.split()))
                self.assertEqual(len(read.rd.sequence), int(padded))
                clipping = re.search(r"^QA (.+)$", read_source, re.MULTILINE)[1]
                self.assertEqual(
                    (
                        read.qa.qual_clipping_start,
                        read.qa.qual_clipping_end,
                        read.qa.align_clipping_start,
                        read.qa.align_clipping_end,
                    ),
                    tuple(map(int, clipping.split())),
                )
                metadata = re.search(r"^DS (.*)$", read_source, re.MULTILINE)
                if metadata is None:
                    self.assertIsNone(read.ds)
                else:
                    fields = re.split(r"([A-Z_]+): ", metadata[1])
                    expected = dict(zip(fields[1::2], fields[2::2], strict=True))
                    keys = (
                        "CHROMAT_FILE",
                        "PHD_FILE",
                        "TIME",
                        "CHEM",
                        "DYE",
                        "TEMPLATE",
                        "DIRECTION",
                    )
                    self.assertEqual(
                        {key: getattr(read.ds, key.lower()) for key in keys},
                        {key: expected.get(key, "").strip() for key in keys},
                    )

    def test_read_and_parse_fixtures(self):
        """Verify Ace.read and Ace.parse across all ACE fixture files."""
        for filename, ncontigs, nreads, expected_wa, expected_contigs in ACE_FIXTURES:
            path = support.DATA / "Ace" / filename
            with self.subTest(filename=filename):
                with open(path) as handle:
                    record = Ace.read(handle)
                with open(path) as handle:
                    parsed = list(Ace.parse(handle))

                self.assertEqual(record.ncontigs, ncontigs)
                self.assertEqual(record.nreads, nreads)
                if expected_wa is None:
                    self.assertIsNone(record.wa)
                else:
                    self.assertEqual(
                        [(w.tag_type, w.program, w.date, w.info) for w in record.wa],
                        expected_wa,
                    )

                self.assertEqual(len(record.contigs), len(expected_contigs))
                self.assertEqual(len(parsed), len(expected_contigs))
                sources = re.split(r"^CO ", path.read_text(), flags=re.MULTILINE)[1:]
                for contig, pcontig, exp, source in zip(
                    record.contigs, parsed, expected_contigs, sources, strict=True
                ):
                    self._assert_contig_source(contig, source)
                    self._assert_contig_source(pcontig, source)
                    n_ct, first_tags, last_tags = exp
                    self.assertEqual(len(contig.ct or []), n_ct)
                    for read, tags in (
                        (contig.reads[0], first_tags),
                        (contig.reads[-1], last_tags),
                    ):
                        self.assertEqual((len(read.rt or []), len(read.wr or [])), tags)

    def test_contig1_tag_details(self):
        """Spot-check AF, BS, CT, RT, and WR tag fields in contig1.ace."""
        with open(support.DATA / "Ace" / "contig1.ace") as handle:
            record = Ace.read(handle)
        c1 = record.contigs[0]
        self.assertEqual(
            (c1.af[1].name, c1.af[1].coru, c1.af[1].padded_start),
            ("BL060c3-LR0R.b.ab1", "U", 1),
        )
        self.assertEqual(
            (c1.bs[15].name, c1.bs[15].padded_start, c1.bs[15].padded_end),
            ("BL060c3-LR5.g.ab1", 434, 438),
        )
        ct = c1.ct[0]
        self.assertEqual(
            (
                ct.name,
                ct.tag_type,
                ct.program,
                ct.padded_start,
                ct.padded_end,
                ct.date,
                ct.info,
            ),
            (
                "Contig1",
                "repeat",
                "phrap",
                52,
                53,
                "555456:555432",
                [
                    "This is the first line of comment for c1",
                    "and this the second for c1",
                ],
            ),
        )
        rt = c1.reads[0].rt[0]
        self.assertEqual(
            (rt.name, rt.tag_type, rt.program, rt.padded_start, rt.padded_end, rt.date),
            (
                "BL060c3-LR5.g.ab1",
                "matchElsewhereHighQual",
                "phrap",
                590,
                607,
                "040217:110357",
            ),
        )


class AceSeqIOErrors(unittest.TestCase):
    """Malformed contigs raise ValueError via Bio.SeqIO."""

    ace = """\
AS 1 1

CO Contig1 6 1 1 U
AC*GTA

BQ
 20 21 22 23 24

AF read1 U 1
BS 1 6 read1

RD read1 6 0 0
AC*GTA

QA 1 6 1 6
DS CHROMAT_FILE: read1 PHD_FILE: read1.phd.1 TIME: Thu Jan 1 00:00:00 2009

"""

    def parse(self, text):
        return list(SeqIO.parse(StringIO(text), "ace"))

    def test_valid(self):
        """Check the minimal contig used below parses."""
        (record,) = self.parse(self.ace)
        self.assertEqual(record.seq, "AC-GTA")
        self.assertEqual(
            record.letter_annotations["phred_quality"], [20, 21, 0, 22, 23, 24]
        )

    def test_both_gap_characters(self):
        """Check a consensus using both '*' and '-' raises ValueError."""
        text = self.ace.replace("AC*GTA\n\nBQ", "A-*GTA\n\nBQ")
        with self.assertRaisesRegex(
            ValueError,
            "^Consensus of contig 'Contig1' uses both '\\*' and '-' as gap characters$",
        ):
            self.parse(text)

    def test_too_many_qualities(self):
        """Check a BQ line with an extra quality value raises ValueError."""
        text = self.ace.replace(" 20 21 22 23 24", " 20 21 22 23 24 25")
        with self.assertRaisesRegex(
            ValueError,
            "^Contig 'Contig1' has 6 BQ quality values for 5 non-gap consensus bases$",
        ):
            self.parse(text)

    def test_too_few_qualities(self):
        """Check a BQ line missing a quality value raises ValueError."""
        text = self.ace.replace(" 20 21 22 23 24", " 20 21 22 23")
        with self.assertRaisesRegex(
            ValueError,
            "^Contig 'Contig1' has 4 BQ quality values for 5 non-gap consensus bases$",
        ):
            self.parse(text)


class CountingRT(Ace.rt):
    """RT tag counting how often its name is read or it is compared."""

    looks = 0
    __hash__ = object.__hash__

    @property
    def name(self):
        CountingRT.looks += 1
        return self._name

    @name.setter
    def name(self, value):
        self._name = value

    def __eq__(self, other):
        CountingRT.looks += 1
        return self is other


class AceReadSortsTags(unittest.TestCase):
    """Ace.read moves misplaced RT tags in time linear in their number."""

    def test_footer_tags_linear(self):
        """Check footer RT tags reach their reads without pairwise scans."""
        nreads = 300
        last = f"r{nreads - 1}"
        lines = [f"AS 1 {nreads}", "", f"CO c 1 {nreads} 0 U", "A", "", "BQ", "1"]
        for i in range(nreads):
            lines += ["", f"RD r{i} 1 0 0", "A", "", "QA 1 1 1 1"]
        lines += ["", "RT{"]
        lines += [f"{last} own phrap 1 1 040217:110357"] * nreads
        lines += [f"r{i} moved phrap 1 1 040217:110357" for i in range(nreads - 1)]
        lines += ["}", ""]
        CountingRT.looks = 0
        with mock.patch.object(Ace, "rt", CountingRT):
            record = Ace.read(StringIO("\n".join(lines)))
        looks = CountingRT.looks
        reads = record.contigs[0].reads
        self.assertEqual(len(reads), nreads)
        for i, read in enumerate(reads[:-1]):
            self.assertEqual(
                [(t.name, t.tag_type) for t in read.rt], [(f"r{i}", "moved")]
            )
        self.assertEqual(
            [(t.name, t.tag_type) for t in reads[-1].rt], [(last, "own")] * nreads
        )
        self.assertLess(looks, 10 * 2 * nreads)

    def test_footer_tags_duplicate_read_names(self):
        """Check footer tags go to one read only when read names repeat."""
        lines = ["AS 1 4", "", "CO c 1 4 0 U", "A", "", "BQ", "1"]
        for name in ["r", "r", "r", "z"]:
            lines += ["", f"RD {name} 1 0 0", "A", "", "QA 1 1 1 1"]
        lines += ["", "RT{"] + ["r x p 1 1 000000:000000"] * 2 + ["}"]
        lines += ["", "WR{"] + ["r x p 000000:000000"] * 2 + ["}", ""]
        record = Ace.read(StringIO("\n".join(lines)))
        reads = record.contigs[0].reads
        self.assertEqual([len(r.rt or []) for r in reads], [2, 0, 0, 0])
        self.assertEqual([len(r.wr or []) for r in reads], [2, 0, 0, 0])

    def test_footer_tags_duplicate_contig_names(self):
        """Check footer CT tags go to one contig only when contig names repeat."""
        lines = ["AS 3 3"]
        for i, name in enumerate(["c", "c", "d"]):
            lines += ["", f"CO {name} 1 1 0 U", "A", "", "BQ", "1"]
            lines += ["", f"RD r{i} 1 0 0", "A", "", "QA 1 1 1 1"]
        lines += ["", "CT{", "c repeat phrap 1 1 040217:110357", "}"]
        lines += ["", "CT{", "c repeat phrap 1 1 040217:110357", "}", ""]
        record = Ace.read(StringIO("\n".join(lines)))
        self.assertEqual([len(c.ct or []) for c in record.contigs], [2, 0, 0])

    def test_footer_tags_naming_nothing_kept(self):
        """Check tags naming no read or contig survive the sort."""
        lines = ["AS 1 1", "", "CO c0 1 1 0 U", "A", "", "BQ", "1"]
        lines += ["", "RD r0 1 0 0", "A", "", "QA 1 1 1 1"]
        lines += ["", "RT{", "r0 comment phrap 1 2 040217:110357", "}"]
        lines += ["", "RT{", "nobody comment phrap 1 2 040217:110357", "}"]
        lines += ["", "CT{", "noContig repeat phrap 1 2 040217:110357", "}", ""]
        record = Ace.read(StringIO("\n".join(lines)))
        contig = record.contigs[0]
        self.assertEqual([t.name for t in contig.reads[0].rt], ["r0", "nobody"])
        self.assertEqual([t.name for t in contig.ct], ["noContig"])

    def test_sort_again_keeps_wa_tags(self):
        """Check a second sort() does not duplicate the WA tags."""
        with open(support.DATA / "Ace" / "contig1.ace") as handle:
            record = Ace.read(handle)
        wa = list(record.wa)
        self.assertEqual(len(wa), 1)
        record.sort()
        record.sort()
        self.assertEqual(record.wa, wa)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
