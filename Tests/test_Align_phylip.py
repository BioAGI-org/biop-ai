# Copyright 2006-2014 by Peter Cock.  All rights reserved.
# Revisions copyright 2011 Brandon Invergo. All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Bio.Align.phylip module."""

import json
import unittest
from io import StringIO
from tempfile import NamedTemporaryFile

import support

from Bio import Align
from Bio import AlignIO
from Bio.Align import MultipleSeqAlignment
from Bio.Align import substitution_matrices
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

substitution_matrix = substitution_matrices.load("BLOSUM62")

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align.phylip."
    ) from None


PHYLIP_FIXTURES = [
    (
        "one.dat",
        (8, 286),
        [
            "V_Harveyi_",
            "B_subtilis",
            "B_subtilis",
            "YA80_HAEIN",
            "FLIY_ECOLI",
            "E_coli_Gln",
            "Deinococcu",
            "HISJ_E_COL",
        ],
    ),
    ("two.dat", (5, 60), ["Tax1", "Tax2", "Tax3", "Tax4", "Tax5"]),
    ("three.dat", (5, 60), ["Tax1", "Tax2", "Tax3", "Tax4", "Tax5"]),
    ("four.dat", (5, 42), ["Turkey", "Salmo gair", "H. Sapiens", "Chimp", "Gorilla"]),
    ("five.dat", (5, 42), ["Turkey", "Salmo gair", "H. Sapiens", "Chimp", "Gorilla"]),
    ("six.dat", (5, 42), ["Turkey", "Salmo gair", "H. Sapiens", "Chimp", "Gorilla"]),
    ("interlaced.phy", (3, 384), ["CYS1_DICDI", "ALEU_HORVU", "CATH_HUMAN"]),
    ("sequential.phy", (3, 384), ["CYS1_DICDI", "ALEU_HORVU", "CATH_HUMAN"]),
    ("interlaced2.phy", (4, 131), ["IXI_234", "IXI_235", "IXI_236", "IXI_237"]),
    ("sequential2.phy", (4, 131), ["IXI_234", "IXI_235", "IXI_236", "IXI_237"]),
]

EQUIVALENT_PAIRS = [
    ("two.dat", "three.dat"),
    ("five.dat", "six.dat"),
    ("interlaced.phy", "sequential.phy"),
    ("interlaced2.phy", "sequential2.phy"),
]


class TestPhylipReading(unittest.TestCase):
    def check_reading_writing(self, path):
        stream = StringIO()
        with Align.parse(path, "phylip") as alignments:
            n = Align.write(alignments, stream, "phylip")
        self.assertEqual(n, 1)
        with Align.parse(path, "phylip") as alignments:
            alignment = next(alignments)
        stream.seek(0)
        saved_alignments = Align.parse(stream, "phylip")
        saved_alignment = next(saved_alignments)
        with self.assertRaises(StopIteration):
            next(saved_alignments)
        self.assertEqual(summarize(alignment), summarize(saved_alignment))
        self.assertTrue(
            np.array_equal(alignment.coordinates, saved_alignment.coordinates)
        )

    def test_all_fixtures(self):
        directory = support.DATA / "Phylip"
        # The original fixture assertions supply the expanded gapped rows,
        # including the files that use dots to copy letters from the first row.
        expectations = json.loads(
            (directory / "expected_alignment_content.json").read_text()
        )
        canonical = {right: left for left, right in EQUIVALENT_PAIRS}
        for filename, shape, ids in PHYLIP_FIXTURES:
            with self.subTest(filename=filename):
                path = directory / filename
                expected_rows = expectations[canonical.get(filename, filename)]
                with Align.parse(path, "phylip") as alignments:
                    alignment = next(alignments)
                    with self.assertRaises(StopIteration):
                        next(alignments)
                self.assertEqual(alignment.shape, shape)
                self.assertEqual([s.id for s in alignment.sequences], ids)
                arr = np.array(alignment, "U")
                self.assertEqual(arr.shape, shape)
                for row, text in enumerate(expected_rows):
                    with self.subTest(row=row):
                        self.assertEqual(alignment[row], text)
                        self.assertEqual("".join(arr[row]), text)
                        self.assertEqual(
                            alignment.sequences[row].seq, text.replace("-", "")
                        )
                expected_text = f"{shape[0]} {shape[1]}\n" + "".join(
                    f"{name:10}{row}\n"
                    for name, row in zip(ids, expected_rows, strict=True)
                )
                self.assertEqual(format(alignment, "phylip"), expected_text)
                self.check_reading_writing(path)

    def test_equivalent_pairs(self):
        for f1, f2 in EQUIVALENT_PAIRS:
            with self.subTest(pair=(f1, f2)):
                a1 = Align.read(support.DATA / "Phylip" / f1, "phylip")
                a2 = Align.read(support.DATA / "Phylip" / f2, "phylip")
                self.assertEqual(summarize(a1), summarize(a2))
                self.assertTrue(np.array_equal(a1.coordinates, a2.coordinates))

    def test_streams_context_and_details(self):
        path = support.DATA / "Phylip" / "one.dat"
        with open(path) as stream:
            alignments = Align.parse(stream, "phylip")
            self.assertEqual(next(alignments).shape, (8, 286))
            self.assertEqual(next(iter(alignments)).shape, (8, 286))
        with Align.parse(path, "phylip") as alignments:
            aln = next(alignments)
        with self.assertRaises(AttributeError):
            alignments._stream
        with Align.parse(path, "phylip") as alignments:
            pass
        with self.assertRaises(AttributeError):
            alignments._stream
        with NamedTemporaryFile("w+t") as stream:
            stream.write(path.read_text())
            stream.seek(0)
            self.assertEqual(next(Align.parse(stream, "phylip")).shape, (8, 286))
        self.assertEqual(
            repr(aln),
            f"<Alignment object (8 rows x 286 columns) at 0x{id(aln):x}>",
        )
        # Dot-encoded sequences (five.dat / six.dat) expand to match row 0
        aln_dot = Align.read(support.DATA / "Phylip" / "five.dat", "phylip")
        self.assertEqual(aln_dot[0], "AAGCTNGGGCATTTCAGGGTGAGCCCGGGCAATACAGGGTAT")
        self.assertEqual(aln_dot[1], "AAGCCTTGGCAGTGCAGGGTGAGCCGTGGCCGGGCACGGTAT")
        # Pairwise counts with substitution matrix on protein alignment
        aln2 = Align.read(support.DATA / "Phylip" / "interlaced2.phy", "phylip")
        counts = aln2.counts(substitution_matrix)
        self.assertEqual(
            (counts.aligned, counts.identities, counts.gaps, counts.positives),
            (702, 667, 78, 681),
        )


def read_text(filename):
    """Return the text of a file in Tests/Phylip, ending in a newline."""
    text = (support.DATA / "Phylip" / filename).read_text()
    if not text.endswith("\n"):
        text += "\n"
    return text


def summarize(alignment):
    """Return the ids and gapped rows, which is all a PHYLIP file holds."""
    return [(record.id, row) for record, row in zip(alignment.sequences, alignment)]


class ForwardOnly:
    """A text stream that can only be read forwards, like a pipe."""

    def __init__(self, text):
        """Hold the text in a stream that only read and readline reach."""
        self._stream = StringIO(text)

    def read(self, size=-1):
        return self._stream.read(size)

    def readline(self):
        return self._stream.readline()


class TestPhylipMultiple(unittest.TestCase):
    """Files holding several alignments, as PHYLIP's seqboot writes them."""

    def parse(self, text):
        return list(Align.parse(StringIO(text), "phylip"))

    def check_twice(self, filename, shape):
        expected = summarize(Align.read(support.DATA / "Phylip" / filename, "phylip"))
        alignments = self.parse(read_text(filename) * 2)
        self.assertEqual([alignment.shape for alignment in alignments], [shape] * 2)
        self.assertEqual(
            [summarize(alignment) for alignment in alignments], [expected] * 2
        )

    def test_interleaved_twice(self):
        # The second header follows the last block without a blank line.
        self.check_twice("interlaced.phy", (3, 384))

    def test_sequential_twice(self):
        # Each sequence is wrapped over several lines.
        self.check_twice("sequential.phy", (3, 384))

    def test_one_line_per_sequence_twice(self):
        self.check_twice("horses.phy", (10, 40))

    def test_blank_lines_between_alignments(self):
        text = read_text("interlaced.phy") + "\n\n" + read_text("horses.phy")
        alignments = self.parse(text)
        self.assertEqual(
            [alignment.shape for alignment in alignments], [(3, 384), (10, 40)]
        )
        self.assertEqual(
            [summarize(alignment) for alignment in alignments],
            [
                summarize(Align.read(support.DATA / "Phylip" / filename, "phylip"))
                for filename in ("interlaced.phy", "horses.phy")
            ],
        )

    def test_trailing_blank_lines(self):
        # Blank and whitespace-only lines up to the end of the file are skipped.
        for filename in ("interlaced.phy", "sequential.phy", "horses.phy"):
            with self.subTest(filename=filename):
                expected = Align.read(support.DATA / "Phylip" / filename, "phylip")
                text = read_text(filename) + "\n  \n\n"
                alignment = Align.read(StringIO(text), "phylip")
                self.assertEqual(summarize(alignment), summarize(expected))

    def check_alignio(self, msas, fmt, shapes):
        stream = StringIO()
        AlignIO.write(msas, stream, fmt)
        text = stream.getvalue()
        alignments = self.parse(text)
        self.assertEqual([alignment.shape for alignment in alignments], shapes)
        # AlignIO keeps columns that are all gaps; Bio.Align drops them.
        expected = []
        for msa in AlignIO.parse(StringIO(text), fmt):
            columns = zip(*(record.seq for record in msa))
            columns = [column for column in columns if set(column) != {"-"}]
            rows = ["".join(row) for row in zip(*columns)]
            expected.append([(record.id, row) for record, row in zip(msa, rows)])
        self.assertEqual([summarize(alignment) for alignment in alignments], expected)

    def test_alignio_one_line_per_sequence(self):
        horses = AlignIO.read(support.DATA / "Phylip" / "horses.phy", "phylip")
        msas = [horses, horses[:5], horses]
        self.check_alignio(msas, "phylip", [(10, 40), (5, 40), (10, 40)])

    def test_alignio_interleaved_and_sequential(self):
        # AlignIO writes 50 columns per block, and the next header straight
        # after the last block. Two of the three rows of interlaced.phy share
        # an all-gap column.
        interlaced = AlignIO.read(support.DATA / "Phylip" / "interlaced.phy", "phylip")
        msas = [interlaced, interlaced[:2], interlaced]
        shapes = [(3, 384), (2, 383), (3, 384)]
        for fmt in ("phylip", "phylip-sequential"):
            with self.subTest(fmt=fmt):
                self.check_alignio(msas, fmt, shapes)

    def test_align_write(self):
        alignments = [
            Align.read(support.DATA / "Phylip" / filename, "phylip")
            for filename in ("interlaced.phy", "horses.phy")
        ]
        stream = StringIO()
        self.assertEqual(Align.write(alignments, stream, "phylip"), 2)
        stream.seek(0)
        self.assertEqual(
            [summarize(alignment) for alignment in Align.parse(stream, "phylip")],
            [summarize(alignment) for alignment in alignments],
        )

    def test_ways_of_reading(self):
        # One interleaved, one sequential and one single-block alignment.
        filenames = ("interlaced.phy", "sequential.phy", "horses.phy")
        text = "".join(read_text(filename) for filename in filenames)
        expected = [
            summarize(Align.read(support.DATA / "Phylip" / filename, "phylip"))
            for filename in filenames
        ]
        self.assertEqual(
            [summarize(alignment) for alignment in self.parse(text)], expected
        )
        # next() reads forwards only, so it needs no seek.
        alignments = Align.parse(ForwardOnly(text), "phylip")
        self.assertEqual([summarize(next(alignments)) for _ in filenames], expected)
        with self.assertRaises(StopIteration):
            next(alignments)
        with NamedTemporaryFile("w+t") as stream:
            stream.write(text)
            stream.seek(0)
            alignments = Align.parse(stream, "phylip")
            self.assertEqual(summarize(next(alignments)), expected[0])
            self.assertEqual(len(alignments), 3)
            self.assertEqual(summarize(next(alignments)), expected[1])
            self.assertEqual(
                [summarize(alignment) for alignment in alignments[:]], expected
            )
            self.assertEqual(summarize(next(alignments)), expected[2])
            for _ in range(2):
                self.assertEqual(
                    [summarize(alignment) for alignment in alignments], expected
                )
            stream.seek(0)
            with self.assertRaises(ValueError) as cm:
                Align.read(stream, "phylip")
        self.assertEqual(str(cm.exception), "More than one alignment found in file")


class TestPhylipRelaxed(unittest.TestCase):
    """Relaxed PHYLIP, in which each name ends at the first whitespace."""

    path = support.DATA / "ExtendedPhylip" / "primates.phyx"

    def check_alignio(self, text):
        """Check that Bio.Align reads the text as Bio.AlignIO does."""
        alignments = list(Align.parse(StringIO(text), "phylip-relaxed"))
        msas = AlignIO.parse(StringIO(text), "phylip-relaxed")
        self.assertEqual(
            [summarize(alignment) for alignment in alignments],
            [[(record.id, str(record.seq)) for record in msa] for msa in msas],
        )
        return alignments

    def test_primates(self):
        alignment = Align.read(self.path, "phylip-relaxed")
        self.assertEqual(alignment.shape, (12, 898))
        msa = AlignIO.read(self.path, "phylip-relaxed")
        self.assertEqual(
            summarize(alignment), [(record.id, str(record.seq)) for record in msa]
        )
        self.assertEqual(alignment.sequences[10].id, "Macaca_sylvanus")
        self.assertEqual(alignment.sequences[9].id, "Macaca_fascicularis")
        alignment = Align.read(self.path, "PHYLIP-Relaxed")
        self.assertEqual(alignment.shape, (12, 898))

    def test_primates_as_phylip(self):
        # The "phylip" format takes the first 10 characters as the name.
        with self.assertRaises(ValueError) as cm:
            Align.read(self.path, "phylip")
        self.assertEqual(
            str(cm.exception), "Expected all sequences to have length 898; found 904"
        )

    def test_names_end_at_whitespace(self):
        # A tab or several spaces may end a name, and spaces may split the
        # sequence, in one block or several.
        rows = [("long_name_1", "ACGTACGT"), ("n2", "AC-TACGT")]
        for text in (
            "2 8\n  long_name_1\tACGT ACGT\nn2    AC-T  ACGT  \n",
            "2 8\nlong_name_1 ACGT\nn2 AC-T\n\nACGT\nAC GT\n",
        ):
            with self.subTest(text=text):
                alignments = self.check_alignio(text)
                self.assertEqual(len(alignments), 1)
                self.assertEqual(summarize(alignments[0]), rows)

    def test_sequential(self):
        # Bio.AlignIO's phylip-relaxed reads one or more blocks only; Bio.Align
        # finds the layout as it does for "phylip".
        text = "2 8\nlong_name_1 ACGT\nACGT\nn2 AC-T\nAC GT\n"
        alignment = Align.read(StringIO(text), "phylip-relaxed")
        self.assertEqual(
            summarize(alignment), [("long_name_1", "ACGTACGT"), ("n2", "AC-TACGT")]
        )

    def test_several_alignments(self):
        msa = AlignIO.read(self.path, "phylip-relaxed")
        stream = StringIO()
        AlignIO.write([msa, msa[:5], msa], stream, "phylip-relaxed")
        alignments = self.check_alignio(stream.getvalue())
        self.assertEqual(
            [alignment.shape for alignment in alignments],
            [(12, 898), (5, 898), (12, 898)],
        )
        stream = StringIO()
        self.assertEqual(Align.write(alignments, stream, "phylip-relaxed"), 3)
        self.assertEqual(
            [
                summarize(alignment)
                for alignment in self.check_alignio(stream.getvalue())
            ],
            [summarize(alignment) for alignment in alignments],
        )

    def test_write(self):
        alignment = Align.read(self.path, "phylip-relaxed")
        text = format(alignment, "phylip-relaxed")
        lines = text.splitlines()
        self.assertEqual(len(lines), 13)
        self.assertEqual(lines[0], "12 898")
        # Names are padded to one more than the longest, Macaca_fascicularis.
        self.assertEqual(lines[1][:21], "Tarsius_syrichta    A")
        self.assertEqual(lines[10][:21], "Macaca_fascicularis A")
        self.assertEqual(len(lines[1]), 20 + 898)
        # The "phylip" format cuts the names at 10 characters.
        self.assertEqual(
            format(alignment, "phylip").splitlines()[1][:11], "Tarsius_syA"
        )
        stream = StringIO()
        self.assertEqual(Align.write(alignment, stream, "phylip-relaxed"), 1)
        self.assertEqual(stream.getvalue(), text)
        self.assertEqual(self.check_alignio(text)[0].shape, (12, 898))
        self.assertEqual(
            summarize(Align.read(StringIO(text), "phylip-relaxed")),
            summarize(alignment),
        )

    def test_write_sanitizes_names(self):
        # As in the "phylip" format, and in Bio.AlignIO's phylip-relaxed.
        name = " a(b)[c],d:e;f "
        records = [SeqRecord(Seq("ACGT"), id=name), SeqRecord(Seq("ACT"), id="g")]
        alignment = Align.Alignment(records, np.array([[0, 2, 3, 4], [0, 2, 2, 3]]))
        text = format(alignment, "phylip-relaxed")
        self.assertEqual(text, "2 4\nabcd|e|f ACGT\ng        AC-T\n")
        msa = MultipleSeqAlignment(
            [SeqRecord(Seq("ACGT"), id=name), SeqRecord(Seq("AC-T"), id="g")]
        )
        stream = StringIO()
        AlignIO.write(msa, stream, "phylip-relaxed")
        msa = AlignIO.read(StringIO(stream.getvalue()), "phylip-relaxed")
        self.assertEqual([record.id for record in msa], ["abcd|e|f", "g"])

    def test_write_whitespace_in_name(self):
        alignment = Align.read(self.path, "phylip-relaxed")
        msa = AlignIO.read(self.path, "phylip-relaxed")
        for name in ("Homo sapiens", "Homo\tsapiens"):
            with self.subTest(name=name):
                alignment.sequences[2].id = name
                msa[2].id = name
                message = f"Whitespace not allowed in identifier: {name}"
                with self.assertRaises(ValueError) as cm:
                    format(alignment, "phylip-relaxed")
                self.assertEqual(str(cm.exception), message)
                with self.assertRaises(ValueError) as cm:
                    AlignIO.write(msa, StringIO(), "phylip-relaxed")
                self.assertEqual(str(cm.exception), message)
        # The reader splits names at any whitespace that str.split() knows,
        # including non-ASCII whitespace that Bio.AlignIO's writer lets
        # through.
        for name in ("Homo\xa0sapiens", "Homo\u2003sapiens", "Homo\x1fsapiens"):
            with self.subTest(name=name):
                alignment.sequences[2].id = name
                with self.assertRaises(ValueError) as cm:
                    format(alignment, "phylip-relaxed")
                self.assertEqual(
                    str(cm.exception), f"Whitespace not allowed in identifier: {name}"
                )

    def test_write_repeated_names(self):
        # Including names that are equal only once cleaned; RAxML refuses
        # repeated names, and so does Bio.AlignIO's phylip-relaxed.
        for names, message in (
            (["a", "b", "a"], "Repeated name 'a' (originally 'a')"),
            (["a(1)", "a1"], "Repeated name 'a1' (originally 'a1')"),
            (["a1", "a(1)"], "Repeated name 'a1' (originally 'a(1)')"),
        ):
            with self.subTest(names=names):
                records = [SeqRecord(Seq("ACGT"), id=name) for name in names]
                coordinates = np.array([[0, 4]] * len(records))
                alignment = Align.Alignment(records, coordinates)
                with self.assertRaises(ValueError) as cm:
                    format(alignment, "phylip-relaxed")
                self.assertEqual(str(cm.exception), message)
                with self.assertRaises(ValueError) as cm:
                    AlignIO.write(
                        MultipleSeqAlignment(records), StringIO(), "phylip-relaxed"
                    )
                self.assertTrue(str(cm.exception).startswith(message))

    def test_write_dots(self):
        # The reader refuses dots in a sequence, and so does Bio.AlignIO's
        # writer.  A dot in a name is allowed.
        message = "PHYLIP format no longer allows dots in sequence"
        records = [SeqRecord(Seq("AC.T"), id="a.1"), SeqRecord(Seq("ACGT"), id="b")]
        alignment = Align.Alignment(records, np.array([[0, 4], [0, 4]]))
        with self.assertRaises(ValueError) as cm:
            format(alignment, "phylip-relaxed")
        self.assertEqual(str(cm.exception), message)
        with self.assertRaises(ValueError) as cm:
            AlignIO.write(MultipleSeqAlignment(records), StringIO(), "phylip-relaxed")
        self.assertEqual(str(cm.exception), message)
        records[0].seq = Seq("ACTT")
        text = format(alignment, "phylip-relaxed")
        self.assertEqual(text, "2 4\na.1 ACTT\nb   ACGT\n")
        self.assertEqual(
            summarize(Align.read(StringIO(text), "phylip-relaxed")),
            [("a.1", "ACTT"), ("b", "ACGT")],
        )

    def test_write_without_names(self):
        # A line starting with whitespace would not read back.
        coordinates = np.array([[0, 4], [0, 4]])
        for case, sequences in (
            ("no ids", [Seq("ACGT"), Seq("ACGT")]),
            (
                "empty id",
                [SeqRecord(Seq("ACGT"), id="a"), SeqRecord(Seq("ACGT"), id="")],
            ),
            ("only removed characters", [SeqRecord(Seq("ACGT"), id="()")]),
            ("id None", [SeqRecord(Seq("ACGT"), id=None)]),
        ):
            alignment = Align.Alignment(sequences, coordinates[: len(sequences)])
            with self.subTest(case=case):
                with self.assertRaises(ValueError) as cm:
                    format(alignment, "phylip-relaxed")
                self.assertEqual(
                    str(cm.exception), "Relaxed PHYLIP needs a name for every sequence"
                )


class EndOfFileGuard(ForwardOnly):
    """A forward-only stream that fails the test if read on and on at its end."""

    def __init__(self, text):
        """Hold the text, and count the reads made at its end."""
        super().__init__(text)
        self.reads_at_end = 0

    def readline(self):
        line = super().readline()
        if not line:
            self.reads_at_end += 1
            if self.reads_at_end > 100:
                raise AssertionError("readline called 100 times at end of file")
        return line


class TestPhylipEndOfFile(unittest.TestCase):
    """Files ending before the sequences their header announces."""

    def check(self, text, found, expected):
        message = (
            f"End of file after {found} lines, expected at least one line "
            f"for each of {expected} sequences"
        )
        for fmt in ("phylip", "phylip-relaxed"):
            with self.subTest(fmt=fmt):
                with self.assertRaises(ValueError) as cm:
                    list(Align.parse(EndOfFileGuard(text), fmt))
                self.assertEqual(str(cm.exception), message)

    def test_header_only(self):
        # Reading stops at the end of the file, not a billion lines later.
        self.check("1000000000 10\n", 0, 1000000000)

    def test_header_only_of_second_alignment(self):
        self.check(read_text("interlaced.phy") + "1000000000 10\n", 0, 1000000000)

    def test_truncated_first_block(self):
        # In sequential.phy the second line continues the first sequence.
        for filename in ("interlaced.phy", "sequential.phy"):
            with self.subTest(filename=filename):
                lines = read_text(filename).splitlines(keepends=True)
                self.check("".join(lines[:3]), 2, 3)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
