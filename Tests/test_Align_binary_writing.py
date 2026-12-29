# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Input ownership and record counts for the binary alignment writers."""

import sys
import tempfile
import unittest
from io import StringIO
from types import SimpleNamespace

from Bio import Align
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError("Install NumPy to use Bio.Align.") from None


class TestBinaryWriting(unittest.TestCase):
    def setUp(self):
        self.target = SeqRecord(Seq("G" * 40), id="ref.chr1")
        self.query = SeqRecord(Seq("A" * 10), id="alt.chr2")

    def make_alignment(self, start):
        return Align.Alignment(
            [self.target, self.query], np.array([[start, start + 4], [0, 4]])
        )

    def test_explicit_targets(self):
        """A single record or a one-pass iterator can use the targets argument."""
        for fmt in ("bigbed", "bigpsl", "bigmaf"):
            for starts in ([10], [10, 20]):
                with (
                    self.subTest(fmt=fmt, starts=starts),
                    tempfile.TemporaryFile() as out,
                ):
                    if len(starts) == 1:
                        records = self.make_alignment(10)
                    else:
                        records = (self.make_alignment(i) for i in starts)
                    count = Align.write(records, out, fmt, targets=[self.target])
                    self.assertEqual(count, len(starts))
                    out.seek(0)
                    with Align.parse(out, fmt) as reader:
                        self.assertEqual(len(reader), count)
                        self.assertEqual(
                            [(a.target.id, a.coordinates[0, 0]) for a in reader],
                            [("ref.chr1", i) for i in starts],
                        )
                    self.assertFalse(out.closed)
                    self.assertEqual(self.target.id, "ref.chr1")

    def test_maf_gap_only_row(self):
        """A row of gaps still has a position in its source sequence."""
        for fmt in ("maf", "bigmaf"):
            for position in (0, 3, len(self.query)):
                with self.subTest(fmt=fmt, position=position):
                    expected = [[10, 14], [position, position]]
                    if fmt == "maf":
                        stream = StringIO(
                            "##maf version=1\n\na\n"
                            "s ref.chr1 10 4 + 40 GGGG\n"
                            f"s alt.chr2 {10 - position} 0 - 10 ----\n"
                        )
                        copy = Align.read(stream, "maf")
                    else:
                        record = Align.Alignment(
                            [self.target, self.query], np.array(expected)
                        )
                        with tempfile.TemporaryFile() as out:
                            Align.write(record, out, "bigmaf", targets=[self.target])
                            out.seek(0)
                            copy = Align.read(out, "bigmaf")
                    self.assertEqual(copy.coordinates.tolist(), expected)
                    self.assertEqual(copy[1], "----")

    def test_repeat_write(self):
        """The writer must not edit caller-owned records, even when shared."""
        for fmt in ("bigbed", "bigpsl", "bigmaf"):
            with self.subTest(fmt=fmt):
                record = self.make_alignment(10)
                if fmt == "bigpsl":
                    # The BED index needs the opposite orientation to this record.
                    record.query = SeqRecord(
                        Seq("A" * 10),
                        id="protein",
                        annotations={"molecule_type": "protein"},
                    )
                    record.coordinates = np.array([[22, 16, 13, 7], [1, 3, 3, 5]])
                record.annotations = {"match": "original"}
                original = record.coordinates.copy()
                records = Align.Alignments([record])
                records.targets = [self.target]
                outputs = []
                for _ in range(2):
                    with tempfile.TemporaryFile() as out:
                        count = Align.write(records, out, fmt)
                        self.assertEqual(record.target.id, "ref.chr1")
                        self.assertEqual(record.annotations, {"match": "original"})
                        np.testing.assert_array_equal(record.coordinates, original)
                        self.assertEqual(count, 1)
                        out.seek(0)
                        outputs.append(out.read())
                        out.seek(0)
                        result = Align.read(out, fmt)
                        np.testing.assert_array_equal(result.coordinates, original)
                self.assertEqual(outputs[0], outputs[1])

    def test_invalid_reference(self):
        """An unsuccessful write must also leave the source record intact."""
        record = self.make_alignment(10)
        record.coordinates = record.coordinates[:, ::-1]
        with tempfile.TemporaryFile() as out:
            with self.assertRaisesRegex(ValueError, "forward strand"):
                Align.write(record, out, "bigmaf", targets=[self.target])
        self.assertEqual(record.target.id, "ref.chr1")

    def test_empty(self):
        """Empty BED and PSL indexes are valid. MAF needs a reference block."""
        for fmt in ("bigbed", "bigpsl"):
            with self.subTest(fmt=fmt), tempfile.TemporaryFile() as out:
                self.assertEqual(Align.write([], out, fmt, targets=[self.target]), 0)
                out.seek(0)
                self.assertEqual(len(Align.parse(out, fmt)), 0)
        with tempfile.TemporaryFile() as out:
            with self.assertRaisesRegex(ValueError, "reference alignment"):
                Align.write([], out, "bigmaf", targets=[self.target])
            self.assertEqual(out.tell(), 0)

    def test_multiple_chromosomes(self):
        """All bigMaf targets retain their reference name, including after rewind."""
        second = SeqRecord(Seq("C" * 40), id="ref.chr2")
        records = [self.make_alignment(10), self.make_alignment(20)]
        records[1].target = second
        with tempfile.TemporaryFile() as out:
            count = Align.write(
                records, out, "bigmaf", targets=[self.target, second], itemsPerSlot=1
            )
            self.assertEqual(count, 2)
            out.seek(0)
            with Align.parse(out, "bigmaf") as reader:
                self.assertEqual(reader.itemsPerSlot, 1)
                self.assertEqual(
                    [r.target.id for r in reader], ["ref.chr1", "ref.chr2"]
                )
                self.assertEqual(
                    [r.id for r in reader.targets], ["ref.chr1", "ref.chr2"]
                )

    def test_mixed_references(self):
        """A single bigMaf index cannot name two different references."""
        records = [self.make_alignment(10), self.make_alignment(20)]
        records[1].target = SeqRecord(Seq("C" * 40), id="other.chr1")
        with tempfile.TemporaryFile() as out:
            with self.assertRaisesRegex(ValueError, "same reference"):
                Align.write(records, out, "bigmaf", targets=[self.target])
            self.assertEqual(out.tell(), 0)

    def test_forward_only(self):
        """Indexing a stream must retain the data for subsequent passes."""

        class Pipe(StringIO):
            def seekable(self):
                return False

        source = Pipe("ref.chr1\t10\t14\tq1\nref.chr1\t20\t24\tq2\n")
        records = Align.parse(source, "bed")
        with tempfile.TemporaryFile() as out:
            count = Align.write(records, out, "bigbed", targets=[self.target], bedN=4)
            self.assertEqual(count, 2)
            out.seek(0)
            with Align.parse(out, "bigbed") as reader:
                self.assertEqual([a.query.id for a in reader], ["q1", "q2"])
        self.assertFalse(source.closed)

    def test_one_pass_declaration(self):
        """A one-pass iterator keeps its own AutoSQL declaration."""
        from Bio.Align.bigbed import AutoSQLTable

        declaration = AutoSQLTable("custom", "My table", AutoSQLTable.default[:3])

        class Records:
            def __init__(self, alignments):
                self.alignments = iter(alignments)
                self.declaration = declaration

            def __iter__(self):
                return self

            def __next__(self):
                return next(self.alignments)

        records = Records([self.make_alignment(10), self.make_alignment(20)])
        with tempfile.TemporaryFile() as out:
            Align.write(records, out, "bigbed", targets=[self.target], bedN=3)
            out.seek(0)
            with Align.parse(out, "bigbed") as reader:
                self.assertEqual(reader.declaration.name, "custom")

    def test_no_targets(self):
        """The writer needs chromosome sizes to construct the index."""
        for fmt in ("bigbed", "bigpsl", "bigmaf"):
            with self.subTest(fmt=fmt), tempfile.TemporaryFile() as out:
                with self.assertRaisesRegex(ValueError, "Specify targets"):
                    Align.write(self.make_alignment(10), out, fmt)
                with self.assertRaisesRegex(ValueError, "Specify targets"):
                    Align.write(self.make_alignment(10), out, fmt, targets=[])
                self.assertEqual(out.tell(), 0)

    def test_extra_index(self):
        """A requested bigPsl index is written to the file."""
        for extra_index, count in (([], 0), (["name"], 1)):
            with self.subTest(extraIndex=extra_index), tempfile.TemporaryFile() as out:
                Align.write(
                    self.make_alignment(10),
                    out,
                    "bigpsl",
                    targets=[self.target],
                    extraIndex=extra_index,
                )
                # The header gives the extension offset, and the extension
                # starts with its size and the number of extra indexes.
                out.seek(56)
                offset = int.from_bytes(out.read(8), sys.byteorder)
                out.seek(offset + 2)
                self.assertEqual(int.from_bytes(out.read(2), sys.byteorder), count)

    def test_items_per_slot(self):
        """Reject invalid slot sizes before consuming input or writing a header."""
        for fmt in ("bigbed", "bigmaf"):
            for size in (0, -1):
                with self.subTest(fmt=fmt, size=size), tempfile.TemporaryFile() as out:
                    records = iter([self.make_alignment(10)])
                    with self.assertRaisesRegex(ValueError, "itemsPerSlot"):
                        Align.write(
                            records, out, fmt, targets=[self.target], itemsPerSlot=size
                        )
                    self.assertEqual(out.tell(), 0)
                    self.assertEqual(next(records).target.id, self.target.id)

    def test_no_bed_blocks(self):
        """Do not emit empty BED12 block lists that cannot be read back."""
        alignment = Align.Alignment(
            [self.target, self.query], np.array([[10, 14], [0, 0]])
        )
        with tempfile.TemporaryFile() as out:
            with self.assertRaisesRegex(ValueError, "no aligned blocks"):
                Align.write(alignment, out, "bigbed", bedN=12, targets=[self.target])

    def test_nan_score(self):
        """A score that is not a number is written, as it is not out of range."""
        alignment = self.make_alignment(10)
        alignment.score = float("nan")
        with tempfile.TemporaryFile() as out:
            Align.write(alignment, out, "bigbed", targets=[self.target])
            out.seek(0)
            self.assertTrue(np.isnan(Align.read(out, "bigbed").score))

    def test_query_without_id(self):
        """A query id of None is written as '.', as an empty one is."""
        for name in (None, ""):
            self.query.id = name
            with self.subTest(name=name), tempfile.TemporaryFile() as out:
                Align.write(
                    self.make_alignment(10), out, "bigbed", targets=[self.target]
                )
                out.seek(0)
                self.assertEqual(Align.read(out, "bigbed").query.id, ".")

    def test_unused_target_without_length(self):
        """Only the targets that the alignments use need a length."""
        unused = SimpleNamespace(id="unused")
        with tempfile.TemporaryFile() as out:
            count = Align.write(
                self.make_alignment(10), out, "bigbed", targets=[unused, self.target]
            )
            self.assertEqual(count, 1)

    def test_multilevel_index(self):
        """Every record is found when the index needs several uneven levels."""
        starts = [0, 6, 12, 18, 24]
        for compress in (True, False):
            with self.subTest(compress=compress), tempfile.TemporaryFile() as out:
                Align.write(
                    (self.make_alignment(i) for i in starts),
                    out,
                    "bigbed",
                    targets=[self.target],
                    blockSize=2,
                    itemsPerSlot=1,
                    compress=compress,
                )
                out.seek(0)
                with Align.parse(out, "bigbed") as reader:
                    self.assertEqual([a.coordinates[0, 0] for a in reader], starts)
                    # The interval crosses the boundary between the two subtrees.
                    hits = reader.search(self.target.id, 21, 25)
                    self.assertEqual([a.coordinates[0, 0] for a in hits], [18, 24])
                    for start in starts:
                        hits = reader.search(self.target.id, start, start + 1)
                        self.assertEqual([a.coordinates[0, 0] for a in hits], [start])

    def test_block_size(self):
        """bigMaf passes blockSize on; one would never finish the index."""
        for fmt in ("bigbed", "bigmaf"):
            with self.subTest(fmt=fmt), tempfile.TemporaryFile() as out:
                with self.assertRaisesRegex(ValueError, "blockSize"):
                    Align.write(
                        self.make_alignment(10),
                        out,
                        fmt,
                        targets=[self.target],
                        blockSize=1,
                    )
        with tempfile.TemporaryFile() as out:
            Align.write(
                self.make_alignment(10),
                out,
                "bigmaf",
                targets=[self.target],
                blockSize=7,
            )
            # The header gives the R tree offset; its block size follows
            # the tree's signature.
            out.seek(24)
            offset = int.from_bytes(out.read(8), sys.byteorder)
            out.seek(offset + 4)
            self.assertEqual(int.from_bytes(out.read(4), sys.byteorder), 7)

    def test_no_targets_keeps_iterator(self):
        """A missing targets error comes before reading a one-pass iterator."""
        for fmt in ("bigbed", "bigpsl", "bigmaf"):
            with self.subTest(fmt=fmt), tempfile.TemporaryFile() as out:
                records = iter([self.make_alignment(10)])
                with self.assertRaisesRegex(ValueError, "Specify targets"):
                    Align.write(records, out, fmt)
                self.assertIsNotNone(next(records, None))

    def test_unknown_extra_index(self):
        """Do not silently discard a requested bigPsl index."""
        with tempfile.TemporaryFile() as out:
            with self.assertRaisesRegex(ValueError, "extraIndex"):
                Align.write(
                    self.make_alignment(10),
                    out,
                    "bigpsl",
                    targets=[self.target],
                    extraIndex=["missing"],
                )
