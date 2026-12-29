# Copyright 2022 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Align.bigmaf module."""

import random
import struct
import unittest
import zlib
from io import BytesIO
from unittest import mock

import align_tests_common
import support

from Bio import Align
from Bio.Align import bigmaf

try:
    import tracemalloc
except ImportError:
    # PyPy has no _tracemalloc.
    tracemalloc = None


class TestAlign_declaration(unittest.TestCase):
    def test_declaration(self):
        with open(support.DATA / "MAF" / "bigMaf.as") as stream:
            declaration = stream.read()
        self.assertEqual(str(Align.bigmaf.declaration), declaration)


class _BigMafParityTestBase(unittest.TestCase):
    """Base test verifying bigMaf reading and writing against its reference MAF file."""

    maf_name = None
    bb_name = None
    expected_reference = None
    expected_targets = None
    expected_count = None

    def check_alignments(self, alignments):
        self.assertEqual(alignments.declaration, Align.bigmaf.declaration)
        self.assertEqual(alignments.reference, self.expected_reference)
        self.assertEqual(
            tuple((t.id, len(t)) for t in alignments.targets),
            self.expected_targets,
        )
        self.assertEqual(len(alignments), self.expected_count)
        with Align.parse(support.DATA / "MAF" / self.maf_name, "maf") as ref_stream:
            ref_records = list(ref_stream)
        bb_records = list(alignments)
        self.assertEqual(len(bb_records), len(ref_records))
        for idx, (bb_aln, ref_aln) in enumerate(zip(bb_records, ref_records)):
            align_tests_common.assert_maf_alignment_equal(
                self, bb_aln, ref_aln, msg=f"{self.bb_name}[{idx}]"
            )

    def test_reading(self):
        path = support.DATA / "MAF" / self.bb_name
        align_tests_common.assert_parse_lifecycle(
            self, path, "bigmaf", self.check_alignments
        )

    def test_writing(self):
        path = support.DATA / "MAF" / self.bb_name
        align_tests_common.check_binary_roundtrip(path, "bigmaf", self.check_alignments)


class TestAlign_ucsc_test(_BigMafParityTestBase):
    # BigMaf file ucsc_test.bb was created using the commands
    # tail -n +2 ucsc_test.maf | mafToBigMaf hg16 stdin stdout | sort -k1,1 -k2,2n > ucsc_test.txt
    # bedToBigBed -type=bed3+1 -as=bigMaf.as -tab ucsc_test.txt hg16.chrom.sizes ucsc_test.bb
    maf_name = "ucsc_test.maf"
    bb_name = "ucsc_test.bb"
    expected_reference = "hg16"
    expected_targets = (("hg16.chr7", 158545518),)
    expected_count = 3


class TestAlign_bundle_without_target(_BigMafParityTestBase):
    maf_name = "bundle_without_target.maf"
    bb_name = "bundle_without_target.bb"
    expected_reference = "mm8"
    expected_targets = (("mm8.chr10", 129959148),)
    expected_count = 1


class TestAlign_ucsc_mm9_chr10(_BigMafParityTestBase):
    maf_name = "ucsc_mm9_chr10.maf"
    bb_name = "ucsc_mm9_chr10.bb"
    expected_reference = "mm9"
    expected_targets = (("mm9.chr10", 129993255),)
    expected_count = 48


# Do not collect the abstract base class as a test case.
del _BigMafParityTestBase


class TestAlign_searching(unittest.TestCase):
    def test_search_chromosome(self):
        path = support.DATA / "MAF" / "ucsc_test.bb"
        with Align.parse(path, "bigmaf") as alignments:
            selected = list(alignments.search("hg16.chr7"))
            self.assertEqual(
                [
                    (int(a.coordinates[0, 0]), int(a.coordinates[0, -1]), a.score)
                    for a in selected
                ],
                [
                    (27578828, 27578866, 23262.0),
                    (27699739, 27699745, 5062.0),
                    (27707221, 27707234, 6636.0),
                ],
            )
            self.assertEqual(len(selected[0].sequences), 5)
            self.assertEqual(len(selected[2].sequences), 4)

    def test_search_region(self):
        path = support.DATA / "MAF" / "ucsc_mm9_chr10.bb"
        with Align.parse(path, "bigmaf") as alignments:
            self.assertEqual(len(alignments), 48)
            selected = list(alignments.search("mm9.chr10", 3014000, 3015000))
            self.assertEqual(
                [
                    (
                        int(a.coordinates[0, 0]),
                        int(a.coordinates[0, -1]),
                        a.score,
                        len(a.sequences),
                    )
                    for a in selected
                ],
                [
                    (3013603, 3014644, 0.0, 1),
                    (3014644, 3014689, 19159.0, 5),
                    (3014689, 3014742, 40840.0, 6),
                    (3014742, 3014778, 411.0, 4),
                    (3014778, 3014795, 0.0, 1),
                    (3014795, 3014842, -12243.0, 9),
                    (3014842, 3015028, 320596.0, 10),
                ],
            )

    def test_search_position(self):
        path = support.DATA / "MAF" / "ucsc_mm9_chr10.bb"
        with Align.parse(path, "bigmaf") as alignments:
            self.assertEqual(len(alignments), 48)
            selected = list(alignments.search("mm9.chr10", 3015000))
            self.assertEqual(len(selected), 1)
            alignment = selected[0]
            self.assertEqual(int(alignment.coordinates[0, 0]), 3014842)
            self.assertEqual(int(alignment.coordinates[0, -1]), 3015028)
            self.assertAlmostEqual(alignment.score, 320596.0)
            self.assertEqual(len(alignment.sequences), 10)


class EndOfFileGuard(BytesIO):
    """A binary stream that fails the test if read on and on at its end."""

    def __init__(self, data):
        """Hold the data, and count the reads made at its end."""
        super().__init__(data)
        self.reads_at_end = 0

    def read(self, size=-1):
        data = super().read(size)
        if size != 0 and not data:
            self.reads_at_end += 1
            if self.reads_at_end > 100:
                raise AssertionError("read called 100 times at end of file")
        return data


class ReadCounter(BytesIO):
    """A binary stream that counts the bytes read from it."""

    def __init__(self, data):
        """Hold the data, and count the bytes read."""
        super().__init__(data)
        self.bytes_read = 0

    def read(self, size=-1):
        data = super().read(size)
        self.bytes_read += len(data)
        return data


class CountingDecompressor:
    """A zlib decompressor that counts the bytes it returns."""

    decompressobj = staticmethod(zlib.decompressobj)
    bytes_out = 0  # by all instances

    def __init__(self, *args, **kwargs):
        """Make a zlib decompressor to pass calls on to."""
        self.decompressor = self.decompressobj(*args, **kwargs)

    def decompress(self, data, max_length=0):
        data = self.decompressor.decompress(data, max_length)
        CountingDecompressor.bytes_out += len(data)
        return data

    def __getattr__(self, name):
        return getattr(self.decompressor, name)


class TestAlign_malformed_first_block(unittest.TestCase):
    """First data blocks that do not name the reference sequence.

    Opening a bigMaf file reads the name of the reference sequence, hg16 in
    ucsc_test.bb, from the first 's' line of the first data block.
    """

    no_s_line = (
        "The first data block, at offset {}, has no 's' line naming the "
        "reference sequence"
    )

    def make_stream(self, block, compressed, size=None):
        """Return ucsc_test.bb with its data block replaced, and the block offset.

        The new block is appended to the file, and the one leaf of the R tree
        index points to it instead. If compressed is False, uncompressBufSize
        in the file header is set to 0, which marks the file as uncompressed.
        If size is given, the leaf gives it in place of the size of the block.
        """
        with open(support.DATA / "MAF" / "ucsc_test.bb", "rb") as stream:
            data = bytearray(stream.read())
        if not compressed:
            # uncompressBufSize is at byte 52 of the file header.
            struct.pack_into("<I", data, 52, 0)
        # The offset of the R tree index is at byte 24 of the file header.
        (index_offset,) = struct.unpack_from("<Q", data, 24)
        # The R tree index header is 48 bytes; its root node follows it. In
        # ucsc_test.bb the root is a leaf holding one data block, and the
        # offset and size of the block are the last 16 of its 4 + 32 bytes.
        offset = len(data)
        if size is None:
            size = len(block)
        struct.pack_into("<QQ", data, index_offset + 48 + 20, offset, size)
        data += block
        return EndOfFileGuard(bytes(data)), offset

    def make_block(self, mafBlock, compressed):
        """Return a data block holding one item with the given MAF block."""
        # Each item is the chromosome number, start and end, then the MAF
        # block, with semicolons in place of newlines, ended by a NUL byte.
        block = struct.pack("<III", 0, 27578828, 27578831) + mafBlock + b"\0"
        if compressed:
            block = zlib.compress(block)
        return block

    def check(self, mafBlock):
        for compressed in (True, False):
            with self.subTest(compressed=compressed):
                block = self.make_block(mafBlock, compressed)
                stream, offset = self.make_stream(block, compressed)
                with self.assertRaises(ValueError) as cm:
                    Align.parse(stream, "bigmaf")
                self.assertEqual(str(cm.exception), self.no_s_line.format(offset))

    def test_reference(self):
        # The 's' line may come after the first 256 bytes of the block.
        s_line = b";s mm10.chr7 27578828 3 + 158545518 AAA"
        for a_line in (b"a score=0", b"a score=0" + b" pass=1" * 50):
            for compressed in (True, False):
                with self.subTest(a_line=a_line, compressed=compressed):
                    block = self.make_block(a_line + s_line, compressed)
                    stream, _ = self.make_stream(block, compressed)
                    with Align.parse(stream, "bigmaf") as alignments:
                        self.assertEqual(alignments.reference, "mm10")
                        self.assertEqual(alignments.targets[0].id, "mm10.chr7")

    def test_large_block(self):
        # Only the first item of the block is read to find the 's' line, not
        # the rest of the block. This used to read, and decompress, all of
        # it. The second item is 2 MB of random bytes, which zlib cannot
        # compress; uncompressBufSize at byte 52 of the header must fit it.
        first = self.make_block(b"a score=0;s mm10.chr7 27578828 3 + 1 AAA", False)
        second = struct.pack("<III", 0, 27578831, 27578834)
        second += random.Random(0).randbytes(2_000_000).replace(b"\0", b"x")
        block = first + second + b"\0"
        for compressed in (True, False):
            with self.subTest(compressed=compressed):
                data = block
                if compressed:
                    data = zlib.compress(block)
                stream, _ = self.make_stream(data, compressed)
                data = bytearray(stream.getvalue())
                if compressed:
                    struct.pack_into("<I", data, 52, len(block))
                stream = ReadCounter(bytes(data))
                with Align.parse(stream, "bigmaf") as alignments:
                    self.assertEqual(alignments.reference, "mm10")
                    self.assertLess(stream.bytes_read, 200_000)

    def test_large_compressible_block(self):
        # The second item is 10 MB of one letter, which zlib compresses to
        # 10 kB, so reading 64 kB of the file at a time used to decompress
        # all of it anyway. Each step now decompresses at most 64 kB.
        first = self.make_block(b"a score=0;s mm10.chr7 27578828 3 + 1 AAA", False)
        second = struct.pack("<III", 0, 27578831, 27578834) + b"x" * 10_000_000
        block = first + second + b"\0"
        stream, _ = self.make_stream(zlib.compress(block), True)
        data = bytearray(stream.getvalue())
        # uncompressBufSize, at byte 52 of the header, must fit the block.
        struct.pack_into("<I", data, 52, len(block))
        stream = BytesIO(bytes(data))
        CountingDecompressor.bytes_out = 0
        with (
            mock.patch.object(zlib, "decompressobj", CountingDecompressor),
            Align.parse(stream, "bigmaf") as alignments,
        ):
            self.assertEqual(alignments.reference, "mm10")
        self.assertGreater(CountingDecompressor.bytes_out, 0)
        self.assertLess(CountingDecompressor.bytes_out, 200_000)

    def test_block_past_end_of_file(self):
        # The leaf gives the block one byte more than the file holds, though
        # the first item is complete. Opening used to read that item and
        # succeed, while iterating rejects the block.
        mafBlock = b"a score=0;s mm10.chr7 27578828 3 + 1 AAA"
        for compressed in (True, False):
            with self.subTest(compressed=compressed):
                block = self.make_block(mafBlock, compressed)
                size = len(block) + 1
                stream, offset = self.make_stream(block, compressed, size)
                with self.assertRaises(ValueError) as cm:
                    Align.parse(stream, "bigmaf")
                self.assertEqual(
                    str(cm.exception),
                    f"The data block at offset {offset}, of {size} bytes, "
                    f"extends past the end of the file ({offset + size - 1} bytes)",
                )

    def test_no_s_line(self):
        # These used to read on and on at the end of the file.
        self.check(b"a score=0")

    def test_s_line_without_coordinates(self):
        self.check(b"a score=0;s hg16.chr7")

    def test_s_line_by_token(self):
        # Only a line whose first word is "s" is an 's' line. This one used
        # to give the reference sequence "mm10".
        self.check(b"a score=0;sx mm10.chr7 27578828 3 + 158545518 AAA")

    def test_s_line_cut_short(self):
        # All 7 fields of the 's' line must be on that line. These used to
        # take the missing fields from the next line, or the next item.
        self.check(b"a score=0;s hg16.chr7 27578828;i hg16.chr7 C 0 C 0")
        next_item = struct.pack("<III", 0, 27578831, 27578834)
        s_line = b"s mm10.chr7 27578831 3 + 158545518 AAA"
        self.check(b"a score=0;s mm10.chr7\0" + next_item + b"a score=0;" + s_line)

    def test_many_lines_without_s_line(self):
        # The lines are walked in place: splitting the item into a list of
        # lines, and each line into words, used many times its size. The
        # memory is measured only where tracemalloc exists, not on PyPy.
        # Uncompressed, as the file header limits a compressed block to far
        # less than this.
        mafBlock = b"a score=0" + b";i x" * 200_000
        block = self.make_block(mafBlock, compressed=False)
        stream, offset = self.make_stream(block, compressed=False)

        def parse():
            with self.assertRaises(ValueError) as cm:
                Align.parse(stream, "bigmaf")
            return str(cm.exception)

        if tracemalloc is None:
            message = parse()
        else:
            tracemalloc.start()
            try:
                message = parse()
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 4 * len(mafBlock))
        self.assertEqual(message, self.no_s_line.format(offset))

    def test_no_end_of_item(self):
        # The item has no NUL byte to end it, so the whole block is read in
        # search of one. It is read once and held once: rereading it to
        # raise the error, while holding the part read so far, would double
        # the memory used. The memory is measured only where tracemalloc
        # exists, not on PyPy.
        block = struct.pack("<III", 0, 27578828, 27578831)
        block += b"a score=0;" + b"x" * 4_000_000
        stream, offset = self.make_stream(block, compressed=False)

        def parse():
            with self.assertRaises(ValueError) as cm:
                Align.parse(stream, "bigmaf")
            return str(cm.exception)

        if tracemalloc is None:
            message = parse()
        else:
            tracemalloc.start()
            try:
                message = parse()
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 1.5 * len(block))
        self.assertEqual(message, self.no_s_line.format(offset))

    def test_data_after_compressed_item(self):
        # The compressed data end without the NUL byte that ends the item,
        # and are followed by 2 MB of other bytes in the block. Reading stops
        # at the end of the compressed data, as reading the whole block does.
        # It used to read on to the end of the block, and then read the whole
        # block again.
        block = zlib.compress(self.make_block(b"a score=0", False)[:-1])
        block += bytes(2_000_000)
        stream, offset = self.make_stream(block, True)
        stream = ReadCounter(stream.getvalue())
        with self.assertRaises(ValueError) as cm:
            Align.parse(stream, "bigmaf")
        self.assertEqual(str(cm.exception), self.no_s_line.format(offset))
        self.assertLess(stream.bytes_read, 200_000)

    def test_empty_block(self):
        # The block ends the file, so reading it starts at the end of the file.
        stream, offset = self.make_stream(b"", compressed=False)
        with self.assertRaises(ValueError) as cm:
            Align.parse(stream, "bigmaf")
        self.assertEqual(str(cm.exception), self.no_s_line.format(offset))
        stream, offset = self.make_stream(b"", compressed=True)
        with self.assertRaises(ValueError) as cm:
            Align.parse(stream, "bigmaf")
        self.assertEqual(
            str(cm.exception),
            f"The compressed data block at offset {offset} is incomplete",
        )

    def test_no_data_blocks(self):
        # The root of the R tree index is a leaf with no items, so there is
        # no first data block. This used to raise IndexError.
        with open(support.DATA / "MAF" / "ucsc_test.bb", "rb") as stream:
            data = bytearray(stream.read())
        # The offset of the R tree index is at byte 24 of the file header.
        # Set the item count in the index header (byte 8), and the count of
        # the root leaf (byte 2 of the node after the 48-byte header), to 0,
        # and so the item count of the file, which starts the data section
        # (its offset is at byte 16 of the file header).
        (index_offset,) = struct.unpack_from("<Q", data, 24)
        struct.pack_into("<Q", data, index_offset + 8, 0)
        struct.pack_into("<H", data, index_offset + 48 + 2, 0)
        (data_offset,) = struct.unpack_from("<Q", data, 16)
        struct.pack_into("<Q", data, data_offset, 0)
        with self.assertRaises(ValueError) as cm:
            Align.parse(EndOfFileGuard(bytes(data)), "bigmaf")
        self.assertEqual(str(cm.exception), "The R tree index has no data blocks")

    def test_bigbed_file(self):
        # A bigBed file that is not a bigMaf file. Its one data block, at
        # offset 685, holds two bed3 items, with no fields after chromEnd.
        with open(support.DATA / "Blat" / "bed3.bb", "rb") as stream:
            stream = EndOfFileGuard(stream.read())
        with self.assertRaises(ValueError) as cm:
            Align.parse(stream, "bigmaf")
        self.assertEqual(str(cm.exception), self.no_s_line.format(685))


class TestAlign_item(unittest.TestCase):
    """Unusual MAF text in a bigMaf item that can be read."""

    def parse(self, mafBlock):
        data = mafBlock.encode() + b"\0"
        create_alignment = bigmaf.AlignmentIterator._create_alignment
        return create_alignment(None, 0, 0, 3, data, 0, len(data))

    def test_second_a_line(self):
        """An 'a' line without a score keeps the score of an earlier one."""
        alignment = self.parse("a score=5;a pass=2;s hg19.chr1 0 3 + 10 AAA;")
        self.assertEqual(alignment.score, 5)
        self.assertEqual(alignment.annotations, {"pass": 2})

    def test_nonbreaking_space(self):
        """Only ASCII white space separates the fields of a line."""
        name = "hg19.chr\xa01"
        alignment = self.parse(
            f"a;s {name} 0 3 + 10 AAA;q {name} \xa099;i {name} N 0 C 0;"
            f"e {name} 0 3 + 10 I;"
        )
        annotations = alignment.sequences[0].annotations
        self.assertEqual(annotations["quality"], "\xa099")
        self.assertEqual(annotations["leftStatus"], "N")
        self.assertEqual(alignment.annotations["empty"][0][0].id, name)

    def test_nonbreaking_space_after_number(self):
        """A nonbreaking space after a number is ignored, as in a MAF file."""
        alignment = self.parse("a score=5\xa0;s hg19.chr1 0 3 + 10 AAA;")
        self.assertEqual(alignment.score, 5)


class TestAlign_malformed_item(unittest.TestCase):
    """Malformed MAF text in a bigMaf item gives a ValueError naming the line."""

    def check(self, mafBlock, message):
        # The MAF text of an item, with semicolons in place of newlines,
        # ended by a NUL byte, as it is in a data block of a bigMaf file.
        data = mafBlock + b"\0"
        create_alignment = bigmaf.AlignmentIterator._create_alignment
        with self.assertRaises(ValueError) as cm:
            create_alignment(None, 0, 0, 3, data, 0, len(data))
        self.assertEqual(str(cm.exception), message)

    def test_unexpected_line(self):
        # The first of these used to raise UnboundLocalError; the second
        # quoted the 'a' line before the bad one, as a bytes repr.
        message = "Error parsing alignment - unexpected line:\nx bad line"
        self.check(b"x bad line", message)
        self.check(b"a score=1;x bad line", message)

    def test_malformed_s_line(self):
        # These used to raise AttributeError: a bad strand, a truncated
        # line, and another line that starts with 's'.
        for line in ("s hg19.chr1 0 3 . 10 AAA", "s hg19.chr1 0", "sx foo"):
            with self.subTest(line=line):
                self.check(
                    b"a score=1;" + line.encode() + b";",
                    f"Error parsing alignment - malformed 's' line:\n{line}",
                )

    def test_i_q_line_not_after_s_line(self):
        # An 'i' or 'q' line annotates the 's' line before it. Without one,
        # these used to raise UnboundLocalError, and after an 'e' line for
        # the same sequence they annotated the record of the 'e' line. An
        # 'e' line also ends the 's' line before it, so an 'i' or 'q' line
        # after the 'e' line must not annotate that 's' line either.
        s_line = b";s hg19.chr1 0 3 + 10 AAA;"
        e_line = b"e hg19.chr1 0 3 + 10 I;"
        for before in (b"", e_line, s_line[1:] + e_line):
            for line in ("i hg19.chr1 N 0 C 0", "q hg19.chr1 999"):
                with self.subTest(before=before, line=line):
                    self.check(
                        before + line.encode() + s_line,
                        f"Found '{line[0]}' line that does not follow an 's' "
                        f"line:\n{line}",
                    )

    def test_bad_line_at_end(self):
        # A bad 'i', 'q' or 'e' line as the last line of the item, with no
        # semicolon after it, used to be quoted with the NUL byte that ends
        # the item.
        s_line = b"s hg19.chr1 0 3 + 10 AAA;"
        no_s_line = "line that does not follow an 's' line"
        for before, line, message in (
            (s_line, "i hg19.chr1 N 0 C", "Expected 6 fields in 'i' line, found 5"),
            (s_line, "q hg19.chr1", "Expected 3 fields in 'q' line, found 2"),
            (s_line, "e hg18.chr1 0 3 + 10", "Expected 7 fields in 'e' line, found 6"),
            (s_line, "ehg18.chr1 0 3 + 10 I", "Expected 7 fields in 'e' line, found 6"),
            (b"", "i hg19.chr1 N 0 C 0", f"Found 'i' {no_s_line}"),
            (b"", "q hg19.chr1 999", f"Found 'q' {no_s_line}"),
        ):
            with self.subTest(line=line):
                self.check(before + line.encode(), f"{message}:\n{line}")

    def test_no_semicolon_after_last_line(self):
        # Each line of an item, the last one included, is followed by a
        # semicolon. A well-formed last line without one used to give an
        # empty "unexpected line" message, or, for an 'a' line, a float()
        # error on the NUL byte that ends the item.
        s_line = b"s hg19.chr1 0 3 + 10 AAA"
        for before, line in (
            (b"a score=1;", s_line),
            (b"a score=1;" + s_line + b";", b"i hg19.chr1 N 0 C 0"),
            (b"a score=1;" + s_line + b";", b"q hg19.chr1 999"),
            (b"a score=1;" + s_line + b";", b"e hg18.chr1 0 3 + 10 I"),
            (b"", b"a score=1"),
            (b"a score=1;" + s_line + b";", b"# comment"),
        ):
            with self.subTest(line=line):
                self.check(
                    before + line,
                    "bigMaf item at 0-3: last line is not followed by ';'",
                )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
