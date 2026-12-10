# Copyright 2010-2016, 2024 by Peter Cock.
# All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Test code for working with BGZF files (used in BAM files).

See also the doctests in bgzf.py which are called via run_tests.py
"""

import array
import gzip
import io
import os
import platform
import random
import struct
import tempfile
import unittest
import zlib
from random import shuffle
from unittest import mock

import support

from Bio import bgzf
from Bio import SeqIO


def bgzf_block(data):
    """Return data as one BGZF block with a valid CRC and size, however long."""
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    deflated = c.compress(data) + c.flush()
    return (
        bgzf._bgzf_header
        + struct.pack("<H", len(deflated) + 25)
        + deflated
        + struct.pack("<II", zlib.crc32(data), len(data))
    )


class BgzfTests(unittest.TestCase):
    def setUp(self):
        fd, self.temp_file = tempfile.mkstemp()
        os.close(fd)

    def tearDown(self):
        if os.path.isfile(self.temp_file):
            os.remove(self.temp_file)

    def rewrite(self, compressed_input_file, output_file):
        with gzip.open(compressed_input_file, "rb") as h:
            data = h.read()

        with bgzf.BgzfWriter(output_file, "wb") as h:
            h.write(data)
            self.assertFalse(h.seekable())
            self.assertFalse(h.isatty())
            self.assertEqual(h.fileno(), h._handle.fileno())
        # Context manager should call close(),
        # Gives empty BGZF block as BAM EOF marker

        with gzip.open(output_file) as h:
            new_data = h.read()

        # Check the decompressed files agree
        self.assertTrue(new_data, "Empty BGZF file?")
        self.assertEqual(len(data), len(new_data))
        self.assertEqual(data, new_data)

    def check_blocks(self, old_file, new_file):
        """Verify newly created BGZF file has the expected blocks.

        The writer puts 0xff00 bytes of data in each block, as htslib does,
        so the blocks need not match the original file (some were written
        with 65536 bytes per block). We confirm the same amount of data, in
        full blocks bar the last, then the empty EOF block.

        From (start, raw_len, data_start, data_len) for each block we only
        check the data values, as the compressed representation can vary
        with the compression level or the zlib implementation (e.g. zlib-ng).
        """
        with open(old_file, "rb") as h:
            size = sum(
                data_len
                for (start, raw_len, data_start, data_len) in bgzf.BgzfBlocks(h)
            )

        with open(new_file, "rb") as h:
            new = [
                (data_start, data_len)
                for (start, raw_len, data_start, data_len) in bgzf.BgzfBlocks(h)
            ]

        expected = [
            (data_start, min(0xFF00, size - data_start))
            for data_start in range(0, size, 0xFF00)
        ]
        expected.append((size, 0))
        self.assertEqual(new, expected)

    def check_text(self, old_file, new_file):
        """Check text mode using explicit open/close."""
        with open(old_file) as h:  # text mode!
            old_line = h.readline()
            old = old_line + h.read()

        h = bgzf.BgzfReader(new_file, "r")  # Text mode!
        new_line = h.readline()
        new = new_line + h.read(len(old))
        h.close()

        self.assertEqual(old_line, new_line)
        self.assertEqual(len(old), len(new))
        self.assertEqual(old, new)

    def check_text_with(self, old_file, new_file):
        """Check text mode using context manager (with statement)."""
        with open(old_file) as h:  # text mode!
            old_line = h.readline()
            old = old_line + h.read()

        with bgzf.BgzfReader(new_file, "r") as h:  # Text mode!
            new_line = h.readline()
            new = new_line + h.read(len(old))

        self.assertEqual(old_line, new_line)
        self.assertEqual(len(old), len(new))
        self.assertEqual(old, new)

    def check_by_line(self, old_file, new_file, old_gzip=False):
        if old_gzip:
            with gzip.open(old_file) as handle:
                old = handle.read()
        else:
            with open(old_file, "rb") as handle:
                old = handle.read()
        for mode in ["rb", "r"]:
            if "b" in mode:
                assert isinstance(old, bytes)
            else:
                # BGZF text mode is hard coded as latin1
                # and does not do universal new line mode
                old = old.decode("latin1")

            for cache in [1, 10]:
                with bgzf.BgzfReader(new_file, mode, max_cache=cache) as h:
                    if "b" in mode:
                        new = b"".join(line for line in h)
                    else:
                        new = "".join(line for line in h)

                self.assertEqual(len(old), len(new))
                self.assertEqual(
                    old[:10], new[:10], f"{old[:10]!r} vs {new[:10]!r}, mode {mode!r}"
                )
                self.assertEqual(old, new)

    def check_by_char(self, old_file, new_file, old_gzip=False):
        if old_gzip:
            with gzip.open(old_file) as handle:
                old = handle.read()
        else:
            with open(old_file, "rb") as handle:
                old = handle.read()
        for mode in ["rb", "r"]:
            if "b" in mode:
                assert isinstance(old, bytes)
            else:
                # BGZF text mode is hard coded as latin1
                # and does not do universal new line mode
                old = old.decode("latin1")

            for cache in [1, 10]:
                h = bgzf.BgzfReader(new_file, mode, max_cache=cache)
                temp = []
                while True:
                    char = h.read(1)
                    if not char:
                        break
                    temp.append(char)
                if "b" in mode:
                    new = b"".join(temp)
                else:
                    new = "".join(temp)
                del temp
                h.close()

                self.assertEqual(len(old), len(new))
                # If bytes vs unicode mismatch, give a short error message:
                self.assertEqual(
                    old[:10], new[:10], f"{old[:10]!r} vs {new[:10]!r}, mode {mode!r}"
                )
                self.assertEqual(old, new)

    def check_random(self, filename):
        """Check BGZF random access by reading blocks in forward & reverse order."""
        with gzip.open(filename, "rb") as h:
            old = h.read()

        with open(filename, "rb") as h:
            blocks = list(bgzf.BgzfBlocks(h))

        # Forward, using explicit open/close
        new = b""
        h = bgzf.BgzfReader(filename, "rb")
        self.assertTrue(h.seekable())
        self.assertFalse(h.isatty())
        self.assertEqual(h.fileno(), h._handle.fileno())
        for start, raw_len, data_start, data_len in blocks:
            h.seek(bgzf.make_virtual_offset(start, 0))
            data = h.read(data_len)
            self.assertEqual(len(data), data_len)
            # self.assertEqual(start + raw_len, h._handle.tell())
            self.assertEqual(len(new), data_start)
            new += data
        h.close()
        self.assertEqual(len(old), len(new))
        self.assertEqual(old, new)

        # Reverse, using with statement
        new = b""
        with bgzf.BgzfReader(filename, "rb") as h:
            for start, raw_len, data_start, data_len in blocks[::-1]:
                h.seek(bgzf.make_virtual_offset(start, 0))
                data = h.read(data_len)
                self.assertEqual(len(data), data_len)
                # self.assertEqual(start + raw_len, h._handle.tell())
                new = data + new
        self.assertEqual(len(old), len(new))
        self.assertEqual(old, new)

        # Jump back - non-sequential seeking
        if len(blocks) >= 3:
            h = bgzf.BgzfReader(filename, "rb", max_cache=1)
            # Seek to a late block in the file,
            # half way into the third last block
            start, raw_len, data_start, data_len = blocks[-3]
            voffset = bgzf.make_virtual_offset(start, data_len // 2)
            h.seek(voffset)
            self.assertEqual(voffset, h.tell())
            data = h.read(1000)
            self.assertIn(data, old)
            self.assertEqual(old.find(data), data_start + data_len // 2)
            # Now seek to an early block in the file,
            # half way into the second block
            start, raw_len, data_start, data_len = blocks[1]
            h.seek(bgzf.make_virtual_offset(start, data_len // 2))
            voffset = bgzf.make_virtual_offset(start, data_len // 2)
            h.seek(voffset)
            self.assertEqual(voffset, h.tell())
            # Now read all rest of this block and start of next block
            data = h.read(data_len + 1000)
            self.assertIn(data, old)
            self.assertEqual(old.find(data), data_start + data_len // 2)
            h.close()

        # Check seek/tell at block boundaries
        v_offsets = []
        for start, raw_len, data_start, data_len in blocks:
            for within_offset in [0, 1, data_len // 2, data_len - 1]:
                if within_offset < 0 or data_len <= within_offset:
                    continue
                voffset = bgzf.make_virtual_offset(start, within_offset)
                real_offset = data_start + within_offset
                v_offsets.append((voffset, real_offset))
        shuffle(v_offsets)
        h = bgzf.BgzfReader(filename, "rb", max_cache=1)
        for voffset, real_offset in v_offsets:
            h.seek(0)
            self.assertTrue(voffset >= 0 and real_offset >= 0)
            self.assertEqual(h.read(real_offset), old[:real_offset])
            self.assertEqual(h.tell(), voffset)
        for voffset, real_offset in v_offsets:
            h.seek(voffset)
            self.assertEqual(h.tell(), voffset)
        h.close()

    def test_random_bam_ex1(self):
        """Check random access to SamBam/ex1.bam."""
        self.check_random(support.DATA / "SamBam" / "ex1.bam")

    def test_random_bam_ex1_refresh(self):
        """Check random access to SamBam/ex1_refresh.bam."""
        self.check_random(support.DATA / "SamBam" / "ex1_refresh.bam")

    def test_random_bam_ex1_header(self):
        """Check random access to SamBam/ex1_header.bam."""
        self.check_random(support.DATA / "SamBam" / "ex1_header.bam")

    def test_random_wnts_xml(self):
        """Check random access to Blast/wnts.xml.bgz."""
        self.check_random(support.DATA / "Blast" / "wnts.xml.bgz")

    def test_random_example_fastq(self):
        """Check random access to Quality/example.fastq.bgz (Unix newlines)."""
        self.check_random(support.DATA / "Quality" / "example.fastq.bgz")

    def test_random_example_dos_fastq(self):
        """Check random access to Quality/example_dos.fastq.bgz (DOS newlines)."""
        self.check_random(support.DATA / "Quality" / "example_dos.fastq.bgz")

    def test_random_example_cor6(self):
        """Check random access to GenBank/cor6_6.gb.bgz."""
        self.check_random(support.DATA / "GenBank" / "cor6_6.gb.bgz")

    def test_text_wnts_xml(self):
        """Check text mode access to Blast/wnts.xml.bgz."""
        self.check_text(
            support.DATA / "Blast" / "wnts.xml", support.DATA / "Blast" / "wnts.xml.bgz"
        )
        self.check_text_with(
            support.DATA / "Blast" / "wnts.xml", support.DATA / "Blast" / "wnts.xml.bgz"
        )

    def test_text_example_fastq(self):
        """Check text mode access to Quality/example.fastq.bgz."""
        self.check_text(
            support.DATA / "Quality" / "example.fastq",
            support.DATA / "Quality" / "example.fastq.bgz",
        )
        self.check_text_with(
            support.DATA / "Quality" / "example.fastq",
            support.DATA / "Quality" / "example.fastq.bgz",
        )

    def test_iter_wnts_xml(self):
        """Check iteration over Blast/wnts.xml.bgz."""
        self.check_by_line(
            support.DATA / "Blast" / "wnts.xml", support.DATA / "Blast" / "wnts.xml.bgz"
        )
        self.check_by_char(
            support.DATA / "Blast" / "wnts.xml", support.DATA / "Blast" / "wnts.xml.bgz"
        )

    def test_iter_example_fastq(self):
        """Check iteration over Quality/example.fastq.bgz."""
        self.check_by_line(
            support.DATA / "Quality" / "example.fastq",
            support.DATA / "Quality" / "example.fastq.bgz",
        )
        self.check_by_char(
            support.DATA / "Quality" / "example.fastq",
            support.DATA / "Quality" / "example.fastq.bgz",
        )

    def test_iter_example_cor6(self):
        """Check iteration over GenBank/cor6_6.gb.bgz."""
        self.check_by_line(
            support.DATA / "GenBank" / "cor6_6.gb",
            support.DATA / "GenBank" / "cor6_6.gb.bgz",
        )
        self.check_by_char(
            support.DATA / "GenBank" / "cor6_6.gb",
            support.DATA / "GenBank" / "cor6_6.gb.bgz",
        )

    def test_iter_example_gb(self):
        """Check iteration over GenBank/NC_000932.gb.bgz."""
        self.check_by_line(
            support.DATA / "GenBank" / "NC_000932.gb",
            support.DATA / "GenBank" / "NC_000932.gb.bgz",
        )
        self.check_by_char(
            support.DATA / "GenBank" / "NC_000932.gb",
            support.DATA / "GenBank" / "NC_000932.gb.bgz",
        )

    def test_bam_ex1(self):
        """Reproduce BGZF compression for BAM file."""
        temp_file = self.temp_file

        # Note this example is from an old version of samtools
        # and all the blocks are full (except the last one)
        self.rewrite(support.DATA / "SamBam" / "ex1.bam", temp_file)

        # Now check the blocks agree (using the fact that
        # this example BAM file has simple block usage)
        self.check_blocks(support.DATA / "SamBam" / "ex1.bam", temp_file)

    def test_iter_bam_ex1(self):
        """Check iteration over SamBam/ex1.bam."""
        self.check_by_char(
            support.DATA / "SamBam" / "ex1.bam",
            support.DATA / "SamBam" / "ex1.bam",
            True,
        )

    def test_example_fastq(self):
        """Reproduce BGZF compression for a FASTQ file."""
        temp_file = self.temp_file
        self.rewrite(support.DATA / "Quality" / "example.fastq.gz", temp_file)
        self.check_blocks(support.DATA / "Quality" / "example.fastq.bgz", temp_file)

    def test_example_gb(self):
        """Reproduce BGZF compression for NC_000932 GenBank file."""
        temp_file = self.temp_file
        self.rewrite(support.DATA / "GenBank" / "NC_000932.gb.bgz", temp_file)
        self.check_blocks(support.DATA / "GenBank" / "NC_000932.gb.bgz", temp_file)

    def test_example_cor6(self):
        """Reproduce BGZF compression for cor6_6.gb GenBank file."""
        temp_file = self.temp_file
        self.rewrite(support.DATA / "GenBank" / "cor6_6.gb.bgz", temp_file)
        self.check_blocks(support.DATA / "GenBank" / "cor6_6.gb.bgz", temp_file)

    def test_example_wnts_xml(self):
        """Reproduce BGZF compression for wnts.xml BLAST file."""
        temp_file = self.temp_file
        self.rewrite(support.DATA / "Blast" / "wnts.xml.bgz", temp_file)
        self.check_blocks(support.DATA / "Blast" / "wnts.xml.bgz", temp_file)

    def test_write_tell(self):
        """Check offset works during BGZF writing."""
        temp_file = self.temp_file

        with bgzf.open(temp_file, "w") as h:  # Text mode!
            # When opening new file, offset should be 0
            self.assertEqual(h.tell(), 0)

            h.write("X" * 100000)
            offset = h.tell()
            self.assertNotEqual(offset, 100000)  # Should be a virtual offset!

            # After writing the same data two times, size of the first and the second
            # write should be equal also in terms of offsets
            # (This is because the flush ensures two identical blocks written)
            h.flush()
            offset1 = h.tell()
            # Note 'offset' and 'offset1' effectively the same, but not equal
            # due to the flush - 'offet' is at the end of the first BGZF block,
            # while 'offset1' is at the start of the second BGZF block. In terms
            # of the decompressed data, they point to the same location!
            self.assertNotEqual(offset, offset1)  # New block started
            h.write("Magic" + "Y" * 100000)
            h.flush()
            offset2 = h.tell()
            h.write("Magic" + "Y" * 100000)
            h.flush()
            offset3 = h.tell()
            self.assertEqual(
                (offset3 << 16) - (offset2 << 16), (offset2 << 16) - (offset1 << 16)
            )

            # Flushing should change the offset
            h.flush()
            self.assertNotEqual(offset3, h.tell())

        with bgzf.open(temp_file, "r") as h:  # Text mode!
            h.seek(offset)  # i.e. End of first BGZF block
            self.assertEqual(offset1, h.tell())  # Note *not* seek offset
            # Now at start of second BGZF block
            self.assertEqual(h.read(5), "Magic")

            h.seek(offset2)
            self.assertEqual(offset2, h.tell())
            self.assertEqual(h.read(5), "Magic")

            # Now go back in the file,
            h.seek(offset1)
            self.assertEqual(offset1, h.tell())
            self.assertEqual(h.read(5), "Magic")

    def test_write_random_data(self):
        """Check writing incompressible data handles the BGZF block size limit."""
        data = random.Random(0).randbytes(65536)
        with bgzf.BgzfWriter(self.temp_file, "wb") as writer:
            writer.write(data)

        with gzip.open(self.temp_file, "rb") as reader:
            self.assertEqual(reader.read(), data)

        with open(self.temp_file, "rb") as handle:
            blocks = list(bgzf.BgzfBlocks(handle))
        # Blocks hold at most 0xFF00 bytes of input, as htslib's do, so even
        # incompressible data fits and no block has to be split after the fact.
        self.assertEqual([block[3] for block in blocks], [0xFF00, 0x100, 0])

    def test_tell_before_incompressible_block(self):
        """Check a virtual offset from tell() still seeks once the block is written."""
        data = random.Random(1).randbytes(65536)
        with bgzf.BgzfWriter(self.temp_file, "wb") as writer:
            writer.write(data[:40000])
            offset = writer.tell()
            writer.write(data[40000:])
        with bgzf.BgzfReader(self.temp_file, "rb") as reader:
            reader.seek(offset)
            self.assertEqual(reader.read(10), data[40000:40010])

    def test_append_mode(self):
        with bgzf.open(self.temp_file, "wb") as h:
            h.write(b">hello\n")
            h.write(b"aaaaaaaaaaaaaaaaaa\n")
            h.flush()
            previous_offsets = bgzf.split_virtual_offset(h.tell())
            # Just flushed, so new block
            self.assertEqual(previous_offsets[1], 0)
        with bgzf.open(self.temp_file, "ab") as h:
            append_position = h.tell()
            self.assertEqual(
                (previous_offsets[0] + 28, 0),
                bgzf.split_virtual_offset(append_position),
            )
            h.write(b">there\n")
            self.assertEqual(
                (previous_offsets[0] + 28, 7), bgzf.split_virtual_offset(h.tell())
            )
            h.write(b"cccccccccccccccccc\n")
        with bgzf.open(self.temp_file, "rb") as h:
            self.assertEqual(
                list(h),
                [
                    b">hello\n",
                    b"aaaaaaaaaaaaaaaaaa\n",
                    b">there\n",
                    b"cccccccccccccccccc\n",
                ],
            )
            h.seek(append_position)
            self.assertEqual(list(h), [b">there\n", b"cccccccccccccccccc\n"])

    def test_double_flush(self):
        with bgzf.open(self.temp_file, "wb") as h:
            h.write(b">hello\n")
            h.write(b"aaaaaaaaaaaaaaaaaa\n")
            h.flush()
            pos = h.tell()
            h.flush()
            self.assertGreater(h.tell(), pos)  # sanity check
            h.write(b">there\n")
            h.write(b"cccccccccccccccccc\n")
        with bgzf.open(self.temp_file, "rb") as h:
            self.assertEqual(
                list(h),
                [
                    b">hello\n",
                    b"aaaaaaaaaaaaaaaaaa\n",
                    b">there\n",
                    b"cccccccccccccccccc\n",
                ],
            )

    def test_many_blocks_in_single_read(self):
        n = 1000

        with bgzf.open(self.temp_file, "wb") as h:
            # create a file with a lot of a small blocks
            for i in range(n):
                h.write(b"\x01\x02\x03\x04")
                h.flush()
            h.write(b"\nABCD")

        with bgzf.open(self.temp_file, "rb") as h:
            data = h.read(4 * n)
            self.assertEqual(len(data), 4 * n)
            self.assertEqual(data[:4], b"\x01\x02\x03\x04")
            self.assertEqual(data[-4:], b"\x01\x02\x03\x04")

            h.seek(0)
            data = h.readline()
            self.assertEqual(len(data), 4 * n + 1)
            self.assertEqual(data[:4], b"\x01\x02\x03\x04")
            self.assertEqual(data[-5:], b"\x01\x02\x03\x04\n")

    def test_write_incompressible(self):
        """Check high-entropy data writes a valid BGZF file.

        Such data deflates to slightly more than its input size. 65536 bytes
        then overflowed the block (RuntimeError), and 65500 bytes gave a block
        size which did not fit the 16-bit BSIZE field (struct.error).
        """
        rng = random.Random(4)
        for compresslevel in (6, 0):
            for chunks in (
                [rng.randbytes(65500)],
                [rng.randbytes(65536), b"Magic", rng.randbytes(65536)],
                [rng.randbytes(200000), b"Magic", rng.randbytes(200000)],
            ):
                sizes = [len(chunk) for chunk in chunks]
                with self.subTest(compresslevel=compresslevel, sizes=sizes):
                    offsets = []
                    with bgzf.BgzfWriter(
                        self.temp_file, "wb", compresslevel=compresslevel
                    ) as h:
                        for chunk in chunks:
                            offsets.append(h.tell())
                            h.write(chunk)
                    data = b"".join(chunks)
                    # BGZF is valid multi-member GZIP:
                    with gzip.open(self.temp_file, "rb") as h:
                        self.assertEqual(h.read(), data)
                    with open(self.temp_file, "rb") as h:
                        for start, raw_len, data_start, data_len in bgzf.BgzfBlocks(h):
                            self.assertLessEqual(raw_len, 65536)
                    with bgzf.BgzfReader(self.temp_file, "rb") as h:
                        self.assertEqual(h.read(len(data)), data)
                        self.assertEqual(h.read(1), b"")
                        for offset, chunk in zip(offsets, chunks):
                            h.seek(offset)
                            self.assertEqual(h.read(len(chunk)), chunk)

    def test_BgzfBlocks_TypeError(self):
        """Check get expected TypeError from BgzfBlocks."""
        for mode in ("r", "rb"):
            with bgzf.open(
                support.DATA / "GenBank" / "cor6_6.gb.bgz", mode
            ) as decompressed:
                with self.assertRaises(TypeError):
                    list(bgzf.BgzfBlocks(decompressed))

    def test_block_size_smaller_than_header(self):
        """A BC block size too small for the header and trailer is a ValueError."""
        with open(support.DATA / "GenBank" / "cor6_6.gb.bgz", "rb") as h:
            data = bytearray(h.read())
        # XLEN is 6, so the header and trailer take 26 bytes. A BSIZE of 24
        # declares a 25-byte block, leaving -1 bytes for the deflate data.
        self.assertEqual(data[12:16], b"BC\x02\x00")
        data[16:18] = (24).to_bytes(2, "little")
        error = "^Block size 25 is less than the 26 bytes of its header and trailer$"
        for load in (
            lambda h: bgzf.BgzfReader(fileobj=h),
            lambda h: list(bgzf.BgzfBlocks(h)),
        ):
            handle = io.BytesIO(data)
            with self.assertRaisesRegex(ValueError, error):
                load(handle)
            # Nothing past the 25 bytes the block declares was read
            self.assertLessEqual(handle.tell(), 25)

    def test_truncated_block(self):
        """A block cut short anywhere after its magic is a ValueError."""
        data = bgzf_block(b"ACGT" * 10)
        # Cuts land in the fixed header, the BC subfield, the deflate data,
        # the CRC and the data length.
        for cut in range(len(bgzf._bgzf_magic), len(data)):
            for load in (
                lambda h: bgzf.BgzfReader(fileobj=h),
                lambda h: list(bgzf.BgzfBlocks(h)),
            ):
                with self.subTest(cut=cut):
                    with self.assertRaisesRegex(ValueError, "^Truncated BGZF block"):
                        load(io.BytesIO(data[:cut]))

    def test_raw_handle_with_short_reads(self):
        """A raw handle may return fewer bytes than asked before end of file."""

        class ShortReads(io.RawIOBase):
            """Seekable raw handle returning at most 3 bytes per read."""

            def __init__(self, data):
                self.data = io.BytesIO(data)

            def readable(self):
                return True

            def seekable(self):
                return True

            def seek(self, offset, whence=0):
                return self.data.seek(offset, whence)

            def tell(self):
                return self.data.tell()

            def readinto(self, buffer):
                data = self.data.read(min(len(buffer), 3))
                buffer[: len(data)] = data
                return len(data)

        filename = support.DATA / "GenBank" / "NC_000932.gb.bgz"
        with open(filename, "rb") as handle:
            data = handle.read()
        with gzip.open(filename, "rb") as handle:
            expected = handle.read()
        blocks = list(bgzf.BgzfBlocks(io.BytesIO(data)))
        self.assertEqual(list(bgzf.BgzfBlocks(ShortReads(data))), blocks)
        with bgzf.BgzfReader(fileobj=ShortReads(data), mode="rb") as handle:
            self.assertEqual(handle.read(len(expected) + 1), expected)

    def test_block_crc_or_size_mismatch(self):
        """A block whose CRC or data length is wrong is a ValueError.

        These were a RuntimeError, while other damaged blocks gave ValueError.
        The error is still a RuntimeError for callers that catch that.
        """
        data = bgzf_block(b"ACGT" * 100)
        for offset, error in ((-8, "^CRC is "), (-4, "^Decompressed to 400, not 401$")):
            damaged = bytearray(data)
            damaged[offset] ^= 1
            for load in (
                lambda h: bgzf.BgzfReader(fileobj=h),
                lambda h: list(bgzf.BgzfBlocks(h)),
            ):
                with self.subTest(offset=offset):
                    with self.assertRaisesRegex(ValueError, error) as cm:
                        load(io.BytesIO(damaged))
                    self.assertIsInstance(cm.exception, RuntimeError)

    def test_index_truncated_first_block(self):
        """SeqIO.index reports a cut first block, not a plain gzip file."""
        data = bgzf_block(b">a\nACGT\n")
        with open(self.temp_file, "wb") as handle:
            handle.write(data[:-1])
        with self.assertRaisesRegex(ValueError, "^Truncated BGZF block"):
            SeqIO.index(self.temp_file, "fasta")

    def test_block_data_larger_than_65536(self):
        """A block that decompresses to more than 65536 bytes is a ValueError.

        Its block size, CRC and data length can all be right. Such a block was
        read in full, and tell() returned a wrong virtual offset once more than
        65535 bytes into it.
        """
        data = bgzf_block(b"A" * 65536) + bgzf._bgzf_eof
        with bgzf.BgzfReader(fileobj=io.BytesIO(data), mode="rb") as h:
            self.assertEqual(h.read(65537), b"A" * 65536)
        error = "^Block of [0-9]+ bytes decompresses to more than 65536 bytes$"
        for size in (65537, 2**22):
            data = bgzf_block(b"A" * size) + bgzf._bgzf_eof
            for load in (
                lambda h: bgzf.BgzfReader(fileobj=h),
                lambda h: list(bgzf.BgzfBlocks(h)),
            ):
                with self.subTest(size=size), self.assertRaisesRegex(ValueError, error):
                    load(io.BytesIO(data))

    @unittest.skipIf(platform.python_implementation() == "PyPy", "no tracemalloc")
    def test_block_data_larger_than_65536_not_decompressed(self):
        """A block is rejected without decompressing more than 65537 bytes.

        Deflate can expand about 1000 times, so a block of 64 kB could take
        64 MiB of memory. Here 4 MiB of data deflates to about 4 kB.
        """
        import tracemalloc

        data = bgzf_block(b"A" * 2**22) + bgzf._bgzf_eof
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            before = tracemalloc.get_traced_memory()[0]
            with self.assertRaises(ValueError):
                bgzf.BgzfReader(fileobj=io.BytesIO(data))
            peak = tracemalloc.get_traced_memory()[1] - before
        finally:
            if not was_tracing:
                tracemalloc.stop()
        self.assertLess(peak, 2**20)

    def test_reader_closes_its_file_on_bad_first_block(self):
        """A BgzfReader closes the file it opened if the first block is bad.

        A file object passed in by the caller is left open.
        """
        data = b"not a bgzf file at all, just text\n"
        with open(self.temp_file, "wb") as handle:
            handle.write(data)
        opened = []

        def recording_open(*args, real_open=bgzf._open):
            opened.append(real_open(*args))
            return opened[-1]

        with mock.patch.object(bgzf, "_open", recording_open):
            with self.assertRaisesRegex(ValueError, "should start with"):
                bgzf.BgzfReader(self.temp_file)
        self.assertEqual(len(opened), 1)
        self.assertTrue(opened[0].closed)
        handle = io.BytesIO(data)
        with self.assertRaisesRegex(ValueError, "should start with"):
            bgzf.BgzfReader(fileobj=handle)
        self.assertFalse(handle.closed)

    def test_reader_with_binary_fileobj(self):
        """A BgzfReader must accept a binary mode file object."""
        reader = bgzf.BgzfReader(fileobj=io.BytesIO())
        self.assertEqual(0, reader.tell())

    def test_reader_with_non_binary_fileobj(self):
        """A BgzfReader must raise ValueError on a non-binary file object."""
        error = "^fileobj not opened in binary mode$"
        with self.assertRaisesRegex(ValueError, error):
            bgzf.BgzfReader(fileobj=io.StringIO())

    def test_writer_with_binary_fileobj(self):
        """A BgzfWriter must accept a binary mode file object."""
        writer = bgzf.BgzfWriter(fileobj=io.BytesIO())
        self.assertEqual(0, writer.tell())

    def test_writer_with_non_binary_fileobj(self):
        """A BgzfWriter must raise ValueError on a non-binary file object."""
        error = "^fileobj not opened in binary mode$"
        with self.assertRaisesRegex(ValueError, error):
            bgzf.BgzfWriter(fileobj=io.StringIO())

    def test_writer_with_non_binary_file(self):
        """A BgzfWriter must raise ValueError on a non-binary file handle."""
        error = "^fileobj not opened in binary mode$"
        with open(self.temp_file, "w") as handle:
            with self.assertRaisesRegex(ValueError, error):
                bgzf.BgzfWriter(fileobj=handle)

    def test_writer_passes_on_plain_file_handle(self):
        """A BgzfWriter must be able to work with plain file handles."""
        with open(self.temp_file, "wb") as handle:
            bgzf.BgzfWriter(fileobj=handle)

    def test_writer_with_read_only_file(self):
        """A BgzfWriter must raise ValueError at once on a read-only handle."""
        error = "^fileobj must be an output handle in binary mode$"
        with open(self.temp_file, "rb") as handle:
            with self.assertRaisesRegex(ValueError, error) as cm:
                bgzf.BgzfWriter(fileobj=handle)
        # The handle's own complaint is kept as the cause
        self.assertIsInstance(cm.exception.__cause__, OSError)

    def test_writer_with_text_wrapper(self):
        """A BgzfWriter must raise ValueError at once on a text handle without mode."""
        error = "^fileobj must be an output handle in binary mode$"
        with io.TextIOWrapper(io.BytesIO()) as handle:
            with self.assertRaisesRegex(ValueError, error):
                bgzf.BgzfWriter(fileobj=handle)

    def test_write_boundary_sizes(self):
        """Check writes at and around _bgzf_block_size boundaries."""
        block_size = bgzf._bgzf_block_size
        for size in (
            0,
            block_size - 1,
            block_size,
            block_size + 1,
            2 * block_size - 1,
            2 * block_size,
            2 * block_size + 1,
        ):
            payload = bytes(i % 251 for i in range(size))
            for mode in ("wb", "w"):
                with self.subTest(size=size, mode=mode):
                    to_write = payload if "b" in mode else payload.decode("latin-1")
                    with bgzf.BgzfWriter(self.temp_file, mode) as writer:
                        writer.write(b"" if "b" in mode else "")
                        writer.write(to_write)
                        writer.write(b"" if "b" in mode else "")
                    with gzip.open(self.temp_file, "rb") as gz:
                        self.assertEqual(gz.read(), payload)
                    with open(self.temp_file, "rb") as raw:
                        block_lens = [b[3] for b in bgzf.BgzfBlocks(raw)]
                    expected_lens = [
                        min(block_size, size - start)
                        for start in range(0, size, block_size)
                    ]
                    expected_lens.append(0)
                    self.assertEqual(block_lens, expected_lens)
                    read_mode = "rb" if "b" in mode else "r"
                    with bgzf.BgzfReader(self.temp_file, read_mode) as reader:
                        self.assertEqual(reader.read(0), b"" if "b" in mode else "")
                        self.assertEqual(reader.read(size + 10), to_write)
                        self.assertEqual(reader.read(1), b"" if "b" in mode else "")

    def test_write_multiblock_single_and_buffered(self):
        """Check multi-block writes both from empty and non-empty buffers."""
        block_size = bgzf._bgzf_block_size
        prefix = b"HEADER:"
        big1 = bytes((i * 7) % 256 for i in range(3 * block_size + 123))
        big2 = bytes((i * 13 + 3) % 256 for i in range(2 * block_size + 456))

        # Large write into an empty buffer, then small + large writes
        expected = big1 + prefix + big2
        offsets = []
        with bgzf.BgzfWriter(self.temp_file, "wb") as writer:
            offsets.append((writer.tell(), 0))
            writer.write(big1)
            offsets.append((writer.tell(), len(big1)))
            writer.write(prefix)
            offsets.append((writer.tell(), len(big1) + len(prefix)))
            writer.write(big2)

        with bgzf.BgzfReader(self.temp_file, "rb") as reader:
            self.assertEqual(reader.read(len(expected)), expected)
            self.assertEqual(reader.read(1), b"")
            for voff, pos in offsets:
                reader.seek(voff)
                self.assertEqual(reader.tell(), voff)
                self.assertEqual(reader.read(32), expected[pos : pos + 32])

        # Small write first, so the large writes go into a non-empty buffer
        expected = prefix + big1 + big2
        offsets = []
        with bgzf.BgzfWriter(self.temp_file, "wb") as writer:
            offsets.append((writer.tell(), 0))
            writer.write(prefix)
            offsets.append((writer.tell(), len(prefix)))
            writer.write(big1)
            offsets.append((writer.tell(), len(prefix) + len(big1)))
            writer.write(big2)

        with bgzf.BgzfReader(self.temp_file, "rb") as reader:
            self.assertEqual(reader.read(len(expected)), expected)
            for voff, pos in offsets:
                reader.seek(voff)
                self.assertEqual(reader.tell(), voff)
                self.assertEqual(reader.read(32), expected[pos : pos + 32])

    def test_line_by_line_write_and_multiblock_readline(self):
        """Check line-by-line writes and multi-block reads/readlines in binary and text modes."""
        block_size = bgzf._bgzf_block_size
        # Include short lines, a line ending exactly at block_size, a multi-block line,
        # and a final line without a trailing newline.
        lines_bytes = [
            b"short line 1\n",
            b"B" * (block_size - len(b"short line 1\n") - 1) + b"\n",
            b"C" * (2 * block_size + 500) + b"\n",
            b"line after long line\n",
            b"D" * (block_size + 17),  # no trailing newline at EOF
        ]
        full_bytes = b"".join(lines_bytes)

        for write_mode, read_mode in (("wb", "rb"), ("w", "r")):
            with self.subTest(write_mode=write_mode, read_mode=read_mode):
                is_binary = "b" in write_mode
                lines = (
                    lines_bytes
                    if is_binary
                    else [ln.decode("latin-1") for ln in lines_bytes]
                )
                full = full_bytes if is_binary else full_bytes.decode("latin-1")

                line_offsets = []
                with bgzf.BgzfWriter(self.temp_file, write_mode) as writer:
                    for ln in lines:
                        line_offsets.append(writer.tell())
                        # Write in smaller slices to exercise incremental buffering
                        for start in range(0, len(ln), 1024):
                            writer.write(ln[start : start + 1024])

                with bgzf.BgzfReader(self.temp_file, read_mode) as reader:
                    read_lines = []
                    observed_offsets = []
                    while True:
                        pos = reader.tell()
                        ln = reader.readline()
                        if not ln:
                            break
                        observed_offsets.append(pos)
                        read_lines.append(ln)
                    self.assertEqual(read_lines, lines)
                    self.assertEqual(observed_offsets, line_offsets)

                    # Verify seek/tell round-trip for every line
                    for voff, expected_line in zip(line_offsets, lines):
                        reader.seek(voff)
                        self.assertEqual(reader.tell(), voff)
                        self.assertEqual(reader.readline(), expected_line)

                    # Verify multi-block read() in chunks of varying sizes
                    reader.seek(0)
                    chunks = []
                    for step in (
                        block_size - 1,
                        block_size,
                        block_size + 1,
                        len(full),
                    ):
                        chunk = reader.read(step)
                        if chunk:
                            chunks.append(chunk)
                    joined = (b"" if is_binary else "").join(chunks)
                    self.assertEqual(joined, full)
                    self.assertEqual(reader.read(1), b"" if is_binary else "")

    def test_write_wide_item_buffer(self):
        """Check buffers with items wider than a byte are written as raw bytes."""
        block_size = bgzf._bgzf_block_size
        # 280000 bytes, so more than one block; range() does not compress well
        for items in ([7] * 70000, range(70000)):
            data = array.array("i", items)
            raw = data.tobytes()
            for prefix in (b"", b"x"):
                with self.subTest(prefix=prefix, items=type(items).__name__):
                    with bgzf.BgzfWriter(self.temp_file, "wb") as writer:
                        writer.write(prefix)
                        writer.write(data)
                    with gzip.open(self.temp_file, "rb") as gz:
                        self.assertEqual(gz.read(), prefix + raw)
                    with open(self.temp_file, "rb") as handle:
                        lens = [b[3] for b in bgzf.BgzfBlocks(handle)]
                    self.assertEqual(sum(lens), len(prefix + raw))
                    self.assertEqual(max(lens), block_size)
                    with bgzf.BgzfReader(self.temp_file, "rb") as reader:
                        self.assertEqual(reader.read(len(raw) + 10), prefix + raw)

    def test_write_rejects_non_buffer(self):
        """Check write accepts only bytes-like objects (or str in text mode)."""
        for prefix in (b"", b"x"):
            for data in ([65, 66], [65] * bgzf._bgzf_block_size):
                with self.subTest(prefix=prefix, length=len(data)):
                    writer = bgzf.BgzfWriter(fileobj=io.BytesIO(), mode="wb")
                    writer.write(prefix)
                    with self.assertRaises(TypeError):
                        writer.write(data)
                    self.assertEqual(writer._buffer, prefix)

    def test_write_failure_keeps_unwritten_data(self):
        """Check data not yet written survives a failed write to the handle."""
        block_size = bgzf._bgzf_block_size

        class FlakyHandle(io.BytesIO):
            blocks = 0

            def write(self, data):
                if data:  # The writer also makes an empty test write
                    self.blocks += 1
                    if self.blocks == 3:
                        raise OSError("simulated write failure")
                return super().write(data)

            def close(self):
                self.saved = self.getvalue()
                super().close()

        data = bytes(i % 251 for i in range(5 * block_size + 10))
        for prefix in (b"", b"x"):
            with self.subTest(prefix=prefix):
                handle = FlakyHandle()
                writer = bgzf.BgzfWriter(fileobj=handle, mode="wb")
                writer.write(prefix)
                with self.assertRaises(OSError):
                    writer.write(data)
                # Two blocks went out, the rest is still buffered
                self.assertEqual(
                    bytes(writer._buffer), (prefix + data)[2 * block_size :]
                )
                writer.close()  # The handle works again now
                self.assertEqual(gzip.decompress(handle.saved), prefix + data)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
