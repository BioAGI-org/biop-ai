# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.


"""Tests for the Alignment class in Bio.Align."""

import inspect
import os
import platform
import re
import struct
import subprocess
import sys
import sysconfig
import unittest
import warnings
from collections import deque
from io import StringIO

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align."
    ) from None

import support

import Bio
from Bio import Align
from Bio import SeqIO
from Bio.Align import _aligncore
from Bio.Align import _alignmentcounts
from Bio.Seq import MutableSeq
from Bio.Seq import reverse_complement
from Bio.Seq import Seq
from Bio.Seq import SequenceDataAbstractBaseClass
from Bio.Seq import translate
from Bio.SeqRecord import SeqRecord
from Bio.SeqUtils import gc_fraction


class TestAlignment(unittest.TestCase):
    def test_empty_alignment(self):
        alignment = Align.Alignment([])
        self.assertEqual(
            repr(alignment),
            f"<Alignment object (0 rows x 0 columns) at 0x{id(alignment):x}>",
        )
        self.assertEqual(len(alignment), 0)
        self.assertEqual(len(alignment.sequences), 0)
        self.assertEqual(alignment.shape, (0, 0))
        self.assertEqual(alignment.coordinates.shape, (0, 0))

    def test_parse_printed_alignment_ragged_lines(self):
        lines = [b"ACGT-", b"AC"]
        with self.assertRaisesRegex(ValueError, r"line has length 2 \(expected 5\)"):
            Align.Alignment.parse_printed_alignment(lines)


class TestPrintedAlignmentParser(unittest.TestCase):
    def test_feed_offset(self):
        parser = _aligncore.PrintedAlignmentParser()
        self.assertEqual(parser.feed(b"prefixAC-GT", 6), (5, b"ACGT"))
        parser = _aligncore.PrintedAlignmentParser()
        self.assertEqual(parser.feed(b"ACGT", 4), (0, b""))

    def test_feed_eol(self):
        """Parsing stops at the end-of-line character, with or without offset."""
        parser = _aligncore.PrintedAlignmentParser(b";")
        self.assertEqual(parser.feed(b"AC-GT;"), (5, b"ACGT"))
        parser = _aligncore.PrintedAlignmentParser(b";")
        self.assertEqual(parser.feed(b"XXAC-GT;", 2), (5, b"ACGT"))

    def test_feed_offset_out_of_bounds(self):
        for offset in (-1, 5, 100):
            with self.subTest(offset=offset):
                parser = _aligncore.PrintedAlignmentParser()
                with self.assertRaisesRegex(
                    ValueError, rf"offset {offset} is outside the line of length 4"
                ):
                    parser.feed(b"ACGT", offset)

    def test_feed_ragged_lines(self):
        parser = _aligncore.PrintedAlignmentParser()
        parser.feed(b"ACGT-")
        with self.assertRaisesRegex(ValueError, r"line has length 2 \(expected 5\)"):
            parser.feed(b"AC")
        with self.assertRaisesRegex(ValueError, r"line has length 6 \(expected 5\)"):
            parser.feed(b"ACGT--")
        self.assertEqual(parser.feed(b"A-GT-"), (5, b"AGT"))
        self.assertEqual(parser.shape, (2, 5))

    @unittest.skipUnless(
        platform.python_implementation() == "CPython", "needs tracemalloc"
    )
    def test_feed_row_pointer_memory(self):
        """Each line costs one row pointer, not two.

        A one-base line keeps one position in its row plus one pointer to
        that row. feed used to size the pointer array with the row capacity
        (2) as an extra factor, so it held three pointers per line.
        """
        import tracemalloc

        pointer = struct.calcsize("P")
        # Many lines, so that a few kB allocated meanwhile by something else
        # (tracemalloc counts every thread, and coverage records each line
        # the first time it runs) cannot push the cost per line over the
        # limit; the old three pointers per line still fail it clearly.
        n = 10000
        if tracemalloc.is_tracing():
            self.skipTest("tracemalloc was already tracing")
        parser = _aligncore.PrintedAlignmentParser()
        parser.feed(b"A")
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            for _ in range(n):
                parser.feed(b"A")
            used = tracemalloc.get_traced_memory()[0] - before
        finally:
            tracemalloc.stop()
        self.assertLess(used / n, 2.5 * pointer)

    def test_zero_length_lines(self):
        """A zero-length line stores no positions, so none may be read back.

        Reading shape used to dereference the unwritten first position, making
        the reported number of columns depend on whatever the allocator handed
        back, and fill then wrote one column past the end of the array.
        """
        for lines in ([b""], [b"", b""], [b"ACGT"]):
            offset = 4 if lines == [b"ACGT"] else 0
            with self.subTest(lines=lines, offset=offset):
                parser = _aligncore.PrintedAlignmentParser()
                for line in lines:
                    self.assertEqual(parser.feed(line, offset), (0, b""))
                self.assertEqual(parser.shape, (len(lines), 1))
                coordinates = np.full((len(lines), 1), -1, dtype=np.intp)
                parser.fill(coordinates)
                self.assertTrue((coordinates == 0).all(), coordinates)


class TestPairwiseAlignment(unittest.TestCase):
    target = "AACCGGGACCG"
    query = "ACGGAAC"
    query_rc = reverse_complement(query)
    forward_coordinates = np.array(
        [[0, 1, 2, 3, 4, 6, 7, 8, 8, 9, 11], [0, 1, 1, 2, 2, 4, 4, 5, 6, 7, 7]]
    )
    reverse_coordinates = np.array(
        [[0, 1, 2, 3, 4, 6, 7, 8, 8, 9, 11], [7, 6, 6, 5, 5, 3, 3, 2, 1, 0, 0]]
    )

    def check_indexing_slicing(self, alignment, cls, strand):
        msg = f"{cls.__name__}, {strand} strand"
        self.assertEqual(
            repr(alignment),
            f"<Alignment object (2 rows x 12 columns) at 0x{id(alignment):x}>",
        )
        if strand == "forward":
            self.assertEqual(
                str(alignment),
                """\
target            0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
query             0 A-C-GG-AAC--  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(alignment),
                """\
target            0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
query             7 A-C-GG-AAC--  0
""",
                msg=msg,
            )
        frequencies = alignment.frequencies
        self.assertEqual(list(frequencies.keys()), ["A", "C", "G", "-"])
        self.assertTrue(
            np.array_equal(
                frequencies["A"],
                np.array([2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0]),
            )
        )
        self.assertTrue(
            np.array_equal(
                frequencies["C"],
                np.array([0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0]),
            )
        )
        self.assertTrue(
            np.array_equal(
                frequencies["G"],
                np.array([0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            )
        )
        self.assertTrue(
            np.array_equal(
                frequencies["-"],
                np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0]),
            )
        )
        self.assertAlmostEqual(alignment.score, 6.0)
        self.assertEqual(len(alignment), 2)
        self.assertEqual(alignment.shape, (2, 12))
        self.assertIsInstance(alignment.sequences[0], cls)
        self.assertIsInstance(alignment.sequences[1], cls)
        self.assertEqual(alignment[0], "AACCGGGA-CCG", msg=msg)
        self.assertEqual(alignment[1], "A-C-GG-AAC--", msg=msg)
        self.assertEqual(alignment[-2], "AACCGGGA-CCG", msg=msg)
        self.assertEqual(alignment[-1], "A-C-GG-AAC--", msg=msg)
        self.assertEqual(alignment[0, 0], "A", msg=msg)
        self.assertEqual(alignment[0, 1], "A", msg=msg)
        self.assertEqual(alignment[0, 2], "C", msg=msg)
        self.assertEqual(alignment[0, 3], "C", msg=msg)
        self.assertEqual(alignment[0, 4], "G", msg=msg)
        self.assertEqual(alignment[0, 5], "G", msg=msg)
        self.assertEqual(alignment[0, 6], "G", msg=msg)
        self.assertEqual(alignment[0, 7], "A", msg=msg)
        self.assertEqual(alignment[0, 8], "-", msg=msg)
        self.assertEqual(alignment[0, 9], "C", msg=msg)
        self.assertEqual(alignment[0, 10], "C", msg=msg)
        self.assertEqual(alignment[0, 11], "G", msg=msg)
        self.assertEqual(alignment[1, 0], "A", msg=msg)
        self.assertEqual(alignment[1, 1], "-", msg=msg)
        self.assertEqual(alignment[1, 2], "C", msg=msg)
        self.assertEqual(alignment[1, 3], "-", msg=msg)
        self.assertEqual(alignment[1, 4], "G", msg=msg)
        self.assertEqual(alignment[1, 5], "G", msg=msg)
        self.assertEqual(alignment[1, 6], "-", msg=msg)
        self.assertEqual(alignment[1, 7], "A", msg=msg)
        self.assertEqual(alignment[1, 8], "A", msg=msg)
        self.assertEqual(alignment[1, 9], "C", msg=msg)
        self.assertEqual(alignment[1, 10], "-", msg=msg)
        self.assertEqual(alignment[1, 11], "-", msg=msg)
        self.assertEqual(alignment[0, :], "AACCGGGA-CCG", msg=msg)
        self.assertEqual(alignment[1, :], "A-C-GG-AAC--", msg=msg)
        self.assertEqual(alignment[-2, :], "AACCGGGA-CCG", msg=msg)
        self.assertEqual(alignment[-1, :], "A-C-GG-AAC--", msg=msg)
        self.assertEqual(alignment[0, 1:2], "A", msg=msg)
        self.assertEqual(alignment[1, 1:2], "-", msg=msg)
        self.assertEqual(alignment[0, 4:5], "G", msg=msg)
        self.assertEqual(alignment[1, 4:5], "G", msg=msg)
        self.assertEqual(alignment[0, 10:11], "C", msg=msg)
        self.assertEqual(alignment[1, 10:11], "-", msg=msg)
        self.assertEqual(alignment[:, 0], "AA", msg=msg)
        self.assertEqual(alignment[:, 1], "A-", msg=msg)
        self.assertEqual(alignment[:, 2], "CC", msg=msg)
        self.assertEqual(alignment[:, 3], "C-", msg=msg)
        self.assertEqual(alignment[:, 4], "GG", msg=msg)
        self.assertEqual(alignment[:, 5], "GG", msg=msg)
        self.assertEqual(alignment[:, 6], "G-", msg=msg)
        self.assertEqual(alignment[:, 7], "AA", msg=msg)
        self.assertEqual(alignment[:, 8], "-A", msg=msg)
        self.assertEqual(alignment[:, 9], "CC", msg=msg)
        self.assertEqual(alignment[:, 10], "C-", msg=msg)
        self.assertEqual(alignment[:, 11], "G-", msg=msg)
        self.assertEqual(alignment[:, -12], "AA", msg=msg)
        self.assertEqual(alignment[:, -11], "A-", msg=msg)
        self.assertEqual(alignment[:, -10], "CC", msg=msg)
        self.assertEqual(alignment[:, -9], "C-", msg=msg)
        self.assertEqual(alignment[:, -8], "GG", msg=msg)
        self.assertEqual(alignment[:, -7], "GG", msg=msg)
        self.assertEqual(alignment[:, -6], "G-", msg=msg)
        self.assertEqual(alignment[:, -5], "AA", msg=msg)
        self.assertEqual(alignment[:, -4], "-A", msg=msg)
        self.assertEqual(alignment[:, -3], "CC", msg=msg)
        self.assertEqual(alignment[:, -2], "C-", msg=msg)
        self.assertEqual(alignment[:, -1], "G-", msg=msg)
        self.assertEqual(alignment[1, range(1, 12, 2)], "--GAC-", msg=msg)
        self.assertEqual(alignment[0, (1, 4, 9)], "AGC", msg=msg)
        self.assertEqual(alignment[1, (1, 4, 9)], "-GC", msg=msg)
        self.assertEqual(alignment[0, range(0, 12, 2)], "ACGG-C", msg=msg)
        subalignment = alignment[:, :]
        self.assertAlmostEqual(subalignment.score, 6.0, msg=msg)
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
query             0 A-C-GG-AAC--  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
query             7 A-C-GG-AAC--  0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        self.assertEqual(alignment[0, 0:12], "AACCGGGA-CCG", msg=msg)
        self.assertEqual(alignment[1, 0:12], "A-C-GG-AAC--", msg=msg)
        self.assertEqual(alignment[0, 0:], "AACCGGGA-CCG", msg=msg)
        self.assertEqual(alignment[1, 0:], "A-C-GG-AAC--", msg=msg)
        subalignment = alignment[:, 0:]
        self.assertAlmostEqual(subalignment.score, 6.0, msg=msg)
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
query             0 A-C-GG-AAC--  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
query             7 A-C-GG-AAC--  0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        self.assertEqual(alignment[0, :12], "AACCGGGA-CCG", msg=msg)
        self.assertEqual(alignment[1, :12], "A-C-GG-AAC--", msg=msg)
        self.assertEqual(alignment[0, 1:], "ACCGGGA-CCG", msg=msg)
        self.assertEqual(alignment[1, 1:], "-C-GG-AAC--", msg=msg)
        self.assertEqual(alignment[0, 2:], "CCGGGA-CCG", msg=msg)
        self.assertEqual(alignment[1, 2:], "C-GG-AAC--", msg=msg)
        self.assertEqual(alignment[0, 3:], "CGGGA-CCG", msg=msg)
        self.assertEqual(alignment[1, 3:], "-GG-AAC--", msg=msg)
        self.assertEqual(alignment[0, 4:], "GGGA-CCG", msg=msg)
        self.assertEqual(alignment[1, 4:], "GG-AAC--", msg=msg)
        self.assertEqual(alignment[0, 5:], "GGA-CCG", msg=msg)
        self.assertEqual(alignment[1, 5:], "G-AAC--", msg=msg)
        self.assertEqual(alignment[0, 6:], "GA-CCG", msg=msg)
        self.assertEqual(alignment[1, 6:], "-AAC--", msg=msg)
        self.assertEqual(alignment[0, 7:], "A-CCG", msg=msg)
        self.assertEqual(alignment[1, 7:], "AAC--", msg=msg)
        self.assertEqual(alignment[0, 8:], "-CCG", msg=msg)
        self.assertEqual(alignment[1, 8:], "AC--", msg=msg)
        self.assertEqual(alignment[0, 9:], "CCG", msg=msg)
        self.assertEqual(alignment[1, 9:], "C--", msg=msg)
        self.assertEqual(alignment[0, 10:], "CG", msg=msg)
        self.assertEqual(alignment[1, 10:], "--", msg=msg)
        self.assertEqual(alignment[0, 11:], "G", msg=msg)
        self.assertEqual(alignment[1, 11:], "-", msg=msg)
        self.assertEqual(alignment[0, 12:], "", msg=msg)
        self.assertEqual(alignment[1, 12:], "", msg=msg)
        self.assertEqual(alignment[0, :-1], "AACCGGGA-CC", msg=msg)
        self.assertEqual(alignment[1, :-1], "A-C-GG-AAC-", msg=msg)
        self.assertEqual(alignment[0, :-2], "AACCGGGA-C", msg=msg)
        self.assertEqual(alignment[1, :-2], "A-C-GG-AAC", msg=msg)
        self.assertEqual(alignment[0, :-3], "AACCGGGA-", msg=msg)
        self.assertEqual(alignment[1, :-3], "A-C-GG-AA", msg=msg)
        self.assertEqual(alignment[0, 1:-1], "ACCGGGA-CC", msg=msg)
        self.assertEqual(alignment[1, 1:-1], "-C-GG-AAC-", msg=msg)
        self.assertEqual(alignment[0, 1:-2], "ACCGGGA-C", msg=msg)
        self.assertEqual(alignment[1, 1:-2], "-C-GG-AAC", msg=msg)
        self.assertEqual(alignment[0, 2:-1], "CCGGGA-CC", msg=msg)
        self.assertEqual(alignment[1, 2:-1], "C-GG-AAC-", msg=msg)
        self.assertEqual(alignment[0, 2:-2], "CCGGGA-C", msg=msg)
        self.assertEqual(alignment[1, 2:-2], "C-GG-AAC", msg=msg)
        subalignment = alignment[:, :12]
        self.assertAlmostEqual(subalignment.score, 6.0, msg=msg)
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
query             0 A-C-GG-AAC--  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
query             7 A-C-GG-AAC--  0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, 0:12]
        self.assertAlmostEqual(alignment.score, 6.0, msg=msg)
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
query             0 A-C-GG-AAC--  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
query             7 A-C-GG-AAC--  0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, 1:]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            1 ACCGGGA-CCG 11
                  0 -|-||-|-|-- 11
query             1 -C-GG-AAC--  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            1 ACCGGGA-CCG 11
                  0 -|-||-|-|-- 11
query             6 -C-GG-AAC--  0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, 2:]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            2 CCGGGA-CCG 11
                  0 |-||-|-|-- 10
query             1 C-GG-AAC--  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            2 CCGGGA-CCG 11
                  0 |-||-|-|-- 10
query             6 C-GG-AAC--  0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, 3:]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            3 CGGGA-CCG 11
                  0 -||-|-|--  9
query             2 -GG-AAC--  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            3 CGGGA-CCG 11
                  0 -||-|-|--  9
query             5 -GG-AAC--  0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, 4:]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            4 GGGA-CCG 11
                  0 ||-|-|--  8
query             2 GG-AAC--  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            4 GGGA-CCG 11
                  0 ||-|-|--  8
query             5 GG-AAC--  0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, :-1]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA-CC 10
                  0 |-|-||-|-|- 11
query             0 A-C-GG-AAC-  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA-CC 10
                  0 |-|-||-|-|- 11
query             7 A-C-GG-AAC-  0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, :-2]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA-C  9
                  0 |-|-||-|-| 10
query             0 A-C-GG-AAC  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA-C  9
                  0 |-|-||-|-| 10
query             7 A-C-GG-AAC  0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, :-3]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA- 8
                  0 |-|-||-|- 9
query             0 A-C-GG-AA 6
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            0 AACCGGGA- 8
                  0 |-|-||-|- 9
query             7 A-C-GG-AA 1
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, 1:-1]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            1 ACCGGGA-CC 10
                  0 -|-||-|-|- 10
query             1 -C-GG-AAC-  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            1 ACCGGGA-CC 10
                  0 -|-||-|-|- 10
query             6 -C-GG-AAC-  0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, 1:-2]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            1 ACCGGGA-C 9
                  0 -|-||-|-| 9
query             1 -C-GG-AAC 7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            1 ACCGGGA-C 9
                  0 -|-||-|-| 9
query             6 -C-GG-AAC 0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, 2:-1]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            2 CCGGGA-CC 10
                  0 |-||-|-|-  9
query             1 C-GG-AAC-  7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            2 CCGGGA-CC 10
                  0 |-||-|-|-  9
query             6 C-GG-AAC-  0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, 2:-2]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
target            2 CCGGGA-C 9
                  0 |-||-|-| 8
query             1 C-GG-AAC 7
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
target            2 CCGGGA-C 9
                  0 |-||-|-| 8
query             6 C-GG-AAC 0
""",
                msg=msg,
            )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, ::2]
        self.assertEqual(
            str(subalignment),
            """\
target            0 ACGG-C 5
                  0 |||--- 6
query             0 ACG-A- 4
""",
            msg=msg,
        )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, range(0, 12, 2)]
        self.assertEqual(
            str(subalignment),
            """\
target            0 ACGG-C 5
                  0 |||--- 6
query             0 ACG-A- 4
""",
            msg=msg,
        )
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)
        subalignment = alignment[:, (1, 8, 5)]
        self.assertEqual(
            str(subalignment),
            """\
target            0 A-G 2
                  0 --| 3
query             0 -AG 2
""",
            msg=msg,
        )
        subalignment = alignment[:1]
        self.assertEqual(len(subalignment.sequences), 1)
        sequence = subalignment.sequences[0]
        self.assertIsInstance(sequence, cls)
        try:
            sequence = sequence.seq
        except AttributeError:
            pass
        self.assertEqual(sequence, "AACCGGGACCG")
        self.assertTrue(
            np.array_equal(
                subalignment.coordinates,
                np.array([[0, 1, 2, 3, 4, 6, 7, 8, 8, 9, 11]]),
            )
        )
        frequencies = subalignment.frequencies
        self.assertEqual(list(frequencies.keys()), ["A", "C", "G", "-"])
        self.assertTrue(
            np.array_equal(
                frequencies["A"],
                np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            )
        )
        self.assertTrue(
            np.array_equal(
                frequencies["C"],
                np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]),
            )
        )
        self.assertTrue(
            np.array_equal(
                frequencies["G"],
                np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            )
        )
        self.assertTrue(
            np.array_equal(
                frequencies["-"],
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            )
        )
        subalignment = alignment[:1, :]
        self.assertEqual(len(subalignment.sequences), 1)
        sequence = subalignment.sequences[0]
        self.assertIsInstance(sequence, cls)
        try:
            sequence = sequence.seq
        except AttributeError:
            pass
        self.assertEqual(sequence, "AACCGGGACCG")
        self.assertTrue(
            np.array_equal(
                subalignment.coordinates,
                np.array([[0, 1, 2, 3, 4, 6, 7, 8, 8, 9, 11]]),
            )
        )
        frequencies = subalignment.frequencies
        self.assertEqual(list(frequencies.keys()), ["A", "C", "G", "-"])
        self.assertTrue(
            np.array_equal(
                frequencies["A"],
                np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            )
        )
        self.assertTrue(
            np.array_equal(
                frequencies["C"],
                np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]),
            )
        )
        self.assertTrue(
            np.array_equal(
                frequencies["G"],
                np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            )
        )
        self.assertTrue(
            np.array_equal(
                frequencies["-"],
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            )
        )
        subalignment = alignment[:]
        self.assertEqual(alignment, subalignment)
        self.assertIsInstance(subalignment.sequences[0], cls)
        self.assertIsInstance(subalignment.sequences[1], cls)

    def test_indexing_slicing(self):
        sequences = (self.target, self.query)
        alignment = Align.Alignment(sequences, self.forward_coordinates)
        alignment.score = 6.0
        self.check_indexing_slicing(alignment, str, "forward")
        sequences = (self.target, self.query_rc)
        alignment = Align.Alignment(sequences, self.reverse_coordinates)
        alignment.score = 6.0
        self.check_indexing_slicing(alignment, str, "reverse")
        target = Seq(self.target)
        query = Seq(self.query)
        query_rc = Seq(self.query_rc)
        sequences = (target, query)
        alignment = Align.Alignment(sequences, self.forward_coordinates)
        alignment.score = 6.0
        self.check_indexing_slicing(alignment, Seq, "forward")
        sequences = (target, query_rc)
        alignment = Align.Alignment(sequences, self.reverse_coordinates)
        alignment.score = 6.0
        self.check_indexing_slicing(alignment, Seq, "reverse")
        target = SeqRecord(target, id=None)
        query = SeqRecord(query, id=None)
        query_rc = SeqRecord(query_rc, id=None)
        sequences = (target, query)
        alignment = Align.Alignment(sequences, self.forward_coordinates)
        alignment.score = 6.0
        self.check_indexing_slicing(alignment, SeqRecord, "forward")
        sequences = (target, query_rc)
        alignment = Align.Alignment(sequences, self.reverse_coordinates)
        alignment.score = 6.0
        self.check_indexing_slicing(alignment, SeqRecord, "reverse")

    def test_aligned_indices(self):
        sequences = (self.target, self.query)
        alignment = Align.Alignment(sequences, self.forward_coordinates)
        self.assertEqual(
            str(alignment),
            """\
target            0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
query             0 A-C-GG-AAC--  7
""",
        )
        self.assertTrue(
            np.array_equal(
                alignment.aligned,
                # fmt: off
                np.array([[[0, 1],
                              [2, 3],
                              [4, 6],
                              [7, 8],
                              [8, 9]],

                             [[0, 1],
                              [1, 2],
                              [2, 4],
                              [4, 5],
                              [6, 7]]])
                # fmt: on
            )
        )
        self.assertTrue(
            np.array_equal(
                alignment.indices,
                np.array(
                    [
                        # fmt: off
                        [0,  1, 2,  3, 4, 5,  6, 7, -1, 8,  9, 10],
                        [0, -1, 1, -1, 2, 3, -1, 4,  5, 6, -1, -1],
                        # fmt: on
                    ]
                ),
            )
        )
        inverse_indices = alignment.inverse_indices
        self.assertEqual(len(inverse_indices), 2)
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[0],
                np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11])
            )
            # fmt: on
        )
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[1],
                np.array([0, 2, 4, 5, 7, 8, 9])
            )
            # fmt: on
        )
        alignment = Align.Alignment(sequences, self.forward_coordinates[:, 1:])
        self.assertEqual(
            str(alignment),
            """\
target            1 ACCGGGA-CCG 11
                  0 -|-||-|-|-- 11
query             1 -C-GG-AAC--  7
""",
        )
        self.assertTrue(
            np.array_equal(
                alignment.aligned,
                # fmt: off
                np.array([[[2, 3],
                              [4, 6],
                              [7, 8],
                              [8, 9]],

                             [[1, 2],
                              [2, 4],
                              [4, 5],
                              [6, 7]]])
                # fmt: on
            )
        )
        self.assertTrue(
            np.array_equal(
                alignment.indices,
                np.array(
                    [
                        # fmt: off
                        [ 1, 2,  3, 4, 5,  6, 7, -1, 8,  9, 10],
                        [-1, 1, -1, 2, 3, -1, 4,  5, 6, -1, -1],
                        # fmt: on
                    ]
                ),
            )
        )
        inverse_indices = alignment.inverse_indices
        self.assertEqual(len(inverse_indices), 2)
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[0],
                np.array([-1, 0, 1, 2, 3, 4, 5, 6, 8, 9, 10])
            )
            # fmt: on
        )
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[1],
                np.array([-1, 1, 3, 4, 6, 7, 8])
            )
            # fmt: on
        )
        alignment = Align.Alignment(sequences, self.forward_coordinates[:, :-1])
        self.assertEqual(
            str(alignment),
            """\
target            0 AACCGGGA-C  9
                  0 |-|-||-|-| 10
query             0 A-C-GG-AAC  7
""",
        )
        self.assertTrue(
            np.array_equal(
                alignment.aligned,
                # fmt: off
                np.array([[[0, 1],
                              [2, 3],
                              [4, 6],
                              [7, 8],
                              [8, 9]],

                             [[0, 1],
                              [1, 2],
                              [2, 4],
                              [4, 5],
                              [6, 7]]])
                # fmt: on
            )
        )
        self.assertTrue(
            np.array_equal(
                alignment.indices,
                np.array(
                    [
                        # fmt: off
                        [0,  1, 2,  3, 4, 5,  6, 7, -1, 8],
                        [0, -1, 1, -1, 2, 3, -1, 4,  5, 6],
                        # fmt: on
                    ]
                ),
            )
        )
        inverse_indices = alignment.inverse_indices
        self.assertEqual(len(inverse_indices), 2)
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[0],
                np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, -1, -1])
            )
            # fmt: on
        )
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[1],
                np.array([0, 2, 4, 5, 7, 8, 9])
            )
            # fmt: on
        )
        alignment = Align.Alignment(sequences, self.forward_coordinates[:, 1:-1])
        self.assertEqual(
            str(alignment),
            """\
target            1 ACCGGGA-C 9
                  0 -|-||-|-| 9
query             1 -C-GG-AAC 7
""",
        )
        self.assertTrue(
            np.array_equal(
                alignment.aligned,
                # fmt: off
                np.array([[[2, 3],
                              [4, 6],
                              [7, 8],
                              [8, 9]],

                             [[1, 2],
                              [2, 4],
                              [4, 5],
                              [6, 7]]])
                # fmt: on
            )
        )
        self.assertTrue(
            np.array_equal(
                alignment.indices,
                np.array(
                    [
                        # fmt: off
                        [ 1, 2,  3, 4, 5,  6, 7, -1, 8],
                        [-1, 1, -1, 2, 3, -1, 4,  5, 6],
                        # fmt: on
                    ]
                ),
            )
        )
        inverse_indices = alignment.inverse_indices
        self.assertEqual(len(inverse_indices), 2)
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[0],
                np.array([-1, 0, 1, 2, 3, 4, 5, 6, 8, -1, -1])
            )
            # fmt: on
        )
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[1],
                np.array([-1, 1, 3, 4, 6, 7, 8])
            )
            # fmt: on
        )
        sequences = (self.target, self.query_rc)
        alignment = Align.Alignment(sequences, self.reverse_coordinates)
        self.assertTrue(
            np.array_equal(
                alignment.aligned,
                # fmt: off
                np.array([[[0, 1],
                              [2, 3],
                              [4, 6],
                              [7, 8],
                              [8, 9]],

                             [[7, 6],
                              [6, 5],
                              [5, 3],
                              [3, 2],
                              [1, 0]]])
                # fmt: on
            )
        )
        self.assertEqual(
            str(alignment),
            """\
target            0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
query             7 A-C-GG-AAC--  0
""",
        )
        self.assertTrue(
            np.array_equal(
                alignment.indices,
                np.array(
                    [
                        # fmt: off
                        [0,  1, 2,  3, 4, 5,  6, 7, -1, 8,  9, 10],
                        [6, -1, 5, -1, 4, 3, -1, 2,  1, 0, -1, -1],
                        # fmt: on
                    ]
                ),
            )
        )
        inverse_indices = alignment.inverse_indices
        self.assertEqual(len(inverse_indices), 2)
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[0],
                np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11])
            )
            # fmt: on
        )
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[1],
                np.array([9, 8, 7, 5, 4, 2, 0])
            )
            # fmt: on
        )
        alignment = Align.Alignment(sequences, self.reverse_coordinates[:, 1:])
        self.assertTrue(
            np.array_equal(
                alignment.aligned,
                # fmt: off
                np.array([[[2, 3],
                              [4, 6],
                              [7, 8],
                              [8, 9]],

                             [[6, 5],
                              [5, 3],
                              [3, 2],
                              [1, 0]]])
                # fmt: on
            )
        )
        self.assertEqual(
            str(alignment),
            """\
target            1 ACCGGGA-CCG 11
                  0 -|-||-|-|-- 11
query             6 -C-GG-AAC--  0
""",
        )
        self.assertTrue(
            np.array_equal(
                alignment.indices,
                np.array(
                    [
                        # fmt: off
                        [ 1, 2,  3, 4, 5,  6, 7, -1, 8,  9, 10],
                        [-1, 5, -1, 4, 3, -1, 2,  1, 0, -1, -1],
                        # fmt: on
                    ]
                ),
            )
        )
        inverse_indices = alignment.inverse_indices
        self.assertEqual(len(inverse_indices), 2)
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[0],
                np.array([-1, 0, 1, 2, 3, 4, 5, 6, 8, 9, 10])
            )
            # fmt: on
        )
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[1],
                np.array([8, 7, 6, 4, 3, 1, -1])
            )
            # fmt: on
        )
        alignment = Align.Alignment(sequences, self.reverse_coordinates[:, :-1])
        self.assertTrue(
            np.array_equal(
                alignment.aligned,
                # fmt: off
                np.array([[[0, 1],
                              [2, 3],
                              [4, 6],
                              [7, 8],
                              [8, 9]],

                             [[7, 6],
                              [6, 5],
                              [5, 3],
                              [3, 2],
                              [1, 0]]])
                # fmt: on
            )
        )
        self.assertEqual(
            str(alignment),
            """\
target            0 AACCGGGA-C  9
                  0 |-|-||-|-| 10
query             7 A-C-GG-AAC  0
""",
        )
        self.assertTrue(
            np.array_equal(
                alignment.indices,
                np.array(
                    [
                        # fmt: off
                        [0,  1, 2,  3, 4, 5,  6, 7, -1, 8],
                        [6, -1, 5, -1, 4, 3, -1, 2,  1, 0],
                        # fmt: on
                    ]
                ),
            )
        )
        inverse_indices = alignment.inverse_indices
        self.assertEqual(len(inverse_indices), 2)
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[0],
                np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, -1, -1])
            )
            # fmt: on
        )
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[1],
                np.array([9, 8, 7, 5, 4, 2, 0])
            )
            # fmt: on
        )
        alignment = Align.Alignment(sequences, self.reverse_coordinates[:, 1:-1])
        self.assertTrue(
            np.array_equal(
                alignment.aligned,
                # fmt: off
                np.array([[[2, 3],
                              [4, 6],
                              [7, 8],
                              [8, 9]],

                             [[6, 5],
                              [5, 3],
                              [3, 2],
                              [1, 0]]])
                # fmt: on
            )
        )
        self.assertEqual(
            str(alignment),
            """\
target            1 ACCGGGA-C 9
                  0 -|-||-|-| 9
query             6 -C-GG-AAC 0
""",
        )
        self.assertTrue(
            np.array_equal(
                alignment.indices,
                np.array(
                    [
                        # fmt: off
                        [ 1, 2,  3, 4, 5,  6, 7, -1, 8],
                        [-1, 5, -1, 4, 3, -1, 2,  1, 0],
                        # fmt: on
                    ]
                ),
            )
        )
        inverse_indices = alignment.inverse_indices
        self.assertEqual(len(inverse_indices), 2)
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[0],
                np.array([-1, 0, 1, 2, 3, 4, 5, 6, 8, -1, -1])
            )
            # fmt: on
        )
        self.assertTrue(
            # fmt: off
            np.array_equal(
                inverse_indices[1],
                np.array([8, 7, 6, 4, 3, 1, -1])
            )
            # fmt: on
        )

    def test_sort(self):
        target = Seq("ACTT")
        query = Seq("ACCT")
        sequences = (target, query)
        coordinates = np.array([[0, 4], [0, 4]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
target            0 ACTT 4
                  0 ||.| 4
query             0 ACCT 4
""",
        )
        alignment.sort()
        self.assertEqual(
            str(alignment),
            """\
target            0 ACCT 4
                  0 ||.| 4
query             0 ACTT 4
""",
        )
        alignment.sort(reverse=True)
        self.assertEqual(
            str(alignment),
            """\
target            0 ACTT 4
                  0 ||.| 4
query             0 ACCT 4
""",
        )
        target.id = "seq1"
        query.id = "seq2"
        alignment.sort()
        self.assertEqual(
            str(alignment),
            """\
seq1              0 ACTT 4
                  0 ||.| 4
seq2              0 ACCT 4
""",
        )
        alignment.sort(reverse=True)
        self.assertEqual(
            str(alignment),
            """\
seq2              0 ACCT 4
                  0 ||.| 4
seq1              0 ACTT 4
""",
        )
        alignment.sort(key=gc_fraction)
        self.assertEqual(
            str(alignment),
            """\
seq1              0 ACTT 4
                  0 ||.| 4
seq2              0 ACCT 4
""",
        )
        alignment.sort(key=gc_fraction, reverse=True)
        self.assertEqual(
            str(alignment),
            """\
seq2              0 ACCT 4
                  0 ||.| 4
seq1              0 ACTT 4
""",
        )

    def test_substitutions(self):
        path = support.DATA / "Align" / "ecoli.fa"
        record = SeqIO.read(path, "fasta")
        target = record.seq
        path = support.DATA / "Align" / "bsubtilis.fa"
        record = SeqIO.read(path, "fasta")
        query = record.seq
        coordinates = np.array(
            # fmt: off
            [
                [
                     503,  744,  744,  747,  748,  820,  820,  822,  822,  823,
                     823,  828,  828,  833,  833,  845,  848,  850,  851,  854,
                     857, 1003, 1004, 1011, 1011, 1017, 1017, 1020, 1021, 1116,
                    1116, 1119, 1120, 1132, 1133, 1242, 1243, 1246, 1246, 1289,
                    1289, 1292, 1293, 1413,
                ],
                [
                     512,  753,  754,  757,  757,  829,  831,  833,  834,  835,
                     838,  843,  844,  849,  850,  862,  862,  864,  864,  867,
                     867, 1013, 1013, 1020, 1021, 1027, 1028, 1031, 1031, 1126,
                    1127, 1130, 1130, 1142, 1142, 1251, 1251, 1254, 1255, 1298,
                    1299, 1302, 1302, 1422,
                ],
            ]
            # fmt: on
        )
        sequences = (target, query)
        forward_alignment = Align.Alignment(sequences, coordinates)
        sequences = (target, query.reverse_complement())
        coordinates = coordinates.copy()
        coordinates[1, :] = len(query) - coordinates[1, :]
        reverse_alignment = Align.Alignment(sequences, coordinates)
        for alignment in (forward_alignment, reverse_alignment):
            m = alignment.substitutions
            self.assertEqual(
                str(m),
                """\
      A     C     G     T
A 191.0   3.0  15.0  13.0
C   5.0 186.0   9.0  14.0
G  12.0  11.0 248.0   8.0
T  11.0  19.0   6.0 145.0
""",
            )
            self.assertAlmostEqual(m["T", "C"], 19.0)
            self.assertAlmostEqual(m["C", "T"], 14.0)
            m += m.transpose()
            m /= 2.0
            self.assertEqual(
                str(m),
                """\
      A     C     G     T
A 191.0   4.0  13.5  12.0
C   4.0 186.0  10.0  16.5
G  13.5  10.0 248.0   7.0
T  12.0  16.5   7.0 145.0
""",
            )
            self.assertAlmostEqual(m["C", "T"], 16.5)
            self.assertAlmostEqual(m["T", "C"], 16.5)

    def test_target_query_properties(self):
        target = "ABCD"
        query = "XYZ"
        sequences = [target, query]
        coordinates = np.array([[0, 3, 4], [0, 3, 3]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(alignment.sequences[0], target)
        self.assertEqual(alignment.sequences[1], query)
        self.assertEqual(alignment.target, target)
        self.assertEqual(alignment.query, query)
        target = "EFGH"
        query = "UVW"
        sequences = [target, query]
        alignment.sequences = sequences
        self.assertEqual(alignment.sequences[0], target)
        self.assertEqual(alignment.sequences[1], query)
        self.assertEqual(alignment.target, target)
        self.assertEqual(alignment.query, query)
        target = "IJKL"
        query = "RST"
        sequences = [target, query]
        alignment.sequences = sequences
        self.assertEqual(alignment.sequences[0], target)
        self.assertEqual(alignment.sequences[1], query)
        self.assertEqual(alignment.target, target)
        self.assertEqual(alignment.query, query)

    def test_reverse_complement(self):
        target = SeqRecord(Seq(self.target), id="seqA")
        query = SeqRecord(Seq(self.query), id="seqB")
        sequences = [target, query]
        coordinates = self.forward_coordinates
        alignment = Align.Alignment(sequences, coordinates)
        alignment.column_annotations = {
            "score": [2, 1, 2, 1, 2, 2, 1, 2, 1, 2, 1, 1],
            "letter": "ABCDEFGHIJKL",
        }
        self.assertEqual(
            str(alignment),
            """\
seqA              0 AACCGGGA-CCG 11
                  0 |-|-||-|-|-- 12
seqB              0 A-C-GG-AAC--  7
""",
        )
        self.assertEqual(
            alignment.column_annotations["score"], [2, 1, 2, 1, 2, 2, 1, 2, 1, 2, 1, 1]
        )
        self.assertEqual(alignment.column_annotations["letter"], "ABCDEFGHIJKL")
        rc_alignment = alignment.reverse_complement()
        self.assertEqual(
            str(rc_alignment),
            """\
<unknown          0 CGG-TCCCGGTT 11
                  0 --|-|-||-|-| 12
<unknown          0 --GTT-CC-G-T  7
""",
        )
        self.assertEqual(len(rc_alignment.column_annotations), 2)
        self.assertEqual(
            rc_alignment.column_annotations["score"],
            [1, 1, 2, 1, 2, 1, 2, 2, 1, 2, 1, 2],
        )
        self.assertEqual(rc_alignment.column_annotations["letter"], "LKJIHGFEDCBA")

    def test_add(self):
        target = Seq("ACTAGG")
        query = Seq("ACCTACG")
        sequences = (target, query)
        coordinates = np.array([[0, 2, 2, 6], [0, 2, 3, 7]])
        alignment1 = Align.Alignment(sequences, coordinates)
        target = Seq("CGTGGGG")
        query = Seq("CGG")
        sequences = (target, query)
        coordinates = np.array([[0, 2, 3, 4, 7], [0, 2, 2, 3, 3]])
        alignment2 = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment1),
            """\
target            0 AC-TAGG 6
                  0 ||-||.| 7
query             0 ACCTACG 7
""",
        )
        self.assertEqual(
            str(alignment2),
            """\
target            0 CGTGGGG 7
                  0 ||-|--- 7
query             0 CG-G--- 3
""",
        )
        self.assertEqual(
            str(alignment1 + alignment2),
            """\
target            0 AC-TAGGCGTGGGG 13
                  0 ||-||.|||-|--- 14
query             0 ACCTACGCG-G--- 10
""",
        )


class TestMultipleAlignment(unittest.TestCase):
    def setUp(self):
        path = support.DATA / "Clustalw" / "opuntia.aln"
        with open(path) as stream:
            self.alignment = Align.read(stream, "clustal")

    def tearDown(self):
        del self.alignment

    def test_target_query_properties(self):
        target = "ABCD"
        query = "XYZ"
        alignment = self.alignment
        with self.assertRaises(ValueError):
            alignment.target
        with self.assertRaises(ValueError):
            alignment.query
        with self.assertRaises(ValueError):
            alignment.target = target
        with self.assertRaises(ValueError):
            alignment.query = query

    def test_comparison(self):
        alignment = self.alignment
        self.assertEqual(alignment.shape, (7, 156))
        sequences = alignment.sequences
        coordinates = np.array(alignment.coordinates)
        other = Align.Alignment(sequences, coordinates)
        self.assertEqual(alignment, other)
        self.assertLessEqual(alignment, other)
        self.assertGreaterEqual(other, alignment)
        other = Align.Alignment(sequences, coordinates[:, 1:])
        self.assertNotEqual(alignment, other)
        self.assertLess(alignment, other)
        self.assertLessEqual(alignment, other)
        self.assertGreater(other, alignment)
        self.assertGreaterEqual(other, alignment)

    def check_indexing_slicing(self, alignment, strand):
        msg = f"{strand} strand"
        self.assertEqual(
            repr(alignment),
            f"<Alignment object (7 rows x 156 columns) at 0x{id(alignment):x}>",
        )
        if strand == "forward":
            self.assertEqual(
                str(alignment),
                """\
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATAAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627328         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA

gi|627328        56 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        58 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        56 ------ATATATTTCAAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        56 ------ATATATTTATAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 TATATAATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA

gi|627328       110 TGAATATCAAAGAATCCATTGATTTAGTGTACCAGA 146
gi|627328       112 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 148
gi|627328       110 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 146
gi|627328       110 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 146
gi|627329       114 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 150
gi|627328       114 TGAATATCAAAGAATCTATTGATTTAGTATACCAGA 150
gi|627329       120 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 156
""",
                msg=msg,
            )
        self.assertEqual(len(alignment), 7)
        self.assertEqual(alignment.shape, (7, 156))
        self.assertEqual(
            alignment[0],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[1],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[-2],
            "TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTATACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[-1],
            "TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATATATATAATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        if strand == "reverse":
            self.assertEqual(
                str(alignment),
                """\
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--
gi|627328       146 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATAAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627328         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA

gi|627328        56 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        58 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        90 ------ATATATTTCAAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        56 ------ATATATTTATAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 TATATAATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA

gi|627328       110 TGAATATCAAAGAATCCATTGATTTAGTGTACCAGA 146
gi|627328       112 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 148
gi|627328        36 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA   0
gi|627328       110 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 146
gi|627329       114 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 150
gi|627328       114 TGAATATCAAAGAATCTATTGATTTAGTATACCAGA 150
gi|627329       120 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 156
""",
                msg=msg,
            )
        self.assertEqual(len(alignment), 7)
        self.assertEqual(alignment.shape, (7, 156))
        self.assertEqual(
            alignment[0],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[1],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[-2],
            "TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTATACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[-1],
            "TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATATATATAATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[0, :],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, :],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[-2, :],
            "TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTATACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[-1, :],
            "TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATATATATAATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(alignment[:, 0], "TTTTTTT", msg=msg)
        self.assertEqual(alignment[:, 1], "AAAAAAA", msg=msg)
        self.assertEqual(alignment[:, 2], "TTTTTTT", msg=msg)
        self.assertEqual(alignment[:, 3], "AAAAAAA", msg=msg)
        self.assertEqual(alignment[:, 4], "CCCCCCC", msg=msg)
        self.assertEqual(alignment[:, 5], "AAAAAAA", msg=msg)
        self.assertEqual(alignment[:, 6], "TTTTTTT", msg=msg)
        self.assertEqual(alignment[:, 7], "TTTATTT", msg=msg)
        self.assertEqual(alignment[:, 8], "AAAAAAA", msg=msg)
        self.assertEqual(alignment[:, 9], "AAAAAAA", msg=msg)
        self.assertEqual(alignment[:, 10], "AAAAAAA", msg=msg)
        self.assertEqual(alignment[:, 11], "GGGGGGG", msg=msg)
        self.assertEqual(alignment[:, 12], "AAAAGGG", msg=msg)
        self.assertEqual(alignment[:, -156], "TTTTTTT", msg=msg)
        self.assertEqual(alignment[:, -155], "AAAAAAA", msg=msg)
        self.assertEqual(alignment[:, -154], "TTTTTTT", msg=msg)
        self.assertEqual(alignment[:, -9], "TTTTTTT", msg=msg)
        self.assertEqual(alignment[:, -8], "GGGGGAG", msg=msg)
        self.assertEqual(alignment[:, -7], "TTTTTTT", msg=msg)
        self.assertEqual(alignment[:, -6], "AAAAAAA", msg=msg)
        self.assertEqual(alignment[:, -5], "CCCCCCC", msg=msg)
        self.assertEqual(alignment[:, -4], "CCCCCCC", msg=msg)
        self.assertEqual(alignment[:, -3], "AAAAAAA", msg=msg)
        self.assertEqual(alignment[:, -2], "GGGGGGG", msg=msg)
        self.assertEqual(alignment[:, -1], "AAAAAAA", msg=msg)
        self.assertEqual(
            alignment[0, range(0, 156, 2)],
            "TTCTAAAGGGTCGTATGAGCAAAAATTT-----AAATCATTCTTTCCATTAATTTAAATGTATTAAATCTGTTGGACG",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, range(1, 156, 2)],
            "AAATAGAGGAGGAAAGAAGGAGAGAAAAA----TTTTAATCTAAACAAAAAAACATATAAGAACAGACATATATTCAA",
            msg=msg,
        )
        self.assertEqual(alignment[0, (1, 4, 9)], "ACA", msg=msg)
        self.assertEqual(alignment[1, (1, 57, 58)], "AA-", msg=msg)
        if strand == "forward":
            self.assertEqual(
                str(alignment),
                """\
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATAAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627328         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA

gi|627328        56 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        58 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        56 ------ATATATTTCAAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        56 ------ATATATTTATAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 TATATAATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA

gi|627328       110 TGAATATCAAAGAATCCATTGATTTAGTGTACCAGA 146
gi|627328       112 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 148
gi|627328       110 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 146
gi|627328       110 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 146
gi|627329       114 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 150
gi|627328       114 TGAATATCAAAGAATCTATTGATTTAGTATACCAGA 150
gi|627329       120 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 156
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(alignment),
                """\
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--
gi|627328       146 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATAAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627328         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA

gi|627328        56 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        58 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        90 ------ATATATTTCAAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        56 ------ATATATTTATAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 TATATAATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA

gi|627328       110 TGAATATCAAAGAATCCATTGATTTAGTGTACCAGA 146
gi|627328       112 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 148
gi|627328        36 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA   0
gi|627328       110 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 146
gi|627329       114 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 150
gi|627328       114 TGAATATCAAAGAATCTATTGATTTAGTATACCAGA 150
gi|627329       120 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 156
""",
                msg=msg,
            )
        self.assertEqual(
            alignment[0, 0:156],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, 0:156],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[0, 0:],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, 0:],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        if strand == "forward":
            self.assertEqual(
                str(alignment),
                """\
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATAAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627328         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA

gi|627328        56 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        58 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        56 ------ATATATTTCAAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        56 ------ATATATTTATAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 TATATAATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA

gi|627328       110 TGAATATCAAAGAATCCATTGATTTAGTGTACCAGA 146
gi|627328       112 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 148
gi|627328       110 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 146
gi|627328       110 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 146
gi|627329       114 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 150
gi|627328       114 TGAATATCAAAGAATCTATTGATTTAGTATACCAGA 150
gi|627329       120 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 156
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(alignment),
                """\
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--
gi|627328       146 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATAAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627328         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA

gi|627328        56 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        58 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        90 ------ATATATTTCAAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        56 ------ATATATTTATAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 TATATAATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA

gi|627328       110 TGAATATCAAAGAATCCATTGATTTAGTGTACCAGA 146
gi|627328       112 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 148
gi|627328        36 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA   0
gi|627328       110 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 146
gi|627329       114 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 150
gi|627328       114 TGAATATCAAAGAATCTATTGATTTAGTATACCAGA 150
gi|627329       120 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 156
""",
                msg=msg,
            )
        self.assertEqual(
            alignment[0, :156],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, :156],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[0, 1:],
            "ATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, 1:],
            "ATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[0, 2:],
            "TACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, 2:],
            "TACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[0, 60:],
            "------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, 60:],
            "------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAGA",
            msg=msg,
        )
        self.assertEqual(alignment[0, 156:], "", msg=msg)
        self.assertEqual(alignment[1, 156:], "", msg=msg)
        self.assertEqual(
            alignment[0, :-1],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCAG",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, :-1],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAG",
            msg=msg,
        )
        self.assertEqual(
            alignment[0, :-2],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCA",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, :-2],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCA",
            msg=msg,
        )
        self.assertEqual(
            alignment[0, :-3],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACC",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, :-3],
            "TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACC",
            msg=msg,
        )
        self.assertEqual(
            alignment[0, 1:-1],
            "ATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCAG",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, 1:-1],
            "ATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAG",
            msg=msg,
        )
        self.assertEqual(
            alignment[0, 1:-2],
            "ATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCA",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, 1:-2],
            "ATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCA",
            msg=msg,
        )
        self.assertEqual(
            alignment[0, 2:-1],
            "TACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCAG",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, 2:-1],
            "TACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCAG",
            msg=msg,
        )
        self.assertEqual(
            alignment[0, 2:-2],
            "TACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCCATTGATTTAGTGTACCA",
            msg=msg,
        )
        self.assertEqual(
            alignment[1, 2:-2],
            "TACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATATCAAAGAATCTATTGATTTAGTGTACCA",
            msg=msg,
        )
        subalignment = alignment[:, :156]
        self.assertEqual(alignment, subalignment, msg=msg)
        self.assertEqual(
            alignment.column_annotations, subalignment.column_annotations, msg=msg
        )
        subalignment = alignment[:, 0:156]
        self.assertEqual(alignment, subalignment, msg=msg)
        self.assertEqual(
            alignment.column_annotations, subalignment.column_annotations, msg=msg
        )
        self.assertEqual(len(subalignment.column_annotations), 1)
        self.assertEqual(
            subalignment.column_annotations["clustal_consensus"],
            "******* **** *******************************************          ********  **** ********* ********************************************* *********** *******",
            msg=msg,
        )
        subalignment = alignment[:, 60:]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
gi|627328        56 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        58 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        56 ------ATATATTTCAAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        56 ------ATATATTTATAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 TATATAATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA

gi|627328       110 TGAATATCAAAGAATCCATTGATTTAGTGTACCAGA 146
gi|627328       112 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 148
gi|627328       110 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 146
gi|627328       110 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 146
gi|627329       114 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 150
gi|627328       114 TGAATATCAAAGAATCTATTGATTTAGTATACCAGA 150
gi|627329       120 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 156
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
gi|627328        56 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        58 ------ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        90 ------ATATATTTCAAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        56 ------ATATATTTATAATTTCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627328        60 ------ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA
gi|627329        60 TATATAATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGA

gi|627328       110 TGAATATCAAAGAATCCATTGATTTAGTGTACCAGA 146
gi|627328       112 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 148
gi|627328        36 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA   0
gi|627328       110 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 146
gi|627329       114 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 150
gi|627328       114 TGAATATCAAAGAATCTATTGATTTAGTATACCAGA 150
gi|627329       120 TGAATATCAAAGAATCTATTGATTTAGTGTACCAGA 156
""",
                msg=msg,
            )
        self.assertEqual(len(subalignment.column_annotations), 1)
        self.assertEqual(
            subalignment.column_annotations["clustal_consensus"],
            "      ********  **** ********* ********************************************* *********** *******",
            msg=msg,
        )
        subalignment = alignment[:, :-60]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATAAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627328         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA

gi|627328        56 ------ATATATTTCAAATTTCCTTATATACCCAAA 86
gi|627328        58 ------ATATATTTCAAATTTCCTTATATACCCAAA 88
gi|627328        56 ------ATATATTTCAAATTTCCTTATATATCCAAA 86
gi|627328        56 ------ATATATTTATAATTTCCTTATATATCCAAA 86
gi|627329        60 ------ATATATTTCAAATTCCCTTATATATCCAAA 90
gi|627328        60 ------ATATATTTCAAATTCCCTTATATATCCAAA 90
gi|627329        60 TATATAATATATTTCAAATTCCCTTATATATCCAAA 96
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--
gi|627328       146 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627328         0 TATACATAAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627328         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA

gi|627328        56 ------ATATATTTCAAATTTCCTTATATACCCAAA 86
gi|627328        58 ------ATATATTTCAAATTTCCTTATATACCCAAA 88
gi|627328        90 ------ATATATTTCAAATTTCCTTATATATCCAAA 60
gi|627328        56 ------ATATATTTATAATTTCCTTATATATCCAAA 86
gi|627329        60 ------ATATATTTCAAATTCCCTTATATATCCAAA 90
gi|627328        60 ------ATATATTTCAAATTCCCTTATATATCCAAA 90
gi|627329        60 TATATAATATATTTCAAATTCCCTTATATATCCAAA 96
""",
                msg=msg,
            )
        self.assertEqual(len(subalignment.column_annotations), 1)
        self.assertEqual(
            subalignment.column_annotations["clustal_consensus"],
            "******* **** *******************************************          ********  **** ********* *****",
            msg=msg,
        )
        subalignment = alignment[:, 20:-60]
        if strand == "forward":
            self.assertEqual(
                str(subalignment),
                """\
gi|627328        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATT
gi|627328        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATT
gi|627328        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATT
gi|627328        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTATAATT
gi|627329        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA------ATATATTTCAAATT
gi|627328        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA------ATATATTTCAAATT
gi|627329        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATATATATAATATATTTCAAATT

gi|627328        70 TCCTTATATACCCAAA 86
gi|627328        72 TCCTTATATACCCAAA 88
gi|627328        70 TCCTTATATATCCAAA 86
gi|627328        70 TCCTTATATATCCAAA 86
gi|627329        74 CCCTTATATATCCAAA 90
gi|627328        74 CCCTTATATATCCAAA 90
gi|627329        80 CCCTTATATATCCAAA 96
""",
                msg=msg,
            )
        if strand == "reverse":
            self.assertEqual(
                str(subalignment),
                """\
gi|627328        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATT
gi|627328        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--------ATATATTTCAAATT
gi|627328       126 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTCAAATT
gi|627328        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATA----------ATATATTTATAATT
gi|627329        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA------ATATATTTCAAATT
gi|627328        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA------ATATATTTCAAATT
gi|627329        20 TGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATATATATAATATATTTCAAATT

gi|627328        70 TCCTTATATACCCAAA 86
gi|627328        72 TCCTTATATACCCAAA 88
gi|627328        76 TCCTTATATATCCAAA 60
gi|627328        70 TCCTTATATATCCAAA 86
gi|627329        74 CCCTTATATATCCAAA 90
gi|627328        74 CCCTTATATATCCAAA 90
gi|627329        80 CCCTTATATATCCAAA 96
""",
                msg=msg,
            )
        self.assertEqual(len(subalignment.column_annotations), 1)
        self.assertEqual(
            subalignment.column_annotations["clustal_consensus"],
            "************************************          ********  **** ********* *****",
            msg=msg,
        )
        subalignment = alignment[:, ::2]
        self.assertEqual(
            str(subalignment),
            """\
gi|627328         0 TTCTAAAGGGTCGTATGAGCAAAAATTT-----AAATCATTCTTTCCATTAATTTAAATG
gi|627328         0 TTCTAAAGGGTCGTATGAGCAAAAATTTT----AAATCATTCTTTCCATTAATTTAAATG
gi|627328         0 TTCTAAAGGGTCGTATGAGCAAAAATTT-----AAATCATTCTTTTCATTAATTTAAATG
gi|627328         0 TTCTAAAGGGTCGTATGAGCAAAAATTT-----AAATAATTCTTTTCATTAATTTAAATG
gi|627329         0 TTCTAAGGGGTCGTATGAGCAAAAATTTTT---AAATCATCCTTTTCATTAATTTAAATG
gi|627328         0 TTCTAAGGGGTCGTATGAGCAAAAATTTTT---AAATCATCCTTTTCATTAATTTAAATG
gi|627329         0 TTCTAAGGGGTCGTATGAGCAAAAATTTTTTTTAAATCATCCTTTTCATTAATTTAAATG

gi|627328        55 TATTAAATCTGTTGGACG 73
gi|627328        56 TATTAAATTTGTTGGACG 74
gi|627328        55 TATTAAATTTGTTGGACG 73
gi|627328        55 TATTAAATTTGTTGGACG 73
gi|627329        57 TATTAAATTTGTTGGACG 75
gi|627328        57 TATTAAATTTGTTGAACG 75
gi|627329        60 TATTAAATTTGTTGGACG 78
""",
            msg=msg,
        )
        self.assertEqual(len(subalignment.column_annotations), 1)
        self.assertEqual(
            subalignment.column_annotations["clustal_consensus"],
            "****** *********************     **** ** **** ********************** ***** ***",
            msg=msg,
        )
        subalignment = alignment[:, range(0, 156, 2)]
        self.assertEqual(len(subalignment.column_annotations), 1)
        self.assertEqual(
            subalignment.column_annotations["clustal_consensus"],
            "****** *********************     **** ** **** ********************** ***** ***",
            msg=msg,
        )
        subalignment = alignment[:, (1, 7, 5)]
        self.assertEqual(len(subalignment.column_annotations), 1)
        self.assertEqual(
            subalignment.column_annotations["clustal_consensus"], "* *", msg=msg
        )
        self.assertEqual(
            str(alignment[1::3]),
            """\
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--
                  0 ||||||||||||.|||||||||||||||||||||||||||||||||||||||||||||--
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA

gi|627328        58 ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATA
                 60 ||||||||||||||.|||||||||.|||||||||||||||||||||||||||||||||||
gi|627329        60 ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGATGAATA

gi|627328       118 TCAAAGAATCTATTGATTTAGTGTACCAGA 148
                120 |||||||||||||||||||||||||||||| 150
gi|627329       120 TCAAAGAATCTATTGATTTAGTGTACCAGA 150
""",
            msg=msg,
        )
        self.assertEqual(
            str(alignment[1::3, :]),
            """\
gi|627328         0 TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATA--
                  0 ||||||||||||.|||||||||||||||||||||||||||||||||||||||||||||--
gi|627329         0 TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAGAAAGAATATATATATA

gi|627328        58 ATATATTTCAAATTTCCTTATATACCCAAATATAAAAATATCTAATAAATTAGATGAATA
                 60 ||||||||||||||.|||||||||.|||||||||||||||||||||||||||||||||||
gi|627329        60 ATATATTTCAAATTCCCTTATATATCCAAATATAAAAATATCTAATAAATTAGATGAATA

gi|627328       118 TCAAAGAATCTATTGATTTAGTGTACCAGA 148
                120 |||||||||||||||||||||||||||||| 150
gi|627329       120 TCAAAGAATCTATTGATTTAGTGTACCAGA 150
""",
            msg=msg,
        )
        self.assertEqual(alignment, alignment[:])

    def test_indexing_slicing(self):
        alignment = self.alignment
        strand = "forward"
        self.check_indexing_slicing(alignment, strand)
        name = alignment.sequences[2].id
        alignment.sequences[2] = alignment.sequences[2].reverse_complement()
        alignment.sequences[2].id = name
        n = len(alignment.sequences[2])
        alignment.coordinates[2, :] = n - alignment.coordinates[2, :]
        strand = "reverse"
        self.check_indexing_slicing(alignment, strand)

    def test_sort(self):
        alignment = self.alignment[:, 40:100]
        self.assertEqual(
            str(alignment),
            """\
gi|627328        40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATA
gi|627328        40 AAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATA
gi|627328        40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATATCCAAATATA
gi|627328        40 AAAGAAAGAATATATA----------ATATATTTATAATTTCCTTATATATCCAAATATA
gi|627329        40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
gi|627328        40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
gi|627329        40 AAAGAAAGAATATATATATATATATAATATATTTCAAATTCCCTTATATATCCAAATATA

gi|627328        90 
gi|627328        92 
gi|627328        90 
gi|627328        90 
gi|627329        94 
gi|627328        94 
gi|627329       100 
""",
        )
        self.assertEqual(
            tuple(sequence.id for sequence in alignment.sequences),
            (
                "gi|6273285|gb|AF191659.1|AF191",
                "gi|6273284|gb|AF191658.1|AF191",
                "gi|6273287|gb|AF191661.1|AF191",
                "gi|6273286|gb|AF191660.1|AF191",
                "gi|6273290|gb|AF191664.1|AF191",
                "gi|6273289|gb|AF191663.1|AF191",
                "gi|6273291|gb|AF191665.1|AF191",
            ),
        )
        alignment.sort()
        self.assertEqual(
            str(alignment),
            """\
gi|627328        40 AAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATA
gi|627328        40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATA
gi|627328        40 AAAGAAAGAATATATA----------ATATATTTATAATTTCCTTATATATCCAAATATA
gi|627328        40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATATCCAAATATA
gi|627328        40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
gi|627329        40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
gi|627329        40 AAAGAAAGAATATATATATATATATAATATATTTCAAATTCCCTTATATATCCAAATATA

gi|627328        92 
gi|627328        90 
gi|627328        90 
gi|627328        90 
gi|627328        94 
gi|627329        94 
gi|627329       100 
""",
        )
        self.assertEqual(
            tuple(sequence.id for sequence in alignment.sequences),
            (
                "gi|6273284|gb|AF191658.1|AF191",
                "gi|6273285|gb|AF191659.1|AF191",
                "gi|6273286|gb|AF191660.1|AF191",
                "gi|6273287|gb|AF191661.1|AF191",
                "gi|6273289|gb|AF191663.1|AF191",
                "gi|6273290|gb|AF191664.1|AF191",
                "gi|6273291|gb|AF191665.1|AF191",
            ),
        )
        alignment.sort(reverse=True)
        self.assertEqual(
            str(alignment),
            """\
gi|627329        40 AAAGAAAGAATATATATATATATATAATATATTTCAAATTCCCTTATATATCCAAATATA
gi|627329        40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
gi|627328        40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
gi|627328        40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATATCCAAATATA
gi|627328        40 AAAGAAAGAATATATA----------ATATATTTATAATTTCCTTATATATCCAAATATA
gi|627328        40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATA
gi|627328        40 AAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATA

gi|627329       100 
gi|627329        94 
gi|627328        94 
gi|627328        90 
gi|627328        90 
gi|627328        90 
gi|627328        92 
""",
        )
        self.assertEqual(
            tuple(sequence.id for sequence in alignment.sequences),
            (
                "gi|6273291|gb|AF191665.1|AF191",
                "gi|6273290|gb|AF191664.1|AF191",
                "gi|6273289|gb|AF191663.1|AF191",
                "gi|6273287|gb|AF191661.1|AF191",
                "gi|6273286|gb|AF191660.1|AF191",
                "gi|6273285|gb|AF191659.1|AF191",
                "gi|6273284|gb|AF191658.1|AF191",
            ),
        )
        for i, sequence in enumerate(alignment.sequences[::-1]):
            sequence.id = "seq%d" % (i + 1)
        self.assertEqual(
            tuple(sequence.id for sequence in alignment.sequences),
            ("seq7", "seq6", "seq5", "seq4", "seq3", "seq2", "seq1"),
        )
        alignment.sort()
        self.assertEqual(
            str(alignment),
            """\
seq1             40 AAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATA
seq2             40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATA
seq3             40 AAAGAAAGAATATATA----------ATATATTTATAATTTCCTTATATATCCAAATATA
seq4             40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATATCCAAATATA
seq5             40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
seq6             40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
seq7             40 AAAGAAAGAATATATATATATATATAATATATTTCAAATTCCCTTATATATCCAAATATA

seq1             92 
seq2             90 
seq3             90 
seq4             90 
seq5             94 
seq6             94 
seq7            100 
""",
        )
        self.assertEqual(
            tuple(sequence.id for sequence in alignment.sequences),
            ("seq1", "seq2", "seq3", "seq4", "seq5", "seq6", "seq7"),
        )
        alignment.sort(reverse=True)
        self.assertEqual(
            str(alignment),
            """\
seq7             40 AAAGAAAGAATATATATATATATATAATATATTTCAAATTCCCTTATATATCCAAATATA
seq6             40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
seq5             40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
seq4             40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATATCCAAATATA
seq3             40 AAAGAAAGAATATATA----------ATATATTTATAATTTCCTTATATATCCAAATATA
seq2             40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATA
seq1             40 AAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATA

seq7            100 
seq6             94 
seq5             94 
seq4             90 
seq3             90 
seq2             90 
seq1             92 
""",
        )
        self.assertEqual(
            tuple(sequence.id for sequence in alignment.sequences),
            ("seq7", "seq6", "seq5", "seq4", "seq3", "seq2", "seq1"),
        )
        alignment.sort(key=lambda record: gc_fraction(record.seq))
        self.assertEqual(
            str(alignment),
            """\
seq3             40 AAAGAAAGAATATATA----------ATATATTTATAATTTCCTTATATATCCAAATATA
seq7             40 AAAGAAAGAATATATATATATATATAATATATTTCAAATTCCCTTATATATCCAAATATA
seq4             40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATATCCAAATATA
seq5             40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
seq1             40 AAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATA
seq6             40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
seq2             40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATA

seq3             90 
seq7            100 
seq4             90 
seq5             94 
seq1             92 
seq6             94 
seq2             90 
""",
        )
        self.assertEqual(
            tuple(sequence.id for sequence in alignment.sequences),
            ("seq3", "seq7", "seq4", "seq5", "seq1", "seq6", "seq2"),
        )
        alignment.sort(key=lambda record: gc_fraction(record.seq), reverse=True)
        self.assertEqual(
            str(alignment),
            """\
seq2             40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATACCCAAATATA
seq6             40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
seq1             40 AAAGAAAGAATATATATA--------ATATATTTCAAATTTCCTTATATACCCAAATATA
seq5             40 AAAGAAAGAATATATATATA------ATATATTTCAAATTCCCTTATATATCCAAATATA
seq4             40 AAAGAAAGAATATATA----------ATATATTTCAAATTTCCTTATATATCCAAATATA
seq7             40 AAAGAAAGAATATATATATATATATAATATATTTCAAATTCCCTTATATATCCAAATATA
seq3             40 AAAGAAAGAATATATA----------ATATATTTATAATTTCCTTATATATCCAAATATA

seq2             90 
seq6             94 
seq1             92 
seq5             94 
seq4             90 
seq7            100 
seq3             90 
""",
        )
        self.assertEqual(
            tuple(sequence.id for sequence in alignment.sequences),
            ("seq2", "seq6", "seq1", "seq5", "seq4", "seq7", "seq3"),
        )

    def test_substitutions(self):
        alignment = self.alignment
        m = alignment.substitutions
        self.assertEqual(
            str(m),
            """\
       A     C     G     T
A 1395.0   3.0  13.0   6.0
C    3.0 271.0   0.0  16.0
G    5.0   0.0 480.0   0.0
T    6.0  12.0   0.0 874.0
""",
        )
        self.assertAlmostEqual(m["T", "C"], 12.0)
        self.assertAlmostEqual(m["C", "T"], 16.0)
        m += m.transpose()
        m /= 2.0
        self.assertEqual(
            str(m),
            """\
       A     C     G     T
A 1395.0   3.0   9.0   6.0
C    3.0 271.0   0.0  14.0
G    9.0   0.0 480.0   0.0
T    6.0  14.0   0.0 874.0
""",
        )
        self.assertAlmostEqual(m["C", "T"], 14.0)
        self.assertAlmostEqual(m["T", "C"], 14.0)

    def test_counts(self):
        from Bio.Align import substitution_matrices

        substitution_matrix = substitution_matrices.load("BLOSUM62")
        alignment = self.alignment
        counts = alignment.counts()
        self.assertEqual(
            repr(counts),
            "<AlignmentCounts object (3084 aligned letters; 3020 identities; 64 mismatches; 84 gaps) at 0x%x>"
            % id(counts),
        )
        self.assertEqual(
            str(counts),
            """\
AlignmentCounts object with
    aligned = 3084:
        identities = 3020,
        mismatches = 64.
    gaps = 84:
        left_gaps = 0:
            left_insertions = 0:
                open_left_insertions = 0,
                extend_left_insertions = 0;
            left_deletions = 0:
                open_left_deletions = 0,
                extend_left_deletions = 0;
        internal_gaps = 84:
            internal_insertions = 80:
                open_internal_insertions = 15,
                extend_internal_insertions = 65;
            internal_deletions = 4:
                open_internal_deletions = 2,
                extend_internal_deletions = 2;
        right_gaps = 0:
            right_insertions = 0:
                open_right_insertions = 0,
                extend_right_insertions = 0;
            right_deletions = 0:
                open_right_deletions = 0,
                extend_right_deletions = 0.
""",
        )

    def test_add(self):
        self.assertEqual(
            str(self.alignment[:, 50:60]),
            """\
gi|627328        50 TATATA---- 56
gi|627328        50 TATATATA-- 58
gi|627328        50 TATATA---- 56
gi|627328        50 TATATA---- 56
gi|627329        50 TATATATATA 60
gi|627328        50 TATATATATA 60
gi|627329        50 TATATATATA 60
""",
        )
        self.assertEqual(
            str(self.alignment[:, 65:75]),
            """\
gi|627328        56 -ATATATTTC 65
gi|627328        58 -ATATATTTC 67
gi|627328        56 -ATATATTTC 65
gi|627328        56 -ATATATTTA 65
gi|627329        60 -ATATATTTC 69
gi|627328        60 -ATATATTTC 69
gi|627329        65 AATATATTTC 75
""",
        )
        alignment = self.alignment[:, 50:60] + self.alignment[:, 65:75]
        self.assertEqual(
            str(alignment),
            """\
gi|627328         0 TATATA-----ATATATTTC 15
gi|627328         0 TATATATA---ATATATTTC 17
gi|627328         0 TATATA-----ATATATTTC 15
gi|627328         0 TATATA-----ATATATTTA 15
gi|627329         0 TATATATATA-ATATATTTC 19
gi|627328         0 TATATATATA-ATATATTTC 19
gi|627329         0 TATATATATAAATATATTTC 20
""",
        )


class TestAlignment_format(unittest.TestCase):
    def setUp(self):
        path = support.DATA / "Clustalw" / "muscle.a2m"
        with open(path) as stream:
            alignments = Align.parse(stream, "a2m")
            alignment = next(alignments)
        self.alignment = alignment[:2, :]

    def test_a2m(self):
        self.assertEqual(
            self.alignment.format("a2m"),
            """\
>Test1seq
.................................................................AGTTACAATAACTGACGAAGCTAAGTAGGCTACTAATTAACGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGTAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATCGTATTCCGGTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAATAAATTAGCGCCAAAATAATGAAAAAAATAATAACAAACAAAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGCTGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAACGTAAACAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTTCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACGGTCGCTAGAGAAACTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCGTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTT.
>AT3G20900.1-SEQ
atgaacaaagtagcgaggaagaacaaaacatcaggtgaacaaaaaaaaaactcaatccacatcaaAGTTACAATAACTGACGAAGCTAAGTAGGCTAGAAATTAAAGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGCAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATAGTTGATTTTTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAAAAAACAAGCGCCAAAATAATGAAAAAAATAATAACAAAAACAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGATGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAAAAAAAAAAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTGCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACAGTTTTTCGAGACCCTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCCTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTAg
""",
        )

    def test_bed(self):
        self.alignment.score = 100
        self.assertEqual(
            self.alignment.format("bed"),
            """\
Test1seq	0	621	AT3G20900.1-SEQ	100	+	0	621	0	6	213,23,30,9,172,174,	0,213,236,266,275,447,
""",
        )

    def test_clustal(self):
        self.assertEqual(
            self.alignment.format("clustal"),
            """\
Test1seq                            --------------------------------------------------
AT3G20900.1-SEQ                     ATGAACAAAGTAGCGAGGAAGAACAAAACATCAGGTGAACAAAAAAAAAA

Test1seq                            ---------------AGTTACAATAACTGACGAAGCTAAGTAGGCTACTA
AT3G20900.1-SEQ                     CTCAATCCACATCAAAGTTACAATAACTGACGAAGCTAAGTAGGCTAGAA

Test1seq                            ATTAACGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGTAAGA
AT3G20900.1-SEQ                     ATTAAAGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGCAAGA

Test1seq                            AAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATC
AT3G20900.1-SEQ                     AAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATA

Test1seq                            GTATTCCGGTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAA
AT3G20900.1-SEQ                     GTTGATTTTTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAA

Test1seq                            ATCATCTCAATAAATTAGCGCCAAAATAATGAAAAAAATAATAACAAACA
AT3G20900.1-SEQ                     ATCATCTCAAAAAACAAGCGCCAAAATAATGAAAAAAATAATAACAAAAA

Test1seq                            AAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACT
AT3G20900.1-SEQ                     CAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACT

Test1seq                            CTTCGTTATTGTATTAACAAATCAAAGAGCTGAATTTTGATCACCTGCTA
AT3G20900.1-SEQ                     CTTCGTTATTGTATTAACAAATCAAAGAGATGAATTTTGATCACCTGCTA

Test1seq                            ATACTACTTTCTGTATTGATCCTATATCAACGTAAACAAAGATACTAATA
AT3G20900.1-SEQ                     ATACTACTTTCTGTATTGATCCTATATCAAAAAAAAAAAAGATACTAATA

Test1seq                            ATTAACTAAAAGTACGTTCATCGATCGTGTTCGTTGACGAAGAAGAGCTC
AT3G20900.1-SEQ                     ATTAACTAAAAGTACGTTCATCGATCGTGTGCGTTGACGAAGAAGAGCTC

Test1seq                            TATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACGGT
AT3G20900.1-SEQ                     TATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACAGT

Test1seq                            CGCTAGAGAAACTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCC
AT3G20900.1-SEQ                     TTTTCGAGACCCTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCC

Test1seq                            GGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCGTGGTGACGT
AT3G20900.1-SEQ                     GGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCCTGGTGACGT

Test1seq                            CAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTT-
AT3G20900.1-SEQ                     CAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTAG


""",
        )

    def test_bigbed(self):
        self.assertRaisesRegex(
            ValueError,
            "bigbed is a binary file format",
            self.alignment.format,
            "bigbed",
        )

    def test_bigmaf(self):
        self.assertRaisesRegex(
            ValueError,
            "bigmaf is a binary file format",
            self.alignment.format,
            "bigmaf",
        )

    def test_bigpsl(self):
        self.assertRaisesRegex(
            ValueError,
            "bigpsl is a binary file format",
            self.alignment.format,
            "bigpsl",
        )

    def test_emboss(self):
        self.assertRaisesRegex(
            ValueError,
            "Formatting alignments has not yet been implemented for the emboss format",
            self.alignment.format,
            "emboss",
        )

    def test_exonerate(self):
        self.alignment.score = 100
        self.assertEqual(
            self.alignment.format("exonerate"),
            """\
vulgar: AT3G20900.1-SEQ 0 687 + Test1seq 0 621 + 100 G 65 0 M 213 213 M 23 23 M 30 30 M 9 9 M 172 172 M 174 174 G 1 0
""",
        )
        self.assertEqual(
            self.alignment.format("exonerate", "vulgar"),
            """\
vulgar: AT3G20900.1-SEQ 0 687 + Test1seq 0 621 + 100 G 65 0 M 213 213 M 23 23 M 30 30 M 9 9 M 172 172 M 174 174 G 1 0
""",
        )
        self.assertEqual(
            self.alignment.format("exonerate", "cigar"),
            """\
cigar: AT3G20900.1-SEQ 0 687 + Test1seq 0 621 + 100 I 65 M 213 M 23 M 30 M 9 M 172 M 174 I 1
""",
        )

    def test_fasta(self):
        self.assertEqual(
            self.alignment.format("fasta"),
            """\
>Test1seq
-----------------------------------------------------------------AGTTACAATAACTGACGAAGCTAAGTAGGCTACTAATTAACGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGTAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATCGTATTCCGGTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAATAAATTAGCGCCAAAATAATGAAAAAAATAATAACAAACAAAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGCTGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAACGTAAACAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTTCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACGGTCGCTAGAGAAACTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCGTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTT-
>AT3G20900.1-SEQ
ATGAACAAAGTAGCGAGGAAGAACAAAACATCAGGTGAACAAAAAAAAAACTCAATCCACATCAAAGTTACAATAACTGACGAAGCTAAGTAGGCTAGAAATTAAAGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGCAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATAGTTGATTTTTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAAAAAACAAGCGCCAAAATAATGAAAAAAATAATAACAAAAACAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGATGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAAAAAAAAAAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTGCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACAGTTTTTCGAGACCCTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCCTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTAG
""",
        )

    def test_hhr(self):
        self.assertRaisesRegex(
            ValueError,
            "Formatting alignments has not yet been implemented for the hhr format",
            self.alignment.format,
            "hhr",
        )

    def test_maf(self):
        self.alignment.score = 100
        self.assertEqual(
            self.alignment.format("maf"),
            """\
a score=100.000000
s Test1seq        0 621 + 621 -----------------------------------------------------------------AGTTACAATAACTGACGAAGCTAAGTAGGCTACTAATTAACGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGTAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATCGTATTCCGGTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAATAAATTAGCGCCAAAATAATGAAAAAAATAATAACAAACAAAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGCTGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAACGTAAACAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTTCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACGGTCGCTAGAGAAACTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCGTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTT-
s AT3G20900.1-SEQ 0 687 + 687 ATGAACAAAGTAGCGAGGAAGAACAAAACATCAGGTGAACAAAAAAAAAACTCAATCCACATCAAAGTTACAATAACTGACGAAGCTAAGTAGGCTAGAAATTAAAGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGCAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATAGTTGATTTTTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAAAAAACAAGCGCCAAAATAATGAAAAAAATAATAACAAAAACAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGATGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAAAAAAAAAAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTGCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACAGTTTTTCGAGACCCTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCCTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTAG

""",
        )

    def test_mauve(self):
        alignment = self.alignment
        metadata = {"File": "testfile.fa"}
        for index, record in enumerate(alignment.sequences):
            record.id = str(index + 1)
        self.assertEqual(
            alignment.format("mauve", metadata=metadata),
            """\
> 2:1-621 + testfile.fa
-----------------------------------------------------------------AGTTACAATAACTGACGAAGCTAAGTAGGCTACTAATTAACGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGTAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATCGTATTCCGGTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAATAAATTAGCGCCAAAATAATGAAAAAAATAATAACAAACAAAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGCTGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAACGTAAACAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTTCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACGGTCGCTAGAGAAACTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCGTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTT-
> 3:1-687 + testfile.fa
ATGAACAAAGTAGCGAGGAAGAACAAAACATCAGGTGAACAAAAAAAAAACTCAATCCACATCAAAGTTACAATAACTGACGAAGCTAAGTAGGCTAGAAATTAAAGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGCAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATAGTTGATTTTTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAAAAAACAAGCGCCAAAATAATGAAAAAAATAATAACAAAAACAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGATGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAAAAAAAAAAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTGCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACAGTTTTTCGAGACCCTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCCTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTAG
=
""",
        )

    def test_msf(self):
        self.assertRaisesRegex(
            ValueError,
            "Formatting alignments has not yet been implemented for the msf format",
            self.alignment.format,
            "msf",
        )

    def test_nexus(self):
        alignment = self.alignment
        for record in alignment.sequences:
            record.annotations["molecule_type"] = "DNA"
        self.assertEqual(
            self.alignment.format("nexus"),
            """\
#NEXUS
begin data;
dimensions ntax=2 nchar=687;
format datatype=dna missing=? gap=-;
matrix
Test1seq          -----------------------------------------------------------------AGTTACAATAACTGACGAAGCTAAGTAGGCTACTAATTAACGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGTAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATCGTATTCCGGTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAATAAATTAGCGCCAAAATAATGAAAAAAATAATAACAAACAAAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGCTGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAACGTAAACAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTTCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACGGTCGCTAGAGAAACTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCGTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTT-
'AT3G20900.1-SEQ' ATGAACAAAGTAGCGAGGAAGAACAAAACATCAGGTGAACAAAAAAAAAACTCAATCCACATCAAAGTTACAATAACTGACGAAGCTAAGTAGGCTAGAAATTAAAGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGCAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATAGTTGATTTTTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAAAAAACAAGCGCCAAAATAATGAAAAAAATAATAACAAAAACAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGATGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAAAAAAAAAAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTGCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACAGTTTTTCGAGACCCTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCCTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTAG
;
end;
""",
        )

    def test_phylip(self):
        self.assertEqual(
            self.alignment.format("phylip"),
            """\
2 687
Test1seq  -----------------------------------------------------------------AGTTACAATAACTGACGAAGCTAAGTAGGCTACTAATTAACGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGTAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATCGTATTCCGGTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAATAAATTAGCGCCAAAATAATGAAAAAAATAATAACAAACAAAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGCTGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAACGTAAACAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTTCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACGGTCGCTAGAGAAACTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCGTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTT-
AT3G20900.ATGAACAAAGTAGCGAGGAAGAACAAAACATCAGGTGAACAAAAAAAAAACTCAATCCACATCAAAGTTACAATAACTGACGAAGCTAAGTAGGCTAGAAATTAAAGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGCAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATAGTTGATTTTTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAAAAAACAAGCGCCAAAATAATGAAAAAAATAATAACAAAAACAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGATGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAAAAAAAAAAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTGCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACAGTTTTTCGAGACCCTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCCTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTAG
""",
        )

    def test_psl(self):
        self.assertEqual(
            self.alignment.format("psl"),
            """\
589	32	0	0	0	0	0	0	+	AT3G20900.1-SEQ	687	65	686	Test1seq	621	0	621	6	213,23,30,9,172,174,	65,278,301,331,340,512,	0,213,236,266,275,447,
""",
        )
        self.assertEqual(
            self.alignment.format("psl", mask="upper"),
            """\
0	32	589	0	0	0	0	0	+	AT3G20900.1-SEQ	687	65	686	Test1seq	621	0	621	6	213,23,30,9,172,174,	65,278,301,331,340,512,	0,213,236,266,275,447,
""",
        )
        self.assertEqual(
            self.alignment.format("psl", wildcard="A"),
            """\
362	13	0	246	0	0	0	0	+	AT3G20900.1-SEQ	687	65	686	Test1seq	621	0	621	6	213,23,30,9,172,174,	65,278,301,331,340,512,	0,213,236,266,275,447,
""",
        )

    def test_writer_constructor_attribute_error(self):
        with self.assertRaises(AttributeError):
            self.alignment.format("psl", wildcard=1)

    def test_sam(self):
        self.alignment.score = 100
        self.assertEqual(
            self.alignment.format("sam"),
            """\
AT3G20900.1-SEQ	0	Test1seq	1	255	65I213M23M30M9M172M174M1I	*	0	0	ATGAACAAAGTAGCGAGGAAGAACAAAACATCAGGTGAACAAAAAAAAAACTCAATCCACATCAAAGTTACAATAACTGACGAAGCTAAGTAGGCTAGAAATTAAAGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGCAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATAGTTGATTTTTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAAAAAACAAGCGCCAAAATAATGAAAAAAATAATAACAAAAACAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGATGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAAAAAAAAAAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTGCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACAGTTTTTCGAGACCCTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCCTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTAG	*	AS:i:100
""",
        )
        self.assertEqual(
            self.alignment.format("sam", md=True),
            """\
AT3G20900.1-SEQ	0	Test1seq	1	255	65I213M23M30M9M172M174M1I	*	0	0	ATGAACAAAGTAGCGAGGAAGAACAAAACATCAGGTGAACAAAAAAAAAACTCAATCCACATCAAAGTTACAATAACTGACGAAGCTAAGTAGGCTAGAAATTAAAGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGCAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATAGTTGATTTTTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAAAAAACAAGCGCCAAAATAATGAAAAAAATAATAACAAAAACAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGATGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAAAAAAAAAAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTGCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACAGTTTTTCGAGACCCTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCCTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTAG	*	MD:Z:32C0T6C39T53C2A0T0T0C0C0G0G51T3T0T32C1A78C50C0G0T3C43T66G2C0G0C1A4A0A79G44T	AS:i:100
""",
        )

    def test_stockholm(self):
        alignment = self.alignment
        del alignment.column_annotations["state"]
        self.assertEqual(
            self.alignment.format("stockholm"),
            """\
# STOCKHOLM 1.0
#=GF SQ   2
Test1seq                        -----------------------------------------------------------------AGTTACAATAACTGACGAAGCTAAGTAGGCTACTAATTAACGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGTAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATCGTATTCCGGTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAATAAATTAGCGCCAAAATAATGAAAAAAATAATAACAAACAAAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGCTGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAACGTAAACAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTTCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACGGTCGCTAGAGAAACTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCGTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTT-
AT3G20900.1-SEQ                 ATGAACAAAGTAGCGAGGAAGAACAAAACATCAGGTGAACAAAAAAAAAACTCAATCCACATCAAAGTTACAATAACTGACGAAGCTAAGTAGGCTAGAAATTAAAGTCATCAACCTAATACATAGCACTTAGAAAAAAGTGAAGCAAGAAAATATAAAATAATAAAAGGGTGGGTTATCAATTGATAGTGTAAATCATAGTTGATTTTTGATATACCCTACCACAAAAACTCAAACCGACTTGATTCAAATCATCTCAAAAAACAAGCGCCAAAATAATGAAAAAAATAATAACAAAAACAAACAAACCAAAATAAGAAAAAACATTACGCAAAACATAATAATTTACTCTTCGTTATTGTATTAACAAATCAAAGAGATGAATTTTGATCACCTGCTAATACTACTTTCTGTATTGATCCTATATCAAAAAAAAAAAAGATACTAATAATTAACTAAAAGTACGTTCATCGATCGTGTGCGTTGACGAAGAAGAGCTCTATCTCCGGCGGAGCAAAGAAAACGATCTGTCTCCGTCGTAACACACAGTTTTTCGAGACCCTTTGCTTCTTCGGCGCCGGTGGACACGTCAGCATCTCCGGTATCCTAGACTTCTTGGCTTTCGGGGTACAACAACCGCCTGGTGACGTCAGCACCGCTGCTGGGGATGGAGAGGGAACAGAGTAG
//
""",
        )

    def test_tabular(self):
        self.assertRaisesRegex(
            ValueError,
            "Formatting alignments has not yet been implemented for the tabular format",
            self.alignment.format,
            "tabular",
        )


class TestAlignment_pairwise_format(unittest.TestCase):
    def setUp(self):
        aligner = Align.PairwiseAligner("blastn")
        aligner.mode = "local"
        seqA = "AAAAACCCGGGTTTT"
        seqB = "CCCTGGG"
        alignments = aligner.align(seqA, seqB)
        self.assertEqual(len(alignments), 2)
        self.plain_alignments = list(alignments)
        seqA = Seq("AAAAACCCGGGTTTT")
        seqB = Seq("CCCTGGG")
        alignments = aligner.align(seqA, seqB)
        self.assertEqual(len(alignments), 2)
        self.seq_alignments = list(alignments)
        alignments = aligner.align(seqA, seqB)
        alignments = list(alignments)
        for alignment in alignments:
            alignment.sequences[0] = SeqRecord(seqA, id="A", description="sequence A")
            alignment.sequences[1] = SeqRecord(seqB, id="B", description="sequence B")
        self.seqrecord_alignments = alignments

    def test_a2m(self):
        for alignment in self.plain_alignments:
            alignment.column_annotations = {"state": "DDDDDD"}
        for alignment in self.seq_alignments:
            alignment.column_annotations = {"state": "DDDDDD"}
        for alignment in self.seqrecord_alignments:
            alignment.column_annotations = {"state": "DDDDDD"}
        self.check("a2m", self.plain_alignments)
        self.check("a2m", self.seq_alignments)
        self.check(
            "a2m", self.seqrecord_alignments, ("A", "B"), ("sequence A", "sequence B")
        )

    def test_bed(self):
        self.check("bed", self.plain_alignments, ("target", "query"))
        self.check("bed", self.seq_alignments, ("target", "query"))
        self.check("bed", self.seqrecord_alignments, ("A", "B"))

    def test_clustal(self):
        self.check("clustal", self.plain_alignments, ("sequence_0", "sequence_1"))
        self.check("clustal", self.seq_alignments, ("sequence_0", "sequence_1"))
        self.check("clustal", self.seqrecord_alignments, ("A", "B"))

    def test_exonerate(self):
        self.check("exonerate", self.plain_alignments, ("target", "query"))
        self.check("exonerate", self.seq_alignments, ("target", "query"))
        self.check("exonerate", self.seqrecord_alignments, ("A", "B"))

    def test_fasta(self):
        self.check("fasta", self.plain_alignments)
        self.check("fasta", self.seq_alignments)
        self.check(
            "fasta", self.seqrecord_alignments, ("A", "B"), ("sequence A", "sequence B")
        )

    def test_maf(self):
        self.check("maf", self.plain_alignments, ("sequence_0", "sequence_1"))
        self.check("maf", self.seq_alignments, ("sequence_0", "sequence_1"))
        self.check("maf", self.seqrecord_alignments, ("A", "B"))

    def test_phylip(self):
        self.check("phylip", self.plain_alignments)
        self.check("phylip", self.seq_alignments)
        self.check("phylip", self.seqrecord_alignments, ("A", "B"))

    def test_psl(self):
        self.check("psl", self.plain_alignments, ("target", "query"))
        self.check("psl", self.seq_alignments, ("target", "query"))
        self.check("psl", self.seqrecord_alignments, ("A", "B"))

    def test_sam(self):
        self.check("sam", self.plain_alignments, ("target", "query"))
        self.check("sam", self.seq_alignments, ("target", "query"))
        self.check("sam", self.seqrecord_alignments, ("A", "B"))

    def check(self, fmt, alignments, ids=("", ""), descriptions=("", "")):
        stream = StringIO()
        Align.write(alignments[0], stream, fmt)
        stream.seek(0)
        alignment = Align.read(stream, fmt)
        self.assertEqual(alignment.sequences[0].id, ids[0])
        self.assertEqual(alignment.sequences[1].id, ids[1])
        self.assertEqual(alignment.sequences[0].description, descriptions[0])
        self.assertEqual(alignment.sequences[1].description, descriptions[1])


class TestAlign_out_of_order(unittest.TestCase):
    seq1 = "AACCCAAAACCAAAAATTTAAATTTTAAA"
    seq2 = "TGTTTTTCCCCC"
    coordinates = np.array([[16, 19, 22, 26, 2, 5, 9, 11], [0, 3, 3, 7, 7, 10, 10, 12]])
    forward_alignment = Align.Alignment([seq1, seq2], coordinates)
    coordinates = np.array(
        [[13, 10, 7, 3, 27, 24, 20, 18], [0, 3, 3, 7, 7, 10, 10, 12]]
    )
    reverse_alignment = Align.Alignment([reverse_complement(seq1), seq2], coordinates)
    # fmt: off
    coordinates = np.array(
        [
            [16, 19, 22, 26, 2,  2,  5,  9, 11],
            [13, 10,  7,  3, 3, 27, 24, 20, 18],
            [ 0,  3,  3,  7, 7,  7, 10, 10, 12],
        ]
    )
    # fmt: on
    multiple_alignment = Align.Alignment(
        [seq1, reverse_complement(seq1), seq2], coordinates
    )
    del seq1
    del seq2
    del coordinates
    forward_array = np.array(forward_alignment, "U")
    reverse_array = np.array(reverse_alignment, "U")
    multiple_array = np.array(multiple_alignment, "U")

    def test_array(self):
        alignments = (self.forward_alignment, self.reverse_alignment)
        arrays = (self.forward_array, self.reverse_array)
        for alignment, a in zip(alignments, arrays):
            self.assertEqual(alignment.shape, (2, 19))
            self.assertTrue(
                np.array_equal(
                    a,
                    # fmt: off
np.array([['T', 'T', 'T', 'A', 'A', 'A', 'T', 'T', 'T', 'T', 'C', 'C', 'C', 'A', 'A', 'A', 'A', 'C', 'C'],
             ['T', 'G', 'T', '-', '-', '-', 'T', 'T', 'T', 'T', 'C', 'C', 'C', '-', '-', '-', '-', 'C', 'C']],
            dtype='U')
                    # fmt: on
                )
            )
        self.assertEqual(self.multiple_alignment.shape, (3, 19))
        self.assertTrue(
            np.array_equal(
                self.multiple_array,
                # fmt: off
np.array([['T', 'T', 'T', 'A', 'A', 'A', 'T', 'T', 'T', 'T', 'C', 'C', 'C', 'A', 'A', 'A', 'A', 'C', 'C'],
             ['T', 'T', 'T', 'A', 'A', 'A', 'T', 'T', 'T', 'T', 'C', 'C', 'C', 'A', 'A', 'A', 'A', 'C', 'C'],
             ['T', 'G', 'T', '-', '-', '-', 'T', 'T', 'T', 'T', 'C', 'C', 'C', '-', '-', '-', '-', 'C', 'C']],
            dtype='U')
                # fmt: on
            )
        )

    def test_row(self):
        alignments = (self.forward_alignment, self.reverse_alignment)
        arrays = (self.forward_array, self.reverse_array)
        for alignment, a in zip(alignments, arrays):
            n = len(alignment)
            for i in range(n):
                s = "".join(a[i, :])
                self.assertEqual(alignment[i], s)
            for i in range(-n, 0):
                s = "".join(a[i, :])
                self.assertEqual(alignment[i], s)
        alignment = self.multiple_alignment
        a = self.multiple_array
        n = len(alignment)
        for i in range(n):
            s = "".join(a[i, :])
            self.assertEqual(alignment[i], s)
        for i in range(-n, 0):
            s = "".join(a[i, :])
            self.assertEqual(alignment[i], s)

    def test_row_col(self):
        alignments = (self.forward_alignment, self.reverse_alignment)
        arrays = (self.forward_array, self.reverse_array)
        for alignment, a in zip(alignments, arrays):
            n, m = alignment.shape
            for i in range(n):
                for j in range(m):
                    self.assertEqual(alignment[i, j], a[i, j])
                for j in range(-m, 0):
                    self.assertEqual(alignment[i, j], a[i, j])
        alignment = self.multiple_alignment
        a = self.multiple_array
        n, m = alignment.shape
        for i in range(n):
            for j in range(m):
                self.assertEqual(alignment[i, j], a[i, j])
            for j in range(-m, 0):
                self.assertEqual(alignment[i, j], a[i, j])

    def test_row_slice(self):
        alignments = (self.forward_alignment, self.reverse_alignment)
        arrays = (self.forward_array, self.reverse_array)
        for alignment, a in zip(alignments, arrays):
            n, m = alignment.shape
            for i in range(n):
                s = "".join(a[i, :])
                for j in range(m):
                    self.assertEqual(alignment[i, j:], s[j:])
                for j in range(-m, 0):
                    self.assertEqual(alignment[i, j:], s[j:])
                for j in range(m):
                    self.assertEqual(alignment[i, j:-1], s[j:-1])
                for j in range(-m, 0):
                    self.assertEqual(alignment[i, j:-1], s[j:-1])
        alignment = self.multiple_alignment
        a = self.multiple_array
        n, m = alignment.shape
        for i in range(n):
            s = "".join(a[i, :])
            for j in range(m):
                self.assertEqual(alignment[i, j:], s[j:])
            for j in range(-m, 0):
                self.assertEqual(alignment[i, j:], s[j:])
            for j in range(m):
                self.assertEqual(alignment[i, j:-1], s[j:-1])
            for j in range(-m, 0):
                self.assertEqual(alignment[i, j:-1], s[j:-1])

    def test_row_iterable(self):
        alignments = (self.forward_alignment, self.reverse_alignment)
        arrays = (self.forward_array, self.reverse_array)
        for alignment, a in zip(alignments, arrays):
            n = len(alignment)
            for i in range(n):
                jj = (1, 2, 6, 8)
                s = "".join([a[i, j] for j in jj])
                self.assertEqual(alignment[i, jj], s)
                jj = (3, 3, 2, 7)
                s = "".join([a[i, j] for j in jj])
                self.assertEqual(alignment[i, jj], s)
        alignment = self.multiple_alignment
        a = self.multiple_array
        n = len(alignment)
        for i in range(n):
            jj = (1, 2, 6, 8)
            s = "".join([a[i, j] for j in jj])
            self.assertEqual(alignment[i, jj], s)
            jj = (3, 3, 2, 7)
            s = "".join([a[i, j] for j in jj])
            self.assertEqual(alignment[i, jj], s)

    def test_rows_col(self):
        alignments = (self.forward_alignment, self.reverse_alignment)
        arrays = (self.forward_array, self.reverse_array)
        for alignment, a in zip(alignments, arrays):
            n, m = alignment.shape
            for j in range(m):
                s = "".join(a[:, j])
                self.assertEqual(alignment[:, j], s)
            for j in range(-m, 0):
                s = "".join(a[:, j])
                self.assertEqual(alignment[:, j], s)
        alignment = self.multiple_alignment
        a = self.multiple_array
        n, m = alignment.shape
        for j in range(m):
            s = "".join(a[:, j])
            self.assertEqual(alignment[:, j], s)
        for j in range(-m, 0):
            s = "".join(a[:, j])
            self.assertEqual(alignment[:, j], s)

    def test_rows_cols(self):
        alignment = self.forward_alignment[:, 1:]
        self.assertEqual(
            str(alignment),
            """\
target           17 TTAAATTTT 26
                  0 .|---||||
query             1 GT---TTTT 7

target            2 CCCAAAACC 11
                  9 |||----|| 18
query             7 CCC----CC 12
""",
        )
        alignment = self.forward_alignment[:, :-1]
        self.assertEqual(
            str(alignment),
            """\
target           16 TTTAAATTTT 26
                  0 |.|---||||
query             0 TGT---TTTT 7

target            2 CCCAAAAC 10
                 10 |||----| 18
query             7 CCC----C 11
""",
        )
        alignment = self.forward_alignment[:, 2:-2]
        self.assertEqual(
            str(alignment),
            """\
target           18 TAAATTTT 26
                  0 |---||||
query             2 T---TTTT 7

target            2 CCCAAAA  9
                  8 |||---- 15
query             7 CCC---- 10
""",
        )
        alignment = self.reverse_alignment[:, 1:]
        self.assertEqual(
            str(alignment),
            """\
target           12 TTAAATTTT 3
                  0 .|---||||
query             1 GT---TTTT 7

target           27 CCCAAAACC 18
                  9 |||----|| 18
query             7 CCC----CC 12
""",
        )
        alignment = self.reverse_alignment[:, :-1]
        self.assertEqual(
            str(alignment),
            """\
target           13 TTTAAATTTT 3
                  0 |.|---||||
query             0 TGT---TTTT 7

target           27 CCCAAAAC 19
                 10 |||----| 18
query             7 CCC----C 11
""",
        )
        alignment = self.reverse_alignment[:, 2:-2]
        self.assertEqual(
            str(alignment),
            """\
target           11 TAAATTTT 3
                  0 |---||||
query             2 T---TTTT 7

target           27 CCCAAAA 20
                  8 |||---- 15
query             7 CCC---- 10
""",
        )

    def test_aligned(self):
        self.assertTrue(
            np.array_equal(
                self.forward_alignment.aligned,
                # fmt: off
                np.array([[[16, 19],
                              [22, 26],
                              [ 2,  5],
                              [ 9, 11]],

                             [[ 0,  3],
                              [ 3,  7],
                              [ 7, 10],
                              [10, 12]]])
                # fmt: on
            )
        )
        self.assertTrue(
            np.array_equal(
                self.reverse_alignment.aligned,
                # fmt: off
                np.array([[[13, 10],
                              [ 7,  3],
                              [27, 24],
                              [20, 18]],

                             [[ 0,  3],
                              [ 3,  7],
                              [ 7, 10],
                              [10, 12]]])
                # fmt: on
            )
        )

    def test_indices(self):
        indices = self.forward_alignment.indices
        self.assertTrue(
            np.array_equal(
                indices,
                # fmt: off
                np.array([[16, 17, 18, 19, 20, 21, 22, 23, 24, 25,  2,  3,  4,  5,  6,  7, 8,  9, 10],
                             [ 0,  1,  2, -1, -1, -1,  3,  4,  5,  6,  7,  8,  9, -1, -1, -1, -1, 10, 11]])
                # fmt: on
            )
        )
        inverse_indices = self.forward_alignment.inverse_indices
        self.assertEqual(len(inverse_indices), 2)
        self.assertTrue(
            np.array_equal(
                inverse_indices[0],
                # fmt: off
                np.array([-1, -1, 10, 11, 12, 13, 14, 15, 16, 17, 18, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1, -1, -1]),
                # fmt: on
            )
        )
        self.assertTrue(
            np.array_equal(
                inverse_indices[1],
                np.array([0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 17, 18]),
            )
        )
        indices = self.reverse_alignment.indices
        self.assertTrue(
            np.array_equal(
                indices,
                # fmt: off
                np.array([[12, 11, 10,  9,  8,  7,  6,  5,  4,  3, 26, 25, 24, 23, 22, 21, 20, 19, 18],
                             [ 0,  1,  2, -1, -1, -1,  3,  4,  5,  6,  7,  8,  9, -1, -1, -1, -1, 10, 11]])
                # fmt: on
            )
        )
        inverse_indices = self.reverse_alignment.inverse_indices
        self.assertEqual(len(inverse_indices), 2)
        self.assertTrue(
            np.array_equal(
                inverse_indices[0],
                # fmt: off
                np.array([-1, -1, -1, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1, -1, 18, 17, 16, 15, 14, 13, 12, 11, 10, -1, -1]),
                # fmt: on
            )
        )
        self.assertTrue(
            np.array_equal(
                inverse_indices[1],
                np.array([0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 17, 18]),
            )
        )
        indices = self.multiple_alignment.indices
        self.assertTrue(
            np.array_equal(
                indices,
                # fmt: off
                np.array([[16, 17, 18, 19, 20, 21, 22, 23, 24, 25,  2,  3,  4,  5,  6,  7,  8,  9, 10],
                             [12, 11, 10,  9,  8,  7,  6,  5,  4,  3, 26, 25, 24, 23, 22, 21, 20, 19, 18],
                             [ 0,  1,  2, -1, -1, -1,  3,  4,  5,  6,  7,  8,  9, -1, -1, -1, -1, 10, 11]])
                # fmt: on
            )
        )
        inverse_indices = self.multiple_alignment.inverse_indices
        self.assertEqual(len(inverse_indices), 3)
        self.assertTrue(
            np.array_equal(
                inverse_indices[0],
                # fmt: off
                np.array([-1, -1, 10, 11, 12, 13, 14, 15, 16, 17, 18, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1, -1, -1])
                # fmt: on
            )
        )
        self.assertTrue(
            np.array_equal(
                inverse_indices[1],
                # fmt: off
                np.array([-1, -1, -1, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1, -1, 18, 17, 16, 15, 14, 13, 12, 11, 10, -1, -1]),
                # fmt: on
            )
        )
        self.assertTrue(
            np.array_equal(
                inverse_indices[2],
                np.array([0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 17, 18]),
            )
        )

    def test_substitutions(self):
        for alignment in (self.forward_alignment, self.reverse_alignment):
            self.assertEqual(
                str(alignment.substitutions),
                """\
    A   C   G   T
A 0.0 0.0 0.0 0.0
C 0.0 5.0 0.0 0.0
G 0.0 0.0 0.0 0.0
T 0.0 0.0 1.0 6.0
""",
            )
        self.assertEqual(
            str(self.multiple_alignment.substitutions),
            """\
    A    C   G    T
A 7.0  0.0 0.0  0.0
C 0.0 15.0 0.0  0.0
G 0.0  0.0 0.0  0.0
T 0.0  0.0 2.0 19.0
""",
        )

    def test_str(self):
        self.assertEqual(
            str(self.forward_alignment),
            """\
target           16 TTTAAATTTT 26
                  0 |.|---||||
query             0 TGT---TTTT 7

target            2 CCCAAAACC 11
                 10 |||----|| 19
query             7 CCC----CC 12
""",
        )
        self.assertEqual(
            str(self.reverse_alignment),
            """\
target           13 TTTAAATTTT 3
                  0 |.|---||||
query             0 TGT---TTTT 7

target           27 CCCAAAACC 18
                 10 |||----|| 19
query             7 CCC----CC 12
""",
        )
        self.assertEqual(
            str(self.multiple_alignment),
            """\
                 16 TTTAAATTTT 26 2
                 13 TTTAAATTTT 3 3
                  0 TGT---TTTT 7 7

                  2 CCCAAAACC 11
                 27 CCCAAAACC 18
                  7 CCC----CC 12
""",
        )


class TestAlign_nucleotide_protein_str(unittest.TestCase):
    s1 = "ATGCGGAGCTTTCGAGCGACGTTTGGCTTTGACGACGGA" * 6
    s2 = "ATGCGGAGCCGAGCGACGTTTACGGCTTTGACGACGGA" * 6
    t1 = translate(s1)

    aligner = Align.PairwiseAligner("blastn")
    alignments = aligner.align(s1, s2)
    alignment = next(alignments)
    del aligner

    def test_nucleotide_nucleotide_str(self):
        self.assertEqual(len(self.alignments), 1)
        self.assertEqual(
            str(self.alignment),
            """\
target            0 ATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGACGACGGAATGCGGAGCTTTCGAGCGA
                  0 |||||||||---||||||||||||--||||||||||||||||||||||||---|||||||
query             0 ATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGA

target           58 CGTTT--GGCTTTGACGACGGAATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGACGAC
                 60 |||||--||||||||||||||||||||||||---||||||||||||--||||||||||||
query            54 CGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGAC

target          114 GGAATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGACGACGGAATGCGGAGCTTTCGAG
                120 ||||||||||||---||||||||||||--||||||||||||||||||||||||---||||
query           111 GGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAG

target          172 CGACGTTT--GGCTTTGACGACGGAATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGAC
                180 ||||||||--||||||||||||||||||||||||---||||||||||||--|||||||||
query           165 CGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGAC

target          228 GACGGA 234
                240 |||||| 246
query           222 GACGGA 228
""",
        )

    def test_protein_nucleotide_str(self):
        coordinates_s1, coordinates_s2 = self.alignment.coordinates
        coordinates_t1 = coordinates_s1 // 3
        sequences = [self.t1, self.s1]
        coordinates = np.array([coordinates_t1, coordinates_s1])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
target            0 M  R  S  F  R  A  T  F  G  F  D  D  G  M  R  S  F  R  A  T  
query             0 ATGCGGAGCTTTCGAGCGACGTTTGGCTTTGACGACGGAATGCGGAGCTTTCGAGCGACG

target           20 F  G  F  D  D  G  M  R  S  F  R  A  T  F  G  F  D  D  G  M  
query            60 TTTGGCTTTGACGACGGAATGCGGAGCTTTCGAGCGACGTTTGGCTTTGACGACGGAATG

target           40 R  S  F  R  A  T  F  G  F  D  D  G  M  R  S  F  R  A  T  F  
query           120 CGGAGCTTTCGAGCGACGTTTGGCTTTGACGACGGAATGCGGAGCTTTCGAGCGACGTTT

target           60 G  F  D  D  G  M  R  S  F  R  A  T  F  G  F  D  D  G    78
query           180 GGCTTTGACGACGGAATGCGGAGCTTTCGAGCGACGTTTGGCTTTGACGACGGA 234
""",
        )
        sequences = [self.t1, self.s2]
        coordinates = np.array([coordinates_t1, coordinates_s2])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
target            0 M  R  S  F  R  A  T  F  --G  F  D  D  G  M  R  S  F  R  A  T
query             0 ATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGA

target           20   F  --G  F  D  D  G  M  R  S  F  R  A  T  F  --G  F  D  D  
query            54 CGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGAC

target           38 G  M  R  S  F  R  A  T  F  --G  F  D  D  G  M  R  S  F  R  A
query           111 GGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAG

target           58   T  F  --G  F  D  D  G  M  R  S  F  R  A  T  F  --G  F  D  
query           165 CGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGAC

target           76 D  G    78
query           222 GACGGA 228
""",
        )
        sequences = [self.t1, self.s1, self.s2]
        coordinates = np.array([coordinates_t1, coordinates_s1, coordinates_s2])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
                  0 M  R  S  F  R  A  T  F  --G  F  D  D  G  M  R  S  F  R  A  T
                  0 ATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGACGACGGAATGCGGAGCTTTCGAGCGA
                  0 ATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGA

                 20   F  --G  F  D  D  G  M  R  S  F  R  A  T  F  --G  F  D  D  
                 58 CGTTT--GGCTTTGACGACGGAATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGACGAC
                 54 CGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGAC

                 38 G  M  R  S  F  R  A  T  F  --G  F  D  D  G  M  R  S  F  R  A
                114 GGAATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGACGACGGAATGCGGAGCTTTCGAG
                111 GGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAG

                 58   T  F  --G  F  D  D  G  M  R  S  F  R  A  T  F  --G  F  D  
                172 CGACGTTT--GGCTTTGACGACGGAATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGAC
                165 CGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGAC

                 76 D  G    78
                228 GACGGA 234
                222 GACGGA 228
""",
        )

    def test_protein_nucleotide_many_str(self):
        t = "MMA"
        s = "ATGATGGCC"
        sequences = [t, s]
        coordinates = np.array([[0, 3], [0, 9]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
target            0 M  M  A   3
query             0 ATGATGGCC 9
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "ATGATGGCC")
        sequences = [t, t, s]
        coordinates = np.array([[0, 3], [0, 3], [0, 9]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
                  0 M  M  A   3
                  0 M  M  A   3
                  0 ATGATGGCC 9
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "MMA")
        self.assertEqual(alignment[2], "ATGATGGCC")
        sequences = [t, t, s, s]
        coordinates = np.array([[0, 3], [0, 3], [0, 9], [0, 9]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
                  0 M  M  A   3
                  0 M  M  A   3
                  0 ATGATGGCC 9
                  0 ATGATGGCC 9
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "MMA")
        self.assertEqual(alignment[2], "ATGATGGCC")
        self.assertEqual(alignment[3], "ATGATGGCC")
        s = "ATGATGCC"
        sequences = [t, s]
        coordinates = np.array([[0, 2, 2, 3], [0, 6, 5, 8]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
target            0 M  M   2
query             0 ATGATG 6

target            2 A   3
query             5 GCC 8
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "ATGATGGCC")
        sequences = [t, t, s]
        coordinates = np.array([[0, 2, 2, 3], [0, 2, 2, 3], [0, 6, 5, 8]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
                  0 M  M   2
                  0 M  M   2
                  0 ATGATG 6

                  2 A   3
                  2 A   3
                  5 GCC 8
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "MMA")
        self.assertEqual(alignment[2], "ATGATGGCC")
        sequences = [t, s, s]
        coordinates = np.array([[0, 2, 2, 3], [0, 6, 5, 8], [0, 6, 5, 8]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
                  0 M  M   2
                  0 ATGATG 6
                  0 ATGATG 6

                  2 A   3
                  5 GCC 8
                  5 GCC 8
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "ATGATGGCC")
        self.assertEqual(alignment[2], "ATGATGGCC")
        sequences = [t, t, s, s]
        coordinates = np.array([[0, 2, 2, 3], [0, 2, 2, 3], [0, 6, 5, 8], [0, 6, 5, 8]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
                  0 M  M   2
                  0 M  M   2
                  0 ATGATG 6
                  0 ATGATG 6

                  2 A   3
                  2 A   3
                  5 GCC 8
                  5 GCC 8
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "MMA")
        self.assertEqual(alignment[2], "ATGATGGCC")
        self.assertEqual(alignment[3], "ATGATGGCC")
        t = "MMA"
        s = "GGCCATCAT"
        sequences = [t, s]
        coordinates = np.array([[0, 3], [9, 0]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
target            0 M  M  A   3
query             9 ATGATGGCC 0
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "ATGATGGCC")
        sequences = [t, t, s]
        coordinates = np.array([[0, 3], [0, 3], [9, 0]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
                  0 M  M  A   3
                  0 M  M  A   3
                  9 ATGATGGCC 0
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "MMA")
        self.assertEqual(alignment[2], "ATGATGGCC")
        sequences = [t, t, s, s]
        coordinates = np.array([[0, 3], [0, 3], [9, 0], [9, 0]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
                  0 M  M  A   3
                  0 M  M  A   3
                  9 ATGATGGCC 0
                  9 ATGATGGCC 0
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "MMA")
        self.assertEqual(alignment[2], "ATGATGGCC")
        self.assertEqual(alignment[3], "ATGATGGCC")
        s = "GGCATCAT"
        sequences = [t, s]
        coordinates = np.array([[0, 2, 2, 3], [8, 2, 3, 0]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
target            0 M  M   2
query             8 ATGATG 2

target            2 A   3
query             3 GCC 0
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "ATGATGGCC")
        sequences = [t, t, s]
        coordinates = np.array([[0, 2, 2, 3], [0, 2, 2, 3], [8, 2, 3, 0]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
                  0 M  M   2
                  0 M  M   2
                  8 ATGATG 2

                  2 A   3
                  2 A   3
                  3 GCC 0
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "MMA")
        self.assertEqual(alignment[2], "ATGATGGCC")
        sequences = [t, s, s]
        coordinates = np.array([[0, 2, 2, 3], [8, 2, 3, 0], [8, 2, 3, 0]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
                  0 M  M   2
                  8 ATGATG 2
                  8 ATGATG 2

                  2 A   3
                  3 GCC 0
                  3 GCC 0
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "ATGATGGCC")
        self.assertEqual(alignment[2], "ATGATGGCC")
        sequences = [t, t, s, s]
        coordinates = np.array([[0, 2, 2, 3], [0, 2, 2, 3], [8, 2, 3, 0], [8, 2, 3, 0]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            str(alignment),
            """\
                  0 M  M   2
                  0 M  M   2
                  8 ATGATG 2
                  8 ATGATG 2

                  2 A   3
                  2 A   3
                  3 GCC 0
                  3 GCC 0
""",
        )
        self.assertEqual(alignment[0], "MMA")
        self.assertEqual(alignment[1], "MMA")
        self.assertEqual(alignment[2], "ATGATGGCC")
        self.assertEqual(alignment[3], "ATGATGGCC")


class TestAlign_line_width(unittest.TestCase):
    """Test the line_width keyword of Alignment.format (issue #5035)."""

    s1 = "ATGCGGAGCTTTCGAGCGACGTTTGGCTTTGACGACGGA" * 6
    s2 = "ATGCGGAGCCGAGCGACGTTTACGGCTTTGACGACGGA" * 6
    t1 = translate(s1)

    aligner = Align.PairwiseAligner("blastn")
    alignment = next(aligner.align(s1, s2))
    del aligner

    def test_default_unchanged(self):
        text = str(self.alignment)
        self.assertEqual(self.alignment.format(""), text)
        self.assertEqual(self.alignment.format("", line_width=80), text)
        self.assertEqual(max(len(line) for line in text.splitlines()), 80)

    def test_nucleotide_nucleotide(self):
        self.assertEqual(
            self.alignment.format("", line_width=140),
            """\
target            0 ATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGACGACGGAATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGACGACGGAATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGACGAC
                  0 |||||||||---||||||||||||--||||||||||||||||||||||||---||||||||||||--||||||||||||||||||||||||---||||||||||||--||||||||||||
query             0 ATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGAC

target          114 GGAATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGACGACGGAATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGACGACGGAATGCGGAGCTTTCGAGCGACGTTT--GGCTTTGAC
                120 ||||||||||||---||||||||||||--||||||||||||||||||||||||---||||||||||||--||||||||||||||||||||||||---||||||||||||--|||||||||
query           111 GGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGAC

target          228 GACGGA 234
                240 |||||| 246
query           222 GACGGA 228
""",
        )
        # Wide enough for the whole alignment on one block:
        text = self.alignment.format("", line_width=1000)
        lines = text.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].endswith(" 234"))
        self.assertTrue(lines[1].endswith(" 246"))
        self.assertTrue(lines[2].endswith(" 228"))
        # Narrow lines; the scoring keyword still works alongside line_width:
        text = self.alignment.format(
            "", scoring=Align.PairwiseAligner("blastn"), line_width=30
        )
        self.assertEqual(
            text.splitlines()[:7],
            [
                "target            0 ATGCGGAGCT",
                "                  0 |||||||||-",
                "query             0 ATGCGGAGC-",
                "",
                "target           10 TTCGAGCGAC",
                "                 10 --||||||||",
                "query             9 --CGAGCGAC",
            ],
        )

    def test_protein_nucleotide(self):
        coordinates_s1, coordinates_s2 = self.alignment.coordinates
        coordinates = np.array([coordinates_s1 // 3, coordinates_s2])
        alignment = Align.Alignment([self.t1, self.s2], coordinates)
        self.assertEqual(alignment.format("", line_width=80), str(alignment))
        # The protein rows end in the two spaces padding their last codon.
        self.assertEqual(
            alignment.format("", line_width=140).split("\n"),
            [
                "target            0 M  R  S  F  R  A  T  F  --G  F  D  D  G  M  R  S  F  R  A  T  F  --G  F  D  D  G  M  R  S  F  R  A  T  F  --G  F  D  D  ",
                "query             0 ATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGAC",
                "",
                "target           38 G  M  R  S  F  R  A  T  F  --G  F  D  D  G  M  R  S  F  R  A  T  F  --G  F  D  D  G  M  R  S  F  R  A  T  F  --G  F  D  ",
                "query           111 GGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGACGACGGAATGCGGAGC---CGAGCGACGTTTACGGCTTTGAC",
                "",
                "target           76 D  G    78",
                "query           222 GACGGA 228",
                "",
            ],
        )

    def test_protein_nucleotide_split_codon(self):
        # A width whose sequence columns are not a multiple of three wraps
        # inside a codon; the protein coordinates must not drift.
        alignment = Align.Alignment(
            ["M" * 100, "ATG" * 100], np.array([[0, 100], [0, 300]])
        )
        text = alignment.format("", line_width=120)
        starts = [
            int(line.split()[1])
            for line in text.splitlines()
            if line.startswith("target")
        ]
        self.assertEqual(starts, [0, 34, 67, 100])
        starts = [
            int(line[10:20])
            for line in alignment.format("", line_width=21).splitlines()
            if line.startswith("target")
        ]
        # Column i shows nucleotide i, so the residue count rounds up; the
        # blocks after those 300 hold only the end coordinates.
        self.assertEqual(starts[:300], [-(i // -3) for i in range(300)])
        self.assertEqual(set(starts[300:]), {100})
        # On the reverse strand as well:
        alignment = Align.Alignment(
            ["M" * 100, "CAT" * 100], np.array([[0, 100], [300, 0]])
        )
        starts = [
            int(line.split()[1])
            for line in alignment.format("", line_width=120).splitlines()
            if line.startswith("target")
        ]
        self.assertEqual(starts, [0, 34, 67, 100])

    def test_multiple(self):
        sequences = [self.s1[:70], self.s1[:70], self.s1[:70]]
        coordinates = np.array([[0, 70], [0, 70], [0, 70]])
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(
            alignment.format("", line_width=50),
            """\
                  0 ATGCGGAGCTTTCGAGCGACGTTTGGCTTT
                  0 ATGCGGAGCTTTCGAGCGACGTTTGGCTTT
                  0 ATGCGGAGCTTTCGAGCGACGTTTGGCTTT

                 30 GACGACGGAATGCGGAGCTTTCGAGCGACG
                 30 GACGACGGAATGCGGAGCTTTCGAGCGACG
                 30 GACGACGGAATGCGGAGCTTTCGAGCGACG

                 60 TTTGGCTTTG 70
                 60 TTTGGCTTTG 70
                 60 TTTGGCTTTG 70
""",
        )

    def test_smallest_width(self):
        text = self.alignment.format("", line_width=21)
        lines = text.splitlines()
        self.assertEqual(
            lines[:3],
            ["target            0 A", "                  0 |", "query             0 A"],
        )
        self.assertTrue(all(len(line) <= 21 for line in lines))

    def test_invalid_width(self):
        for width in (-1, 0, 1, 20):
            with self.assertRaisesRegex(ValueError, "line_width must be at least 21"):
                self.alignment.format("", line_width=width)
        for width in (80.0, "80", True, None):
            with self.assertRaisesRegex(TypeError, "line_width must be an integer"):
                self.alignment.format("", line_width=width)

    def test_file_format(self):
        # line_width belongs to the human-readable format only; a file format
        # writer rejects it rather than ignoring it.
        with self.assertRaises(TypeError):
            self.alignment.format("fasta", line_width=60)

    def test_unknown_arguments(self):
        # A misspelt keyword, or a stray positional argument, raises instead
        # of silently giving the default 80-column output.
        with self.assertRaisesRegex(TypeError, "'line_widht'"):
            self.alignment.format("", line_widht=120)
        with self.assertRaisesRegex(TypeError, "positional argument"):
            self.alignment.format("", 120)
        matrix = Align.substitution_matrices.load("BLOSUM62")
        self.assertEqual(
            self.alignment.format("", matrix), self.alignment.format("", scoring=matrix)
        )


class TestAlign_long_gap_str(unittest.TestCase):
    """Test printing an alignment with a long gap."""

    def test_pairwise_long_gap(self):
        # A read aligned across an intron of a reference given without its
        # sequence, as a SAM line with CIGAR 1M150N1M parses to. The gap
        # spans three lines and ends within the last one. test_long_gap_time
        # below checks the time taken to print a long gap.
        gap = 150
        target = Seq({0: "A", gap + 1: "C"}, length=gap + 2)
        query = Seq("AC")
        coordinates = np.array([[0, 1, gap + 1, gap + 2], [0, 1, 1, 2]])
        alignment = Align.Alignment([target, query], coordinates)
        self.assertEqual(
            str(alignment),
            "target            0 A" + "?" * 59 + "\n"
            "                  0 |" + "-" * 59 + "\n"
            "query             0 A" + "-" * 59 + "\n"
            "\n"
            "target           60 " + "?" * 60 + "\n"
            "                 60 " + "-" * 60 + "\n"
            "query             1 " + "-" * 60 + "\n"
            "\n"
            "target          120 " + "?" * 31 + "C 152\n"
            "                120 " + "-" * 31 + "| 152\n"
            "query             1 " + "-" * 31 + "C   2\n",
        )

    def test_long_gap_time(self):
        # Three rows across a 15 Mb gap. Printing each line of a segment used
        # to copy the rest of the segment, in time quadratic in its length:
        # about 5 TB of copying here, where a 4 Mb gap took 20 s. Printing
        # now takes about a second. Print in a child process, which a
        # timeout can stop.
        code = """\
import numpy as np
from Bio.Align import Alignment
from Bio.Seq import Seq
gap = 15000000
target = Seq({0: "A", gap + 1: "C"}, length=gap + 2)
coordinates = np.array([[0, 1, gap + 1, gap + 2], [0, 1, 1, 2], [0, 1, 1, 2]])
alignment = Alignment([target, Seq("AC"), Seq("AC")], coordinates)
text = str(alignment)
print(len(text), text.count("\\n"))
print(text[:81], end="")
print(text[-96:], end="")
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
            self.fail("Printing a 15 Mb gap took over 60 seconds")
        self.assertEqual(result.returncode, 0, result.stderr)
        # The size of the text, its number of lines, its first line, and the
        # three lines of its last block.
        self.assertEqual(
            result.stdout,
            "61000096 1000003\n"
            "                  0 A" + "?" * 59 + "\n"
            "           15000000 ?C 15000002\n"
            "                  1 -C        2\n"
            "                  1 -C        2\n",
        )


class TestAlign_mapall(unittest.TestCase):
    def test_mapall(self):
        assemblies = (
            ("panTro5", "panTro6"),
            ("hg19", "hg38"),
            ("rheMac8", "rheMac10"),
            ("calJac3", "calJac4"),
            ("mm10", "mm39"),
            ("rn6", "rn7"),
        )
        alignments = []
        records = []
        for old_assembly, new_assembly in assemblies:
            new_assembly_capitalized = new_assembly[0].upper() + new_assembly[1:]
            filename = f"{old_assembly}To{new_assembly_capitalized}.chain"
            path = support.DATA / "Blat" / filename
            alignment = Align.read(path, "chain")
            alignments.append(alignment)
            filename = f"{new_assembly}.fa"
            path = support.DATA / "Align" / filename
            record = SeqIO.read(path, "fasta")
            chromosome, location = record.id.split(":")
            start, end = location.split("-")
            start = int(start)
            end = int(end)
            data = {start: str(record.seq)}
            length = len(alignment.query)
            seq = Seq(data, length=length)
            name = f"{new_assembly}.{chromosome}"
            record = SeqRecord(seq, id=name)
            records.append(record)
        path = support.DATA / "Blat" / "panTro5.maf"
        alignment = Align.read(path, "maf")
        self.assertEqual(
            str(alignment),
            """\
panTro5.c 133922962 ---ACTAGTTA--CA----GTAACAGAAAATAAAATTTAAATAGAAACTTAAAggcc
hg19.chr1 155784573 ---ACTAGTTA--CA----GTAACAGAAAATAAAATTTAAATAGAAACTTAAAggcc
rheMac8.c 130383910 ---ACTAGTTA--CA----GTAACAGAAAATAAAATTTAAATAGAAACTTAAAggcc
calJac3.c   9790455 ---ACTAGTTA--CA----GTAACAGAAAATAAAATTTAAATAGAAGCTTAAAggct
mm10.chr3  88858039 TATAATAATTGTATATGTCACAGAAAAAAATGAATTTTCAAT---GACTTAATAGCC
rn6.chr2  188162970 TACAATAATTG--TATGTCATAGAAAAAAATGAATTTTCAAT---AACTTAATAGCC

panTro5.c 133923010
hg19.chr1 155784621
rheMac8.c 130383958
calJac3.c   9790503
mm10.chr3  88857985
rn6.chr2  188162918
""",
        )
        alignment = alignment.mapall(alignments)
        for i, record in enumerate(records):
            sequence = alignment.sequences[i]
            self.assertEqual(len(record), len(sequence))
            name, chromosome = record.id.split(".")
            self.assertEqual(sequence.id, chromosome)
            alignment.sequences[i] = record
        self.assertEqual(
            str(alignment),
            """\
panTro6.c 130611000 ---ACTAGTTA--CA----GTAACAGAAAATAAAATTTAAATAGAAACTTAAAggcc
hg38.chr1 155814782 ---ACTAGTTA--CA----GTAACAGAAAATAAAATTTAAATAGAAACTTAAAggcc
rheMac10.  95186253 ---ACTAGTTA--CA----GTAACAGAAAATAAAATTTAAATAGAAACTTAAAggcc
calJac4.c   9758318 ---ACTAGTTA--CA----GTAACAGAaaataaaatttaaatagaagcttaaaggct
mm39.chr3  88765346 TATAATAATTGTATATGTCACAGAAAAAAATGAATTTTCAAT---GACTTAATAGCC
rn7.chr2  174256702 TACAATAATTG--TATGTCATAGAAAAAAATGAATTTTCAAT---AACTTAATAGCC

panTro6.c 130611048
hg38.chr1 155814830
rheMac10.  95186205
calJac4.c   9758366
mm39.chr3  88765292
rn7.chr2  174256650
""",
        )


class TestAlign_read_parse_write(unittest.TestCase):
    """Test the module-level read, parse and write functions."""

    @unittest.skipIf(sys.flags.optimize >= 2, "docstrings are stripped under -OO")
    def test_documented_arguments(self):
        """Check each Arguments list names the function's own parameters."""
        for function in (Align.read, Align.parse, Align.write):
            with self.subTest(function=function.__name__):
                documented = re.findall(
                    r"^ - (\w+) +- ", inspect.getdoc(function), re.MULTILINE
                )
                parameters = [
                    name
                    for name, parameter in inspect.signature(
                        function
                    ).parameters.items()
                    if parameter.kind is parameter.POSITIONAL_OR_KEYWORD
                ]
                self.assertEqual(documented, parameters)

    def test_read_by_keyword(self):
        """Pass read its arguments by their documented names."""
        alignment = Align.read(
            handle=support.DATA / "Clustalw" / "opuntia.aln", fmt="clustal"
        )
        self.assertEqual(alignment.shape, (7, 156))


class TestAlignmentCountsCoordinates(unittest.TestCase):
    """Reject unsafe coordinates before reading sequence buffers."""

    def check_invalid_coordinates(self, expression):
        code = f"""\
import numpy as np
from Bio.Align import Alignment

alignment = Alignment(["A", "A"], {expression})
try:
    alignment.counts()
except ValueError:
    pass
else:
    raise AssertionError("invalid coordinates were accepted")
"""
        process = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)

    def test_invalid_dtype(self):
        for dtype in ("float64", "uintp", np.dtype(np.intp).newbyteorder("S").str):
            with self.subTest(dtype=dtype):
                self.check_invalid_coordinates(
                    f"np.array([[0, 1], [0, 1]], dtype={dtype!r})"
                )

    def test_out_of_bounds(self):
        for start, end in ((10**9, 10**9 + 1), (-(10**9), -(10**9) + 1), (0, 2)):
            with self.subTest(start=start, end=end):
                self.check_invalid_coordinates(
                    f"np.array([[{start}, {end}], [{start}, {end}]], dtype=np.intp)"
                )

    def test_strided_coordinates(self):
        coordinates = np.array([[0, 0, 1, 0], [0, 0, 1, 0]], dtype=np.intp)
        for view in (
            coordinates[:, ::2],
            coordinates[:, ::2][:, ::-1],
            np.asfortranarray(coordinates[:, ::2]),
        ):
            with self.subTest(strides=view.strides):
                counts = Align.Alignment(["A", "A"], view).counts()
                self.assertEqual(counts.identities, 1)

    def test_empty_coordinates(self):
        alignment = Align.Alignment(["A", "A"], np.empty((2, 0), dtype=np.intp))
        counts = alignment.counts()
        self.assertEqual(counts.aligned, 0)
        self.assertEqual(counts.identities, 0)

    def test_unaligned_strides(self):
        coordinates = np.ndarray(
            (2, 2), dtype=np.intp, buffer=bytearray(40), strides=(19, 9)
        )
        coordinates[:] = [[0, 1], [0, 1]]
        counts = _alignmentcounts.AlignmentCounts(
            [b"A", b"A"], coordinates, np.zeros(2, bool)
        )
        self.assertEqual(counts.identities, 1)


class TestAlignmentCountsNumpySequences(unittest.TestCase):
    """Count sequences given as numpy arrays of letter indices."""

    def test_unsupported_arrays(self):
        """Check an array the C code cannot read raises, not counts nothing."""

        def unaligned(array):
            # An int32 copy of array starting one byte into a buffer.
            buffer = np.zeros(array.nbytes + 1, dtype=np.uint8)
            copy = buffer[1:].view(np.int32)
            copy[:] = array
            self.assertFalse(copy.flags.aligned)
            self.assertTrue(copy.flags.c_contiguous)
            return copy

        target = np.array([0, 1, 2, 3], dtype=np.int32)
        query = np.array([0, 1, 2, 0], dtype=np.int32)
        coordinates = np.array([[0, 4], [0, 4]], dtype=np.intp)
        counts = Align.Alignment([target, query], coordinates).counts()
        self.assertEqual(counts.identities, 3)
        self.assertEqual(counts.mismatches, 1)
        for name, convert in (
            ("int64", lambda array: array.astype(np.int64)),
            ("strided", lambda array: np.repeat(array, 2)[::2]),
            ("unaligned", unaligned),
        ):
            with self.subTest(array=name):
                alignment = Align.Alignment(
                    [convert(target), convert(query)], coordinates
                )
                with self.assertRaises(ValueError):
                    alignment.counts()


class LazyData(SequenceDataAbstractBaseClass):
    """Sequence data read on demand, as by the lazy SeqIO parsers."""

    def __init__(self, data, readable=True):
        """Hold the data; if readable is False, reading any of it fails."""
        self.data = data
        self.readable = readable
        super().__init__()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        data = self.data[key]
        if data and not self.readable:
            raise ValueError("cannot read the sequence")
        return data


class TestAlignmentCountsLazyData(unittest.TestCase):
    """Count aligned sequences whose data is read on demand.

    The C code reads such data through the sequence protocol, which runs
    Python code partway through the count.
    """

    def test_coordinates_snapshot(self):
        coordinates = np.array([[0, 3], [0, 3]], dtype=np.intp)

        class ChangingData(LazyData):
            def __getitem__(self, key):
                data = super().__getitem__(key)
                if data:
                    coordinates[:, 1] = 10**9
                return data

        counts = _alignmentcounts.AlignmentCounts(
            [ChangingData(b"ACG"), LazyData(b"ACG")], coordinates, np.zeros(2, bool)
        )
        self.assertEqual(counts.identities, 3)

    def test_own_references(self):
        """Check counting holds its own references to the sequences."""
        # The first read clears the list of sequences, which holds the only
        # references to them. The child runs with PYTHONMALLOC=debug, which
        # overwrites freed memory, so reading a freed sequence crashes it.
        code = """\
import numpy as np

from Bio.Align import _alignmentcounts
from Bio.Seq import SequenceDataAbstractBaseClass


class LazyData(SequenceDataAbstractBaseClass):
    sequences = None

    def __init__(self, data):
        self.data = data
        super().__init__()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        if self.sequences is not None:
            sequences, self.sequences = self.sequences, None
            sequences.clear()
        return self.data[key]


sequences = [LazyData(b"ACGTACGTAC"), LazyData(b"ACGTTCGTAC")]
sequences[0].sequences = sequences
coordinates = np.array([[0, 5, 10], [0, 5, 10]])
strands = np.zeros(2, bool)
counts = _alignmentcounts.AlignmentCounts(sequences, coordinates, strands)
assert (counts.identities, counts.mismatches) == (9, 1), counts
"""
        env = os.environ.copy()
        env["PYTHONMALLOC"] = "debug"
        process = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            env=env,
            text=True,
            timeout=300,
        )
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)

    @unittest.skipUnless(
        platform.python_implementation() == "CPython"
        and not sysconfig.get_config_var("Py_GIL_DISABLED"),
        "GIL-enabled CPython reference counts are required",
    )
    def test_reference_counts(self):
        """Check counting releases its references to the sequences."""
        target = LazyData(b"ACGTACGTAC")
        query = LazyData(b"ACGTTCGTAC")
        unreadable = LazyData(b"ACGTTCGTAC", readable=False)
        objects = (target, query, unreadable)
        coordinates = np.array([[0, 5, 10], [0, 5, 10]])
        strands = np.zeros(2, bool)
        expected = [sys.getrefcount(obj) for obj in objects]
        for _ in range(100):
            counts = _alignmentcounts.AlignmentCounts(
                [target, query], coordinates, strands
            )
            self.assertEqual(counts.identities, 9)
            with self.assertRaises(ValueError):
                _alignmentcounts.AlignmentCounts(
                    [target, unreadable], coordinates, strands
                )
        self.assertEqual([sys.getrefcount(obj) for obj in objects], expected)


class TestAlignmentVectorizedPaths(unittest.TestCase):
    """Tests for vectorized Alignment and MultipleSeqAlignment methods and fallbacks.

    Small alignments normally take the original loops, as they are faster
    for them; these tests set the size limits to zero, so that the small
    alignments here take the vectorised paths.
    """

    SMALL = (
        "_SMALL_ROWS",
        "_SMALL_COORDINATES",
        "_SMALL_SUBSTITUTIONS",
        "_SMALL_LETTERS",
    )

    def setUp(self):
        self.small = {name: getattr(Align, name) for name in self.SMALL}
        for name in self.SMALL:
            setattr(Align, name, 0)

    def tearDown(self):
        for name, value in self.small.items():
            setattr(Align, name, value)

    def loops(self):
        """Make the methods take the original loops, for comparison."""
        for name in self.SMALL:
            setattr(Align, name, sys.maxsize)

    def vectorized(self):
        """Make the methods take the vectorised paths where they can."""
        for name in self.SMALL:
            setattr(Align, name, 0)

    def assertSameResults(self, alignment, methods):
        """Check that the loops and the vectorised paths agree exactly."""

        def canonical(value):
            # arrays by dtype, shape and bytes; dicts and lists item by item
            if isinstance(value, np.ndarray):
                if value.dtype == object:
                    # the bytes of an object array are pointers, which
                    # differ between equal values on PyPy
                    return (value.dtype.str, value.shape, value.tolist())
                return (value.dtype.str, value.shape, value.tobytes())
            if isinstance(value, dict):
                return [(key, canonical(item)) for key, item in value.items()]
            if isinstance(value, list):
                return [canonical(item) for item in value]
            if isinstance(value, Align.Alignment):
                return (value.sequences, canonical(value.coordinates))
            return value

        for name, method in methods.items():
            results = []
            for mode in (self.loops, self.vectorized):
                mode()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        result = canonical(method(alignment))
                    except Exception as exception:  # noqa: BLE001
                        result = (type(exception), str(exception))
                results.append((result, [str(w.message) for w in caught]))
            with self.subTest(method=name):
                self.assertEqual(results[0], results[1])

    def subprocess_peak_memory(self, setup, *expressions):
        """Return the peak memory of each expression, and its output.

        The setup code makes the alignments that the expressions use. It runs
        in a fresh Python process, so that nothing else allocates while
        tracemalloc traces. Returns a list with, for each expression, the
        peak, the size of the output in bytes, and a summary of the output:
        its shape for an array, its keys for a dict, and its length for a
        list.
        """
        lines = [
            """\
import sys
import tracemalloc

import numpy as np
from Bio import Align
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

# Skip if NumPy does not report its data allocations to tracemalloc.
tracemalloc.start()
probe = np.empty(10**6, dtype=np.uint8)
traced = tracemalloc.get_traced_memory()[0]
del probe
tracemalloc.stop()
if traced < 10**6:
    print("untraced")
    sys.exit()

""",
            setup,
        ]
        for expression in expressions:
            lines.append(f"""
result = {expression}  # once first, so caches and imports are not counted
del result
tracemalloc.start()
result = {expression}
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
if isinstance(result, dict):
    print(peak, sum(row.nbytes for row in result.values()), sorted(result))
elif isinstance(result, list):
    print(peak, sum(row.nbytes for row in result), len(result))
else:
    print(peak, result.nbytes, result.shape)
del result
""")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, sys.path))
        process = subprocess.run(
            [sys.executable, "-c", "".join(lines)],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        if process.stdout.strip() == "untraced":
            raise unittest.SkipTest("NumPy allocations are not traced by tracemalloc")
        results = []
        for line in process.stdout.splitlines():
            peak, size, summary = line.split(maxsplit=2)
            results.append((int(peak), int(size), summary.strip()))
        self.assertEqual(len(results), len(expressions))
        return results

    @unittest.skipUnless(
        platform.python_implementation() == "CPython", "needs tracemalloc"
    )
    def test_substitutions_skip_insertions(self):
        # Only the 4 aligned letters are read; the 10 Mb insertion is not.
        setup = """\
length = 10_000_000
sequence = Seq({0: b"AC", length + 2: b"GT"}, length=length + 4)
coordinates = np.array([[0, 2, length + 2, length + 4], [0, 2, 2, 4]])
alignment = Align.Alignment([sequence, Seq("ACGT")], coordinates)
"""
        [(peak, size, shape)] = self.subprocess_peak_memory(
            setup, "alignment.substitutions"
        )
        self.assertEqual(shape, "(4, 4)")
        self.assertLess(peak, 1_000_000)
        length = 10_000_000
        sequence = Seq({0: b"AC", length + 2: b"GT"}, length=length + 4)
        coordinates = np.array([[0, 2, length + 2, length + 4], [0, 2, 2, 4]])
        alignment = Align.Alignment([sequence, Seq("ACGT")], coordinates)
        m = alignment.substitutions
        self.assertEqual(np.trace(m), 4.0)
        self.assertEqual(m.sum(), 4.0)

    @unittest.skipUnless(
        platform.python_implementation() == "CPython", "needs tracemalloc"
    )
    def test_indices_frequencies_memory(self):
        # Peak memory stays at the size of the output: no temporaries as wide
        # as the alignment, and no second copy of the output.
        setup = """\
rng = np.random.default_rng(0)
dna = np.frombuffer(b"ACGT", np.uint8)
# eight rows of 150,000 columns in three blocks
length = 100_000
half = length // 2
blocks = Align.Alignment(
    [Seq(rng.choice(dna, length).tobytes()) for _ in range(8)],
    np.array([[0, half, half, length]] * 4 + [[0, half, length, length]] * 4),
)
# one letter only, so the output is a single row of counts
single = Align.Alignment(
    [Seq("A" * 500_000), Seq("A" * 500_000)], np.array([[0, 500_000], [0, 500_000]])
)
# one row in many blocks
many = Align.Alignment(
    [Seq("A" * 500_000)],
    np.linspace(0, 500_000, 1001).astype(int).reshape(1, -1),
)
# 50 rows of 12,000 columns, 10% of them in gaps of 50 columns
rng = np.random.default_rng(1)
lines = []
for _ in range(50):
    row = rng.choice(dna, 12_000)
    for start in rng.integers(0, 12_000 - 50, 24):
        row[start : start + 50] = ord("-")
    lines.append(row.tobytes())
sequences, coordinates = Align.Alignment.parse_printed_alignment(lines)
gapped = Align.Alignment([Seq(sequence) for sequence in sequences], coordinates)
assert coordinates.shape == (50, 1986), coordinates.shape
"""
        results = self.subprocess_peak_memory(
            setup,
            "blocks.indices",
            "blocks.frequencies",
            "single.frequencies",
            "many.indices",
            "gapped.frequencies",
        )
        peak, size, shape = results[0]
        self.assertEqual(shape, "(8, 150000)")
        self.assertLess(peak, 1.25 * size)
        peak, size, keys = results[1]
        self.assertEqual(keys, "['-', 'A', 'C', 'G', 'T']")
        self.assertLess(peak, 1.25 * size)
        peak, size, keys = results[2]
        self.assertEqual(keys, "['A']")
        self.assertLess(peak, 1.25 * size)
        peak, size, shape = results[3]
        self.assertEqual(shape, "(1, 500000)")
        self.assertLess(peak, 1.25 * size)
        # The rows share the boundaries of the 1,985 blocks; each used to
        # keep its own block-sized arrays, three times the memory of the
        # loop. Allow the output plus the coordinate-sized arrays that the
        # strand normalisation makes (the steps, a copy of the coordinates,
        # and the aligned steps), as the loop needs those as well.
        peak, size, keys = results[4]
        self.assertEqual(keys, "['-', 'A', 'C', 'G', 'T']")
        self.assertLess(peak, 1.25 * size + 3 * 50 * 1986 * 8)

    @unittest.skipUnless(
        platform.python_implementation() == "CPython", "needs tracemalloc"
    )
    def test_array_inverse_indices_substitutions_memory(self):
        # None of these keeps a mask, an index or a letter code for every
        # cell of the alignment.
        setup = """\
rng = np.random.default_rng(0)
dna = np.frombuffer(b"ACGT", np.uint8)
gapped = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWY-", np.uint8)
# two rows of 1 Mb with an insertion of 10 letters in the second
length = 1_000_000
half = length // 2
pair = Align.Alignment(
    [Seq("A" * length), Seq("C" * (length + 10))],
    np.array([[0, half, half, length], [0, half, half + 10, length + 10]]),
)
# a 200 kb reference with 100 reads of 150 letters, one every 2,000
coordinates = np.zeros((101, 201), int)
coordinates[0, :-1:2] = np.arange(0, 200_000, 2000)
coordinates[0, 1::2] = np.arange(150, 200_000, 2000)
coordinates[0, -1] = 200_000
for read in range(100):
    coordinates[read + 1, 2 * read + 1 :] = 150
reads = Align.Alignment(
    [Seq(rng.choice(dna, 200_000).tobytes())]
    + [Seq(rng.choice(dna, 150).tobytes()) for _ in range(100)],
    coordinates,
)
# ten rows of 100,000 nucleotides
rows = Align.Alignment(
    [Seq(rng.choice(dna, 100_000).tobytes()) for _ in range(10)],
    np.array([[0, 100_000]] * 10),
)
# 100 rows of 2,000 columns, with gaps
msa = Align.MultipleSeqAlignment(
    [SeqRecord(Seq(rng.choice(gapped, 2000).tobytes())) for _ in range(100)]
)
weighted = Align.MultipleSeqAlignment(
    [
        SeqRecord(Seq(rng.choice(gapped, 2000).tobytes()), annotations={"weight": w})
        for w in rng.random(30).tolist()
    ]
)
"""
        results = self.subprocess_peak_memory(
            setup,
            "pair.__array__()",
            "pair.substitutions",
            "reads.inverse_indices",
            "rows.substitutions",
            "msa.substitutions",
            "weighted.substitutions",
        )
        peak, size, shape = results[0]
        self.assertEqual(shape, "(2, 1000010)")
        self.assertLess(peak, 1.75 * size)  # the loop copies a block at a time
        # The letters of one sequence are read as text to find the alphabet.
        peak, size, shape = results[1]
        self.assertEqual(shape, "(2, 2)")
        self.assertLess(peak, 1.25 * 1_000_000)
        peak, size, count = results[2]
        self.assertEqual(count, "101")
        self.assertEqual(size, (200_000 + 100 * 150) * np.dtype(int).itemsize)
        # allow a few coordinate-sized arrays, as for the frequencies
        self.assertLess(peak, 1.25 * size + 3 * 101 * 201 * np.dtype(int).itemsize)
        peak, size, shape = results[3]
        self.assertEqual(shape, "(4, 4)")
        self.assertLess(peak, 1_000_000)  # 8 bytes per cell would be 8 MB
        peak, size, shape = results[4]
        self.assertEqual(shape, "(20, 20)")
        self.assertLess(peak, 4 * 100 * 2000)  # 8 bytes per cell would be 1.6 MB
        peak, size, shape = results[5]
        self.assertEqual(shape, "(20, 20)")
        self.assertLess(peak, 2 * 30 * 2000)  # less than a byte per cell

    def test_msa_substitutions_non_ascii_bytes(self):
        # Seq(b"\xe9A") is not text; the original loop raises on it
        r1 = SeqRecord(Seq(b"\xe9A"), id="s1")
        r2 = SeqRecord(Seq(b"AA"), id="s2")
        msa = Align.MultipleSeqAlignment([r1, r2])
        with self.assertRaises(UnicodeDecodeError):
            msa.substitutions

    def test_msa_substitutions_weight_subclass(self):
        # Weights that are not built-in floats or ints take the original loop
        class Weight(float):
            def __mul__(self, other):
                return 100.0

            __rmul__ = __mul__

        r1 = SeqRecord(Seq("AC"), id="s1", annotations={"weight": Weight(0.5)})
        r2 = SeqRecord(Seq("AC"), id="s2", annotations={"weight": 0.5})
        m = Align.MultipleSeqAlignment([r1, r2]).substitutions
        self.assertEqual(m["A", "A"], 100.0)
        self.assertEqual(m["C", "C"], 100.0)

    def test_msa_weighted_substitutions(self):
        r1 = SeqRecord(Seq("GTATC"), id="s1", annotations={"weight": 0.5})
        r2 = SeqRecord(Seq("AT--C"), id="s2", annotations={"weight": 0.8})
        r3 = SeqRecord(Seq("CTGTC"), id="s3", annotations={"weight": 1.0})
        msa = Align.MultipleSeqAlignment([r1, r2, r3])
        m = msa.substitutions
        self.assertEqual(m.alphabet, "ACGT")
        # Column 0: G(0.5), A(0.8), C(1.0); Column 2: A(0.5), -, G(1.0)
        self.assertAlmostEqual(m["A", "G"], (0.5 * 0.8 + 0.5 * 1.0) / 2.0)
        self.assertAlmostEqual(m["G", "A"], (0.5 * 0.8 + 0.5 * 1.0) / 2.0)
        self.assertAlmostEqual(m["C", "G"], 0.5 * 1.0 / 2.0)
        self.assertAlmostEqual(m["A", "C"], 0.8 * 1.0 / 2.0)
        # Column 1 (T,T,T) + Column 3 (T,-,T): 0.5*0.8 + 0.5*1.0 + 0.8*1.0 + 0.5*1.0
        self.assertAlmostEqual(m["T", "T"], 0.4 + 0.5 + 0.8 + 0.5)
        # Column 4 (C,C,C): 0.5*0.8 + 0.5*1.0 + 0.8*1.0
        self.assertAlmostEqual(m["C", "C"], 0.4 + 0.5 + 0.8)
        # Symmetry
        self.assertTrue(np.allclose(np.asarray(m), np.asarray(m).T))
        # Same float sums as the original pair loop, bit for bit
        self.assertEqual(repr(m["T", "T"]), repr(2.2))
        self.assertEqual(m["G", "G"], 0.0)

    def test_msa_weighted_substitutions_exact_zero(self):
        r1 = SeqRecord(Seq("AACAC"), id="s1", annotations={"weight": 0.3})
        r2 = SeqRecord(Seq("CCCCA"), id="s2", annotations={"weight": 0.7})
        m = Align.MultipleSeqAlignment([r1, r2]).substitutions
        # No pair of A's, so exactly 0.0, not a tiny or negative rounding error
        self.assertEqual(repr(float(m["A", "A"])), "0.0")
        self.assertEqual(repr(float(m["C", "C"])), "0.21")
        self.assertNotIn("-0.0", str(m))

    def test_msa_substitutions_non_numeric_weight(self):
        for weight in ("2", None):
            r1 = SeqRecord(Seq("AC"), id="s1", annotations={"weight": weight})
            r2 = SeqRecord(Seq("AG"), id="s2")
            msa = Align.MultipleSeqAlignment([r1, r2])
            with self.assertRaises(TypeError):
                msa.substitutions
            with self.assertRaises(TypeError):
                msa.alignment.frequencies

    def test_frequencies_zero_length(self):
        # zero-length BED records keep their (empty) gap row
        path = support.DATA / "Blat" / "bigbedtest.bed"
        with Align.parse(path, "bed") as parsed:
            alignments = [a for a in parsed if a.length == 0]
        self.assertEqual(len(alignments), 3)
        for alignment in alignments:
            frequencies = alignment.frequencies
            self.assertEqual(list(frequencies), ["-"])
            self.assertEqual(frequencies["-"].shape, (0,))
            self.assertEqual(frequencies["-"].dtype, np.float64)

    def test_strand_errors_in_row_order(self):
        # Rows are reverse-complemented in order up to the first inconsistent
        # row, so an error in an earlier row comes first, as in the loops.
        alignment = Align.Alignment.__new__(Align.Alignment)
        alignment.sequences = [b"ACGTAC", Seq("ACGTAC"), Seq("ACGTACGT")]
        alignment.coordinates = np.array([[6, 3, 0], [0, 3, 6], [0, 3, 1]])
        methods = {
            "array": lambda a: a.__array__(),
            "array_U": lambda a: a.__array__(dtype="U"),
            "frequencies": lambda a: a.frequencies,
            "substitutions": lambda a: a.substitutions,
            "getitem_columns": lambda a: a[:, 1:3],
            "getitem_rows": lambda a: a[1:, :],
            "getitem_cell": lambda a: a[0, 1],
            "length": lambda a: a.length,
            "indices": lambda a: a.indices,
        }
        self.assertSameResults(alignment, methods)
        with self.assertRaisesRegex(AttributeError, "'bytes' object"):
            alignment.frequencies
        with self.assertRaisesRegex(ValueError, "Inconsistent steps in row 2"):
            alignment.length
        alignment.sequences[0] = "ACGTAé"
        self.assertSameResults(alignment, methods)

    def test_float_and_huge_coordinates_take_the_loops(self):
        # Coordinates that are not 32- or 64-bit integers fitting in an intp
        # take the original loops, with their results and errors.
        methods = {
            "array": lambda a: a.__array__(),
            "frequencies": lambda a: a.frequencies,
            "substitutions": lambda a: a.substitutions,
            "indices": lambda a: a.indices,
            "inverse_indices": lambda a: a.inverse_indices,
            "length": lambda a: a.length,
            "getitem": lambda a: a[:, 1:-1],
        }
        alignment = Align.Alignment(
            [Seq("ACGTACGT"), Seq("ACGTACGT")],
            np.array([[0.0, 3.0, 5.0], [0.0, 3.0, 5.0]]),
        )
        self.assertSameResults(alignment, methods)
        with self.assertRaisesRegex(TypeError, "cannot be interpreted as an integer"):
            alignment.indices
        with self.assertRaisesRegex(TypeError, "slice indices must be integers"):
            alignment.frequencies
        alignment = Align.Alignment.__new__(Align.Alignment)
        alignment.sequences = [Seq("ACGT"), Seq("ACGT")]
        alignment.coordinates = np.array(
            [[2**63 + 5, 2**63 + 8], [0, 3]], dtype=np.uint64
        )
        self.assertSameResults(alignment, methods)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with self.assertRaises(OverflowError):
                alignment.indices
        for dtype in (np.int8, np.int16, np.uint16, object):
            alignment = Align.Alignment(
                [Seq("ACGTACGT"), Seq("ACGTAC")],
                np.array([[0, 3, 5, 8], [0, 3, 3, 6]], dtype=dtype),
            )
            self.assertSameResults(alignment, methods)

    def test_more_coordinate_rows_than_sequences(self):
        # The fast path of __array__ must not leave rows of np.empty unset.
        alignment = Align.Alignment(
            [Seq("ACGT" * 30), Seq("TTGA" * 30)],
            np.array([list(range(0, 120, 10)) + [120]] * 6),
        )
        with self.assertRaises(IndexError):
            np.array(alignment)

    def test_substitutions_mixed_letter_types(self):
        # bytes give int letters and str gives str letters, which cannot be
        # sorted; the error names them in the order of the loop's letter set.
        alignment = Align.Alignment.__new__(Align.Alignment)
        alignment.sequences = [b"ACGT", "ACGT", Seq("ACGT")]
        alignment.coordinates = np.array([[0, 4]] * 3)
        letters = set()
        for sequence in alignment.sequences:
            letters.update(set(sequence))
        with self.assertRaises(TypeError) as expected:
            sorted(letters)
        with self.assertRaises(TypeError) as result:
            alignment.substitutions
        self.assertEqual(str(result.exception), str(expected.exception))

    def test_frequencies_reads_tiled_on_reference(self):
        # Most rows have no letters in most chunks of columns; they are
        # added to the gap counts as a whole.
        rng = np.random.default_rng(3)
        dna = np.frombuffer(b"ACGT", np.uint8)
        length = 5000
        starts = np.sort(rng.integers(0, length - 150, 12))
        points = np.unique(np.concatenate([[0, length], starts, starts + 150]))
        coordinates = np.zeros((len(starts) + 1, len(points)), int)
        coordinates[0] = points
        for row, start in enumerate(starts):
            coordinates[row + 1] = np.clip(points - start, 0, 150)
        records = [SeqRecord(Seq(rng.choice(dna, length).tobytes()), id="ref")]
        for row in range(len(starts)):
            records.append(
                SeqRecord(Seq(rng.choice(dna, 150).tobytes()), id=f"read{row}")
            )
        methods = {"frequencies": lambda a: a.frequencies}
        original = Align._COLUMN_CHUNK
        try:
            for chunk in (1, 7, 512, original):
                Align._COLUMN_CHUNK = chunk
                alignment = Align.Alignment(records, coordinates)
                self.assertSameResults(alignment, methods)
                # reverse strand reads
                flipped = coordinates.copy()
                flipped[2::2] = 150 - flipped[2::2]
                reads = [
                    record.reverse_complement(id=True) if row % 2 else record
                    for row, record in enumerate(records)
                ]
                self.assertSameResults(Align.Alignment(reads, flipped), methods)
                # weights, which are added row by row
                for row, record in enumerate(records):
                    record.annotations["weight"] = [0.1, 1.0, 2.5, 1e-3][row % 4]
                self.assertSameResults(alignment, methods)
                for record in records:
                    del record.annotations["weight"]
        finally:
            Align._COLUMN_CHUNK = original
        self.vectorized()
        frequencies = Align.Alignment(records, coordinates).frequencies
        self.assertEqual(list(frequencies)[0], records[0].seq[0])
        self.assertEqual(list(frequencies)[-1], "-")  # first gap is in row 1
        # each column holds one letter or gap of each row
        total = sum(frequencies.values())
        self.assertTrue((total == len(records)).all())

    def test_small_alignments_take_the_loops(self):
        # Below the size limits the vectorised paths are not used.
        self.tearDown()
        alignment = Align.Alignment(
            [Seq("ACGTACGT"), Seq("ACGTAC")], np.array([[0, 3, 5, 8], [0, 3, 3, 6]])
        )
        names = (
            "_fast_frequencies",
            "_fast_substitutions",
            "_copy_row",
            "_find_strands",
            "_find_blocks",
        )
        originals = {name: getattr(Align.Alignment, name) for name in names}

        def fail(*args, **kwargs):
            raise AssertionError("vectorised path used")

        try:
            for name in names:
                setattr(Align.Alignment, name, staticmethod(fail))
            alignment.__array__()
            alignment.frequencies
            alignment.substitutions
            alignment.indices
            alignment.inverse_indices
            alignment.length
            alignment[:, 1:-1]
            alignment[:, 1]
        finally:
            for name, value in originals.items():
                setattr(Align.Alignment, name, staticmethod(value))
            self.setUp()

    def columns(self, alignment):
        """Return methods reading columns, some of them out of range."""
        rows = (slice(None), slice(1, 3), slice(None, None, -1), slice(0, 0))
        cols = (0, 1, 2, 3, 4, -1, -5, -6, 5, 99, np.int8(-2), np.uint8(1), True)
        return {
            (str(row), repr(col)): (lambda a, row=row, col=col: a[row, col])
            for row in rows
            for col in cols
        }

    def test_column(self):
        # Row 1 is on the reverse strand; all rows but the last start after
        # the first letter of their sequence. The columns are
        # AACTG
        # AA-TG
        # -ACTG
        # AACT-
        coordinates = np.array(
            [[1, 2, 3, 4, 5, 6], [5, 4, 3, 3, 2, 1], [1, 1, 2, 3, 4, 5]]
            + [[0, 1, 2, 3, 4, 4]]
        )
        strings = ["GAACTGG", "TCATTA", "GACTGC", "AACT"]
        columns = ["AA-A", "AAAA", "C-CC", "TTTT", "GGG-"]
        wrappers = (str, Seq, MutableSeq, lambda s: SeqRecord(Seq(s), id="x"))
        for dtype in (np.int32, np.int64, np.uint64, np.int16, float):
            for wrapper in wrappers:
                sequences = [wrapper(string) for string in strings]
                alignment = Align.Alignment(sequences, coordinates.astype(dtype))
                with self.subTest(dtype=dtype, sequence=type(sequences[0])):
                    if dtype is not np.uint64 and dtype is not float:
                        for i, column in enumerate(columns):
                            self.assertEqual(alignment[:, i], column)
                            self.assertEqual(alignment[:, i - 5], column)
                            self.assertEqual(alignment[::-2, i], column[::-2])
                            self.assertIs(type(alignment[:, i]), str)
                    self.assertSameResults(alignment, self.columns(alignment))
        alignment = Align.Alignment(strings, coordinates)
        for col, message in (
            (5, r"^column index 5 is out of bounds \(5 columns\)$"),
            (-6, r"^column index -1 is out of bounds \(5 columns\)$"),
        ):
            with self.assertRaisesRegex(IndexError, message):
                alignment[:, col]
        # Changes to the public attributes show at once.
        alignment.sequences[0] = "GAACTTG"
        self.assertEqual(alignment[:, 4], "TGG-")
        alignment.coordinates[3] = [0, 0, 1, 2, 3, 4]
        self.assertEqual(alignment[:, 0], "AA--")

    def test_column_sequence_types(self):
        # Row 2 is on the reverse strand; each kind of sequence is put on
        # both strands, giving the results and errors of the original loops.
        class LowerSeq(Seq):
            def __getitem__(self, index):
                return super().__getitem__(index).lower()

        def record(seq, molecule_type=None, features=None, letters=None):
            result = SeqRecord(seq, id="x")
            if molecule_type is not None:
                result.annotations["molecule_type"] = molecule_type
            if features is not None:
                result.features = features
            if letters is not None:
                result.letter_annotations["q"] = letters
            return result

        coordinates = np.array(
            [[0, 1, 2, 3, 5], [1, 2, 3, 3, 5], [5, 4, 3, 3, 1], [0, 1, 2, 3, 5]]
        )
        text = "ACGUn"
        sequences = (
            text.encode(),
            bytearray(text.encode()),
            "AC\xe9GT",
            "AC\u03b1GT",
            Seq(b"AC\xffGT"),
            Seq(None, 5),
            Seq({0: b"AC"}, 5),
            Seq({3: b"GT"}, 5),
            LowerSeq(text),
            list(text),
            [ord(letter) for letter in text],
            np.array(list(text)),
            np.array([1, 2, 3, 4, 5]),
            None,
            "AC",  # shorter than its coordinates
            Seq("AC"),
            record(None),
            record(Seq(None, 5)),
            record(MutableSeq(text)),
            record(Seq(text), "RNA"),
            record(Seq(text), "protein"),
            record(Seq(text), 5),
            record(Seq(text), features=["not a feature"]),
            record(Seq(text), features=np.array([])),
            record(Seq(text), letters="12345"),
            record(Seq(text), letters=deque("12345")),  # cannot be reversed
        )
        for number, sequence in enumerate(sequences):
            for row in (1, 2):
                rows = [Seq("ACGTA"), Seq("GACGT"), Seq("TACGT"), Seq("ACCTA")]
                rows[row] = sequence
                alignment = Align.Alignment(rows, coordinates)
                with self.subTest(sequence=number, row=row):
                    self.assertSameResults(alignment, self.columns(alignment))
        rows[2] = record(Seq("AACGU"), "RNA")
        self.assertEqual(Align.Alignment(rows, coordinates)[:, 0], "AAAA")
        rows[2] = record(Seq("AACGA"), "RNA")
        self.assertEqual(Align.Alignment(rows, coordinates)[:, 0], "AAUA")
        rows[2] = record(Seq("AACGA"), "protein")
        with self.assertRaisesRegex(ValueError, "Proteins do not have complements!"):
            Align.Alignment(rows, coordinates)[:, 0]

    def test_column_odd_coordinates(self):
        sequences = ["ACGTACGTAC"] * 4
        steady = [0, 2, 3, 5]
        big = 2**62
        for name, rows in (
            ("no columns", [[3]] * 4),
            ("no letters", [[3, 3]] * 4),
            ("codon steps", [steady, steady, steady, [0, 6, 9, 10]]),
            ("inconsistent strand", [steady, steady, [2, 4, 3, 5], steady]),
            ("both errors", [steady, [2, 4, 3, 5], steady, [0, 1, 2, 3]]),
            ("past the end", [steady, steady, [8, 10, 11, 13], steady]),
            ("before the start", [steady, [-2, 0, 1, 3], [3, 1, 0, -2], steady]),
            (
                "one row jumps back",
                [[0, 2, 1, 1, 3], [0, 2, 2, 2, 4], [4, 2, 2, 2, 0], [6, 4, 4, 9, 7]],
            ),
            ("large", [[2**62, 0, 2**62, 0]] * 4),
            # 5 * 2**62 columns, which wraps around to 2**62
            (
                "too long",
                [[-big, 0] + [big] * 4, [-big] * 3 + [0, big, big]]
                + [[0] * 5 + [big], [0] * 6],
            ),
        ):
            alignment = Align.Alignment(sequences, np.array(rows))
            with self.subTest(name):
                self.assertSameResults(alignment, self.columns(alignment))
        for sequences in ([], ["ACGTACGTAC"], ["ACGTACGTAC"] * 5):
            for rows in (np.empty((0, 4), int), np.array([steady] * 4)):
                alignment = Align.Alignment(sequences, rows)
                with self.subTest(sequences=len(sequences), rows=len(rows)):
                    self.assertSameResults(alignment, self.columns(alignment))

    def test_column_overflow_and_timedelta(self):
        # The length of a reverse-strand sequence must fit in the dtype.
        coordinates = np.array([[0, 4], [4, 0], [0, 4], [0, 4]], np.int32)
        for sequence in (Seq({0: "ACGT"}, 2**31 - 1), Seq({0: "ACGT"}, 2**31)):
            alignment = Align.Alignment(["ACGT", sequence, "ACGT", "ACGT"], coordinates)
            with self.subTest(length=len(sequence)):
                self.assertSameResults(alignment, self.columns(alignment))
        # np.timedelta64 is a subclass of np.signedinteger, but not an index.
        alignment = Align.Alignment(["ACGT"] * 4, coordinates)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # from numpy
            with self.assertRaises(TypeError):
                alignment[:, np.timedelta64(1, "ns")]

    def test_column_list_subclass(self):
        # A subclass of list may give other items if iterated than if sliced.
        class Lazy(list):
            def __iter__(self):
                return map(str.lower, super().__iter__())

        coordinates = np.array([[0, 4], [4, 0], [0, 4], [0, 4]])
        alignment = Align.Alignment(Lazy(["ACGT"] * 4), coordinates)
        self.assertEqual(alignment[:, 1], "cccc")

    def test_column_many_rows(self):
        # The rows are read a few at a time; a problem may be in any of them.
        n = 20
        width = 1 << 13  # so that 3 rows are read at a time
        coordinates = np.tile(np.arange(width + 1), (n, 1))
        coordinates[:, 5:] -= np.arange(n)[:, None] % 2  # a gap in odd rows
        sequence = "ACGTTGCAAT" * 1000
        sequences = [sequence] * n
        coordinates[13] = len(sequence) - coordinates[13]
        sequences[13] = reverse_complement(sequence)
        alignment = Align.Alignment(sequences, coordinates)
        self.assertEqual(Align.Alignment._find_blocks(coordinates)[1], [13])
        self.assertEqual(alignment[:, 4], "T-" * 10)
        self.assertEqual(alignment[:, 5], "GT" * 10)
        self.assertSameResults(alignment, self.columns(alignment))
        for row in (0, 7, n - 1):
            changed = coordinates.copy()
            changed[row, 100:] += 1
            alignment = Align.Alignment(sequences, changed)
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, "^Unequal step sizes"):
                    alignment[:, 0]
            changed[row, 100:] -= 5
            with self.subTest(row=row):
                with self.assertRaisesRegex(
                    ValueError, f"^Inconsistent steps in row {row}$"
                ):
                    alignment[:, 0]
        # The rows read together agree with each other, but not with the rest.
        changed = coordinates.copy()
        changed[6:9, 100:] += 1
        alignment = Align.Alignment(sequences, changed)
        with self.assertRaisesRegex(ValueError, "^Unequal step sizes"):
            alignment[:, 0]
        # The rows read last have a gap.
        changed = coordinates.copy()
        changed[18:, 100:] -= 1
        alignment = Align.Alignment(sequences, changed)
        self.assertEqual(alignment[:, 99], "TATATATATATATATATA--")
        self.assertSameResults(alignment, self.columns(alignment))
        # Row 5 steps back where the rows read first have a gap, so it is on
        # the reverse strand; row 7 steps back alone, so it is not.
        steps = np.zeros((n, width), int)
        steps[:3, 0] = 1
        steps[3:, 1] = 1
        steps[5, 1] = -1
        steps[7, 1:3] = 0, -1
        changed = np.cumsum(np.insert(steps, 0, 5, axis=1), axis=1)
        alignment = Align.Alignment(sequences, changed)
        self.assertEqual(alignment[:, 1], "---GGAG-GGGGGAGGGGGG")
        self.assertSameResults(alignment, self.columns(alignment))

    def test_column_reads_only_its_letters(self):
        # Reading a column used to reverse-complement the whole sequence of
        # each reverse-strand row.
        coordinates = np.array([[0, 4], [4, 0], [4, 0], [14, 10]])
        sequences = ["ACGG", "CCGT", SeqRecord(Seq("CCGT")), Seq({10: "CCGT"}, 99)]
        alignment = Align.Alignment(sequences, coordinates)
        original = Align.reverse_complement

        def fail(*args, **kwargs):
            raise AssertionError("whole sequence reverse-complemented")

        try:
            Align.reverse_complement = fail
            columns = [alignment[:, i] for i in range(4)]
        finally:
            Align.reverse_complement = original
        self.assertEqual(columns, ["AAAA", "CCCC", "GGGG", "GGGG"])

    def test_frequencies_own_their_data(self):
        aln = Align.Alignment(
            [Seq("ACGT"), Seq("ACT")], np.array([[0, 2, 3, 4], [0, 2, 2, 3]])
        )
        frequencies = aln.frequencies
        self.assertEqual(list(frequencies), ["A", "C", "G", "T", "-"])
        for value in frequencies.values():
            self.assertTrue(value.flags.owndata)
            self.assertEqual(value.dtype, np.float64)
            self.assertEqual(value.shape, (4,))

    def test_uint64_coordinates(self):
        coordinates = np.array([[0, 2, 2, 4], [0, 2, 3, 5]], dtype=np.uint64)
        aln = Align.Alignment([Seq("ACGT"), Seq("ACAGT")], coordinates)
        self.assertTrue(
            np.array_equal(
                np.asarray(aln),
                np.array(
                    [[b"A", b"C", b"-", b"G", b"T"], [b"A", b"C", b"A", b"G", b"T"]]
                ),
            )
        )
        frequencies = aln.frequencies
        self.assertTrue(
            np.array_equal(frequencies["A"], np.array([2.0, 0.0, 1.0, 0.0, 0.0]))
        )
        self.assertTrue(
            np.array_equal(frequencies["-"], np.array([0.0, 0.0, 1.0, 0.0, 0.0]))
        )
        indices = aln.indices
        self.assertEqual(indices.dtype, np.dtype(int))
        self.assertTrue(
            np.array_equal(indices, np.array([[0, 1, -1, 2, 3], [0, 1, 2, 3, 4]]))
        )
        inverse_indices = aln.inverse_indices
        self.assertTrue(np.array_equal(inverse_indices[0], np.array([0, 1, 3, 4])))
        self.assertTrue(np.array_equal(inverse_indices[1], np.array([0, 1, 2, 3, 4])))
        m = aln.substitutions
        self.assertEqual(m["A", "A"], 1.0)
        self.assertEqual(m["G", "G"], 1.0)
        self.assertEqual(m.sum(), 4.0)

    def test_unsigned_coordinates_slicing(self):
        for dtype in (np.uint32, np.uint64):
            with self.subTest(dtype=dtype):
                coordinates = np.array([[0, 2, 2, 4], [0, 2, 3, 5]], dtype=dtype)
                aln = Align.Alignment([Seq("ACGT"), Seq("ACAGT")], coordinates)
                sliced = aln[:, :]
                self.assertEqual(sliced.coordinates.dtype, dtype)
                self.assertEqual(
                    sliced.coordinates.tolist(), [[0, 2, 2, 4], [0, 2, 3, 5]]
                )
                sliced = aln[:, 1:3]
                self.assertEqual(sliced.coordinates.tolist(), [[1, 2, 2], [1, 2, 3]])
                self.assertEqual(aln[1, 1:3], "CA")
                self.assertEqual(aln[0, 1:4], "C-G")
                # A non-ASCII str row takes the original per-block loop
                aln = Align.Alignment(["ACGT", "ACAG\u00e9"], coordinates)
                frequencies = aln.frequencies
                self.assertEqual(frequencies["A"].tolist(), [2.0, 0.0, 1.0, 0.0, 0.0])
                self.assertEqual(frequencies["-"].tolist(), [0.0, 0.0, 1.0, 0.0, 0.0])

    def test_inverse_indices_out_of_bounds(self):
        # Coordinates past the sequence end are clipped, as slicing does
        aln = Align.Alignment(["ACGT", "ACGT"], np.array([[0, 2, 3], [2, 4, 5]]))
        inverse_indices = aln.inverse_indices
        self.assertEqual(inverse_indices[0].tolist(), [0, 1, 2, -1])
        self.assertEqual(inverse_indices[1].tolist(), [-1, -1, 0, 1])

    def test_msa_weighted_substitutions_extreme_weights(self):
        # Python float products never warn, so neither should the result
        for weight1, weight2, expected in (
            (0.0, float("inf"), "nan"),
            (1e300, 1e300, "inf"),
        ):
            r1 = SeqRecord(Seq("A-"), id="a", annotations={"weight": weight1})
            r2 = SeqRecord(Seq("AC"), id="b", annotations={"weight": weight2})
            msa = Align.MultipleSeqAlignment([r1, r2])
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                m = msa.substitutions
            self.assertEqual(repr(float(m["A", "A"])), expected)
            self.assertEqual(m["C", "C"], 0.0)

    def test_msa_substitutions_edge_cases(self):
        # Empty MSA raises, as the original loop does
        empty = Align.MultipleSeqAlignment([])
        with self.assertRaises(TypeError):
            empty.substitutions
        # Single sequence MSA
        single = Align.MultipleSeqAlignment([SeqRecord(Seq("AC-GT"), id="s1")])
        m = single.substitutions
        self.assertEqual(m.alphabet, "ACGT")
        self.assertTrue(np.array_equal(np.asarray(m), np.zeros((4, 4))))
        # Non-ASCII Unicode fallback on Alignment.substitutions
        uni_aln = Align.Alignment(["αβγ", "αγβ"], np.array([[0, 3], [0, 3]]))
        mu = uni_aln.substitutions
        self.assertEqual(mu.alphabet, "αβγ")
        self.assertEqual(mu["α", "α"], 1.0)
        self.assertEqual(mu["β", "γ"], 1.0)
        self.assertEqual(mu["γ", "β"], 1.0)

    def test_alignment_asymmetric_substitutions(self):
        # 3-row gapped alignment where row ordering (i1 < i2) matters
        lines = [b"AA-C", b"AC-G", b"TG-C"]
        seqs, coords = Align.Alignment.parse_printed_alignment(lines)
        aln = Align.Alignment([Seq(s) for s in seqs], coords)
        m = aln.substitutions
        self.assertEqual(m.alphabet, "ACGT")
        # Col 0: A(0), A(1), T(2) -> (A,A)=1, (A,T)=2, (T,A)=0
        # Col 1: A(0), C(1), G(2) -> (A,C)=1, (A,G)=1, (C,G)=1
        # Col 2: -,-,- (none)
        # Col 3: C(0), G(1), C(2) -> (C,G)=1, (C,C)=1, (G,C)=1
        self.assertEqual(m["A", "A"], 1.0)
        self.assertEqual(m["A", "T"], 2.0)
        self.assertEqual(m["T", "A"], 0.0)
        self.assertEqual(m["A", "C"], 1.0)
        self.assertEqual(m["C", "A"], 0.0)
        self.assertEqual(m["C", "G"], 2.0)
        self.assertEqual(m["G", "C"], 1.0)
        self.assertEqual(m["C", "C"], 1.0)

    def test_reverse_strand_vectorized_methods(self):
        # target:  1 AACTG 6
        # query:   5 AA-TG 1 (reverse complement of "CATT" inside "TCATTA")
        target = SeqRecord(Seq("GAACTGG"), id="t", annotations={"weight": 2.0})
        query = SeqRecord(Seq("TCATTA"), id="q", annotations={"weight": 0.5})
        coords = np.array([[1, 3, 4, 6], [5, 3, 3, 1]])
        aln = Align.Alignment([target, query], coords)

        # __array__
        arr = np.asarray(aln)
        expected_arr = np.array(
            [[b"A", b"A", b"C", b"T", b"G"], [b"A", b"A", b"-", b"T", b"G"]]
        )
        self.assertTrue(np.array_equal(arr, expected_arr))

        # frequencies (reverse_complement on SeqRecord drops weight -> 1.0, matching existing behavior)
        freqs = aln.frequencies
        self.assertEqual(list(freqs.keys()), ["A", "C", "T", "G", "-"])
        self.assertTrue(np.array_equal(freqs["A"], np.array([3.0, 3.0, 0.0, 0.0, 0.0])))
        self.assertTrue(np.array_equal(freqs["-"], np.array([0.0, 0.0, 1.0, 0.0, 0.0])))

        # indices
        expected_idx = np.array([[1, 2, 3, 4, 5], [4, 3, -1, 2, 1]])
        self.assertTrue(np.array_equal(aln.indices, expected_idx))

        # inverse_indices (partial reverse strand with end > 0)
        inv = aln.inverse_indices
        self.assertTrue(np.array_equal(inv[0], np.array([-1, 0, 1, 2, 3, 4, -1])))
        self.assertTrue(np.array_equal(inv[1], np.array([-1, 4, 3, 1, 0, -1])))

        # substitutions
        m = aln.substitutions
        self.assertEqual(m["A", "A"], 2.0)
        self.assertEqual(m["T", "T"], 1.0)
        self.assertEqual(m["G", "G"], 1.0)

    def test_negative_step_fallback(self):
        # Backtracking alignment with negative step in row 0
        coords = np.array([[0, 2, 1, 3], [0, 2, 2, 4]])
        aln = Align.Alignment([Seq("ACGT"), Seq("ACGT")], coords)

        arr = np.asarray(aln)
        expected_arr = np.array([[b"A", b"C", b"C", b"G"], [b"A", b"C", b"G", b"T"]])
        self.assertTrue(np.array_equal(arr, expected_arr))

        freqs = aln.frequencies
        self.assertTrue(np.array_equal(freqs["C"], np.array([0.0, 2.0, 1.0, 0.0])))
        self.assertTrue(np.array_equal(freqs["G"], np.array([0.0, 0.0, 1.0, 1.0])))

        expected_idx = np.array([[0, 1, 1, 2], [0, 1, 2, 3]])
        self.assertTrue(np.array_equal(aln.indices, expected_idx))

        inv = aln.inverse_indices
        self.assertTrue(np.array_equal(inv[0], np.array([0, 2, 3, -1])))
        self.assertTrue(np.array_equal(inv[1], np.array([0, 1, 2, 3])))

        m = aln.substitutions
        self.assertEqual(m["A", "A"], 1.0)
        self.assertEqual(m["C", "C"], 1.0)
        self.assertEqual(m["C", "G"], 1.0)
        self.assertEqual(m["G", "T"], 1.0)

    def test_empty_and_partially_defined_alignments(self):
        # Empty alignment: same results and errors as the original loops
        empty = Align.Alignment([])
        with self.assertRaises(ValueError):
            np.asarray(empty)
        with self.assertRaises(ValueError):
            empty.frequencies
        with self.assertRaises(IndexError):
            empty.indices
        self.assertEqual(empty.inverse_indices, [])
        self.assertEqual(empty.substitutions.shape, (0, 0))

        # Partially-defined Seq where defined region matches aligned slice
        s1 = Seq({2: b"ACGT"}, length=10)
        s2 = Seq("TTACGTAA")
        aln = Align.Alignment([s1, s2], np.array([[2, 6], [2, 6]]))
        self.assertTrue(
            np.array_equal(
                np.asarray(aln),
                np.array([[b"A", b"C", b"G", b"T"], [b"A", b"C", b"G", b"T"]]),
            )
        )
        self.assertTrue(
            np.array_equal(aln.frequencies["A"], np.array([2.0, 0.0, 0.0, 0.0]))
        )
        m = aln.substitutions
        self.assertEqual(m["A", "A"], 1.0)
        self.assertEqual(m["C", "C"], 1.0)
        self.assertEqual(m["G", "G"], 1.0)
        self.assertEqual(m["T", "T"], 1.0)

        # Partially-defined Seq where an insertion runs over undefined sequence
        s_partial = Seq({0: b"AC", 6: b"GT"}, length=8)
        aln_p = Align.Alignment(
            [s_partial, Seq("ACGT")], np.array([[0, 2, 6, 8], [0, 2, 2, 4]])
        )
        # Note: step [4] in row 0 vs [0] in row 1 is a 4-base insertion of undefined bases
        # Verify UndefinedSequenceError propagates cleanly via fallback
        from Bio.Seq import UndefinedSequenceError

        with self.assertRaises(UndefinedSequenceError):
            np.asarray(aln_p)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
