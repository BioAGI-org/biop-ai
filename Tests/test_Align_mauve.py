# Copyright 2006-2014 by Peter Cock.  All rights reserved.
# Revisions copyright 2011 Brandon Invergo. All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Bio.Align.mauve module."""

import unittest
from io import StringIO

import support

from Bio import Align
from Bio import SeqIO

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align.mauve."
    ) from None


class TestCombinedFile(unittest.TestCase):
    # Generate the output file combined.xmfa by running
    # progressiveMauve combined.fa --output=combined.xmfa
    @classmethod
    def setUpClass(cls):
        path = support.DATA / "Mauve" / "combined.fa"
        with SeqIO.parse(path, "fasta") as records:
            cls.sequences = {str(i): record.seq for i, record in enumerate(records)}

    def check_alignments(self, alignments):
        metadata = alignments.metadata
        self.assertEqual(
            metadata,
            {
                "FormatVersion": "Mauve1",
                "File": "combined.fa",
                "BackboneFile": "combined.xmfa.bbcols",
            },
        )
        identifiers = alignments.identifiers
        self.assertEqual(identifiers, ["0", "1", "2"])
        saved = list(alignments)
        with self.assertRaises(StopIteration):
            next(alignments)
        self.assertEqual(
            [(a.shape, [s.id for s in a.sequences]) for a in saved],
            [
                ((3, 49), ["0", "1", "2"]),
                ((1, 1), ["0"]),
                ((1, 1), ["0"]),
                ((1, 41), ["1"]),
                ((1, 1), ["2"]),
                ((1, 1), ["2"]),
            ],
        )

        # Verify first block in detail (reverse strand, empty row, forward strand)
        aln0 = saved[0]
        self.assertEqual(
            repr(aln0.sequences[0].seq),
            "Seq({1: 'AAAAGGAAAGTACGGCCCGGCCACTCCGGGTGTGTGCTAGGAGGGCTT'}, length=49)",
        )
        self.assertEqual(aln0.sequences[1].seq, "")
        self.assertEqual(
            repr(aln0.sequences[2].seq),
            "Seq({1: 'AAGCCCTGCGCGCTCAGCCGGAGTGTCCCGGGCCCTGCTTTCCTTTT'}, length=48)",
        )
        self.assertTrue(
            np.array_equal(
                aln0.coordinates,
                np.array(
                    [
                        [49, 40, 38, 21, 21, 1],
                        [0, 0, 0, 0, 0, 0],
                        [1, 10, 10, 27, 28, 48],
                    ]
                ),
            )
        )
        self.assertEqual(
            aln0.format("mauve", metadata, identifiers),
            "> 1:2-49 - combined.fa\n"
            "AAGCCCTCCTAGCACACACCCGGAGTGG-CCGGGCCGTACTTTCCTTTT\n"
            "> 2:0-0 + combined.fa\n"
            "-------------------------------------------------\n"
            "> 3:2-48 + combined.fa\n"
            "AAGCCCTGC--GCGCTCAGCCGGAGTGTCCCGGGCCCTGCTTTCCTTTT\n"
            "=\n",
        )

        # Verify array representation and sequence re-attachment on all blocks
        for aln in saved:
            rows = [aln[i] for i in range(len(aln))]
            arr = np.array(aln, "U")
            self.assertEqual(arr.shape, aln.shape)
            for i, row in enumerate(rows):
                self.assertEqual("".join(arr[i]), row)
            for record in aln.sequences:
                record.seq = self.sequences[record.id]
            for i, row in enumerate(rows):
                self.assertEqual(aln[i], row)

    def test_parse(self):
        path = support.DATA / "Mauve" / "combined.xmfa"
        with open(path) as stream:
            alignments = Align.parse(stream, "mauve")
            self.check_alignments(alignments)
            self.check_alignments(iter(alignments))
        with Align.parse(path, "mauve") as alignments:
            self.check_alignments(alignments)
        with self.assertRaises(AttributeError):
            alignments._stream
        with Align.parse(path, "mauve") as alignments:
            pass
        with self.assertRaises(AttributeError):
            alignments._stream

    def test_write_read(self):
        path = support.DATA / "Mauve" / "combined.xmfa"
        data = path.read_text()
        output = StringIO()
        n = Align.write(Align.parse(StringIO(data), "mauve"), output, "mauve")
        self.assertEqual(n, 6)
        self.assertEqual(output.getvalue(), data)


class TestSeparateFiles(unittest.TestCase):
    # Generate the output file separate.xmfa by running
    # progressiveMauve --solid-seeds equCab1.fa canFam2.fa mm9.fa --output=separate.xmfa
    @classmethod
    def setUpClass(cls):
        cls.sequences = {
            f"{species}.fa": SeqIO.read(
                support.DATA / "Mauve" / f"{species}.fa", "fasta"
            ).seq
            for species in ("equCab1", "canFam2", "mm9")
        }

    def test_parse(self):
        path = support.DATA / "Mauve" / "separate.xmfa"
        with Align.parse(path, "mauve") as alignments:
            self.assertEqual(
                alignments.metadata,
                {
                    "FormatVersion": "Mauve1",
                    "BackboneFile": "separate.xmfa.bbcols",
                },
            )
            self.assertEqual(
                alignments.identifiers, ["equCab1.fa", "canFam2.fa", "mm9.fa"]
            )
            saved = list(alignments)
            with self.assertRaises(StopIteration):
                next(alignments)

        self.assertEqual(
            [(a.shape, [s.id for s in a.sequences]) for a in saved],
            [
                ((3, 52), ["equCab1.fa", "canFam2.fa", "mm9.fa"]),
                ((1, 22), ["mm9.fa"]),
            ],
        )
        self.assertEqual(
            saved[0][0], "TAAGCCCTCCTAGCACACACCCGGAGTGGCC-GGGCCGTAC-TTTCCTTTTC"
        )
        self.assertEqual(
            saved[0][1], "CAAGCCCTGC--GCGCTCAGCCGGAGTGTCCCGGGCCCTGC-TTTCCTTTTC"
        )
        self.assertEqual(
            saved[0][2], "---------------------------------GGATCTACTTTTCCTCTTC"
        )
        self.assertEqual(saved[1][0], "CTGGCGTCCGGAGCTGGGACGT")

        for aln in saved:
            rows = [aln[i] for i in range(len(aln))]
            for record in aln.sequences:
                record.seq = self.sequences[record.id]
            for i, row in enumerate(rows):
                self.assertEqual(aln[i], row)

    def test_write_read(self):
        path = support.DATA / "Mauve" / "separate.xmfa"
        data = path.read_text()
        output = StringIO()
        n = Align.write(Align.parse(StringIO(data), "mauve"), output, "mauve")
        self.assertEqual(n, 2)
        self.assertEqual(output.getvalue(), data)


class TestMauveBasic(unittest.TestCase):
    def test_empty(self):
        with self.assertRaisesRegex(ValueError, "Empty file."):
            Align.parse(StringIO(), "mauve")


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
