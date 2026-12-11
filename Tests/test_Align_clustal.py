# Copyright 2006-2014 by Peter Cock.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Bio.Align.clustal module."""

import unittest
from io import StringIO
from tempfile import NamedTemporaryFile

import numpy as np
import support

from Bio import Align
from Bio.Align import substitution_matrices

substitution_matrix = substitution_matrices.load("BLOSUM62")

# (filename, expected_metadata, shape, ids, has_consensus, counts_or_None)
CLUSTAL_FIXTURES = [
    (
        "clustalw.aln",
        {"Program": "CLUSTAL", "Version": "1.81"},
        (2, 601),
        ["gi|4959044|gb|AAD34209.1|AF069", "gi|671626|emb|CAA85685.1|"],
        True,
        (472, 64, 408, 129),
    ),
    (
        "msaprobs.aln",
        {"Program": "MSAPROBS", "Version": "0.9.7"},
        (8, 298),
        [
            "V_Harveyi_PATH",
            "B_subtilis_YXEM",
            "FLIY_ECOLI",
            "Deinococcus_radiodurans",
            "B_subtilis_GlnH_homo_YCKK",
            "YA80_HAEIN",
            "E_coli_GlnH",
            "HISJ_E_COLI",
        ],
        True,
        None,
    ),
    (
        "muscle.aln",
        {"Program": "MUSCLE", "Version": "3.8"},
        (3, 687),
        ["Test1seq", "AT3G20900.1-SEQ", "AT3G20900.1-CDS"],
        True,
        None,
    ),
    (
        "kalign.aln",
        {"Program": "Kalign", "Version": "2.0"},
        (2, 27),
        ["Test1seq", "AT3G20900"],
        False,
        (26, 25, 1, 1),
    ),
    (
        "probcons.aln",
        {"Program": "PROBCONS", "Version": "1.12"},
        (5, 101),
        ["plas_horvu", "plas_chlre", "plas_anava", "plas_proho", "azup_achcy"],
        True,
        None,
    ),
]


class TestClustalReadingWriting(unittest.TestCase):
    def check_reading_writing(self, path):
        stream = StringIO()
        with Align.parse(path, "clustal") as alignments:
            n = Align.write(alignments, stream, "clustal")
            self.assertEqual(n, 1)
        with Align.parse(path, "clustal") as alignments:
            alignment = next(alignments)
        stream.seek(0)
        saved_alignments = Align.parse(stream, "clustal")
        self.assertEqual(saved_alignments.metadata, alignments.metadata)
        saved_alignment = next(saved_alignments)
        with self.assertRaises(StopIteration):
            next(saved_alignments)
        self.assertEqual(len(alignment), len(saved_alignment))
        for i, (sequence, saved_sequence) in enumerate(
            zip(alignment.sequences, saved_alignment.sequences)
        ):
            self.assertEqual(sequence.id, saved_sequence.id)
            self.assertEqual(sequence.seq, saved_sequence.seq)
            self.assertEqual(alignment[i], saved_alignment[i])

    def test_all_fixtures(self):
        for (
            filename,
            expected_meta,
            shape,
            ids,
            has_cons,
            counts_exp,
        ) in CLUSTAL_FIXTURES:
            with self.subTest(filename=filename):
                path = support.DATA / "Clustalw" / filename
                with Align.parse(path, "clustal") as alignments:
                    self.assertEqual(alignments.metadata, expected_meta)
                    alignment = next(alignments)
                    with self.assertRaises(StopIteration):
                        next(alignments)
                self.assertEqual(alignment.shape, shape)
                self.assertEqual([s.id for s in alignment.sequences], ids)
                self.assertEqual(hasattr(alignment, "column_annotations"), has_cons)
                if has_cons:
                    self.assertEqual(
                        len(alignment.column_annotations["clustal_consensus"]),
                        shape[1],
                    )
                arr = np.array(alignment, "U")
                self.assertEqual(arr.shape, shape)
                for row in range(shape[0]):
                    self.assertEqual("".join(arr[row]), alignment[row])
                if counts_exp is not None:
                    counts = alignment.counts()
                    self.assertEqual(
                        (
                            counts.aligned,
                            counts.identities,
                            counts.mismatches,
                            counts.gaps,
                        ),
                        counts_exp,
                    )
                self.check_reading_writing(path)

    def test_clustalw_streams_and_formatting(self):
        path = support.DATA / "Clustalw" / "clustalw.aln"
        with open(path) as stream:
            alignments = Align.parse(stream, "clustal")
            self.assertEqual(next(alignments).shape, (2, 601))
            self.assertEqual(next(iter(alignments)).shape, (2, 601))
        with Align.parse(path, "clustal") as alignments:
            aln = next(alignments)
        with self.assertRaises(AttributeError):
            alignments._stream
        with Align.parse(path, "clustal") as alignments:
            pass
        with self.assertRaises(AttributeError):
            alignments._stream
        with NamedTemporaryFile("w+t") as stream:
            stream.write(path.read_text())
            stream.seek(0)
            self.assertEqual(next(Align.parse(stream, "clustal")).shape, (2, 601))
        self.assertEqual(
            repr(aln),
            f"<Alignment object (2 rows x 601 columns) at 0x{id(aln):x}>",
        )
        counts = aln.counts(substitution_matrix)
        self.assertEqual(counts.positives, 126)
        self.assertIn("gi|4959044|gb|AAD34209.1|AF069", format(aln, "clustal"))
        self.assertIn("gi|495904", str(aln))

    def test_kalign_exact(self):
        path = support.DATA / "Clustalw" / "kalign.aln"
        with Align.parse(path, "clustal") as alignments:
            aln = next(alignments)
        self.assertEqual(aln[0], "GCTGGGGATGGAGAGGGAACAGAGT-T")
        self.assertEqual(aln[1], "GCTGGGGATGGAGAGGGAACAGAGTAG")
        self.assertEqual(
            format(aln, "clustal"),
            "Test1seq                            GCTGGGGATGGAGAGGGAACAGAGT-T\n"
            "AT3G20900                           GCTGGGGATGGAGAGGGAACAGAGTAG\n\n\n",
        )

    def test_empty(self):
        """Checking empty file."""
        with self.assertRaises(ValueError):
            Align.parse(StringIO(), "clustal")

    def test_blank_first_line(self):
        """A blank or whitespace-only first line names no CLUSTAL program."""
        data = (
            "CLUSTALW\n"
            "\n"
            "Test1seq             GCTGGGGATGGAGAGGGAACAGAGTT-\n"
            "AT3G20900.1-SEQ      GCTGGGGATGGAGAGGGAACAGAGTAG\n"
            "\n"
        )
        for text in ("\n" + data, "   \n" + data, " \t \n"):
            with self.subTest(text=text[:10]):
                with self.assertRaises(ValueError) as cm:
                    Align.parse(StringIO(text), "clustal")
                self.assertIn(
                    "blank first line does not name a program known to generate "
                    "CLUSTAL files",
                    str(cm.exception),
                )

    def test_clustalw_header(self):
        """Make sure we can parse a header using CLUSTALW as one word."""
        stream = StringIO(
            "CLUSTALW\n"
            "\n"
            "Test1seq             GCTGGGGATGGAGAGGGAACAGAGTT-\n"
            "AT3G20900.1-SEQ      GCTGGGGATGGAGAGGGAACAGAGTAG\n"
            "\n"
        )
        alignments = Align.parse(stream, "clustal")
        self.assertEqual(alignments.metadata["Program"], "CLUSTALW")
        self.assertNotIn("Version", alignments.metadata)
        alignment = next(alignments)
        self.assertEqual(len(alignment), 2)
        self.assertEqual(alignment[0], "GCTGGGGATGGAGAGGGAACAGAGTT-")
        self.assertEqual(alignment[1], "GCTGGGGATGGAGAGGGAACAGAGTAG")


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
