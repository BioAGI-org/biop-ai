# Copyright 2023 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Align.chain module."""

import unittest
from io import StringIO
from tempfile import NamedTemporaryFile

import support

from Bio import Align
from Bio import SeqIO
from Bio.Align import Alignment
from Bio.Seq import Seq

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align.chain."
    ) from None


class TestAlign_dna_rna(unittest.TestCase):
    # The chain file dna_rna.chain was generated from the PSL file using:
    # pslToChain dna_rna.psl dna_rna.chain

    EXPECTED = (
        {
            "shape": (2, 1711),
            "score": 176,
            "target_id": "chr3",
            "query_id": "NR_046654.1",
            "target_len": 198295559,
            "query_len": 181,
            "coordinates": [
                [42530895, 42530958, 42532020, 42532095, 42532563, 42532606],
                [181, 118, 118, 43, 43, 0],
            ],
            "counts": (181, 175, 6, 0, 1530),
        },
        {
            "shape": (2, 1714),
            "score": 170,
            "target_id": "chr3",
            "query_id": "NR_046654.1_modified",
            "target_len": 198295559,
            "query_len": 190,
            "coordinates": [
                [
                    42530895,
                    42530922,
                    42530922,
                    42530958,
                    42532020,
                    42532037,
                    42532039,
                    42532095,
                    42532563,
                    42532606,
                ],
                [185, 158, 155, 119, 119, 102, 102, 46, 46, 3],
            ],
            "counts": (179, 172, 7, 3, 1532),
        },
        {
            "shape": (2, 5407),
            "score": 182,
            "target_id": "chr3",
            "query_id": "NR_111921.1",
            "target_len": 198295559,
            "query_len": 216,
            "coordinates": [
                [48663767, 48663813, 48665640, 48665722, 48669098, 48669174],
                [0, 46, 46, 128, 128, 204],
            ],
            "counts": (204, 165, 39, 0, 5203),
        },
        {
            "shape": (2, 5409),
            "score": 175,
            "target_id": "chr3",
            "query_id": "NR_111921.1_modified",
            "target_len": 198295559,
            "query_len": 220,
            "coordinates": [
                [
                    48663767,
                    48663795,
                    48663796,
                    48663813,
                    48665640,
                    48665716,
                    48665716,
                    48665722,
                    48669098,
                    48669174,
                ],
                [3, 31, 31, 48, 48, 124, 126, 132, 132, 208],
            ],
            "counts": (203, 162, 41, 2, 5204),
        },
    )

    def setUp(self):
        data = {}
        with SeqIO.parse(support.DATA / "Blat" / "dna.fa", "fasta") as records:
            for record in records:
                name, start_end = record.id.split(":")
                assert name == "chr3"
                start, end = start_end.split("-")
                start = int(start)
                end = int(end)
                sequence = str(record.seq)
                assert len(sequence) == end - start
                data[start] = sequence
        self.dna = data
        with SeqIO.parse(support.DATA / "Blat" / "rna.fa", "fasta") as records:
            self.rna = {record.id: record.seq for record in records}

    def check_alignments(self, alignments):
        for expected in self.EXPECTED:
            alignment = next(alignments)
            self.assertEqual(alignment.shape, expected["shape"])
            self.assertEqual(len(alignment), 2)
            self.assertEqual(alignment.score, expected["score"])
            self.assertIs(alignment.sequences[0], alignment.target)
            self.assertIs(alignment.sequences[1], alignment.query)
            self.assertEqual(alignment.target.id, expected["target_id"])
            self.assertEqual(alignment.query.id, expected["query_id"])
            self.assertEqual(len(alignment.target.seq), expected["target_len"])
            self.assertEqual(len(alignment.query.seq), expected["query_len"])
            self.assertTrue(
                np.array_equal(alignment.coordinates, np.array(expected["coordinates"]))
            )
            alignment.target.seq = Seq(self.dna, length=len(alignment.target))
            alignment.query.seq = self.rna[alignment.query.id]
            aligned, identities, mismatches, insertions, deletions = expected["counts"]
            counts = alignment.counts()
            self.assertEqual(counts.aligned, aligned)
            self.assertEqual(counts.identities, identities)
            self.assertEqual(counts.mismatches, mismatches)
            self.assertEqual(counts.insertions, insertions)
            self.assertEqual(counts.deletions, deletions)
            self.assertEqual(counts.gaps, insertions + deletions)
            self.assertEqual(alignment.substitutions.alphabet, "ACGTacgt")
            self.assertEqual(int(alignment.substitutions.sum()), aligned)
        self.assertRaises(StopIteration, next, alignments)

    def test_reading(self):
        """Test parsing dna_rna.chain."""
        path = support.DATA / "Blat" / "dna_rna.chain"
        with Align.parse(path, "chain") as alignments:
            self.check_alignments(alignments)
            alignments = iter(alignments)
            self.check_alignments(alignments)
        with Align.parse(path, "chain") as alignments:
            self.check_alignments(alignments)
        with self.assertRaises(AttributeError):
            alignments._stream
        with Align.parse(path, "chain") as alignments:
            pass
        with self.assertRaises(AttributeError):
            alignments._stream
        with open(path) as stream:
            data = stream.read()
        with NamedTemporaryFile("w+t") as stream:
            stream.write(data)
            stream.seek(0)
            alignments = Align.parse(stream, "chain")
            self.check_alignments(alignments)

    def test_writing(self):
        """Test writing the alignments in dna_rna.chain."""
        path = support.DATA / "Blat" / "dna_rna.chain"
        stream = StringIO()
        with Align.parse(path, "chain") as alignments:
            n = Align.write(alignments, stream, "chain")
        self.assertEqual(n, 4)
        stream.seek(0)
        alignments = Align.parse(stream, "chain")
        self.check_alignments(alignments)


class TestAlign_dna(unittest.TestCase):
    # The chain files psl_34_00*.chain were generated from PSL files using pslToChain.

    CASES = (
        (
            "psl_34_001.chain",
            {
                "count": 22,
                "samples": [
                    (
                        0,
                        (2, 16),
                        16,
                        "chr4",
                        191154276,
                        "hg18_dna",
                        33,
                        [[61646095, 61646111], [11, 27]],
                        "chain 16 chr4 191154276 + 61646095 61646111 hg18_dna 33 + 11 27 1\n16\n\n",
                    ),
                    (
                        6,
                        (2, 48),
                        41,
                        "chr2",
                        243199373,
                        "hg19_dna",
                        50,
                        [[183925984, 183925990, 183925990, 183926028], [1, 7, 11, 49]],
                        None,
                    ),
                    (
                        -1,
                        (2, 34),
                        32,
                        "chr1",
                        249250621,
                        "hg19_dna",
                        50,
                        [[220325687, 220325721], [47, 13]],
                        None,
                    ),
                ],
            },
        ),
        ("psl_34_002.chain", {"count": 0, "samples": []}),
        (
            "psl_34_003.chain",
            {
                "count": 3,
                "samples": [
                    (
                        0,
                        (2, 16),
                        16,
                        "chr4",
                        191154276,
                        "hg18_dna",
                        33,
                        [[61646095, 61646111], [11, 27]],
                        None,
                    ),
                    (
                        -1,
                        (2, 17),
                        17,
                        "chr2",
                        243199373,
                        "hg18_dna",
                        33,
                        [[53575980, 53575997], [25, 8]],
                        None,
                    ),
                ],
            },
        ),
        (
            "psl_34_004.chain",
            {
                "count": 19,
                "samples": [
                    (
                        0,
                        (2, 41),
                        35,
                        "chr9",
                        141213431,
                        "hg19_dna",
                        50,
                        [[85737865, 85737906], [9, 50]],
                        None,
                    ),
                    (
                        3,
                        (2, 48),
                        41,
                        "chr2",
                        243199373,
                        "hg19_dna",
                        50,
                        [[183925984, 183925990, 183925990, 183926028], [1, 7, 11, 49]],
                        None,
                    ),
                    (
                        -1,
                        (2, 34),
                        32,
                        "chr1",
                        249250621,
                        "hg19_dna",
                        50,
                        [[220325687, 220325721], [47, 13]],
                        None,
                    ),
                ],
            },
        ),
        (
            "psl_34_005.chain",
            {
                "count": 22,
                "samples": [
                    (
                        0,
                        (2, 16),
                        16,
                        "chr4",
                        191154276,
                        "hg18_dna",
                        33,
                        [[61646095, 61646111], [11, 27]],
                        None,
                    ),
                    (
                        -1,
                        (2, 34),
                        32,
                        "chr1",
                        249250621,
                        "hg19_dna",
                        50,
                        [[220325687, 220325721], [47, 13]],
                        None,
                    ),
                ],
            },
        ),
    )

    def check_chain_file(self, filename, spec):
        path = support.DATA / "Blat" / filename
        with Align.parse(path, "chain") as alignments:
            records = list(alignments)
        self.assertEqual(len(records), spec["count"])
        for alignment in records:
            self.assertEqual(len(alignment), 2)
            self.assertIs(alignment.sequences[0], alignment.target)
            self.assertIs(alignment.sequences[1], alignment.query)
        for (
            idx,
            shape,
            score,
            tid,
            tlen,
            qid,
            qlen,
            coords,
            formatted,
        ) in spec["samples"]:
            alignment = records[idx]
            self.assertEqual(alignment.shape, shape)
            self.assertEqual(alignment.score, score)
            self.assertEqual(alignment.target.id, tid)
            self.assertEqual(len(alignment.target.seq), tlen)
            self.assertEqual(alignment.query.id, qid)
            self.assertEqual(len(alignment.query.seq), qlen)
            self.assertTrue(np.array_equal(alignment.coordinates, np.array(coords)))
            if formatted is not None:
                self.assertEqual(format(alignment, "chain"), formatted)

        # Round-trip through Align.write and verify all non-empty lines and coordinates.
        stream = StringIO()
        n = Align.write(records, stream, "chain")
        self.assertEqual(n, spec["count"])
        orig_lines = [line for line in path.read_text().splitlines() if line]
        written_lines = [line for line in stream.getvalue().splitlines() if line]
        self.assertEqual(written_lines, orig_lines)
        stream.seek(0)
        reparsed = list(Align.parse(stream, "chain"))
        self.assertEqual(len(reparsed), len(records))
        for orig, copy in zip(records, reparsed):
            self.assertEqual(copy.target.id, orig.target.id)
            self.assertEqual(copy.query.id, orig.query.id)
            self.assertEqual(len(copy.target.seq), len(orig.target.seq))
            self.assertEqual(len(copy.query.seq), len(orig.query.seq))
            self.assertEqual(copy.score, orig.score)
            self.assertTrue(np.array_equal(copy.coordinates, orig.coordinates))

    def test_psl_34_chain_files(self):
        """Test reading and writing psl_34_001..005 chain files."""
        for filename, spec in self.CASES:
            with self.subTest(filename=filename):
                self.check_chain_file(filename, spec)

    def test_psl_34_query_sequence_attachment(self):
        """Render the query on both strands after supplying its FASTA sequence."""
        directory = support.DATA / "Blat"
        with SeqIO.parse(directory / "fasta_34.fa", "fasta") as records:
            queries = {record.id: record.seq for record in records}
        with Align.parse(directory / "psl_34_001.chain", "chain") as alignments:
            records = list(alignments)
        first, last = records[0], records[-1]
        for alignment, expected in (
            (first, "aggtaaactgccttca"),
            (last, "ggattacaggtgtgagccaccacgcccagcccct"),
        ):
            alignment.query.seq = queries[alignment.query.id]
            self.assertEqual(alignment[1], expected)


class TestAlign_strand(unittest.TestCase):
    def test_format(self):
        """Test alignment with the target on the opposite strand."""
        sequences = ["AACAGCAGCGTGTCG", "CAGCTAGCGAA"]
        coordinates = np.array(
            [[0, 2, 2, 3, 4, 6, 6, 9, 10, 12, 15], [11, 11, 9, 8, 8, 6, 5, 2, 2, 0, 0]]
        )
        score = 8
        alignment = Alignment(sequences, coordinates)
        alignment.score = score
        chain1 = """\
chain 8 target 15 + 0 15 query 11 - 0 11
0	2	2
1	1	0
2	0	1
3	1	0
0	3	0
2

"""
        chain2 = """\
chain 8 target 15 - 0 15 query 11 + 0 11
2	3	0
3	1	0
2	0	1
1	1	0
0	2	2
0

"""
        chain3 = """\
chain 8 target 15 + 0 15 query 11 - 0 11
2	3	0
3	1	0
2	0	1
1	1	0
0	2	2
0

"""
        chain4 = """\
chain 8 target 15 - 0 15 query 11 + 0 11
0	2	2
1	1	0
2	0	1
3	1	0
0	3	0
2

"""
        self.assertEqual(
            str(alignment),
            """\
target            0 AA--CAGC-AGCGTGTCG 15
                  0 ----|-||-|||-||--- 18
query            11 --TTC-GCTAGC-TG---  0
""",
        )
        self.assertEqual(format(alignment, "chain"), chain1)
        alignment.coordinates = alignment.coordinates[:, ::-1]
        self.assertEqual(
            str(alignment),
            """\
target           15 CGACACGCT-GCTG--TT  0
                  0 ---||-|||-||-|---- 18
query             0 ---CA-GCTAGC-GAA-- 11
""",
        )
        self.assertEqual(format(alignment, "chain"), chain2)
        alignment.coordinates = alignment.coordinates[:, ::-1]
        alignment = alignment.reverse_complement()
        alignment.score = score
        self.assertEqual(
            str(alignment),
            """\
target            0 CGACACGCT-GCTG--TT 15
                  0 ---||-|||-||-|---- 18
query            11 ---CA-GCTAGC-GAA--  0
""",
        )
        self.assertEqual(format(alignment, "chain"), chain3)
        alignment.coordinates = alignment.coordinates[:, ::-1]
        self.assertEqual(
            str(alignment),
            """\
target           15 AA--CAGC-AGCGTGTCG  0
                  0 ----|-||-|||-||--- 18
query             0 --TTC-GCTAGC-TG--- 11
""",
        )
        self.assertEqual(format(alignment, "chain"), chain4)


class TestAlign_bad_sizes(unittest.TestCase):
    def test_negative_sizes(self):
        """Test that a negative block or gap size raises ValueError."""
        header = "chain 100 chr1 1000 + 100 110 q1 20 + 0 10 1\n"
        for lines, message in (
            ("5 3 3\n-2\n\n", "Negative block size -2"),
            ("5 -3 3\n2\n\n", "Negative gap size -3"),
            ("5 3 -3\n2\n\n", "Negative gap size -3"),
        ):
            with self.subTest(lines=lines), self.assertRaisesRegex(ValueError, message):
                next(Align.parse(StringIO(header + lines), "chain"))


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
