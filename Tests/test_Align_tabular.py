# Copyright 2021 by Michiel de Hoon.  All rights reserved.
#
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Bio.Align.tabular module."""

import io
import unittest
from tempfile import NamedTemporaryFile
from typing import ClassVar

import support

from Bio import Align
from Bio import SeqIO
from Bio.Align import substitution_matrices
from Bio.Seq import Seq

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align.tabular."
    ) from None

substitution_matrix = substitution_matrices.load("BLOSUM62")


class _FastaTabularMixin:
    """Shared verification helpers for FASTA -m 8CB (BTOP) and -m 8CC (CIGAR) tests."""

    def check_fasta_alignments(
        self,
        alignments,
        expected_metadata,
        expected_query_id,
        expected_count,
        representatives,
        matrix=None,
    ):
        for key, value in expected_metadata.items():
            self.assertEqual(alignments.metadata[key], value)

        parsed = []
        for alignment in alignments:
            self.assertEqual(len(alignment), 2)
            self.assertEqual(alignment.sequences[1].id, expected_query_id)
            self.assertIn(alignment.sequences[0].id, self.targets)
            self.assertEqual(len(alignment.sequences[1].seq), len(self.query))
            self.assertIsNotNone(alignment.coordinates)
            self.assertEqual(alignment.coordinates.shape[0], 2)

            aligned = alignment.aligned
            aligned_t = sum(abs(end - start) for start, end in aligned[0])
            aligned_q = sum(abs(end - start) for start, end in aligned[1])
            self.assertEqual(aligned_t, aligned_q)
            self.assertGreater(aligned_t, 0)
            self.assertEqual(alignment.shape[0], 2)
            self.assertGreaterEqual(alignment.shape[1], aligned_t)

            parsed.append(alignment)

        self.assertEqual(len(parsed), expected_count)

        for idx, spec in representatives.items():
            alignment = parsed[idx]
            self.assertEqual(alignment.sequences[0].id, spec["target_id"])
            self.assertEqual(alignment.shape, spec["shape"])
            self.assertTrue(
                np.array_equal(alignment.coordinates, np.array(spec["coordinates"]))
            )
            self.assertAlmostEqual(
                alignment.annotations["% identity"], spec["pct_identity"]
            )
            self.assertEqual(alignment.annotations["mismatches"], spec["mismatches"])
            self.assertEqual(alignment.annotations["gap opens"], spec["gap_opens"])
            self.assertAlmostEqual(
                alignment.annotations["evalue"],
                spec["evalue"],
                delta=max(abs(spec["evalue"]) * 1e-6, 1e-300),
            )
            self.assertAlmostEqual(
                alignment.annotations["bit score"], spec["bit_score"]
            )

            if "raw_str_prefix" in spec:
                self.assertTrue(str(alignment).startswith(spec["raw_str_prefix"]))

            alignment.sequences[0].seq = self.targets[alignment.sequences[0].id]
            alignment.sequences[1].seq = self.query
            self.assertEqual(len(alignment[0]), alignment.shape[1])
            self.assertEqual(len(alignment[1]), alignment.shape[1])
            if "aligned_target" in spec:
                self.assertEqual(alignment[0], spec["aligned_target"])
            if "aligned_query" in spec:
                self.assertEqual(alignment[1], spec["aligned_query"])

            counts = (
                alignment.counts(matrix) if matrix is not None else alignment.counts()
            )
            self.assertEqual(counts.aligned, spec["counts_aligned"])
            self.assertEqual(counts.identities, spec["counts_identities"])
            self.assertEqual(counts.mismatches, spec["counts_mismatches"])
            self.assertEqual(counts.gaps, spec["counts_gaps"])
            if "counts_positives" in spec:
                self.assertEqual(counts.positives, spec["counts_positives"])


class TestFastaProtein(_FastaTabularMixin, unittest.TestCase):
    query = Seq(
        "MPMILGYWNVRGLTHPIRMLLEYTDSSYDEKRYTMGDAPDFDRSQWLNEKFKLGLDFPNLPYLIDGSHKITQSNAILRYLARKHHLDGETEEERIRADIVENQVMDTRMQLIMLCYNPDFEKQKPEFLKTIPEKMKLYSEFLGKRPWFAGDKVTYVDFLAYDILDQYRMFEPKCLDAFPNLRDFLARFEGLKKISAYMKSSRYIATPIFSKMAHWSNK"
    )

    filename = support.DATA / "Fasta" / "protein_lib.fa"
    with SeqIO.parse(filename, "fasta") as records:
        targets = {record.id: record.seq.upper() for record in records}

    # Common coordinates & sequence expectations shared by m8CB (BTOP) and m8CC (CIGAR)
    COMMON_REPS: ClassVar[dict[int, dict]] = {
        0: {
            "target_id": "sp|P09488|GSTM1_HUMAN",
            "shape": (2, 218),
            "coordinates": [[0, 218], [0, 218]],
            "pct_identity": 77.98,
            "mismatches": 48,
            "gap_opens": 0,
            "raw_str_prefix": (
                "sp|P09488         0 "
                "????????????????????????????????????????????????????????????\n"
                "                  0 "
                "||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||\n"
                "sp|P10649         0 "
                "????????????????????????????????????????????????????????????\n"
            ),
            "aligned_target": "MPMILGYWDIRGLAHAIRLLLEYTDSSYEEKKYTMGDAPDYDRSQWLNEKFKLGLDFPNLPYLIDGAHKITQSNAILCYIARKHNLCGETEEEKIRVDILENQTMDNHMQLGMICYNPEFEKLKPKYLEELPEKLKLYSEFLGKRPWFAGNKITFVDFLVYDVLDLHRIFEPKCLDAFPNLKDFISRFEGLEKISAYMKSSRFLPRPVFSKMAVWGNK",
            "aligned_query": "MPMILGYWNVRGLTHPIRMLLEYTDSSYDEKRYTMGDAPDFDRSQWLNEKFKLGLDFPNLPYLIDGSHKITQSNAILRYLARKHHLDGETEEERIRADIVENQVMDTRMQLIMLCYNPDFEKQKPEFLKTIPEKMKLYSEFLGKRPWFAGDKVTYVDFLAYDILDQYRMFEPKCLDAFPNLRDFLARFEGLKKISAYMKSSRYIATPIFSKMAHWSNK",
            "counts_aligned": 218,
            "counts_identities": 170,
            "counts_mismatches": 48,
            "counts_gaps": 0,
            "counts_positives": 201,
        },
        1: {
            "target_id": "sp|P00502|GSTA1_RAT",
            "shape": (2, 223),
            "coordinates": [
                [5, 33, 33, 46, 48, 58, 59, 62, 62, 101, 102, 125, 127, 142, 144, 218],
                [3, 31, 40, 53, 53, 63, 63, 66, 67, 106, 106, 129, 129, 144, 144, 218],
            ],
            "pct_identity": 29.76,
            "mismatches": 144,
            "gap_opens": 18,
            "counts_aligned": 205,
            "counts_identities": 61,
            "counts_mismatches": 144,
            "counts_gaps": 18,
            "counts_positives": 102,
        },
        6: {
            "target_id": "sp|P99998|CYC_PANTR",
            "shape": (2, 68),
            "coordinates": [
                [27, 47, 50, 58, 58, 68, 68, 73, 73, 82, 82, 88],
                [128, 148, 148, 156, 157, 167, 168, 173, 175, 184, 187, 193],
            ],
            "pct_identity": 31.03,
            "mismatches": 40,
            "gap_opens": 10,
            "counts_aligned": 58,
            "counts_identities": 18,
            "counts_mismatches": 40,
            "counts_gaps": 10,
            "counts_positives": 27,
        },
        11: {
            "target_id": "sp|P01834|IGKC_HUMAN",
            "shape": (2, 71),
            "coordinates": [
                [11, 25, 27, 67, 69, 82],
                [57, 71, 71, 111, 111, 124],
            ],
            "pct_identity": 19.40,
            "mismatches": 54,
            "gap_opens": 4,
            "counts_aligned": 67,
            "counts_identities": 13,
            "counts_mismatches": 54,
            "counts_gaps": 4,
            "counts_positives": 25,
        },
    }

    def _reps_with_scores(self, scores):
        return {
            idx: {**self.COMMON_REPS[idx], "evalue": ev, "bit_score": bs}
            for idx, (ev, bs) in scores.items()
        }

    def test_m8CB(self):
        # fasta36 -q -m 8CB seq/mgstm1.aa seq/prot_test.lseg
        path = support.DATA / "Fasta" / "protein_m8CB.txt"
        metadata = {
            "Command line": "fasta36 -q -m 8CB seq/mgstm1.aa seq/prot_test.lseg",
            "Program": "FASTA",
            "Version": "36.3.8h May, 2020",
            "Database": "seq/prot_test.lseg",
        }
        reps = self._reps_with_scores(
            {0: (6.1e-78, 275.6), 1: (3.1e-13, 60.7), 6: (2.7, 16.4), 11: (6.3, 14.9)}
        )

        # Test context manager, re-iteration, stream closing, and file-like streams
        with Align.parse(path, "tabular") as alignments:
            self.check_fasta_alignments(
                alignments,
                metadata,
                "sp|P10649|GSTM1_MOUSE",
                12,
                reps,
                substitution_matrix,
            )
            alignments = iter(alignments)
            self.check_fasta_alignments(
                alignments,
                metadata,
                "sp|P10649|GSTM1_MOUSE",
                12,
                reps,
                substitution_matrix,
            )
        with self.assertRaises(AttributeError):
            alignments._stream

        with Align.parse(path, "tabular") as alignments:
            pass
        with self.assertRaises(AttributeError):
            alignments._stream

        with open(path) as stream:
            data = stream.read()
        with NamedTemporaryFile("w+t") as stream:
            stream.write(data)
            stream.seek(0)
            alignments = Align.parse(stream, "tabular")
            self.check_fasta_alignments(
                alignments,
                metadata,
                "sp|P10649|GSTM1_MOUSE",
                12,
                reps,
                substitution_matrix,
            )

    def test_m8CC(self):
        # fasta36 -q -m 8CC seq/mgstm1.aa seq/prot_test.lseg
        path = support.DATA / "Fasta" / "protein_m8CC.txt"
        metadata = {
            "Command line": "fasta36 -q -m 8CC seq/mgstm1.aa seq/prot_test.lseg",
            "Program": "FASTA",
            "Version": "36.3.8h May, 2020",
            "Database": "seq/prot_test.lseg",
        }
        reps = self._reps_with_scores(
            {0: (7.6e-83, 291.9), 1: (4.4e-14, 63.5), 6: (2.7, 16.5), 11: (6.4, 14.9)}
        )
        with Align.parse(path, "tabular") as alignments:
            self.check_fasta_alignments(
                alignments,
                metadata,
                "sp|P10649|GSTM1_MOUSE",
                12,
                reps,
                substitution_matrix,
            )


class TestFastaNucleotide(_FastaTabularMixin, unittest.TestCase):
    query = Seq(
        "ATGCCTATGATACTGGGATACTGGAACGTCCGCGGACTGACACACCCGATCCGCATGCTCCTGGAATACACAGACTCAAGCTATGATGAGAAGAGATACACCATGGGTGACGCTCCCGACTTTGACAGAAGCCAGTGGCTGAATGAGAAGTTCAAGCTGGGCCTGGACTTTCCCAATCTGCCTTACTTGATCGATGGATCACACAAGATCACCCAGAGCAATGCCATCCTGCGCTACCTTGCCCGAAAGCACCACCTGGATGGAGAGACAGAGGAGGAGAGGATCCGTGCAGACATTGTGGAGAACCAGGTCATGGACACCCGCATGCAGCTCATCATGCTCTGTTACAACCCTGACTTTGAGAAGCAGAAGCCAGAGTTCTTGAAGACCATCCCTGAGAAAATGAAGCTCTACTCTGAGTTCCTGGGCAAGAGGCCATGGTTTGCAGGGGACAAGGTCACCTATGTGGATTTCCTTGCTTATGACATTCTTGACCAGTACCGTATGTTTGAGCCCAAGTGCCTGGACGCCTTCCCAAACCTGAGGGACTTCCTGGCCCGCTTCGAGGGCCTCAAGAAGATCTCTGCCTACATGAAGAGTAGCCGCTACATCGCAACACCTATATTTTCAAAGATGGCCCACTGGAGTAACAAGTAG"
    )

    filename = support.DATA / "Fasta" / "nucleotide_lib.fa"
    with SeqIO.parse(filename, "fasta") as records:
        targets = {record.id: record.seq.upper() for record in records}

    COMMON_REPS: ClassVar[dict[int, dict]] = {
        0: {
            "target_id": "pGT875",
            "shape": (2, 657),
            "coordinates": [[37, 694], [0, 657]],
            "pct_identity": 100.00,
            "mismatches": 0,
            "gap_opens": 0,
            "counts_aligned": 657,
            "counts_identities": 657,
            "counts_mismatches": 0,
            "counts_gaps": 0,
        },
        6: {
            # Reverse-strand ungapped alignment
            "target_id": "OCDHPR",
            "shape": (2, 12),
            "coordinates": [[1499, 1511], [316, 304]],
            "pct_identity": 100.00,
            "mismatches": 0,
            "gap_opens": 0,
            "aligned_target": "CCATGACCTGGT",
            "aligned_query": "CCATGACCTGGT",
            "counts_aligned": 12,
            "counts_identities": 12,
            "counts_mismatches": 0,
            "counts_gaps": 0,
        },
        11: {
            # Reverse-strand gapped alignment
            "target_id": "BTGST",
            "shape": (2, 74),
            "coordinates": [
                [280, 304, 304, 312, 312, 351],
                [378, 354, 353, 345, 343, 304],
            ],
            "pct_identity": 59.15,
            "mismatches": 29,
            "gap_opens": 3,
            "counts_aligned": 71,
            "counts_identities": 42,
            "counts_mismatches": 29,
            "counts_gaps": 3,
        },
    }

    def _reps_with_scores(self, scores):
        return {
            idx: {**self.COMMON_REPS[idx], "evalue": ev, "bit_score": bs}
            for idx, (ev, bs) in scores.items()
        }

    def test_m8CB(self):
        # fasta36 -m 8CB seq/mgstm1.nt seq/gst.nlib
        path = support.DATA / "Fasta" / "nucleotide_m8CB.txt"
        metadata = {
            "Command line": "fasta36 -m 8CB seq/mgstm1.nt seq/gst.nlib",
            "Program": "FASTA",
            "Version": "36.3.8h May, 2020",
            "Database": "seq/gst.nlib",
        }
        reps = self._reps_with_scores(
            {0: (3.6e-194, 666.0), 6: (0.071, 27.2), 11: (0.56, 24.2)}
        )
        with Align.parse(path, "tabular") as alignments:
            self.check_fasta_alignments(alignments, metadata, "pGT875", 12, reps)

    def test_m8CC(self):
        # fasta36 -m 8CC seq/mgstm1.nt seq/gst.nlib
        path = support.DATA / "Fasta" / "nucleotide_m8CC.txt"
        metadata = {
            "Command line": "fasta36 -m 8CC seq/mgstm1.nt seq/gst.nlib",
            "Program": "FASTA",
            "Version": "36.3.8h May, 2020",
            "Database": "seq/gst.nlib",
        }
        reps = self._reps_with_scores(
            {0: (4.6e-191, 655.6), 6: (0.09, 26.8), 11: (0.68, 23.9)}
        )
        with Align.parse(path, "tabular") as alignments:
            self.check_fasta_alignments(alignments, metadata, "pGT875", 12, reps)

        # BTOP (m8CB) and CIGAR (m8CC) must yield identical IDs and coordinates
        with (
            Align.parse(
                support.DATA / "Fasta" / "nucleotide_m8CB.txt", "tabular"
            ) as m8cb,
            Align.parse(path, "tabular") as m8cc,
        ):
            for a, b in zip(m8cb, m8cc):
                self.assertEqual(a.target.id, b.target.id)
                self.assertEqual(a.query.id, b.query.id)
                self.assertTrue(np.array_equal(a.coordinates, b.coordinates))


class TestFastaBasic(unittest.TestCase):
    def test_empty(self):
        stream = io.StringIO()
        with self.assertRaisesRegex(ValueError, "Empty file."):
            Align.parse(stream, "tabular")


class TestBlast(unittest.TestCase):
    def _parse_blast(self, filename, expected_metadata, expected_count):
        path = support.DATA / "Blast" / filename
        with open(path) as stream:
            alignments = Align.parse(stream, "tabular")
            self.assertEqual(alignments.metadata, expected_metadata)
            items = list(alignments)
            self.assertEqual(len(items), expected_count)
        return items

    def _assert_zero_counts(self, alignment):
        counts = alignment.counts()
        self.assertEqual(counts.aligned, 0)
        self.assertEqual(counts.identities, 0)
        self.assertEqual(counts.mismatches, 0)
        self.assertEqual(counts.gaps, 0)

    def test_query_seq_unsupported_program(self):
        stream = io.StringIO(
            """\
# BLASTN 2.2.26+
# Query: q1
# Database: db
# Fields: query id, subject id, query seq
# 1 hits found
q1\ts1\tACGT
# BLAST processed 1 queries
"""
        )
        alignments = Align.parse(stream, "tabular")
        with self.assertRaisesRegex(NotImplementedError, "BLASTN"):
            next(alignments)

    def test_missing_header_and_empty_files(self):
        cases = [
            ("tab_2226_tblastn_001.txt", "Missing header."),
            ("tab_2226_tblastn_002.txt", "Empty file."),
            ("tab_2226_tblastn_003.txt", "Missing header."),
            ("tab_2226_tblastn_004.txt", "Missing header."),
            ("tab_2226_tblastn_009.txt", "Missing header."),
        ]
        for filename, message in cases:
            with self.subTest(filename=filename):
                path = support.DATA / "Blast" / filename
                with open(path) as stream, self.assertRaisesRegex(ValueError, message):
                    Align.parse(stream, "tabular")

    def test_2226_tblastn_standard_fields(self):
        # Standard 12-column tabular output without BTOP (coordinates are empty)
        minirefseq = {
            "Program": "TBLASTN",
            "Version": "2.2.26+",
            "Database": "db/minirefseq_mrna",
        }
        cases = [
            (
                "tab_2226_tblastn_005.txt",
                minirefseq,
                12,
                {
                    0: (
                        "gi|16080617|ref|NP_391444.1|",
                        "gi|145479850|ref|XM_001425911.1|",
                        (30, 73),
                        (1743, 1872),
                        1e-05,
                        34.7,
                        34.88,
                        43,
                        28,
                        0,
                    ),
                    3: (
                        "gi|11464971:4-101",
                        "gi|350596019|ref|XM_003360601.2|",
                        (0, 98),
                        (94, 388),
                        2e-67,
                        199.0,
                        95.92,
                        98,
                        4,
                        0,
                    ),
                    11: (
                        "gi|11464971:4-101",
                        "gi|365982352|ref|XM_003667962.1|",
                        (11, 54),
                        (3180, 3336),
                        1.7,
                        19.6,
                        30.77,
                        52,
                        27,
                        1,
                    ),
                },
            ),
            (
                "tab_2226_tblastn_007.txt",
                minirefseq,
                3,
                {
                    0: (
                        "gi|16080617|ref|NP_391444.1|",
                        "gi|145479850|ref|XM_001425911.1|",
                        (30, 73),
                        (1743, 1872),
                        1e-05,
                        34.7,
                        34.88,
                        43,
                        28,
                        0,
                    ),
                    2: (
                        "gi|16080617|ref|NP_391444.1|",
                        "gi|115975252|ref|XM_001180111.1|",
                        (43, 94),
                        (1056, 1233),
                        1e-04,
                        31.6,
                        33.90,
                        59,
                        31,
                        1,
                    ),
                },
            ),
            (
                "tab_2226_tblastn_008.txt",
                minirefseq,
                9,
                {
                    0: (
                        "gi|11464971:4-101",
                        "gi|350596019|ref|XM_003360601.2|",
                        (0, 98),
                        (94, 388),
                        2e-67,
                        199.0,
                        95.92,
                        98,
                        4,
                        0,
                    ),
                    8: (
                        "gi|11464971:4-101",
                        "gi|365982352|ref|XM_003667962.1|",
                        (11, 54),
                        (3180, 3336),
                        1.7,
                        19.6,
                        30.77,
                        52,
                        27,
                        1,
                    ),
                },
            ),
            (
                "tab_2226_tblastn_012.txt",
                {
                    "Program": "TBLASTN",
                    "Version": "2.2.26+",
                    "RID": "X76FDCG9016",
                    "Database": "refseq_rna",
                },
                12,
                {
                    0: (
                        "gi|16080617|ref|NP_391444.1|",
                        "gi|145479850|ref|XM_001425911.1|",
                        (30, 73),
                        (1743, 1872),
                        0.76,
                        34.7,
                        34.88,
                        43,
                        28,
                        0,
                    ),
                    3: (
                        "gi|11464971:4-101",
                        "gi|354480463|ref|XM_003502378.1|",
                        (0, 98),
                        (75, 369),
                        1e-63,
                        205.0,
                        100.00,
                        98,
                        0,
                        0,
                    ),
                    11: (
                        "gi|11464971:4-101",
                        "gi|390474391|ref|XM_002757683.2|",
                        (0, 98),
                        (160, 454),
                        1e-61,
                        202.0,
                        97.96,
                        98,
                        2,
                        0,
                    ),
                },
            ),
        ]
        for filename, metadata, expected_count, reps in cases:
            with self.subTest(filename=filename):
                items = self._parse_blast(filename, metadata, expected_count)
                for a in items:
                    self.assertTrue(
                        np.array_equal(a.coordinates, np.array([[0, 0], [0, 0]]))
                    )
                    self._assert_zero_counts(a)
                for idx, (
                    qid,
                    tid,
                    (qstart, qend),
                    (tstart, tend),
                    evalue,
                    bit_score,
                    pct_id,
                    aln_len,
                    mismatches,
                    gap_opens,
                ) in reps.items():
                    a = items[idx]
                    self.assertEqual(a.query.id, qid)
                    self.assertEqual(a.target.id, tid)
                    self.assertEqual(a.query.annotations["start"], qstart)
                    self.assertEqual(a.query.annotations["end"], qend)
                    self.assertEqual(a.target.annotations["start"], tstart)
                    self.assertEqual(a.target.annotations["end"], tend)
                    self.assertAlmostEqual(
                        a.annotations["evalue"],
                        evalue,
                        delta=max(abs(evalue) * 1e-6, 1e-300),
                    )
                    self.assertAlmostEqual(a.annotations["bit score"], bit_score)
                    self.assertAlmostEqual(a.annotations["% identity"], pct_id)
                    self.assertEqual(a.annotations["alignment length"], aln_len)
                    self.assertEqual(a.annotations["mismatches"], mismatches)
                    self.assertEqual(a.annotations["gap opens"], gap_opens)

    def test_2226_tblastn_010_custom_fields(self):
        # Custom 4-field subset: evalue, bit score, query id, subject id
        metadata = {
            "Program": "TBLASTN",
            "Version": "2.2.26+",
            "Database": "db/minirefseq_mrna",
        }
        items = self._parse_blast("tab_2226_tblastn_010.txt", metadata, 12)
        for a in items:
            self.assertEqual(set(a.annotations), {"evalue", "bit score"})
            self._assert_zero_counts(a)

        self.assertEqual(items[0].query.id, "gi|16080617|ref|NP_391444.1|")
        self.assertEqual(items[0].target.id, "gi|145479850|ref|XM_001425911.1|")
        self.assertAlmostEqual(items[0].annotations["evalue"], 1e-05)
        self.assertAlmostEqual(items[0].annotations["bit score"], 34.7)

        self.assertEqual(items[3].query.id, "gi|11464971:4-101")
        self.assertEqual(items[3].target.id, "gi|350596019|ref|XM_003360601.2|")
        self.assertAlmostEqual(items[3].annotations["evalue"], 2e-67, delta=1e-70)
        self.assertAlmostEqual(items[3].annotations["bit score"], 199.0)

    def test_2226_tblastn_011_full_fields_with_btop(self):
        # 33-field TBLASTN output with query/subject sequences, score, frames, and BTOP
        metadata = {
            "Program": "TBLASTN",
            "Version": "2.2.26+",
            "Database": "db/minirefseq_mrna",
        }
        items = self._parse_blast("tab_2226_tblastn_011.txt", metadata, 12)
        for a in items:
            counts = a.counts(substitution_matrix)
            self.assertEqual(counts.identities, a.annotations["identical"])
            self.assertEqual(counts.mismatches, a.annotations["mismatches"])
            self.assertEqual(counts.gaps, a.annotations["gaps"])
            self.assertEqual(counts.positives, a.annotations["positives"])

        # Ungapped first hit
        first = items[0]
        self.assertEqual(first.query.id, "gi|16080617|ref|NP_391444.1|")
        self.assertEqual(
            first.query.description,
            "membrane bound lipoprotein [Bacillus subtilis subsp. subtilis str. 168]",
        )
        self.assertEqual(first.query.annotations["gi"], "0")
        self.assertEqual(
            first.query.annotations["acc."], "gi|16080617|ref|NP_391444.1|"
        )
        self.assertEqual(
            first.query.annotations["acc.ver"], "gi|16080617|ref|NP_391444.1|"
        )
        self.assertEqual(first.query.annotations["frame"], "0")
        self.assertEqual(len(first.query.seq), 102)
        self.assertEqual(first.target.id, "gi|145479850|ref|XM_001425911.1|")
        self.assertEqual(first.target.annotations["length"], 4632)
        self.assertEqual(first.target.annotations["start"], 1743)
        self.assertEqual(first.target.annotations["end"], 1872)
        self.assertEqual(first.target.annotations["frame"], "1")
        self.assertEqual(
            first.target.seq, "PKTATGTKKGTIIGLLSIHTILFILTSHALSLEVKEQT*KDID"
        )
        self.assertEqual(
            first.query.seq[30:73], "PDSNIETKEGTYVGLADTHTIEVTVDNEPVSLDITEESTSDLD"
        )
        self.assertTrue(
            np.array_equal(first.coordinates, np.array([[0, 43], [30, 73]]))
        )
        self.assertEqual(
            str(first),
            """\
gi|145479         0 PKTATGTKKGTIIGLLSIHTILFILTSHALSLEVKEQT*KDID 43
                  0 |.....||.||..||...|||.........||...|....|.| 43
gi|160806        30 PDSNIETKEGTYVGLADTHTIEVTVDNEPVSLDITEESTSDLD 73
""",
        )
        self.assertEqual(first.score, 78)
        self.assertEqual(first.shape, (2, 43))
        self.assertAlmostEqual(first.annotations["% positives"], 60.47)
        self.assertEqual(first.annotations["query/sbjct frames"], "0/1")

        # Gapped hit
        gapped = items[1]
        self.assertEqual(gapped.target.id, "gi|72012412|ref|XM_777959.1|")
        self.assertTrue(
            np.array_equal(
                gapped.coordinates, np.array([[0, 35, 43, 59], [43, 78, 78, 94]])
            )
        )
        self.assertEqual(gapped.score, 70)
        self.assertEqual(gapped.annotations["gap opens"], 1)
        self.assertEqual(gapped.annotations["gaps"], 8)

        # Second query hit (after multi-query header switch)
        second_query = items[3]
        self.assertEqual(second_query.query.id, "gi|11464971:4-101")
        self.assertEqual(len(second_query.query.seq), 98)
        self.assertEqual(second_query.score, 506)
        self.assertTrue(
            np.array_equal(second_query.coordinates, np.array([[0, 98], [0, 98]]))
        )

    def test_2228_tblastn_001_no_subject_id(self):
        # Only evalue, subject ids, query id -> target.id is None
        metadata = {
            "Program": "TBLASTN",
            "Version": "2.2.28+",
            "RID": "M6BMVNA2015",
            "Database": "nr",
        }
        items = self._parse_blast("tab_2228_tblastn_001.txt", metadata, 10)
        for a in items:
            self.assertEqual(a.query.id, "gi|148227874|ref|NP_001088636.1|")
            self.assertIsNone(a.target.id)
            self.assertIn("ids", a.target.annotations)
            self.assertEqual(set(a.annotations), {"evalue"})
            self._assert_zero_counts(a)

        self.assertEqual(
            items[0].target.annotations["ids"],
            "gi|148227873|ref|NM_001095167.1|;gi|55250552|gb|BC086280.1|",
        )
        self.assertAlmostEqual(items[0].annotations["evalue"], 0.0)
        self.assertEqual(
            items[-1].target.annotations["ids"],
            "gi|410910671|ref|XM_003968765.1|",
        )
        self.assertAlmostEqual(items[-1].annotations["evalue"], 8e-173, delta=1e-176)

    def test_2228_tblastx_001_all_44_fields(self):
        # 243 TBLASTX alignments with RID metadata and all 44 tabular fields
        metadata = {
            "Program": "TBLASTX",
            "Version": "2.2.28+",
            "RID": "P06P5RN0015",
            "Database": "refseq_rna",
        }
        items = self._parse_blast("tab_2228_tblastx_001.txt", metadata, 243)

        # Invariants across all 243 alignments
        for a in items:
            self.assertEqual(a.query.id, "gi|296147483:1-350")
            self.assertIsNotNone(a.target.id)
            self.assertIsNotNone(a.score)
            self.assertEqual(a.shape, (2, len(a.query.seq)))
            self.assertEqual(len(a.query.seq), len(a.target.seq))
            counts = a.counts(substitution_matrix)
            self.assertEqual(counts.identities, a.annotations["identical"])
            self.assertEqual(counts.mismatches, a.annotations["mismatches"])
            self.assertEqual(counts.gaps, a.annotations["gaps"])

        # [0]: forward/forward, 100% identity, verify all 44 fields
        first = items[0]
        self.assertEqual(
            first.query.description,
            "Saccharomyces cerevisiae S288c Mon2p (MON2) mRNA, complete cds",
        )
        self.assertEqual(first.query.annotations["gi"], "0")
        self.assertEqual(first.query.annotations["acc."], "gi|296147483:1-350")
        self.assertEqual(first.query.annotations["acc.ver"], "gi|296147483:1-350")
        self.assertEqual(first.query.annotations["frame"], "2")
        self.assertEqual(first.query.annotations["start"], 1)
        self.assertEqual(first.query.annotations["end"], 349)

        self.assertEqual(first.target.id, "gi|296147483|ref|NM_001183135.1|")
        self.assertEqual(
            first.target.annotations["ids"],
            "gi|296147483|ref|NM_001183135.1|;gi|116616412|gb|EF059095.1|",
        )
        self.assertEqual(first.target.annotations["gi"], "296147483")
        self.assertEqual(first.target.annotations["gis"], "296147483;116616412")
        self.assertEqual(first.target.annotations["acc."], "NM_001183135")
        self.assertEqual(first.target.annotations["accs."], "NM_001183135;EF059095")
        self.assertEqual(first.target.annotations["acc.ver"], "NM_001183135.1")
        self.assertEqual(first.target.annotations["length"], 4911)
        self.assertEqual(first.target.annotations["start"], 1)
        self.assertEqual(first.target.annotations["end"], 349)
        self.assertEqual(first.target.annotations["frame"], "2")
        self.assertEqual(first.target.annotations["tax ids"], "32630;559292")
        self.assertEqual(first.target.annotations["sci names"], "N/A;N/A")
        self.assertEqual(first.target.annotations["com names"], "N/A;N/A")
        self.assertEqual(first.target.annotations["blast names"], "N/A")
        self.assertEqual(first.target.annotations["super kingdoms"], "N/A")
        self.assertEqual(
            first.target.annotations["title"],
            "Saccharomyces cerevisiae S288c Mon2p (MON2), mRNA",
        )
        self.assertEqual(
            first.target.annotations["titles"],
            "Saccharomyces cerevisiae S288c Mon2p (MON2), mRNA<>Synthetic construct Saccharomyces cerevisiae clone FLH203015.01X MON2, complete sequence",
        )
        self.assertEqual(first.target.annotations["strand"], "N/A")
        self.assertAlmostEqual(first.target.annotations["% coverage"], 100.0)
        self.assertAlmostEqual(first.annotations["% hsp coverage"], 99.0)
        self.assertEqual(first.score, 626)
        self.assertAlmostEqual(first.annotations["evalue"], 1e-76, delta=1e-79)
        self.assertAlmostEqual(first.annotations["bit score"], 289.0)
        self.assertEqual(first.annotations["query/sbjct frames"], "2/2")
        self.assertTrue(
            np.array_equal(first.coordinates, np.array([[0, 116], [0, 116]]))
        )
        self.assertEqual(
            first.query.seq,
            "WP*TLEGLTPCKGNLKQNCVLYLPNRKEEIQPFAMLVINPLRY*KEYIVLRS*KDIRISHSLSCWLANQGMLK*RPWQCNAYRDCQPFHLFLEAGCLKFWMPSLRLLISRWRFN*K",
        )
        self.assertEqual(first.target.seq, first.query.seq)

        # [1]: reverse/reverse frames (-2/-3)
        rev = items[1]
        self.assertEqual(rev.query.annotations["start"], 349)
        self.assertEqual(rev.query.annotations["end"], 1)
        self.assertEqual(rev.target.annotations["start"], 349)
        self.assertEqual(rev.target.annotations["end"], 1)
        self.assertEqual(rev.annotations["query/sbjct frames"], "-2/-3")
        self.assertEqual(rev.score, 602)

        # [242]: last hit, reverse/forward (-1/3) with mismatches
        last = items[-1]
        self.assertEqual(last.target.id, "gi|470250072|ref|XM_004367211.1|")
        self.assertEqual(last.query.annotations["start"], 137)
        self.assertEqual(last.query.annotations["end"], 23)
        self.assertEqual(last.target.annotations["start"], 1298)
        self.assertEqual(last.target.annotations["end"], 1412)
        self.assertEqual(last.annotations["query/sbjct frames"], "-1/3")
        self.assertEqual(last.score, 42)
        self.assertAlmostEqual(last.annotations["evalue"], 8.8)
        self.assertEqual(last.annotations["identical"], 10)
        self.assertEqual(last.annotations["mismatches"], 28)
        self.assertEqual(last.annotations["positives"], 16)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
