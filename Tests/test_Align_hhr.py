# Copyright 2020 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Bio.Align.hhr module."""

import io
import json
import re
import unittest
from tempfile import NamedTemporaryFile
from typing import ClassVar

import numpy as np
import support

from Bio import Align
from Bio.Align import substitution_matrices

substitution_matrix = substitution_matrices.load("BLOSUM62")


class _HhrTestMixin:
    """Shared verification helpers for HHsearch / HHblits .hhr test cases."""

    def check_length_without_parsing(self, path, expected_count):
        """Test getting the number of alignments without parsing the file."""
        with open(path) as stream:
            alignments = Align.parse(stream, "hhr")
        self.assertEqual(len(alignments), expected_count)

    def check_hhr_alignments(
        self,
        alignments,
        path,
        expected_metadata,
        expected_count,
        expected_query_id,
        has_query_ss_pred,
        representatives,
    ):
        for key, value in expected_metadata.items():
            if isinstance(value, float):
                self.assertAlmostEqual(alignments.metadata[key], value)
            else:
                self.assertEqual(alignments.metadata[key], value)
        self.assertEqual(len(alignments), expected_count)

        parsed = []
        hits = re.split(r"(?m)^>", path.read_text())[1:]
        for alignment, hit in zip(alignments, hits, strict=True):
            self.assertEqual(len(alignment), 2)
            self.assertEqual(alignment.query.id, expected_query_id)
            self.assertEqual(
                len(alignment.query.seq), expected_metadata["Match_columns"]
            )
            self.check_hit_content(alignment, hit)

            tlen = len(alignment.target.seq)
            qlen = len(alignment.query.seq)
            for key in ("Consensus", "ss_pred", "ss_dssp"):
                self.assertEqual(len(alignment.target.letter_annotations[key]), tlen)
            self.assertEqual(len(alignment.query.letter_annotations["Consensus"]), qlen)
            if has_query_ss_pred:
                self.assertEqual(
                    len(alignment.query.letter_annotations["ss_pred"]), qlen
                )
            else:
                self.assertNotIn("ss_pred", alignment.query.letter_annotations)

            self.assertIn("column score", alignment.column_annotations)
            self.assertIn("Confidence", alignment.column_annotations)
            for key in (
                "Probab",
                "Score",
                "Identities",
                "Similarity",
                "Sum_probs",
            ):
                self.assertIn(key, alignment.annotations)

            aligned = alignment.aligned
            aligned_t = sum(end - start for start, end in aligned[0])
            aligned_q = sum(end - start for start, end in aligned[1])
            self.assertEqual(aligned_t, aligned_q)
            self.assertGreater(aligned_t, 0)
            self.assertEqual(len(alignment[0]), alignment.shape[1])
            self.assertEqual(len(alignment[1]), alignment.shape[1])
            parsed.append(alignment)

        self.assertEqual(len(parsed), expected_count)
        with self.assertRaises(StopIteration):
            next(alignments)

        for idx, spec in representatives.items():
            a = parsed[idx]
            self.assertEqual(a.target.id, spec["target_id"])
            self.assertEqual(a.shape, spec["shape"])
            self.assertTrue(
                np.array_equal(a.coordinates, np.array(spec["coordinates"]))
            )
            for key, expected in spec["annotations"].items():
                self.assertAlmostEqual(
                    a.annotations[key],
                    expected,
                    delta=max(abs(expected) * 1e-6, 1e-300),
                )
            if "hmm_name" in spec:
                self.assertEqual(a.target.annotations["hmm_name"], spec["hmm_name"])
            if "hmm_description_prefix" in spec:
                self.assertTrue(
                    a.target.annotations["hmm_description"].startswith(
                        spec["hmm_description_prefix"]
                    )
                )
            if "counts" in spec:
                counts = a.counts(substitution_matrix)
                for attr, val in spec["counts"].items():
                    self.assertEqual(getattr(counts, attr), val)
        return parsed

    def check_hit_content(self, alignment, hit):
        """Read the expected labels and tracks directly from this fixture hit."""
        title, summary, *lines = hit.splitlines()
        evalue = re.search(r"\bE-value=(\S+)", summary)[1]
        self.assertEqual(alignment.annotations["E-value"], float(evalue))
        name, description = title.rstrip().split(None, 1)
        self.assertEqual(alignment.target.annotations["hmm_name"], name)
        self.assertEqual(alignment.target.annotations["hmm_description"], description)
        column_scores = "".join(line.strip() for line in lines if line.startswith(" "))
        self.assertEqual(alignment.column_annotations["column score"], column_scores)

        for side, record in (("Q", alignment.query), ("T", alignment.target)):
            rows = re.findall(
                rf"(?m)^{side} (?!Consensus |ss_)"
                r"(\S+)\s+(\d+)\s+(\S+)\s+\d+\s+\((\d+)\)",
                hit,
            )
            label, start, _, length = rows[0]
            if side == "T":
                self.assertEqual(record.id, label)
            offset = int(start) - 1
            self.assertEqual(len(record.seq), int(length))
            sequence = "".join(row[2] for row in rows).replace("-", "")
            end = offset + len(sequence)
            self.assertEqual(record.seq.defined_ranges, ((offset, end),))
            self.assertEqual(record.seq[offset:end], sequence)

            tracks = {
                "Consensus": re.findall(rf"(?m)^{side} Consensus\s+\d+\s+(\S+)", hit),
                "ss_pred": re.findall(rf"(?m)^{side} ss_pred[ 	]+(\S+)", hit),
                "ss_dssp": re.findall(rf"(?m)^{side} ss_dssp[ 	]+(\S+)", hit),
            }
            for key, pieces in tracks.items():
                if side == "T" or pieces:
                    expected = (" " * offset + "".join(pieces).replace("-", "")).ljust(
                        int(length)
                    )
                    self.assertEqual(record.letter_annotations[key], expected, key)


class TestConfidence(unittest.TestCase):
    def test_confidence_tracks(self):
        """Check every confidence character, including padding and missing data."""
        directory = support.DATA / "HHsuite"
        with open(directory / "confidence.json") as handle:
            tracks = json.load(handle)
        for filename, expected in tracks.items():
            with Align.parse(directory / filename, "hhr") as alignments:
                # Only the first hit is complete in the truncated file.
                for hit, confidence in enumerate(expected, start=1):
                    with self.subTest(filename=filename, hit=hit):
                        alignment = next(alignments)
                        self.assertEqual(
                            alignment.column_annotations["Confidence"], confidence
                        )


class Align_hhr_2uvo_hhblits(_HhrTestMixin, unittest.TestCase):
    path = support.DATA / "HHsuite" / "2uvo_hhblits.hhr"
    METADATA: ClassVar[dict] = {
        "Match_columns": 171,
        "No_of_seqs": (1560, 4005),
        "Neff": 8.3,
        "Searched_HMMs": 34,
        "Rundate": "Fri Feb 15 16:34:13 2019",
        "Command line": "hhblits -i 2uvoAh.fasta -d /pdb70",
    }
    REPRESENTATIVES: ClassVar[dict[int, dict]] = {
        0: {
            "target_id": "2uvo_A",
            "hmm_name": "2uvo_A",
            "hmm_description_prefix": "Agglutinin isolectin 1; carbohydrate-binding",
            "shape": (2, 171),
            "coordinates": [[0, 171], [0, 171]],
            "annotations": {
                "Probab": 99.95,
                "E-value": 3.7e-34,
                "Score": 210.31,
                "Identities": 100.0,
                "Similarity": 2.050,
                "Sum_probs": 166.9,
            },
            "counts": {
                "aligned": 171,
                "identities": 171,
                "mismatches": 0,
                "positives": 171,
                "gaps": 0,
            },
        },
        1: {
            "target_id": "2wga",
            "hmm_name": "2wga",
            "hmm_description_prefix": "; lectin (agglutinin); NMR {}",
            "shape": (2, 168),
            "coordinates": [
                [1, 48, 48, 90, 90, 131, 131, 163],
                [1, 48, 50, 92, 94, 135, 137, 169],
            ],
            "annotations": {
                "Probab": 99.92,
                "E-value": 1.1e-30,
                "Score": 190.44,
                "Identities": 49.0,
                "Similarity": 1.254,
                "Sum_probs": 148.8,
            },
            "counts": {"aligned": 162, "gaps": 6},
        },
        31: {
            "target_id": "1wga",
            "shape": (2, 110),
            "coordinates": [[10, 49, 49, 90, 90, 116], [53, 92, 94, 135, 137, 163]],
            "annotations": {
                "Probab": 40.43,
                "E-value": 2.6,
                "Score": 25.9,
                "Identities": 20.0,
                "Similarity": 0.652,
                "Sum_probs": 54.7,
            },
        },
    }

    def _check(self, alignments):
        parsed = self.check_hhr_alignments(
            alignments,
            self.path,
            self.METADATA,
            32,
            "2UVO:A|PDBID|CHAIN|SEQUENCE",
            has_query_ss_pred=False,
            representatives=self.REPRESENTATIVES,
        )
        first = parsed[0]
        self.assertEqual(
            first.query.seq[0:171],
            "ERCGEQGSNMECPNNLCCSQYGYCGMGGDYCGKGCQNGACWTSKRCGSQAGGATCTNNQCCSQYGYCGFGAEYCGAGCQGGPCRADIKCGSQAGGKLCPNNLCCSQWGFCGLGSEFCGGGCQSGACSTDKPCGKDAGGRVCTNNYCCSKWGSCGIGPGYCGAGCQSGGCDG",
        )
        self.assertEqual(first[0], first[1])
        self.assertTrue(
            first.target.letter_annotations["ss_dssp"].startswith("CBCBGGGTTBBCGGG")
        )
        self.assertTrue(
            str(first).startswith(
                "2uvo_A            0 ERCGEQGSNMECPNNLCCSQYGYCGMGGDYCGKGCQNGACWTSKRCGSQAGGATCTNNQC\n"
                "                  0 ||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||\n"
                "2UVO:A|PD         0 ERCGEQGSNMECPNNLCCSQYGYCGMGGDYCGKGCQNGACWTSKRCGSQAGGATCTNNQC\n"
            )
        )

    def test_reading(self):
        # Context manager, re-iteration, stream closure, and file-like streams
        with Align.parse(self.path, "hhr") as alignments:
            self._check(alignments)
            alignments = iter(alignments)
            self._check(alignments)
        with self.assertRaises(AttributeError):
            alignments._stream

        with Align.parse(self.path, "hhr") as alignments:
            pass
        with self.assertRaises(AttributeError):
            alignments._stream

        with open(self.path) as stream:
            data = stream.read()
        with NamedTemporaryFile("w+t") as stream:
            stream.write(data)
            stream.seek(0)
            alignments = Align.parse(stream, "hhr")
            self._check(alignments)

    def test_length(self):
        self.check_length_without_parsing(self.path, 32)


class Align_hhr_2uvo_hhsearch(_HhrTestMixin, unittest.TestCase):
    path = support.DATA / "HHsuite" / "2uvo_hhsearch.hhr"
    METADATA: ClassVar[dict] = {
        "Match_columns": 171,
        "No_of_seqs": (1, 4),
        "Neff": 1.0,
        "Searched_HMMs": 38388,
        "Rundate": "Fri Feb  1 13:49:32 2019",
        "Command line": "hhsearch -i 2uvo.fasta -d /pdb70_hhm_db",
    }
    REPRESENTATIVES: ClassVar[dict[int, dict]] = {
        0: {
            "target_id": "2uvo_A",
            "shape": (2, 171),
            "coordinates": [[0, 171], [0, 171]],
            "annotations": {
                "Probab": 100.0,
                "E-value": 4.6e-42,
                "Score": 249.39,
                "Identities": 100.0,
                "Similarity": 2.050,
                "Sum_probs": 166.9,
            },
        },
        1: {
            "target_id": "2wga",
            "shape": (2, 168),
            "coordinates": [
                [1, 48, 48, 90, 90, 130, 130, 163],
                [1, 48, 50, 92, 94, 134, 136, 169],
            ],
            "annotations": {
                "Probab": 99.95,
                "E-value": 2.8e-33,
                "Score": 204.56,
                "Identities": 49.0,
                "Similarity": 1.252,
                "Sum_probs": 153.2,
            },
        },
        31: {
            "target_id": "1wga",
            "shape": (2, 118),
            "coordinates": [[49, 90, 90, 131, 131, 163], [8, 49, 51, 92, 94, 126]],
            "annotations": {
                "Probab": 72.0,
                "E-value": 1.3,
                "Score": 35.47,
                "Identities": 20.0,
                "Similarity": 0.657,
                "Sum_probs": 98.0,
            },
        },
    }

    def test_reading(self):
        with Align.parse(self.path, "hhr") as alignments:
            self.check_hhr_alignments(
                alignments,
                self.path,
                self.METADATA,
                32,
                "2UVO:A|PDBID|CHAIN|SEQUENCE",
                has_query_ss_pred=False,
                representatives=self.REPRESENTATIVES,
            )

    def test_length(self):
        self.check_length_without_parsing(self.path, 32)


class Align_hhr_allx(_HhrTestMixin, unittest.TestCase):
    path = support.DATA / "HHsuite" / "allx.hhr"
    METADATA: ClassVar[dict] = {
        "Match_columns": 39,
        "No_of_seqs": (1, 1),
        "Neff": 1.0,
        "Searched_HMMs": 38388,
        "Rundate": "Fri Feb 15 16:24:19 2019",
        "Command line": "hhsearch -i allx.fasta -d /pdb70_hhm_db",
    }
    REPRESENTATIVES: ClassVar[dict[int, dict]] = {
        0: {
            "target_id": "1klr_A",
            "shape": (2, 1),
            "coordinates": [[23, 24], [38, 39]],
            "annotations": {
                "Probab": 0.04,
                "E-value": 34000.0,
                "Score": -0.01,
                "Identities": 0.0,
                "Similarity": 0.427,
                "Sum_probs": 0.0,
            },
            "counts": {"aligned": 1, "identities": 0, "mismatches": 1, "gaps": 0},
        },
        9: {
            "target_id": "1zfd_A",
            "shape": (2, 1),
            "coordinates": [[0, 1], [3, 4]],
            "annotations": {
                "Probab": 0.03,
                "E-value": 36000.0,
                "Score": 0.03,
                "Identities": 0.0,
                "Similarity": 0.170,
                "Sum_probs": 0.0,
            },
        },
    }

    def test_reading(self):
        with Align.parse(self.path, "hhr") as alignments:
            parsed = self.check_hhr_alignments(
                alignments,
                self.path,
                self.METADATA,
                10,
                "Only X amino acids",
                has_query_ss_pred=False,
                representatives=self.REPRESENTATIVES,
            )
        self.assertEqual(parsed[0][0], "T")
        self.assertEqual(parsed[0][1], "X")

    def test_length(self):
        self.check_length_without_parsing(self.path, 10)


class Align_hhr_allx_badtotal(unittest.TestCase):
    """Reject malformed total lengths missing enclosing parentheses."""

    def test_bad_total_lengths(self):
        cases = [
            ("allx_badtotal_q.hhr", "Failed to parse total length 39"),
            ("allx_badtotal_qconsensus.hhr", "Failed to parse total length 39"),
            ("allx_badtotal_t.hhr", "Failed to parse total length 30"),
            ("allx_badtotal_tconsensus.hhr", "Failed to parse total length 30"),
        ]
        for filename, expected_msg in cases:
            with self.subTest(filename=filename):
                path = support.DATA / "HHsuite" / filename
                with (
                    Align.parse(path, "hhr") as alignments,
                    self.assertRaises(ValueError) as cm,
                ):
                    next(alignments)
                self.assertEqual(str(cm.exception), expected_msg)


class Align_hhr_allx_too_long(unittest.TestCase):
    """Reject a total length too large to pad the annotations to."""

    path = support.DATA / "HHsuite" / "allx.hhr"

    def setUp(self):
        with open(self.path) as stream:
            self.text = stream.read()

    def edit(self, old, new):
        self.assertIn(old, self.text)
        return io.StringIO(self.text.replace(old, new, 1))

    def test_missing_hit_header(self):
        """Do not publish a hit without its name and statistics."""
        lines = self.text.splitlines(keepends=True)
        start = next(i for i, line in enumerate(lines) if line.startswith(">"))
        del lines[start : start + 2]
        with Align.parse(io.StringIO("".join(lines)), "hhr") as alignments:
            with self.assertRaisesRegex(ValueError, "hit header"):
                next(alignments)

    def test_target_at_limit(self):
        stream = self.edit(
            "T 1klr_A           24 T   24 (30)",
            "T 1klr_A           24 T   24 (1000000)",
        )
        with Align.parse(stream, "hhr") as alignments:
            alignment = next(alignments)
        self.assertEqual(len(alignment.target.seq), 1000000)
        self.assertEqual(len(alignment.target.letter_annotations["Consensus"]), 1000000)

    def test_target_too_long(self):
        stream = self.edit(
            "T 1klr_A           24 T   24 (30)",
            "T 1klr_A           24 T   24 (1000001)",
        )
        with (
            Align.parse(stream, "hhr") as alignments,
            self.assertRaises(ValueError) as cm,
        ):
            next(alignments)
        self.assertEqual(
            str(cm.exception), "Target length 1000001 exceeds the maximum of 1000000"
        )

    def test_query_too_long(self):
        self.text = self.text.replace("Match_columns 39", "Match_columns 1000001")
        stream = self.edit(
            "Q Only             39 X   39 (39)",
            "Q Only             39 X   39 (1000001)",
        )
        with (
            Align.parse(stream, "hhr") as alignments,
            self.assertRaises(ValueError) as cm,
        ):
            next(alignments)
        self.assertEqual(
            str(cm.exception), "Query length 1000001 exceeds the maximum of 1000000"
        )

    def test_target_start_past_zero_length(self):
        # Seq does not check the start of the data for a length of zero, so
        # the annotations used to be padded with 2,000,000 spaces each.
        stream = self.edit(
            "T 1klr_A           24 T   24 (30)",
            "T 1klr_A      2000000 T 2000000 (0)",
        )
        with (
            Align.parse(stream, "hhr") as alignments,
            self.assertRaises(ValueError) as cm,
        ):
            next(alignments)
        self.assertEqual(
            str(cm.exception),
            "Target sequence from 2000000 to 2000000 lies outside its length 0",
        )

    def test_query_start_past_zero_length(self):
        self.text = self.text.replace("Match_columns 39", "Match_columns 0")
        stream = self.edit(
            "Q Only             39 X   39 (39)",
            "Q Only        2000000 X 2000000 (0)",
        )
        with (
            Align.parse(stream, "hhr") as alignments,
            self.assertRaises(ValueError) as cm,
        ):
            next(alignments)
        self.assertEqual(
            str(cm.exception),
            "Query sequence from 2000000 to 2000000 lies outside its length 0",
        )


class Align_hhr_server_and_pfam(_HhrTestMixin, unittest.TestCase):
    """Tests for HHsearch server (NOssm), HHpred, and Pfam-A .hhr outputs."""

    def test_4p79_hhsearch_server_NOssm(self):
        path = support.DATA / "HHsuite" / "4p79_hhsearch_server_NOssm.hhr"
        metadata = {
            "Match_columns": 198,
            "No_of_seqs": (110, 1051),
            "Neff": 10.453,
            "Searched_HMMs": 46616,
            "Rundate": "Thu Nov 29 16:33:45 2018",
            "Command line": "hhsearch -cpu 8 -i ../results/full.a3m -d /cluster/toolkit/production/databases/hh-suite/mmcif70/pdb70 -o ../results/4P79_1.hhr -oa3m ../results/4P79_1.a3m -p 50 -Z 250 -loc -z 1 -b 1 -B 250 -ssm 0 -sc 1 -seq 1 -dbstrlen 10000 -norealign -maxres 32000 -contxt /cluster/toolkit/production/bioprogs/tools/hh-suite-build/data/context_data.crf",
        }
        reps = {
            0: {
                "target_id": "4P79_A",
                "shape": (2, 198),
                "coordinates": [[0, 198], [0, 198]],
                "annotations": {
                    "Probab": 99.94,
                    "E-value": 6.8e-32,
                    "Score": 194.63,
                    "Identities": 100.0,
                    "Similarity": 1.536,
                    "Sum_probs": 0.0,
                    "Template_Neff": 10.3,
                },
            },
            7: {
                "target_id": "5YQ7_F",
                "shape": (2, 34),
                "coordinates": [[8, 34, 36, 42], [5, 31, 31, 37]],
                "annotations": {
                    "Probab": 52.07,
                    "E-value": 6.7,
                    "Score": 20.51,
                    "Identities": 19.0,
                    "Similarity": 0.239,
                    "Sum_probs": 0.0,
                    "Template_Neff": 3.2,
                },
            },
        }
        with Align.parse(path, "hhr") as alignments:
            self.check_hhr_alignments(
                alignments,
                path,
                metadata,
                8,
                "4P79:A|PDBID|CHAIN|SEQUENCE",
                has_query_ss_pred=True,
                representatives=reps,
            )
        self.check_length_without_parsing(path, 8)

    def test_4y9h_hhsearch_server_NOssm(self):
        path = support.DATA / "HHsuite" / "4y9h_hhsearch_server_NOssm.hhr"
        metadata = {
            "Match_columns": 226,
            "No_of_seqs": (141, 1242),
            "Neff": 8.55177,
            "Searched_HMMs": 46616,
            "Rundate": "Thu Nov 29 16:28:55 2018",
            "Command line": "hhsearch -cpu 8 -i ../results/full.a3m -d /cluster/toolkit/production/databases/hh-suite/mmcif70/pdb70 -o ../results/4Y9H_1.hhr -oa3m ../results/4Y9H_1.a3m -p 50 -Z 250 -loc -z 1 -b 1 -B 250 -ssm 0 -sc 1 -seq 1 -dbstrlen 10000 -norealign -maxres 32000 -contxt /cluster/toolkit/production/bioprogs/tools/hh-suite-build/data/context_data.crf",
        }
        reps = {
            0: {
                "target_id": "5ZIM_A",
                "shape": (2, 226),
                "coordinates": [[1, 227], [0, 226]],
                "annotations": {
                    "Probab": 100.0,
                    "E-value": 2.1e-48,
                    "Score": 320.44,
                    "Identities": 100.0,
                    "Similarity": 1.574,
                    "Sum_probs": 0.0,
                    "Template_Neff": 8.5,
                },
            },
            2: {
                "target_id": "4FBZ_A",
                "shape": (2, 226),
                "coordinates": [[5, 194, 195, 231], [1, 190, 190, 226]],
                "annotations": {
                    "Probab": 100.0,
                    "E-value": 4.4e-43,
                    "Score": 291.03,
                    "Identities": 55.0,
                    "Similarity": 0.956,
                    "Sum_probs": 0.0,
                    "Template_Neff": 8.2,
                },
            },
            28: {
                "target_id": "5ABB_Z",
                "shape": (2, 52),
                "coordinates": [[14, 37, 37, 65], [7, 30, 31, 59]],
                "annotations": {
                    "Probab": 96.55,
                    "E-value": 3.3e-05,
                    "Score": 51.24,
                    "Identities": 31.0,
                    "Similarity": 0.326,
                    "Sum_probs": 0.0,
                    "Template_Neff": 4.8,
                },
            },
        }
        with Align.parse(path, "hhr") as alignments:
            self.check_hhr_alignments(
                alignments,
                path,
                metadata,
                29,
                "4Y9H:A|PDBID|CHAIN|SEQUENCE",
                has_query_ss_pred=True,
                representatives=reps,
            )
        self.check_length_without_parsing(path, 29)

    def test_hhpred_9590198(self):
        path = support.DATA / "HHsuite" / "hhpred_9590198.hhr"
        metadata = {
            "Match_columns": 422,
            "No_of_seqs": (157, 584),
            "Neff": 6.82639,
            "Searched_HMMs": 64707,
            "Rundate": "Fri Feb  1 15:48:30 2019",
            "Command line": "hhsearch -cpu 8 -i ../results/full.a3m -d /cluster/toolkit/production/databases/hh-suite/mmcif70/pdb70 -d /cluster/toolkit/production/databases/hh-suite/pfama/pfama -o ../results/9590198.hhr -oa3m ../results/9590198.a3m -p 20 -Z 250 -loc -z 1 -b 1 -B 250 -ssm 2 -sc 1 -seq 1 -dbstrlen 10000 -norealign -maxres 32000 -contxt /cluster/toolkit/production/bioprogs/tools/hh-suite-build/data/context_data.crf",
        }
        reps = {
            0: {
                "target_id": "H9J4A9_BOMMO/5",
                "hmm_name": "PF03676.14",
                "hmm_description_prefix": "; UPF0183 ; Uncharacterised protein family",
                "shape": (2, 404),
                "coordinates": [
                    [
                        0,
                        121,
                        121,
                        140,
                        142,
                        156,
                        165,
                        169,
                        170,
                        208,
                        208,
                        260,
                        260,
                        317,
                        317,
                        322,
                        328,
                        346,
                        346,
                        394,
                    ],
                    [
                        21,
                        142,
                        147,
                        166,
                        166,
                        180,
                        180,
                        184,
                        184,
                        222,
                        224,
                        276,
                        277,
                        334,
                        335,
                        340,
                        340,
                        358,
                        359,
                        407,
                    ],
                ],
                "annotations": {
                    "Probab": 100.0,
                    "E-value": 9.9e-102,
                    "Score": 792.76,
                    "Identities": 53.0,
                    "Similarity": 0.957,
                    "Sum_probs": 0.0,
                    "Template_Neff": 7.1,
                },
            },
            33: {
                "target_id": "B5GLC0_STRC2/3",
                "hmm_name": "PF07467.11",
                "shape": (2, 97),
                "coordinates": [
                    [7, 42, 42, 53, 53, 76, 77, 96],
                    [18, 53, 60, 71, 72, 95, 95, 114],
                ],
                "annotations": {
                    "Probab": 21.56,
                    "E-value": 390.0,
                    "Score": 22.84,
                    "Identities": 13.0,
                    "Similarity": 0.078,
                    "Sum_probs": 0.0,
                    "Template_Neff": 8.8,
                },
            },
        }
        with Align.parse(path, "hhr") as alignments:
            self.check_hhr_alignments(
                alignments,
                path,
                metadata,
                34,
                "sp|Q9BSU1|CP070_HUMAN UPF0183 protein C16orf70 OS=Homo sapiens OX=9606 GN=C16orf70 PE=1 SV=1",
                has_query_ss_pred=True,
                representatives=reps,
            )
        self.check_length_without_parsing(path, 34)

    def test_hhsearch_q9bsu1_uniclust_w_ss_pfamA_30(self):
        path = support.DATA / "HHsuite" / "hhsearch_q9bsu1_uniclust_w_ss_pfamA_30.hhr"
        metadata = {
            "Match_columns": 422,
            "No_of_seqs": (149, 573),
            "Neff": 6.62119,
            "Searched_HMMs": 16712,
            "Rundate": "Wed Feb 13 09:26:07 2019",
            "Command line": "/home/shah/hh-suite/build/bin/hhsearch -i /home/shah/seq/q9bsu1/hhblits/q9bsu1_uniclust_w_ss.a3m -d /home/shah/db/pfamA_30/pfam -o /home/shah/seq/q9bsu1/hhsearch_q9bsu1_uniclust_w_ss_pfamA_30.hhr -p 20 -Z 250 -loc -z 1 -b 1 -B 250 -ssm 2 -sc 1 -seq 1 -dbstrlen 10000 -norealign -maxres 32000",
        }
        reps = {
            0: {
                "target_id": "Q1LV04_DANRE/1",
                "hmm_name": "PF03676.13",
                "shape": (2, 399),
                "coordinates": [
                    [0, 4, 4, 329, 331, 395],
                    [10, 14, 18, 343, 343, 407],
                ],
                "annotations": {
                    "Probab": 100.0,
                    "E-value": 2e-106,
                    "Score": 822.75,
                    "Identities": 88.0,
                    "Similarity": 1.401,
                    "Sum_probs": 0.0,
                    "Template_Neff": 6.6,
                },
            },
            15: {
                "target_id": "Q21BS2_RHOPB/5",
                "hmm_name": "PF10049.8",
                "shape": (2, 24),
                "coordinates": [[25, 35, 35, 48], [61, 71, 72, 85]],
                "annotations": {
                    "Probab": 20.88,
                    "E-value": 78.0,
                    "Score": 19.81,
                    "Identities": 26.0,
                    "Similarity": 0.368,
                    "Sum_probs": 0.0,
                    "Template_Neff": 7.4,
                },
            },
        }
        with Align.parse(path, "hhr") as alignments:
            parsed = self.check_hhr_alignments(
                alignments,
                path,
                metadata,
                16,
                "sp|Q9BSU1|CP070_HUMAN UPF0183 protein C16orf70 OS=Homo sapiens OX=9606 GN=C16orf70 PE=1 SV=1",
                has_query_ss_pred=True,
                representatives=reps,
            )
        # Pfam-A file has no DSSP secondary structure, so ss_dssp is all spaces
        self.assertEqual(parsed[0].target.letter_annotations["ss_dssp"].strip(), "")
        self.check_length_without_parsing(path, 16)


class Align_hhr_edge_cases(_HhrTestMixin, unittest.TestCase):
    """Tests for empty, header-only, missing-Query, and truncated .hhr files."""

    def test_2uvo_hhblits_emptytable(self):
        path = support.DATA / "HHsuite" / "2uvo_hhblits_emptytable.hhr"
        with Align.parse(path, "hhr") as alignments:
            self.assertEqual(alignments.metadata["Match_columns"], 171)
            self.assertEqual(alignments.metadata["No_of_seqs"], (1560, 4005))
            self.assertAlmostEqual(alignments.metadata["Neff"], 8.3)
            self.assertEqual(alignments.metadata["Searched_HMMs"], 34)
            self.assertEqual(alignments.metadata["Rundate"], "Fri Feb 15 16:34:13 2019")
            with self.assertRaises(StopIteration):
                next(alignments)
        self.check_length_without_parsing(path, 0)

    def test_2uvo_hhblits_onlyheader(self):
        path = support.DATA / "HHsuite" / "2uvo_hhblits_onlyheader.hhr"
        with self.assertRaises(ValueError) as cm, Align.parse(path, "hhr"):
            pass
        self.assertEqual(str(cm.exception), "Truncated file.")

    def test_2uvo_hhsearch_noquery(self):
        """Raise ValueError if the header has no Query line."""
        path = support.DATA / "HHsuite" / "2uvo_hhsearch.hhr"
        with open(path) as stream:
            lines = stream.readlines()
        self.assertTrue(lines[0].startswith("Query "))
        stream = io.StringIO("".join(lines[1:]))
        with self.assertRaises(ValueError) as cm:
            Align.parse(stream, "hhr")
        self.assertEqual(str(cm.exception), "No 'Query' line in .hhr header")

    def test_7rbx_A_hhsearch_trunc(self):
        path = support.DATA / "HHsuite" / "7rbx_A_hhsearch_trunc.hhr"
        with Align.parse(path, "hhr") as alignments:
            self.assertEqual(alignments.metadata["No_of_seqs"], (336, 10000))
            self.assertAlmostEqual(alignments.metadata["Neff"], 5.31565)
            self.assertEqual(alignments.metadata["Searched_HMMs"], 90139)
            self.assertEqual(alignments.metadata["Rundate"], "Fri Dec 24 23:14:30 2021")
            self.assertEqual(len(alignments), 57)

            alignment = next(alignments)
            self.assertAlmostEqual(alignment.annotations["Probab"], 100.00)
            self.assertAlmostEqual(
                alignment.annotations["E-value"], 1.8e-115, delta=1e-118
            )
            self.assertAlmostEqual(alignment.annotations["Score"], 931.2)
            self.assertAlmostEqual(alignment.annotations["Identities"], 36.0)
            self.assertAlmostEqual(alignment.annotations["Similarity"], 0.615)
            self.assertAlmostEqual(alignment.annotations["Sum_probs"], 412.8)
            self.assertEqual(alignment.query.id, "query")
            self.assertEqual(alignment.target.id, "7EBE_A")
            self.assertEqual(alignment.target.annotations["hmm_name"], "7EBE_A")
            self.assertTrue(
                alignment.target.annotations["hmm_description"].startswith(
                    "Isocitrate lyase (E.C.4.1.3.1);"
                )
            )
            self.assertTrue(
                np.array_equal(
                    alignment.coordinates,
                    np.array(
                        [
                            [
                                12,
                                60,
                                60,
                                75,
                                79,
                                99,
                                99,
                                157,
                                165,
                                274,
                                370,
                                504,
                                504,
                                553,
                            ],
                            [
                                12,
                                60,
                                61,
                                76,
                                76,
                                96,
                                97,
                                155,
                                155,
                                264,
                                264,
                                398,
                                400,
                                449,
                            ],
                        ]
                    ),
                )
            )
            counts = alignment.counts(substitution_matrix)
            self.assertEqual(counts.aligned, 433)
            self.assertEqual(counts.identities, 158)
            self.assertEqual(counts.mismatches, 275)
            self.assertEqual(counts.positives, 239)
            self.assertEqual(counts.gaps, 112)
            self.assertEqual(counts.internal_insertions, 4)
            self.assertEqual(counts.internal_deletions, 108)

            # Truncated file lists 57 hits in summary table but only contains 1
            with self.assertRaisesRegex(ValueError, "Expected 57 alignments, found 1"):
                next(alignments)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
