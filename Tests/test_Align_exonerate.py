# Copyright 2012 by Wibowo Arindrarto.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for Bio.Align Exonerate parsers."""

import io
import unittest
from tempfile import NamedTemporaryFile

import support

from Bio import Align
from Bio.Align.exonerate import AlignmentWriter
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align.exonerate."
    ) from None


class TestExonerateModels(unittest.TestCase):
    # Each entry:
    # (filename, count, hostname, is_vulgar, check_cigar_coords, first_record)
    # where first_record = (query_id, target_id, score, coordinates, operations)
    CASES = (
        (
            "exn_22_m_est2genome_cigar.exn",
            3,
            "blackbriar",
            False,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                6150.0,
                [[1319275, 1318045], [0, 1230]],
                None,
            ),
        ),
        (
            "exn_22_m_est2genome_vulgar.exn",
            3,
            "blackbriar",
            True,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                6150.0,
                [[1319275, 1318045], [0, 1230]],
                b"M",
            ),
        ),
        (
            "exn_22_m_affine_local_cigar.exn",
            3,
            "Michiels-MacBook-Pro.local",
            False,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                6150.0,
                [[1319275, 1318045], [0, 1230]],
                None,
            ),
        ),
        (
            "exn_22_m_affine_local_vulgar.exn",
            3,
            "blackbriar",
            True,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                6150.0,
                [[1319275, 1318045], [0, 1230]],
                b"M",
            ),
        ),
        (
            "exn_22_m_cdna2genome_cigar.exn",
            3,
            "blackbriar",
            False,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                6146.0,
                [[1319275, 1319274, 1319271, 1318045], [0, 1, 4, 1230]],
                None,
            ),
        ),
        (
            "exn_22_m_cdna2genome_vulgar.exn",
            3,
            "blackbriar",
            True,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                6146.0,
                [[1319275, 1319274, 1319271, 1318045], [0, 1, 4, 1230]],
                b"MCM",
            ),
        ),
        (
            "exn_22_m_coding2coding_cigar.exn",
            3,
            "blackbriar",
            False,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                2151.0,
                [[1318047, 1319274], [1228, 1]],
                None,
            ),
        ),
        (
            "exn_22_m_coding2coding_vulgar.exn",
            3,
            "blackbriar",
            True,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                2151.0,
                [[1318047, 1319274], [1228, 1]],
                b"C",
            ),
        ),
        (
            "exn_22_m_coding2genome_cigar.exn",
            3,
            "blackbriar",
            False,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                2151.0,
                [[1318047, 1319274], [1228, 1]],
                None,
            ),
        ),
        (
            "exn_22_m_coding2genome_vulgar.exn",
            3,
            "blackbriar",
            True,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                2151.0,
                [[1318047, 1319274], [1228, 1]],
                b"C",
            ),
        ),
        (
            "exn_22_m_dna2protein_cigar.exn",
            1,
            "blackbriar",
            False,
            True,
            ("dna", "protein", 105.0, [[313, 344], [0, 93]], None),
        ),
        (
            "exn_22_m_dna2protein_vulgar.exn",
            1,
            "blackbriar",
            True,
            True,
            ("dna", "protein", 105.0, [[313, 344], [0, 93]], b"M"),
        ),
        (
            "exn_22_o_vulgar_cigar.exn",
            8,
            "blackbriar",
            False,
            False,
            (
                "sacCer3_dna",
                "gi|330443520|ref|NC_001136.10|",
                2641.0,
                [[1319997, 1319971, 1319968, 1319468], [529, 503, 500, 0]],
                None,
            ),
        ),
        (
            "exn_22_o_vulgar.exn",
            4,
            "blackbriar",
            True,
            False,
            (
                "sacCer3_dna",
                "gi|330443520|ref|NC_001136.10|",
                2641.0,
                [[1319997, 1319971, 1319968, 1319468], [529, 503, 500, 0]],
                b"MCM",
            ),
        ),
        (
            "exn_22_m_ungapped_cigar.exn",
            3,
            "blackbriar",
            False,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                6150.0,
                [[1319275, 1318045], [0, 1230]],
                None,
            ),
        ),
        (
            "exn_22_m_ungapped_vulgar.exn",
            3,
            "blackbriar",
            True,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                6150.0,
                [[1319275, 1318045], [0, 1230]],
                b"M",
            ),
        ),
        (
            "exn_22_m_ungapped_trans_cigar.exn",
            3,
            "blackbriar",
            False,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                2151.0,
                [[1318047, 1319274], [1228, 1]],
                None,
            ),
        ),
        (
            "exn_22_m_ungapped_trans_vulgar.exn",
            3,
            "blackbriar",
            True,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                2151.0,
                [[1318047, 1319274], [1228, 1]],
                b"C",
            ),
        ),
        (
            "exn_22_m_ner_cigar.exn",
            3,
            "blackbriar",
            False,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                6150.0,
                [[1319275, 1318045], [0, 1230]],
                None,
            ),
        ),
        (
            "exn_22_m_ner_vulgar.exn",
            3,
            "blackbriar",
            True,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|330443520|ref|NC_001136.10|",
                6150.0,
                [[1319275, 1318045], [0, 1230]],
                b"M",
            ),
        ),
        (
            "exn_22_q_multiple_cigar.exn",
            6,
            "blackbriar",
            False,
            True,
            (
                "gi|296142823|ref|NM_001178508.1|",
                "gi|330443482|ref|NC_001134.8|",
                4485.0,
                [[560077, 560974], [0, 897]],
                None,
            ),
        ),
        (
            "exn_22_q_multiple_vulgar.exn",
            6,
            "blackbriar",
            True,
            True,
            (
                "gi|296142823|ref|NM_001178508.1|",
                "gi|330443482|ref|NC_001134.8|",
                4485.0,
                [[560077, 560974], [0, 897]],
                b"M",
            ),
        ),
        (
            "exn_22_m_cigar_fshifts.exn",
            2,
            "blackbriar",
            False,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|296143771|ref|NM_001180731.1|",
                213.0,
                [
                    [465, 558, 558, 591, 593, 605, 609, 630],
                    [0, 93, 94, 127, 127, 139, 139, 160],
                ],
                None,
            ),
        ),
        (
            "exn_22_o_vulgar_fshifts.exn",
            2,
            "blackbriar",
            True,
            True,
            (
                "gi|296143771|ref|NM_001180731.1|",
                "gi|296143771|ref|NM_001180731.1|",
                213.0,
                [
                    [465, 558, 558, 591, 593, 605, 609, 630],
                    [0, 93, 94, 127, 127, 139, 139, 160],
                ],
                b"CFCFCFC",
            ),
        ),
        (
            "exn_22_m_protein2dna_cigar.exn",
            3,
            "blackbriar",
            False,
            True,
            (
                "sp|P24813|YAP2_YEAST",
                "gi|330443520|ref|NC_001136.10|",
                2105.0,
                [[1319275, 1318048], [0, 409]],
                None,
            ),
        ),
        (
            "exn_22_m_protein2dna_vulgar.exn",
            3,
            "blackbriar",
            True,
            True,
            (
                "sp|P24813|YAP2_YEAST",
                "gi|330443520|ref|NC_001136.10|",
                2105.0,
                [[1319275, 1318048], [0, 409]],
                b"M",
            ),
        ),
        (
            "exn_22_o_cigar_fshifts2.exn",
            2,
            "blackbriar",
            False,
            True,
            (
                "sp|P24813|YAP2_YEAST",
                "gi|296143771|ref|NM_001180731.1|",
                367.0,
                [[216, 345, 347, 455], [330, 373, 373, 409]],
                None,
            ),
        ),
        (
            "exn_22_o_vulgar_fshifts2.exn",
            2,
            "blackbriar",
            True,
            True,
            (
                "sp|P24813|YAP2_YEAST",
                "gi|296143771|ref|NM_001180731.1|",
                367.0,
                [[216, 345, 347, 455], [330, 373, 373, 409]],
                b"MFM",
            ),
        ),
        (
            "exn_22_m_protein2genome_cigar.exn",
            3,
            "blackbriar",
            False,
            True,
            (
                "sp|P24813|YAP2_YEAST",
                "gi|330443520|ref|NC_001136.10|",
                2105.0,
                [[1319275, 1318048], [0, 409]],
                None,
            ),
        ),
        (
            "exn_22_m_protein2genome_vulgar.exn",
            3,
            "blackbriar",
            True,
            False,
            (
                "sp|P24813|YAP2_YEAST",
                "gi|330443520|ref|NC_001136.10|",
                2105.0,
                [[1319275, 1318048], [0, 409]],
                b"M",
            ),
        ),
        (
            "exn_24_m_protein2genome_revcomp_fshifts_cigar.exn",
            1,
            "Michiels-MacBook-Pro.local",
            False,
            True,
            (
                "Morus-gene026",
                "NODE_2_length_1708_cov_48.590765",
                1308.0,
                [
                    [
                        1416,
                        1380,
                        1374,
                        1125,
                        1125,
                        1047,
                        1047,
                        744,
                        744,
                        450,
                        450,
                        448,
                        331,
                    ],
                    [69, 81, 81, 164, 169, 195, 196, 297, 300, 398, 402, 402, 441],
                ],
                None,
            ),
        ),
        (
            "exn_24_m_protein2genome_revcomp_fshifts_vulgar.exn",
            1,
            "Michiels-MacBook-Pro.local",
            True,
            True,
            (
                "Morus-gene026",
                "NODE_2_length_1708_cov_48.590765",
                1308.0,
                [
                    [
                        1416,
                        1380,
                        1374,
                        1125,
                        1125,
                        1047,
                        1047,
                        744,
                        744,
                        450,
                        450,
                        448,
                        331,
                    ],
                    [69, 81, 81, 164, 169, 195, 196, 297, 300, 398, 402, 402, 441],
                ],
                b"MDMIMIMIMIFM",
            ),
        ),
        (
            "exn_24_m_protein2genome_met_intron_cigar.exn",
            1,
            "Michiels-MacBook-Pro.local",
            False,
            True,
            (
                "Morus-gene001",
                "NODE_1_length_2817_cov_100.387732",
                1978.0,
                [
                    [
                        2392,
                        2281,
                        2129,
                        2030,
                        1921,
                        1810,
                        1724,
                        1421,
                        1198,
                        1058,
                        925,
                        388,
                    ],
                    [48, 85, 85, 118, 118, 155, 155, 256, 256, 303, 303, 482],
                ],
                None,
            ),
        ),
        (
            "exn_24_m_protein2genome_met_intron_vulgar.exn",
            1,
            "Michiels-MacBook-Pro.local",
            True,
            False,
            (
                "Morus-gene001",
                "NODE_1_length_2817_cov_100.387732",
                1978.0,
                [
                    [
                        2392,
                        2281,
                        2279,
                        2131,
                        2129,
                        2030,
                        2028,
                        1923,
                        1921,
                        1810,
                        1808,
                        1726,
                        1724,
                        1421,
                        1420,
                        1418,
                        1200,
                        1198,
                        1196,
                        1058,
                        1056,
                        927,
                        925,
                        388,
                    ],
                    [
                        48,
                        85,
                        85,
                        85,
                        85,
                        118,
                        118,
                        118,
                        118,
                        155,
                        155,
                        155,
                        155,
                        256,
                        256,
                        256,
                        256,
                        256,
                        257,
                        303,
                        303,
                        303,
                        303,
                        482,
                    ],
                ],
                b"M5N3M5N3M5N3MS5N3SM5N3M",
            ),
        ),
    )

    def check_roundtrip(
        self,
        path,
        expected_count,
        records,
        subfmt,
        check_ops,
        check_coords,
        original_rows,
    ):
        stream = io.StringIO()
        with Align.parse(path, "exonerate") as alignments:
            n = Align.write(alignments, stream, "exonerate", subfmt)
        self.assertEqual(n, expected_count)
        if original_rows is not None:
            self.assertEqual(
                [
                    line.split()
                    for line in stream.getvalue().splitlines()
                    if line.startswith(subfmt + ":")
                ],
                original_rows,
            )
        stream.seek(0)
        reparsed = list(Align.parse(stream, "exonerate"))
        self.assertEqual(len(reparsed), len(records))
        for orig, copy in zip(records, reparsed):
            self.assertEqual(copy.query.id, orig.query.id)
            self.assertEqual(copy.target.id, orig.target.id)
            self.assertEqual(copy.score, orig.score)
            if check_coords:
                self.assertTrue(np.array_equal(copy.coordinates, orig.coordinates))
            if check_ops:
                self.assertEqual(copy.operations, orig.operations)

    def test_exonerate_files(self):
        """Test parsing and writing Exonerate cigar and vulgar files across all models."""
        for (
            filename,
            count,
            hostname,
            is_vulgar,
            check_cigar_coords,
            first,
        ) in self.CASES:
            with self.subTest(filename=filename):
                path = support.DATA / "Exonerate" / filename
                with Align.parse(path, "exonerate") as alignments:
                    self.assertEqual(alignments.metadata["Program"], "exonerate")
                    self.assertEqual(alignments.metadata["Hostname"], hostname)
                    self.assertIn("Command line", alignments.metadata)
                    records = list(alignments)
                self.assertEqual(len(records), count)

                source_format = "vulgar" if is_vulgar else "cigar"
                rows = [
                    line.split()
                    for line in path.read_text().splitlines()
                    if line.startswith(("cigar:", "vulgar:"))
                ]
                source_rows = (
                    rows if all(row[0] == source_format + ":" for row in rows) else None
                )
                for alignment, row in zip(records, rows, strict=True):
                    _, qid, qs, qe, _, tid, ts, te, _, score, *_ = row
                    self.assertEqual(
                        (alignment.query.id, alignment.target.id), (qid, tid)
                    )
                    self.assertEqual(alignment.score, float(score))
                    np.testing.assert_array_equal(
                        alignment.coordinates[:, [0, -1]],
                        [[int(ts), int(te)], [int(qs), int(qe)]],
                    )

                qid, tid, score, coords, ops = first
                alignment = records[0]
                self.assertEqual(alignment.query.id, qid)
                self.assertEqual(alignment.target.id, tid)
                self.assertEqual(alignment.score, score)
                self.assertTrue(np.array_equal(alignment.coordinates, np.array(coords)))
                if ops is not None:
                    self.assertEqual(alignment.operations, bytearray(ops))

                self.check_roundtrip(
                    path,
                    count,
                    records,
                    "vulgar",
                    check_ops=is_vulgar,
                    check_coords=True,
                    original_rows=source_rows if is_vulgar else None,
                )
                self.check_roundtrip(
                    path,
                    count,
                    records,
                    "cigar",
                    check_ops=False,
                    check_coords=check_cigar_coords,
                    original_rows=source_rows if not is_vulgar else None,
                )

    def test_stream_lifecycle_and_reiteration(self):
        """Test context manager closing, re-iteration, and open file stream parsing."""
        exn_file = support.DATA / "Exonerate" / "exn_22_m_est2genome_cigar.exn"
        with Align.parse(exn_file, "exonerate") as alignments:
            first_pass = [a.score for a in alignments]
            second_pass = [a.score for a in iter(alignments)]
        self.assertEqual(first_pass, [6150.0, 439.0, 263.0])
        self.assertEqual(second_pass, first_pass)
        with self.assertRaises(AttributeError):
            alignments._stream
        with Align.parse(exn_file, "exonerate") as alignments:
            pass
        with self.assertRaises(AttributeError):
            alignments._stream
        data = exn_file.read_text()
        with NamedTemporaryFile("w+t") as stream:
            stream.write(data)
            stream.seek(0)
            records = list(Align.parse(stream, "exonerate"))
        self.assertEqual([a.score for a in records], first_pass)


class Exonerate_none(unittest.TestCase):
    def test_exn_22_q_none(self):
        """Test parsing exonerate output (exn_22_q_none.exn)."""
        exn_file = support.DATA / "Exonerate" / "exn_22_q_none.exn"
        with Align.parse(exn_file, "exonerate") as alignments:
            self.assertEqual(alignments.metadata["Program"], "exonerate")
            self.assertEqual(
                alignments.metadata["Command line"],
                "exonerate -m est2genome none.fa /media/Waterloo/Downloads/genomes/scer_s288c/scer_s288c.fa --bestn 3 --showcigar yes --showvulgar yes",
            )
            self.assertEqual(alignments.metadata["Hostname"], "blackbriar")
            self.assertRaises(StopIteration, next, alignments)
            alignments = iter(alignments)
            self.assertRaises(StopIteration, next, alignments)
        with Align.parse(exn_file, "exonerate") as alignments:
            self.assertRaises(StopIteration, next, alignments)
        with self.assertRaises(AttributeError):
            alignments._stream
        with Align.parse(exn_file, "exonerate") as alignments:
            pass
        with self.assertRaises(AttributeError):
            alignments._stream


class Exonerate_cigar_errors(unittest.TestCase):
    def test_large_translated_match(self):
        """Rounding up a translated span must not overflow the coordinate type."""
        length = np.iinfo(np.intp).max
        target_length = (length + 2) // 3
        text = (
            "Command line: [exonerate]\nHostname: [localhost]\n"
            f"cigar: q 0 {length} + t 0 {target_length} . 1 M {length}\n"
            "-- completed exonerate analysis\n"
        )
        alignment = Align.read(io.StringIO(text), "exonerate")
        self.assertEqual(alignment.coordinates[:, -1].tolist(), [target_length, length])

    def test_unknown_strand(self):
        """The strand is '+', '-', or '.' in both the cigar and vulgar formats."""
        for line in (
            "cigar: q 0 4 ? t 0 4 + 1 M 4",
            "cigar: q 0 4 + t 0 4 ? 1 M 4",
            "vulgar: q 0 4 ? t 0 4 + 1 M 4 4",
            "vulgar: q 0 4 + t 0 4 ? 1 M 4 4",
        ):
            text = (
                "Command line: [exonerate]\nHostname: [localhost]\n"
                f"{line}\n-- completed exonerate analysis\n"
            )
            with (
                self.subTest(line=line),
                self.assertRaisesRegex(ValueError, "Unexpected strand '\\?'"),
            ):
                Align.read(io.StringIO(text), "exonerate")

    def test_unexpected_steps(self):
        """The cigar writer names the step sizes it cannot write as 'M'."""
        alignment = Align.Alignment(
            [SeqRecord(Seq("AC"), id="t"), SeqRecord(Seq("A"), id="q")],
            np.array([[0, 2], [0, 1]]),
        )
        alignment.operations = bytearray(b"M")
        alignment.score = 1
        writer = AlignmentWriter(io.StringIO(), fmt="cigar")
        with self.assertRaisesRegex(
            ValueError, "^Unexpected steps target 2, query 1 for operation 'M'$"
        ):
            writer.format_alignment(alignment)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
