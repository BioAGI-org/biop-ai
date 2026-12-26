# Copyright 2005 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Test the Blast XML parser."""

import io
import os
import socket
import subprocess
import sys
import threading
import unittest
import urllib.request
import warnings
from unittest import mock
from xml.etree import ElementTree

import numpy as np
import support

import Bio
from Bio import BiopythonDeprecationWarning
from Bio import Blast
from Bio import StreamModeError
from Bio.SeqRecord import SeqRecord


class TestBlastParser(unittest.TestCase):
    """Test the Blast XML and XML2 parser and writer across all BLAST programs."""

    # Each entry:
    # (filename, fmt, program, version, db, param_keys, hits_per_rec, hsps_per_rec, sample)
    # where sample = (rec_idx, target_id, target_len, n_targets, n_hsps, score, bit_score, identity, coords)
    FILES = (
        (
            "xml_2218_blastp_002.xml",
            "XML",
            "blastp",
            "BLASTP 2.2.18+",
            "gpipe/9606/Previous/protein",
            ["expect", "filter", "gap-extend", "gap-open", "matrix"],
            [0, 0],
            [0, 0],
            None,
        ),
        (
            "xml_2218L_blastp_001.xml",
            "XML",
            "blastp",
            "blastp 2.2.18 [Mar-02-2008]",
            "/Users/pjcock/Downloads/Software/blast-2.2.18/data/nr",
            ["expect", "filter", "gap-extend", "gap-open", "matrix"],
            [0],
            [0],
            None,
        ),
        (
            "xml_2226_blastp_003.xml",
            "XML",
            "blastp",
            "BLASTP 2.2.26+",
            "db/minirefseq_prot",
            ["expect", "filter", "gap-extend", "gap-open", "matrix"],
            [5],
            [5],
            (
                0,
                "gnl|BL_ORD_ID|1",
                100,
                None,
                1,
                350.0,
                139.428,
                69,
                [[0, 30, 30, 100], [0, 30, 32, 102]],
            ),
        ),
        (
            "phiblast.xml",
            "XML",
            "blastp",
            "BLASTP 2.14.1+",
            "nr",
            ["expect", "filter", "gap-extend", "gap-open", "matrix", "pattern"],
            [10],
            [10],
            (
                0,
                "ref|NP_001075863.1|",
                732,
                None,
                1,
                3336.0,
                1290.65,
                664,
                [[68, 732], [0, 664]],
            ),
        ),
        (
            "xml_21500_blastp_001.xml",
            "XML",
            "blastp",
            "BLASTP 2.15.0+",
            "nr",
            ["expect", "filter", "gap-extend", "gap-open", "matrix"],
            [10],
            [10],
            (
                0,
                "ref|WP_003221446.1|",
                239,
                None,
                1,
                1227.0,
                477.248,
                239,
                [[0, 239], [0, 239]],
            ),
        ),
        (
            "xml2_21500_blastp_001.xml",
            "XML2",
            "blastp",
            "BLASTP 2.15.0+",
            "nr",
            ["cbs", "expect", "filter", "gap-extend", "gap-open", "matrix"],
            [10],
            [10],
            (
                0,
                "ref|WP_003221446.1|",
                239,
                8,
                1,
                1227.0,
                477.248,
                239,
                [[0, 239], [0, 239]],
            ),
        ),
        (
            "xml_21500_blastn_001.xml",
            "XML",
            "blastn",
            "BLASTN 2.15.0+",
            "genomic/10090/GCF_000001635.26",
            ["expect", "filter", "gap-extend", "gap-open", "sc-match", "sc-mismatch"],
            [11],
            [15],
            (
                0,
                "gi|372099107|ref|NC_000069.6|",
                160039680,
                None,
                1,
                44.0,
                40.9604,
                30,
                [[101449177, 101449150, 101449149, 101449143], [133, 160, 160, 166]],
            ),
        ),
        (
            "xml2_21500_blastn_001.xml",
            "XML2",
            "blastn",
            "BLASTN 2.15.0+",
            "genomic/10090/GCF_000001635.26",
            ["expect", "filter", "gap-extend", "gap-open", "sc-match", "sc-mismatch"],
            [11],
            [15],
            (
                0,
                "gi|372099107|ref|NC_000069.6|",
                160039680,
                1,
                1,
                44.0,
                40.9604,
                30,
                [[101449177, 101449150, 101449149, 101449143], [133, 160, 160, 166]],
            ),
        ),
        (
            "megablast_legacy.xml",
            "XML",
            "megablast",
            "megablast 2.2.26 [Sep-21-2011]",
            "m_cold.fasta",
            ["expect", "filter", "gap-extend", "gap-open", "sc-match", "sc-mismatch"],
            [1],
            [1],
            (
                0,
                "gnl|BL_ORD_ID|0",
                1111,
                None,
                1,
                788.0,
                1562.59,
                797,
                [[0, 797], [0, 797]],
            ),
        ),
        (
            "xml_2222_blastx_001.xml",
            "XML",
            "blastx",
            "BLASTX 2.2.22+",
            "nr",
            ["expect", "filter", "gap-extend", "gap-open", "matrix"],
            [1, 10, 0, 10, 10, 10, 10],
            [1, 20, 0, 10, 11, 10, 10],
            (
                0,
                "gi|149390769|gb|ABR25402.1|",
                26,
                None,
                1,
                129.0,
                54.298978,
                24,
                [[0, 26], [0, 26]],
            ),
        ),
        (
            "xml_21500_blastx_001.xml",
            "XML",
            "blastx",
            "BLASTX 2.15.0+",
            "nr",
            ["expect", "filter", "gap-extend", "gap-open", "matrix"],
            [10],
            [10],
            (
                0,
                "emb|VDM03167.1|",
                132,
                None,
                1,
                408.0,
                161.77,
                81,
                [[0, 108], [0, 108]],
            ),
        ),
        (
            "xml2_21500_blastx_001.xml",
            "XML2",
            "blastx",
            "BLASTX 2.15.0+",
            "nr",
            [
                "cbs",
                "expect",
                "filter",
                "gap-extend",
                "gap-open",
                "matrix",
                "query-gencode",
            ],
            [10],
            [10],
            (
                0,
                "emb|VDM03167.1|",
                132,
                1,
                1,
                408.0,
                161.77,
                81,
                [[0, 108], [0, 108]],
            ),
        ),
        (
            "xml_21500_tblastn_001.xml",
            "XML",
            "tblastn",
            "TBLASTN 2.15.0+",
            "nt",
            ["expect", "filter", "gap-extend", "gap-open", "matrix"],
            [10],
            [10],
            (
                0,
                "gi|109713861|emb|AM260522.1|",
                1553927,
                None,
                1,
                1137.0,
                442.58,
                234,
                [[0, 234], [0, 234]],
            ),
        ),
        (
            "xml2_21500_tblastn_001.xml",
            "XML2",
            "tblastn",
            "TBLASTN 2.15.0+",
            "nt",
            [
                "cbs",
                "db-gencode",
                "expect",
                "filter",
                "gap-extend",
                "gap-open",
                "matrix",
            ],
            [10],
            [10],
            (
                0,
                "gi|109713861|emb|AM260522.1|",
                1553927,
                1,
                1,
                1137.0,
                442.58,
                234,
                [[0, 234], [0, 234]],
            ),
        ),
        (
            "xml_2226_tblastx_004.xml",
            "XML",
            "tblastx",
            "TBLASTX 2.2.26+",
            "refseq_rna",
            ["expect", "filter", "gap-extend", "gap-open", "matrix"],
            [0, 5],
            [0, 23],
            (
                1,
                "gi|296147483|ref|NM_001183135.1|",
                4911,
                None,
                7,
                626.0,
                289.739,
                116,
                [[0, 116], [0, 116]],
            ),
        ),
        (
            "xml_21500_tblastx_001.xml",
            "XML",
            "tblastx",
            "TBLASTX 2.15.0+",
            "refseq_rna",
            ["expect", "filter", "gap-extend", "gap-open", "matrix"],
            [10],
            [11],
            (
                0,
                "gi|1048027041|ref|XM_017618728.1|",
                917,
                None,
                1,
                150.0,
                71.6314,
                29,
                [[0, 89], [0, 89]],
            ),
        ),
        (
            "xml2_21500_tblastx_001.xml",
            "XML2",
            "tblastx",
            "TBLASTX 2.15.0+",
            "refseq_rna",
            ["db-gencode", "expect", "filter", "matrix", "query-gencode"],
            [10],
            [11],
            (
                0,
                "gi|1048027041|ref|XM_017618728.1|",
                917,
                1,
                1,
                150.0,
                71.6314,
                29,
                [[0, 89], [0, 89]],
            ),
        ),
        (
            "xml_21500_rpsblast_001.xml",
            "XML",
            "rpsblast",
            "RPSBLAST 2.15.0+",
            "Cdd",
            ["expect", "filter", "gap-extend", "gap-open", "matrix"],
            [2],
            [2],
            (
                0,
                "gnl|CDD|165101",
                149,
                None,
                1,
                520.0,
                204.685,
                94,
                [[0, 77, 93, 110, 112, 149], [20, 97, 97, 114, 114, 151]],
            ),
        ),
        (
            "xml2_21500_rpsblast_001.xml",
            "XML2",
            "rpsblast",
            "RPSBLAST 2.15.0+",
            "Cdd",
            ["cbs", "expect", "filter", "gap-extend", "gap-open", "matrix"],
            [2],
            [2],
            (
                0,
                "gnl|CDD|165101",
                149,
                1,
                1,
                520.0,
                204.685,
                94,
                [[0, 77, 93, 110, 112, 149], [20, 97, 97, 114, 114, 151]],
            ),
        ),
        (
            "xml_21500_psiblast_001.xml",
            "XML",
            "psiblast",
            "PSIBLAST 2.15.0+",
            "swissprot",
            ["expect", "filter", "gap-extend", "gap-open", "matrix"],
            [2],
            [2],
            (
                0,
                "sp|P69428.1|",
                89,
                None,
                1,
                448.0,
                177.178,
                89,
                [[0, 89], [14, 103]],
            ),
        ),
        (
            "xml2_21500_psiblast_001.xml",
            "XML2",
            "psiblast",
            "PSIBLAST 2.15.0+",
            "swissprot",
            ["cbs", "expect", "filter", "gap-extend", "gap-open", "matrix"],
            [2],
            [2],
            (
                0,
                "sp|P69428.1|",
                89,
                4,
                1,
                448.0,
                177.178,
                89,
                [[], []],
            ),
        ),
    )

    @staticmethod
    def _xml_hits(xml, fmt):
        """Read hit descriptions and HSP fields directly from the XML."""
        prefix = "Hsp_" if fmt == "XML" else "{*}"
        hits = []
        for hit in xml.iterfind(".//{*}Hit"):
            if fmt == "XML":
                descriptions = [hit.findtext("Hit_def")]
            else:
                descriptions = [
                    entry.findtext("{*}title")
                    for entry in hit.iterfind(".//{*}HitDescr")
                ]
            hsps = []
            for hsp in hit.iterfind(".//{*}Hsp"):
                hsps.append(
                    (
                        float(hsp.findtext(prefix + "score")),
                        float(hsp.findtext(prefix + "bit-score")),
                        float(hsp.findtext(prefix + "evalue")),
                        int(hsp.findtext(prefix + "identity")),
                        hsp.findtext(prefix + "midline"),
                        hsp.findtext(prefix + "hseq"),
                        hsp.findtext(prefix + "qseq"),
                    )
                )
            hits.append((descriptions, hsps))
        return hits

    @staticmethod
    def _xml_values(node, prefix, int_keys, float_keys):
        """Convert numeric metadata while preserving exact text fields."""
        values = {}
        for field in node:
            key = field.tag.rsplit("}", 1)[-1].removeprefix(prefix)
            value = field.text or ""
            if key in int_keys:
                value = int(value)
            elif key in float_keys:
                value = float(value)
            values[key] = value
        return values

    def _xml_metadata(self, xml):
        parameters = self._xml_values(
            xml.find(".//{*}Parameters"),
            "Parameters_",
            {
                "cbs",
                "sc-match",
                "sc-mismatch",
                "gap-open",
                "gap-extend",
                "query-gencode",
                "db-gencode",
                "bl2seq-mode",
            },
            {"expect", "include"},
        )
        stats = []
        for node in xml.iterfind(".//{*}Statistics"):
            values = self._xml_values(
                node,
                "Statistics_",
                {"db-num", "db-len", "hsp-len"},
                {"kappa", "lambda", "entropy"},
            )
            text = values["eff-space"]
            values["eff-space"] = int(text) if text.isdigit() else float(text)
            stats.append(values)
        return parameters, stats

    @staticmethod
    def _hsp_fields(hsp):
        annotations = hsp.annotations
        return (
            hsp.score,
            annotations["bit score"],
            annotations["evalue"],
            annotations["identity"],
            annotations.get("midline"),
            hsp[0] if hsp.shape[1] else "",
            hsp[1] if hsp.shape[1] else "",
        )

    def test_parse_all_programs(self):
        """Check each parsed hit against its source XML or XML2 file."""
        for (
            filename,
            fmt,
            program,
            version,
            db,
            param_keys,
            hits_per_rec,
            hsps_per_rec,
            sample,
        ) in self.FILES:
            with self.subTest(filename=filename):
                path = support.DATA / "Blast" / filename
                with Blast.parse(path) as records:
                    self.assertEqual(records.program, program)
                    self.assertEqual(records.version, version)
                    self.assertEqual(records.db, db)
                    self.assertEqual(sorted(records.param), param_keys)
                    parsed = list(records)
                    xml = ElementTree.parse(path)
                    params, stats = self._xml_metadata(xml)
                    self.assertEqual(records.param, params)
                    record_stats = [rec.stat for rec in parsed if hasattr(rec, "stat")]
                    if hasattr(records, "mbstat"):
                        record_stats.append(records.mbstat)
                    self.assertEqual(record_stats, stats)

                self.assertEqual(
                    [
                        (
                            [
                                target.description
                                for target in getattr(hit, "targets", [hit.target])
                            ],
                            [self._hsp_fields(hsp) for hsp in hit],
                        )
                        for rec in parsed
                        for hit in rec
                    ],
                    self._xml_hits(xml, fmt),
                )
                self.assertEqual([len(r) for r in parsed], hits_per_rec)
                self.assertEqual([sum(len(h) for h in r) for r in parsed], hsps_per_rec)
                for idx, rec in enumerate(parsed, 1):
                    if hasattr(rec, "num"):
                        expected_num = 0 if program == "megablast" else idx
                        self.assertEqual(rec.num, expected_num)
                    if rec.query is not None:
                        self.assertIsInstance(rec.query, SeqRecord)

                if len(parsed) == 1:
                    single = Blast.read(path)
                    self.assertEqual(len(single), hits_per_rec[0])
                    if parsed[0].query is None:
                        self.assertIsNone(single.query)
                    else:
                        self.assertEqual(single.query.id, parsed[0].query.id)

                if sample is not None:
                    self._check_sample(parsed, sample)

    def _check_sample(self, parsed, sample):
        (
            rec_idx,
            tid,
            tlen,
            n_targets,
            n_hsps,
            score,
            bit_score,
            identity,
            coords,
        ) = sample
        hit = parsed[rec_idx][0]
        self.assertEqual(hit.num, 1)
        self.assertEqual(hit.target.id, tid)
        self.assertEqual(len(hit.target.seq), tlen)
        if n_targets is not None:
            self.assertEqual(len(hit.targets), n_targets)
        self.assertEqual(len(hit), n_hsps)
        hsp = hit[0]
        self.assertEqual(hsp.num, 1)
        self.assertAlmostEqual(hsp.score, score)
        self.assertAlmostEqual(hsp.annotations["bit score"], bit_score, places=3)
        self.assertEqual(hsp.annotations["identity"], identity)
        np.testing.assert_array_equal(hsp.coordinates, coords)

    def test_write_all_programs(self):
        """Check emitted XML directly and round-trip the records through Bio.Blast."""
        for filename, fmt, program, version, db, *_ in self.FILES:
            with self.subTest(filename=filename):
                path = support.DATA / "Blast" / filename
                # Keep the expected records independent of any writer mutations.
                with Blast.parse(path) as records:
                    parsed = list(records)
                with Blast.parse(path) as records:
                    records = records[:]
                stream = io.BytesIO()
                n = Blast.write(records, stream, fmt)
                self.assertEqual(n, len(parsed))
                stream.seek(0)
                source_xml = ElementTree.parse(path)
                written_xml = ElementTree.parse(stream)
                self.assertEqual(
                    self._xml_hits(written_xml, fmt), self._xml_hits(source_xml, fmt)
                )
                self.assertEqual(
                    self._xml_metadata(written_xml), self._xml_metadata(source_xml)
                )
                stream.seek(0)
                with Blast.parse(stream) as reparsed:
                    self.assertEqual(reparsed.program, program)
                    self.assertEqual(reparsed.version, version)
                    self.assertEqual(reparsed.db, db)
                    reparsed_list = list(reparsed)
                self.assertEqual(len(reparsed_list), len(parsed))
                for orig_r, copy_r in zip(parsed, reparsed_list):
                    self._check_record(orig_r, copy_r)

    def _check_record(self, orig_r, copy_r):
        if orig_r.query is None:
            self.assertIsNone(copy_r.query)
        else:
            self.assertEqual(copy_r.query.id, orig_r.query.id)
        self.assertEqual(len(copy_r), len(orig_r))
        for orig_h, copy_h in zip(orig_r, copy_r):
            self.assertEqual(copy_h.target.id, orig_h.target.id)
            self.assertEqual(len(copy_h), len(orig_h))
            for orig_s, copy_s in zip(orig_h, copy_h):
                self.assertEqual(self._hsp_fields(copy_s), self._hsp_fields(orig_s))
                np.testing.assert_array_equal(copy_s.coordinates, orig_s.coordinates)
                self.assertEqual(
                    [f.qualifiers for f in copy_s.query.features],
                    [f.qualifiers for f in orig_s.query.features],
                )
                self.assertEqual(
                    [f.qualifiers for f in copy_s.target.features],
                    [f.qualifiers for f in orig_s.target.features],
                )

    def test_stream_mode_and_list_access(self):
        """Test binary-mode enforcement, indexing, slicing, and string formatting."""
        path = support.DATA / "Blast" / "xml_2218_blastp_002.xml"
        with open(path) as stream:
            with self.assertRaises(StreamModeError) as cm:
                Blast.parse(stream)
            self.assertEqual(
                str(cm.exception), "BLAST output files must be opened in binary mode."
            )
        with open(path, "rb") as stream:
            records = Blast.parse(stream)
            record0 = records[0]
        record1 = records[1]
        self.assertEqual(len(records), 2)
        self.assertEqual(records.program, "blastp")
        self.assertEqual(
            repr(record0),
            "<Bio.Blast.Record query.id='gi|585505|sp|Q08386|MOPB_RHOCA'; no hits>",
        )
        self.assertEqual(record1.query.id, "gi|129628|sp|P07175.1|PARA_AGRTU")
        self.assertEqual(
            str(records),
            """\
Program: BLASTP 2.2.18+
     db: gpipe/9606/Previous/protein

  Query: gi|585505|sp|Q08386|MOPB_RHOCA (length=270)
         Molybdenum-pterin-binding protein mopB >gi|310278|gb|AAA71913.1|
         molybdenum-pterin-binding protein
   Hits: No hits found

  Query: gi|129628|sp|P07175.1|PARA_AGRTU (length=222)
         Protein parA
   Hits: No hits found""",
        )
        with open(path, "rb") as stream:
            sliced = Blast.parse(stream)[:]
        self.assertEqual(sliced.program, "blastp")
        self.assertEqual(len(sliced), 2)

    def test_str_records_and_record_with_hits(self):
        """Test str(records) and str(record) formatting when hits are present."""
        path = support.DATA / "Blast" / "xml_21500_blastp_001.xml"
        with Blast.parse(path) as records:
            text = str(records)
        self.assertIn("Program: BLASTP 2.15.0+", text)
        self.assertIn("Query: WXX52402.1 (length=239)", text)
        self.assertIn("0      1  ref|WP_003221446.1|", text)
        record = Blast.read(path)
        self.assertIn("Program: BLASTP 2.15.0+", str(record))
        self.assertIn("9      1  ref|WP_326211018.1|", str(record))

    def test_phiblast_pattern_and_psiblast_xml2_targets(self):
        """Test PHI-BLAST pattern parameter and PSI-BLAST XML2 multi-target/empty-HSP details."""
        with Blast.parse(support.DATA / "Blast" / "phiblast.xml") as records:
            self.assertEqual(
                records.param["pattern"],
                "[LIVMF]-G-E-x-[GAS]-[LIVM]-x(5,11)-R-[STAQ]-A-x-[LIVMA]-x-[STACV]",
            )
        record = Blast.read(support.DATA / "Blast" / "xml2_21500_psiblast_001.xml")
        hit = record[0]
        self.assertEqual(len(hit.targets), 4)
        self.assertEqual(
            [t.annotations["taxid"] for t in hit.targets], [83333, 199310, 83334, 623]
        )
        self.assertEqual(hit[0].shape, (2, 0))

    def test_translated_blast_coded_by_features(self):
        """Test CDS coded_by qualifiers for blastx, tblastn, and tblastx."""
        cases = [
            ("xml_21500_blastx_001.xml", "AI021773.1:20..343", None),
            (
                "xml_21500_tblastn_001.xml",
                None,
                "gi|109713861|emb|AM260522.1|:325802..326503",
            ),
            (
                "xml_21500_tblastx_001.xml",
                "complement(Query_949527:436..702)",
                "gi|1048027041|ref|XM_017618728.1|:94..360",
            ),
        ]
        for filename, expected_q, expected_t in cases:
            with self.subTest(filename=filename):
                hsp = Blast.read(support.DATA / "Blast" / filename)[0][0]
                if expected_q is None:
                    self.assertEqual(hsp.query.features, [])
                else:
                    self.assertEqual(
                        hsp.query.features[0].qualifiers["coded_by"], expected_q
                    )
                if expected_t is None:
                    self.assertEqual(hsp.target.features, [])
                else:
                    self.assertEqual(
                        hsp.target.features[0].qualifiers["coded_by"], expected_t
                    )


class TestBlastErrors(unittest.TestCase):
    """Tests if the Blast XML parser raises the appropriate Exception."""

    def test_xml_to_xml2(self):
        """Do not silently write invalid XML2 from legacy XML records."""
        path = support.DATA / "Blast" / "xml_2218_blastp_002.xml"
        stream = io.BytesIO()
        with Blast.parse(path) as records:
            with self.assertRaisesRegex(ValueError, "XML.*XML2"):
                Blast.write(records, stream, "XML2")
        self.assertEqual(stream.getvalue(), b"")

    def test_not_xml(self):
        """Try to parse a FASTA file."""
        message = "Failed to parse the XML data (syntax error: line 1, column 0). Please make sure that the input data are in XML format."
        filename = "wisteria.nu"
        path = support.DATA / "Fasta" / filename
        with open(path, "rb") as stream:
            with self.assertRaises(Blast.NotXMLError) as cm:
                records = Blast.parse(stream)
            self.assertEqual(str(cm.exception), message)
        with self.assertRaises(Blast.NotXMLError) as cm:
            records = Blast.parse(path)
        self.assertEqual(str(cm.exception), message)

    def test_premature_end_header(self):
        """Try to parse an XML file terminating in the header."""
        message = r"^premature end of XML file: line [0-9]\d*, column [0-9]\d*$"
        filename = "broken1.xml"
        path = support.DATA / "Blast" / filename
        with open(path, "rb") as stream:
            with self.assertRaises(ValueError) as cm:
                records = Blast.parse(stream)
            self.assertRegex(str(cm.exception), message)
        with self.assertRaises(ValueError) as cm:
            records = Blast.parse(path)
        self.assertRegex(str(cm.exception), message)
        with open(path, "rb") as stream:
            with self.assertRaises(ValueError) as cm:
                records = Blast.read(stream)
            self.assertRegex(str(cm.exception), message)
        with self.assertRaises(ValueError) as cm:
            records = Blast.read(path)
        self.assertRegex(str(cm.exception), message)

    def test_premature_end_first_block(self):
        """Try to parse an XML file terminating within the first block."""
        message = r"^premature end of XML file: line [0-9]\d*, column [0-9]\d*$"
        filename = "broken2.xml"
        path = support.DATA / "Blast" / filename
        with open(path, "rb") as stream:
            records = Blast.parse(stream)
            with self.assertRaises(ValueError) as cm:
                record = next(records)
            self.assertRegex(str(cm.exception), message)
        with Blast.parse(path) as records:
            with self.assertRaises(ValueError) as cm:
                record = next(records)
            self.assertRegex(str(cm.exception), message)
        with open(path, "rb") as stream:
            with self.assertRaises(ValueError) as cm:
                record = Blast.read(stream)
            self.assertRegex(str(cm.exception), message)
        with self.assertRaises(ValueError) as cm:
            record = Blast.read(path)
        self.assertRegex(str(cm.exception), message)

    def test_premature_end_second_block(self):
        """Try to parse an XML file terminating in the second block."""
        message = r"^premature end of XML file: line [0-9]\d*, column [0-9]\d*$"
        filename = "broken3.xml"
        path = support.DATA / "Blast" / filename
        with open(path, "rb") as stream:
            records = Blast.parse(stream)
            with self.assertRaises(ValueError) as cm:
                record = next(records)
            self.assertRegex(str(cm.exception), message)
        with Blast.parse(path) as records:
            with self.assertRaises(ValueError) as cm:
                record = next(records)
            self.assertRegex(str(cm.exception), message)
        with open(path, "rb") as stream:
            with self.assertRaises(ValueError) as cm:
                record = Blast.read(stream)
            self.assertRegex(str(cm.exception), message)
        with self.assertRaises(ValueError) as cm:
            record = Blast.read(path)
        self.assertRegex(str(cm.exception), message)

    def test_premature_end_after_one_record(self):
        """Try to parse an XML file terminating after the first record."""
        message = r"^premature end of XML file: line [0-9]\d*, column [0-9]\d*$"
        filename = "broken4.xml"
        path = support.DATA / "Blast" / filename
        with open(path, "rb") as stream:
            records = Blast.parse(stream)
            record = next(records)
            with self.assertRaises(ValueError) as cm:
                record = next(records)
            self.assertRegex(str(cm.exception), message)
        with Blast.parse(path) as records:
            record = next(records)
            with self.assertRaises(ValueError) as cm:
                record = next(records)
            self.assertRegex(str(cm.exception), message)
        with open(path, "rb") as stream:
            with self.assertRaises(ValueError) as cm:
                record = Blast.read(stream)
            self.assertRegex(str(cm.exception), message)
        with self.assertRaises(ValueError) as cm:
            record = Blast.read(path)
        self.assertRegex(str(cm.exception), message)

    def test_corrupt_xml(self):
        """Try to parse a broken XML file."""
        message = "Failed to parse the XML data (not well-formed (invalid token): line 10, column 2). Please make sure that the input data are not corrupted."

        filename = "broken5.xml"
        path = support.DATA / "Blast" / filename
        with open(path, "rb") as stream:
            with self.assertRaises(Blast.CorruptedXMLError) as cm:
                records = Blast.parse(stream)
            self.assertEqual(str(cm.exception), message)
        with self.assertRaises(Blast.CorruptedXMLError) as cm:
            with Blast.parse(path):
                pass
            self.assertEqual(str(cm.exception), message)
        with open(path, "rb") as stream:
            with self.assertRaises(Blast.CorruptedXMLError) as cm:
                record = Blast.read(stream)
            self.assertEqual(str(cm.exception), message)
        with self.assertRaises(Blast.CorruptedXMLError) as cm:
            record = Blast.read(path)
        self.assertEqual(str(cm.exception), message)


class TestBlastMalformedInput(unittest.TestCase):
    """Malformed input raises ValueError, also under python -O."""

    def setUp(self):
        # Tests here that mock time.sleep would move qblast.previous into the
        # future, and so delay a real search run later in the same process.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonDeprecationWarning)
            from Bio.Blast import NCBIWWW

        for qblast in (Blast.qblast, NCBIWWW.qblast):
            patcher = mock.patch.object(qblast, "previous", 0)
            patcher.start()
            self.addCleanup(patcher.stop)

    def check_parse_error(self, filename, old, new, message):
        """Parse a test file with old replaced by new, and check the error."""
        path = support.DATA / "Blast" / filename
        with open(path, "rb") as stream:
            data = stream.read()
        self.assertIn(old, data)
        stream = io.BytesIO(data.replace(old, new, 1))
        with self.assertRaises(ValueError) as cm:
            list(Blast.parse(stream))
        self.assertEqual(str(cm.exception), message)

    def test_text_between_tags(self):
        """Text where only whitespace may appear between tags."""
        self.check_parse_error(
            "xml_2226_blastn_002.xml",
            b"  <BlastOutput_query-ID>",
            b"junk\n  <BlastOutput_query-ID>",
            "unexpected text 'junk' before tag <BlastOutput_query-ID>: line 9, "
            "column 2",
        )

    def test_text_before_end_tag(self):
        """Text where only whitespace may appear before a closing tag."""
        self.check_parse_error(
            "xml_2226_blastp_004.xml",
            b"</Hsp_midline>\n            </Hsp>",
            b"</Hsp_midline>junk\n            </Hsp>",
            "unexpected text 'junk' before tag </Hsp>: line 52, column 12",
        )

    def test_wrong_public_identifier(self):
        """DOCTYPE with an unexpected public identifier."""
        self.check_parse_error(
            "xml_2226_blastn_002.xml",
            b'"-//NCBI//NCBI BlastOutput/EN"',
            b'"-//NCBI//NCBI BlastOutput/XX"',
            "expected public identifier '-//NCBI//NCBI BlastOutput/EN' for the "
            "BLAST DTD, found '-//NCBI//NCBI BlastOutput/XX'",
        )

    def test_external_general_entity(self):
        """External entity referenced from the content, not the DOCTYPE."""
        # The DTD is loaded once per process, and only after that does the
        # entity handler stay installed past the DOCTYPE; parse a file first.
        path = support.DATA / "Blast" / "xml_2226_blastn_002.xml"
        with Blast.parse(path) as records:
            list(records)
        self.check_parse_error(
            "xml_2226_blastn_002.xml",
            b'NCBI_BlastOutput.dtd">\n<BlastOutput>',
            b'NCBI_BlastOutput.dtd" [<!ENTITY ext SYSTEM "NCBI_BlastOutput.dtd">]>\n'
            b"<BlastOutput>&ext;",
            "unexpected reference to external entity 'NCBI_BlastOutput.dtd' "
            "outside the DOCTYPE declaration: line 3",
        )

    def test_xml2_wrong_namespace(self):
        """XML2 root element in an unexpected namespace."""
        self.check_parse_error(
            "xml2_21500_blastn_001.xml",
            b'xmlns="http://www.ncbi.nlm.nih.gov"',
            b'xmlns="http://example.org"',
            "expected root element BlastXML2 or BlastOutput2 in namespace "
            "'http://www.ncbi.nlm.nih.gov', found 'BlastXML2' in namespace "
            "'http://example.org'",
        )

    def test_query_seq_length(self):
        """Query sequence that does not match the query length."""
        self.check_parse_error(
            "xml_2226_blastn_002.xml",
            b"<BlastOutput_query-len>128</BlastOutput_query-len>",
            b"<BlastOutput_query-len>128</BlastOutput_query-len>\n"
            b"  <BlastOutput_query-seq>ACGT</BlastOutput_query-seq>",
            "expected a query sequence of length 128 (the query length), "
            "found 4: line 11",
        )

    def test_xml2_query_strand(self):
        """XML2 query-strand other than Plus."""
        self.check_parse_error(
            "xml2_21500_blastn_001.xml",
            b"<query-strand>Plus</query-strand>",
            b"<query-strand>Minus</query-strand>",
            "unexpected value 'Minus' in tag <query-strand> (expected 'Plus')",
        )

    def test_xml2_hit_strand(self):
        """XML2 hit-strand other than Plus or Minus."""
        self.check_parse_error(
            "xml2_21500_blastn_001.xml",
            b"<hit-strand>Minus</hit-strand>",
            b"<hit-strand>minus</hit-strand>",
            "unexpected value 'minus' in tag <hit-strand> (expected 'Plus' or 'Minus')",
        )

    def test_align_len(self):
        """HSP whose align-len does not match its aligned sequences."""
        self.check_parse_error(
            "xml_2226_blastp_004.xml",
            b"<Hsp_align-len>98</Hsp_align-len>",
            b"<Hsp_align-len>97</Hsp_align-len>",
            "expected qseq and hseq of length 97 (the align-len), "
            "found lengths 98 and 98: line 52",
        )

    def test_query_span(self):
        """HSP whose query-from and query-to do not match its qseq."""
        self.check_parse_error(
            "xml_2226_blastp_004.xml",
            b"<Hsp_query-to>98</Hsp_query-to>",
            b"<Hsp_query-to>99</Hsp_query-to>",
            "query-from 1 and query-to 99 span 99 residues, expected 98 to "
            "match qseq: line 52",
        )

    def test_blastx_query_frame(self):
        """blastx HSP whose query-frame does not match its query-from."""
        self.check_parse_error(
            "xml_2900_blastx_001.xml",
            b"<Hsp_query-frame>2</Hsp_query-frame>",
            b"<Hsp_query-frame>3</Hsp_query-frame>",
            "query-from 20 implies query-frame 2, found 3: line 52",
        )

    def test_tblastn_hit_span(self):
        """tblastn HSP whose hit-from and hit-to do not match its hseq."""
        self.check_parse_error(
            "xml_2900_tblastn_001.xml",
            b"<Hsp_hit-to>326503</Hsp_hit-to>",
            b"<Hsp_hit-to>326506</Hsp_hit-to>",
            "hit-from 325802 and hit-to 326506 span 705 nucleotides, expected "
            "702 to code for the 234 residues in hseq: line 52",
        )

    def test_tblastn_negative_hit_frame(self):
        """tblastn HSP whose negative hit-frame does not match its hit-to."""
        self.check_parse_error(
            "xml_2900_tblastn_001.xml",
            b"<Hsp_hit-frame>-2</Hsp_hit-frame>",
            b"<Hsp_hit-frame>-1</Hsp_hit-frame>",
            "hit-to 1330869 on a hit of length 1603093 implies hit-frame -2, "
            "found -1: line 136",
        )

    def test_xml2_psiblast_sequence_without_align_len(self):
        """PSI-BLAST XML2 HSP with an aligned sequence but no align-len."""
        self.check_parse_error(
            "xml2_21500_psiblast_001.xml",
            b"<qseq></qseq>",
            b"<qseq>MKV</qseq>",
            "expected empty qseq and hseq in an HSP without align-len, "
            "found lengths 3 and 0: line 80",
        )

    def test_write_unbalanced_coded_by(self):
        """Writing an HSP whose coded_by qualifier lacks its closing bracket."""
        path = support.DATA / "Blast" / "xml_2900_tblastn_001.xml"
        with open(path, "rb") as stream:
            records = Blast.parse(stream)
            records = records[:]
        for hit in records[0]:
            for hsp in hit:
                qualifiers = hsp.target.features[0].qualifiers
                if qualifiers["coded_by"].startswith("complement("):
                    qualifiers["coded_by"] = qualifiers["coded_by"][:-1]
        stream = io.BytesIO()
        with self.assertRaises(ValueError) as cm:
            Blast.write(records, stream)
        self.assertEqual(
            str(cm.exception),
            "expected coded_by qualifier "
            "'complement(gi|1559948212|dbj|AP017633.1|:1330168..1330869' "
            "to end with ')'",
        )

    def test_qblast_unexpected_answer(self):
        """NCBI answering a qblast request with something other than XML."""
        ref_page = io.BytesIO(b"RID = ABC123\nRTOE = 11\n")
        answer = io.BufferedReader(io.BytesIO(b"Error: database not found\n"))
        with (
            mock.patch.object(Blast, "urlopen", side_effect=[ref_page, answer]),
            mock.patch.object(Blast.time, "sleep"),
            self.assertRaises(ValueError) as cm,
        ):
            Blast.qblast("blastn", "nt", "ACGT")
        self.assertEqual(
            str(cm.exception),
            "expected XML output from the BLAST server starting with "
            "b'<?xml ', found b'Error: database not found\\n'",
        )
        self.assertTrue(answer.closed)

    def test_qblast_status_in_info_block(self):
        """qblast must read the status from the QBlastInfo block of the page."""
        # "Status=" earlier on the page, outside the QBlastInfo block.
        page = (
            b"<!DOCTYPE html><html>\n"
            b"<script>var url = 'Blast.cgi?CMD=Get&Status=' + status;</script>\n"
            b"<!--QBlastInfoBegin\n\tStatus=FAILED\nQBlastInfoEnd\n-->"
        )
        responses = [
            io.BytesIO(b"RID = ABC123\nRTOE = 11\n"),
            io.BufferedReader(io.BytesIO(page)),
            AssertionError("qblast polled again"),
        ]
        with (
            mock.patch.object(Blast, "urlopen", side_effect=responses),
            mock.patch.object(Blast.time, "sleep"),
            self.assertRaises(RuntimeError) as cm,
        ):
            Blast.qblast("blastn", "nt", "ACGT")
        self.assertEqual(
            str(cm.exception), "BLAST request ABC123 has status FAILED on the server"
        )

    def test_qblast_closes_status_page_on_read_error(self):
        """qblast must close a status page that fails while it is being read."""

        class StalledPage(io.BufferedReader):
            def read(self, size=-1):
                raise TimeoutError("timed out")

        page = b"<!DOCTYPE html><html>\n<!--QBlastInfoBegin\n\tStatus=WAITING\nQBlastInfoEnd\n-->"
        stalled = StalledPage(io.BytesIO(page))
        responses = [io.BytesIO(b"RID = ABC123\nRTOE = 11\n"), stalled]
        with (
            mock.patch.object(Blast, "urlopen", side_effect=responses),
            mock.patch.object(Blast.time, "sleep"),
            self.assertRaises(TimeoutError),
        ):
            Blast.qblast("blastn", "nt", "ACGT")
        self.assertTrue(stalled.closed)

    def test_qblast_failed_status(self):
        """qblast must stop polling a search that failed or that NCBI forgot."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonDeprecationWarning)
            from Bio.Blast import NCBIWWW

        page = b"<!DOCTYPE html><html>\n<!--QBlastInfoBegin\n\tStatus=%s\nQBlastInfoEnd\n-->"
        for qblast in (Blast.qblast, NCBIWWW.qblast):
            module = sys.modules[qblast.__module__]
            for status in ("FAILED", "UNKNOWN"):
                with self.subTest(qblast=qblast.__module__, status=status):
                    responses = [
                        io.BytesIO(b"RID = ABC123\nRTOE = 11\n"),
                        io.BufferedReader(io.BytesIO(page % status.encode())),
                        # The status will not change, so a qblast that polls
                        # again would poll forever.
                        AssertionError("qblast polled again"),
                    ]
                    with (
                        mock.patch.object(module, "urlopen", side_effect=responses),
                        mock.patch("time.sleep"),
                        self.assertRaises(RuntimeError) as cm,
                    ):
                        qblast("blastn", "nt", "ACGT")
                    self.assertEqual(
                        str(cm.exception),
                        f"BLAST request ABC123 has status {status} on the server",
                    )

    def test_qblast_closes_status_page(self):
        """qblast must close each status page before it polls again."""
        ref_page = io.BytesIO(b"RID = ABC123\nRTOE = 11\n")
        page = b"<!DOCTYPE html><html>\n<!--QBlastInfoBegin\n\tStatus=WAITING\nQBlastInfoEnd\n-->"
        waiting = io.BufferedReader(io.BytesIO(page))
        answer = io.BufferedReader(io.BytesIO(b"<?xml version='1.0'?>\n"))
        responses = [ref_page, waiting]
        closed_at_next_poll = []

        def urlopen(request, timeout=None):
            if responses:
                return responses.pop(0)
            # The next poll; by now the status page must be closed.
            closed_at_next_poll.append(waiting.closed)
            return answer

        with (
            mock.patch.object(Blast, "urlopen", urlopen),
            mock.patch.object(Blast.time, "sleep"),
            Blast.qblast("blastn", "nt", "ACGT") as stream,
        ):
            self.assertIs(stream, answer)
        self.assertEqual(closed_at_next_poll, [True])

    def test_qblast_max_wait(self):
        """qblast must give up on a search still running after max_wait seconds."""
        page = b"<!DOCTYPE html><html>\n<!--QBlastInfoBegin\n\tStatus=WAITING\nQBlastInfoEnd\n-->"
        responses = [io.BytesIO(b"RID = ABC123\nRTOE = 11\n")]
        responses += [io.BufferedReader(io.BytesIO(page)) for i in range(20)]
        responses.append(AssertionError("qblast still polling after 20 polls"))
        # A simulated clock, so the test does not take 15 minutes.
        clock = [1000.0]

        def sleep(seconds):
            clock[0] += seconds

        with (
            mock.patch.object(Blast, "urlopen", side_effect=responses) as urlopen,
            mock.patch.object(Blast.time, "time", lambda: clock[0]),
            mock.patch.object(Blast.time, "monotonic", lambda: clock[0]),
            mock.patch.object(Blast.time, "sleep", sleep),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            with self.assertRaises(TimeoutError) as cm:
                Blast.qblast("blastn", "nt", "ACGT", max_wait=900)
        self.assertEqual(
            str(cm.exception), "BLAST request ABC123 did not finish within 900 seconds"
        )
        # The submit request, then a poll every minute from 0 to 840 seconds;
        # at 900 seconds the time is up, so there is no further poll.
        self.assertEqual(urlopen.call_count, 1 + 15)
        self.assertEqual(clock[0], 1000.0 + 900)
        # The warning after 10 minutes is given once, not on every poll.
        self.assertEqual(
            [str(warning.message) for warning in caught],
            [
                (
                    "BLAST request ABC123 is taking longer than 10 minutes, "
                    "consider re-issuing it"
                )
            ],
        )

    def test_qblast_max_wait_shorter_than_poll_interval(self):
        """qblast must not poll again once max_wait seconds have passed."""
        page = b"<!DOCTYPE html><html>\n<!--QBlastInfoBegin\n\tStatus=WAITING\nQBlastInfoEnd\n-->"
        responses = [
            io.BytesIO(b"RID = ABC123\nRTOE = 11\n"),
            io.BufferedReader(io.BytesIO(page)),
            # A poll after max_wait would get the results, too late.
            io.BufferedReader(io.BytesIO(b"<?xml version='1.0'?>\n")),
        ]
        clock = [1000.0]

        def sleep(seconds):
            clock[0] += seconds

        with (
            mock.patch.object(Blast, "urlopen", side_effect=responses) as urlopen,
            mock.patch.object(Blast.time, "time", lambda: clock[0]),
            mock.patch.object(Blast.time, "monotonic", lambda: clock[0]),
            mock.patch.object(Blast.time, "sleep", sleep),
            self.assertRaises(TimeoutError) as cm,
        ):
            Blast.qblast("blastn", "nt", "ACGT", max_wait=1)
        self.assertEqual(
            str(cm.exception), "BLAST request ABC123 did not finish within 1 seconds"
        )
        # The submit request and one poll; qblast sleeps 1 second, not the
        # 60 seconds to the next poll.
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(clock[0], 1000.0 + 1)

    def test_qblast_max_wait_sleep_ends_early(self):
        """qblast must not poll after max_wait if its sleep ends slightly early."""
        page = b"<!DOCTYPE html><html>\n<!--QBlastInfoBegin\n\tStatus=WAITING\nQBlastInfoEnd\n-->"
        responses = [
            io.BytesIO(b"RID = ABC123\nRTOE = 11\n"),
            io.BufferedReader(io.BytesIO(page)),
            # A poll after max_wait would get the results, too late, and
            # sooner than the NCBI allows.
            io.BufferedReader(io.BytesIO(b"<?xml version='1.0'?>\n")),
        ]
        clock = [1000.0]

        def sleep(seconds):
            # A coarse clock: the sleep appears to end a millisecond early.
            clock[0] += seconds - 0.001

        with (
            mock.patch.object(Blast, "urlopen", side_effect=responses) as urlopen,
            mock.patch.object(Blast.time, "time", lambda: clock[0]),
            mock.patch.object(Blast.time, "monotonic", lambda: clock[0]),
            mock.patch.object(Blast.time, "sleep", sleep),
            self.assertRaises(TimeoutError),
        ):
            Blast.qblast("blastn", "nt", "ACGT", max_wait=1)
        self.assertEqual(urlopen.call_count, 2)

    def test_qblast_max_wait_does_not_delay_later_polls(self):
        """A qblast call that timed out must not hold back the next call's poll."""
        page = b"<!DOCTYPE html><html>\n<!--QBlastInfoBegin\n\tStatus=WAITING\nQBlastInfoEnd\n-->"
        clock = [1000.0]
        polls = []

        def urlopen(request, timeout):
            if b"CMD=Get" in request.data:
                polls.append(clock[0])
                return io.BufferedReader(io.BytesIO(page))
            return io.BytesIO(b"RID = ABC123\nRTOE = 11\n")

        def sleep(seconds):
            clock[0] += seconds

        with (
            mock.patch.object(Blast, "urlopen", side_effect=urlopen),
            mock.patch.object(Blast.time, "time", lambda: clock[0]),
            mock.patch.object(Blast.time, "monotonic", lambda: clock[0]),
            mock.patch.object(Blast.time, "sleep", sleep),
        ):
            for i in range(3):
                with self.assertRaises(TimeoutError):
                    Blast.qblast("blastn", "nt", "ACGT", max_wait=10)
        # The first call polls at once, then times out at 1010 seconds. The
        # second must wait until 20 seconds after that poll, and times out
        # first, at 1020 seconds. The third call is then free to poll.
        self.assertEqual(polls, [1000.0, 1020.0])
        self.assertEqual(clock[0], 1030.0)

    def test_qblast_password_keeps_global_opener(self):
        """Using qblast with a password must not replace urllib's global opener."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonDeprecationWarning)
            from Bio.Blast import NCBIWWW

        previous = urllib.request._opener
        self.addCleanup(urllib.request.install_opener, previous)
        url_base = "http://localhost/blast"
        xml = "<?xml version='1.0'?>\n"
        # Bio.Blast.qblast returns bytes; the deprecated NCBIWWW.qblast, text.
        for qblast, expected in [(Blast.qblast, xml.encode()), (NCBIWWW.qblast, xml)]:
            with self.subTest(qblast=qblast.__module__):
                opener = mock.Mock()
                opener.open.side_effect = [
                    io.BytesIO(b"RID = ABC123\nRTOE = 11\n"),
                    io.BufferedReader(io.BytesIO(xml.encode())),
                ]
                module = sys.modules[qblast.__module__]
                with (
                    mock.patch.object(module, "build_opener", return_value=opener),
                    mock.patch.object(
                        module, "urlopen", side_effect=AssertionError("urlopen used")
                    ),
                    mock.patch("time.sleep"),
                ):
                    stream = qblast(
                        "blastn",
                        "nt",
                        "ACGT",
                        url_base=url_base,
                        password="secret",  # noqa: S106
                    )
                self.assertEqual(stream.read(), expected)
                # Both the submit and the poll request went through the opener.
                self.assertEqual(
                    [call.args[0].full_url for call in opener.open.call_args_list],
                    [url_base, url_base],
                )
                self.assertIs(urllib.request._opener, previous)

    def test_ncbiwww_qblast_timeout(self):
        """The deprecated NCBIWWW.qblast must pass timeout to every request."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonDeprecationWarning)
            from Bio.Blast import NCBIWWW

        responses = [
            io.BytesIO(b"RID = ABC123\nRTOE = 11\n"),
            io.BufferedReader(io.BytesIO(b"<?xml version='1.0'?>\n")),
        ]
        with (
            mock.patch.object(NCBIWWW, "urlopen", side_effect=responses) as urlopen,
            mock.patch("time.sleep"),
        ):
            NCBIWWW.qblast("blastn", "nt", "ACGT", timeout=0.5)
        # Both the submit and the poll request use the timeout.
        self.assertEqual(
            [call.kwargs for call in urlopen.call_args_list],
            [{"timeout": 0.5}, {"timeout": 0.5}],
        )

    def run_qblast_with_timeout(self, serve):
        """Run qblast with timeout=0.5 in a child process against serve.

        serve(accept) answers qblast in a thread of this process; accept()
        returns the next connection from the child, or raises
        ConnectionAbortedError once the child has exited. qblast runs in a
        child process, so a qblast that ignores its timeout is killed after
        60 seconds instead of hanging the test run. Return the name of the
        exception qblast raised.
        """
        server = socket.create_server(("127.0.0.1", 0))
        # Wait in short steps, so the server thread sees when the child exits.
        # Closing the socket does not wake a blocked accept() on Linux.
        server.settimeout(0.5)
        done = threading.Event()

        def accept():
            while not done.is_set():
                try:
                    return server.accept()[0]
                except TimeoutError:
                    pass
            raise ConnectionAbortedError("the child process has exited")

        def run():
            try:
                serve(accept)
            except ConnectionAbortedError:
                pass

        url_base = "http://127.0.0.1:%d/Blast.cgi" % server.getsockname()[1]
        code = f"""\
from unittest import mock
from Bio import Blast
with mock.patch.object(Blast.time, "sleep"):
    try:
        Blast.qblast("blastn", "nt", "ACGT", url_base={url_base!r}, timeout=0.5)
    except Exception as exception:
        print(type(exception).__name__)
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        # Talk to the local server directly, even if a proxy is configured
        for name in ("no_proxy", "NO_PROXY"):
            env[name] = "127.0.0.1"
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            result = subprocess.run(
                [sys.executable, "-c", code],
                check=False,
                timeout=60,
                capture_output=True,
                text=True,
                env=env,
            )
        except subprocess.TimeoutExpired:
            self.fail("qblast was still waiting for the server after 60 seconds")
        finally:
            done.set()
            thread.join(15)
            server.close()
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    @staticmethod
    def read_until_hangup(connection):
        """Read a request until the client hangs up, for at most 10 seconds.

        A qblast that ignores its timeout is then disconnected after 10
        seconds, so the test fails instead of waiting for the child's 60.
        """
        connection.settimeout(10)
        try:
            while connection.recv(65536):
                pass
        except OSError:  # a timeout, or the client reset the connection
            pass
        finally:
            connection.close()

    def test_qblast_timeout(self):
        """A server that stops answering must not block qblast forever."""
        connections = []

        def serve(accept):
            # Answer the submit request with a reference page, then accept
            # the poll request and never reply to it.
            connection = accept()
            connections.append(connection)
            connection.sendall(b"HTTP/1.0 200 OK\r\n\r\nRID = ABC123\nRTOE = 11\n")
            connection.shutdown(socket.SHUT_WR)
            self.read_until_hangup(connection)
            connection = accept()
            connections.append(connection)
            self.read_until_hangup(connection)

        self.assertEqual(self.run_qblast_with_timeout(serve), "TimeoutError")
        self.assertEqual(len(connections), 2)

    def test_qblast_timeout_on_submit(self):
        """A server that never answers the submit request must not block qblast."""
        connections = []

        def serve(accept):
            # Accept the submit request and never reply to it.
            connection = accept()
            connections.append(connection)
            self.read_until_hangup(connection)

        self.assertEqual(self.run_qblast_with_timeout(serve), "TimeoutError")
        self.assertEqual(len(connections), 1)

    def test_qblast_timeout_server_stops(self):
        """The test server must stop cleanly if the child never connects."""
        aborted = []

        def serve(accept):
            try:
                accept()
            except ConnectionAbortedError:
                aborted.append(True)
                raise

        # A child that exits at once, for example on an import error.
        exited = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(subprocess, "run", return_value=exited):
            self.assertEqual(self.run_qblast_with_timeout(serve), "")
        # The server thread saw the child exit before the helper returned.
        self.assertEqual(aborted, [True])


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
