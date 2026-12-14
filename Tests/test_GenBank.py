# Copyright 2001-2004 by Brad Chapman.  All rights reserved.
# Revisions copyright 2007-2016 by Peter Cock. All rights reserved.
# Revisions copyright 2013 by Kai Blin. All rights reserved.
# Revisions copyright 2015-2016 by Peter Cock.
# Revisions copyright 2019 by Sergio Valqui.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for the GenBank module."""

import copy
import os
import re
import subprocess
import sys
import tempfile
import unittest
import warnings
from datetime import datetime
from io import StringIO

import support

import Bio
from Bio import BiopythonParserWarning
from Bio import BiopythonWarning

# GenBank stuff to test:
from Bio import GenBank
from Bio import SeqIO
from Bio.GenBank import Record
from Bio.Seq import Seq
from Bio.Seq import UndefinedSequenceError
from Bio.SeqFeature import FeatureLocation
from Bio.SeqFeature import SeqFeature
from Bio.SeqRecord import SeqRecord


class TestBasics(unittest.TestCase):
    def do_comparison(self, good_record, test_record):
        """Compare two records to see if they are the same.

        This compares the two GenBank records line by line.
        """
        good_handle = StringIO(good_record)
        test_handle = StringIO(test_record)
        while True:
            good_line = good_handle.readline()
            test_line = test_handle.readline()
            if not good_line and not test_line:
                break
            self.assertTrue(good_line, f"Extra info in Test: {test_line!r}")
            self.assertTrue(test_line, f"Extra info in Expected: {good_line!r}")
            test_normalized = " ".join(x for x in test_line.split() if x)
            good_normalized = " ".join(x for x in good_line.split() if x)
            self.assertEqual(test_normalized, good_normalized)

    def test_write_format(self):
        """Test writing to the difference formats."""
        # We only test writing on a subset of the examples:
        filenames = [
            "noref.gb",
            "cor6_6.gb",
            "iro.gb",
            "pri1.gb",
            "arab1.gb",
            "extra_keywords.gb",
            "one_of.gb",
            "origin_line.gb",
        ]
        # don't test writing on protein_refseq, since it is horribly nasty
        # don't test writing on the CONTIG refseq, because the wrapping of
        # locations won't work exactly
        # don't test writing on blank_seq because it lacks a sequence type
        # don't test dbsource_wrap because it is a junky RefSeq file
        record_parser = GenBank.RecordParser(debug_level=0)
        for filename in filenames:
            path = support.DATA / "GenBank" / filename
            with open(path) as cur_handle, open(path) as compare_handle:
                iterator = GenBank.Iterator(cur_handle, record_parser)
                compare_iterator = GenBank.Iterator(compare_handle)
                while True:
                    cur_rec = next(iterator)
                    compare_record = next(compare_iterator)
                    if cur_rec is None or compare_record is None:
                        break
                    output_record = str(cur_rec) + "\n"
                    self.do_comparison(compare_record, output_record)

    def test_cleaning_features(self):
        """Test the ability to clean up feature values."""
        gb_parser = GenBank.FeatureParser(
            feature_cleaner=GenBank.utils.FeatureValueCleaner()
        )
        path = support.DATA / "GenBank" / "arab1.gb"
        with open(path) as handle:
            iterator = GenBank.Iterator(handle, gb_parser)
            first_record = next(iterator)
        # test for cleaning of translation
        translation_feature = first_record.features[1]
        test_trans = translation_feature.qualifiers["translation"][0]
        self.assertNotIn(" ", test_trans, "Did not clean spaces out of the translation")
        self.assertNotIn(
            "\012", test_trans, "Did not clean newlines out of the translation"
        )

    def test_ensembl_locus(self):
        """Test the ENSEMBL locus line."""
        line = "LOCUS       HG531_PATCH 1000000 bp DNA HTG 18-JUN-2011\n"
        s = GenBank.Scanner.GenBankScanner()
        c = GenBank._FeatureConsumer(True)
        s._feed_first_line(c, line)
        self.assertEqual(c.data.name, "HG531_PATCH")
        self.assertEqual(c._expected_size, 1000000)
        line = "LOCUS       HG531_PATCH 759984 bp DNA HTG 18-JUN-2011\n"
        s = GenBank.Scanner.GenBankScanner()
        c = GenBank._FeatureConsumer(True)
        s._feed_first_line(c, line)
        self.assertEqual(c.data.name, "HG531_PATCH")
        self.assertEqual(c._expected_size, 759984)
        line = "LOCUS       HG506_HG1000_1_PATCH 814959 bp DNA HTG 18-JUN-2011\n"
        s = GenBank.Scanner.GenBankScanner()
        c = GenBank._FeatureConsumer(True)
        s._feed_first_line(c, line)
        self.assertEqual(c.data.name, "HG506_HG1000_1_PATCH")
        self.assertEqual(c._expected_size, 814959)
        line = "LOCUS       HG506_HG1000_1_PATCH 1219964 bp DNA HTG 18-JUN-2011\n"
        s = GenBank.Scanner.GenBankScanner()
        c = GenBank._FeatureConsumer(True)
        s._feed_first_line(c, line)
        self.assertEqual(c.data.name, "HG506_HG1000_1_PATCH")
        self.assertEqual(c._expected_size, 1219964)


_GENBANK_FIXTURES = (
    # (filename, n_records, locus, seq_len, accession, n_refs, n_feats,
    #  feat_id, seq_prefix, mol_type, division, n_dbxrefs, rec_warns, feat_warns)
    (
        "noref.gb",
        1,
        "NM_006141",
        1622,
        ["NM_006141"],
        0,
        3,
        "NM_006141.1",
        "GGCAAGATGGCG",
        "mRNA",
        "PRI",
        0,
        0,
        0,
    ),
    (
        "cor6_6.gb",
        6,
        "ATCOR66M",
        513,
        ["X55053"],
        2,
        3,
        "X55053.1",
        "AACAAAACACAC",
        "mRNA",
        "PLN",
        0,
        0,
        0,
    ),
    (
        "iro.gb",
        1,
        "IRO125195",
        1326,
        ["AL109817"],
        2,
        5,
        "AL109817.1",
        "CACAGGCCCAGA",
        "mRNA",
        "PRI",
        0,
        0,
        0,
    ),
    (
        "pri1.gb",
        1,
        "HUGLUT1",
        741,
        ["U05344"],
        2,
        5,
        "U05344.1",
        "GATCATGCATGC",
        "DNA",
        "PRI",
        0,
        0,
        0,
    ),
    (
        "arab1.gb",
        1,
        "AC007323",
        86436,
        ["AC007323"],
        5,
        19,
        "AC007323.5",
        "AAGCTTTGCTAC",
        "DNA",
        "PLN",
        0,
        0,
        0,
    ),
    (
        "protein_refseq.gb",
        1,
        "NP_034640",
        182,
        ["NP_034640"],
        1,
        7,
        "NP_034640.1",
        "MNNRWILHAAFL",
        "protein",
        "ROD",
        0,
        0,
        0,
    ),
    (
        "extra_keywords.gb",
        1,
        "DMBR25B3",
        154329,
        ["AL138972"],
        2,
        25,
        "AL138972.1",
        "TCCAGGGGATTC",
        "DNA",
        "INV",
        0,
        0,
        0,
    ),
    (
        "one_of.gb",
        1,
        "HSTMPO1",
        2509,
        ["U18266"],
        2,
        6,
        "U18266.1",
        "GAATTCAGATAG",
        "DNA",
        "PRI",
        0,
        0,
        0,
    ),
    (
        "NT_019265.gb",
        1,
        "NT_019265",
        0,
        ["NT_019265"],
        1,
        5,
        "NT_019265.6",
        None,
        "DNA",
        "CON",
        0,
        0,
        0,
    ),
    (
        "origin_line.gb",
        1,
        "NC_002678",
        180,
        ["NC_002678"],
        2,
        2,
        "NC_002678.1",
        "TTAATTAACTGT",
        "DNA",
        "BCT",
        0,
        0,
        0,
    ),
    (
        "blank_seq.gb",
        1,
        "NP_001832",
        360,
        ["NP_001832"],
        3,
        4,
        "NP_001832.1",
        "MEECWVTEIANG",
        "protein",
        "PRI",
        0,
        0,
        0,
    ),
    (
        "dbsource_wrap.gb",
        1,
        "SCX3_BUTOC",
        64,
        ["P01485"],
        1,
        7,
        "P01485",
        "VKDGYIVDDRNC",
        "protein",
        "INV",
        0,
        0,
        0,
    ),
    (
        "gbvrl1_start.seq",
        3,
        "AB000048",
        2007,
        ["AB000048"],
        2,
        2,
        "AB000048.1",
        "ATGTCTGGCAAC",
        "DNA",
        "VRL",
        0,
        0,
        0,
    ),
    (
        "NC_005816.gb",
        1,
        "NC_005816",
        9609,
        ["NC_005816"],
        4,
        41,
        "NC_005816.1",
        "TGTAACGAACGG",
        "DNA",
        "BCT",
        1,
        0,
        0,
    ),
    (
        "no_end_marker.gb",
        1,
        "AB070938",
        6497,
        ["AB070938"],
        0,
        1,
        "AB070938.1",
        "CTAGCAGCCCGC",
        "DNA",
        "BCT",
        0,
        1,
        1,
    ),
    (
        "wrong_sequence_indent.gb",
        1,
        "AB070938",
        6497,
        ["AB070938"],
        0,
        1,
        "AB070938.1",
        "CTAGCAGCCCGC",
        "DNA",
        "BCT",
        0,
        109,
        109,
    ),
    (
        "invalid_locus_line_spacing.gb",
        1,
        "AB070938",
        6497,
        ["AB070938"],
        0,
        1,
        "AB070938.1",
        "CTAGCAGCCCGC",
        "DNA",
        "BCT",
        0,
        1,
        1,
    ),
    (
        "empty_feature_qualifier.gb",
        1,
        "AB070938",
        6497,
        ["AB070938"],
        0,
        1,
        "AB070938.1",
        "CTAGCAGCCCGC",
        "DNA",
        "BCT",
        0,
        0,
        0,
    ),
    (
        "invalid_misc_feature.gb",
        1,
        "AB070938",
        6497,
        ["AB070938"],
        0,
        1,
        "AB070938.1",
        "CTAGCAGCCCGC",
        "DNA",
        "BCT",
        0,
        1,
        1,
    ),
    (
        "1MRR_A.gp",
        1,
        "1MRR_A",
        375,
        ["1MRR_A"],
        3,
        28,
        "1MRR_A",
        "AYTTFSATKNDQ",
        "protein",
        "BCT",
        0,
        0,
        19,
    ),
)


def _iter_genbank_records(path, parser):
    records = []
    with open(path) as handle:
        iterator = GenBank.Iterator(handle, parser)
        while True:
            try:
                record = next(iterator)
            except StopIteration:
                break
            if record is None:
                break
            records.append(record)
    return records


def _origin_sequences(path):
    """Read just the numbered sequence lines from the GenBank fixtures."""
    for record in re.split(r"^//\s*$", path.read_text(), flags=re.MULTILINE):
        if record.strip():
            lines = record.splitlines()
            origin = next(
                (i for i, line in enumerate(lines) if line.startswith("ORIGIN")), None
            )
            yield (
                None
                if origin is None
                else "".join(
                    "".join(line.split()[1:]) for line in lines[origin + 1 :]
                ).upper()
            )


class TestRecordParser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec_parser = GenBank.RecordParser(debug_level=0)

    def perform_record_parser_test(
        self,
        record,
        length,
        locus,
        definition,
        accession,
        titles,
        features,
        tls=None,
        tsa=None,
    ):
        self.assertEqual(len(record.sequence), length)
        self.assertEqual(record.locus, locus)
        self.assertEqual(record.definition, definition)
        self.assertEqual(record.accession, accession)
        self.assertEqual(
            tuple(reference.title for reference in record.references), titles
        )
        self.assertEqual(len(record.features), len(features))
        for feature1, feature2 in zip(record.features, features):
            self.assertEqual(feature1.key, feature2[0])
            self.assertEqual(feature1.location, feature2[1])
            self.assertEqual(len(feature1.qualifiers), len(feature2[2]))
            for qualifier, (key, value) in zip(feature1.qualifiers, feature2[2]):
                self.assertEqual(qualifier.key, key)
                self.assertEqual(qualifier.value, value)
        if tls:
            self.assertEqual(tls, record.tls)
        if tsa:
            self.assertEqual(tsa, record.tsa)

    def test_record_parser_fixtures(self):
        """Test GenBank.RecordParser across all standard and edge-case fixtures."""
        for (
            filename,
            n_records,
            locus,
            seq_len,
            accession,
            n_refs,
            n_feats,
            _feat_id,
            _seq_prefix,
            _mol_type,
            _division,
            _n_dbxrefs,
            rec_warns,
            _feat_warns,
        ) in _GENBANK_FIXTURES:
            with self.subTest(filename=filename):
                path = support.DATA / "GenBank" / filename
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    records = _iter_genbank_records(path, self.rec_parser)
                self.assertEqual(len(caught), rec_warns)
                for w in caught:
                    self.assertIs(w.category, BiopythonParserWarning)
                self.assertEqual(len(records), n_records)
                first = records[0]
                self.assertEqual(first.locus, locus)
                self.assertEqual(len(first.sequence), seq_len)
                self.assertEqual(first.accession, accession)
                self.assertEqual(len(first.references), n_refs)
                self.assertEqual(len(first.features), n_feats)
                self.assertEqual(
                    [record.sequence for record in records],
                    [sequence or "" for sequence in _origin_sequences(path)],
                )

    def test_record_parser_noref_details(self):
        """Verify full feature/qualifier structure on noref.gb."""
        records = _iter_genbank_records(
            support.DATA / "GenBank" / "noref.gb", self.rec_parser
        )
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(
            record.definition,
            "Homo sapiens dynein, cytoplasmic, light intermediate polypeptide 2 "
            "(DNCLI2), mRNA",
        )
        self.assertEqual(
            [(f.key, f.location, len(f.qualifiers)) for f in record.features],
            [("source", "1..1622", 3), ("gene", "1..1622", 3), ("CDS", "7..1485", 8)],
        )
        self.assertEqual(
            [(q.key, q.value) for q in record.features[0].qualifiers],
            [
                ("/organism=", '"Homo sapiens"'),
                ("/db_xref=", '"taxon:9606"'),
                ("/map=", '"16"'),
            ],
        )

    def test_record_parser_empty_note(self):
        path = support.DATA / "GenBank" / "empty_feature_qualifier.gb"
        (record,) = _iter_genbank_records(path, self.rec_parser)
        notes = [
            (qualifier.key, qualifier.value)
            for qualifier in record.features[0].qualifiers
            if qualifier.key.startswith("/note")
        ]
        self.assertEqual(
            notes,
            [
                ("/note=", '"This is a correct note, the following one isn\'t"'),
                ("/note", ""),
            ],
        )

    def test_record_parser_multirecord(self):
        """Verify all records in multi-record files cor6_6.gb and gbvrl1_start.seq."""
        cor6 = _iter_genbank_records(
            support.DATA / "GenBank" / "cor6_6.gb", self.rec_parser
        )
        self.assertEqual(
            [(r.locus, len(r.sequence), len(r.features)) for r in cor6],
            [
                ("ATCOR66M", 513, 3),
                ("ATKIN2", 880, 15),
                ("BNAKINI", 441, 6),
                ("ARU237582", 206, 7),
                ("BRRBIF72", 282, 3),
                ("AF297471", 497, 4),
            ],
        )
        vrl = _iter_genbank_records(
            support.DATA / "GenBank" / "gbvrl1_start.seq", self.rec_parser
        )
        self.assertEqual([r.locus for r in vrl], ["AB000048", "AB000049", "AB000050"])

    def test_wgs_record_serialization(self):
        """Test serializing WGS and WGS_SCAFLD ranges."""
        path = support.DATA / "GenBank" / "noref.gb"
        with open(path) as handle:
            source = handle.read()
        source = source.replace(
            "ORIGIN      \n",
            "WGS         ABCD01000001-ABCD01000002\n"
            "WGS_SCAFLD  ABCD01000003-ABCD01000004\n"
            "WGS_SCAFLD  ABCD01000005-ABCD01000006\n"
            "ORIGIN      \n",
        )

        record = next(GenBank.Iterator(StringIO(source), self.rec_parser))

        self.assertEqual(record.wgs, ["ABCD01000001", "ABCD01000002"])
        self.assertEqual(
            record.wgs_scafld,
            [
                ["ABCD01000003", "ABCD01000004"],
                ["ABCD01000005", "ABCD01000006"],
            ],
        )
        output = str(record)
        self.assertIn("WGS         ABCD01000001-ABCD01000002\n", output)
        self.assertIn("WGS_SCAFLD  ABCD01000003-ABCD01000004\n", output)
        self.assertIn("WGS_SCAFLD  ABCD01000005-ABCD01000006\n", output)

    def test_wgs_string_serialization(self):
        """Test serializing WGS ranges assigned as strings rather than lists."""
        record = Record.Record()
        self.assertEqual(record.wgs, [])
        self.assertEqual(record.wgs_scafld, [])

        record.wgs = "ABCD01000001-ABCD01000002"
        record.wgs_scafld = ["ABCD01000003-ABCD01000004"]

        output = str(record)
        self.assertIn("WGS         ABCD01000001-ABCD01000002\n", output)
        self.assertIn("WGS_SCAFLD  ABCD01000003-ABCD01000004\n", output)

    def test_record_parser_tsa(self):
        path = support.DATA / "GenBank" / "tsa_acropora.gb"
        with open(path) as handle:
            records = GenBank.Iterator(handle, self.rec_parser)
            record = next(records)
        length = 0
        locus = "GHGH01000000"
        definition = "TSA: Acropora millepora, transcriptome shotgun assembly"
        accession = ["GHGH00000000"]
        tsa = ["GHGH01000001", "GHGH01126539"]
        titles = (
            "Acropora millepora genome sequencing and assembly",
            "Direct Submission",
        )
        features = [
            (
                "source",
                "1..126539",
                (
                    ("/organism=", '"Acropora millepora"'),
                    ("/mol_type=", '"transcribed RNA"'),
                    ("/db_xref=", '"taxon:45264"'),
                    ("/tissue_type=", '"late planula"'),
                    ("/country=", '"Australia: Queensland"'),
                    ("/collection_date=", '"2011"'),
                ),
            )
        ]
        self.perform_record_parser_test(
            record, length, locus, definition, accession, titles, features, tsa=tsa
        )

    def test_record_parser_tls(self):
        path = support.DATA / "GenBank" / "tls_KDHP01000000.gb"
        with open(path) as handle:
            records = GenBank.Iterator(handle, self.rec_parser)
            record = next(records)
        length = 0
        locus = "KBUV01000000"
        definition = "TLS: soil metagenome 16S ribosomal RNA, targeted locus study"
        accession = ["KBUV00000000"]
        tls = ["KBUV01000001", "KBUV01003714"]
        titles = (
            "Spatio-temporal dynamics of soil bacterial communities in function of"
            " Amazon forest phenology",
            "Direct Submission",
        )
        features = [
            (
                "source",
                "1..3714",
                (
                    ("/organism=", '"soil metagenome"'),
                    ("/mol_type=", '"genomic DNA"'),
                    (
                        "/isolation_source=",
                        '"soil samples in a lowland tropical evergreen rain forest in'
                        ' Amazonia"',
                    ),
                    ("/db_xref=", '"taxon:410658"'),
                    ("/environmental_sample", ""),
                    ("/country=", '"Brazil: Manaus"'),
                    ("/lat_lon=", '"2.92 S 59.95 W"'),
                    ("/collection_date=", '"2013"'),
                    ("/note=", '"metagenomic"'),
                ),
            )
        ]
        self.perform_record_parser_test(
            record, length, locus, definition, accession, titles, features, tls=tls
        )


class TestFeatureParser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.feat_parser = GenBank.FeatureParser(debug_level=0)

    def test_feature_parser_fixtures(self):
        """Test GenBank.FeatureParser across all standard and edge-case fixtures."""
        for (
            filename,
            n_records,
            locus,
            seq_len,
            accession,
            n_refs,
            n_feats,
            feat_id,
            seq_prefix,
            mol_type,
            division,
            n_dbxrefs,
            _rec_warns,
            feat_warns,
        ) in _GENBANK_FIXTURES:
            with self.subTest(filename=filename):
                path = support.DATA / "GenBank" / filename
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    records = _iter_genbank_records(path, self.feat_parser)
                self.assertEqual(len(caught), feat_warns)
                for w in caught:
                    self.assertIs(w.category, BiopythonParserWarning)
                self.assertEqual(len(records), n_records)
                first = records[0]
                self.assertEqual(first.id, feat_id)
                self.assertEqual(first.name, locus)
                self.assertEqual(first.annotations["accessions"], accession)
                self.assertEqual(first.annotations["molecule_type"], mol_type)
                self.assertEqual(first.annotations["data_file_division"], division)
                self.assertEqual(len(first.annotations.get("references", [])), n_refs)
                self.assertEqual(len(first.features), n_feats)
                self.assertEqual(len(first.dbxrefs), n_dbxrefs)
                if seq_prefix is not None:
                    self.assertEqual(len(first.seq), seq_len)
                    self.assertTrue(str(first.seq).startswith(seq_prefix))
                for record, expected in zip(
                    records, _origin_sequences(path), strict=True
                ):
                    with self.subTest(record=record.id):
                        if expected is None:
                            with self.assertRaises(UndefinedSequenceError):
                                str(record.seq)
                        else:
                            self.assertEqual(str(record.seq), expected)

    def test_feature_parser_fixture_details(self):
        """Check qualifiers and annotations that distinguish special-case fixtures."""
        cases = {
            "one_of.gb": ("segment", "1 of 6"),
            "origin_line.gb": ("topology", "circular"),
            "extra_keywords.gb": ("keywords", [""]),
            "dbsource_wrap.gb": (
                "db_source",
                "swissprot: locus SCX3_BUTOC, accession P01485; class: standard."
                " created: Jul 21, 1986. sequence updated: Jul 21, 1986. annotation"
                " updated: Oct 16, 2001. xrefs: gi: gi: 69530 xrefs (non-sequence"
                " databases): HSSP P01484, InterPro IPR003614, InterPro IPR002061,"
                " InterPro IPR001219, Pfam PF00537, PRINTS PR00284, ProDom PD000908,"
                " SMART SM00505",
            ),
        }
        for filename, (key, expected) in cases.items():
            with self.subTest(filename=filename):
                path = support.DATA / "GenBank" / filename
                (record,) = _iter_genbank_records(path, self.feat_parser)
                self.assertEqual(record.annotations[key], expected)

        path = support.DATA / "GenBank" / "empty_feature_qualifier.gb"
        (record,) = _iter_genbank_records(path, self.feat_parser)
        self.assertEqual(
            record.features[0].qualifiers["note"],
            ["This is a correct note, the following one isn't"],
        )

        path = support.DATA / "GenBank" / "NT_019265.gb"
        (record,) = _iter_genbank_records(path, self.feat_parser)
        contig = path.read_text().split("\nCONTIG", 1)[1].split("\n//", 1)[0]
        self.assertEqual(record.annotations["contig"], "".join(contig.split()))
        self.assertEqual(len(record.seq), 1250660)

    def test_feature_parser_noref_details(self):
        """Verify detailed SeqRecord annotations and feature formatting on noref.gb."""
        record = _iter_genbank_records(
            support.DATA / "GenBank" / "noref.gb", self.feat_parser
        )[0]
        self.assertEqual(record.id, "NM_006141.1")
        self.assertEqual(record.annotations["date"], "01-NOV-2000")
        self.assertEqual(record.annotations["gi"], "5453633")
        self.assertEqual(record.annotations["organism"], "Homo sapiens")
        self.assertEqual(record.annotations["sequence_version"], 1)
        self.assertEqual(record.features[0].type, "source")
        self.assertEqual(record.features[0].location.strand, 1)
        self.assertEqual(
            str(record.features[0]),
            """\
type: source
location: [0:1622](+)
qualifiers:
    Key: db_xref, Value: ['taxon:9606']
    Key: map, Value: ['16']
    Key: organism, Value: ['Homo sapiens']
""",
        )
        gene = record.features[1]
        self.assertEqual(
            (gene.type, gene.location), ("gene", FeatureLocation(0, 1622, 1))
        )
        self.assertEqual(
            list(gene.qualifiers.items()),
            [
                ("gene", ["DNCLI2"]),
                ("note", ["LIC2"]),
                ("db_xref", ["LocusID:1783"]),
            ],
        )
        self.assertEqual(record.features[2].type, "CDS")
        self.assertEqual(record.features[2].qualifiers["protein_id"], ["NP_006132.1"])

    def test_feature_parser_date_warning(self):
        path = support.DATA / "GenBank" / "noref_date_warning.gb"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            record = _iter_genbank_records(path, self.feat_parser)[0]
        self.assertEqual(len(caught), 2)
        self.assertEqual(caught[0].category, BiopythonParserWarning)
        self.assertEqual(caught[1].category, BiopythonParserWarning)
        self.assertEqual(
            str(caught[0].message),
            "LOCUS line does not contain - at position 65 in date:\n"
            "LOCUS       NM_006141    1622 bp    mRNA            PRI       yyyy/mon/dd\n",
        )
        self.assertEqual(
            str(caught[1].message),
            "LOCUS line does not contain - at position 69 in date:\n"
            "LOCUS       NM_006141    1622 bp    mRNA            PRI       yyyy/mon/dd\n",
        )
        self.assertEqual(record.id, "NM_006141.1")
        self.assertNotIn("date", record.annotations)

    def test_features_spanning_origin(self):
        """Test that features that span the origin on circular DNA are included correctly for different ways of specifying the topology."""
        # This first one should fail (location of the feature should be set to none), because
        # the file says the sequence is linear, but there is a feature that spans the origin.
        file_fails = (
            support.DATA / "GenBank" / "addgene-plasmid-11664-sequence-180430.gbk"
        )

        # The right warning is raised
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            record = SeqIO.read(file_fails, "gb")
            self.assertEqual(len(caught), 1)
            self.assertEqual(caught[0].category, BiopythonParserWarning)
            self.assertEqual(
                str(caught[0].message),
                "it appears that '8569..276' is a feature that spans the origin, but the sequence topology is undefined; setting feature location to None.",
            )

        # The last feature location is None
        self.assertIsNone(record.features[-1].location)

        # This one is circular and should include the features that span the origin
        file_succeeds = (
            support.DATA / "GenBank" / "addgene-plasmid-39296-sequence-49545.gbk"
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            record = SeqIO.read(file_succeeds, "gb")
            # This gives the same error for features that span the origin
            self.assertEqual(len(caught), 2)
            for c in caught:
                self.assertEqual(c.category, BiopythonParserWarning)
                self.assertTrue("unintended behavior" in str(c.message))

        # The last two features should not be none
        self.assertIsNotNone(record.features[-1].location)
        self.assertIsNotNone(record.features[-2].location)


class GenBankTests(unittest.TestCase):
    """GenBank tests."""

    def test_invalid_product_line_raises_value_error(self):
        """Parsing invalid product line."""
        path = support.DATA / "GenBank" / "invalid_product.gb"
        self.assertRaises(ValueError, SeqIO.read, path, "genbank")

    def test_genbank_read(self):
        """GenBank.read(...) simple test."""
        path = support.DATA / "GenBank" / "NC_000932.gb"
        with open(path) as handle:
            record = GenBank.read(handle)
        self.assertEqual(["NC_000932"], record.accession)

    def test_genbank_read_multirecord(self):
        """GenBank.read(...) error on multiple record input."""
        path = support.DATA / "GenBank" / "cor6_6.gb"
        with open(path) as handle:
            self.assertRaises(ValueError, GenBank.read, handle)

    def test_genbank_read_invalid(self):
        """GenBank.read(...) error on invalid file (e.g. FASTA file)."""
        path = support.DATA / "GenBank" / "NC_000932.faa"
        with open(path) as handle:
            self.assertRaises(ValueError, GenBank.read, handle)

    def test_genbank_read_no_origin_no_end(self):
        """GenBank.read(...) error on malformed file."""
        path = support.DATA / "GenBank" / "no_origin_no_end.gb"
        with open(path) as handle:
            self.assertRaises(ValueError, GenBank.read, handle)

    def test_truncated_sequence_data_raises(self):
        """Truncated sequence data raises ValueError, not just a warning."""
        path = support.DATA / "GenBank" / "noref.gb"
        with open(path) as handle:
            lines = handle.read().splitlines(keepends=True)
        # Cut the record part way through the ORIGIN sequence block
        # (ten sequence lines of sixty bases), simulating a truncated
        # download: no // line, and 600 of the declared 1622 bases.
        truncated = "".join(lines[:53])
        with warnings.catch_warnings():
            # The scanner still warns about the premature end of file
            # before the consumer raises.
            warnings.simplefilter("ignore", BiopythonParserWarning)
            with self.assertRaises(ValueError) as cm:
                SeqIO.read(StringIO(truncated), "genbank")
        self.assertIn("Expected sequence length 1622, found 600", str(cm.exception))
        self.assertIn("NM_006141.1", str(cm.exception))

    def test_locus_length_mismatch_raises(self):
        """LOCUS length disagreeing with the sequence raises ValueError."""
        path = support.DATA / "GenBank" / "noref.gb"
        with open(path) as handle:
            data = handle.read()
        data = data.replace(" 1622 bp ", " 1620 bp ", 1)
        with self.assertRaises(ValueError) as cm:
            SeqIO.read(StringIO(data), "genbank")
        self.assertIn("Expected sequence length 1620, found 1622", str(cm.exception))

    def read_noref_modified(self, old, new):
        """Read GenBank/noref.gb with one piece of text replaced."""
        with open(support.DATA / "GenBank" / "noref.gb") as handle:
            data = handle.read()
        self.assertIn(old, data)
        return StringIO(data.replace(old, new, 1))

    def test_location_with_trailing_text_warns(self):
        """A location with trailing text warns and becomes None, not assert."""
        handle = self.read_noref_modified(
            "     source          1..1622\n", "     source          1..1622abc\n"
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            record = SeqIO.read(handle, "genbank")
        self.assertEqual(
            [str(w.message) for w in caught],
            [
                "Could not parse feature location '1..1622abc'; "
                "setting feature location to None."
            ],
        )
        self.assertIs(caught[0].category, BiopythonParserWarning)
        self.assertEqual(record.features[0].type, "source")
        self.assertIsNone(record.features[0].location)

    def test_contig_after_sequence_raises(self):
        """A CONTIG line after the sequence raises ValueError, not assert."""
        handle = self.read_noref_modified(
            "     1621 aa\n//", "     1621 aa\nCONTIG      join(AF035812.1:1..1622)\n//"
        )
        with self.assertRaisesRegex(ValueError, "Expected '//' at the end"):
            SeqIO.read(handle, "genbank")

    def test_contig_many_lines(self):
        """GenBank CONTIG and EMBL CO lines over many lines parse quickly."""
        # Each continuation line used to be added to the contig string. On
        # PyPy that copies the string every time: 40,000 lines took about
        # five seconds, four times as long for each doubling, so 200,000
        # lines took minutes and the timeout fails the test. CPython was
        # already fast, so there this only checks the joined value.
        code = """\
import sys
from Bio.GenBank.Scanner import EmblScanner, GenBankScanner
class Consumer:
    def contig_location(self, content):
        self.contig = content
piece = "gap(100),complement(AB000001.1:1..1000),"
n = 200_000
expected = "join(" + piece * (n + 1) + "gap(1))"
for scanner, first, prefix in (
    (GenBankScanner(), "CONTIG      join(", " " * 12),
    (EmblScanner(), "CO   join(", "CO   "),
):
    lines = [first + piece, *[prefix + piece] * n, prefix + "gap(1))"]
    consumer = Consumer()
    scanner._feed_misc_lines(consumer, lines)
    if consumer.contig != expected:
        sys.exit("wrong contig: %r..." % consumer.contig[:60])
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            timeout=60,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_qualifier_continuation_before_qualifier_raises(self):
        """A feature line that is not a /qualifier raises ValueError."""
        handle = self.read_noref_modified(
            "     source          1..1622\n",
            "     source          1..1622\n                     stray text\n",
        )
        with self.assertRaisesRegex(ValueError, "Expected a qualifier starting"):
            SeqIO.read(handle, "genbank")

    def test_reference_bases_without_parentheses_raises(self):
        """REFERENCE bases not in parentheses raise ValueError."""
        handle = self.read_noref_modified(
            "COMMENT ",
            "REFERENCE   1  bases 1 to 1622\n"
            "  AUTHORS   Nobody,A.\n"
            "  TITLE     Direct Submission\n"
            "  JOURNAL   Unpublished\n"
            "COMMENT ",
        )
        with self.assertRaisesRegex(ValueError, "reference bases in parentheses"):
            SeqIO.read(handle, "genbank")

    def test_cds_with_two_translations_raises(self):
        """A CDS with two /translation qualifiers raises ValueError."""
        handle = self.read_noref_modified(
            '                     /protein_id="NP_006132.1"\n',
            '                     /protein_id="NP_006132.1"\n'
            '                     /translation="MA"\n',
        )
        scanner = GenBank.Scanner.GenBankScanner()
        with self.assertRaisesRegex(ValueError, "Multiple translations"):
            list(scanner.parse_cds_features(handle))

    def test_missing_end_marker_complete_record_parses(self):
        """A complete record missing the // terminator parses with a warning."""
        # Deliberate behaviour since 2013: files whose sequence data is
        # complete but which lack the final // line are recoverable and
        # only warrant a warning (see Tests/GenBank/no_end_marker.gb).
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", BiopythonParserWarning)
            record = SeqIO.read(
                support.DATA / "GenBank" / "no_end_marker.gb", "genbank"
            )
        self.assertIn(
            "Premature end of file in sequence data",
            [str(w.message) for w in caught],
        )
        self.assertEqual(len(record), 6497)

    # Evil hack with 000 to manipulate sort order to ensure this is tested
    # first (otherwise something silences the warning)
    def test_000_genbank_bad_loc_wrap_warning(self):
        """Feature line wrapping warning."""
        path = support.DATA / "GenBank" / "bad_loc_wrap.gb"
        with warnings.catch_warnings():
            warnings.simplefilter("error", BiopythonParserWarning)
            with open(path) as handle:
                with self.assertRaises(BiopythonParserWarning) as cm:
                    GenBank.read(handle)
                self.assertEqual(
                    "Non-standard feature line wrapping (didn't break on comma)?",
                    str(cm.exception),
                )

    # Similar hack as we also want to catch that warning here
    def test_001_negative_location_warning(self):
        """Un-parsable feature location warning."""
        path = support.DATA / "GenBank" / "negative_location.gb"
        with warnings.catch_warnings():
            warnings.simplefilter("error", BiopythonParserWarning)
            with self.assertRaises(BiopythonParserWarning) as cm:
                record = SeqIO.read(path, "genbank")
            self.assertEqual(
                "negative starting position in feature location '-2..492'; setting feature location to None.",
                str(cm.exception),
            )

    def test_001_genbank_bad_origin_wrapping_location(self):
        """Bad origin wrapping."""
        path = support.DATA / "GenBank" / "bad_origin_wrap_linear.gb"
        with warnings.catch_warnings():
            warnings.simplefilter("error", BiopythonParserWarning)
            with self.assertRaises(BiopythonParserWarning) as cm:
                record = SeqIO.read(path, "genbank")
            self.assertEqual(
                "it appears that '6801..100' is a feature that spans the origin, but the sequence topology is undefined; setting feature location to None.",
                str(cm.exception),
            )

    def test_001_implicit_orign_wrap_fix(self):
        """Attempt to fix implied origin wrapping."""
        path = support.DATA / "GenBank" / "bad_origin_wrap.gb"
        with warnings.catch_warnings():
            warnings.simplefilter("error", BiopythonParserWarning)
            with self.assertRaises(BiopythonParserWarning) as cm:
                record = SeqIO.read(path, "genbank")
            self.assertEqual(
                str(cm.exception),
                "Attempting to fix invalid location '6801..100' "
                "as it looks like incorrect origin wrapping. "
                "Please fix input file, this could have "
                "unintended behavior.",
            )

    def test_compound_complex_origin_wrap(self):
        """Test the attempts to fix compound complex origin wrapping."""
        from Bio.SeqFeature import CompoundLocation

        path = support.DATA / "GenBank" / "bad_origin_wrap.gb"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonParserWarning)
            record = SeqIO.read(path, "genbank")

            self.assertIsInstance(record.features[3].location, CompoundLocation)
            self.assertEqual(
                str(record.features[3].location),
                "join{[<5399:5600](+), [5699:6100](+), [6800:7000](+), [0:100](+)}",
            )

            self.assertIsInstance(record.features[4].location, CompoundLocation)
            self.assertEqual(
                str(record.features[4].location),
                "join{[5399:5600](+), [5699:6100](+), [<6800:7000](+), [0:100](+)}",
            )

            self.assertIsInstance(record.features[5].location, CompoundLocation)
            self.assertEqual(
                str(record.features[5].location),
                "join{[5399:5600](+), [5699:6100](+), [0:100](-), [<6800:7000](-)}",
            )

    def test_implicit_origin_wrap_extract_and_translate(self):
        """Test that features wrapped around origin give expected data."""
        path = support.DATA / "GenBank" / "bad_origin_wrap_CDS.gb"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonParserWarning)
            with open(path) as handle:
                seq_record = SeqIO.read(handle, "genbank")
        seq_features = seq_record.features
        self.assertEqual(
            seq_features[1].extract(seq_record).seq.lower(),
            "atgccctataaaacccagggctgccttggaaaaggcgcaaccccaaccccctcgagccgcggcatataa",
        )
        self.assertEqual(
            seq_features[2].extract(seq_record).seq.lower(),
            "atgccgcggctcgagggggttggggttgcgccttttccaaggcagccctgggttttatag",
        )
        self.assertEqual(
            seq_features[1].extract(seq_record).seq.translate(),
            "MPYKTQGCLGKGATPTPSSRGI*",
        )
        self.assertEqual(
            seq_features[2].extract(seq_record).seq.translate(), "MPRLEGVGVAPFPRQPWVL*"
        )

    def test_fuzzy_origin_wrap(self):
        """Test features that wrap an origin, and have fuzzy location."""
        path = support.DATA / "GenBank" / "bad_origin_wrap_fuzzy.gb"
        with warnings.catch_warnings():
            warnings.simplefilter("error", BiopythonParserWarning)
            with self.assertRaises(BiopythonParserWarning) as cm:
                record = SeqIO.read(path, "genbank")
            self.assertEqual(
                str(cm.exception),
                "Attempting to fix invalid location '<2644..159' "
                "as it looks like incorrect origin wrapping. "
                "Please fix input file, this could have "
                "unintended behavior.",
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", BiopythonParserWarning)
                with open(path) as handle:
                    seq_record = SeqIO.read(handle, "genbank")
                    self.assertEqual(
                        str(seq_record.features[3].location),
                        "join{[<2643:2686](+), [0:159](+)}",
                    )

    def test_genbank_bad_loc_wrap_parsing(self):
        """Bad location wrapping."""
        path = support.DATA / "GenBank" / "bad_loc_wrap.gb"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonParserWarning)
            with open(path) as handle:
                record = GenBank.read(handle)
        self.assertEqual(1, len(record.features))
        loc = record.features[0].location
        self.assertEqual(
            loc,
            "join(3462..3615,3698..3978,4077..4307,4408..4797,4876..5028,5141..5332)",
        )

    def test_bad_loc_wrap_many_lines(self):
        """A location wrapped over many lines parses quickly."""
        # The parser used to recount the parentheses in the whole location
        # for each added line. That took 2.4 seconds for 20,000 lines, four
        # times as long for each doubling, so 300,000 lines took about nine
        # minutes. The new code takes well under a second.
        code = """\
import sys, warnings
from Bio.GenBank.Scanner import GenBankScanner
lines = ["join(1..10"] + [",%d..%d" % (i, i + 5) for i in range(20, 3_000_020, 10)]
lines.append(")")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    key, location, qualifiers = GenBankScanner().parse_feature("CDS", lines)
if location != "".join(lines):
    sys.exit("wrong location: %r..." % location[:60])
# The same location wrapped after its commas, the usual layout
lines = ["join(1..10,"] + ["%d..%d," % (i, i + 5) for i in range(20, 3_000_010, 10)]
lines.append("3000010..3000015)")
key, location, qualifiers = GenBankScanner().parse_feature("CDS", lines)
if location != "".join(lines):
    sys.exit("wrong trailing-comma location: %r..." % location[:60])
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            timeout=60,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unquoted_qualifier_many_lines(self):
        """An unquoted qualifier value over many lines parses quickly."""
        # Each continuation line used to be added to the value string,
        # copying it every time. 32,000 lines took about five seconds, four
        # times as long for each doubling, so 200,000 lines took minutes.
        code = """\
import sys
from Bio.GenBank.Scanner import GenBankScanner
cont = ["x" * 58] * 200_000
lines = ["1..10", "/note=abc", *cont, "/pseudo", "/gene=a", "b"]
key, location, qualifiers = GenBankScanner().parse_feature("misc_feature", lines)
expected = [("note", "\\n".join(["abc", *cont])), ("pseudo", None), ("gene", "a\\nb")]
if qualifiers != expected:
    sys.exit("wrong qualifiers: %r..." % str(qualifiers)[:60])
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            timeout=60,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_negative_location(self):
        """Negative feature locations."""
        path = support.DATA / "GenBank" / "negative_location.gb"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonParserWarning)
            record = SeqIO.read(path, "genbank")
            self.assertIsNone(record.features[-1].location)

    def test_dot_lineage(self):
        """Missing taxonomy lineage."""
        path = support.DATA / "GenBank" / "bad_loc_wrap.gb"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonParserWarning)
            record = SeqIO.read(path, "genbank")
        self.assertEqual(record.annotations["organism"], ".")
        self.assertEqual(record.annotations["taxonomy"], [])

    def test_tsa(self):
        """Test TSA annotation parsing."""
        path = support.DATA / "GenBank" / "tsa_acropora.gb"
        record = SeqIO.read(path, "genbank")
        self.assertIn("tsa", record.annotations)
        self.assertEqual(record.annotations["tsa"], ["GHGH01000001", "GHGH01126539"])

    def test_dblink(self):
        """Parse GenBank record with old DBLINK project entry."""
        path = support.DATA / "GenBank" / "NC_005816.gb"
        record = SeqIO.read(path, "gb")
        self.assertEqual(record.dbxrefs, ["Project:58037"])
        gb = record.format("gb")
        self.assertIn("\nDBLINK      Project: 58037\n", gb)
        embl = record.format("embl")
        self.assertIn("XX\nPR   Project:58037;\nXX\n", embl)

    def test_dblink_two(self):
        """Parse GenBank record with old and new DBLINK project entries."""
        path = support.DATA / "GenBank" / "NP_416719.gbwithparts"
        record = SeqIO.read(path, "gb")
        self.assertEqual(record.dbxrefs, ["Project:57779", "BioProject:PRJNA57779"])
        gb = record.format("gb")
        self.assertIn(
            """
DBLINK      Project: 57779
            BioProject: PRJNA57779
KEYWORDS    """,
            gb,
        )
        embl = record.format("embl")
        self.assertIn("XX\nPR   Project:PRJNA57779;\nXX\n", embl)

    def test_dblink_multiline(self):
        """Parse GenBank record with multiline DBLINK entries."""
        path = support.DATA / "GenBank" / "EZ116220.gb"
        # Silence too long warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonWarning)
            record = SeqIO.read(path, "gb")
            gb = record.format("gb")
            embl = record.format("embl")
        self.assertEqual(
            record.dbxrefs,
            [
                "BioProject:PRJNA39555",
                "Sequence Read Archive:SRX001885, SRX001121, SRX001531, SRX001530, SRX001529",
            ],
        )
        self.assertTrue(
            """
DBLINK      BioProject: PRJNA39555
            Sequence Read Archive: SRX001885, SRX001121, SRX001531, SRX001530, SRX001529
KEYWORDS    """
            in gb,
            gb,
        )
        self.assertIn("XX\nPR   Project:PRJNA39555;\nXX\n", embl)

    def test_dbline_gb_embl(self):
        """Parse GenBank/EMBL paired records with PR project entry: GenBank."""
        record = SeqIO.read(support.DATA / "GenBank" / "DS830848.gb", "gb")
        self.assertIn("BioProject:PRJNA16232", record.dbxrefs)
        gb = record.format("gb")
        self.assertIn(
            """
DBLINK      BioProject: PRJNA16232
            BioSample: SAMN03004382
KEYWORDS    """,
            gb,
        )
        # Also check EMBL output
        embl = record.format("embl")
        self.assertIn("XX\nPR   Project:PRJNA16232;\nXX\n", embl)

    def test_dbline_embl_gb(self):
        """Parse GenBank/EMBL paired records with PR project entry: EMBL."""
        record = SeqIO.read(support.DATA / "EMBL" / "DS830848.embl", "embl")
        # TODO: Should we map this to BioProject:PRJNA16232
        self.assertIn("Project:PRJNA16232", record.dbxrefs)
        gb = record.format("gb")
        self.assertIn(
            """
DBLINK      Project: PRJNA16232
            MD5: 387e72e4f7ae804780d06f875ab3bc41
            ENA: ABJB010000000
            ENA: ABJB000000000
            BioSample: SAMN03004382
KEYWORDS    """,
            gb,
        )
        embl = record.format("embl")
        self.assertIn("XX\nPR   Project:PRJNA16232;\nXX\n", embl)

    def test_structured_comment_parsing(self):
        """Structured comment parsing."""
        # GISAID_EpiFlu(TM)Data, HM138502.gbk has both
        # 'comment' and 'structured_comment'
        path = support.DATA / "GenBank" / "HM138502.gbk"
        record = SeqIO.read(path, "genbank")
        self.assertEqual(
            record.annotations["comment"],
            "Swine influenza A (H1N1) virus isolated during human swine flu\noutbreak"
            " of 2009.",
        )
        self.assertEqual(
            record.annotations["structured_comment"]["GISAID_EpiFlu(TM)Data"][
                "Lineage"
            ],
            "swl",
        )
        self.assertEqual(
            len(record.annotations["structured_comment"]["GISAID_EpiFlu(TM)Data"]), 3
        )
        path = support.DATA / "GenBank" / "HM138502_output.gbk"
        with open(path) as ifile:
            self.assertEqual(record.format("gb"), ifile.read())
        # FluData structured comment
        path = support.DATA / "GenBank" / "EU851978.gbk"
        record = SeqIO.read(path, "genbank")
        self.assertEqual(
            record.annotations["structured_comment"]["FluData"]["LabID"], "2008704957"
        )
        self.assertEqual(len(record.annotations["structured_comment"]["FluData"]), 6)
        path = support.DATA / "GenBank" / "EU851978_output.gbk"
        with open(path) as ifile:
            self.assertEqual(record.format("gb"), ifile.read())
        # Assembly-Data structured comment
        path = support.DATA / "GenBank" / "KF527485.gbk"
        record = SeqIO.read(path, "genbank")
        self.assertEqual(
            record.annotations["structured_comment"]["Assembly-Data"][
                "Assembly Method"
            ],
            "Lasergene v. 10",
        )
        self.assertEqual(
            len(record.annotations["structured_comment"]["Assembly-Data"]), 2
        )
        path = support.DATA / "GenBank" / "KF527485_output.gbk"
        with open(path) as ifile:
            self.assertEqual(record.format("gb"), ifile.read())
        # No structured comment in NC_000932.gb, just a regular comment
        path = support.DATA / "GenBank" / "NC_000932.gb"
        record = SeqIO.read(path, "genbank")
        self.assertNotIn("structured_comment", record.annotations)
        self.assertEqual(
            record.annotations["comment"],
            "REVIEWED REFSEQ: This record has been curated by NCBI staff. The\n"
            "reference sequence was derived from AP000423.\n"
            "COMPLETENESS: full length.",
        )

    @staticmethod
    def comment_lines(text):
        """Return the non-blank COMMENT lines of a GenBank record, stripped."""
        block = text.split("\nCOMMENT     ", 1)[1].split("\nFEATURES ", 1)[0]
        return [line.strip() for line in block.split("\n") if line.strip()]

    def test_structured_comment_written_after_free_text(self):
        """Write the free-text comment before the structured comment."""
        # In tsa_acropora.gb, as in NCBI records generally, the COMMENT
        # opens with free text and ends with an ##Assembly-Data-START##
        # table. The writer used to put the table first (upstream issue
        # #2477). Blank lines are compared away, as the parser drops them.
        path = support.DATA / "GenBank" / "tsa_acropora.gb"
        with open(path) as handle:
            original = handle.read()
        record = SeqIO.read(path, "genbank")
        written = self.comment_lines(record.format("gb"))
        self.assertEqual(
            written[0],
            "The Acropora millepora transcriptome shotgun assembly (TSA) project",
        )
        self.assertEqual(written, self.comment_lines(original))

    def test_trailing_free_text_written_before_structured_comment(self):
        """Free text after the structured comment is written before it."""
        # Many RefSeq records, such as NM_000518.5, end the COMMENT with a
        # line of free text after the tables, e.g. "COMPLETENESS: full
        # length.". The parser does not record where the free text was,
        # so all of it is written first and this line moves up, ahead of
        # the tables. This test pins that trade-off; nothing is lost.
        table = [
            "##RefSeq-Attributes-START##",
            "MANE Ensembl match     :: ENST00000335295.4/ ENSP00000333994.3",
            "RefSeq Select criteria :: based on single protein-coding transcript",
            "##RefSeq-Attributes-END##",
        ]
        # As in NM_000518.5: free text, a blank line, the table, then the
        # trailing line of free text.
        added = ["", *table, "COMPLETENESS: full length."]
        handle = self.read_noref_modified(
            "AF035812.1.\n",
            "AF035812.1.\n" + "".join(f"{'':12}{line}\n" for line in added),
        )
        original = self.comment_lines(handle.getvalue())
        self.assertEqual(original[2:], [*table, "COMPLETENESS: full length."])
        record = SeqIO.read(handle, "genbank")
        self.assertEqual(
            record.annotations["comment"].split("\n")[-1],
            "COMPLETENESS: full length.",
        )
        written = record.format("gb")
        self.assertEqual(
            self.comment_lines(written),
            [
                "PROVISIONAL REFSEQ: This record has not yet been subject to final",
                "NCBI review. The reference sequence was derived from AF035812.1.",
                "COMPLETENESS: full length.",
                *table,
            ],
        )
        again = SeqIO.read(StringIO(written), "genbank")
        for key in ("comment", "structured_comment"):
            self.assertEqual(again.annotations[key], record.annotations[key])

    def test_multiline_structured_comment_parsing(self):
        """Multiline structured comment parsing."""
        # GU949562.1, MIENS-Data, environment has value on multiple lines
        path = support.DATA / "GenBank" / "GU949562.1.gb"
        record = SeqIO.read(path, "genbank")
        self.assertEqual(
            record.annotations["structured_comment"]["MIENS-Data"]["environment"],
            "Temperate shelf and sea biome [ENVO:00000895], "
            "coastal water body [ENVO:02000049], "
            "coastal water [ENVO:00002150]",
        )

    def test_malformed_structured_comment_parsing(self):
        """Test malformed structured comment gives warning.

        The comment will be ignored if it is not read by the parser AYW00820.1;
        Malformed key-value delimiter used. Should be " :: ", but the record uses ": "
        """
        path = support.DATA / "GenBank" / "invalid_structured_comment.gb"

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            record = SeqIO.read(path, "genbank")
            self.assertNotIn("structured_comment", record.annotations)
            self.assertIn(
                "Structured comment not parsed on malformed header line",
                str(caught[0].message),
            )

    def read_noref_with_comment_lines(self, lines):
        """Read GenBank/noref.gb with lines added at the end of its COMMENT."""
        end = "AF035812.1.\n"
        return self.read_noref_modified(
            end, end + "".join(f"{'':12}{line}\n" for line in lines)
        )

    def test_structured_comment_long_lines(self):
        """Parse long COMMENT lines in time linear in their length.

        Regular expressions looking for "-START##" (on the first COMMENT
        line, and on any later line holding it) and splitting a structured
        comment line at "::" took time quadratic in the line length. They
        still gave the right result in the end, so a record with a long line
        at each of the three places is parsed in a child process, and the
        timeout fails the test on the old expressions.
        """
        first = "PROVISIONAL REFSEQ: This record has not yet been subject to final"
        second = "NCBI review. The reference sequence was derived from AF035812.1."

        def cases(n):
            """Return the name, handle, comment and structured comment of each."""
            line = "x" * n + "-START## is not at the end."
            key = "x" + " " * n + "y"
            structured = [
                "##Assembly-Data-START##",
                key + ":: z",
                "##Assembly-Data-END##",
            ]
            return [
                (
                    "first COMMENT line",
                    self.read_noref_modified(first, "x" * n),
                    "x" * n + "\n" + second,
                    None,
                ),
                (
                    "-START## not at the end",
                    self.read_noref_with_comment_lines([line]),
                    f"{first}\n{second}\n{line}",
                    None,
                ),
                (
                    "key :: value",
                    self.read_noref_with_comment_lines(structured),
                    f"{first}\n{second}",
                    {"Assembly-Data": {key: "z"}},
                ),
            ]

        def lengths(comment, structured):
            """Return the length of the comment and of each structured key."""
            keys = [len(key) for fields in structured.values() for key in fields]
            return f"{len(comment)} {keys}\n"

        # The old expressions took 2.7, 3.1 and 1.2 seconds on 20,000
        # character lines at these three places, four times as long for each
        # doubling, so 300,000 characters take them 4 to 12 minutes each. The
        # new code takes milliseconds.
        code = """\
import sys
from Bio import SeqIO
for record in SeqIO.parse(sys.stdin, "genbank"):
    structured = record.annotations.get("structured_comment", {})
    keys = [len(key) for fields in structured.values() for key in fields]
    print(len(record.annotations["comment"]), keys)
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        long_cases = cases(300_000)
        result = subprocess.run(
            [sys.executable, "-c", code],
            input="".join(handle.getvalue() for _, handle, _, _ in long_cases),
            timeout=60,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(
            result.stdout,
            "".join(
                lengths(comment, structured or {})
                for _, _, comment, structured in long_cases
            ),
            result.stderr,
        )

        # Shorter lines at the same places give the same comments in full.
        for name, handle, comment, structured in cases(1000):
            with self.subTest(line=name):
                record = SeqIO.read(handle, "genbank")
                self.assertEqual(record.annotations["comment"], comment)
                self.assertEqual(
                    record.annotations.get("structured_comment"), structured
                )

    def test_structured_comment_line_without_key(self):
        """A structured comment line starting with "::" raises ValueError."""
        # This used to raise AttributeError, from calling .group() on the
        # None returned by the regular expression that split the line.
        handle = self.read_noref_with_comment_lines(
            ["##Assembly-Data-START##", ":: SPAdes v. 3.1", "##Assembly-Data-END##"]
        )
        with self.assertRaises(ValueError) as cm:
            SeqIO.read(handle, "genbank")
        self.assertIn("no key before '::'", str(cm.exception))
        self.assertIn(":: SPAdes v. 3.1", str(cm.exception))

    def test_structured_comment_value_many_lines(self):
        """A structured comment value over many lines parses quickly."""
        # Each continuation line used to be added to the value string,
        # copying it every time. 80,000 lines took 35 seconds, four times
        # as long for each doubling, so 200,000 lines took minutes and the
        # timeout fails the test. The new code takes about a second.
        n = 200_000
        handle = self.read_noref_with_comment_lines(
            [
                "##Assembly-Data-START##",
                "Assembly Method       :: v1",
                *["x" * 60] * n,
                "##Assembly-Data-END##",
            ]
        )
        code = f"""\
import sys
from Bio import SeqIO
record = SeqIO.read(sys.stdin, "genbank")
value = record.annotations["structured_comment"]["Assembly-Data"]["Assembly Method"]
if value != " ".join(["v1"] + ["x" * 60] * {n}):
    sys.exit("wrong value: %r..." % value[:70])
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            input=handle.getvalue(),
            timeout=60,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_structured_comment_reopened_block_warns(self):
        """A continuation line in a reopened block warns, not KeyError."""
        # Here "field" still names B's last field when A is reopened, and
        # A has no such field. This used to raise a bare KeyError.
        handle = self.read_noref_with_comment_lines(
            [
                "##A-START##",
                "f1 :: one",
                "##A-END##",
                "##B-START##",
                "f2 :: two",
                "##B-END##",
                "##A-START##",
                "more",
                "##A-END##",
            ]
        )
        with self.assertWarnsRegex(
            BiopythonParserWarning, "Structured comment not parsed"
        ):
            record = SeqIO.read(handle, "genbank")
        self.assertEqual(
            record.annotations["structured_comment"],
            {"A": {"f1": "one"}, "B": {"f2": "two"}},
        )

    def test_structured_comment_reopened_block_same_field_warns(self):
        """A reopened block does not add to a field from an earlier block."""
        # Here "field" names B's last field, f1, when A is reopened, and A
        # also has an f1. The orphan line used to be added to A's f1.
        handle = self.read_noref_with_comment_lines(
            [
                "##A-START##",
                "f1 :: one",
                "##A-END##",
                "##B-START##",
                "f1 :: two",
                "##B-END##",
                "##A-START##",
                "more",
                "##A-END##",
            ]
        )
        with self.assertWarnsRegex(
            BiopythonParserWarning, "Structured comment not parsed"
        ):
            record = SeqIO.read(handle, "genbank")
        self.assertEqual(
            record.annotations["structured_comment"],
            {"A": {"f1": "one"}, "B": {"f1": "two"}},
        )

    def test_unknown_description_genbank(self):
        """Read a DEFINITION line that is literally the SeqRecord default.

        Geneious writes "<unknown description>." when a sequence has no
        description (upstream issue #1663). The dot-less form must parse too.
        """
        template = """\
LOCUS       X                          4 bp    DNA     linear   UNK 01-JAN-1980
DEFINITION  %s
ACCESSION   X
VERSION     X
FEATURES             Location/Qualifiers
ORIGIN
        1 acgt
//
"""
        for line in ("<unknown description>.", "<unknown description>"):
            with self.subTest(definition=line):
                record = SeqIO.read(StringIO(template % line), "genbank")
                self.assertEqual(record.description, "<unknown description>")

    def test_unknown_description_embl(self):
        """Read a DE line that is literally the SeqRecord default.

        Unlike GenBank, EMBL keeps a trailing dot, so it is the dot-less
        form that matches the default (upstream issue #1663). IMGT uses
        the same scanner.
        """
        text = """\
ID   X; SV 1; linear; DNA; STD; UNC; 4 BP.
XX
AC   X;
XX
DE   <unknown description>
XX
FH   Key             Location/Qualifiers
FH
SQ   Sequence 4 BP; 1 A; 1 C; 1 G; 1 T; 0 other;
     acgt                                                                      4
//
"""
        for fmt in ("embl", "imgt"):
            with self.subTest(format=fmt):
                record = SeqIO.read(StringIO(text), fmt)
                self.assertEqual(record.description, "<unknown description>")

    def test_locus_line_topogoly(self):
        """Test if chromosome topology is conserved."""
        record = SeqIO.read(support.DATA / "GenBank" / "DS830848.gb", "genbank")
        self.assertEqual(record.annotations["topology"], "linear")
        out_handle = StringIO()
        SeqIO.write([record], out_handle, "genbank")
        first_line = out_handle.getvalue().split("\n")[0]
        self.assertIn("linear", first_line)
        with open(support.DATA / "GenBank" / "DS830848.gb") as fh:
            orig_first_line = fh.readline().strip()
        self.assertEqual(first_line, orig_first_line)

    def test_line_break_in_features(self):
        """Handling line breaks."""
        self.check_line_break_in_features("genbank")

    def test_line_break_in_features_embl(self):
        """Handling line breaks in the EMBL writer, which shares the defect."""
        self.check_line_break_in_features("embl")

    def check_line_break_in_features(self, fmt):
        """Write qualifiers containing line breaks and read them back."""
        # Qualifier values both as a bare string and as the usual list of
        # strings; both shapes reach _write_feature (upstream issue #3885).
        # A CRLF pair collapses to a single space, and a lone "\r" counts
        # as a line break too: read back in text mode, it is one.
        for qualifiers in (
            {"label": "line\nbreak"},
            {"label": ["line\nbreak"]},
            {"label": "line\r\nbreak"},
            {"label": ["line\rbreak"]},
        ):
            original = copy.deepcopy(qualifiers)
            record = SeqRecord(
                Seq("AAAA"),
                id="X",
                annotations={"molecule_type": "DNA"},
                features=[
                    SeqFeature(
                        FeatureLocation(1, 2),
                        type="misc_feature",
                        qualifiers=qualifiers,
                    )
                ],
            )
            out_handle = StringIO()
            with self.assertWarns(BiopythonWarning):
                SeqIO.write([record], out_handle, fmt)
            generated = out_handle.getvalue()
            generated_label = generated.split("/label=")[1].split("\n")[0]
            self.assertEqual(generated_label, '"line break"')
            # The writer's own parser must accept the output again
            back = SeqIO.read(StringIO(generated), fmt)
            self.assertEqual(back.features[0].qualifiers["label"], ["line break"])
            # Writing must not modify the caller's record
            self.assertEqual(record.features[0].qualifiers, original)

    def test_qualifier_order(self):
        """Check the qualifier order is preserved."""
        record = SeqIO.read(support.DATA / "GenBank" / "DS830848.gb", "gb")
        f = record.features[0]
        self.assertEqual(
            list(f.qualifiers),
            ["organism", "mol_type", "strain", "db_xref", "dev_stage"],
        )

    def test_qualifier_escaping_read(self):
        """Check qualifier escaping is preserved when parsing."""
        # Make sure parsing improperly escaped qualifiers raises a warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            record = SeqIO.read(
                support.DATA / "GenBank" / "qualifier_escaping_read.gb", "gb"
            )
            self.assertEqual(len(caught), 4)
            self.assertEqual(caught[0].category, BiopythonParserWarning)
            self.assertEqual(
                str(caught[0].message),
                'The NCBI states double-quote characters like " should be escaped'
                ' as "" (two double - quotes), but here it was not: '
                "%r" % 'One missing ""quotation mark" here',
            )
        # Check records parsed as expected
        f1 = record.features[0]
        f2 = record.features[1]
        f3 = record.features[2]
        f4 = record.features[3]
        f5 = record.features[4]
        self.assertEqual(f1.qualifiers["note"][0], '"This" is "already" "escaped"')
        self.assertEqual(f2.qualifiers["note"][0], 'One missing "quotation mark" here')
        self.assertEqual(f3.qualifiers["note"][0], 'End not properly "escaped"')
        self.assertEqual(f4.qualifiers["note"][0], '"Start" not properly escaped')
        self.assertEqual(f5.qualifiers["note"][0], 'Middle not "properly" escaped')

    def test_qualifier_escaping_write(self):
        """Check qualifier escaping is preserved when writing."""
        # Write some properly escaped qualifiers and test
        genbank_in = support.DATA / "GenBank" / "qualifier_escaping_write.gb"
        record = SeqIO.read(genbank_in, "gb")
        f1 = record.features[0]
        f2 = record.features[1]
        f1.qualifiers["note"][0] = '"Should" now "be" escaped in "file"'
        f2.qualifiers["note"][0] = '"Should also be escaped in file"'
        with tempfile.NamedTemporaryFile("w+") as genbank_out:
            SeqIO.write(record, genbank_out, "gb")
            genbank_out.seek(0)
            # Read newly escaped qualifiers and test
            record = SeqIO.read(genbank_out, "gb")
        f1 = record.features[0]
        f2 = record.features[1]
        self.assertEqual(
            f1.qualifiers["note"][0], '"Should" now "be" escaped in "file"'
        )
        self.assertEqual(f2.qualifiers["note"][0], '"Should also be escaped in file"')

    def test_long_names(self):
        """Various GenBank names which push the column based LOCUS line."""
        original = SeqIO.read(support.DATA / "GenBank" / "iro.gb", "gb")
        self.assertEqual(len(original), 1326)
        # Acceptability of LOCUS line with length > 80
        # invalidates some of these tests
        for name, seq_len, ok in [
            ("short", 1, True),
            ("max_length_of_16", 1000, True),
            ("overly_long_at_17", 1000, True),
            ("excessively_long_at_22", 99999, True),
            ("excessively_long_at_22", 100000, True),
            ("pushing_the_limits_at_24", 999, True),
            ("pushing_the_limits_at_24", 1000, True),
            ("old_max_name_length_was_26", 10, True),  # 2 digits
            ("old_max_name_length_was_26", 9, True),
        ]:  # 1 digit
            # Make the length match the desired target
            record = original[:]
            # TODO - Implement Seq * int
            record.seq = Seq("N" * seq_len)
            record.annotations["molecule_type"] = original.annotations["molecule_type"]
            # Set the identifier to the desired name
            record.id = record.name = name
            # Attempt to output the record...
            if not ok:
                # e.g. ValueError:
                # Locus identifier 'excessively_long_at_22' is too long
                self.assertRaises(ValueError, record.format, "gb")
                continue
            with warnings.catch_warnings():
                # e.g. BiopythonWarning: Stealing space from length
                # field to allow long name in LOCUS line
                warnings.simplefilter("ignore", BiopythonWarning)
                # output = record.format("gb")
                handle = StringIO()
                self.assertEqual(1, SeqIO.write(record, handle, "gb"))
            handle.seek(0)
            line = handle.readline()
            self.assertIn(f" {name} ", line)
            self.assertIn(" %i bp " % seq_len, line)
            # Splitting based on whitespace rather than position due to
            # updated GenBank specification
            name_and_length = line.split()[1:3]
            self.assertEqual(name_and_length, [name, str(seq_len)], line)
            handle.seek(0)
            with warnings.catch_warnings():
                # e.g. BiopythonParserWarning: GenBank LOCUS line
                # identifier over 16 characters
                warnings.simplefilter("ignore", BiopythonWarning)
                new = SeqIO.read(handle, "gb")
            self.assertEqual(name, new.name)
            self.assertEqual(seq_len, len(new))

    def test_genbank_date_default(self):
        """Check if default date is handled correctly."""
        sequence_object = Seq("ATGC")
        # check if default value is inserted correctly
        record = SeqRecord(
            sequence_object,
            id="123456789",
            name="UnitTest",
            description="Test case for date parsing",
            annotations={"molecule_type": "DNA"},
        )
        handle = StringIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonWarning)
            SeqIO.write(record, handle, "genbank")
            handle.seek(0)
            gb = SeqIO.read(handle, "gb")
        self.assertEqual(gb.annotations["date"], "01-JAN-1980")

    def test_genbank_date_correct(self):
        """Check if user provided date is inserted correctly."""
        sequence_object = Seq("ATGC")
        record = SeqRecord(
            sequence_object,
            id="123456789",
            name="UnitTest",
            description="Test case for date parsing",
            annotations={"molecule_type": "DNA"},
        )
        record.annotations["date"] = "24-DEC-2015"
        handle = StringIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonWarning)
            SeqIO.write(record, handle, "genbank")
            handle.seek(0)
            gb = SeqIO.read(handle, "gb")
        self.assertEqual(gb.annotations["date"], "24-DEC-2015")

    def test_genbank_date_list(self):
        """Check if date lists are handled correctly."""
        sequence_object = Seq("ATGC")
        record = SeqRecord(
            sequence_object,
            id="123456789",
            name="UnitTest",
            description="Test case for date parsing",
            annotations={"molecule_type": "DNA"},
        )
        record.annotations["date"] = ["24-DEC-2015"]
        handle = StringIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonWarning)
            SeqIO.write(record, handle, "genbank")
            handle.seek(0)
            gb = SeqIO.read(handle, "gb")
        self.assertEqual(gb.annotations["date"], "24-DEC-2015")
        record = SeqRecord(
            sequence_object,
            id="123456789",
            name="UnitTest",
            description="Test case for date parsing",
            annotations={"molecule_type": "DNA"},
        )
        record.annotations["date"] = ["24-DEC-2015", "25-JAN-2016"]
        handle = StringIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonWarning)
            SeqIO.write(record, handle, "genbank")
            handle.seek(0)
            gb = SeqIO.read(handle, "gb")
        self.assertEqual(gb.annotations["date"], "01-JAN-1980")

    def test_genbank_date_datetime(self):
        """Check if datetime objects are handled correctly."""
        sequence_object = Seq("ATGC")
        record = SeqRecord(
            sequence_object,
            id="123456789",
            name="UnitTest",
            description="Test case for date parsing",
            annotations={"molecule_type": "DNA"},
        )
        record.annotations["date"] = datetime(2000, 2, 2)
        handle = StringIO()
        SeqIO.write(record, handle, "genbank")
        handle.seek(0)
        gb = SeqIO.read(handle, "gb")
        self.assertEqual(gb.annotations["date"], "02-FEB-2000")

    def test_genbank_date_invalid(self):
        """Check if invalid dates are treated as default."""
        invalid_dates = ("invalid date", "29-2-1981", "35-1-2018", "1-1-80", "1-9-99")
        sequence_object = Seq("ATGC")
        for invalid_date in invalid_dates:
            record = SeqRecord(
                sequence_object,
                id="123456789",
                name="UnitTest",
                description="Test case for date parsing",
                annotations={"molecule_type": "DNA"},
            )
            record.annotations["date"] = invalid_date
            handle = StringIO()
            # Silence Invalid dates warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", BiopythonWarning)
                SeqIO.write(record, handle, "genbank")
            handle.seek(0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", BiopythonWarning)
                gb = SeqIO.read(handle, "genbank")
            self.assertEqual(gb.annotations["date"], "01-JAN-1980")

    def test_genbank_locus_strandedness_export_alignment(self):
        """Check the strand and molecule type columns of a written LOCUS line.

        Section 3.4.4.2 of the GenBank release notes
        (https://ftp.ncbi.nih.gov/genbank/gbrel.txt) puts the strandedness
        in columns 45-47 of the LOCUS line, as spaces (if not known),
        ``ss-``, ``ds-`` or ``ms-``, and the molecule type from column 48.
        """
        sequence_object = Seq("ATGC")
        # Columns 45-54: the strand, then the molecule type padded to 7.
        test_cases = [
            "   NA     ",
            "ss-NA     ",
            "ds-NA     ",
            "ms-NA     ",
            "   DNA    ",
            "ss-DNA    ",
            "ds-DNA    ",
            "ms-DNA    ",
            "   RNA    ",
            "ss-RNA    ",
            "ds-RNA    ",
            "ms-RNA    ",
            "   tRNA   ",
            "ss-tRNA   ",
            "ds-tRNA   ",
            "ms-tRNA   ",
            "   rRNA   ",
            "ss-rRNA   ",
            "ds-rRNA   ",
            "ms-rRNA   ",
            "   mRNA   ",
            "ss-mRNA   ",
            "ds-mRNA   ",
            "ms-mRNA   ",
            "   uRNA   ",
            "ss-uRNA   ",
            "ds-uRNA   ",
            "ms-uRNA   ",
            "   cRNA   ",
            "ss-cRNA   ",
            "ds-cRNA   ",
            "ms-cRNA   ",
            # Molecule types of five to seven letters must still fit
            "   snRNA  ",
            "ss-snRNA  ",
            "   ncRNA  ",
            "ds-ncRNA  ",
            "   snoRNA ",
            "ms-snoRNA ",
            "   circRNA",
            "ss-circRNA",
        ]

        for padded_mol_type in test_cases:
            molecule_type = padded_mol_type.strip()
            with self.subTest(molecule_type=molecule_type):
                record = SeqRecord(
                    sequence_object,
                    id="123456789",
                    name="StrandednessAlignmentTest",
                    description="Test for strandedness alignment in GenBankWriter locus line export",
                    annotations={"topology": "linear", "molecule_type": molecule_type},
                )
                handle = StringIO()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", BiopythonWarning)
                    SeqIO.write(record, handle, "genbank")
                handle.seek(0)
                line = handle.readline()
                self.assertEqual(
                    len(line), 80, f"LOCUS line length is {len(line)} instead of 80"
                )  # Check that the LOCUS line is exactly 80 characters long (79 plus the newline)
                self.assertEqual(line[44:54], padded_mol_type)
                self.assertEqual(line[54:64], " linear   ")
                # The parser joins the two columns back into molecule_type
                handle.seek(0)
                record = SeqIO.read(handle, "genbank")
                self.assertEqual(record.annotations["molecule_type"], molecule_type)

    def test_genbank_locus_strand_round_trip(self):
        """Write the LOCUS line of a record with a strand prefix unchanged."""
        # NC_001422 is an NCBI RefSeq record (ss-DNA), and the other file a
        # test plasmid (ds-DNA). Both put the strand in columns 45-47.
        for path in (
            support.DATA / "GFF" / "NC_001422.gbk",
            support.DATA / "GenBank" / "bad_origin_wrap_CDS.gb",
        ):
            with self.subTest(path=path.name):
                with open(path) as handle:
                    locus_line = handle.readline()
                with warnings.catch_warnings():
                    # bad_origin_wrap_CDS.gb warns about its feature locations
                    warnings.simplefilter("ignore", BiopythonParserWarning)
                    record = SeqIO.read(path, "genbank")
                handle = StringIO()
                SeqIO.write(record, handle, "genbank")
                handle.seek(0)
                self.assertEqual(handle.readline(), locus_line)

    def test_genbank_locus_long_header_molecule_type(self):
        """Write NA, or a strand prefix, in a LOCUS line with a long name."""
        # A locus name this long moves the fields from their usual columns,
        # so the writer checks the molecule type in the whitespace-split line.
        # After the length the fields keep their usual layout: the units, the
        # strand, then the molecule type padded to 7.
        name = "A" * 27
        for padded_mol_type in ("   NA     ", "ss-NA     ", "   DNA    ", "ss-DNA    "):
            molecule_type = padded_mol_type.strip()
            with self.subTest(molecule_type=molecule_type):
                record = SeqRecord(
                    Seq("ACGT"),
                    id=name,
                    name=name,
                    annotations={"topology": "linear", "molecule_type": molecule_type},
                )
                handle = StringIO()
                with self.assertWarnsRegex(BiopythonWarning, "long name"):
                    SeqIO.write(record, handle, "genbank")
                handle.seek(0)
                line = handle.readline()
                expected = f"LOCUS       {name} 4 bp {padded_mol_type} linear   "
                self.assertEqual(line[: len(expected)], expected)
                handle.seek(0)
                self.assertEqual(SeqIO.read(handle, "genbank").seq, "ACGT")

    def test_genbank_locus_strand_prefix_protein(self):
        """Write a protein with a strand prefix as a plain protein."""
        # A strand is for nucleic acids, and the parser never gives a prefix
        # with protein, but a prefix must not be left with the units "aa".
        for molecule_type in ("protein", "ss-protein", "ds-PROTEIN"):
            with self.subTest(molecule_type=molecule_type):
                record = SeqRecord(
                    Seq("MKV"),
                    id="P1",
                    name="P1",
                    annotations={"molecule_type": molecule_type},
                )
                handle = StringIO()
                SeqIO.write(record, handle, "genbank")
                handle.seek(0)
                # Columns 41-54: the units, then a blank strand and type
                self.assertEqual(handle.readline()[40:54], " aa" + " " * 11)
                handle.seek(0)
                record = SeqIO.read(handle, "genbank")
                self.assertEqual(record.annotations["molecule_type"], "protein")

    def test_longer_locus_line(self):
        """Check that we can read and write files with longer locus lines."""
        # Create example file from existing file
        path = support.DATA / "GenBank" / "DS830848.gb"
        with open(path) as inhandle:
            data = inhandle.readlines()
        data[0] = (
            "LOCUS       AZZZAA021234567891234 2147483647 bp    DNA     linear   PRI"
            " 15-OCT-2018\n"
        )

        # Create memory file from modified genbank file
        in_tmp = StringIO()
        in_tmp.writelines(data)
        in_tmp.seek(0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            in_tmp.seek(0)
            record = SeqIO.read(in_tmp, "genbank")

            # Create temporary output memory file
            out_tmp = StringIO()
            SeqIO.write(record, out_tmp, "genbank")

            # Check that the written file can be read back in
            out_tmp.seek(0)
            record_in = SeqIO.read(out_tmp, "genbank")
            self.assertEqual(record_in.id, "DS830848.1")
            self.assertEqual(record_in.name, "AZZZAA021234567891234")
            self.assertEqual(len(record_in.seq), 2147483647)

    if sys.maxsize > 2147483647:

        def test_extremely_long_sequence(self):
            """Tests if extremely long sequences can be read.

            This is only run if sys.maxsize > 2147483647.
            """
            # Create example file from existing file
            path = support.DATA / "GenBank" / "DS830848.gb"
            with open(path) as inhandle:
                data = inhandle.readlines()
            data[0] = (
                "LOCUS       AZZZAA02123456789 10000000000 bp    DNA     linear   PRI"
                " 15-OCT-2018\n"
            )

            # Create memory file from modified genbank file
            in_tmp = StringIO()
            in_tmp.writelines(data)
            in_tmp.seek(0)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                in_tmp.seek(0)
                record = SeqIO.read(in_tmp, "genbank")

                # Create temporary output memory file
                out_tmp = StringIO()
                SeqIO.write(record, out_tmp, "genbank")

                # Check that the written file can be read back in
                out_tmp.seek(0)
                record_in = SeqIO.read(out_tmp, "genbank")
                self.assertEqual(record_in.id, "DS830848.1")
                self.assertEqual(record_in.name, "AZZZAA02123456789")
                self.assertEqual(len(record_in.seq), 10000000000)

            def read_longer_than_maxsize():
                path = support.DATA / "GenBank" / "DS830848.gb"
                with open(path) as inhandle:
                    data2 = inhandle.readlines()
                data2[0] = (
                    "LOCUS       AZZZAA02123456789 "
                    + str(sys.maxsize + 1)
                    + " bp    DNA     linear   PRI 15-OCT-2018\n"
                )

                long_in_tmp = StringIO()
                long_in_tmp.writelines(data2)
                long_in_tmp.seek(0)
                record = SeqIO.read(long_in_tmp, "genbank")

            self.assertRaises(ValueError, read_longer_than_maxsize)


class LineOneTests(unittest.TestCase):
    """Check GenBank/EMBL topology / molecule_type parsing."""

    def test_topology_genbank(self):
        """Check GenBank LOCUS line parsing."""
        # This is a bit low level,
        # but can test parsing the LOCUS line only
        tests = [
            ("LOCUS       U00096", None, None, None, None),
            # This example is actually fungal,
            # accession U49845 from Saccharomyces cerevisiae:
            (
                "LOCUS       SCU49845     5028 bp    DNA             PLN      "
                " 21-JUN-1999",
                None,
                "DNA",
                "PLN",
                None,
            ),
            (
                "LOCUS       AB070938                6497 bp    DNA     linear   BCT"
                " 11-OCT-2001",
                "linear",
                "DNA",
                "BCT",
                None,
            ),
            (
                "LOCUS       AB070938                6497 bp    DNA     linear   BCT"
                " 1-Oct-2001\n",
                "linear",
                "DNA",
                "BCT",
                [BiopythonParserWarning, BiopythonParserWarning],
            ),
            (
                "LOCUS       NC_005816               9609 bp    DNA     circular BCT"
                " 21-JUL-2008",
                "circular",
                "DNA",
                "BCT",
                None,
            ),
            (
                "LOCUS       SCX3_BUTOC                64 aa            linear   INV"
                " 16-OCT-2001",
                "linear",
                None,
                "INV",
                None,
            ),
            (
                "LOCUS       pEH010                  5743 bp    DNA     circular",
                "circular",
                "DNA",
                None,
                [BiopythonParserWarning],
            ),
            # This is a test of the format > 80 chars long
            (
                "LOCUS       AZZZAA02123456789 1000000000 bp    DNA     linear   PRI"
                " 15-OCT-2018",
                "linear",
                "DNA",
                "PRI",
                None,
            ),
            # SnapGene-style LOCUS line with invalid strand type spacing
            # (issue #4846). Only name and size are recovered, with a warning.
            (
                "LOCUS       pAV-CAG-GFP-corr        2394 bp DNA"
                "                     01-JAN-1980",
                None,
                None,
                None,
                [BiopythonParserWarning],
            ),
            # Molecule type NA, i.e. a nucleic acid of unspecified type,
            # is in the GenBank specification (release notes section
            # 3.4.4.2) and used by e.g. SnapGene exports (issue #4879).
            (
                "LOCUS       Exported                   4 bp    NA      linear"
                "   UNA 05-NOV-2024",
                "linear",
                "NA",
                "UNA",
                None,
            ),
        ]
        for line, topo, mol_type, div, warning_list in tests:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                scanner = GenBank.Scanner.GenBankScanner()
                consumer = GenBank._FeatureConsumer(1, GenBank.FeatureValueCleaner)
                scanner._feed_first_line(consumer, line)
                t = consumer.data.annotations.get("topology", None)
                self.assertEqual(
                    t, topo, f"Wrong topology {t!r} not {topo!r} from {line!r}"
                )
                mt = consumer.data.annotations.get("molecule_type", None)
                self.assertEqual(
                    mt,
                    mol_type,
                    f"Wrong molecule_type {mt!r} not {mol_type!r} from {line!r}",
                )
                d = consumer.data.annotations.get("data_file_division", None)
                self.assertEqual(
                    d, div, f"Wrong division {d!r} not {div!r} from {line!r}"
                )
                if warning_list is None:
                    self.assertEqual(len(caught), 0)
                else:
                    self.assertEqual(len(caught), len(warning_list))
                    for i, warning_class in enumerate(warning_list):
                        self.assertEqual(caught[i].category, warning_class)

    def test_na_molecule_type_full_record(self):
        """Parse and round-trip a whole record with molecule type NA."""
        # Reduced from the example file on issue #4879; before the fix the
        # scanner rejected the LOCUS line, and with the scanner fixed the
        # feature consumer's record_end still raised
        # "Could not determine molecule_type for seq_type NA      linear".
        record_text = (
            "LOCUS       Exported                   4 bp    NA      linear"
            "   UNA 05-NOV-2024\n"
            "DEFINITION  synthetic construct.\n"
            "ACCESSION   Exported\n"
            "VERSION     Exported\n"
            "KEYWORDS    .\n"
            "SOURCE      synthetic DNA construct\n"
            "  ORGANISM  synthetic DNA construct\n"
            "FEATURES             Location/Qualifiers\n"
            "     source          1..4\n"
            "ORIGIN\n"
            "        1 acgt\n"
            "//\n"
        )
        record = SeqIO.read(StringIO(record_text), "genbank")
        self.assertEqual(str(record.seq), "ACGT")
        self.assertEqual(record.annotations["molecule_type"], "NA")
        self.assertEqual(record.annotations["topology"], "linear")
        # The writer shares the scanner's LOCUS line checks, so a record
        # we can read must also write.
        handle = StringIO()
        SeqIO.write(record, handle, "genbank")
        handle.seek(0)
        reparsed = SeqIO.read(handle, "genbank")
        self.assertEqual(str(reparsed.seq), "ACGT")
        self.assertEqual(reparsed.annotations["molecule_type"], "NA")

    def test_na_molecule_type_is_matched_as_a_token(self):
        """Sequence types merely containing NA still raise in record_end."""

        # The legacy scanner paths hand consumer.residue_type() split
        # fields without the modern fixed-column validation, so the NA
        # check must not be a substring test.
        def run_consumer(seq_type):
            consumer = GenBank._FeatureConsumer(1, GenBank.FeatureValueCleaner)
            consumer.locus("FAKE")
            consumer.size("4")
            consumer.residue_type(seq_type)
            consumer.sequence("ACGT")
            consumer.record_end("//")
            return consumer.data.annotations.get("molecule_type")

        with self.assertRaises(ValueError) as cm:
            run_consumer("BANANA")
        self.assertIn("BANANA", str(cm.exception))
        # But a real NA token still parses, with or without the strand
        # prefixes the LOCUS line allows and trailing topology text.
        self.assertEqual(run_consumer("NA      linear"), "NA")
        self.assertEqual(run_consumer("ss-NA   linear"), "NA")

    def test_topology_embl(self):
        """Check EMBL ID line parsing."""
        # This is a bit low level, but can test parsing the ID line only
        tests = [
            # Modern examples with sequence version
            (
                "ID   X56734; SV 1; linear; mRNA; STD; PLN; 1859 BP.",
                "linear",
                "mRNA",
                "PLN",
            ),
            (
                "ID   CD789012; SV 4; linear; genomic DNA; HTG; MAM; 500 BP.",
                "linear",
                "genomic DNA",
                "MAM",
            ),
            # Example to match GenBank example used above:
            (
                "ID   U49845; SV 1; linear; genomic DNA; STD; FUN; 5028 BP.",
                "linear",
                "genomic DNA",
                "FUN",
            ),
            # Old examples:
            (
                "ID   BSUB9999   standard; circular DNA; PRO; 4214630 BP.",
                "circular",
                "DNA",
                "PRO",
            ),
            ("ID   SC10H5 standard; DNA; PRO; 4870 BP.", None, "DNA", "PRO"),
            # Patent example from 2016-06-10
            # ftp://ftp.ebi.ac.uk/pub/databases/embl/patent/
            (
                "ID   A01679; SV 1; linear; unassigned DNA; PAT; MUS; 12 BP.",
                "linear",
                "unassigned DNA",
                "MUS",
            ),
            # Old patent examples
            ("ID   NRP_AX000635; PRT; NR1; 15 SQ", None, None, "NR1"),
            ("ID   NRP0000016E; PRT; NR2; 5 SQ", None, None, "NR2"),
            # KIPO patent examples
            ("ID   DI500001       STANDARD;      PRT;   111 AA.", None, None, None),
            ("ID   DI644510   standard; PRT;  1852 AA.", None, None, None),
        ]
        for line, topo, mol_type, div in tests:
            scanner = GenBank.Scanner.EmblScanner()
            consumer = GenBank._FeatureConsumer(1, GenBank.FeatureValueCleaner)
            scanner._feed_first_line(consumer, line)
            t = consumer.data.annotations.get("topology", None)
            self.assertEqual(
                t, topo, f"Wrong topology {t!r} not {topo!r} from {line!r}"
            )
            mt = consumer.data.annotations.get("molecule_type", None)
            self.assertEqual(
                mt,
                mol_type,
                f"Wrong molecule_type {mt!r} not {mol_type!r} from {line!r}",
            )
            d = consumer.data.annotations.get("data_file_division", None)
            self.assertEqual(d, div, f"Wrong division {d!r} not {div!r} from {line!r}")

    def test_first_line_imgt(self):
        """Check IMGT ID line parsing."""
        # This is a bit low level, but can test parsing the ID line only
        tests = [
            ("ID   HLA00001   standard; DNA; HUM; 3503 BP.", None, "DNA", "HUM"),
            ("ID   HLA00001; SV 1; standard; DNA; HUM; 3503 BP.", None, "DNA", "HUM"),
        ]
        for line, topo, mol_type, div in tests:
            scanner = GenBank.Scanner._ImgtScanner()
            consumer = GenBank._FeatureConsumer(1, GenBank.FeatureValueCleaner)
            scanner._feed_first_line(consumer, line)
            t = consumer.data.annotations.get("topology", None)
            self.assertEqual(
                t, topo, f"Wrong topology {t!r} not {topo!r} from {line!r}"
            )
            mt = consumer.data.annotations.get("molecule_type", None)
            self.assertEqual(
                mt,
                mol_type,
                f"Wrong molecule_type {mt!r} not {mol_type!r} from {line!r}",
            )
            d = consumer.data.annotations.get("data_file_division", None)
            self.assertEqual(d, div, f"Wrong division {d!r} not {div!r} from {line!r}")


class OutputTests(unittest.TestCase):
    """GenBank output tests."""

    def test_mad_dots(self):
        """Writing and reading back accesssion.version variants."""
        for identifier in ["example", "example.1a", "example.1.2", "example.1-2"]:
            old = SeqRecord(
                Seq("ACGT"),
                id=identifier,
                name=identifier,
                description="mad dots",
                annotations={"molecule_type": "DNA"},
            )
            new = SeqIO.read(StringIO(old.format("gb")), "gb")
            self.assertEqual(old.id, new.id)
            self.assertEqual(old.name, new.name)
            self.assertEqual(old.description, new.description)
            self.assertEqual(old.seq, new.seq)

    def test_record_str_long_sequence_and_comment(self):
        """Write a GenBank Record with a long sequence and comment quickly."""
        # str(Record) used to add each sequence chunk and each COMMENT line
        # to one string. On PyPy that copies the string every time: 600 kb
        # of sequence took 5 seconds and 40,000 comment lines 12 seconds,
        # four times as long for each doubling, so these sizes took minutes
        # and the timeout fails the test. CPython was already fast, so there
        # this only checks the text.
        code = """\
import sys
from Bio.GenBank.Record import Record
record = Record()
record.sequence = "ACGT" * 1_250_000 + "ACG"
record.comment = "\\n".join(["x" * 60] * 200_000)
text = str(record)
seq = record.sequence.lower()
lines = [
    "%9d %s\\n" % (i + 1, " ".join(seq[j : j + 10] for j in range(i, i + 60, 10) if j < len(seq)))
    for i in range(0, len(seq), 60)
]
if not text.endswith("\\nORIGIN      \\n" + "".join(lines) + "//"):
    sys.exit("wrong sequence: %r" % text[-200:])
if "\\nCOMMENT     " + ("\\n" + " " * 12).join(["x" * 60] * 200_000) + "\\n" not in text:
    sys.exit("wrong comment")
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            timeout=60,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_record_str_non_string_list_items(self):
        """Format accession, keyword and taxonomy items that are not strings."""
        record = Record.Record()
        record.accession = ["X1", 42]
        record.keywords = [7, "k"]
        record.taxonomy = ["Bacteria", 3]
        lines = str(record).splitlines()
        self.assertIn("ACCESSION   X1 42", lines)
        self.assertIn("KEYWORDS    7; k.", lines)
        self.assertIn("            Bacteria; 3.", lines)

    def test_seqrecord_default_description(self):
        """Read in file using SeqRecord default description."""
        old = SeqRecord(
            Seq("ACGT"),
            id="example",
            name="short",
            annotations={"molecule_type": "DNA"},
        )
        self.assertEqual(old.description, "<unknown description>")
        txt = old.format("gb")
        self.assertIn("DEFINITION  .\n", txt)
        new = SeqIO.read(StringIO(txt), "gb")
        self.assertEqual(old.id, new.id)
        self.assertEqual(old.name, new.name)
        self.assertEqual("", new.description)
        self.assertEqual(old.seq, new.seq)

    # Evil hack with 000 to manipulate sort order to ensure this is
    # tested first (otherwise something silences the warning)
    def test_000_write_invalid_but_parsed_locus_line(self):
        """Make sure we survive writing slightly invalid LOCUS lines we could parse."""
        # grab a valid file
        path = support.DATA / "GenBank" / "NC_005816.gb"
        with open(path) as handle:
            lines = handle.readlines()

        # futz with the molecule type to make it lower case
        invalid_line = (
            "LOCUS       NC_005816               9609 bp    dna     circular BCT"
            " 21-JUL-2008\n"
        )
        lines[0] = invalid_line
        fake_handle = StringIO("".join(lines))

        # Make sure parsing this actually raises a warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rec = SeqIO.read(fake_handle, "genbank")
            self.assertEqual(len(caught), 1)
            self.assertEqual(caught[0].category, BiopythonParserWarning)
            self.assertEqual(
                str(caught[0].message),
                "Non-upper case molecule type in LOCUS line: dna",
            )

        out_handle = StringIO()

        ret = SeqIO.write([rec], out_handle, "genbank")
        self.assertEqual(ret, 1)

        out_handle.seek(0)
        out_lines = out_handle.readlines()
        self.assertEqual(out_lines[0], invalid_line)

    def test_write_tsa_data_division(self):
        """Make sure we don't kill the TSA data_file_division for TSA files."""
        with open(support.DATA / "GenBank" / "tsa_acropora.gb") as infile:
            rec = SeqIO.read(infile, "genbank")
            infile.seek(0)
            first_line = infile.readline()

        outfile = StringIO()
        SeqIO.write([rec], outfile, "genbank")
        outfile.seek(0)
        first_line_written = outfile.readline()

        original_division = first_line.split()[-2]
        written_division = first_line_written.split()[-2]

        self.assertEqual(original_division, written_division)

    def test_write_master_records(self):
        """Write WGS, TSA and TLS master records with rc units and range lines."""
        for filename, range_lines in (
            ("tsa_acropora.gb", ["TSA         GHGH01000001-GHGH01126539"]),
            ("tls_KDHP01000000.gb", ["TLS         KBUV01000001-KBUV01003714"]),
            (
                "wgs_AAAB00000000.gb",
                [
                    "WGS         AAAB01000001-AAAB01069724",
                    "WGS_SCAFLD  CM000356-CM000360",
                ],
            ),
        ):
            with self.subTest(filename=filename):
                path = support.DATA / "GenBank" / filename
                with open(path) as handle:
                    first_line = handle.readline().rstrip("\n")
                record = SeqIO.read(path, "genbank")
                text = record.format("genbank")
                lines = text.splitlines()
                # The length counts records ("rc"), not bases ("bp")
                self.assertEqual(lines[0], first_line)
                # The range lines end the record, in place of an ORIGIN line
                self.assertEqual(lines[-len(range_lines) - 1 :], [*range_lines, "//"])
                self.assertNotIn("ORIGIN", text)

                new = SeqIO.read(StringIO(text), "genbank")
                self.assertEqual(new.annotations, record.annotations)
                self.assertEqual(len(new), len(record))
                self.assertFalse(new.seq.defined)

    def test_write_wgs_scafld_lines(self):
        """Write a WGS master record with several WGS_SCAFLD lines."""
        with open(support.DATA / "GenBank" / "tsa_acropora.gb") as handle:
            source = handle.read()
        range_lines = (
            "WGS         GHGH01000001-GHGH01126539\n"
            "WGS_SCAFLD  CM000356-CM000360\n"
            "WGS_SCAFLD  GHGH01200001\n"
        )
        source = source.replace("TSA         GHGH01000001-GHGH01126539\n", range_lines)
        record = SeqIO.read(StringIO(source), "genbank")
        self.assertEqual(
            record.annotations["wgs_scafld"],
            [["CM000356", "CM000360"], ["GHGH01200001"]],
        )

        text = record.format("genbank")
        self.assertEqual(text.split("\n", 1)[0], source.split("\n", 1)[0])
        self.assertTrue(
            text.endswith('/collection_date="2011"\n' + range_lines + "//\n"), text
        )
        new = SeqIO.read(StringIO(text), "genbank")
        self.assertEqual(new.annotations, record.annotations)

    def test_write_master_ranges_as_strings(self):
        """Write master record ranges assigned as already formatted strings."""
        record = SeqIO.read(support.DATA / "GenBank" / "tsa_acropora.gb", "genbank")
        record.annotations["tsa"] = "GHGH01000001-GHGH01126539"
        record.annotations["wgs_scafld"] = "CM000356-CM000360"
        text = record.format("genbank")
        self.assertTrue(
            text.endswith(
                "\nWGS_SCAFLD  CM000356-CM000360\n"
                "TSA         GHGH01000001-GHGH01126539\n//\n"
            ),
            text,
        )

    def test_write_master_record_long_locus(self):
        """Write rc units in a LOCUS line too long for the usual columns."""
        record = SeqIO.read(support.DATA / "GenBank" / "tsa_acropora.gb", "genbank")
        record.name = "GHGH01000000_LONG_NAME"
        with self.assertWarns(BiopythonWarning):
            text = record.format("genbank")
        self.assertEqual(text.split()[1:4], ["GHGH01000000_LONG_NAME", "126539", "rc"])

    def test_write_wgs_ranges_with_sequence(self):
        """Keep bp and the sequence when a record has WGS ranges and a sequence."""
        with open(support.DATA / "GenBank" / "noref.gb") as handle:
            source = handle.read()
        source = source.replace(
            "ORIGIN      \n",
            "WGS         ABCD01000001-ABCD01000002\nORIGIN      \n",
        )
        record = SeqIO.read(StringIO(source), "genbank")
        self.assertTrue(record.seq.defined)

        text = record.format("genbank")
        self.assertEqual(text.split()[3], "bp")
        self.assertIn("\nWGS         ABCD01000001-ABCD01000002\nORIGIN\n", text)
        new = SeqIO.read(StringIO(text), "genbank")
        self.assertEqual(new.seq, record.seq)
        self.assertEqual(new.annotations, record.annotations)


class GenBankScannerTests(unittest.TestCase):
    """GenBank Scanner tests, test parsing gbk and embl files."""

    gb_s = GenBank.Scanner.GenBankScanner()

    def gb_to_l_cds_f(self, filename, tags2id=None):
        """Gb file to Seq list parse CDS features."""
        with open(filename) as handle:
            if tags2id:
                l_cds_f = list(self.gb_s.parse_cds_features(handle, tags2id=tags2id))
            else:
                l_cds_f = list(self.gb_s.parse_cds_features(handle))
        return l_cds_f

    def gb_to_l_r(self, filename, do_features=False):
        """Gb file to Seq list parse records."""
        with open(filename) as handle:
            l_gb_r = list(self.gb_s.parse_records(handle, do_features=do_features))
        return l_gb_r

    def test_genbank_cds_interaction(self):
        """Test CDS interaction, parse CDS features on gb(k) files."""
        # Test parse CDS features on NC_000932.gb
        l_cds_f = self.gb_to_l_cds_f(support.DATA / "GenBank" / "NC_000932.gb")
        # number of records, should be 85
        self.assertEqual(len(l_cds_f), 85)
        # Seq ID
        self.assertEqual(l_cds_f[0].id, "NP_051037.1")
        self.assertEqual(l_cds_f[84].id, "NP_051123.1")

        # Test parse CDS features on NC_005816.gb, Tag to ID
        l_cds_f = self.gb_to_l_cds_f(
            support.DATA / "GenBank" / "NC_005816.gb",
            tags2id=("gene", "locus_tag", "product"),
        )
        # number of records, should be 10
        self.assertEqual(len(l_cds_f), 10)
        # Seq ID
        self.assertEqual(l_cds_f[0].id, "<unknown id>")
        self.assertEqual(l_cds_f[0].name, "YP_pPCP01")

        # Test parse CDS features on
        # NC_000932.gb and NC_005816.gb combined
        l_cds_f1 = self.gb_to_l_cds_f(
            support.DATA / "GenBank" / "NC_000932.gb",
            tags2id=("gene", "locus_tag", "product"),
        )
        l_cds_f2 = self.gb_to_l_cds_f(
            support.DATA / "GenBank" / "NC_005816.gb",
            tags2id=("gene", "locus_tag", "product"),
        )
        l_cds_combined = l_cds_f1 + l_cds_f2
        # number of records combined, should be 95
        self.assertEqual(len(l_cds_combined), 95)
        # Seq ID
        self.assertEqual(l_cds_combined[0].id, "rps12")
        self.assertEqual(l_cds_combined[0].description, "ribosomal protein S12")
        self.assertEqual(l_cds_combined[94].id, "<unknown id>")
        self.assertEqual(l_cds_combined[94].description, "hypothetical protein")

    def test_genbank_interaction(self):
        """Test GenBank records interaction on gbk files."""
        # Test parse records, on NC_005816, do_features False
        l_r = self.gb_to_l_r(
            support.DATA / "GenBank" / "NC_005816.gb", do_features=False
        )
        # number of records, should be 1
        self.assertEqual(len(l_r), 1)
        self.assertEqual(l_r[0].id, "NC_005816.1")
        self.assertEqual(l_r[0].name, "NC_005816")
        self.assertEqual(
            l_r[0].description,
            "Yersinia pestis biovar "
            "Microtus str. 91001 plasmid "
            "pPCP1, complete sequence",
        )
        self.assertEqual(len(l_r[0].features), 0)

        # Test parse records on NC_005816, do_features True
        l_r = self.gb_to_l_r(
            support.DATA / "GenBank" / "NC_005816.gb", do_features=True
        )
        # number of records, should be 1
        self.assertEqual(len(l_r), 1)
        self.assertEqual(l_r[0].id, "NC_005816.1")
        self.assertEqual(l_r[0].name, "NC_005816")
        self.assertEqual(
            l_r[0].description,
            "Yersinia pestis biovar "
            "Microtus str. 91001 plasmid "
            "pPCP1, complete sequence",
        )
        self.assertEqual(len(l_r[0].features), 41)

        # Test parse records on "GenBank/NC_000932.gb",
        # do_features False
        l_r = self.gb_to_l_r(
            support.DATA / "GenBank" / "NC_000932.gb", do_features=False
        )
        # number of records, should be 1
        self.assertEqual(len(l_r), 1)
        self.assertEqual(l_r[0].id, "NC_000932.1")
        self.assertEqual(l_r[0].name, "NC_000932")
        self.assertEqual(
            l_r[0].description, "Arabidopsis thaliana chloroplast, complete genome"
        )
        self.assertEqual(len(l_r[0].features), 0)

        # Test parse records on NC_000932, do_features True
        l_r = self.gb_to_l_r(
            support.DATA / "GenBank" / "NC_000932.gb", do_features=True
        )
        # number of records, should be 1
        self.assertEqual(len(l_r), 1)
        self.assertEqual(l_r[0].id, "NC_000932.1")
        self.assertEqual(l_r[0].name, "NC_000932")
        self.assertEqual(
            l_r[0].description, "Arabidopsis thaliana chloroplast, complete genome"
        )
        self.assertEqual(len(l_r[0].features), 259)

    def test_embl_cds_interaction(self):
        """Test EMBL CDS interaction, parse CDS features on embl files."""
        embl_s = GenBank.Scanner.EmblScanner()

        # Test parse CDS features on embl_file
        with open(support.DATA / "EMBL" / "AE017046.embl") as handle_embl7046:
            l_cds_f = list(embl_s.parse_cds_features(handle_embl7046))
        # number of records, should be 10
        self.assertEqual(len(l_cds_f), 10)
        # Seq ID
        self.assertEqual(l_cds_f[0].id, "AAS58758.1")
        self.assertEqual(l_cds_f[0].description, "putative transposase")

    def test_embl_record_interaction(self):
        """Test EMBL Record interaction on embl files."""
        embl_s = GenBank.Scanner.EmblScanner()

        #  Test parse records on embl_file
        with open(support.DATA / "EMBL" / "AE017046.embl") as handle_embl7046:
            l_embl_r = list(embl_s.parse_records(handle_embl7046, do_features=True))
        # number of records, should be 1
        self.assertEqual(len(l_embl_r), 1)
        self.assertEqual(l_embl_r[0].id, "AE017046.1")
        self.assertEqual(
            l_embl_r[0].description,
            "Yersinia pestis biovar Microtus "
            "str. 91001 plasmid pPCP1, complete "
            "sequence.",
        )
        self.assertEqual(len(l_embl_r[0].features), 29)


class QualifierAndFooterEdgeCases(unittest.TestCase):
    """Tests for qualifier quote handling and GenBank footer/feature edge cases."""

    def test_qualifier_quotes_escaped_and_unescaped(self):
        """Test escaped vs unescaped double quotes in feature qualifiers."""
        gb_text = (
            "LOCUS       TEST01                    12 bp    DNA     linear   UNA 01-JAN-2020\n"
            "DEFINITION  Test quote handling.\n"
            "ACCESSION   TEST01\n"
            "VERSION     TEST01.1\n"
            "FEATURES             Location/Qualifiers\n"
            "     CDS             1..12\n"
            '                     /note="plain value without quotes"\n'
            '                     /product="properly ""escaped"" quotes"\n'
            "                     /pseudo\n"
            "                     /empty=\n"
            "ORIGIN\n"
            "        1 atgcatgcatgc\n"
            "//\n"
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rec = SeqIO.read(StringIO(gb_text), "genbank")
        self.assertEqual(caught, [])
        feat = rec.features[0]
        self.assertEqual(feat.qualifiers["note"], ["plain value without quotes"])
        self.assertEqual(feat.qualifiers["product"], ['properly "escaped" quotes'])
        self.assertEqual(feat.qualifiers["pseudo"], [""])
        self.assertEqual(feat.qualifiers["empty"], [""])

        for bad_val, expected in [
            ('a"b', 'a"b'),
            ('"a', '"a'),
            ('a"', 'a"'),
        ]:
            gb_bad = (
                "LOCUS       TEST02                    12 bp    DNA     linear   UNA 01-JAN-2020\n"
                "DEFINITION  Test unescaped quote.\n"
                "ACCESSION   TEST02\n"
                "VERSION     TEST02.1\n"
                "FEATURES             Location/Qualifiers\n"
                "     CDS             1..12\n"
                f'                     /note="{bad_val}"\n'
                "ORIGIN\n"
                "        1 atgcatgcatgc\n"
                "//\n"
            )
            with self.assertWarns(BiopythonParserWarning):
                rec_bad = SeqIO.read(StringIO(gb_bad), "genbank")
            self.assertEqual(rec_bad.features[0].qualifiers["note"], [expected])

    def test_footer_crlf_trailing_spaces_and_large_coords(self):
        """Test GenBankScanner.parse_footer with CRLF, trailing spaces, and 9-digit coords."""
        gb_text = (
            "LOCUS       TEST03                    24 bp    DNA     linear   UNA 01-JAN-2020\r\n"
            "DEFINITION  Test footer edge cases.\r\n"
            "ACCESSION   TEST03\r\n"
            "VERSION     TEST03.1\r\n"
            "ORIGIN\r\n"
            "        1 atgcatgcat gc   \r\n"
            "100000001 gcatgcatgc at\n"
            "//\r\n"
        )
        rec = SeqIO.read(StringIO(gb_text), "genbank")
        self.assertEqual(str(rec.seq), "ATGCATGCATGCGCATGCATGCAT")

    def test_version_line_with_two_gi(self):
        """Test only the first GI number is kept from a VERSION line."""
        gb_text = (
            "LOCUS       T1                         3 bp    DNA     linear   UNA 01-JAN-2020\n"
            "ACCESSION   T1\n"
            "VERSION     T1.1 GI:123 GI:456\n"
            "ORIGIN\n"
            "        1 acg\n"
            "//\n"
        )
        rec = SeqIO.read(StringIO(gb_text), "genbank")
        self.assertEqual(rec.annotations["sequence_version"], 1)
        self.assertEqual(rec.annotations["gi"], "123")
        self.assertEqual(next(GenBank.parse(StringIO(gb_text))).gi, "123")

    def test_feed_consumer_without_feature_callbacks(self):
        """Test feed() needs no feature callbacks for a record without features."""
        from Bio.GenBank.Scanner import GenBankScanner

        class Consumer:
            # Only the callbacks this record uses, plus start_feature_table.
            def __getattr__(self, name):
                if name in ("feature_key", "location", "feature_qualifier"):
                    raise AttributeError(name)
                return lambda *args: None

        gb_text = (
            "LOCUS       T1                         3 bp    DNA     linear   UNA 01-JAN-2020\n"
            "ACCESSION   T1\n"
            "ORIGIN\n"
            "        1 acg\n"
            "//\n"
        )
        self.assertTrue(GenBankScanner().feed(StringIO(gb_text), Consumer()))


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
