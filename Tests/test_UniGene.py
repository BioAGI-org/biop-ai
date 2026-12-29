# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for UniGene module."""

import io
import unittest

import support

from Bio import UniGene


class TestUniGene(unittest.TestCase):
    def _assert_protsim(self, item, expected):
        self.assertEqual(
            (item.org, item.protgi, item.protid, item.pct, item.aln),
            expected,
        )

    def _assert_sequence(self, item, expected):
        for attr, value in expected.items():
            self.assertEqual(getattr(item, attr), value)

    def _assert_ordered_entries(self, record, source):
        for tag, entries in (
            ("PROTSIM", record.protsim),
            ("SEQUENCE", record.sequence),
        ):
            lines = [
                line.split(None, 1)[1]
                for line in source.splitlines()
                if line.startswith(tag)
            ]
            self.assertEqual(len(entries), len(lines), tag)
            for i, (entry, line) in enumerate(zip(entries, lines, strict=True)):
                with self.subTest(record=record.ID, tag=tag, index=i):
                    self.assertEqual(repr(entry), line)
                    expected = dict(field.split("=", 1) for field in line.split("; "))
                    self._assert_sequence(
                        entry, {key.lower(): value for key, value in expected.items()}
                    )

    def test_parse(self):
        # Start of the UniGene file for Equus caballus downloaded from:
        # ftp://ftp.ncbi.nih.gov/repository/UniGene/Equus_caballus
        path = support.DATA / "UniGene" / "Eca.1.2425.data"
        with path.open() as handle:
            records = list(UniGene.parse(handle))

        self.assertEqual(len(records), 2)
        expected_records = [
            {
                "ID": "Eca.1",
                "title": "Ribosomal protein L3",
                "symbol": "RPL3",
                "gene_id": "100070291",
                "locuslink": "100070291",
                "homol": True,
                "express": ["blood", "cartilage", "trophoblast", "adult"],
                "restr_expr": ["blood", "adult"],
                "n_protsim": 40,
                "protsim_first": (
                    "10090",
                    "149270989",
                    "XP_001477314.1",
                    "99.26",
                    "401",
                ),
                "protsim_last": ("9598", "114608746", "XP_518669.2", "93.73", "381"),
                "n_sequence": 69,
                "seq_first": {
                    "acc": "XM_001501907.1",
                    "nid": "g149743310",
                    "pid": "g149743311",
                    "seqtype": "Model",
                },
                "seq_last": {
                    "acc": "CD468749.1",
                    "nid": "g31390017",
                    "clone": "LeukoS3_5_E02_A025",
                    "end": "5'",
                    "lid": "13775",
                    "seqtype": "EST",
                    "trace": "891192160",
                },
                "repr": "<Record> Eca.1 RPL3 Ribosomal protein L3",
            },
            {
                "ID": "Eca.2425",
                "title": "Immunoglobulin-like transcript 11 protein",
                "symbol": "ILT11B",
                "gene_id": "100034238",
                "locuslink": "100034238",
                "homol": True,
                "cytoband": "10p12",
                "express": ["blood", "adult"],
                "n_protsim": 11,
                "protsim_first": (
                    "10090",
                    "156766061",
                    "NP_001074708.2",
                    "50.00",
                    "281",
                ),
                "protsim_last": ("9598", "58801536", "NP_001009045.1", "54.51", "276"),
                "n_sequence": 9,
                "seq_first": {
                    "acc": "AB120409.1",
                    "nid": "g45597282",
                    "pid": "g45597283",
                    "seqtype": "mRNA",
                },
                "seq_last": {
                    "acc": "CD469487.1",
                    "nid": "g31390755",
                    "clone": "LeukoS2_4_D05_A024",
                    "end": "3'",
                    "lid": "13776",
                    "seqtype": "EST",
                    "trace": "891191801",
                },
                "repr": "<Record> Eca.2425 ILT11B Immunoglobulin-like transcript 11 protein",
            },
        ]
        sources = path.read_text().rstrip().removesuffix("//").split("\n//\n")
        for record, source, exp in zip(records, sources, expected_records, strict=True):
            with self.subTest(record_id=exp["ID"]):
                self._assert_ordered_entries(record, source)
                for attr in (
                    "ID",
                    "title",
                    "symbol",
                    "gene_id",
                    "locuslink",
                    "homol",
                    "express",
                ):
                    self.assertEqual(getattr(record, attr), exp[attr])
                if "restr_expr" in exp:
                    self.assertEqual(record.restr_expr, exp["restr_expr"])
                if "cytoband" in exp:
                    self.assertEqual(record.cytoband, exp["cytoband"])
                self.assertEqual(len(record.protsim), exp["n_protsim"])
                self._assert_protsim(record.protsim[0], exp["protsim_first"])
                self._assert_protsim(record.protsim[-1], exp["protsim_last"])
                self.assertEqual(len(record.sequence), exp["n_sequence"])
                self._assert_sequence(record.sequence[0], exp["seq_first"])
                self._assert_sequence(record.sequence[-1], exp["seq_last"])
                self.assertEqual(repr(record), exp["repr"])

    def test_read(self):
        path = support.DATA / "UniGene" / "Hs.2.data"
        with path.open() as handle:
            record = UniGene.read(handle)
        self._assert_ordered_entries(record, path.read_text())

        self.assertEqual(record.ID, "Hs.2")
        self.assertEqual(record.species, "Hs")
        self.assertEqual(
            record.title, "N-acetyltransferase 2 (arylamine N-acetyltransferase)"
        )
        self.assertEqual(record.symbol, "NAT2")
        self.assertEqual(record.gene_id, "10")
        self.assertEqual(record.locuslink, "10")
        self.assertTrue(record.homol)
        self.assertEqual(record.chromosome, "8")
        self.assertEqual(record.cytoband, "8p22")
        self.assertEqual(
            record.express,
            [
                "bone",
                "connective tissue",
                "intestine",
                "liver",
                "liver tumor",
                "normal",
                "soft tissue/muscle tissue tumor",
                "adult",
            ],
        )
        self.assertEqual(record.restr_expr, ["adult"])
        self.assertEqual(len(record.protsim), 13)
        self._assert_protsim(
            record.protsim[0], ("10090", "6754794", "NP_035004.1", "76.55", "288")
        )
        self._assert_protsim(
            record.protsim[-1], ("9598", "114619004", "XP_519631.2", "98.28", "288")
        )
        self.assertEqual(len(record.sequence), 38)
        self._assert_sequence(
            record.sequence[0],
            {
                "acc": "BC067218.1",
                "nid": "g45501306",
                "pid": "g45501307",
                "seqtype": "mRNA",
            },
        )
        self._assert_sequence(
            record.sequence[6],
            {
                "acc": "BG569293.1",
                "clone": "IMAGE:4722596",
                "image": "4722596",
                "is_image": True,
                "end": "5'",
                "lid": "6989",
                "seqtype": "EST",
                "trace": "44157214",
            },
        )
        self._assert_sequence(
            record.sequence[-1],
            {
                "acc": "AU099534.1",
                "nid": "g13550663",
                "clone": "HSI08034",
                "end": "5'",
                "lid": "8800",
                "seqtype": "EST",
            },
        )
        self.assertEqual(
            repr(record.sts),
            "[ACC=PMC310725P3 UNISTS=272646, ACC=WIAF-2120 "
            "UNISTS=44576, ACC=G59899 UNISTS=137181, ACC=G06461 "
            "UNISTS=17088, ACC=GDB:310612 UNISTS=156422, "
            "ACC=GDB:310613 UNISTS=156423, ACC=GDB:187676 "
            "UNISTS=155563]",
        )
        self.assertEqual(
            repr(record),
            "<Record> Hs.2 NAT2 N-acetyltransferase 2 (arylamine N-acetyltransferase)",
        )

    def test_read_value_error(self):
        with open(support.DATA / "UniGene" / "Eca.1.2425.data") as handle:
            self.assertRaises(ValueError, UniGene.read, handle)
        with open(support.DATA / "UniGene" / "Hs.2.data") as handle:
            UniGene.read(handle)
            self.assertRaises(ValueError, UniGene.read, handle)

    def test_parse_blank_lines(self):
        # Xenopus laevis records Xl.11 and Xl.12 have blank lines between fields.
        path = support.DATA / "UniGene" / "Xl_partial.data"
        with path.open() as handle:
            records = list(UniGene.parse(handle))
        sources = path.read_text().rstrip().removesuffix("//").split("\n//\n")
        for record, source in zip(records, sources, strict=True):
            self._assert_ordered_entries(record, source)
        self.assertEqual([record.ID for record in records], ["Xl.11", "Xl.12"])
        record = records[0]
        self.assertEqual(record.species, "Xl")
        self.assertEqual(record.title, "Stathmin-like 2")
        self.assertEqual(record.symbol, "stmn2-b")
        self.assertEqual(record.gene_id, "780757")
        self.assertEqual(record.locuslink, "780757")
        self.assertTrue(record.homol)
        self.assertEqual(
            record.express,
            [
                "brain",
                "head",
                "tail",
                "tailbud embryo",
                "tadpole",
                "metamorphosis",
                "adult",
            ],
        )
        self.assertEqual(record.restr_expr, ["head"])
        self.assertEqual(record.chromosome, "*")
        self.assertEqual(len(record.protsim), 29)
        self.assertEqual(record.protsim[-1].protid, "XP_001167275.1")
        self.assertEqual(len(record.sequence), 18)
        self.assertEqual(record.sequence[-1].acc, "BM192920.1")
        record = records[1]
        self.assertEqual(record.title, "Nuclear protein SDK2")
        self.assertEqual(record.symbol, "sdk2-a")
        self.assertEqual(record.chromosome, "*")
        self.assertEqual(len(record.protsim), 50)
        self.assertEqual(len(record.sequence), 36)
        self.assertEqual(record.sequence[0].acc, "BC094154.1")

    def test_read_blank_lines(self):
        with open(support.DATA / "UniGene" / "Xl_partial.data") as handle:
            text = handle.read()
        text = text[: text.index("//\n") + 3]
        self.assertIn("\n\n", text)
        record = UniGene.read(io.StringIO(text))
        self.assertEqual(
            (record.ID, record.symbol, len(record.sequence)), ("Xl.11", "stmn2-b", 18)
        )
        # A blank line holding only spaces and a tab is skipped too
        text = text.replace("\nGENE ", "\n   \t \nGENE ", 1)
        self.assertIn("\n   \t \n", text)
        record = UniGene.read(io.StringIO(text))
        self.assertEqual(
            (record.ID, record.symbol, len(record.sequence)), ("Xl.11", "stmn2-b", 18)
        )

    def test_line_with_text_after_blank_tag(self):
        text = "ID          Xl.11\n            stray value\n//\n"
        with self.assertRaisesRegex(ValueError, "Unknown tag"):
            UniGene.read(io.StringIO(text))


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
