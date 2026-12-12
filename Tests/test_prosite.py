# Copyright 1999 by Cayte Lindner.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for Bio.ExPASy.Prosite module."""

import re
import unittest
from io import StringIO

import support

from Bio.ExPASy import Prosite

PROSITE_FIXTURES = [
    (
        "ps00107.txt",
        {
            "name": "PROTEIN_KINASE_ATP",
            "type": "PATTERN",
            "accession": "PS00107",
            "created": "APR-1990",
            "data_update": "NOV-1995",
            "info_update": "MAR-2006",
            "pdoc": "PDOC00100",
            "description": "Protein kinases ATP-binding region signature.",
            "pattern": "[LIV]-G-{P}-G-{P}-[FYWMGSTNH]-[SGA]-{PW}-[LIVCAT]-{PD}-x-[GSTACLIVMFY]-x(5,18)-[LIVMFYWCSTAR]-[AIVP]-[LIVMFAGCKR]-K.",
            "matrix": [],
            "rules": [],
            "nr_sp_release": "49.3",
            "nr_sp_seqs": 212425,
            "cc_taxo_range": "??EPV",
            "cc_max_repeat": "2",
            "cc_site": [],
        },
        {
            "dr_positive": 1689,
            "dr_false_neg": 324,
            "dr_false_pos": 83,
            "dr_potential": 30,
            "dr_unknown": 0,
            "pdb_structs": 331,
        },
    ),
    (
        "ps00159.txt",
        {
            "name": "ALDOLASE_KDPG_KHG_1",
            "type": "PATTERN",
            "accession": "PS00159",
            "created": "APR-1990",
            "data_update": "NOV-1995",
            "info_update": "JUL-2005",
            "pdoc": "PDOC00144",
            "description": "KDPG and KHG aldolases active site.",
            "pattern": "G-[LIVM]-x(3)-E-[LIV]-T-[LF]-R.",
            "matrix": [],
            "rules": [],
            "nr_sp_release": "49.3",
            "nr_sp_seqs": 212425,
            "cc_taxo_range": "???P?",
            "cc_max_repeat": "1",
            "cc_site": [(8, "active_site")],
        },
        {
            "dr_positive": 9,
            "dr_false_neg": 1,
            "dr_false_pos": 3,
            "dr_potential": 0,
            "dr_unknown": 0,
            "pdb_structs": 6,
        },
    ),
    (
        "ps00165.txt",
        {
            "name": "DEHYDRATASE_SER_THR",
            "type": "PATTERN",
            "accession": "PS00165",
            "created": "APR-1990",
            "data_update": "DEC-2004",
            "info_update": "MAR-2006",
            "pdoc": "PDOC00149",
            "description": "Serine/threonine dehydratases pyridoxal-phosphate attachment site.",
            "pattern": "[DESH]-x(4,5)-[STVG]-{EVKD}-[AS]-[FYI]-K-[DLIFSA]-[RLVMF]-[GA]-[LIVMGA].",
            "matrix": [],
            "rules": [],
            "nr_sp_release": "49.3",
            "nr_sp_seqs": 212425,
            "cc_taxo_range": "A?EP?",
            "cc_max_repeat": "1",
            "cc_site": [(7, "pyridoxal_phosphate")],
        },
        {
            "dr_positive": 77,
            "dr_false_neg": 4,
            "dr_false_pos": 20,
            "dr_potential": 1,
            "dr_unknown": 0,
            "pdb_structs": 10,
        },
    ),
    (
        "ps00432.txt",
        {
            "name": "ACTINS_2",
            "type": "PATTERN",
            "accession": "PS00432",
            "created": "NOV-1990",
            "data_update": "DEC-2004",
            "info_update": "MAR-2006",
            "pdoc": "PDOC00340",
            "description": "Actins signature 2.",
            "pattern": "W-[IVC]-[STAK]-[RK]-x-[DE]-Y-[DNE]-[DE].",
            "matrix": [],
            "rules": [],
            "nr_sp_release": "49.3",
            "nr_sp_seqs": 212425,
            "cc_taxo_range": "??E??",
            "cc_max_repeat": "1",
            "cc_site": [],
        },
        {
            "dr_positive": 295,
            "dr_false_neg": 22,
            "dr_false_pos": 0,
            "dr_potential": 26,
            "dr_unknown": 0,
            "pdb_structs": 60,
        },
    ),
    (
        "ps00488.txt",
        {
            "name": "PAL_HISTIDASE",
            "type": "PATTERN",
            "accession": "PS00488",
            "created": "MAY-1991",
            "data_update": "DEC-2004",
            "info_update": "MAR-2006",
            "pdoc": "PDOC00424",
            "description": "Phenylalanine and histidine ammonia-lyases signature.",
            "pattern": "[GS]-[STG]-[LIVM]-[STG]-[SAC]-S-G-[DH]-L-x-P-L-[SA]-x(2,3)-[SAGVT].",
            "matrix": [],
            "rules": [],
            "nr_sp_release": "49.3",
            "nr_sp_seqs": 212425,
            "cc_taxo_range": "A?EP?",
            "cc_max_repeat": "1",
            "cc_site": [(6, "active_site")],
        },
        {
            "dr_positive": 127,
            "dr_false_neg": 2,
            "dr_false_pos": 0,
            "dr_potential": 4,
            "dr_unknown": 0,
            "pdb_structs": 6,
        },
    ),
    (
        "ps00546.txt",
        {
            "name": "CYSTEINE_SWITCH",
            "type": "PATTERN",
            "accession": "PS00546",
            "created": "DEC-1991",
            "data_update": "NOV-1997",
            "info_update": "MAR-2006",
            "pdoc": "PDOC00472",
            "description": "Matrixins cysteine switch.",
            "pattern": "P-R-C-[GN]-x-P-[DR]-[LIVSAPKQ].",
            "matrix": [],
            "rules": [],
            "nr_sp_release": "49.3",
            "nr_sp_seqs": 212425,
            "cc_taxo_range": "??E??",
            "cc_max_repeat": "1",
            "cc_site": [(3, "chelates_zinc")],
        },
        {
            "dr_positive": 62,
            "dr_false_neg": 59,
            "dr_false_pos": 1,
            "dr_potential": 0,
            "dr_unknown": 0,
            "pdb_structs": 8,
        },
    ),
]


class TestPrositeRead(unittest.TestCase):
    def test_read_fixtures(self):
        """Parse all Prosite fixture files and verify fields and cross-references."""
        for filename, expected_fields, expected_counts in PROSITE_FIXTURES:
            with self.subTest(filename=filename):
                with open(support.DATA / "Prosite" / filename) as handle:
                    record = Prosite.read(handle)
                # Read the flat fixture independently of the parser's list builder.
                text = (support.DATA / "Prosite" / filename).read_text()
                refs = re.findall(r"(\w+), +(\w+) *, +([TFNP?]);", text)
                for flag, attr in (
                    ("T", "dr_positive"),
                    ("F", "dr_false_pos"),
                    ("N", "dr_false_neg"),
                    ("P", "dr_potential"),
                    ("?", "dr_unknown"),
                ):
                    expected = [(acc, name) for acc, name, kind in refs if kind == flag]
                    self.assertEqual(getattr(record, attr), expected, attr)
                structures = [
                    code
                    for line in text.splitlines()
                    if line.startswith("3D   ")
                    for code in re.findall(r"(\w+);", line)
                ]
                self.assertEqual(record.pdb_structs, structures)
                for attr, expected in expected_fields.items():
                    self.assertEqual(getattr(record, attr), expected)
                for attr, count in expected_counts.items():
                    self.assertEqual(len(getattr(record, attr)), count, attr)


class TestPrositeErrors(unittest.TestCase):
    def test_broken_nr_data(self):
        """Malformed /TOTAL data on an NR line raises ValueError."""
        handle = StringIO(
            """\
ID   TEST_PATTERN; PATTERN.
AC   PS99999;
DT   01-JAN-2000 CREATED; 01-JAN-2000 DATA UPDATE; 01-JAN-2000 INFO UPDATE.
NR   /TOTAL=broken;
//
"""
        )
        with self.assertRaisesRegex(ValueError, "Broken data broken in comment line"):
            Prosite.read(handle)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
