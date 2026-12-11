# Copyright 1999 by Cayte Lindner.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for Bio.ExPASy.Prosite module."""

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
            "dr_positive": (1689, ("P13368", "7LESS_DROME"), ("Q9GT24", "ZYG1_CAEEL")),
            "dr_false_neg": (324, ("P51566", "AFC1_ARATH"), ("Q19238", "YS3J_CAEEL")),
            "dr_false_pos": (83, ("Q7G9P4", "ALDO3_ARATH"), ("Q9PIN2", "ZUPT_CAMJE")),
            "dr_potential": (30, ("Q02066", "AAIP_WHEAT"), ("P34633", "YOO1_CAEEL")),
            "dr_unknown": (0, None, None),
            "pdb_structs": (331, "1A9U", "4ERK"),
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
            "dr_positive": (9, ("P00885", "ALKD_PSEPU"), ("Q00384", "ALKH_ZYMMO")),
            "dr_false_neg": (1, ("P50846", "ALKH_BACSU"), ("P50846", "ALKH_BACSU")),
            "dr_false_pos": (3, ("Q9WV82", "TLR4_CRIGR"), ("Q9QX05", "TLR4_RAT")),
            "dr_potential": (0, None, None),
            "dr_unknown": (0, None, None),
            "pdb_structs": (6, "1EUA", "1VHC"),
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
            "dr_positive": (77, ("Q6FDC1", "SDHD_ACIAD"), ("P36007", "YKV8_YEAST")),
            "dr_false_neg": (4, ("Q63IF8", "SDHD_BURPS"), ("O59791", "YCNE_SCHPO")),
            "dr_false_pos": (20, ("Q08043", "ACTN3_HUMAN"), ("Q46XK7", "RS20_RALEJ")),
            "dr_potential": (1, ("P31212", "THD1_SOLTU"), ("P31212", "THD1_SOLTU")),
            "dr_unknown": (0, None, None),
            "pdb_structs": (10, "1E5X", "2C2G"),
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
            "dr_positive": (295, ("O96019", "ACL6A_HUMAN"), ("Q09849", "YAE9_SCHPO")),
            "dr_false_neg": (22, ("P30169", "ACT7_SOLTU"), ("Q6C982", "ARP6_YARLI")),
            "dr_false_pos": (0, None, None),
            "dr_potential": (26, ("P30170", "ACT10_SOLTU"), ("Q11212", "ACT_SPOLI")),
            "dr_unknown": (0, None, None),
            "pdb_structs": (60, "1ALM", "2BTF"),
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
            "dr_positive": (127, ("Q8RFC2", "HUTH1_FUSNN"), ("Q43210", "PALY_WHEAT")),
            "dr_false_neg": (2, ("Q8EKJ4", "HUTH_SHEON"), ("Q73Q56", "HUTH_TREDE")),
            "dr_false_pos": (0, None, None),
            "dr_potential": (4, ("P07218", "PAL1_PHAVU"), ("P45735", "PALY_VITVI")),
            "dr_unknown": (0, None, None),
            "pdb_structs": (6, "1B8F", "1Y2M"),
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
            "dr_positive": (62, ("P31178", "GLE_CHLRE"), ("P50282", "MMP9_RAT")),
            "dr_false_neg": (59, ("Q9R158", "AD26A_MOUSE"), ("P55032", "MMP7_FELCA")),
            "dr_false_pos": (1, ("Q9YC75", "RGYR2_AERPE"), ("Q9YC75", "RGYR2_AERPE")),
            "dr_potential": (0, None, None),
            "dr_unknown": (0, None, None),
            "pdb_structs": (8, "1CK7", "1UC1"),
        },
    ),
]


class TestPrositeRead(unittest.TestCase):
    def test_read_fixtures(self):
        """Parse all Prosite fixture files and verify fields and cross-references."""
        for filename, expected_fields, expected_lists in PROSITE_FIXTURES:
            with self.subTest(filename=filename):
                with open(support.DATA / "Prosite" / filename) as handle:
                    record = Prosite.read(handle)
                for attr, expected in expected_fields.items():
                    self.assertEqual(getattr(record, attr), expected)
                for attr, (count, first, last) in expected_lists.items():
                    values = getattr(record, attr)
                    self.assertEqual(len(values), count)
                    if count:
                        self.assertEqual(values[0], first)
                        self.assertEqual(values[-1], last)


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
