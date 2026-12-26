# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
#

"""Tests the basic functionality of the GEO parsers."""

import re
import unittest
from io import StringIO

import support

from Bio import Geo


class TestGeo(unittest.TestCase):
    # Each entry: filename -> tuple of per-record expectations:
    # (entity_type, entity_id, n_attrs, n_col_defs, n_rows, list_attr_keys,
    #  header_prefix, first_row_prefix, last_row_prefix)
    FILES = (
        (
            "soft_ex_dual.txt",
            (
                (
                    "SAMPLE",
                    "Control Embyronic Stem Cell Replicate 1",
                    24,
                    6,
                    21,
                    ("Sample_characteristics_ch1", "Sample_characteristics_ch2"),
                    ["ID_REF", "VALUE", "LogRatioError"],
                    ["1", "-1.6274758", "1.36E-01"],
                    ["20", "-0.084895", "9.38E-01"],
                ),
                (
                    "SAMPLE",
                    "Control Embyronic Stem Cell Replicate 2",
                    24,
                    6,
                    21,
                    ("Sample_characteristics_ch1", "Sample_characteristics_ch2"),
                    ["ID_REF", "VALUE", "LogRatioError"],
                    ["1", "-1.1697263", "1.23E-01"],
                    ["20", "0.1677912", "6.51E-01"],
                ),
                (
                    "SAMPLE",
                    "Triple-Fusion Transfected Embryonic Stem Cells Replicate 1",
                    25,
                    6,
                    21,
                    ("Sample_characteristics_ch1", "Sample_characteristics_ch2"),
                    ["ID_REF", "VALUE", "LogRatioError"],
                    ["1", "-0.7837546", "1.30E-01"],
                    ["20", "0.2985912", "8.89E-01"],
                ),
            ),
        ),
        (
            "soft_ex_affy.txt",
            (
                (
                    "SAMPLE",
                    "Drosophila_T0-1",
                    18,
                    4,
                    22,
                    ("Sample_characteristics_ch1",),
                    ["ID_REF", "VALUE", "ABS_CALL"],
                    ["141200_at", "36.6", "A"],
                    ["142127_at", "316.3", "A"],
                ),
                (
                    "SAMPLE",
                    "Drosophila_T0-2",
                    18,
                    4,
                    22,
                    ("Sample_characteristics_ch1",),
                    ["ID_REF", "VALUE", "ABS_CALL"],
                    ["141200_at", "70.3", "A"],
                    ["142127_at", "316.3", "A"],
                ),
                (
                    "SAMPLE",
                    "Drosophila_T1-1",
                    18,
                    4,
                    22,
                    ("Sample_characteristics_ch1",),
                    ["ID_REF", "VALUE", "ABS_CALL"],
                    ["141200_at", "20.8", "A"],
                    ["142127_at", "316.3", "A"],
                ),
                (
                    "SERIES",
                    "Dros_embryo_timecourse",
                    6,
                    0,
                    0,
                    ("Series_summary", "Series_contributor"),
                    None,
                    None,
                    None,
                ),
            ),
        ),
        (
            "GSE16.txt",
            (
                (
                    "SAMPLE",
                    "GSM804",
                    18,
                    5,
                    21,
                    ("Sample_description", "Sample_author"),
                    ["ID_REF", "VALUE", "LINEAR_RATIO"],
                    ["1", "", "1.047765"],
                    ["20", "0.030977", "1.021704"],
                ),
            ),
        ),
        (
            "soft_ex_platform.txt",
            (
                (
                    "PLATFORM",
                    "Murine 15K long oligo array version 2.0",
                    12,
                    6,
                    21,
                    ("Platform_manufacture_protocol", "Platform_contributor"),
                    ["ID", "GB_ACC", "Gene_Desc"],
                    [
                        "1",
                        "U02079",
                        "nuclear factor of activated T-cells, cytoplasmic 2",
                    ],
                    [
                        "20",
                        "NM_023120",
                        "guanine nucleotide binding protein (G protein), beta polypeptide 1-like",
                    ],
                ),
            ),
        ),
        (
            "GSM700.txt",
            (
                (
                    "SAMPLE",
                    "GSM700",
                    20,
                    3,
                    21,
                    ("Sample_description", "Sample_author"),
                    ["TAG", "COUNT", "TPM"],
                    ["TCCAAATCGA", "520", "7219.11"],
                    ["GCTTTATTTG", "218", "3026.47"],
                ),
            ),
        ),
        (
            "GSM645.txt",
            (
                (
                    "SAMPLE",
                    "GSM645",
                    17,
                    14,
                    21,
                    ("Sample_author",),
                    ["ID_REF", "Experiment Name", "POSITIVE"],
                    ["IL2_at", "RHMu8LarB", "4"],
                    ["AFFX-BioB-M_st", "RHMu8LarB", "2"],
                ),
            ),
        ),
        (
            "soft_ex_series.txt",
            (
                (
                    "SERIES",
                    "Bone_marrow_stromal_cells",
                    13,
                    0,
                    0,
                    ("Series_contributor", "Series_sample_id"),
                    None,
                    None,
                    None,
                ),
            ),
        ),
        (
            "GSM691.txt",
            (
                (
                    "SAMPLE",
                    "GSM691",
                    20,
                    3,
                    21,
                    ("Sample_description", "Sample_author"),
                    ["TAG", "COUNT", "TPM"],
                    ["TTGGGGTTTC", "202", "28192.6"],
                    ["GAAAAATGGT", "30", "4187.02"],
                ),
            ),
        ),
        (
            "soft_ex_family.txt",
            (
                (
                    "PLATFORM",
                    "Murine 15K long oligo array version 2.0",
                    12,
                    6,
                    21,
                    ("Platform_manufacture_protocol", "Platform_contributor"),
                    ["ID", "GB_ACC", "Gene_Desc"],
                    [
                        "1",
                        "U02079",
                        "nuclear factor of activated T-cells, cytoplasmic 2",
                    ],
                    [
                        "20",
                        "NM_023120",
                        "guanine nucleotide binding protein (G protein), beta polypeptide 1-like",
                    ],
                ),
                (
                    "SAMPLE",
                    "Control Embyronic Stem Cell Replicate 1",
                    24,
                    6,
                    21,
                    ("Sample_characteristics_ch1", "Sample_characteristics_ch2"),
                    ["ID_REF", "VALUE", "LogRatioError"],
                    ["1", "-1.6274758", "1.36E-01"],
                    ["20", "-0.084895", "9.38E-01"],
                ),
                (
                    "SAMPLE",
                    "Control Embyronic Stem Cell Replicate 2",
                    24,
                    6,
                    21,
                    ("Sample_characteristics_ch1", "Sample_characteristics_ch2"),
                    ["ID_REF", "VALUE", "LogRatioError"],
                    ["1", "-1.1697263", "1.23E-01"],
                    ["20", "0.1677912", "6.51E-01"],
                ),
                (
                    "SAMPLE",
                    "Triple-Fusion Transfected Embryonic Stem Cells Replicate 1",
                    25,
                    6,
                    21,
                    ("Sample_characteristics_ch1", "Sample_characteristics_ch2"),
                    ["ID_REF", "VALUE", "LogRatioError"],
                    ["1", "-0.7837546", "1.30E-01"],
                    ["20", "0.2985912", "8.89E-01"],
                ),
                (
                    "SERIES",
                    "Murine ES Cells",
                    7,
                    0,
                    0,
                    ("Series_contributor", "Series_sample_id"),
                    None,
                    None,
                    None,
                ),
            ),
        ),
        (
            "GSM804.txt",
            (
                (
                    "SAMPLE",
                    "GSM804",
                    18,
                    5,
                    21,
                    ("Sample_description", "Sample_author"),
                    ["ID_REF", "VALUE", "LINEAR_RATIO"],
                    ["1", "", "1.047765"],
                    ["20", "0.030977", "1.021704"],
                ),
            ),
        ),
        (
            "soft_ex_affy_chp.txt",
            (
                (
                    "SAMPLE",
                    "Drosophila_T0-1",
                    16,
                    0,
                    0,
                    ("Sample_characteristics_ch1",),
                    None,
                    None,
                    None,
                ),
                (
                    "SAMPLE",
                    "Drosophila_T0-2",
                    16,
                    0,
                    0,
                    ("Sample_characteristics_ch1",),
                    None,
                    None,
                    None,
                ),
                (
                    "SAMPLE",
                    "Drosophila_T1-1",
                    16,
                    0,
                    0,
                    ("Sample_characteristics_ch1",),
                    None,
                    None,
                    None,
                ),
                (
                    "SERIES",
                    "Dros_embryo_timecourse",
                    6,
                    0,
                    0,
                    ("Series_summary", "Series_contributor"),
                    None,
                    None,
                    None,
                ),
            ),
        ),
    )

    def test_geo_soft_files(self):
        """Test parsing all GEO SOFT sample, platform, series, and family files."""
        for filename, expected_records in self.FILES:
            with self.subTest(filename=filename):
                path = support.DATA / "Geo" / filename
                with open(path, encoding="latin") as handle:
                    records = list(Geo.parse(handle))
                self.assertEqual(len(records), len(expected_records))
                sections = re.split(r"(?m)^\^", path.read_text(encoding="latin"))[1:]
                for record, expected, section in zip(
                    records, expected_records, sections, strict=True
                ):
                    definitions = re.findall(r"(?m)^#([^=]+)=(.*)$", section)
                    self.assertEqual(
                        record.col_defs,
                        {key.strip(): value.strip() for key, value in definitions},
                    )
                    rows = [
                        line.split("\t")
                        for line in section.splitlines()[1:]
                        if line and line[0] not in "!#"
                    ]
                    self.assertEqual(record.table_rows, rows)
                    (
                        entity_type,
                        entity_id,
                        n_attrs,
                        n_col_defs,
                        n_rows,
                        list_keys,
                        header_prefix,
                        first_row_prefix,
                        last_row_prefix,
                    ) = expected
                    self.assertEqual(record.entity_type, entity_type)
                    self.assertEqual(record.entity_id, entity_id)
                    self.assertEqual(len(record.entity_attributes), n_attrs)
                    for key in list_keys:
                        self.assertIsInstance(record.entity_attributes[key], list)
                    self.assertEqual(len(record.col_defs), n_col_defs)
                    self.assertEqual(len(record.table_rows), n_rows)
                    if header_prefix is not None:
                        self.assertEqual(record.table_rows[0][:3], header_prefix)
                        self.assertEqual(record.table_rows[1][:3], first_row_prefix)
                        self.assertEqual(record.table_rows[-1][:3], last_row_prefix)

    def test_latin1_and_multivalue_attributes(self):
        """Test latin1 characters and repeated-key list attributes in soft_ex_dual.txt."""
        path = support.DATA / "Geo" / "soft_ex_dual.txt"
        with open(path, encoding="latin") as handle:
            record = next(Geo.parse(handle))
        self.assertIn("60\xb0C", record.entity_attributes["Sample_hyb_protocol"])
        self.assertIn("10 \xb5g", record.entity_attributes["Sample_label_protocol_ch1"])
        self.assertEqual(
            record.entity_attributes["Sample_scan_protocol"],
            [
                "Scanned on an Agilent G2565AA scanner.",
                "Images were quantified using Agilent Feature Extraction Software (version A.7.5).",
            ],
        )

    def test_record_str(self):
        path = support.DATA / "Geo" / "GSM804.txt"
        with open(path, encoding="latin") as handle:
            records = Geo.parse(handle)
            record = next(records)
            self.assertEqual(
                str(record),
                """\
GEO Type: SAMPLE
GEO Id: GSM804
Sample_author: Antoine,M,Snijders

Sample_author: Norma,,Nowak

Sample_author: Richard,,Segraves

Sample_author: Stephanie,,Blackwood

Sample_author: Nils,,Brown

Sample_author: Jeffery,,Conroy

Sample_author: Greg,,Hamilton

Sample_author: Anna,K,Hindle

Sample_author: Bing,,Huey

Sample_author: Karen,,Kimura

Sample_author: Sindy,,Law

Sample_author: Ken,,Myambo

Sample_author: Joel,,Palmer

Sample_author: Bauke,,Ylstra

Sample_author: Jingzhu,P,Yue

Sample_author: Joe,W,Gray

Sample_author: Ajay,N,Jain

Sample_author: Daniel,,Pinkel

Sample_author: Donna,G,Albertson

Sample_description: Coriell Cell Repositories cell line <a h
ref="http://locus.umdnj.edu/nigms/nigms_cgi/display.cgi?GM05296">GM05296</a>.

Sample_description: Fibroblast cell line derived from a 1 mo
nth old female with multiple congenital malformations, dysmorphic features, intr
auterine growth retardation, heart murmur, cleft palate, equinovarus deformity, \
\nmicrocephaly, coloboma of right iris, clinodactyly, reduced RBC catalase activit
y, and 1 copy of catalase gene.

Sample_description: Chromosome abnormalities are present.

Sample_description: Karyotype is 46,XX,-11,+der(11)inv ins(1
1;10)(11pter> 11p13::10q21>10q24::11p13>11qter)mat

Sample_organism: Homo sapiens

Sample_platform_id: GPL28

Sample_pubmed_id: 11687795

Sample_series_id: GSE16

Sample_status: Public on Feb 12 2002

Sample_submission_date: Jan 17 2002

Sample_submitter_city: San Francisco,CA,94143,USA

Sample_submitter_department: Comprehensive Cancer Center

Sample_submitter_email: albertson@cc.ucsf.edu

Sample_submitter_institute: University of California San Francisco

Sample_submitter_name: Donna,G,Albertson

Sample_submitter_phone: 415 502-8463

Sample_target_source1: Cell line GM05296

Sample_target_source2: normal male reference genomic DNA

Sample_title: CGH_Albertson_GM05296-001218

Sample_type: dual channel genomic

Column Header Definitions
    ID_REF: Unique row identifier, genome position o
    rder

    LINEAR_RATIO: Mean of replicate Cy3/Cy5 ratios

    LOG2STDDEV: Standard deviation of VALUE

    NO_REPLICATES: Number of replicate spot measurements

    VALUE: aka LOG2RATIO, mean of log base 2 of LIN
    EAR_RATIO

0: ID_REF	VALUE	LINEAR_RATIO	LOG2STDDEV	NO_REPLICATES\t
1: 1		1.047765	0.011853	3\t
2: 2				0\t
3: 3	0.008824	1.006135	0.00143	3\t
4: 4	-0.000894	0.99938	0.001454	3\t
5: 5	0.075875	1.054	0.003077	3\t
6: 6	0.017303	1.012066	0.005876	2\t
7: 7	-0.006766	0.995321	0.013881	3\t
8: 8	0.020755	1.014491	0.005506	3\t
9: 9	-0.094938	0.936313	0.012662	3\t
10: 10	-0.054527	0.96291	0.01073	3\t
11: 11	-0.025057	0.982782	0.003855	3\t
12: 12				0\t
13: 13	0.108454	1.078072	0.005196	3\t
14: 14	0.078633	1.056017	0.009165	3\t
15: 15	0.098571	1.070712	0.007834	3\t
16: 16	0.044048	1.031003	0.013651	3\t
17: 17	0.018039	1.012582	0.005471	3\t
18: 18	-0.088807	0.9403	0.010571	3\t
19: 19	0.016349	1.011397	0.007113	3\t
20: 20	0.030977	1.021704	0.016798	3\t
""",
            )

    def test_column_defined_twice(self):
        """A column defined twice raises ValueError, not assert."""
        with open(support.DATA / "Geo" / "GSM645.txt") as handle:
            data = handle.read()
        old = "#POSITIVE = number of poisitive probe pairs\n"
        self.assertIn(old, data)
        data = data.replace(old, old + "#POSITIVE = again\n", 1)
        with self.assertRaisesRegex(ValueError, "Column 'POSITIVE' defined twice"):
            next(Geo.parse(StringIO(data)))


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
