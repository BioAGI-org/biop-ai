# Copyright 1999 by Cayte Lindner.  All rights reserved.
# Copyright 2009 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Bio.ExPASy.Prodoc module."""

import re
import unittest
from io import StringIO

import support

from Bio.ExPASy import Prodoc

# (filename, accession, prosite_refs, text_len, title_line, n_refs, first_ref, last_ref)
# where each ref is (number, authors, citation_first_line, citation_last_line)
PRODOC_READ_FIXTURES = [
    (
        "pdoc00100.txt",
        "PDOC00100",
        [
            ("PS00107", "PROTEIN_KINASE_ATP"),
            ("PS00108", "PROTEIN_KINASE_ST"),
            ("PS00109", "PROTEIN_KINASE_TYR"),
            ("PS50011", "PROTEIN_KINASE_DOM"),
        ],
        3865,
        "* Protein kinases signatures and profile *",
        11,
        (
            "1",
            "Hanks S.K., Hunter T.",
            '"Protein kinases 6. The eukaryotic protein kinase superfamily: kinase',
            "PubMed=7768349",
        ),
        (
            "11",
            "Munoz-Dorado J., Inouye S., Inouye M.",
            "Cell 67:995-1006(1991).",
            "Cell 67:995-1006(1991).",
        ),
    ),
    (
        "pdoc00113.txt",
        "PDOC00113",
        [("PS00123", "ALKALINE_PHOSPHATASE")],
        1545,
        "* Alkaline phosphatase active site *",
        3,
        (
            "1",
            "Trowsdale J., Martin D., Bicknell D., Campbell I.",
            '"Alkaline phosphatases."',
            "PubMed=2379681",
        ),
        (
            "3",
            "Mansouri K., Piepersberg W.",
            '"Genetics of streptomycin production in Streptomyces griseus:',
            "PubMed=1654502",
        ),
    ),
    (
        "pdoc00144.txt",
        "PDOC00144",
        [("PS00159", "ALDOLASE_KDPG_KHG_1"), ("PS00160", "ALDOLASE_KDPG_KHG_2")],
        1697,
        "* KDPG and KHG aldolases active site signatures *",
        1,
        (
            "1",
            "Vlahos C.J., Dekker E.E.",
            '"The complete amino acid sequence and identification of the',
            "PubMed=3136164",
        ),
        None,
    ),
    (
        "pdoc00149.txt",
        "PDOC00149",
        [("PS00165", "DEHYDRATASE_SER_THR")],
        1869,
        "* Serine/threonine dehydratases pyridoxal-phosphate attachment site *",
        4,
        (
            "1",
            "Ogawa H., Gomi T., Konishi K., Date T., Nakashima H., Nose K., Matsuda Y., Peraino C., Pitot H.C., Fujioka M.",
            '"Human liver serine dehydratase. cDNA cloning and sequence homology',
            "PubMed=2674117",
        ),
        (
            "4",
            "Grabowski R., Hofmeister A.E.M., Buckel W.",
            '"Bacterial L-serine dehydratases: a new family of enzymes containing',
            "PubMed=8236444",
        ),
    ),
    (
        "pdoc00340.txt",
        "PDOC00340",
        [
            ("PS00406", "ACTINS_1"),
            ("PS00432", "ACTINS_2"),
            ("PS01132", "ACTINS_ACT_LIKE"),
        ],
        2758,
        "* Actins signatures *",
        5,
        (
            "1",
            "Sheterline P., Clayton J., Sparrow J.C.",
            "(In) Actins, 3rd Edition, Academic Press Ltd, London, (1996).",
            "(In) Actins, 3rd Edition, Academic Press Ltd, London, (1996).",
        ),
        (
            "5",
            "Meagher R.B., McLean B.G.",
            "Cell Motil. Cytoskeleton 16:164-166(1990).",
            "Cell Motil. Cytoskeleton 16:164-166(1990).",
        ),
    ),
    (
        "pdoc00424.txt",
        "PDOC00424",
        [("PS00488", "PAL_HISTIDASE")],
        1585,
        "* Phenylalanine and histidine ammonia-lyases active site *",
        4,
        (
            "1",
            "Taylor R.G., Lambert M.A., Sexsmith E., Sadler S.J., Ray P.N., Mahuran D.J., McInnes R.R.",
            '"Cloning and expression of rat histidase. Homology to two bacterial',
            "PubMed=2120224",
        ),
        (
            "4",
            "Taylor R.G., McInnes R.R.",
            '"Site-directed mutagenesis of conserved serines in rat histidase.',
            "PubMed=7961661",
        ),
    ),
    (
        "pdoc00472.txt",
        "PDOC00472",
        [("PS00546", "CYSTEINE_SWITCH")],
        1904,
        "* Matrixins cysteine switch *",
        5,
        (
            "1",
            "Woessner J.F. Jr.",
            '"Matrix metalloproteinases and their inhibitors in connective tissue',
            "PubMed=1850705",
        ),
        (
            "5",
            "Kinoshita T., Fukuzawa H., Shimada T., Saito T., Matsuda Y.",
            '"Primary structure and expression of a gamete lytic enzyme in',
            "PubMed=1584806",
        ),
    ),
    (
        "pdoc00640.txt",
        "PDOC00640",
        [("PS00812", "GLYCOSYL_HYDROL_F8")],
        1828,
        "* Glycosyl hydrolases family 8 signature *",
        6,
        (
            "1",
            "Beguin P.",
            '"Molecular biology of cellulose degradation."',
            "PubMed=2252383; DOI=10.1146/annurev.mi.44.100190.001251",
        ),
        (
            "E1",
            "",
            "http://www.expasy.org/cgi-bin/lists?glycosid.txt",
            "http://www.expasy.org/cgi-bin/lists?glycosid.txt",
        ),
    ),
    (
        "pdoc00787.txt",
        "PDOC00787",
        [("PS01027", "GLYCOSYL_HYDROL_F39")],
        1174,
        "* Glycosyl hydrolases family 39 putative active site *",
        3,
        (
            "1",
            "Henrissat B., Bairoch A.",
            '"New families in the classification of glycosyl hydrolases based on',
            "PubMed=8352747",
        ),
        (
            "E1",
            "",
            "http://www.expasy.org/cgi-bin/lists?glycosid.txt",
            "http://www.expasy.org/cgi-bin/lists?glycosid.txt",
        ),
    ),
    (
        "pdoc00933.txt",
        "PDOC00933",
        [("PS01213", "GLOBIN_FAM_2")],
        1241,
        "* Protozoan/cyanobacterial globins signature *",
        4,
        (
            "1",
            "Concise Encyclopedia Biochemistry, Second Edition, Walter de Gruyter, Berlin New-York (1988).",
            "",
            "",
        ),
        (
            "4",
            "Couture M., Das T.K., Savard P.Y., Ouellet Y., Wittenberg J.B., Wittenberg B.A., Rousseau D.L., Guertin M.",
            '"Structural investigations of the hemoglobin of the cyanobacterium',
            "PubMed=10903511",
        ),
    ),
]

PRODOC_PARSE_FIXTURES = [
    ("PDOC00000", [], 2758, "*** PROSITE documentation file ***", 0, None, None),
    (
        "PDOC00001",
        [("PS00001", "ASN_GLYCOSYLATION")],
        1123,
        "* N-glycosylation site *",
        5,
        (
            "1",
            "Marshall R.D.",
            '"Glycoproteins."',
            "PubMed=4563441; DOI=10.1146/annurev.bi.41.070172.003325",
        ),
        (
            "5",
            "Miletich J.P., Broze G.J. Jr.",
            '"Beta protein C is not glycosylated at asparagine 329. The rate of',
            "PubMed=1694179",
        ),
    ),
    (
        "PDOC00004",
        [("PS00004", "CAMP_PHOSPHO_SITE")],
        711,
        "* cAMP- and cGMP-dependent protein kinase phosphorylation site *",
        3,
        (
            "1",
            "Fremisco J.R., Glass D.B., Krebs E.G.",
            "J. Biol. Chem. 255:4240-4245(1980).",
            "J. Biol. Chem. 255:4240-4245(1980).",
        ),
        (
            "3",
            "Glass D.B., el-Maghrabi M.R., Pilkis S.J.",
            '"Synthetic peptides corresponding to the site phosphorylated in',
            "PubMed=3005275",
        ),
    ),
    (
        "PDOC60030",
        [("PS60030", "BACTERIOCIN_IIA")],
        2584,
        "* Bacteriocin class IIa family signature *",
        3,
        (
            "1",
            "Ennahar S., Sonomoto K., Ishizaki A.",
            '"Class IIa bacteriocins from lactic acid bacteria: antibacterial',
            "PubMed=16232543",
        ),
        (
            "3",
            "Fimland G., Johnsen L., Dalhus B., Nissen-Meyer J.",
            '"Pediocin-like antimicrobial peptides (class IIa bacteriocins) and',
            "PubMed=16059970; DOI=10.1002/psc.699",
        ),
    ),
]


def _assert_reference(test_case, ref, expected):
    number, authors, cit_first, cit_last = expected
    test_case.assertEqual(ref.number, number)
    test_case.assertEqual(ref.authors, authors)
    if cit_first == "":
        test_case.assertEqual(ref.citation, "")
    else:
        lines = ref.citation.splitlines()
        test_case.assertEqual(lines[0], cit_first)
        test_case.assertEqual(lines[-1], cit_last)


def _assert_prodoc_body(test_case, record, source):
    """Compare the exact body and all ordered reference values with the source."""
    references = re.split(r"^\[([ E0-9][0-9])\] ", source, flags=re.MULTILINE)
    body, *entries = references
    test_case.assertEqual(record.text, body.split("+----", 1)[0])
    test_case.assertEqual(
        [
            (ref.number, " ".join(f"{ref.authors} {ref.citation}".split()))
            for ref in record.references
        ],
        [
            (number.strip(), " ".join(text.split("\n\n", 1)[0].split()))
            for number, text in zip(entries[::2], entries[1::2], strict=True)
        ],
    )


class TestProdocRead(unittest.TestCase):
    """Tests for the Prodoc read function."""

    def test_read_fixtures(self):
        """Read all Prodoc fixture files and verify accession, refs, text, and citations."""
        for (
            filename,
            accession,
            prosite_refs,
            text_len,
            title_line,
            n_refs,
            first_ref,
            last_ref,
        ) in PRODOC_READ_FIXTURES:
            with self.subTest(filename=filename):
                path = support.DATA / "Prosite" / "Doc" / filename
                with path.open() as handle:
                    record = Prodoc.read(handle)
                source = path.read_text().split("{BEGIN}\n", 1)[1].split("{END}", 1)[0]
                _assert_prodoc_body(self, record, source)
                self.assertEqual(record.accession, accession)
                self.assertEqual(record.prosite_refs, prosite_refs)
                self.assertEqual(len(record.text), text_len)
                self.assertEqual(record.text.splitlines()[1], title_line)
                self.assertTrue(record.text.endswith("\n\n"))
                self.assertEqual(len(record.references), n_refs)
                _assert_reference(self, record.references[0], first_ref)
                if last_ref is not None:
                    _assert_reference(self, record.references[-1], last_ref)

    def test_multiline_citation_joined(self):
        """Verify exact multi-line citation formatting on PDOC00100."""
        with open(support.DATA / "Prosite" / "Doc" / "pdoc00100.txt") as handle:
            record = Prodoc.read(handle)
        self.assertEqual(
            record.references[0].citation,
            '"Protein kinases 6. The eukaryotic protein kinase superfamily: kinase\n'
            '(catalytic) domain structure and classification."\n'
            "FASEB J. 9:576-596(1995).\n"
            "PubMed=7768349",
        )


class TestProdocParse(unittest.TestCase):
    """Tests for the Prodoc parse function."""

    def test_parse_pdoc(self):
        """Parse multi-record prosite.excerpt.doc."""
        path = support.DATA / "Prosite" / "Doc" / "prosite.excerpt.doc"
        with path.open() as handle:
            records = list(Prodoc.parse(handle))
        self.assertEqual(len(records), len(PRODOC_PARSE_FIXTURES))
        sources = re.findall(
            r"^\{BEGIN\}\n(.*?)^\{END\}", path.read_text(), re.MULTILINE | re.DOTALL
        )
        for (
            record,
            source,
            (
                accession,
                prosite_refs,
                text_len,
                title_line,
                n_refs,
                first_ref,
                last_ref,
            ),
        ) in zip(records, sources, PRODOC_PARSE_FIXTURES, strict=True):
            with self.subTest(accession=accession):
                _assert_prodoc_body(self, record, source)
                self.assertEqual(record.accession, accession)
                self.assertEqual(record.prosite_refs, prosite_refs)
                self.assertEqual(len(record.text), text_len)
                self.assertEqual(record.text.splitlines()[1], title_line)
                self.assertEqual(len(record.references), n_refs)
                if first_ref is not None:
                    _assert_reference(self, record.references[0], first_ref)
                if last_ref is not None:
                    _assert_reference(self, record.references[-1], last_ref)


class TestProdocErrors(unittest.TestCase):
    def test_bad_reference_line(self):
        """A reference continuation line without indentation raises ValueError."""
        handle = StringIO(
            """\
{PDOC00000}
{PS00000; TEST}
{BEGIN}
Some text.

[ 1] Author A.
not indented
{END}
"""
        )
        with self.assertRaisesRegex(
            ValueError, "I don't understand the reference line"
        ):
            Prodoc.read(handle)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
