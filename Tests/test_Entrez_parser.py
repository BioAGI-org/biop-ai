# Copyright 2008-2010 by Michiel de Hoon.  All rights reserved.
# Revisions copyright 2009-2016 by Peter Cock. All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Testing code for Bio.Entrez parsers."""

import os
import pickle
import unittest
from io import BytesIO
from textwrap import dedent
from unittest.mock import call
from unittest.mock import Mock
from xml.etree import ElementTree as ET
from xml.parsers import expat

import support

from Bio import Entrez
from Bio import StreamModeError
from Bio.Entrez.Parser import NoneElement


class GeneralTests(unittest.TestCase):
    """General tests for Bio.Entrez."""

    def test_closed_file(self):
        """Test parsing closed file fails gracefully."""
        stream = open(support.DATA / "Entrez" / "taxonomy.xml", "rb")
        stream.close()
        self.assertRaises(ValueError, Entrez.read, stream)

    def test_read_bytes_stream(self):
        """Test reading a file opened in binary mode."""
        with open(support.DATA / "Entrez" / "taxonomy.xml", "rb") as stream:
            records = Entrez.read(stream)
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertIn("TaxId", record)
            self.assertIn("ScientificName", record)

    def test_parse_bytes_stream(self):
        """Test parsing a file opened in binary mode."""
        with open(support.DATA / "Entrez" / "taxonomy.xml", "rb") as stream:
            records = Entrez.parse(stream)
            n = 0
            for record in records:
                self.assertIn("TaxId", record)
                self.assertIn("ScientificName", record)
                n += 1
        self.assertEqual(n, 2)

    def test_read_text_file(self):
        """Test reading a file opened in text mode."""
        message = "^the XML file must be opened in binary mode.$"
        with open(support.DATA / "Entrez" / "taxonomy.xml") as stream:
            with self.assertRaisesRegex(StreamModeError, message):
                Entrez.read(stream)

    def test_parse_text_file(self):
        """Test parsing a file opened in text mode."""
        message = "^the XML file must be opened in binary mode.$"
        with open(support.DATA / "Entrez" / "taxonomy.xml") as stream:
            records = Entrez.parse(stream)
            with self.assertRaisesRegex(StreamModeError, message):
                next(records)

    def test_BytesIO(self):
        """Test parsing a BytesIO stream (bytes not string)."""
        with open(support.DATA / "Entrez" / "taxonomy.xml", "rb") as stream:
            data = stream.read()
        stream = BytesIO(data)
        records = Entrez.read(stream)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["ScientificName"], "Canis lupus familiaris")
        self.assertEqual(records[1]["ScientificName"], "Felis catus")
        stream.close()

    def test_pickle(self):
        """Test if records created by the parser can be pickled."""
        directory = support.DATA / "Entrez"
        filenames = os.listdir(directory)
        for filename in sorted(filenames):
            basename, extension = os.path.splitext(filename)
            if extension != ".xml":
                continue
            if filename in (
                "biosample.xml",  # DTD not specified in XML file
                "einfo4.xml",  # XML corrupted
                "journals.xml",  # Missing XML declaration
            ):
                continue
            path = os.path.join(directory, filename)
            with open(path, "rb") as stream:
                if filename in ("epost2.xml", "epost3.xml", "esummary8.xml"):
                    # these include an ErrorElement
                    record = Entrez.read(stream, ignore_errors=True)
                else:
                    record = Entrez.read(stream)
            with BytesIO() as stream:
                pickle.dump(record, stream)
                stream.seek(0)
                pickled_record = pickle.load(stream)
            self.assertEqual(record, pickled_record, filename)


class EInfoTest(unittest.TestCase):
    """Tests for parsing XML output returned by EInfo."""

    def test_list(self):
        """Test parsing database list returned by EInfo."""
        # To create the XML file, use
        # >>> Bio.Entrez.einfo()
        with open(support.DATA / "Entrez" / "einfo1.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(
            record["DbList"],
            [
                "pubmed",
                "protein",
                "nuccore",
                "ipg",
                "nucleotide",
                "structure",
                "genome",
                "annotinfo",
                "assembly",
                "bioproject",
                "biosample",
                "blastdbinfo",
                "books",
                "cdd",
                "clinvar",
                "gap",
                "gapplus",
                "grasp",
                "dbvar",
                "gene",
                "gds",
                "geoprofiles",
                "medgen",
                "mesh",
                "nlmcatalog",
                "omim",
                "orgtrack",
                "pmc",
                "proteinclusters",
                "pcassay",
                "protfam",
                "pccompound",
                "pcsubstance",
                "seqannot",
                "snp",
                "sra",
                "taxonomy",
                "biocollections",
                "gtr",
            ],
        )

    def test_pubmed1(self):
        """Test parsing database info returned by EInfo."""
        # To create the XML file, use
        # >>> Bio.Entrez.einfo(db="pubmed")
        with open(support.DATA / "Entrez" / "einfo2.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(len(record["DbInfo"]), 1)
        self.assertEqual(record["DbInfo"][0]["DbName"], "pubmed")
        self.assertEqual(record["DbInfo"][0]["MenuName"], "PubMed")
        self.assertEqual(
            record["DbInfo"][0]["Description"], "PubMed bibliographic record"
        )
        self.assertEqual(record["DbInfo"][0]["Count"], "39730388")
        self.assertEqual(record["DbInfo"][0]["LastUpdate"], "2025/11/27 06:33")

        self.assertEqual(len(record["DbInfo"][0]["FieldList"]), 50)

        self.assertEqual(record["DbInfo"][0]["FieldList"][0]["Name"], "ALL")
        self.assertEqual(record["DbInfo"][0]["FieldList"][0]["FullName"], "All Fields")
        self.assertEqual(
            record["DbInfo"][0]["FieldList"][0]["Description"],
            "All terms from all searchable fields",
        )

        self.assertEqual(record["DbInfo"][0]["FieldList"][0]["IsNumerical"], "N")
        self.assertEqual(record["DbInfo"][0]["FieldList"][0]["SingleToken"], "N")
        self.assertEqual(record["DbInfo"][0]["FieldList"][0]["Hierarchy"], "N")
        self.assertEqual(record["DbInfo"][0]["FieldList"][0]["IsHidden"], "N")

        self.assertEqual(len(record["DbInfo"][0]["LinkList"]), 57)

        self.assertEqual(record["DbInfo"][0]["LinkList"][0]["Name"], "pubmed_assembly")
        self.assertEqual(record["DbInfo"][0]["LinkList"][0]["Menu"], "Assembly")
        self.assertEqual(
            record["DbInfo"][0]["LinkList"][0]["Description"],
            "Assembly",
        )
        self.assertEqual(record["DbInfo"][0]["LinkList"][0]["DbTo"], "assembly")

        self.assertEqual(
            record["DbInfo"][0]["LinkList"][56]["Name"], "pubmed_taxonomy_entrez"
        )
        self.assertEqual(
            record["DbInfo"][0]["LinkList"][56]["Menu"], "Taxonomy via GenBank"
        )
        self.assertEqual(
            record["DbInfo"][0]["LinkList"][56]["Description"],
            "Related Taxonomy entry computed using other Entrez links",
        )
        self.assertEqual(record["DbInfo"][0]["LinkList"][56]["DbTo"], "taxonomy")

    def test_corrupted(self):
        """Test if corrupted XML is handled correctly."""
        # To create the XML file, use
        # >>> Bio.Entrez.einfo()
        # and manually delete the last couple of lines
        from Bio.Entrez import Parser

        with open(support.DATA / "Entrez" / "einfo4.xml", "rb") as stream:
            self.assertRaises(Parser.CorruptedXMLError, Entrez.read, stream)


class ESearchTest(unittest.TestCase):
    """Tests for parsing XML output returned by ESearch."""

    def test_pubmed1(self):
        """Test parsing XML returned by ESearch from PubMed (first test)."""
        # To create the XML file, use
        # >>> Bio.Entrez.esearch(db="pubmed", term="biopython")
        with open(support.DATA / "Entrez" / "esearch1.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record["Count"], "63")
        self.assertEqual(record["RetMax"], "20")
        self.assertEqual(record["RetStart"], "0")
        self.assertEqual(len(record["IdList"]), 20)
        self.assertEqual(record["IdList"][0], "41282813")
        self.assertEqual(record["IdList"][1], "41148224")
        self.assertEqual(record["IdList"][2], "41011574")
        self.assertEqual(record["IdList"][3], "40959146")
        self.assertEqual(record["IdList"][4], "40937394")
        self.assertEqual(record["IdList"][5], "40657423")
        self.assertEqual(record["IdList"][6], "40651330")
        self.assertEqual(record["IdList"][7], "40572159")
        self.assertEqual(record["IdList"][8], "40160861")
        self.assertEqual(record["IdList"][9], "39883659")
        self.assertEqual(record["IdList"][10], "39882099")
        self.assertEqual(record["IdList"][11], "39717221")
        self.assertEqual(record["IdList"][12], "39546778")
        self.assertEqual(record["IdList"][13], "39507944")
        self.assertEqual(record["IdList"][14], "39445816")
        self.assertEqual(record["IdList"][15], "38808697")
        self.assertEqual(record["IdList"][16], "38650605")
        self.assertEqual(record["IdList"][17], "38365590")
        self.assertEqual(record["IdList"][18], "38235175")
        self.assertEqual(record["IdList"][19], "37810457")
        self.assertEqual(len(record["TranslationSet"]), 0)
        self.assertEqual(record["QueryTranslation"], '"biopython"[All Fields]')

    def test_pubmed2(self):
        """Test parsing XML returned by ESearch from PubMed (second test)."""
        # Search in PubMed for the term cancer for the entrez date from
        # the last 60 days and retrieve the first 100 IDs and translations
        # using the history parameter.
        # To create the XML file, use
        # >>> Bio.Entrez.esearch(db="pubmed", term="cancer", reldate=60,
        #                        datetype="edat", retmax=100, usehistory="y")
        with open(support.DATA / "Entrez" / "esearch2.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record["Count"], "42249")
        self.assertEqual(record["RetMax"], "100")
        self.assertEqual(record["RetStart"], "0")
        self.assertEqual(record["QueryKey"], "1")
        self.assertEqual(record["WebEnv"], "MCID_6927d6e7fee3e90f880ec190")
        self.assertEqual(len(record["IdList"]), 100)
        self.assertEqual(record["IdList"][0], "41297076")
        self.assertEqual(record["IdList"][1], "41297074")
        self.assertEqual(record["IdList"][2], "41297068")
        self.assertEqual(record["IdList"][3], "41297055")
        self.assertEqual(record["IdList"][4], "41297046")
        self.assertEqual(record["IdList"][5], "41297043")
        self.assertEqual(record["IdList"][6], "41297032")
        self.assertEqual(record["IdList"][7], "41297028")
        self.assertEqual(record["IdList"][8], "41297023")
        self.assertEqual(record["IdList"][9], "41297015")
        self.assertEqual(record["IdList"][10], "41297014")
        self.assertEqual(record["IdList"][11], "41296995")
        self.assertEqual(record["IdList"][12], "41296994")
        self.assertEqual(record["IdList"][13], "41296991")
        self.assertEqual(record["IdList"][14], "41296990")
        self.assertEqual(record["IdList"][15], "41296985")
        self.assertEqual(record["IdList"][16], "41296927")
        self.assertEqual(record["IdList"][17], "41296920")
        self.assertEqual(record["IdList"][18], "41296918")
        self.assertEqual(record["IdList"][19], "41296886")
        self.assertEqual(record["IdList"][20], "41296881")
        self.assertEqual(record["IdList"][21], "41296866")
        self.assertEqual(record["IdList"][22], "41296862")
        self.assertEqual(record["IdList"][23], "41296854")
        self.assertEqual(record["IdList"][24], "41296842")
        self.assertEqual(record["IdList"][25], "41296829")
        self.assertEqual(record["IdList"][26], "41296826")
        self.assertEqual(record["IdList"][27], "41296824")
        self.assertEqual(record["IdList"][28], "41296822")
        self.assertEqual(record["IdList"][29], "41296821")
        self.assertEqual(record["IdList"][30], "41296811")
        self.assertEqual(record["IdList"][31], "41296783")
        self.assertEqual(record["IdList"][32], "41296773")
        self.assertEqual(record["IdList"][33], "41296763")
        self.assertEqual(record["IdList"][34], "41296753")
        self.assertEqual(record["IdList"][35], "41296747")
        self.assertEqual(record["IdList"][36], "41296732")
        self.assertEqual(record["IdList"][37], "41296731")
        self.assertEqual(record["IdList"][38], "41296714")
        self.assertEqual(record["IdList"][39], "41296711")
        self.assertEqual(record["IdList"][40], "41296710")
        self.assertEqual(record["IdList"][41], "41296689")
        self.assertEqual(record["IdList"][42], "41296685")
        self.assertEqual(record["IdList"][43], "41296683")
        self.assertEqual(record["IdList"][44], "41296675")
        self.assertEqual(record["IdList"][45], "41296667")
        self.assertEqual(record["IdList"][46], "41296665")
        self.assertEqual(record["IdList"][47], "41296663")
        self.assertEqual(record["IdList"][48], "41296658")
        self.assertEqual(record["IdList"][49], "41296656")
        self.assertEqual(record["IdList"][50], "41296616")
        self.assertEqual(record["IdList"][51], "41296609")
        self.assertEqual(record["IdList"][52], "41296608")
        self.assertEqual(record["IdList"][53], "41296606")
        self.assertEqual(record["IdList"][54], "41296594")
        self.assertEqual(record["IdList"][55], "41296590")
        self.assertEqual(record["IdList"][56], "41296586")
        self.assertEqual(record["IdList"][57], "41296583")
        self.assertEqual(record["IdList"][58], "41296580")
        self.assertEqual(record["IdList"][59], "41296569")
        self.assertEqual(record["IdList"][60], "41296567")
        self.assertEqual(record["IdList"][61], "41296563")
        self.assertEqual(record["IdList"][62], "41296561")
        self.assertEqual(record["IdList"][63], "41296555")
        self.assertEqual(record["IdList"][64], "41296544")
        self.assertEqual(record["IdList"][65], "41296517")
        self.assertEqual(record["IdList"][66], "41296514")
        self.assertEqual(record["IdList"][67], "41296508")
        self.assertEqual(record["IdList"][68], "41296505")
        self.assertEqual(record["IdList"][69], "41296501")
        self.assertEqual(record["IdList"][70], "41296494")
        self.assertEqual(record["IdList"][71], "41296485")
        self.assertEqual(record["IdList"][72], "41296462")
        self.assertEqual(record["IdList"][73], "41296458")
        self.assertEqual(record["IdList"][74], "41296454")
        self.assertEqual(record["IdList"][75], "41296452")
        self.assertEqual(record["IdList"][76], "41296443")
        self.assertEqual(record["IdList"][77], "41296441")
        self.assertEqual(record["IdList"][78], "41296440")
        self.assertEqual(record["IdList"][79], "41296437")
        self.assertEqual(record["IdList"][80], "41296436")
        self.assertEqual(record["IdList"][81], "41296434")
        self.assertEqual(record["IdList"][82], "41296433")
        self.assertEqual(record["IdList"][83], "41296432")
        self.assertEqual(record["IdList"][84], "41296430")
        self.assertEqual(record["IdList"][85], "41296429")
        self.assertEqual(record["IdList"][86], "41296425")
        self.assertEqual(record["IdList"][87], "41296417")
        self.assertEqual(record["IdList"][88], "41296413")
        self.assertEqual(record["IdList"][89], "41296412")
        self.assertEqual(record["IdList"][90], "41296408")
        self.assertEqual(record["IdList"][91], "41296406")
        self.assertEqual(record["IdList"][92], "41296402")
        self.assertEqual(record["IdList"][93], "41296396")
        self.assertEqual(record["IdList"][94], "41296387")
        self.assertEqual(record["IdList"][95], "41296385")
        self.assertEqual(record["IdList"][96], "41296382")
        self.assertEqual(record["IdList"][97], "41296379")
        self.assertEqual(record["IdList"][98], "41296369")
        self.assertEqual(record["IdList"][99], "41296368")
        self.assertEqual(len(record["TranslationSet"]), 1)
        self.assertEqual(record["TranslationSet"][0]["From"], "cancer")
        self.assertEqual(
            record["TranslationSet"][0]["To"],
            '"cancer\'s"[All Fields] OR "cancerated"[All Fields] OR "canceration"[All Fields] OR "cancerization"[All Fields] OR "cancerized"[All Fields] OR "cancerous"[All Fields] OR "neoplasms"[MeSH Terms] OR "neoplasms"[All Fields] OR "cancer"[All Fields] OR "cancers"[All Fields]',
        )
        self.assertEqual(
            record["QueryTranslation"],
            '("cancer s"[All Fields] OR "cancerated"[All Fields] OR "canceration"[All Fields] OR "cancerization"[All Fields] OR "cancerized"[All Fields] OR "cancerous"[All Fields] OR "neoplasms"[MeSH Terms] OR "neoplasms"[All Fields] OR "cancer"[All Fields] OR "cancers"[All Fields]) AND 2025/09/27:2025/11/26[Date - Entry]',
        )

    def test_pubmed3(self):
        """Test parsing XML returned by ESearch from PubMed (third test)."""
        # Search in PubMed for the journal PNAS Volume 97, and retrieve
        # 6 IDs starting at ID 7.
        # To create the XML file, use
        # >>> Bio.Entrez.esearch(db="pubmed", term="PNAS[ta] AND 97[vi]",
        #                        retstart=6, retmax=6)
        with open(support.DATA / "Entrez" / "esearch3.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record["Count"], "2651")
        self.assertEqual(record["RetMax"], "6")
        self.assertEqual(record["RetStart"], "6")
        self.assertEqual(len(record["IdList"]), 6)
        self.assertEqual(record["IdList"][0], "11121077")
        self.assertEqual(record["IdList"][1], "11121076")
        self.assertEqual(record["IdList"][2], "11121075")
        self.assertEqual(record["IdList"][3], "11121074")
        self.assertEqual(record["IdList"][4], "11121073")
        self.assertEqual(record["IdList"][5], "11121072")
        self.assertEqual(len(record["TranslationSet"]), 1)
        self.assertEqual(record["TranslationSet"][0]["From"], "PNAS[ta]")
        self.assertEqual(
            record["TranslationSet"][0]["To"],
            '"Proc Natl Acad Sci U S A"[Journal:__jid7505876]',
        )
        self.assertEqual(
            record["QueryTranslation"],
            '"proc natl acad sci u s a"[Journal] AND "97"[Volume]',
        )

    def test_pmc(self):
        """Test parsing XML returned by ESearch from PubMed Central."""
        # Search in PubMed Central for stem cells in articles with an abstract.
        # To create the XML file, use
        # >>> Bio.Entrez.esearch(db="pmc", term="stem cells AND hasabstract")
        with open(support.DATA / "Entrez" / "esearch5.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record["Count"], "5")
        self.assertEqual(record["RetMax"], "5")
        self.assertEqual(record["RetStart"], "0")
        self.assertEqual(len(record["IdList"]), 5)
        self.assertEqual(record["IdList"][0], "6540636")
        self.assertEqual(record["IdList"][1], "5830998")
        self.assertEqual(record["IdList"][2], "4460425")
        self.assertEqual(record["IdList"][3], "4466840")
        self.assertEqual(record["IdList"][4], "3443459")
        self.assertEqual(len(record["TranslationSet"]), 1)
        self.assertEqual(record["TranslationSet"][0]["From"], "stem cells")
        self.assertEqual(
            record["TranslationSet"][0]["To"],
            '"stem cells"[MeSH Terms] OR ("stem"[All Fields] AND "cells"[All Fields]) OR "stem cells"[All Fields]',
        )
        self.assertEqual(len(record["TranslationStack"]), 11)
        self.assertEqual(
            record["TranslationStack"][0]["Term"], '"stem cells"[MeSH Terms]'
        )
        self.assertEqual(record["TranslationStack"][0]["Field"], "MeSH Terms")
        self.assertEqual(record["TranslationStack"][0]["Count"], "109831")
        self.assertEqual(record["TranslationStack"][0]["Explode"], "Y")
        self.assertEqual(record["TranslationStack"][0].tag, "TermSet")
        self.assertEqual(record["TranslationStack"][1]["Term"], '"stem"[All Fields]')
        self.assertEqual(record["TranslationStack"][1]["Field"], "All Fields")
        self.assertEqual(record["TranslationStack"][1]["Count"], "1528859")
        self.assertEqual(record["TranslationStack"][1]["Explode"], "N")
        self.assertEqual(record["TranslationStack"][1].tag, "TermSet")
        self.assertEqual(
            record["TranslationStack"][2],
            {
                "Term": '"cells"[All Fields]',
                "Field": "All Fields",
                "Count": "5033502",
                "Explode": "N",
            },
        )
        self.assertEqual(record["TranslationStack"][2].tag, "TermSet")
        self.assertEqual(record["TranslationStack"][3], "AND")
        self.assertEqual(record["TranslationStack"][3].tag, "OP")
        self.assertEqual(record["TranslationStack"][4], "GROUP")
        self.assertEqual(record["TranslationStack"][4].tag, "OP")
        self.assertEqual(record["TranslationStack"][5], "OR")
        self.assertEqual(record["TranslationStack"][5].tag, "OP")
        self.assertEqual(
            record["TranslationStack"][6],
            {
                "Term": '"stem cells"[All Fields]',
                "Field": "All Fields",
                "Count": "715386",
                "Explode": "N",
            },
        )
        self.assertEqual(record["TranslationStack"][6].tag, "TermSet")
        self.assertEqual(record["TranslationStack"][7], "OR")
        self.assertEqual(record["TranslationStack"][7].tag, "OP")
        self.assertEqual(record["TranslationStack"][8], "GROUP")
        self.assertEqual(record["TranslationStack"][8].tag, "OP")
        self.assertEqual(
            record["TranslationStack"][9]["Term"], "hasabstract[All Fields]"
        )
        self.assertEqual(record["TranslationStack"][9]["Field"], "All Fields")
        self.assertEqual(record["TranslationStack"][9]["Count"], "83")
        self.assertEqual(record["TranslationStack"][9]["Explode"], "N")
        self.assertEqual(record["TranslationStack"][9].tag, "TermSet")
        self.assertEqual(record["TranslationStack"][10], "AND")
        self.assertEqual(record["TranslationStack"][10].tag, "OP")
        self.assertEqual(
            record["QueryTranslation"],
            '("stem cells"[MeSH Terms] OR ("stem"[All Fields] AND "cells"[All Fields]) OR "stem cells"[All Fields]) AND hasabstract[All Fields]',
        )

    def test_nucleotide(self):
        """Test parsing XML returned by ESearch from the Nucleotide database."""
        # Search in Nucleotide for a property of the sequence,
        # To create the XML file, use
        # >>> Bio.Entrez.esearch(db="nucleotide", term="biomol trna[prop]")
        with open(support.DATA / "Entrez" / "esearch6.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record["Count"], "1018")
        self.assertEqual(record["RetMax"], "20")
        self.assertEqual(record["RetStart"], "0")
        self.assertEqual(len(record["IdList"]), 20)
        self.assertEqual(record["IdList"][0], "3069587804")
        self.assertEqual(record["IdList"][1], "3069587774")
        self.assertEqual(record["IdList"][2], "3069587771")
        self.assertEqual(record["IdList"][3], "3069587741")
        self.assertEqual(record["IdList"][4], "3069402178")
        self.assertEqual(record["IdList"][5], "3069218576")
        self.assertEqual(record["IdList"][6], "2737963026")
        self.assertEqual(record["IdList"][7], "2586967820")
        self.assertEqual(record["IdList"][8], "2274792564")
        self.assertEqual(record["IdList"][9], "2274792563")
        self.assertEqual(record["IdList"][10], "2274792562")
        self.assertEqual(record["IdList"][11], "2274792561")
        self.assertEqual(record["IdList"][12], "2274792560")
        self.assertEqual(record["IdList"][13], "2274792559")
        self.assertEqual(record["IdList"][14], "2274792558")
        self.assertEqual(record["IdList"][15], "2274792557")
        self.assertEqual(record["IdList"][16], "2274792556")
        self.assertEqual(record["IdList"][17], "2274792555")
        self.assertEqual(record["IdList"][18], "2274792554")
        self.assertEqual(record["IdList"][19], "2274792553")
        self.assertEqual(len(record["TranslationSet"]), 0)
        self.assertEqual(record["QueryTranslation"], "biomol trna[prop]")

    def test_protein(self):
        """Test parsing XML returned by ESearch from the Protein database."""
        # Search in Protein for a molecular weight
        # To create the XML file, use
        # >>> Bio.Entrez.esearch(db="protein", term="200020[molecular weight]")
        with open(support.DATA / "Entrez" / "esearch7.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record["Count"], "330")
        self.assertEqual(record["RetMax"], "20")
        self.assertEqual(record["RetStart"], "0")
        self.assertEqual(len(record["IdList"]), 20)
        self.assertEqual(record["IdList"][0], "3108048616")
        self.assertEqual(record["IdList"][1], "3076096315")
        self.assertEqual(record["IdList"][2], "3070972985")
        self.assertEqual(record["IdList"][3], "3070963398")
        self.assertEqual(record["IdList"][4], "3042783758")
        self.assertEqual(record["IdList"][5], "3042778745")
        self.assertEqual(record["IdList"][6], "3042773739")
        self.assertEqual(record["IdList"][7], "3042768843")
        self.assertEqual(record["IdList"][8], "3042764246")
        self.assertEqual(record["IdList"][9], "3042754755")
        self.assertEqual(record["IdList"][10], "3042750053")
        self.assertEqual(record["IdList"][11], "3037813595")
        self.assertEqual(record["IdList"][12], "3032309824")
        self.assertEqual(record["IdList"][13], "1468867753")
        self.assertEqual(record["IdList"][14], "2994907531")
        self.assertEqual(record["IdList"][15], "2994891115")
        self.assertEqual(record["IdList"][16], "2993271659")
        self.assertEqual(record["IdList"][17], "2993266811")
        self.assertEqual(record["IdList"][18], "2993262038")
        self.assertEqual(record["IdList"][19], "2174081062")
        self.assertEqual(len(record["TranslationSet"]), 0)
        self.assertEqual(len(record["TranslationStack"]), 2)
        self.assertEqual(
            record["TranslationStack"][0]["Term"], "000200020[molecular weight]"
        )
        self.assertEqual(record["TranslationStack"][0]["Field"], "molecular weight")
        self.assertEqual(record["TranslationStack"][0]["Count"], "330")
        self.assertEqual(record["TranslationStack"][0]["Explode"], "N")
        self.assertEqual(record["TranslationStack"][0].tag, "TermSet")
        self.assertEqual(record["TranslationStack"][1], "GROUP")
        self.assertEqual(record["TranslationStack"][1].tag, "OP")
        self.assertEqual(record["QueryTranslation"], "000200020[molecular weight]")

    def test_notfound(self):
        """Test parsing XML returned by ESearch when no items were found."""
        # To create the XML file, use
        # >>> Bio.Entrez.esearch(db="protein", term="abcXYZ")
        with open(support.DATA / "Entrez" / "esearch8.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record["Count"], "0")
        self.assertEqual(record["RetMax"], "0")
        self.assertEqual(record["RetStart"], "0")
        self.assertEqual(len(record["IdList"]), 0)
        self.assertEqual(len(record["TranslationSet"]), 0)
        self.assertEqual(record["QueryTranslation"], "(abcXYZ[All Fields])")
        self.assertEqual(len(record["ErrorList"]), 2)
        self.assertIn("PhraseNotFound", record["ErrorList"])
        self.assertIn("FieldNotFound", record["ErrorList"])
        self.assertEqual(len(record["ErrorList"]["PhraseNotFound"]), 1)
        self.assertEqual(len(record["ErrorList"]["FieldNotFound"]), 0)
        self.assertEqual(record["ErrorList"]["PhraseNotFound"][0], "abcXYZ")
        self.assertEqual(len(record["WarningList"]), 3)
        self.assertIn("PhraseIgnored", record["WarningList"])
        self.assertIn("QuotedPhraseNotFound", record["WarningList"])
        self.assertIn("OutputMessage", record["WarningList"])
        self.assertEqual(len(record["WarningList"]["PhraseIgnored"]), 0)
        self.assertEqual(len(record["WarningList"]["QuotedPhraseNotFound"]), 0)
        self.assertEqual(len(record["WarningList"]["OutputMessage"]), 1)
        self.assertEqual(record["WarningList"]["OutputMessage"][0], "No items found.")


class EPostTest(unittest.TestCase):
    """Tests for parsing XML output returned by EPost."""

    # Don't know how to get an InvalidIdList in the XML returned by EPost;
    # unable to test if we are parsing it correctly.
    def test_epost(self):
        """Test parsing XML returned by EPost."""
        # To create the XML file, use
        # >>> Bio.Entrez.epost(db="pubmed", id="11237011")
        with open(support.DATA / "Entrez" / "epost1.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record["QueryKey"], "1")
        self.assertEqual(record["WebEnv"], "MCID_692851c130aec64bed0a8c2a")

    def test_wrong(self):
        """Test parsing XML returned by EPost with incorrect arguments."""
        # To create the XML file, use
        # >>> Bio.Entrez.epost(db="nothing")
        with open(support.DATA / "Entrez" / "epost2.xml", "rb") as stream:
            self.assertRaises(RuntimeError, Entrez.read, stream)
        with open(support.DATA / "Entrez" / "epost2.xml", "rb") as stream:
            record = Entrez.read(stream, ignore_errors=True)
        self.assertEqual(len(record), 1)
        self.assertEqual(len(record.attributes), 0)
        self.assertEqual(record["ERROR"], "Invalid db name specified: nothing")
        self.assertEqual(record["ERROR"].tag, "ERROR")

    def test_invalid(self):
        """Test parsing XML returned by EPost with invalid id (overflow tag)."""
        # To create the XML file, use
        # >>> Bio.Entrez.epost(db="pubmed", id=99999999999999999999999999999999)
        with open(support.DATA / "Entrez" / "epost3.xml", "rb") as stream:
            self.assertRaises(RuntimeError, Entrez.read, stream)
        with open(support.DATA / "Entrez" / "epost3.xml", "rb") as stream:
            record = Entrez.read(stream, ignore_errors=True)
        self.assertEqual(len(record), 1)
        self.assertEqual(len(record.attributes), 0)
        self.assertEqual(
            record["ERROR"],
            "Some IDs have invalid value and were omitted. Maximum ID value 18446744073709551615",
        )
        self.assertEqual(record["ERROR"].tag, "ERROR")
        # Note that the first ERROR element is lost. Strictly speaking, the XML
        # is not consistent with the DTD, which allows only one ERROR element.


class ESummaryTest(unittest.TestCase):
    """Tests for parsing XML output returned by ESummary."""

    # Items have a type, which can be
    # (Integer|Date|String|Structure|List|Flags|Qualifier|Enumerator|Unknown)
    # I don't have an XML file where the type "Flags", "Qualifier",
    # "Enumerator", or "Unknown" is used, so they are not tested here.
    def test_pubmed(self):
        """Test parsing XML returned by ESummary from PubMed."""
        # In PubMed display records for PMIDs 11850928 and 11482001 in
        # xml retrieval mode
        # To create the XML file, use
        # >>> Bio.Entrez.esummary(db="pubmed", id=["11850928","11482001"],
        #                         retmode="xml")
        with open(support.DATA / "Entrez" / "esummary1.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record[0]["Id"], "11850928")
        self.assertEqual(record[0]["PubDate"], "1965 Aug")
        self.assertEqual(record[0]["EPubDate"], "")
        self.assertEqual(record[0]["Source"], "Arch Dermatol")
        self.assertEqual(len(record[0]["AuthorList"]), 2)
        self.assertEqual(record[0]["AuthorList"][0], "LoPresti PJ")
        self.assertEqual(record[0]["AuthorList"][1], "Hambrick GW Jr")
        self.assertEqual(record[0]["LastAuthor"], "Hambrick GW Jr")
        self.assertEqual(
            record[0]["Title"],
            "Zirconium granuloma following treatment of rhus dermatitis.",
        )
        self.assertEqual(record[0]["Volume"], "92")
        self.assertEqual(record[0]["Issue"], "2")
        self.assertEqual(record[0]["Pages"], "188-91")
        self.assertEqual(record[0]["LangList"], ["English"])
        self.assertEqual(record[0]["NlmUniqueID"], "0372433")
        self.assertEqual(record[0]["ISSN"], "0003-987X")
        self.assertEqual(record[0]["ESSN"], "")
        self.assertEqual(len(record[0]["PubTypeList"]), 1)
        self.assertEqual(record[0]["PubTypeList"][0], "Journal Article")
        self.assertEqual(record[0]["RecordStatus"], "PubMed - indexed for MEDLINE")
        self.assertEqual(record[0]["PubStatus"], "ppublish")
        self.assertEqual(len(record[0]["ArticleIds"]), 2)
        self.assertEqual(record[0]["ArticleIds"]["pubmed"], ["11850928"])
        self.assertEqual(record[0]["ArticleIds"]["medline"], [])
        self.assertEqual(len(record[0]["History"]), 3)
        self.assertEqual(record[0]["History"]["pubmed"], ["1965/08/01 00:00"])
        self.assertEqual(record[0]["History"]["medline"], ["2002/03/09 10:01"])
        self.assertEqual(record[0]["History"]["entrez"], "1965/08/01 00:00")
        self.assertEqual(len(record[0]["References"]), 0)
        self.assertEqual(record[0]["HasAbstract"], 1)
        self.assertEqual(record[0]["PmcRefCount"], 0)
        self.assertEqual(record[0]["FullJournalName"], "Archives of dermatology")
        self.assertEqual(record[0]["ELocationID"], "")
        self.assertEqual(record[0]["SO"], "1965 Aug;92(2):188-91")

        self.assertEqual(record[1]["Id"], "11482001")
        self.assertEqual(record[1]["PubDate"], "2001 Jun")
        self.assertEqual(record[1]["EPubDate"], "")
        self.assertEqual(record[1]["Source"], "Adverse Drug React Toxicol Rev")
        self.assertEqual(len(record[1]["AuthorList"]), 3)
        self.assertEqual(record[1]["AuthorList"][0], "Mantle D")
        self.assertEqual(record[1]["AuthorList"][1], "Gok MA")
        self.assertEqual(record[1]["AuthorList"][2], "Lennard TW")
        self.assertEqual(record[1]["LastAuthor"], "Lennard TW")
        self.assertEqual(
            record[1]["Title"],
            "Adverse and beneficial effects of plant extracts on skin and skin disorders.",
        )
        self.assertEqual(record[1]["Volume"], "20")
        self.assertEqual(record[1]["Issue"], "2")
        self.assertEqual(record[1]["Pages"], "89-103")
        self.assertEqual(len(record[1]["LangList"]), 1)
        self.assertEqual(record[1]["LangList"][0], "English")
        self.assertEqual(record[1]["NlmUniqueID"], "9109474")
        self.assertEqual(record[1]["ISSN"], "0964-198X")
        self.assertEqual(record[1]["ESSN"], "")
        self.assertEqual(len(record[1]["PubTypeList"]), 2)
        self.assertEqual(record[1]["PubTypeList"][0], "Journal Article")
        self.assertEqual(record[1]["PubTypeList"][1], "Review")
        self.assertEqual(record[1]["RecordStatus"], "PubMed - indexed for MEDLINE")
        self.assertEqual(record[1]["PubStatus"], "ppublish")
        self.assertEqual(len(record[1]["ArticleIds"]), 2)
        self.assertEqual(record[1]["ArticleIds"]["pubmed"], ["11482001"])
        self.assertEqual(record[1]["ArticleIds"]["medline"], [])
        self.assertEqual(len(record[1]["History"]), 3)
        self.assertEqual(record[1]["History"]["pubmed"], ["2001/08/03 10:00"])
        self.assertEqual(record[1]["History"]["medline"], ["2002/01/23 10:01"])
        self.assertEqual(record[1]["History"]["entrez"], "2001/08/03 10:00")
        self.assertEqual(len(record[1]["References"]), 0)
        self.assertEqual(record[1]["HasAbstract"], 1)
        self.assertEqual(record[1]["PmcRefCount"], 0)
        self.assertEqual(
            record[1]["FullJournalName"],
            "Adverse drug reactions and toxicological reviews",
        )
        self.assertEqual(record[1]["ELocationID"], "")
        self.assertEqual(record[1]["SO"], "2001 Jun;20(2):89-103")

    def test_protein(self):
        """Test parsing XML returned by ESummary from the Protein database."""
        # In Protein display records for GIs 28800982 and 28628843 in xml retrieval mode
        # To create the XML file, use
        # >>> Bio.Entrez.esummary(db="protein", id="28800982,28628843", retmode="xml")
        with open(support.DATA / "Entrez" / "esummary3.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record[0]["Id"], "28800982")
        self.assertEqual(record[0]["Caption"], "AAO47091")
        self.assertEqual(record[0]["Title"], "hemochromatosis, partial [Homo sapiens]")
        self.assertEqual(record[0]["Extra"], "gi|28800982|gb|AAO47091.1|[28800982]")
        self.assertEqual(record[0]["Gi"], 28800982)
        self.assertEqual(record[0]["CreateDate"], "2003/03/03")
        self.assertEqual(record[0]["UpdateDate"], "2016/07/25")
        self.assertEqual(record[0]["Flags"], NoneElement(None, None, None))
        self.assertEqual(record[0]["TaxId"], 9606)
        self.assertEqual(record[0]["Length"], 268)
        self.assertEqual(record[0]["Status"], "live")
        self.assertEqual(record[0]["ReplacedBy"], "")
        self.assertEqual(record[0]["Comment"], "  ")

        self.assertEqual(record[1]["Id"], "28628843")
        self.assertEqual(record[1]["Caption"], "AAO49381")
        self.assertEqual(
            record[1]["Title"], "erythroid associated factor [Homo sapiens]"
        )
        self.assertEqual(
            record[1]["Extra"], "gi|28628843|gb|AAO49381.1|AF485325_1[28628843]"
        )
        self.assertEqual(record[1]["Gi"], 28628843)
        self.assertEqual(record[1]["CreateDate"], "2003/03/02")
        self.assertEqual(record[1]["UpdateDate"], "2003/03/02")
        self.assertEqual(record[1]["Flags"], NoneElement(None, None, None))
        self.assertEqual(record[1]["TaxId"], 9606)
        self.assertEqual(record[1]["Length"], 102)
        self.assertEqual(record[1]["Status"], "live")
        self.assertEqual(record[1]["ReplacedBy"], "")
        self.assertEqual(record[1]["Comment"], "  ")

    def test_nucleotide(self):
        """Test parsing XML returned by ESummary from the Nucleotide database."""
        # In Nucleotide display records for GIs 28864546 and 28800981
        # in xml retrieval mode
        # To create the XML file, use
        # >>> Bio.Entrez.esummary(db="nucleotide", id="28864546,28800981",
        #                         retmode="xml")
        with open(support.DATA / "Entrez" / "esummary4.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record[0]["Id"], "28864546")
        self.assertEqual(record[0]["Caption"], "AY207443")
        self.assertEqual(
            record[0]["Title"],
            "Homo sapiens alpha hemoglobin (HBZP) pseudogene 3' UTR/AluJo repeat breakpoint junction",
        )
        self.assertEqual(record[0]["Extra"], "gi|28864546|gb|AY207443.1|[28864546]")
        self.assertEqual(record[0]["Gi"], 28864546)
        self.assertEqual(record[0]["CreateDate"], "2003/03/05")
        self.assertEqual(record[0]["UpdateDate"], "2003/03/05")
        self.assertEqual(record[0]["Flags"], NoneElement(None, None, None))
        self.assertEqual(record[0]["TaxId"], 9606)
        self.assertEqual(record[0]["Length"], 491)
        self.assertEqual(record[0]["Status"], "live")
        self.assertEqual(record[0]["ReplacedBy"], "")
        self.assertEqual(record[0]["Comment"], "  ")

        self.assertEqual(record[1]["Id"], "28800981")
        self.assertEqual(record[1]["Caption"], "AY205604")
        self.assertEqual(
            record[1]["Title"], "Homo sapiens hemochromatosis (HFE) mRNA, partial cds"
        )
        self.assertEqual(record[1]["Extra"], "gi|28800981|gb|AY205604.1|[28800981]")
        self.assertEqual(record[1]["Gi"], 28800981)
        self.assertEqual(record[1]["CreateDate"], "2003/03/03")
        self.assertEqual(record[1]["UpdateDate"], "2016/07/25")
        self.assertEqual(record[1]["Flags"], NoneElement(None, None, None))
        self.assertEqual(record[1]["TaxId"], 9606)
        self.assertEqual(record[1]["Length"], 860)
        self.assertEqual(record[1]["Status"], "live")
        self.assertEqual(record[1]["ReplacedBy"], "")
        self.assertEqual(record[1]["Comment"], "  ")

    def test_structure(self):
        """Test parsing XML returned by ESummary from the Structure database."""
        # In Nucleotide display records for GIs 28864546 and 28800981
        # in xml retrieval mode
        # To create the XML file, use
        # >>> Bio.Entrez.esummary(db="structure", id=["19923","12120"],
        #                         retmode="xml")
        with open(support.DATA / "Entrez" / "esummary5.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record[0]["Id"], "19923")
        self.assertEqual(record[0]["PdbAcc"], "1L5J")
        self.assertEqual(
            record[0]["PdbDescr"], "CRYSTAL STRUCTURE OF E. COLI ACONITASE B"
        )
        self.assertEqual(record[0]["EC"], "")
        self.assertEqual(record[0]["Resolution"], "2.4")
        self.assertEqual(record[0]["ExpMethod"], "X-ray Diffraction")
        self.assertEqual(record[0]["PdbClass"], "LYASE")
        self.assertEqual(record[0]["PdbDepositDate"], "2002/03/07 00:00")
        self.assertEqual(record[0]["MMDBEntryDate"], "2002/07/11 00:00")
        self.assertEqual(record[0]["OrganismList"], ["Escherichia coli"])
        self.assertEqual(record[0]["LigCode"], "F3S|TRA")
        self.assertEqual(record[0]["LigCount"], "2")
        self.assertEqual(record[0]["ModProteinResCount"], "0")
        self.assertEqual(record[0]["ModDNAResCount"], "0")
        self.assertEqual(record[0]["ModRNAResCount"], "0")
        self.assertEqual(record[0]["ProteinChainCount"], "")
        self.assertEqual(record[0]["DNAChainCount"], "")
        self.assertEqual(record[0]["RNAChainCount"], "")

        self.assertEqual(record[1]["Id"], "12120")
        self.assertEqual(record[1]["PdbAcc"], "1B0K")
        self.assertEqual(
            record[1]["PdbDescr"], "S642A:FLUOROCITRATE COMPLEX OF ACONITASE"
        )
        self.assertEqual(record[1]["EC"], "")
        self.assertEqual(record[1]["Resolution"], "2.5")
        self.assertEqual(record[1]["ExpMethod"], "X-ray Diffraction")
        self.assertEqual(record[1]["PdbClass"], "LYASE")
        self.assertEqual(record[1]["PdbDepositDate"], "1998/11/11 00:00")
        self.assertEqual(record[1]["MMDBEntryDate"], "2000/01/24 00:00")
        self.assertEqual(record[1]["OrganismList"], ["Sus scrofa"])
        self.assertEqual(record[1]["LigCode"], "FLC|O|SF4")
        self.assertEqual(record[1]["LigCount"], "3")
        self.assertEqual(record[1]["ModProteinResCount"], "0")
        self.assertEqual(record[1]["ModDNAResCount"], "0")
        self.assertEqual(record[1]["ModRNAResCount"], "0")
        self.assertEqual(record[1]["ProteinChainCount"], "")
        self.assertEqual(record[1]["DNAChainCount"], "")
        self.assertEqual(record[1]["RNAChainCount"], "")

    def test_taxonomy(self):
        """Test parsing XML returned by ESummary from the Taxonomy database."""
        # In Taxonomy display records for TAXIDs 9913 and 30521 in
        # xml retrieval mode
        # To create the XML file, use
        # >>> Bio.Entrez.esummary(db="taxonomy", id=["9913","30521"],
        #                         retmode="xml")
        with open(support.DATA / "Entrez" / "esummary6.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record[0]["Id"], "9913")
        self.assertEqual(record[0]["Status"], "active")
        self.assertEqual(record[0]["Rank"], "species")
        self.assertEqual(record[0]["Division"], "even-toed ungulates & whales")
        self.assertEqual(record[0]["ScientificName"], "Bos taurus")
        self.assertEqual(record[0]["CommonName"], "domestic cattle")
        self.assertEqual(record[0]["TaxId"], 9913)
        self.assertEqual(record[0]["AkaTaxId"], 0)
        self.assertEqual(record[0]["Genus"], "")
        self.assertEqual(record[0]["Species"], "")
        self.assertEqual(record[0]["Subsp"], "")
        self.assertEqual(record[0]["ModificationDate"], "2024/08/09 00:00")

        self.assertEqual(record[1]["Id"], "30521")
        self.assertEqual(record[1]["Status"], "active")
        self.assertEqual(record[1]["Rank"], "species")
        self.assertEqual(record[1]["Division"], "even-toed ungulates & whales")
        self.assertEqual(record[1]["ScientificName"], "Bos grunniens")
        self.assertEqual(record[1]["CommonName"], "domestic yak")
        self.assertEqual(record[1]["TaxId"], 30521)
        self.assertEqual(record[1]["AkaTaxId"], 0)
        self.assertEqual(record[1]["Genus"], "")
        self.assertEqual(record[1]["Species"], "")
        self.assertEqual(record[1]["Subsp"], "")
        self.assertEqual(record[1]["ModificationDate"], "2020/04/29 00:00")

    def test_wrong(self):
        """Test parsing XML returned by ESummary with incorrect arguments."""
        # To create the XML file, use
        # >>> Bio.Entrez.esummary()
        with open(support.DATA / "Entrez" / "esummary8.xml", "rb") as stream:
            self.assertRaises(RuntimeError, Entrez.read, stream)
        with open(support.DATA / "Entrez" / "esummary8.xml", "rb") as stream:
            record = Entrez.read(stream, ignore_errors=True)
        self.assertEqual(len(record), 1)
        self.assertEqual(len(record.attributes), 0)
        self.assertEqual(record[0], "Neither query_key nor id specified")
        self.assertEqual(record[0].tag, "ERROR")

    def test_integer_none(self):
        """Test parsing ESummary XML where an Integer is not defined."""
        # To create the XML file, use
        # >>> Entrez.esummary(db='pccompound', id='7488')
        with open(support.DATA / "Entrez" / "esummary9.xml", "rb") as stream:
            records = Entrez.read(stream)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["Id"], "7488")
        self.assertEqual(record["CID"], 7488)
        self.assertEqual(record["SourceNameList"], [])
        self.assertEqual(record["SourceIDList"], [])
        self.assertEqual(len(record["SourceCategoryList"]), 8)
        self.assertEqual(record["SourceCategoryList"][0], "Chemical Vendors")
        self.assertEqual(record["SourceCategoryList"][1], "Research and Development")
        self.assertEqual(record["SourceCategoryList"][2], "Curation Efforts")
        self.assertEqual(record["SourceCategoryList"][3], "Governmental Organizations")
        self.assertEqual(record["SourceCategoryList"][4], "Legacy Depositors")
        self.assertEqual(record["SourceCategoryList"][5], "Subscription Services")
        self.assertEqual(record["SourceCategoryList"][6], "Journal Publishers")
        self.assertEqual(record["SourceCategoryList"][7], "NIH Initiatives")
        self.assertEqual(record["CreateDate"], "2005/03/26 00:00")
        self.assertEqual(len(record["SynonymList"]), 77)
        self.assertEqual(record["SynonymList"][0], "Terephthaloyl chloride")
        self.assertEqual(record["SynonymList"][1], "100-20-9")
        self.assertEqual(record["SynonymList"][2], "Terephthaloyl dichloride")
        self.assertEqual(record["SynonymList"][3], "1,4-BENZENEDICARBONYL DICHLORIDE")
        self.assertEqual(record["SynonymList"][4], "Terephthalic acid dichloride")
        self.assertEqual(record["SynonymList"][5], "Terephthalic dichloride")
        self.assertEqual(record["SynonymList"][6], "p-Phthaloyl chloride")
        self.assertEqual(record["SynonymList"][7], "Terephthalic acid chloride")
        self.assertEqual(record["SynonymList"][8], "p-Phthalyl dichloride")
        self.assertEqual(record["SynonymList"][9], "p-Phthaloyl dichloride")
        self.assertEqual(record["SynonymList"][10], "Terephthalyl dichloride")
        self.assertEqual(record["SynonymList"][11], "1,4-Benzenedicarbonyl chloride")
        self.assertEqual(record["SynonymList"][12], "p-Phenylenedicarbonyl dichloride")
        self.assertEqual(record["SynonymList"][13], "benzene-1,4-dicarbonyl chloride")
        self.assertEqual(record["SynonymList"][14], "NSC 41885")
        self.assertEqual(record["SynonymList"][15], "terephthaloylchloride")
        self.assertEqual(record["SynonymList"][16], "UNII-G247CO9608")
        self.assertEqual(record["SynonymList"][17], "HSDB 5332")
        self.assertEqual(record["SynonymList"][18], "EINECS 202-829-5")
        self.assertEqual(record["SynonymList"][19], "BRN 0607796")
        self.assertEqual(record["SynonymList"][20], "LXEJRKJRKIFVNY-UHFFFAOYSA-N")
        self.assertEqual(record["SynonymList"][21], "MFCD00000693")
        self.assertEqual(record["SynonymList"][22], "G247CO9608")
        self.assertEqual(record["SynonymList"][23], "DSSTox_CID_6653")
        self.assertEqual(record["SynonymList"][24], "DSSTox_RID_78175")
        self.assertEqual(record["SynonymList"][25], "DSSTox_GSID_26653")
        self.assertEqual(record["SynonymList"][26], "Q-201791")
        self.assertEqual(record["SynonymList"][27], "Terephthaloyl chloride, 99+%")
        self.assertEqual(record["SynonymList"][28], "CAS-100-20-9")
        self.assertEqual(record["SynonymList"][29], "CCRIS 8626")
        self.assertEqual(record["SynonymList"][30], "p-Phthalyl chloride")
        self.assertEqual(record["SynonymList"][31], "terephthalic chloride")
        self.assertEqual(record["SynonymList"][32], "tere-phthaloyl chloride")
        self.assertEqual(record["SynonymList"][33], "AC1L1OVG")
        self.assertEqual(record["SynonymList"][34], "ACMC-2097nf")
        self.assertEqual(record["SynonymList"][35], "EC 202-829-5")
        self.assertEqual(record["SynonymList"][36], "1,4-Dichloroformyl benzene")
        self.assertEqual(record["SynonymList"][37], "SCHEMBL68148")
        self.assertEqual(
            record["SynonymList"][38], "4-09-00-03318 (Beilstein Handbook Reference)"
        )
        self.assertEqual(record["SynonymList"][39], "KSC174E9T")
        self.assertEqual(record["SynonymList"][40], "CHEMBL1893301")
        self.assertEqual(record["SynonymList"][41], "DTXSID7026653")
        self.assertEqual(record["SynonymList"][42], "KS-00000VAD")
        self.assertEqual(record["SynonymList"][43], "benzene-1,4-dicarbonyl dichloride")
        self.assertEqual(record["SynonymList"][44], "MolPort-003-926-079")
        self.assertEqual(record["SynonymList"][45], "BCP27385")
        self.assertEqual(record["SynonymList"][46], "NSC41885")
        self.assertEqual(record["SynonymList"][47], "Tox21_201899")
        self.assertEqual(record["SynonymList"][48], "Tox21_303166")
        self.assertEqual(record["SynonymList"][49], "ANW-14185")
        self.assertEqual(record["SynonymList"][50], "NSC-41885")
        self.assertEqual(record["SynonymList"][51], "ZINC38141445")
        self.assertEqual(record["SynonymList"][52], "AKOS015890038")
        self.assertEqual(record["SynonymList"][53], "FCH1319904")
        self.assertEqual(record["SynonymList"][54], "MCULE-9481285116")
        self.assertEqual(record["SynonymList"][55], "RP25985")
        self.assertEqual(
            record["SynonymList"][56], "Terephthaloyl chloride, >=99%, flakes"
        )
        self.assertEqual(record["SynonymList"][57], "NCGC00164045-01")
        self.assertEqual(record["SynonymList"][58], "NCGC00164045-02")
        self.assertEqual(record["SynonymList"][59], "NCGC00257127-01")
        self.assertEqual(record["SynonymList"][60], "NCGC00259448-01")
        self.assertEqual(record["SynonymList"][61], "AN-24545")
        self.assertEqual(record["SynonymList"][62], "I764")
        self.assertEqual(record["SynonymList"][63], "KB-10499")
        self.assertEqual(record["SynonymList"][64], "OR315758")
        self.assertEqual(record["SynonymList"][65], "SC-19185")
        self.assertEqual(record["SynonymList"][66], "LS-148753")
        self.assertEqual(record["SynonymList"][67], "RT-000669")
        self.assertEqual(record["SynonymList"][68], "ST51037908")
        self.assertEqual(record["SynonymList"][69], "6804-EP1441224A2")
        self.assertEqual(record["SynonymList"][70], "I01-5090")
        self.assertEqual(
            record["SynonymList"][71],
            "InChI=1/C8H4Cl2O2/c9-7(11)5-1-2-6(4-3-5)8(10)12/h1-4",
        )
        self.assertEqual(record["SynonymList"][72], "106158-15-0")
        self.assertEqual(record["SynonymList"][73], "108454-76-8")
        self.assertEqual(record["SynonymList"][74], "1640987-72-9")
        self.assertEqual(record["SynonymList"][75], "188665-55-6")
        self.assertEqual(record["SynonymList"][76], "1927884-58-9")
        self.assertEqual(len(record["MeSHHeadingList"]), 1)
        self.assertEqual(record["MeSHHeadingList"][0], "terephthaloyl chloride")
        self.assertEqual(len(record["MeSHTermList"]), 5)
        self.assertEqual(record["MeSHTermList"][0], "p-phthaloyl dichloride")
        self.assertEqual(record["MeSHTermList"][1], "terephthaloyl dichloride")
        self.assertEqual(record["MeSHTermList"][2], "1,4-benzenedicarbonyl dichloride")
        self.assertEqual(record["MeSHTermList"][3], "1,4-phthaloyl dichloride")
        self.assertEqual(record["MeSHTermList"][4], "terephthaloyl chloride")
        self.assertEqual(len(record["PharmActionList"]), 0)
        self.assertEqual(record["CommentList"], [])
        self.assertEqual(record["IUPACName"], "benzene-1,4-dicarbonyl chloride")
        self.assertEqual(record["CanonicalSmiles"], "C1=CC(=CC=C1C(=O)Cl)C(=O)Cl")
        self.assertEqual(record["IsomericSmiles"], "C1=CC(=CC=C1C(=O)Cl)C(=O)Cl")
        self.assertEqual(record["RotatableBondCount"], 2)
        self.assertEqual(record["MolecularFormula"], "C8H4Cl2O2")
        self.assertEqual(record["MolecularWeight"], "203.018")
        self.assertEqual(record["TotalFormalCharge"], 0)
        self.assertEqual(record["XLogP"], "4")
        self.assertEqual(record["HydrogenBondDonorCount"], 0)
        self.assertEqual(record["HydrogenBondAcceptorCount"], 2)
        self.assertEqual(record["Complexity"], "173.000")
        self.assertEqual(record["HeavyAtomCount"], 12)
        self.assertEqual(record["AtomChiralCount"], 0)
        self.assertEqual(record["AtomChiralDefCount"], 0)
        self.assertEqual(record["AtomChiralUndefCount"], 0)
        self.assertEqual(record["BondChiralCount"], 0)
        self.assertEqual(record["BondChiralDefCount"], 0)
        self.assertEqual(record["BondChiralUndefCount"], 0)
        self.assertEqual(record["IsotopeAtomCount"], 0)
        self.assertEqual(record["CovalentUnitCount"], 1)
        self.assertEqual(record["TautomerCount"], NoneElement(None, None, None))
        self.assertEqual(record["SubstanceIDList"], [])
        self.assertEqual(record["TPSA"], "34.1")
        self.assertEqual(record["AssaySourceNameList"], [])
        self.assertEqual(record["MinAC"], "")
        self.assertEqual(record["MaxAC"], "")
        self.assertEqual(record["MinTC"], "")
        self.assertEqual(record["MaxTC"], "")
        self.assertEqual(record["ActiveAidCount"], 1)
        self.assertEqual(record["InactiveAidCount"], NoneElement(None, None, None))
        self.assertEqual(record["TotalAidCount"], 243)
        self.assertEqual(record["InChIKey"], "LXEJRKJRKIFVNY-UHFFFAOYSA-N")
        self.assertEqual(
            record["InChI"], "InChI=1S/C8H4Cl2O2/c9-7(11)5-1-2-6(4-3-5)8(10)12/h1-4H"
        )


class ELinkTest(unittest.TestCase):
    def test_elink_fixtures(self):
        """Test parsing XML returned by ELink across elink1.xml through elink8.xml."""
        cases = (
            ("elink1.xml", "pubmed", ["9298984"], 7, 0),
            ("elink2.xml", "nuccore", ["48819", "7140345"], 1, 0),
            ("elink3.xml", "pubmed", ["11812492", "11774222"], 6, 0),
            ("elink4.xml", "pubmed", ["12242737"], 6, 0),
            ("elink5.xml", "pubmed", [], 0, 1),
            ("elink6.xml", "pubmed", [], 0, 2),
            ("elink7.xml", "pubmed", [], 0, 0),
            ("elink8.xml", "pubmed", [], 0, 0),
        )
        for filename, db_from, id_list, n_linksetdb, n_idurlset in cases:
            with self.subTest(filename=filename):
                with open(support.DATA / "Entrez" / filename, "rb") as stream:
                    records = Entrez.read(stream)
                self.assertEqual(len(records), 1)
                rec = records[0]
                self.assertEqual(rec["DbFrom"], db_from)
                self.assertEqual(rec.get("IdList", []), id_list)
                self.assertEqual(len(rec.get("LinkSetDb", [])), n_linksetdb)
                self.assertEqual(
                    len(rec.get("IdUrlList", {}).get("IdUrlSet", [])), n_idurlset
                )

    def test_elink_details(self):
        """Verify LinkSetDb, Link scores, and IdUrlList structure."""
        with open(support.DATA / "Entrez" / "elink1.xml", "rb") as stream:
            rec = Entrez.read(stream)[0]
        first_db = rec["LinkSetDb"][0]
        self.assertEqual(first_db["DbTo"], "pubmed")
        self.assertEqual(first_db["LinkName"], "pubmed_pubmed")
        self.assertGreater(len(first_db["Link"]), 10)
        self.assertIn("Id", first_db["Link"][0])
        with open(support.DATA / "Entrez" / "elink5.xml", "rb") as stream:
            rec5 = Entrez.read(stream)[0]
        url_set = rec5["IdUrlList"]["IdUrlSet"][0]
        self.assertEqual(url_set["Id"], "10611131")
        self.assertGreater(len(url_set["ObjUrl"]), 0)
        self.assertIn("Url", url_set["ObjUrl"][0])

    def test_elink_id_checklists(self):
        for filename in ("elink7.xml", "elink8.xml"):
            with self.subTest(filename=filename):
                path = support.DATA / "Entrez" / filename
                with path.open("rb") as stream:
                    (record,) = Entrez.read(stream)
                checklist = record["IdCheckList"]
                source = ET.parse(path).find("./LinkSet/IdCheckList")
                self.assertEqual(
                    [(str(item), item.attributes) for item in checklist["Id"]],
                    [(item.text, item.attrib) for item in source.findall("Id")],
                )
                self.assertEqual(
                    [
                        (entry["Id"], entry["LinkInfo"])
                        for entry in checklist["IdLinkSet"]
                    ],
                    [
                        (
                            entry.findtext("Id"),
                            [
                                {field.tag: field.text for field in link}
                                for link in entry.findall("LinkInfo")
                            ],
                        )
                        for entry in source.findall("IdLinkSet")
                    ],
                )


class ESpellTest(unittest.TestCase):
    """Tests for parsing XML output returned by ESpell."""

    def test_espell(self):
        """Test parsing XML output returned by ESpell."""
        # Request suggestions for the PubMed search biopythooon
        # To create the XML file, use
        # >>> Bio.Entrez.espell(db="pubmed", term="biopythooon")
        with open(support.DATA / "Entrez" / "espell.xml", "rb") as stream:
            record = Entrez.read(stream)
        self.assertEqual(record["Database"], "pubmed")
        self.assertEqual(record["Query"], "biopythooon")
        self.assertEqual(record["CorrectedQuery"], "biopython")
        self.assertEqual(len(record["SpelledQuery"]), 2)
        self.assertEqual(record["SpelledQuery"][0], "")
        self.assertEqual(record["SpelledQuery"][0].tag, "Original")
        self.assertEqual(record["SpelledQuery"][1], "biopython")
        self.assertEqual(record["SpelledQuery"][1].tag, "Replaced")


class EFetchTest(unittest.TestCase):
    def test_pubmed1(self):
        """Test parsing XML returned by EFetch, PubMed database (pubmed1.xml)."""
        with open(support.DATA / "Entrez" / "pubmed1.xml", "rb") as stream:
            records = Entrez.read(stream)
        self.assertEqual(len(records["PubmedArticle"]), 2)
        self.assertEqual(len(records["PubmedBookArticle"]), 0)
        citation = records["PubmedArticle"][0]["MedlineCitation"]
        self.assertEqual(
            citation.attributes,
            {"Status": "MEDLINE", "Owner": "KIE", "IndexingMethod": "Manual"},
        )
        self.assertEqual(citation["PMID"], "12091962")
        self.assertEqual(citation["PMID"].attributes, {"Version": "1"})
        self.assertEqual(
            citation["DateCompleted"], {"Year": "1991", "Month": "01", "Day": "22"}
        )
        self.assertEqual(
            citation["DateRevised"], {"Year": "2007", "Month": "11", "Day": "15"}
        )
        article = citation["Article"]
        self.assertEqual(
            article["ArticleTitle"],
            "The treatment of AIDS behind the walls of correctional facilities.",
        )
        self.assertEqual(len(article["AuthorList"]), 1)
        self.assertEqual(len(citation["MeshHeadingList"]), 19)

    def test_pubmed2(self):
        """Test parsing XML returned by EFetch, PubMed database (pubmed2.xml)."""
        with open(support.DATA / "Entrez" / "pubmed2.xml", "rb") as stream:
            records = Entrez.read(stream)
        self.assertEqual(len(records["PubmedArticle"]), 2)
        citation = records["PubmedArticle"][0]["MedlineCitation"]
        self.assertEqual(citation["PMID"], "11748933")
        article = citation["Article"]
        self.assertEqual(len(article["AuthorList"]), 8)
        self.assertEqual(len(citation["MeshHeadingList"]), 11)
        self.assertTrue(
            str(article["Abstract"]["AbstractText"][0]).startswith(
                "This study subdivides the cryopreservation procedure"
            )
        )

    def test_pubmed_html_tags(self):
        """Test parsing PubMed XML containing inline HTML tags (pubmed4.xml)."""
        with open(support.DATA / "Entrez" / "pubmed4.xml", "rb") as stream:
            records = Entrez.read(stream)
        citation = records["PubmedArticle"][0]["MedlineCitation"]
        self.assertEqual(citation["PMID"], "27797938")
        article = citation["Article"]
        self.assertEqual(
            article["ArticleTitle"],
            "Leucocyte telomere length, genetic variants at the <i>TERT</i> gene region and risk of pancreatic cancer.",
        )
        abstract = article["Abstract"]["AbstractText"]
        self.assertEqual(len(abstract), 4)
        self.assertEqual(abstract[0].attributes["Label"], "OBJECTIVE")
        self.assertIn("<i>TERT</i>", str(abstract[3]))
        self.assertEqual(len(article["AuthorList"]), 22)
        self.assertEqual(len(citation["MeshHeadingList"]), 21)

    def test_pubmed_html_escaping(self):
        """Test parsing PubMed XML with escape=True (pubmed5.xml)."""
        with open(support.DATA / "Entrez" / "pubmed5.xml", "rb") as stream:
            records = Entrez.read(stream, escape=True)
        article = records["PubmedArticle"][0]
        citation = article["MedlineCitation"]
        self.assertEqual(citation["PMID"], "28775130")
        self.assertEqual(len(article["PubmedData"]["ArticleIdList"]), 5)
        self.assertEqual(len(article["PubmedData"]["History"]), 7)
        abstract = citation["Article"]["Abstract"]["AbstractText"]
        self.assertEqual(len(abstract), 4)
        self.assertEqual(
            abstract[0].attributes,
            {"Label": "OBJECTIVES", "NlmCategory": "OBJECTIVE"},
        )
        self.assertIn("<u>&lt;</u>4.5 mIU/L", str(abstract[1]))
        self.assertIn("p<sub>trend</sub> &lt;0.01", str(abstract[2]))

    def test_pubmed_html_mathml_tags(self):
        """Test parsing PubMed XML with both HTML and MathML tags (pubmed6.xml)."""
        with open(support.DATA / "Entrez" / "pubmed6.xml", "rb") as stream:
            records = Entrez.read(stream)
        citation = records["PubmedArticle"][0]["MedlineCitation"]
        self.assertEqual(citation["PMID"], "30108519")
        article = citation["Article"]
        self.assertIn('<i>Blood Relationship"</i>', str(article["ArticleTitle"]))
        abstract = str(article["Abstract"]["AbstractText"][0])
        self.assertIn("<i>P</i>", abstract)
        self.assertIn("<sub>min</sub>", abstract)
        self.assertIn("<sup>-1</sup>", abstract)
        self.assertIn('<math xmlns="http://www.w3.org/1998/Math/MathML">', abstract)

    def test_pubmed_mathml_tags(self):
        """Test parsing PubMed XML with MathML tags (pubmed7.xml)."""
        with open(support.DATA / "Entrez" / "pubmed7.xml", "rb") as stream:
            records = Entrez.read(stream)
        citation = records["PubmedArticle"][0]["MedlineCitation"]
        self.assertEqual(citation["PMID"], "29963580")
        self.assertEqual(len(citation["Article"]["AuthorList"]), 9)
        abstract = str(citation["Article"]["Abstract"]["AbstractText"][0])
        self.assertIn('<math xmlns="http://www.w3.org/1998/Math/MathML">', abstract)

    def test_pmc(self):
        """Test parsing XML returned by EFetch, PMC database."""
        with open(support.DATA / "Entrez" / "efetch_pmc.xml", "rb") as stream:
            records = Entrez.read(stream)
        self.assertEqual(len(records), 1)
        meta = records[0]["front"]["article-meta"]
        ids = [(str(x), x.attributes["pub-id-type"]) for x in meta["article-id"]]
        self.assertEqual(
            ids,
            [
                ("34527728", "pmid"),
                ("8435807", "pmc"),
                ("10.1183/23120541.50193-2021", "doi"),
                ("50193-2021", "publisher-id"),
            ],
        )
        self.assertIn("body", records[0])

    def test_taxonomy(self):
        """Test parsing XML returned by EFetch, Taxonomy database."""
        with open(support.DATA / "Entrez" / "taxonomy.xml", "rb") as stream:
            records = Entrez.read(stream)
        self.assertEqual(
            [(r["TaxId"], r["ScientificName"], len(r["LineageEx"])) for r in records],
            [
                ("9615", "Canis lupus familiaris", 27),
                ("9685", "Felis catus", 27),
            ],
        )

    def test_nucleotide1(self):
        """Test parsing XML returned by EFetch, Nucleotide database (nucleotide1.xml)."""
        with open(support.DATA / "Entrez" / "nucleotide1.xml", "rb") as stream:
            records = Entrez.read(stream)
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["GBSeq_locus"], "X60065")
        self.assertEqual(rec["GBSeq_length"], "1136")
        self.assertEqual(rec["GBSeq_primary-accession"], "X60065")
        self.assertEqual(len(rec["GBSeq_feature-table"]), 7)
        self.assertEqual(len(rec["GBSeq_references"]), 2)
        self.assertEqual(len(rec["GBSeq_sequence"]), 1136)

    def test_nucleotide2(self):
        """Read both TSeqSet records, including the sequence type attribute."""
        path = support.DATA / "Entrez" / "nucleotide2.xml"
        with path.open("rb") as stream:
            records = Entrez.read(stream)
        self.assertEqual(
            [record["TSeq_accver"] for record in records], ["X60065.1", "CAA42669.1"]
        )
        for record, source in zip(records, ET.parse(path).getroot(), strict=True):
            with self.subTest(accession=record["TSeq_accver"]):
                self.assertEqual(
                    record, {field.tag: field.text or "" for field in source}
                )
                self.assertEqual(record["TSeq_seqtype"].attributes, source[0].attrib)
                self.assertEqual(
                    len(record["TSeq_sequence"]), int(record["TSeq_length"])
                )

    def test_protein(self):
        """Test parsing XML returned by EFetch, Protein database."""
        with open(support.DATA / "Entrez" / "protein.xml", "rb") as stream:
            records = Entrez.read(stream)
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["GBSeq_locus"], "CAA35997")
        self.assertEqual(rec["GBSeq_length"], "100")
        self.assertEqual(rec["GBSeq_primary-accession"], "CAA35997")
        self.assertEqual(len(rec["GBSeq_feature-table"]), 4)
        self.assertEqual(len(rec["GBSeq_references"]), 2)
        self.assertEqual(len(rec["GBSeq_sequence"]), 100)

    def test_efetch_schemas(self):
        """Test parsing XML using Schemas."""
        # To create the XML file,use
        # >>> Bio.Entrez.efetch("protein", id="783730874", rettype="ipg", retmode="xml")
        with open(support.DATA / "Entrez" / "efetch_schemas.xml", "rb") as stream:
            records = Entrez.read(stream)
        self.assertEqual(len(records), 1)
        record = records["IPGReport"]
        self.assertEqual(len(record.attributes), 2)
        self.assertEqual(record.attributes["product_acc"], "KJV04014.1")
        self.assertEqual(record.attributes["ipg"], "79092155")
        self.assertEqual(len(record), 3)
        self.assertEqual(record["Product"], "")
        self.assertEqual(record["Product"].attributes["kingdom"], "Bacteria")
        self.assertEqual(record["Product"].attributes["slen"], "513")
        self.assertEqual(
            record["Product"].attributes["name"],
            "methylmalonate-semialdehyde dehydrogenase (CoA acylating)",
        )
        self.assertEqual(record["Product"].attributes["org"], "Rhodococcus sp. PML026")
        self.assertEqual(record["Product"].attributes["kingdom_taxid"], "2")
        self.assertEqual(record["Product"].attributes["accver"], "WP_045840896.1")
        self.assertEqual(record["Product"].attributes["taxid"], "1356405")
        self.assertEqual(len(record["ProteinList"]), 2)
        protein = record["ProteinList"][0]
        self.assertEqual(protein.tag, "Protein")
        self.assertEqual(protein.attributes["accver"], "KJV04014.1")
        self.assertEqual(protein.attributes["kingdom"], "Bacteria")
        self.assertEqual(protein.attributes["kingdom_taxid"], "2")
        self.assertEqual(
            protein.attributes["name"],
            "methylmalonic acid semialdehyde dehydrogenase mmsa",
        )
        self.assertEqual(protein.attributes["org"], "Rhodococcus sp. PML026")
        self.assertEqual(protein.attributes["priority"], "0")
        self.assertEqual(protein.attributes["source"], "INSDC")
        self.assertEqual(protein.attributes["taxid"], "1356405")
        self.assertEqual(len(protein), 1)
        self.assertEqual(protein["CDSList"].tag, "CDSList")
        self.assertEqual(protein["CDSList"].attributes, {})
        self.assertEqual(len(protein["CDSList"]), 2)
        self.assertEqual(protein["CDSList"][0], "")
        self.assertEqual(protein["CDSList"][0].attributes["kingdom"], "Bacteria")
        self.assertEqual(
            protein["CDSList"][0].attributes["assembly"], "GCA_000963615.1"
        )
        self.assertEqual(protein["CDSList"][0].attributes["start"], "264437")
        self.assertEqual(protein["CDSList"][0].attributes["stop"], "265978")
        self.assertEqual(protein["CDSList"][0].attributes["taxid"], "1356405")
        self.assertEqual(protein["CDSList"][0].attributes["strain"], "PML026")
        self.assertEqual(
            protein["CDSList"][0].attributes["org"], "Rhodococcus sp. PML026"
        )
        self.assertEqual(protein["CDSList"][0].attributes["kingdom_taxid"], "2")
        self.assertEqual(protein["CDSList"][0].attributes["accver"], "JZIS01000004.1")
        self.assertEqual(protein["CDSList"][0].attributes["strand"], "-")
        self.assertEqual(protein["CDSList"][1], "")
        self.assertEqual(protein["CDSList"][1].attributes["kingdom"], "Bacteria")
        self.assertEqual(
            protein["CDSList"][1].attributes["assembly"], "GCA_000963615.1"
        )
        self.assertEqual(protein["CDSList"][1].attributes["start"], "264437")
        self.assertEqual(protein["CDSList"][1].attributes["stop"], "265978")
        self.assertEqual(protein["CDSList"][1].attributes["taxid"], "1356405")
        self.assertEqual(protein["CDSList"][1].attributes["strain"], "PML026")
        self.assertEqual(
            protein["CDSList"][1].attributes["org"], "Rhodococcus sp. PML026"
        )
        self.assertEqual(protein["CDSList"][1].attributes["kingdom_taxid"], "2")
        self.assertEqual(protein["CDSList"][1].attributes["accver"], "KQ031368.1")
        self.assertEqual(protein["CDSList"][1].attributes["strand"], "-")
        protein = record["ProteinList"][1]
        self.assertEqual(protein.attributes["accver"], "WP_045840896.1")
        self.assertEqual(protein.attributes["source"], "RefSeq")
        self.assertEqual(
            protein.attributes["name"],
            "methylmalonate-semialdehyde dehydrogenase (CoA acylating)",
        )
        self.assertEqual(protein.attributes["taxid"], "1356405")
        self.assertEqual(protein.attributes["org"], "Rhodococcus sp. PML026")
        self.assertEqual(protein.attributes["kingdom_taxid"], "2")
        self.assertEqual(protein.attributes["kingdom"], "Bacteria")
        self.assertEqual(protein.attributes["priority"], "1")
        self.assertEqual(len(protein), 1)
        self.assertEqual(protein["CDSList"].tag, "CDSList")
        self.assertEqual(protein["CDSList"].attributes, {})
        self.assertEqual(len(protein["CDSList"]), 1)
        self.assertEqual(
            protein["CDSList"][0].attributes["assembly"], "GCF_000963615.1"
        )
        self.assertEqual(protein["CDSList"][0].attributes["start"], "264437")
        self.assertEqual(protein["CDSList"][0].attributes["stop"], "265978")
        self.assertEqual(protein["CDSList"][0].attributes["taxid"], "1356405")
        self.assertEqual(protein["CDSList"][0].attributes["strain"], "PML026")
        self.assertEqual(
            protein["CDSList"][0].attributes["org"], "Rhodococcus sp. PML026"
        )
        self.assertEqual(protein["CDSList"][0].attributes["kingdom_taxid"], "2")
        self.assertEqual(protein["CDSList"][0].attributes["accver"], "NZ_KQ031368.1")
        self.assertEqual(protein["CDSList"][0].attributes["strand"], "-")
        self.assertEqual(record["Statistics"], "")
        self.assertEqual(record["Statistics"].attributes["assmb_count"], "2")
        self.assertEqual(record["Statistics"].attributes["nuc_count"], "3")
        self.assertEqual(record["Statistics"].attributes["prot_count"], "2")

    def test_genbank(self):
        """Test error handling when presented with GenBank non-XML data."""
        # Access the nucleotide database using efetch, but return the data
        # in GenBank format.
        # To create the GenBank file, use
        # >>> Bio.Entrez.efetch(db='nucleotide', id='NT_019265', rettype='gb')
        from Bio.Entrez import Parser

        with open(support.DATA / "GenBank" / "NT_019265.gb", "rb") as stream:
            self.assertRaises(Parser.NotXMLError, Entrez.read, stream)
        with open(support.DATA / "GenBank" / "NT_019265.gb", "rb") as stream:
            iterator = Entrez.parse(stream)
            self.assertRaises(Parser.NotXMLError, next, iterator)

    def test_fasta(self):
        """Test error handling when presented with Fasta non-XML data."""
        from Bio.Entrez import Parser

        with open(support.DATA / "Fasta" / "wisteria.nu", "rb") as stream:
            self.assertRaises(Parser.NotXMLError, Entrez.read, stream)
        with open(support.DATA / "Fasta" / "wisteria.nu", "rb") as stream:
            iterator = Entrez.parse(stream)
            self.assertRaises(Parser.NotXMLError, next, iterator)

    def test_pubmed_html(self):
        """Test error handling when presented with HTML (so XML-like) data."""
        # To create the HTML file, use
        # >>> Bio.Entrez.efetch(db="pubmed", id="19304878")
        from Bio.Entrez import Parser

        with open(support.DATA / "Entrez" / "pubmed3.html", "rb") as stream:
            self.assertRaises(Parser.NotXMLError, Entrez.read, stream)
        # Test if the error is also raised with Entrez.parse
        with open(support.DATA / "Entrez" / "pubmed3.html", "rb") as stream:
            records = Entrez.parse(stream)
            self.assertRaises(Parser.NotXMLError, next, records)

    def test_xml_without_declaration(self):
        """Test error handling for a missing XML declaration."""
        # To create the XML file, use
        # >>> Bio.Entrez.efetch(db="journals",id="2830,6011,7473",retmode='xml')
        from Bio.Entrez import Parser

        with open(support.DATA / "Entrez" / "journals.xml", "rb") as stream:
            self.assertRaises(Parser.NotXMLError, Entrez.read, stream)
        # Test if the error is also raised with Entrez.parse
        with open(support.DATA / "Entrez" / "journals.xml", "rb") as stream:
            records = Entrez.parse(stream)
            self.assertRaises(Parser.NotXMLError, next, records)

    def test_xml_without_definition(self):
        """Test error handling for a missing DTD or XML Schema."""
        # To create the XML file, use
        # >>> Bio.Entrez.efetch(db="biosample", id="3502652", rettype="xml")
        with open(support.DATA / "Entrez" / "biosample.xml", "rb") as stream:
            self.assertRaises(ValueError, Entrez.read, stream)
        # Test if the error is also raised with Entrez.parse
        with open(support.DATA / "Entrez" / "biosample.xml", "rb") as stream:
            records = Entrez.parse(stream)
            self.assertRaises(ValueError, next, records)

    def test_truncated_xml(self):
        """Test error handling for a truncated XML declaration."""
        from io import BytesIO

        from Bio.Entrez.Parser import CorruptedXMLError

        truncated_xml = b"""<?xml version="1.0" encoding="UTF-8"  ?>
<!DOCTYPE GBSet PUBLIC "-//NCBI//NCBI GBSeq/EN" "https://www.ncbi.nlm.nih.gov/dtd/NCBI_GBSeq.dtd">
<GBSet>
  <GBSeq>

    <GBSeq_locus>
        """
        stream = BytesIO()
        stream.write(truncated_xml)
        stream.seek(0)
        records = Entrez.parse(stream)
        self.assertRaises(CorruptedXMLError, next, records)


class UrlSecurityCheckTest(unittest.TestCase):
    """Test for DTD and XSL URL validation."""

    def test_continued_url_security_checking(self):
        content = dedent(
            """\
                <?xml version="1.0" encoding="UTF-8"?>
                <!DOCTYPE BlastOutput PUBLIC "-//NCBI//NCBI BlastOutput/EN" "https://www.ncbi.nlm.nih.gov/dtd/NCBI_BlastOutput.dtd">
                <IPGReportSet xmlns:xsi="https://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="https://host.invalid/404.dtd" />
                <!--                                                                                                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^ -->
            """
        ).encode("utf-8")

        handler = Entrez.Parser.DataHandler(
            validate=True, escape=False, ignore_errors=False
        )
        handler.verify_security = Mock(side_effect=handler.verify_security)

        with self.assertRaises(ValueError) as caught:
            handler.read(BytesIO(content))

        self.assertIn("Expected secure URL to NCBI", caught.exception.args[0])
        self.assertEqual(
            handler.verify_security.call_args_list,
            [
                call(
                    "https://www.ncbi.nlm.nih.gov/dtd/NCBI_BlastOutput.dtd",
                    verify_hostname=True,
                ),
                call(
                    "https://www.ncbi.nlm.nih.gov/dtd/NCBI_Entity.mod.dtd",
                    verify_hostname=False,
                ),
                call(
                    "https://www.ncbi.nlm.nih.gov/dtd/NCBI_BlastOutput.mod.dtd",
                    verify_hostname=False,
                ),
                call("https://host.invalid/404.dtd"),
            ],
        )


class MalformedInputTest(unittest.TestCase):
    """Malformed XML, DTDs and XML Schemas raise ValueError.

    These were asserts, so under python -O the checks vanished.
    """

    esummary_header = (
        b'<?xml version="1.0" encoding="UTF-8" ?>\n'
        b'<!DOCTYPE eSummaryResult PUBLIC "-//NLM//DTD esummary v1 20041029//EN"'
        b' "https://eutils.ncbi.nlm.nih.gov/eutils/dtd/20041029/esummary-v1.dtd">\n'
    )

    def new_handler(self):
        return Entrez.Parser.DataHandler(
            validate=True, escape=False, ignore_errors=False
        )

    def test_wrong_mathml_namespace(self):
        with open(support.DATA / "Entrez" / "pubmed6.xml", "rb") as stream:
            data = stream.read()
        data = data.replace(
            b'xmlns:mml="http://www.w3.org/1998/Math/MathML"',
            b'xmlns:mml="http://example.org/MathML"',
        )
        with self.assertRaisesRegex(ValueError, "for prefix 'mml'"):
            Entrez.read(BytesIO(data))

    def test_string_item_inside_integer_item(self):
        data = self.esummary_header + (
            b"<eSummaryResult><DocSum><Id>1</Id>"
            b'<Item Name="Count" Type="Integer">'
            b'<Item Name="Source" Type="String">x</Item>'
            b"</Item></DocSum></eSummaryResult>"
        )
        with self.assertRaisesRegex(ValueError, "inside an Integer Item"):
            Entrez.read(BytesIO(data))

    def test_string_element_inside_integer_item(self):
        data = self.esummary_header + (
            b"<eSummaryResult><DocSum><Id>1</Id>"
            b'<Item Name="Count" Type="Integer"><Id>2</Id></Item>'
            b"</DocSum></eSummaryResult>"
        )
        with self.assertRaisesRegex(ValueError, "Found element 'Id' inside"):
            Entrez.read(BytesIO(data))

    def test_unexpected_xml_schema(self):
        schema = (
            '<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">'
            '<xs:element name="Thing"><xs:simpleType/></xs:element>'
            "</xs:schema>"
        )
        with self.assertRaisesRegex(ValueError, "Expected xs:complexType"):
            self.new_handler().parse_xsd(ET.fromstring(schema))

    def test_unsupported_dtd_content_model(self):
        name = (expat.model.XML_CTYPE_NAME, expat.model.XML_CQUANT_NONE)
        optional_name = (expat.model.XML_CTYPE_NAME, expat.model.XML_CQUANT_OPT)
        # <!ELEMENT Thing (A, B)*>
        model = (
            expat.model.XML_CTYPE_SEQ,
            expat.model.XML_CQUANT_REP,
            None,
            ((*name, "A", ()), (*name, "B", ())),
        )
        with self.assertRaisesRegex(ValueError, "repeated with '\\+'"):
            self.new_handler().elementDecl("Thing", model)
        # <!ELEMENT Thing (A?, B)+>
        model = (
            expat.model.XML_CTYPE_SEQ,
            expat.model.XML_CQUANT_PLUS,
            None,
            ((*optional_name, "A", ()), (*name, "B", ())),
        )
        with self.assertRaisesRegex(ValueError, "expected A exactly once"):
            self.new_handler().elementDecl("Thing", model)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
