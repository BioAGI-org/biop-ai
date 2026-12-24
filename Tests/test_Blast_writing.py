# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Check the text written to BLAST XML and XML2 elements."""

import unittest
from io import BytesIO
from xml.etree import ElementTree

import support

from Bio import Blast


class TestXMLText(unittest.TestCase):
    def records(self, fmt):
        suffix = "_v2" if fmt == "XML2" else ""
        path = support.DATA / "Blast" / f"xml_2900_blastp_001{suffix}.xml"
        with Blast.parse(path) as records:
            return records[:]

    def test_element_text(self):
        """Markup in names and descriptions must remain text in both formats."""
        text = 'A&B <test> "β" ]]> &amp;'
        for fmt in ("XML", "XML2"):
            with self.subTest(fmt=fmt):
                records = self.records(fmt)
                records.db = text
                records.param["filter"] = text
                records[0].query.description = text
                records[0][0].target.description = text
                if fmt == "XML":
                    records.query.description = text
                    tags = (
                        "BlastOutput_db",
                        "Parameters_filter",
                        "BlastOutput_query-def",
                        "Iteration_query-def",
                        "Hit_def",
                    )
                else:
                    records[0][0].target.annotations["sciname"] = text
                    tags = ("db", "filter", "query-title", "title", "sciname")
                stream = BytesIO()
                Blast.write(records, stream, fmt)
                root = ElementTree.fromstring(stream.getvalue())
                for tag in tags:
                    self.assertEqual(root.findtext(f".//{{*}}{tag}"), text, tag)

    def test_reference(self):
        """References can contain adjacent accents and literal entity names."""
        reference = "Éå 東京 &amp; <citation>"
        for fmt in ("XML", "XML2"):
            with self.subTest(fmt=fmt):
                records = self.records(fmt)
                records.reference = reference
                stream = BytesIO()
                Blast.write(records, stream, fmt)
                stream.seek(0)
                with Blast.parse(stream) as copy:
                    self.assertEqual(copy.reference, reference)

    def test_bl2seq_mode(self):
        """The XML2 parser returns the mode as an integer."""
        records = self.records("XML2")
        records.param["bl2seq-mode"] = 2
        stream = BytesIO()
        Blast.write(records, stream, "XML2")
        stream.seek(0)
        with Blast.parse(stream) as copy:
            self.assertEqual(copy.param["bl2seq-mode"], 2)
