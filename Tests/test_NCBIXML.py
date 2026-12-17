# Copyright 2005 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Test the NCBI XML parser."""

import io
import os
import subprocess
import sys
import unittest
import warnings
from unittest import mock
from xml.etree import ElementTree

import support

import Bio
from Bio import _xml
from Bio import BiopythonParserWarning
from Bio.Blast import NCBIXML


class TestNCBIXML(unittest.TestCase):
    """Tests for the NCBI XML parser."""

    # Each entry:
    # (filename, n_records, application, version, database, query_id,
    #  alns_per_rec, hsps_per_rec, sample)
    # where sample = (rec_idx, title_prefix, length, n_hsps, score, expect, q_prefix, s_prefix)
    FILES = (
        (
            "xml_2212L_blastp_001.xml",
            1,
            "BLASTP",
            "2.2.12",
            "nr",
            "gi|49176427|ref|NP_418280.3|",
            [212],
            [212],
            (
                0,
                "gi|49176427|ref|NP_418280.3| component o",
                103,
                1,
                469.0,
                4.20576e-46,
                "MRLCLIIIYHRGTCMGGISIWQXXX",
                "MRLCLIIIYHRGTCMGGISIWQLLI",
            ),
        ),
        (
            "xml_2212L_blastn_001.xml",
            1,
            "BLASTN",
            "2.2.12",
            "nr",
            "gi|1348916|gb|G26684.1|G26684",
            [2],
            [2],
            (
                0,
                "gi|9950606|gb|AE004854.1| Pseudomonas ae",
                11884,
                1,
                19.0,
                1.0598,
                "CAGGCCAGCGACTTCTGGG",
                "CAGGCCAGCGACTTCTGGG",
            ),
        ),
        (
            "xml_2212L_blastx_001.xml",
            1,
            "BLASTX",
            "2.2.12",
            "nr",
            "gi|1347369|gb|G25137.1|G25137",
            [78],
            [84],
            (
                0,
                "gi|12654095|gb|AAH00859.1| Unknown (prot",
                319,
                1,
                630.0,
                1.69599e-64,
                "DLQLLIKAVNLFPAGTNSRWEVIAN",
                "DLQLLIKAVNLFPAGTNSRWEVIAN",
            ),
        ),
        (
            "xml_2212L_tblastn_001.xml",
            1,
            "TBLASTN",
            "2.2.12",
            "nr",
            "gi|729325|sp|P39483|DHG2_BACME",
            [100],
            [127],
            (
                0,
                "gi|58264321|ref|XM_569317.1| Filobasidie",
                904,
                1,
                373.0,
                1.46834e-35,
                "LKDKVVVVTGGSKGLGRAMAVRFGQ",
                "LQGKVVAITGCSTGIGRAIAIGAAK",
            ),
        ),
        (
            "xml_2212L_tblastx_001.xml",
            1,
            "TBLASTX",
            "2.2.12",
            "nr",
            "gi|1348853|gb|G26621.1|G26621",
            [10],
            [102],
            (
                0,
                "gi|18072170|gb|AC010333.7| Homo sapiens ",
                159870,
                13,
                661.0,
                5.29552e-90,
                "ECXFIMLYIFPARIWST*VICPPEQ",
                "ECCFIMLYIFPARIWST*VICPPEQ",
            ),
        ),
        (
            "xml_2218_blastp_001.xml",
            1,
            "BLASTP",
            "2.2.18+",
            "nr",
            "31493",
            [10],
            [14],
            (
                0,
                "gi|151942244|gb|EDN60600.1| cytosolic ir",
                330,
                1,
                74.0,
                0.0185319,
                "AWNKDRTQIAICPNNHEVHIYE--K",
                "AWSNDGYYLATCSRDKSVWIWETDE",
            ),
        ),
        (
            "xml_2218_blastp_002.xml",
            2,
            "BLASTP",
            "2.2.18+",
            "gpipe/9606/Previous/protein",
            "gi|585505|sp|Q08386|MOPB_RHOCA",
            [0, 0],
            [0, 0],
            None,
        ),
        (
            "xml_2218L_blastp_001.xml",
            1,
            "BLASTP",
            "2.2.18",
            "/Users/pjcock/Downloads/Software/blast-2.2.18/data/nr",
            "lcl|1_0",
            [0],
            [0],
            None,
        ),
        (
            "xml_2222_blastx_001.xml",
            7,
            "BLASTX",
            "2.2.22+",
            "nr",
            "1",
            [1, 10, 0, 10, 10, 10, 10],
            [1, 20, 0, 10, 11, 10, 10],
            (
                0,
                "gi|149390769|gb|ABR25402.1| unknown [Ory",
                26,
                1,
                129.0,
                1.83262460293058e-05,
                "HMLVSKIKPCMCKYEQIQTVKLRMA",
                "HMLVSKIKPCMCKYELIRTVKLRMA",
            ),
        ),
        (
            "xml_2222_blastp_001.xml",
            4,
            "BLASTP",
            "2.2.22+",
            "nr",
            "1",
            [10, 10, 10, 10],
            [10, 10, 10, 10],
            (
                0,
                "gi|3298468|dbj|BAA31520.1| SAMIPF [Aster",
                107,
                1,
                520.0,
                1.77242652875017e-51,
                "GGHVNPAVTFGAFVGGNITLLRGIV",
                "GGHVNPAVTFGAFVGGNITLLRGIV",
            ),
        ),
        (
            "xml_2218L_rpsblast_001.xml",
            3,
            "BLASTP",
            "2.2.18",
            "/opt/BlastDBs/nr",
            "lcl|QUERY",
            [11, 19, 9],
            [11, 19, 9],
            (
                0,
                "gi|75750454|ref|YP_319893.1| hypothetica",
                131,
                1,
                680.0,
                4.72196e-70,
                "MAKYEPKKGDYAGGAVKILDMFENG",
                "MAKYEPKKGDYAGGAVKILDMFENG",
            ),
        ),
        (
            "xml_2900_blastp_001.xml",
            1,
            "BLASTP",
            "2.9.0+",
            "nr",
            "NP_418280.3",
            [10],
            [10],
            (
                0,
                "gi|447157535|ref|WP_001234791.1| MULTISP",
                103,
                1,
                532.0,
                1.71849e-68,
                "MRLCLIIIYHRGTCMGGISIWQLLI",
                "MRLCLIIIYHRGTCMGGISIWQLLI",
            ),
        ),
        (
            "xml_2900_blastp_001_v2.xml",
            1,
            "BLASTP",
            "2.9.0+",
            "nr",
            "NP_418280.3",
            [10],
            [10],
            (
                0,
                "gi|447157535|ref|WP_001234791.1| MULTISP",
                103,
                1,
                532.0,
                1.71849e-68,
                "MRLCLIIIYHRGTCMGGISIWQLLI",
                "MRLCLIIIYHRGTCMGGISIWQLLI",
            ),
        ),
        (
            "xml_2900_blastn_001.xml",
            1,
            "BLASTN",
            "2.9.0+",
            "GPIPE/10090/current/all_top_level GPIPE/10090/current/rna",
            "G26684.1",
            [10],
            [14],
            (
                0,
                "gi|372099107|ref|NC_000069.6| Mus muscul",
                160039680,
                1,
                44.0,
                0.375311,
                "GAATCCTAGAGGCTTGATTGGCCCA",
                "GAATCCTAGAGGCTGGACTGGCCCT",
            ),
        ),
        (
            "xml_2900_blastn_001_v2.xml",
            1,
            "BLASTN",
            "2.9.0+",
            "GPIPE/10090/current/all_top_level GPIPE/10090/current/rna",
            "G26684.1",
            [10],
            [14],
            (
                0,
                "gi|372099107|ref|NC_000069.6| Mus muscul",
                160039680,
                1,
                44.0,
                0.375311,
                "GAATCCTAGAGGCTTGATTGGCCCA",
                "GAATCCTAGAGGCTGGACTGGCCCT",
            ),
        ),
        (
            "xml_2900_blastx_001.xml",
            1,
            "BLASTX",
            "2.9.0+",
            "nr",
            "AI021773.1",
            [10],
            [10],
            (
                0,
                "gi|1530504495|emb|VDM03167.1| unnamed pr",
                132,
                1,
                408.0,
                8.11609e-49,
                "MADEEVQALVVDNGSGMCKAGIRW*",
                "MADEEVQALVVDNGSGMCKAGFAGD",
            ),
        ),
        (
            "xml_2900_blastx_001_v2.xml",
            1,
            "BLASTX",
            "2.9.0+",
            "nr",
            "AI021773.1",
            [10],
            [10],
            (
                0,
                "gi|1530504495|emb|VDM03167.1| unnamed pr",
                132,
                1,
                408.0,
                8.11609e-49,
                "MADEEVQALVVDNGSGMCKAGIRW*",
                "MADEEVQALVVDNGSGMCKAGFAGD",
            ),
        ),
        (
            "xml_2900_tblastn_001.xml",
            1,
            "TBLASTN",
            "2.9.0+",
            "nr",
            "CAJ99216.1",
            [10],
            [10],
            (
                0,
                "gi|109713861|emb|AM260522.1| Helicobacte",
                1553927,
                1,
                1228.0,
                8.53508e-152,
                "MTKIAMANFKSAMPIFKSHAYLKEL",
                "MTKIAMANFKSAMPIFKSHAYLKEL",
            ),
        ),
        (
            "xml_2900_tblastn_001_v2.xml",
            1,
            "TBLASTN",
            "2.9.0+",
            "nr",
            "CAJ99216.1",
            [10],
            [10],
            (
                0,
                "gi|109713861|emb|AM260522.1| Helicobacte",
                1553927,
                1,
                1228.0,
                8.53508e-152,
                "MTKIAMANFKSAMPIFKSHAYLKEL",
                "MTKIAMANFKSAMPIFKSHAYLKEL",
            ),
        ),
        (
            "xml_2900_tblastx_001.xml",
            1,
            "TBLASTX",
            "2.9.0+",
            "nr",
            "AI021773.1",
            [10],
            [125],
            (
                0,
                "gi|1580143357|ref|XM_012666578.2| PREDIC",
                2403,
                12,
                325.0,
                7.79607e-61,
                "GSKDSYVGDEAQSKRGILTLKYPIE",
                "GQKDSYVGDEAQSKRGILTLKYPIE",
            ),
        ),
        (
            "xml_2900_tblastx_001_v2.xml",
            1,
            "TBLASTX",
            "2.9.0+",
            "nr",
            "AI021773.1",
            [10],
            [125],
            (
                0,
                "gi|1580143357|ref|XM_012666578.2| PREDIC",
                2403,
                12,
                325.0,
                7.79607e-61,
                "GSKDSYVGDEAQSKRGILTLKYPIE",
                "GQKDSYVGDEAQSKRGILTLKYPIE",
            ),
        ),
    )

    def test_parse_and_read_all_files(self):
        """Test NCBIXML.parse and NCBIXML.read across BLAST XML and XML2 fixtures."""
        for (
            filename,
            n_records,
            application,
            version,
            database,
            query_id,
            alns_per_rec,
            hsps_per_rec,
            sample,
        ) in self.FILES:
            with self.subTest(filename=filename):
                path = support.DATA / "Blast" / filename
                with open(path, "rb") as handle:
                    records = list(NCBIXML.parse(handle))
                self.assertEqual(len(records), n_records)
                r0 = records[0]
                self.assertEqual(r0.application, application)
                self.assertEqual(r0.version, version)
                self.assertEqual(r0.database, database)
                self.assertEqual(r0.query_id, query_id)
                self.assertEqual([len(r.alignments) for r in records], alns_per_rec)
                self.assertEqual(
                    [sum(len(a.hsps) for a in r.alignments) for r in records],
                    hsps_per_rec,
                )
                self.check_xml_hits(records, ElementTree.parse(path))

                if n_records == 1:
                    with open(path, "rb") as handle:
                        single = NCBIXML.read(handle)
                    self.assertEqual(len(single.alignments), alns_per_rec[0])
                    self.assertEqual(single.query_id, query_id)

                if sample is not None:
                    (
                        rec_idx,
                        title_prefix,
                        length,
                        n_hsps,
                        score,
                        expect,
                        q_pre,
                        s_pre,
                    ) = sample
                    aln = records[rec_idx].alignments[0]
                    self.assertEqual(aln.title[:40], title_prefix)
                    self.assertEqual(aln.length, length)
                    self.assertEqual(len(aln.hsps), n_hsps)
                    hsp = aln.hsps[0]
                    self.assertEqual(hsp.score, score)
                    self.assertEqual(hsp.expect, expect)
                    self.assertEqual(hsp.query[:25], q_pre)
                    self.assertEqual(hsp.sbjct[:25], s_pre)

    def check_xml_hits(self, records, xml):
        """Check every hit and aligned segment against its original XML fields."""
        legacy = xml.getroot().tag == "BlastOutput"
        prefix = "Hsp_" if legacy else "{*}"
        searches = xml.iterfind(".//Iteration" if legacy else ".//{*}Search")
        for record, search in zip(records, searches, strict=True):
            length = search.findtext(
                "Iteration_query-len" if legacy else "{*}query-len"
            )
            if length is None:
                length = xml.findtext("BlastOutput_query-len")
            self.assertEqual(record.query_letters, int(length))
            db_count = search.findtext(
                ".//Statistics_db-num" if legacy else ".//{*}db-num"
            )
            if db_count is not None:
                self.assertEqual(record.database_sequences, int(db_count))
        hits = (
            (hit, description)
            for record in records
            for hit, description in zip(
                record.alignments, record.descriptions, strict=True
            )
        )
        for (hit, description), elem in zip(
            hits, xml.iterfind(".//{*}Hit"), strict=True
        ):
            if legacy:
                self.assertEqual(hit.hit_id, elem.findtext("Hit_id"))
                self.assertEqual(hit.accession, elem.findtext("Hit_accession"))
                self.assertEqual(
                    description.title, hit.hit_id + " " + elem.findtext("Hit_def")
                )
            else:
                first = elem.find(".//{*}HitDescr")
                self.assertEqual(hit.hit_id, first.findtext("{*}id"))
                self.assertEqual(hit.accession, first.findtext("{*}accession"))
            self.assertEqual(description.num_alignments, len(hit.hsps))
            self.assertEqual(description.score, hit.hsps[0].score)
            self.assertEqual(description.bits, hit.hsps[0].bits)
            self.assertEqual(description.e, hit.hsps[0].expect)
            for hsp, node in zip(hit.hsps, elem.iterfind(".//{*}Hsp"), strict=True):
                for attr, tag, convert in (
                    ("score", "score", float),
                    ("expect", "evalue", float),
                    ("bits", "bit-score", float),
                    ("identities", "identity", int),
                    ("positives", "positive", int),
                    ("align_length", "align-len", int),
                    ("query_start", "query-from", int),
                    ("query_end", "query-to", int),
                    ("sbjct_start", "hit-from", int),
                    ("sbjct_end", "hit-to", int),
                    ("query", "qseq", str),
                    ("sbjct", "hseq", str),
                    ("match", "midline", str),
                ):
                    text = node.findtext(prefix + tag)
                    if text is not None:
                        self.assertEqual(getattr(hsp, attr), convert(text), attr)

    def test_xml_2900_v1_v2_equivalence(self):
        """Test that BLAST 2.9.0+ XML v1 and v2 produce matching alignments and HSPs."""
        for prog in ("blastp", "blastn", "blastx", "tblastn", "tblastx"):
            with self.subTest(program=prog):
                with open(
                    support.DATA / "Blast" / f"xml_2900_{prog}_001.xml", "rb"
                ) as h1:
                    r1 = NCBIXML.read(h1)
                with open(
                    support.DATA / "Blast" / f"xml_2900_{prog}_001_v2.xml", "rb"
                ) as h2:
                    r2 = NCBIXML.read(h2)
                self.assertEqual(len(r1.alignments), len(r2.alignments))
                self.assertEqual(len(r1.descriptions), len(r2.descriptions))
                for a1, a2 in zip(r1.alignments, r2.alignments):
                    self.assertEqual(a1.length, a2.length)
                    self.assertEqual(len(a1.hsps), len(a2.hsps))
                    for s1, s2 in zip(a1.hsps, a2.hsps):
                        if prog == "blastp":
                            # XML gives zero frames explicitly. XML2 omits them.
                            self.assertEqual(s1.frame, (0, 0))
                            self.assertEqual(s2.frame, ())
                        else:
                            self.assertEqual(s1.frame, s2.frame)
                        self.assertEqual(s1.strand, s2.strand)
                        self.assertEqual(s1.score, s2.score)
                        self.assertEqual(s1.query, s2.query)
                        self.assertEqual(s1.sbjct, s2.sbjct)

    def test_create_view_warning(self):
        """Test that CREATE_VIEW between Hit tags raises a BiopythonParserWarning."""
        # Minimal BLAST XML with CREATE_VIEW text between Hit tags
        xml_data = b"""\
<?xml version="1.0"?>
<!DOCTYPE BlastOutput PUBLIC "-//NCBI//NCBI BlastOutput/EN" "NCBI_BlastOutput.dtd">
<BlastOutput>
  <BlastOutput_program>blastp</BlastOutput_program>
  <BlastOutput_version>BLASTP 2.2.12 [Aug-07-2005]</BlastOutput_version>
  <BlastOutput_reference>Altschul et al.</BlastOutput_reference>
  <BlastOutput_db>nr</BlastOutput_db>
  <BlastOutput_query-ID>test_query</BlastOutput_query-ID>
  <BlastOutput_query-def>test query</BlastOutput_query-def>
  <BlastOutput_query-len>100</BlastOutput_query-len>
  <BlastOutput_param>
    <Parameters>
      <Parameters_matrix>BLOSUM62</Parameters_matrix>
      <Parameters_expect>10</Parameters_expect>
      <Parameters_gap-open>11</Parameters_gap-open>
      <Parameters_gap-extend>1</Parameters_gap-extend>
      <Parameters_filter>L;</Parameters_filter>
    </Parameters>
  </BlastOutput_param>
  <BlastOutput_iterations>
    <Iteration>
      <Iteration_iter-num>1</Iteration_iter-num>
      <Iteration_hits>
        CREATE_VIEW
        <Hit>
          <Hit_num>1</Hit_num>
          <Hit_id>test_hit</Hit_id>
          <Hit_def>test hit definition</Hit_def>
          <Hit_accession>TEST123</Hit_accession>
          <Hit_len>100</Hit_len>
          <Hit_hsps>
            <Hsp>
              <Hsp_num>1</Hsp_num>
              <Hsp_bit-score>50.0</Hsp_bit-score>
              <Hsp_score>100</Hsp_score>
              <Hsp_evalue>1e-10</Hsp_evalue>
              <Hsp_query-from>1</Hsp_query-from>
              <Hsp_query-to>100</Hsp_query-to>
              <Hsp_hit-from>1</Hsp_hit-from>
              <Hsp_hit-to>100</Hsp_hit-to>
              <Hsp_query-frame>0</Hsp_query-frame>
              <Hsp_hit-frame>0</Hsp_hit-frame>
              <Hsp_identity>100</Hsp_identity>
              <Hsp_positive>100</Hsp_positive>
              <Hsp_gaps>0</Hsp_gaps>
              <Hsp_align-len>100</Hsp_align-len>
              <Hsp_qseq>TESTSEQUENCE</Hsp_qseq>
              <Hsp_hseq>TESTSEQUENCE</Hsp_hseq>
              <Hsp_midline>TESTSEQUENCE</Hsp_midline>
            </Hsp>
          </Hit_hsps>
        </Hit>
      </Iteration_hits>
      <Iteration_stat>
        <Statistics>
          <Statistics_db-num>1000</Statistics_db-num>
          <Statistics_db-len>100000</Statistics_db-len>
          <Statistics_hsp-len>10</Statistics_hsp-len>
          <Statistics_eff-space>1000000</Statistics_eff-space>
          <Statistics_kappa>0.041</Statistics_kappa>
          <Statistics_lambda>0.267</Statistics_lambda>
          <Statistics_entropy>0.14</Statistics_entropy>
        </Statistics>
      </Iteration_stat>
    </Iteration>
  </BlastOutput_iterations>
</BlastOutput>
"""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", BiopythonParserWarning)
            handle = io.BytesIO(xml_data)
            records = list(NCBIXML.parse(handle))
            self.assertEqual(len(records), 1)
            # Check that the CREATE_VIEW warning was raised
            create_view_warnings = [
                w
                for w in caught
                if issubclass(w.category, BiopythonParserWarning)
                and "CREATE_VIEW" in str(w.message)
            ]
            self.assertEqual(len(create_view_warnings), 1)
            self.assertIn("NCBIXML: Ignored:", str(create_view_warnings[0].message))

    def test_entity_declarations_rejected(self):
        """Refuse a DOCTYPE with nested entities instead of expanding them."""
        # Each level doubles the text; 16 levels took 10 s before entities
        # were refused, here 3 levels are enough to show they are.
        xml_data = b"""<?xml version="1.0"?>
<!DOCTYPE BlastOutput [
<!ENTITY e0 "xxxxxxxxxxxxxxxx">
<!ENTITY e1 "&e0;&e0;">
<!ENTITY e2 "&e1;&e1;">
<!ENTITY e3 "&e2;&e2;">
]>
<BlastOutput>
<BlastOutput_program>&e3;</BlastOutput_program>
</BlastOutput>
"""
        with self.assertRaisesRegex(ValueError, "entity declarations"):
            list(NCBIXML.parse(io.BytesIO(xml_data)))

    def test_entity_declarations_use_shared_handler(self):
        """Refuse entity declarations with the one handler in Bio._xml."""
        xml_data = b"""<?xml version="1.0"?>
<!DOCTYPE BlastOutput [<!ENTITY e "x">]>
<BlastOutput><BlastOutput_program>&e;</BlastOutput_program></BlastOutput>
"""
        with mock.patch.object(
            _xml, "_refuse_entity_decl", side_effect=RuntimeError("shared")
        ):
            with self.assertRaisesRegex(RuntimeError, "shared"):
                list(NCBIXML.parse(io.BytesIO(xml_data)))

    def test_long_text_element(self):
        """Parse a long text element in time linear in its length."""
        # parse() feeds expat 1 KiB blocks, and each block's text was added
        # to the element's text by copying it. That took 0.7 s for 4 MiB
        # and 3.7 s for 8 MiB, so 64 MiB took about four minutes. Now it
        # takes under a second. Run it in a child stopped after 60 seconds.
        code = """\
import io
import sys
import warnings
warnings.simplefilter("ignore")
from Bio.Blast import NCBIXML
with open(sys.argv[1], "rb") as handle:
    data = handle.read()
start, end = b"<BlastOutput_reference>", b"</BlastOutput_reference>"
head, rest = data.split(start)
tail = rest.split(end)[1]
text = "ACGT" * (16 << 20)
xml = head + start + text.encode() + end + tail
(record,) = NCBIXML.parse(io.BytesIO(xml))
print(record.reference == text)
"""
        filename = support.DATA / "Blast" / "xml_2212L_blastp_001.xml"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        try:
            result = subprocess.run(
                [sys.executable, "-c", code, filename],
                timeout=60,
                capture_output=True,
                text=True,
                env=env,
            )
        except subprocess.TimeoutExpired:
            self.fail("parsing a 64 MiB text element took over 60 seconds")
        self.assertEqual(result.stdout, "True\n", result.stderr)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
