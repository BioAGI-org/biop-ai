# Copyright 2009 by Michiel de Hoon.  All rights reserved.
# Revisions copyright 2010 by Peter Cock. All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Test for the SwissProt parser on SwissProt files."""

import re
import unittest
from io import StringIO

import support

from Bio import SeqIO
from Bio import SwissProt
from Bio.SeqFeature import ExactPosition
from Bio.SeqFeature import SimpleLocation
from Bio.SeqRecord import SeqRecord


class TestSwissProt(unittest.TestCase):
    _FIXTURES = (
        # (filename, entry_name, data_class, seq_len, primary_acc, n_acc,
        #  n_refs, n_comments, n_xrefs, n_feats, n_kw, seqinfo)
        (
            "Q13454.txt",
            "TUSC3_HUMAN",
            "Reviewed",
            348,
            "Q13454",
            6,
            12,
            9,
            124,
            32,
            12,
            (348, 39676, "16D97CB1E00C5190"),
        ),
        (
            "P60904.txt",
            "DNJC5_MOUSE",
            "Reviewed",
            198,
            "P60904",
            2,
            16,
            6,
            86,
            23,
            12,
            (198, 22101, "52F98261FBAD978F"),
        ),
        (
            "P62258.txt",
            "1433E_HUMAN",
            "Reviewed",
            255,
            "P62258",
            9,
            46,
            8,
            188,
            32,
            11,
            (255, 29174, "07817CCBD1F75B26"),
        ),
        (
            "P0A186.txt",
            "NDOA_PSEU8",
            "Reviewed",
            104,
            "P0A186",
            4,
            1,
            6,
            14,
            7,
            8,
            (104, 11446, "475625DCC3EDCD41"),
        ),
        (
            "P68308.txt",
            "NU3M_BALPH",
            "Reviewed",
            115,
            "P68308",
            2,
            1,
            5,
            17,
            4,
            11,
            (115, 13022, "405197D2F5D0AC4B"),
        ),
        (
            "P39896.txt",
            "TCMO_STRGA",
            "Reviewed",
            339,
            "P39896",
            1,
            1,
            2,
            29,
            4,
            4,
            (339, 37035, "B228B66B24217F80"),
        ),
        (
            "O95832.txt",
            "CLD1_HUMAN",
            "Reviewed",
            211,
            "O95832",
            1,
            17,
            10,
            125,
            17,
            12,
            (211, 22744, "07269000E6C214F0"),
        ),
        (
            "P04439.txt",
            "HLAA_HUMAN",
            "Reviewed",
            365,
            "P04439",
            136,
            103,
            31,
            951,
            161,
            21,
            (365, 40841, "DEDFCEC4450E0580"),
        ),
        (
            "O23729.txt",
            "CHS3_BROFI",
            "Reviewed",
            394,
            "O23729",
            1,
            1,
            4,
            18,
            2,
            3,
            (394, 42942, "2F8D14AF4870BBB2"),
        ),
        (
            "Q13639.txt",
            "5HT4R_HUMAN",
            "Reviewed",
            388,
            "Q13639",
            10,
            8,
            6,
            70,
            26,
            14,
            (388, 43761, "7FCFEC60E7BDF560"),
        ),
        (
            "P16235.txt",
            "LSHR_RAT",
            "Reviewed",
            700,
            "P16235",
            6,
            11,
            6,
            157,
            56,
            19,
            (700, 78036, "31807E73BAC94F1F"),
        ),
        (
            "sp012",
            "Q9Y736",
            "PRELIMINARY",
            153,
            "Q9Y736",
            1,
            2,
            0,
            9,
            0,
            2,
            (153, 17238, "01153CF30C2DEDFF"),
        ),
        (
            "sp013",
            "P82909",
            "PRELIMINARY",
            102,
            "P82909",
            1,
            2,
            1,
            3,
            0,
            2,
            (102, 11335, "83EF107B42E2FCFD"),
        ),
        (
            "P60137.txt",
            "PSBL_ORYSJ",
            "Reviewed",
            38,
            "P60137",
            5,
            2,
            4,
            29,
            2,
            10,
            (38, 4497, "55537AEC50D25E8D"),
        ),
        (
            "sp015",
            "IPI00383150.2",
            "IPI",
            457,
            "IPI00383150",
            1,
            0,
            1,
            3,
            0,
            0,
            (457, 52856, "5C3151AAADBDE232"),
        ),
    )

    def test_swissprot_fixtures(self):
        """Test SwissProt.read across all Reviewed, PRELIMINARY, and IPI fixtures."""
        for (
            filename,
            entry_name,
            data_class,
            seq_len,
            primary_acc,
            n_acc,
            n_refs,
            n_comments,
            n_xrefs,
            n_feats,
            n_kw,
            seqinfo,
        ) in self._FIXTURES:
            with self.subTest(filename=filename):
                path = support.DATA / "SwissProt" / filename
                record = SwissProt.read(path)
                self.assertEqual(record.entry_name, entry_name)
                self.assertEqual(record.data_class, data_class)
                self.assertEqual(record.sequence_length, seq_len)
                self.assertEqual(len(record.sequence), seq_len)
                # Read the sequence block directly, excluding optional line counts.
                lines = path.read_text().splitlines()
                sequence = "".join(
                    re.sub(r"[\s\d]", "", line)
                    for line in lines
                    if line.startswith("     ")
                )
                self.assertEqual(record.sequence, sequence)
                seq_record = SeqIO.read(path, "swiss")
                self.assertIsInstance(seq_record, SeqRecord)
                self.assertEqual(
                    (seq_record.id, seq_record.name), (primary_acc, entry_name)
                )
                self.assertEqual(str(seq_record.seq), sequence)
                self.assertEqual(
                    seq_record.description,
                    " ".join(
                        line[5:].strip() for line in lines if line.startswith("DE   ")
                    ),
                )
                self.assertEqual(seq_record.annotations["molecule_type"], "protein")
                # Secondary accessions and references must retain their file order.
                accessions = [
                    token.rstrip(";")
                    for line in lines
                    if line.startswith("AC   ")
                    for token in line.split()[1:]
                ]
                self.assertEqual(record.accessions, accessions)
                self.assertEqual(
                    [ref.number for ref in record.references],
                    [
                        int(line.split()[1].strip("[]"))
                        for line in lines
                        if line.startswith("RN   ")
                    ],
                )
                # Extract the public reference fields from each source block.
                references = re.split(r"^RN   ", "\n".join(lines), flags=re.MULTILINE)[
                    1:
                ]
                for reference, block in zip(record.references, references, strict=True):
                    with self.subTest(reference=reference.number):
                        authors = re.findall(r"^R[AG]   (.*)$", block, re.MULTILINE)
                        titles = re.findall(r"^RT   (.*)$", block, re.MULTILINE)
                        title = "\n".join(titles).replace("-\n", "-").replace("\n", " ")
                        self.assertEqual(
                            reference.authors, " ".join(authors).rstrip(";")
                        )
                        self.assertEqual(
                            reference.title,
                            title.removesuffix(";").removeprefix('"').removesuffix('"'),
                        )
                        self.assertEqual(
                            reference.location,
                            " ".join(re.findall(r"^RL   (.*)$", block, re.MULTILINE)),
                        )
                        self.assertEqual(
                            reference.positions,
                            re.findall(r"^RP   (.*)$", block, re.MULTILINE),
                        )
                self.assertEqual(record.accessions[0], primary_acc)
                self.assertEqual(seq_record.annotations["accessions"], accessions)
                self.assertEqual(len(seq_record.features), n_feats)
                for reference, seq_reference in zip(
                    record.references,
                    seq_record.annotations.get("references", []),
                    strict=True,
                ):
                    self.assertEqual(seq_reference.authors, reference.authors)
                    self.assertEqual(seq_reference.title, reference.title)
                    self.assertEqual(seq_reference.journal, reference.location)
                    self.assertEqual(
                        seq_reference.pubmed_id,
                        dict(reference.references).get("PubMed", ""),
                    )
                self.assertEqual(len(record.accessions), n_acc)
                self.assertEqual(len(record.references), n_refs)
                self.assertEqual(len(record.comments), n_comments)
                self.assertEqual(len(record.cross_references), n_xrefs)
                self.assertEqual(len(record.features), n_feats)
                self.assertEqual(len(record.keywords), n_kw)
                self.assertEqual(record.seqinfo, seqinfo)

    def test_wrapped_var_seq(self):
        """Join wrapped residues but keep spaces in the isoform description."""
        cases = (
            (
                "Q13639",
                "VSP_001847",
                "description",
                "RDAVECGGQWESQCHPPATSPLVAAQPSDT -> SSGTETDRRNFGIRKRRLTKPS (in isoform 5-HT4(D)).",
            ),
            (
                "P16235",
                "VSP_001974",
                "note",
                "QNFSFSIFENFSKQCESTVRKADNETLYSAIFEENELSGWDYDYGFCSPKTL"
                "QCAPEPDAFNPCEDIMGYAFLR -> IFHFPFLKTSPNNAKAQLEKQITRRFIPPSLRR"
                "MNSVAGIMIMASVHPRHSNVLQNQMLSTPVKILWAMPSLGS (in isoform B1 and isoform B3)",
            ),
        )
        for accession, feature_id, key, expected in cases:
            with self.subTest(accession=accession):
                record = SwissProt.read(support.DATA / "SwissProt" / f"{accession}.txt")
                feature = next(f for f in record.features if f.id == feature_id)
                self.assertEqual(feature.qualifiers[key], expected)

    def test_Q13454_details(self):
        """Verify detailed metadata, references, features, and locations on Q13454.txt."""
        with open(support.DATA / "SwissProt" / "Q13454.txt") as handle:
            record = SwissProt.read(handle)
        self.assertIsNone(record.molecule_type)
        self.assertEqual(record.created, ("15-JUL-1999", 0))
        self.assertEqual(record.organism, "Homo sapiens (Human).")
        self.assertEqual(record.taxonomy_id, ["9606"])
        self.assertEqual(record.protein_existence, 1)
        self.assertEqual(record.gene_name[0]["Name"], "TUSC3")
        first, second, third = record.references[:3]
        self.assertEqual(first.number, 1)
        self.assertEqual(
            first.authors, "Macgrogan D., Levy A., Bova G.S., Isaacs W.B., Bookstein R."
        )
        self.assertEqual(
            first.title,
            "Structure and methylation-associated silencing of a gene within a "
            "homozygously deleted region of human chromosome band 8p22.",
        )
        self.assertEqual(
            first.references, [("PubMed", "8661104"), ("DOI", "10.1006/geno.1996.0322")]
        )
        self.assertEqual(
            second.title,
            "Cloning of human full-length CDSs in BD Creator(TM) system donor vector.",
        )
        self.assertEqual(
            third.title, "DNA sequence and analysis of human chromosome 8."
        )
        self.assertEqual(
            record.references[0].positions,
            ["NUCLEOTIDE SEQUENCE [GENOMIC DNA / MRNA] (ISOFORMS 1 AND 2)."],
        )
        self.assertEqual(record.features[0].type, "SIGNAL")
        self.assertEqual(
            record.features[0].location,
            SimpleLocation(ExactPosition(0), ExactPosition(41)),
        )
        self.assertEqual(record.features[1].type, "CHAIN")
        self.assertEqual(record.features[1].id, "PRO_0000215300")
        self.assertEqual(
            record.features[1].location,
            SimpleLocation(ExactPosition(41), ExactPosition(348)),
        )

    def test_P04439_details(self):
        """Verify large record parsing (161 features, 951 xrefs, 103 refs) on P04439.txt."""
        with open(support.DATA / "SwissProt" / "P04439.txt") as handle:
            record = SwissProt.read(handle)
        self.assertEqual(record.entry_name, "HLAA_HUMAN")
        self.assertEqual(record.organism, "Homo sapiens (Human).")
        self.assertEqual(
            record.gene_name[0]["Name"], "HLA-A {ECO:0000312|HGNC:HGNC:4931}"
        )
        self.assertEqual(record.features[0].type, "SIGNAL")
        self.assertEqual(record.features[-1].type, "STRAND")
        self.assertEqual(record.cross_references[0][0], "EMBL")

    def test_P0CK95(self):
        """Parsing SwissProt file P0CK95.txt."""
        filename = "P0CK95.txt"
        datafile = support.DATA / "SwissProt" / filename
        with open(datafile) as test_handle:
            record = SwissProt.read(test_handle)
        # Check the simple variant
        self.assertEqual(
            record.features[5].qualifiers["note"],
            "N -> G (in strain: O15:H- / 83/39 /ETEC)",
        )
        # Check a FT where the 2nd line starts with /
        self.assertEqual(
            record.features[6].qualifiers["note"],
            "DGTPLPEFYSE -> EGELPKFFSD (in strain: O15:H- / 83/39 / ETEC)",
        )

    def test_Q7Z739(self):
        """Parsing SwissProt file Q7Z739.txt, which has new qualifiers for ligands from Uniprot version 2022_03."""
        filename = "Q7Z739.txt"
        datafile = support.DATA / "SwissProt" / filename
        with open(datafile) as test_handle:
            record = SwissProt.read(test_handle)
        self.assertEqual(
            record.gene_name,
            [
                {
                    "Name": "YTHDF3 {ECO:0000303|PubMed:28106072, ECO:0000312|HGNC:HGNC:26465}"
                }
            ],
        )
        # Check the new ligand feature
        self.assertEqual(record.features[10].qualifiers["ligand"], "RNA")
        self.assertEqual(
            record.features[10].qualifiers["ligand_id"], "ChEBI:CHEBI:33697"
        )
        self.assertEqual(
            record.features[10].qualifiers["ligand_part"],
            "N(6)-methyladenosine 5'-phosphate residue",
        )
        self.assertEqual(
            record.features[10].qualifiers["ligand_part_id"], "ChEBI:CHEBI:74449"
        )

    def test_ft_line(self):
        """Parsing SwissProt file O23729, which has a new-style FT line."""
        filename = "O23729.txt"
        datafile = support.DATA / "SwissProt" / filename
        with open(datafile) as test_handle:
            record = SwissProt.read(test_handle)


class TestMalformedLines(unittest.TestCase):
    """Malformed lines raise SwissProtParserError, a ValueError.

    These were asserts, so under python -O the checks vanished.
    """

    def setUp(self):
        with open(support.DATA / "SwissProt" / "P68308.txt") as handle:
            self.text = handle.read()
        SwissProt.read(StringIO(self.text))  # the unmodified record is fine

    def check(self, old, new, message):
        self.assertIn(old, self.text)
        handle = StringIO(self.text.replace(old, new, 1))
        with self.assertRaisesRegex(ValueError, message) as cm:
            SwissProt.read(handle)
        self.assertIsInstance(cm.exception, SwissProt.SwissProtParserError)

    def test_reference_line_before_rn(self):
        self.check("RN   [1]\n", "", "RP line before any RN line")

    def test_rn_without_brackets(self):
        self.check("RN   [1]", "RN   1", "Expected reference number in brackets")

    def test_rn_evidence_without_braces(self):
        self.check("RN   [1]", "RN   [1] ECO:0000313", "Expected evidence in braces")

    def test_sq_line(self):
        self.check("SQ   SEQUENCE   115 AA;", "SQ   SEQUENCE   115;", "SQ line")

    def test_gn_key(self):
        self.check("GN   Synonyms=", "GN   Nicknames=", "found 'Nicknames'")

    def test_dt_without_release(self):
        self.check(
            "DT   25-OCT-2004, integrated into UniProtKB/Swiss-Prot.",
            "DT   01-FEB-1995 (Created)",
            "Could not find Rel. in DT line",
        )

    def test_ox_taxonomy_type(self):
        self.check("OX   NCBI_TaxID=9770;", "OX   Other_TaxID=9770;", "NCBI_TaxID")

    def test_oh_taxonomy_type(self):
        self.check(
            "OX   NCBI_TaxID=9770;\n",
            "OX   NCBI_TaxID=9770;\nOH   Other_TaxID=9606; Homo sapiens.\n",
            "Expected NCBI_TaxID= in OH line",
        )

    def test_oh_layout(self):
        self.check(
            "OX   NCBI_TaxID=9770;\n",
            "OX   NCBI_TaxID=9770;\nOH   NCBI_TaxID=9606 Homo sapiens.\n",
            "in OH line, found 'OH   NCBI_TaxID=9606 Homo sapiens.'$",
        )


class TestCommentContinuation(unittest.TestCase):
    """CC lines wrapped after a hyphen are rejoined without a space.

    See https://github.com/biopython/biopython/issues/4521
    """

    def read(self, filename):
        with open(support.DATA / "SwissProt" / filename) as handle:
            return SwissProt.read(handle)

    def read_cc(self, cc_lines):
        """Parse P68308.txt with its last comment replaced by the given lines."""
        with open(support.DATA / "SwissProt" / "P68308.txt") as handle:
            text = handle.read()
        old = "CC   -!- SIMILARITY: Belongs to the complex I subunit 3 family. {ECO:0000305}.\n"
        self.assertIn(old, text)
        record = SwissProt.read(StringIO(text.replace(old, cc_lines)))
        return record.comments[-1]

    def test_wrapped_evidence_tags(self):
        record = self.read("P60137.txt")
        self.assertEqual(
            record.comments[-1],
            "SIMILARITY: Belongs to the PsbL family. {ECO:0000255|HAMAP-Rule:MF_01317}.",
        )
        self.assertIn("of the oxygen-evolving complex", record.comments[1])
        record = self.read("P0CK95.txt")
        self.assertEqual(
            record.comments[1],
            "SUBCELLULAR LOCATION: Cell inner membrane "
            "{ECO:0000255|PROSITE-ProRule:PRU00303}; "
            "Lipid-anchor {ECO:0000255|PROSITE-ProRule:PRU00303}.",
        )

    def test_wrapped_indented_sub_line(self):
        # The hyphen join drops the sub-line indentation, but the other
        # sub-lines of this CATALYTIC ACTIVITY comment keep theirs.
        record = self.read("P68308.txt")
        self.assertEqual(
            record.comments[1],
            "CATALYTIC ACTIVITY: Reaction=a ubiquinone + 5 H(+)(in) + NADH = "
            "a ubiquinol + 4 H(+)(out) +   NAD(+); Xref=Rhea:RHEA:29091, "
            "Rhea:RHEA-COMP:9565, Rhea:RHEA-COMP:9566, ChEBI:CHEBI:15378, "
            "ChEBI:CHEBI:16389, ChEBI:CHEBI:17976,   ChEBI:CHEBI:57540, "
            "ChEBI:CHEBI:57945; EC=7.1.1.2;   "
            "Evidence={ECO:0000250|UniProtKB:P03897};",
        )

    def test_issue_example(self):
        comment = self.read_cc(
            "CC   -!- SUBCELLULAR LOCATION: Cell membrane {ECO:0000305}; Lipid-anchor, GPI-\n"
            "CC       anchor {ECO:0000305}. Note=In microneme/rhoptry complexes.\n"
        )
        self.assertEqual(
            comment,
            "SUBCELLULAR LOCATION: Cell membrane {ECO:0000305}; "
            "Lipid-anchor, GPI-anchor {ECO:0000305}. "
            "Note=In microneme/rhoptry complexes.",
        )

    def test_suspended_hyphen_keeps_space(self):
        for first, second, expected in [
            ("Binds its N-", "and C-terminal domains.", "Binds its N- and C-terminal"),
            ("Can be mono-, di-", "or trimethylated.", "mono-, di- or trimethylated"),
            ("Activity rises 2-", "to 3-fold.", "rises 2- to 3-fold"),
            ("Two isoforms -", "not one.", "Two isoforms - not one."),
        ]:
            with self.subTest(first=first):
                comment = self.read_cc(
                    f"CC   -!- FUNCTION: {first}\nCC       {second}\n"
                )
                self.assertIn(expected, comment)

    def test_guard_word_inside_hyphenated_word(self):
        # The guard matches the whole first word, so "cell-" + "to-cell" is a
        # wrapped "cell-to-cell" (123 such breaks in Swiss-Prot 2026-11-04).
        for first, second, expected in [
            ("signal for cell-", "to-cell movement.", "for cell-to-cell movement."),
            ("in a head-", "to-tail manner.", "in a head-to-tail manner."),
        ]:
            with self.subTest(first=first):
                comment = self.read_cc(
                    f"CC   -!- FUNCTION: {first}\nCC       {second}\n"
                )
                self.assertIn(expected, comment)

    def test_seqio_comment(self):
        record = SeqIO.read(support.DATA / "SwissProt" / "P0CK95.txt", "swiss")
        self.assertIn(
            "\nSUBCELLULAR LOCATION: Cell inner membrane "
            "{ECO:0000255|PROSITE-ProRule:PRU00303};",
            record.annotations["comment"],
        )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
