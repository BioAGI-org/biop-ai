# Copyright 2008 by Peter Cock.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for Align.stockholm module."""

import unittest
from io import StringIO

import support

from Bio import Align
from Bio import AlignIO
from Bio.Align import substitution_matrices
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

substitution_matrix = substitution_matrices.load("BLOSUM62")

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align.stockholm."
    ) from None


class TestStockholm_reading(unittest.TestCase):
    def test_reading_example(self):
        """Test parsing Pfam record HAT as the docstring example."""
        path = support.DATA / "Stockholm" / "example.sth"
        with Align.parse(path, "stockholm") as alignments:
            alignment = next(alignments)
        self.assertEqual(alignment.annotations["identifier"], "HAT")
        self.assertEqual(alignment.annotations["accession"], "PF02184.18")
        self.assertEqual(alignment.annotations["definition"], "HAT (Half-A-TPR) repeat")
        self.assertEqual(alignment.annotations["author"], ["SMART;"])
        self.assertEqual(
            alignment.annotations["source of seed"],
            "Alignment kindly provided by SMART",
        )
        self.assertEqual(alignment.annotations["gathering method"], "21.00 21.00;")
        self.assertEqual(alignment.annotations["trusted cutoff"], "21.00 21.00;")
        self.assertEqual(alignment.annotations["noise cutoff"], "20.90 20.90;")
        self.assertEqual(
            alignment.annotations["build method"], "hmmbuild HMM.ann SEED.ann"
        )
        self.assertEqual(
            alignment.annotations["search method"],
            "hmmsearch -Z 57096847 -E 1000 --cpu 4 HMM pfamseq",
        )
        self.assertEqual(alignment.annotations["type"], "Repeat")
        self.assertEqual(alignment.annotations["clan"], "CL0020")
        self.assertEqual(len(alignment.annotations["references"]), 1)
        self.assertEqual(alignment.annotations["references"][0]["number"], 1)
        self.assertEqual(alignment.annotations["references"][0]["medline"], "9478129")
        self.assertEqual(
            alignment.annotations["references"][0]["title"],
            "The HAT helix, a repetitive motif implicated in RNA processing.",
        )
        self.assertEqual(
            alignment.annotations["references"][0]["author"], "Preker PJ, Keller W;"
        )
        self.assertEqual(
            alignment.annotations["references"][0]["location"],
            "Trends Biochem Sci 1998;23:15-16.",
        )
        self.assertEqual(len(alignment.annotations["database references"]), 3)
        self.assertEqual(
            alignment.annotations["database references"][0],
            {"reference": "INTERPRO; IPR003107;"},
        )
        self.assertEqual(
            alignment.annotations["database references"][1],
            {"reference": "SMART; HAT;"},
        )
        self.assertEqual(
            alignment.annotations["database references"][2],
            {"reference": "SO; 0001068; polypeptide_repeat;"},
        )
        self.assertEqual(
            alignment.annotations["comment"],
            "The HAT (Half A TPR) repeat is found in several RNA processing proteins [1].",
        )
        self.assertEqual(len(alignment.sequences), 3)
        self.assertEqual(alignment.sequences[0].annotations["accession"], "P17886.2")
        self.assertEqual(alignment.sequences[1].annotations["accession"], "P87312.1")
        self.assertEqual(alignment.sequences[1].dbxrefs, ["PDB; 3JB9 R; 185-216;"])
        self.assertEqual(alignment.sequences[2].annotations["accession"], "O16376.2")
        self.assertEqual(alignment.sequences[0].id, "CRN_DROME/191-222")
        self.assertEqual(alignment.sequences[1].id, "CLF1_SCHPO/185-216")
        self.assertEqual(alignment.sequences[2].id, "O16376_CAEEL/201-233")
        self.assertEqual(alignment[0], "KEIDRAREIYERFVYVH-PDVKNWIKFARFEES")
        self.assertEqual(alignment[1], "HENERARGIYERFVVVH-PEVTNWLRWARFEEE")
        self.assertEqual(alignment[2], "KEIDRARSVYQRFLHVHGINVQNWIKYAKFEER")
        self.assertEqual(alignment.sequences[0].seq, "KEIDRAREIYERFVYVHPDVKNWIKFARFEES")
        self.assertEqual(alignment.sequences[1].seq, "HENERARGIYERFVVVHPEVTNWLRWARFEEE")
        self.assertEqual(
            alignment.sequences[1].letter_annotations["secondary structure"],
            "--HHHHHHHHHHHHHHS--HHHHHHHHHHHHH",
        )
        self.assertEqual(
            alignment.sequences[2].seq, "KEIDRARSVYQRFLHVHGINVQNWIKYAKFEER"
        )
        self.assertEqual(
            alignment.column_annotations["consensus secondary structure"],
            "--HHHHHHHHHHHHHHS.--HHHHHHHHHHHHH",
        )
        self.assertEqual(
            alignment.column_annotations["consensus sequence"],
            "KEIDRARuIYERFVaVH.P-VpNWIKaARFEEc",
        )

    FILES = (
        (
            "globins45.ali",
            (45, 156),
            None,
            None,
            [],
            ["consensus posterior probability", "reference coordinate annotation"],
            ("MYG_ESCGI", 153, [], ["posterior probability"], 0),
        ),
        (
            "pfam1.seed.txt",
            (2, 240),
            "120_Rick_ant",
            "PF12574.10",
            [
                "accession",
                "author",
                "build method",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "references",
                "search method",
                "source of seed",
                "trusted cutoff",
                "type",
            ],
            ["consensus sequence"],
            ("SCA4_RICPR/103-337", 235, ["accession"], [], 0),
        ),
        (
            "pfam2.seed.txt",
            (3, 59),
            "7kD_DNA_binding",
            "PF02294.20",
            [
                "accession",
                "author",
                "build method",
                "clan",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "references",
                "search method",
                "source of seed",
                "trusted cutoff",
                "type",
            ],
            ["consensus secondary structure", "consensus sequence"],
            ("DN7_METS5/4-61", 58, ["accession"], [], 0),
        ),
        (
            "pfam3.seed.txt",
            (7, 504),
            "12TM_1",
            "PF09847.11",
            [
                "accession",
                "author",
                "build method",
                "clan",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "previous identifier",
                "search method",
                "source of seed",
                "trusted cutoff",
                "type",
            ],
            ["consensus sequence"],
            ("O29855_ARCFU/39-477", 439, ["accession"], [], 0),
        ),
        (
            "pfam4.seed.txt",
            (8, 301),
            "3Beta_HSD",
            "PF01073.21",
            [
                "accession",
                "author",
                "build method",
                "clan",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "references",
                "search method",
                "source of seed",
                "trusted cutoff",
                "type",
                "wikipedia",
            ],
            ["consensus sequence"],
            ("3BHS_FOWPN/7-287", 281, ["accession"], [], 0),
        ),
        (
            "pfam5.seed.txt",
            (11, 369),
            "ArsP_1",
            "PF03773.15",
            [
                "accession",
                "author",
                "build method",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "nested domains",
                "noise cutoff",
                "previous identifier",
                "search method",
                "source of seed",
                "trusted cutoff",
                "type",
            ],
            ["consensus sequence", "reference coordinate annotation"],
            ("O26980_METTH/26-325", 300, ["accession"], [], 0),
        ),
        (
            "pfam6.seed.txt",
            (11, 93),
            "COX2_TM",
            "PF02790.17",
            [
                "accession",
                "author",
                "build method",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "references",
                "search method",
                "source of seed",
                "trusted cutoff",
                "type",
                "wikipedia",
            ],
            ["consensus sequence"],
            ("COX2_SCHPO/11-99", 89, ["accession"], [], 0),
        ),
        (
            "pfam7.seed.txt",
            (2, 504),
            "Alpha_E1_glycop",
            "PF01589.18",
            [
                "accession",
                "author",
                "build method",
                "clan",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "references",
                "search method",
                "source of seed",
                "trusted cutoff",
                "type",
                "wikipedia",
            ],
            ["consensus secondary structure", "consensus sequence"],
            ("POLS_SFV/751-1253", 503, ["accession"], ["secondary structure"], 6),
        ),
        (
            "pfam8.seed.txt",
            (95, 187),
            "Cyclin_N",
            "PF00134.25",
            [
                "accession",
                "author",
                "build method",
                "clan",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "previous identifier",
                "references",
                "search method",
                "source of seed",
                "trusted cutoff",
                "type",
                "wikipedia",
            ],
            ["consensus secondary structure", "consensus sequence"],
            ("CCNB3_CAEEL/115-241", 127, ["accession"], [], 0),
        ),
        (
            "pfam9.seed.txt",
            (1, 63),
            "SH3_11",
            "PF18103.3",
            [
                "accession",
                "author",
                "build method",
                "clan",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "references",
                "search method",
                "source of seed",
                "trusted cutoff",
                "type",
                "wikipedia",
            ],
            ["consensus sequence"],
            ("POL_SFVCP/1064-1126", 63, ["accession"], [], 0),
        ),
        (
            "rfam1.seed.txt",
            (3, 206),
            "BTnc005",
            "RF04178",
            [
                "accession",
                "author",
                "build method",
                "calibration method",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "references",
                "search method",
                "source of seed",
                "source of structure",
                "trusted cutoff",
                "type",
                "wikipedia",
            ],
            ["consensus secondary structure", "reference coordinate annotation"],
            ("AE015928.1/72774-72978", 205, [], [], 0),
        ),
        (
            "rfam2.seed.txt",
            (13, 153),
            "SraC_RyeA",
            "RF00101",
            [
                "accession",
                "author",
                "build method",
                "calibration method",
                "clan",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "references",
                "search method",
                "source of seed",
                "source of structure",
                "trusted cutoff",
                "type",
                "wikipedia",
            ],
            ["consensus secondary structure", "reference coordinate annotation"],
            ("AL627272.1/127686-127830", 145, [], [], 0),
        ),
        (
            "rfam3.seed.txt",
            (4, 96),
            "McaS",
            "RF00115",
            [
                "accession",
                "author",
                "build method",
                "calibration method",
                "clan",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "previous identifier",
                "references",
                "search method",
                "source of seed",
                "source of structure",
                "trusted cutoff",
                "type",
                "wikipedia",
            ],
            ["consensus secondary structure", "reference coordinate annotation"],
            ("CP000036.1/1703842-1703937", 96, [], [], 0),
        ),
        (
            "rfam4.seed.txt",
            (5, 248),
            "IRES_KSHV",
            "RF00511",
            [
                "accession",
                "author",
                "build method",
                "calibration method",
                "comment",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "references",
                "search method",
                "source of seed",
                "source of structure",
                "trusted cutoff",
                "type",
                "wikipedia",
            ],
            ["consensus secondary structure", "reference coordinate annotation"],
            ("AF148805.2/123462-123215", 248, [], [], 0),
        ),
        (
            "rfam5.seed.txt",
            (2, 23),
            "BMV3_UPD-PK3",
            "RF01113",
            [
                "**",
                "accession",
                "author",
                "build method",
                "calibration method",
                "database references",
                "definition",
                "gathering method",
                "identifier",
                "noise cutoff",
                "references",
                "search method",
                "source of seed",
                "source of structure",
                "trusted cutoff",
                "type",
                "wikipedia",
            ],
            ["consensus secondary structure", "reference coordinate annotation"],
            ("X01678.1/2648-2670", 23, [], [], 0),
        ),
        (
            "cath1.sth",
            (1, 17),
            "3.30.160.60/FF/004774",
            "3.30.160.60/FF/004774",
            ["accession", "database references", "definition", "identifier", "type"],
            [
                "consensus score",
                "consensus score 70",
                "consensus score 80",
                "consensus score 90",
            ],
            ("L7MZX4/382-398", 17, ["accession", "organism"], [], 1),
        ),
        (
            "cath2.sth",
            (1, 63),
            "2.105.10.10/FF/000002",
            "2.105.10.10/FF/000002",
            ["accession", "database references", "definition", "identifier", "type"],
            [
                "consensus score",
                "consensus score 70",
                "consensus score 80",
                "consensus score 90",
            ],
            ("P27378/2-64", 63, ["accession", "organism"], [], 2),
        ),
        (
            "cath3.sth",
            (4, 91),
            "1.10.275.10/FF/000026",
            "1.10.275.10/FF/000026",
            ["accession", "database references", "definition", "identifier", "type"],
            [
                "consensus score",
                "consensus score 70",
                "consensus score 80",
                "consensus score 90",
            ],
            (
                "1c3cB01/1-91",
                91,
                ["accession", "organism"],
                ["Catalytic Site Atlas"],
                3,
            ),
        ),
    )

    def check_source_content(self, alignment, path):
        """Compare rows, annotation values, and operations with the source text."""
        column_keys = {
            "PP_cons": "consensus posterior probability",
            "RF": "reference coordinate annotation",
            "SS_cons": "consensus secondary structure",
            "seq_cons": "consensus sequence",
            "scorecons": "consensus score",
            "scorecons_70": "consensus score 70",
            "scorecons_80": "consensus score 80",
            "scorecons_90": "consensus score 90",
        }
        lines = path.read_text().splitlines()
        source_rows = {}
        source_tracks = {}
        definitions = []
        for line in lines:
            if line.startswith("#=GF DE "):
                definitions.append(line.split(None, 2)[2].strip())
            elif line.startswith("#=GC "):
                _, feature, track = line.split()
                source_tracks.setdefault(column_keys[feature], []).append(track)
            elif line and not line.startswith(("#", "//")):
                name, row = line.split()
                source_rows.setdefault(name, []).append(row)
        self.assertEqual(
            [record.id for record in alignment.sequences], list(source_rows)
        )
        rows = ["".join(pieces) for pieces in source_rows.values()]
        columns = list(zip(*rows, strict=True))
        retained = [
            i for i, letters in enumerate(columns) if set(letters) not in ({"-"}, {"."})
        ]
        self.assertEqual(
            list(alignment),
            ["".join(row[i] for i in retained).replace(".", "-") for row in rows],
        )
        self.assertEqual(
            bytes(alignment.operations),
            "".join(
                "I" if "." in columns[i] else "D" if "-" in columns[i] else "M"
                for i in retained
            ).encode(),
        )
        expected_tracks = {}
        for key, parts in source_tracks.items():
            track = "".join(parts)
            expected_tracks[key] = "".join(track[i] for i in retained)
        self.assertEqual(alignment.column_annotations, expected_tracks)
        if definitions:
            self.assertEqual(alignment.annotations["definition"], " ".join(definitions))

    def test_reference_comments(self):
        """Wrapped RC lines apply only to the following numbered reference."""
        alignment = Align.read(
            support.DATA / "Stockholm" / "pfam8.seed.txt", "stockholm"
        )
        references = alignment.annotations["references"]
        self.assertEqual(
            [ref.get("comment") for ref in references],
            [
                "The cyclins include an internal duplication, which is related to "
                "that found in TFIIB and the RB protein.",
                None,
                "Complex of cyclin and cyclin dependent kinase.",
                None,
            ],
        )

    def test_reading_writing_stockholm_files(self):
        """Test parsing and lossless round-trip writing of Pfam, Rfam, CATH, and HMMER files."""
        for (
            filename,
            shape,
            identifier,
            accession,
            ann_keys,
            col_keys,
            first_seq,
        ) in self.FILES:
            with self.subTest(filename=filename):
                path = support.DATA / "Stockholm" / filename
                with Align.parse(path, "stockholm") as alignments:
                    alignment = next(alignments)
                    self.assertRaises(StopIteration, next, alignments)

                self.check_source_content(alignment, path)
                self.assertEqual(alignment.shape, shape)
                self.assertEqual(alignment.annotations.get("identifier"), identifier)
                self.assertEqual(alignment.annotations.get("accession"), accession)
                self.assertEqual(sorted(alignment.annotations), ann_keys)
                self.assertEqual(sorted(alignment.column_annotations), col_keys)

                seq0 = alignment.sequences[0]
                seq_id, seq_len, seq_ann_keys, seq_lann_keys, dbxref_count = first_seq
                self.assertEqual(seq0.id, seq_id)
                self.assertEqual(len(seq0.seq), seq_len)
                self.assertEqual(sorted(seq0.annotations), seq_ann_keys)
                self.assertEqual(sorted(seq0.letter_annotations), seq_lann_keys)
                self.assertEqual(len(seq0.dbxrefs), dbxref_count)

                stream = StringIO()
                n = Align.write(alignment, stream, "stockholm")
                self.assertEqual(n, 1)
                stream.seek(0)
                with Align.parse(stream, "stockholm") as reparsed_iter:
                    reparsed = next(reparsed_iter)
                    self.assertRaises(StopIteration, next, reparsed_iter)

                self.assertTrue(
                    np.array_equal(reparsed.coordinates, alignment.coordinates)
                )
                self.assertEqual(
                    [s.id for s in reparsed.sequences],
                    [s.id for s in alignment.sequences],
                )
                self.assertEqual(
                    [str(s.seq) for s in reparsed.sequences],
                    [str(s.seq) for s in alignment.sequences],
                )
                self.assertEqual(reparsed.annotations, alignment.annotations)
                self.assertEqual(reparsed.operations, alignment.operations)
                self.assertEqual(
                    reparsed.column_annotations, alignment.column_annotations
                )
                self.assertEqual(
                    [s.annotations for s in reparsed.sequences],
                    [s.annotations for s in alignment.sequences],
                )
                self.assertEqual(
                    [s.letter_annotations for s in reparsed.sequences],
                    [s.letter_annotations for s in alignment.sequences],
                )
                self.assertEqual(
                    [s.dbxrefs for s in reparsed.sequences],
                    [s.dbxrefs for s in alignment.sequences],
                )

    def test_globins45_lifecycle_and_counts(self):
        """Test stream lifecycle, re-iteration, and BLOSUM62 counts on globins45.ali."""
        path = support.DATA / "Stockholm" / "globins45.ali"
        with Align.parse(path, "stockholm") as alignments:
            alignment = next(alignments)
            self.assertRaises(StopIteration, next, alignments)
            alignments = iter(alignments)
            alignment2 = next(alignments)
            self.assertRaises(StopIteration, next, alignments)
        self.assertTrue(np.array_equal(alignment.coordinates, alignment2.coordinates))
        with self.assertRaises(AttributeError):
            alignments._stream
        with Align.parse(path, "stockholm") as alignments:
            pass
        with self.assertRaises(AttributeError):
            alignments._stream
        for record in alignment.sequences:
            record.seq = record.seq.upper()
        counts = alignment.counts(substitution_matrix)
        self.assertEqual(counts.aligned, 139618)
        self.assertEqual(counts.identities, 66291)
        self.assertEqual(counts.mismatches, 73327)
        self.assertEqual(counts.positives, 88585)
        self.assertEqual(counts.insertions, 3500)
        self.assertEqual(counts.deletions, 4100)
        self.assertEqual(counts.gaps, 7600)

    def test_io_nonstandard_annotations(self):
        """Test input and output of nonstandard GC, GS and GR annotation lines."""
        # We write the alignment once to a stream and read it again to test
        # both inpiut and output.
        path = support.DATA / "Stockholm" / "example_nonstandardannotations.sth"
        with Align.parse(path, "stockholm") as alignments:
            alignment = next(alignments)
        self.assertNotIn("nonstandardgf", alignment.annotations.keys())
        stream = StringIO()
        Align.write(alignment, stream, "stockholm")
        stream.seek(0)
        alignments = Align.parse(stream, "stockholm")
        alignment = next(alignments)
        stream.close()
        self.assertIn("nonstandardgc", alignment.column_annotations.keys())
        self.assertIn("nonstandardgs", alignment.sequences[0].annotations.keys())
        self.assertIn("nonstandardgr", alignment.sequences[0].letter_annotations.keys())
        self.assertNotIn("nonstandardgf", alignment.annotations.keys())


class TestStockholm_per_residue_annotations(unittest.TestCase):
    """Read #=GR lines by column, keeping the characters at each row's letters."""

    def test_dot_at_residue_and_letter_at_gap(self):
        """Keep a '.' annotating a residue, and drop an 'X' at a gap."""
        path = support.DATA / "Stockholm" / "example_nonstandardannotations.sth"
        alignment = Align.read(path, "stockholm")
        # Aligned sequence: KEIDRAREIYERFVYVH.PDVKNWIKFARFEES
        # nonstandardgr:    --------X.XXXXXXXX---------------
        self.assertEqual(
            alignment.sequences[0].letter_annotations["nonstandardgr"],
            "--------X.XXXXXXX---------------",
        )
        self.assertEqual(
            alignment.sequences[1].letter_annotations["secondary structure"],
            "--HHHHHHHHHHHHHHS--HHHHHHHHHHHHH",
        )

    def test_write_read_dot_annotation(self):
        """Read back a per-residue annotation containing '.' as written."""
        record1 = SeqRecord(Seq("ACGT"), id="s1")
        record1.letter_annotations["secondary structure"] = "<..>"
        record2 = SeqRecord(Seq("ACAGT"), id="s2")
        coordinates = np.array([[0, 2, 2, 4], [0, 2, 3, 5]])
        alignment = Align.Alignment([record1, record2], coordinates)
        alignment.column_annotations = {}
        stream = StringIO()
        Align.write(alignment, stream, "stockholm")
        stream.seek(0)
        alignment = Align.read(stream, "stockholm")
        self.assertEqual(
            alignment.sequences[0].letter_annotations,
            {"secondary structure": "<..>"},
        )
        self.assertEqual(alignment.sequences[1].letter_annotations, {})

    def test_all_gap_column(self):
        """Drop the deleted all-gap columns from #=GR lines, as from #=GC."""
        stream = StringIO("""\
# STOCKHOLM 1.0
A AC-GT
#=GR A SS <<x>>
B A--GT
#=GR B SS 1xx23
//
""")
        alignment = Align.read(stream, "stockholm")
        self.assertEqual(alignment.shape, (2, 4))
        self.assertEqual(
            alignment.sequences[0].letter_annotations["secondary structure"], "<<>>"
        )
        self.assertEqual(
            alignment.sequences[1].letter_annotations["secondary structure"], "123"
        )

    def test_wrong_length(self):
        """Reject a #=GR line one column too short or too long."""
        for annotation in ("<XX>", "<X.X>>"):
            with self.subTest(annotation=annotation):
                stream = StringIO(f"""\
# STOCKHOLM 1.0
A AC.GT
#=GR A SS {annotation}
B ACAGT
//
""")
                with self.assertRaisesRegex(ValueError, "#=GR SS line of A "):
                    Align.read(stream, "stockholm")


class TestStockholmColumnAnnotations(unittest.TestCase):
    def test_write_without_column_annotations(self):
        """The column annotations are optional when writing."""
        records = [SeqRecord(Seq("ACGT"), id=name) for name in ("a", "b")]
        alignment = Align.Alignment(records)
        self.assertFalse(hasattr(alignment, "column_annotations"))
        output = format(alignment, "stockholm")
        self.assertNotIn("#=GC", output)
        alignment = Align.read(StringIO(output), "stockholm")
        self.assertEqual(list(alignment), ["ACGT", "ACGT"])


class TestStockholmReferences(unittest.TestCase):
    def test_array_of_references(self):
        """An iterable annotation need not support Boolean evaluation."""
        text = "# STOCKHOLM 1.0\na ACGT\nb ACGT\n//\n"
        alignment = Align.read(StringIO(text), "stockholm")
        alignment.column_annotations = {}
        alignment.annotations["database references"] = np.array(
            [{"reference": "db:1"}, {"reference": "db:2"}]
        )
        output = format(alignment, "stockholm")
        self.assertEqual(
            [
                line.split()[-1]
                for line in output.splitlines()
                if line.startswith("#=GF DR")
            ],
            ["db:1", "db:2"],
        )

    def test_incomplete_reference(self):
        """A citation without a title must not acquire a fabricated empty title."""
        text = "# STOCKHOLM 1.0\n#=GF RN [1]\n#=GF RM 12345\na ACGT\n//\n"
        with self.assertRaisesRegex(KeyError, "title"):
            Align.read(StringIO(text), "stockholm")


class TestStockholm_interleaved_blocks(unittest.TestCase):
    """Join the pieces of sequences split over several blocks."""

    def check_write_read(self, alignment):
        stream = StringIO()
        Align.write(alignment, stream, "stockholm")
        stream.seek(0)
        written = Align.read(stream, "stockholm")
        self.assertEqual(written, alignment)
        self.assertEqual(
            [record.id for record in written.sequences],
            [record.id for record in alignment.sequences],
        )
        self.assertEqual(
            [record.letter_annotations for record in written.sequences],
            [record.letter_annotations for record in alignment.sequences],
        )
        self.assertEqual(written.column_annotations, alignment.column_annotations)

    def test_simple(self):
        """Read the two blocks of simple.sth as one alignment."""
        path = support.DATA / "Stockholm" / "simple.sth"
        alignment = Align.read(path, "stockholm")
        self.assertEqual(alignment.shape, (2, 101))
        self.assertEqual(
            [record.id for record in alignment.sequences],
            ["AP001509.1", "AE007476.1"],
        )
        self.assertEqual(
            alignment[0],
            "UUAAUCGAGCUCAACACUCUUCGUAUAUCCUC-UCAAUAUGGGAUGAGGGUCUCUAC-AGGUACCGUAAAUACCUAGCUACGAAAAGAAUGCAGUUAAUGU",
        )
        self.assertEqual(
            alignment[1],
            "AAAAUUGAAUAUCGUUUUACUUGUUUAU-GUCGUGAAU-UGGCACGA-CGUUUCUACAAGGUGCCGG-AACACCUAACAAUAAGUAAGUCAGCAGUGAGAU",
        )
        # AlignIO keeps the three columns that are all gaps; Bio.Align drops them.
        msa = AlignIO.read(path, "stockholm")
        columns = zip(*(record.seq for record in msa))
        columns = [column for column in columns if set(column) != {"-"}]
        rows = ["".join(row) for row in zip(*columns)]
        self.assertEqual(msa.get_alignment_length(), 104)
        self.assertEqual([alignment[0], alignment[1]], rows)
        self.assertEqual(
            alignment.column_annotations,
            {
                "consensus secondary structure": ".................<<<<<<<<...<<<<<<<.......>>>>>>>........<<<<<<.......>>>>>>..>>>>>>>>..............."
            },
        )
        self.assertEqual(
            alignment.sequences[0].letter_annotations,
            {
                "secondary structure": "-----------------<<<<<<<<---..<<<<------->>->>..--------<<<<<------->>>>>--->>>>>>>>---------------"
            },
        )
        self.assertEqual(
            alignment.sequences[1].letter_annotations,
            {
                "secondary structure": "-----------------<<<<<<<<----<<.<<------>>.>>---------.<<<<<------>>>>>.-->>>>>>>>---------------"
            },
        )
        self.assertEqual(len(alignment.sequences[0].seq), 99)
        self.assertEqual(len(alignment.sequences[1].seq), 97)
        self.check_write_read(alignment)

    def test_two_blocks(self):
        """Read two blocks with or without a blank line between them."""
        for separator in ("\n", ""):
            with self.subTest(separator=separator):
                stream = StringIO(f"""\
# STOCKHOLM 1.0
A ACGTA
B AC-TA
{separator}A CCCCC
B GG-GG
//
""")
                alignment = Align.read(stream, "stockholm")
                self.assertEqual(alignment.shape, (2, 10))
                self.assertEqual(
                    [record.id for record in alignment.sequences], ["A", "B"]
                )
                self.assertEqual(alignment[0], "ACGTACCCCC")
                self.assertEqual(alignment[1], "AC-TAGG-GG")

    def test_several_alignments(self):
        """Join the blocks of each alignment in a file separately."""
        stream = StringIO("""\
# STOCKHOLM 1.0
A ACGTA
B AC-TA

A CCCCC
B GG-GG
//
# STOCKHOLM 1.0
A ACG
B A-G
//
# STOCKHOLM 1.0
A AC
B AC
A GT
B G-
//
""")
        alignments = Align.parse(stream, "stockholm")
        self.assertEqual(len(alignments), 3)
        self.assertEqual(
            [(alignment[0], alignment[1]) for alignment in alignments],
            [("ACGTACCCCC", "AC-TAGG-GG"), ("ACG", "A-G"), ("ACGT", "ACG-")],
        )

    def test_missing_end_of_alignment(self):
        """Reject an alignment lacking its //, rather than dropping it."""
        stream = StringIO("""\
# STOCKHOLM 1.0
A ACGT
B ACGT
# STOCKHOLM 1.0
A TTTT
B TT-T
//
""")
        message = "^Expected '//' to end the alignment, found the next '# STOCKHOLM"
        with self.assertRaisesRegex(ValueError, message):
            list(Align.parse(stream, "stockholm"))
        stream = StringIO("# STOCKHOLM 1.0\nA ACGT\nB ACGT\n")
        message = "^Expected '//' to end the alignment, found end of file$"
        with self.assertRaisesRegex(ValueError, message):
            list(Align.parse(stream, "stockholm"))

    def test_block_order(self):
        """Read a block that lists the sequences in another order."""
        stream = StringIO("""\
# STOCKHOLM 1.0
A ACGTA
B AC-TA

B GG-GG
A CCCCC
//
""")
        alignment = Align.read(stream, "stockholm")
        self.assertEqual(alignment.shape, (2, 10))
        self.assertEqual([record.id for record in alignment.sequences], ["A", "B"])
        self.assertEqual(alignment[0], "ACGTACCCCC")
        self.assertEqual(alignment[1], "AC-TAGG-GG")

    def test_block_widths(self):
        """Read blocks of different widths."""
        stream = StringIO("""\
# STOCKHOLM 1.0
A ACGTA
B AC-TA

A CCC
B GGG
//
""")
        alignment = Align.read(stream, "stockholm")
        self.assertEqual(alignment.shape, (2, 8))
        self.assertEqual(alignment[0], "ACGTACCC")
        self.assertEqual(alignment[1], "AC-TAGGG")

    def test_hmmalign_style(self):
        """Join #=GR and #=GC pieces, with a shorter last block."""
        stream = StringIO("""\
# STOCKHOLM 1.0
#=GS s1 DE first
s1         ACDEFGHIKL
#=GR s1 PP 89******99
s2         ACDEF.GHIK
#=GR s2 PP 89***.****
#=GC PP_cons ********9*
#=GC RF      xxxxx.xxxx

s1         MNPQ
#=GR s1 PP **97
s2         MNPQ
#=GR s2 PP ****
#=GC PP_cons ****
#=GC RF      xxxx
//
""")
        alignment = Align.read(stream, "stockholm")
        self.assertEqual(alignment.shape, (2, 14))
        self.assertEqual(alignment[0], "ACDEFGHIKLMNPQ")
        self.assertEqual(alignment[1], "ACDEF-GHIKMNPQ")
        self.assertEqual(alignment.sequences[0].description, "first")
        self.assertEqual(
            alignment.sequences[0].letter_annotations,
            {"posterior probability": "89******99**97"},
        )
        self.assertEqual(
            alignment.sequences[1].letter_annotations,
            {"posterior probability": "89***********"},
        )
        self.assertEqual(
            alignment.column_annotations,
            {
                "consensus posterior probability": "********9*****",
                "reference coordinate annotation": "xxxxx.xxxxxxxx",
            },
        )
        self.check_write_read(alignment)

    def test_repeats_not_in_blocks(self):
        """Reject repeated names that do not form whole blocks."""
        cases = {
            "A,B,A": "A ACGT\nB ACGT\nA AC-T\n",
            "A,A,B": "A ACGT\nA ACGA\nB AC-T\n",
            "A,B,C,B": "A ACGT\nB ACGT\nC ACGT\nB AC-T\n",
            "block 2 missing a name": "A ACGTA\nB ACGTA\n\nA CCCCC\n",
            "new name in block 2": "A ACGTA\nB ACGTA\n\nA CCCCC\nB GGGGG\nC TTTTT\n",
            "name twice in block 2": "A ACGTA\nB ACGTA\n\nA CCCCC\nA GGGGG\nB TTTTT\n",
            "block 3 before block 2 ends": "A ACGTA\nB ACGTA\n\nA CCC\n\nA GG\nB GG\n",
        }
        for case, sequences in cases.items():
            with self.subTest(case=case):
                stream = StringIO(f"# STOCKHOLM 1.0\n{sequences}//\n")
                with self.assertRaisesRegex(
                    ValueError, "^Sequence names repeat, but not as blocks"
                ):
                    Align.read(stream, "stockholm")

    def test_widths_within_block(self):
        """Reject a block whose sequences differ in width."""
        # The joined sequences would have the same length, but misaligned.
        stream = StringIO("""\
# STOCKHOLM 1.0
A ACGTA
B ACG

A CCC
B GGGGG
//
""")
        with self.assertRaisesRegex(
            ValueError, "^Aligned sequence B consists of 3 letters, expected 5 letters$"
        ):
            Align.read(stream, "stockholm")
        # The same rule, and message, for a single block.
        stream = StringIO("# STOCKHOLM 1.0\nA ACGT\nB ACA\n//\n")
        with self.assertRaisesRegex(
            ValueError, "^Aligned sequence B consists of 3 letters, expected 4 letters$"
        ):
            Align.read(stream, "stockholm")

    def test_markup_widths(self):
        """Reject #=GR or #=GC pieces that do not match their block's width."""
        # Pieces of widths 4 and 4 have the total width of blocks 5 and 3,
        # but would shift the annotation across the block boundary.
        cases = {
            "#=GR": (
                "A ACGTA\n#=GR A SS <<<<\nB ACGTA\n\nA CCC\n#=GR A SS >>>>\nB GGG\n",
                "^#=GR SS line of A has length 4, expected 5$",
            ),
            "#=GC": (
                (
                    "A ACGTA\nB ACGTA\n#=GC SS_cons <<<<\n\n"
                    "A CCC\nB GGG\n#=GC SS_cons >>>>\n"
                ),
                (
                    r"^#=GC SS_cons lines have lengths \[4, 4\], expected the "
                    r"block widths \[5, 3\]$"
                ),
            ),
            "#=GC in one block only": (
                "A ACGTA\nB ACGTA\n#=GC SS_cons <<<>>>>>\n\nA CCC\nB GGG\n",
                (
                    r"^#=GC SS_cons lines have lengths \[8\], expected the "
                    r"block widths \[5, 3\]$"
                ),
            ),
            "#=GC in a single block": (
                "A ACGT\nB ACGT\n#=GC SS_cons <XX>>\n",
                (
                    r"^#=GC SS_cons lines have lengths \[5\], expected the "
                    r"block widths \[4\]$"
                ),
            ),
            "#=GR twice in one block": (
                "A ACGTA\n#=GR A SS <<<<<\n#=GR A SS >>>>>\nB ACGTA\n",
                "^Expected one #=GR SS line for A in this block, found a second one:",
            ),
            # Over two blocks the two pieces would add up to the sequence
            # length, so the total length check alone would not catch these.
            "#=GR twice in block 1, not in block 2": (
                (
                    "A ACGTA\n#=GR A SS <<<<<\n#=GR A SS >>>>>\nB ACGTA\n\n"
                    "A CCCCC\nB GGGGG\n"
                ),
                "^Expected one #=GR SS line for A in this block, found a second one:",
            ),
            "#=GR twice in block 2, not in block 1": (
                (
                    "A ACGTA\nB ACGTA\n\n"
                    "A CCCCC\n#=GR A SS <<<<<\n#=GR A SS >>>>>\nB GGGGG\n"
                ),
                "^Expected one #=GR SS line for A in this block, found a second one:",
            ),
        }
        for case, (sequences, message) in cases.items():
            with self.subTest(case=case):
                stream = StringIO(f"# STOCKHOLM 1.0\n{sequences}//\n")
                with self.assertRaisesRegex(ValueError, message):
                    Align.read(stream, "stockholm")
        # A #=GC line may come before the sequences of its block.
        stream = StringIO("""\
# STOCKHOLM 1.0
#=GC SS_cons <<<<<
A ACGTA
B ACGTA

#=GC SS_cons >>>
A CCC
B GGG
//
""")
        alignment = Align.read(stream, "stockholm")
        self.assertEqual(
            alignment.column_annotations,
            {"consensus secondary structure": "<<<<<>>>"},
        )

    def test_gr_after_other_sequence(self):
        """Reject a #=GR line that does not follow its own sequence."""
        stream = StringIO("""\
# STOCKHOLM 1.0
A ACGTA
B ACGTA
#=GR A SS <<<<<

A CCCCC
B GGGGG
//
""")
        with self.assertRaisesRegex(ValueError, "^Expected #=GR line for B "):
            Align.read(stream, "stockholm")

    def test_gr_before_any_sequence(self):
        """Reject a #=GR line that precedes every sequence of its alignment."""
        # The first alignment's last sequence name must not carry over.
        stream = StringIO("""\
# STOCKHOLM 1.0
A ACGT
//
# STOCKHOLM 1.0
#=GR A SS <<<<
A ACGT
//
""")
        with self.assertRaisesRegex(ValueError, "^Expected #=GR line for None "):
            list(Align.parse(stream, "stockholm"))
        # A #=GS line naming the sequence does not make it the preceding one.
        stream = StringIO("# STOCKHOLM 1.0\n#=GS A DE x\n#=GR A SS <<<<\nA ACGT\n//\n")
        with self.assertRaisesRegex(ValueError, "^Expected #=GR line for None "):
            Align.read(stream, "stockholm")

    def test_gr_without_annotation(self):
        """Reject a #=GR line lacking its feature or annotation."""
        for gr in ("#=GR A SS", "#=GR A"):
            with self.subTest(gr=gr):
                stream = StringIO(f"# STOCKHOLM 1.0\nA ACGT\n{gr}\nB AC-T\n//\n")
                message = "^Expected '#=GR <seqname> <feature> <annotation>', found:"
                with self.assertRaisesRegex(ValueError, message):
                    Align.read(stream, "stockholm")

    def test_bare_or_tab_separated_markup(self):
        """Read tab-separated markup lines, and reject a markup tag on its own."""
        for tag in ("#=GF", "#=GC", "#=GS", "#=GR"):
            with self.subTest(tag=tag):
                stream = StringIO(f"# STOCKHOLM 1.0\nA ACGT\n{tag}\n//\n")
                with self.assertRaisesRegex(ValueError, f"^Expected '{tag} <"):
                    Align.read(stream, "stockholm")
        stream = StringIO(
            "# STOCKHOLM 1.0\n"
            "#=GF\tID\tfoo\n"
            "#=GS\tA\tAC\tX1\n"
            "A ACGT\n"
            "#=GR\tA\tSS\t<..>\n"
            "#=GC\tSS_cons\t<<>>\n"
            "//\n"
        )
        alignment = Align.read(stream, "stockholm")
        self.assertEqual(alignment.annotations, {"identifier": "foo"})
        self.assertEqual(alignment.sequences[0].annotations, {"accession": "X1"})
        self.assertEqual(
            alignment.sequences[0].letter_annotations, {"secondary structure": "<..>"}
        )
        self.assertEqual(
            alignment.column_annotations, {"consensus secondary structure": "<<>>"}
        )

    def test_gs_between_sequence_and_gr(self):
        """Accept a #=GS line for another sequence between a sequence and its #=GR."""
        stream = StringIO("""\
# STOCKHOLM 1.0
A AC
#=GS B DE The other sequence
#=GR A SS <<
B AC

A GT
#=GR A SS >>
B GT
//
""")
        alignment = Align.read(stream, "stockholm")
        self.assertEqual(
            alignment.sequences[0].letter_annotations,
            {"secondary structure": "<<>>"},
        )
        self.assertEqual(alignment.sequences[1].description, "The other sequence")

    def test_missing_header(self):
        """Reject lines before the header, but skip comments outside alignments."""
        for text in (
            "seq1 ACGT\n//\n",
            "#=GF ID x\n//\n",
            "#=GS a AC x\n//\n",
            "#=GC SS_cons ....\n//\n",
            "#=GR a SS ....\n//\n",
            "//\n",
            "# STOCKHOLM 1.0\nseq1 ACGT\n//\nseq2 ACGT\n//\n",
        ):
            with self.subTest(text=text):
                message = "^Expected the '# STOCKHOLM 1.0' header, found:"
                with self.assertRaisesRegex(ValueError, message):
                    list(Align.parse(StringIO(text), "stockholm"))
        stream = StringIO("# comment\n# STOCKHOLM 1.0\nseq1 ACGT\n//\n# comment\n")
        self.assertEqual(len(list(Align.parse(stream, "stockholm"))), 1)

    def test_no_sequences(self):
        """Reject an alignment with no sequence lines."""
        for text in (
            "# STOCKHOLM 1.0\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID x\n//\n",
            "# STOCKHOLM 1.0\n#=GC SS_cons ....\n//\n",
        ):
            with self.subTest(text=text):
                message = "^Found '//' before any sequence lines$"
                with self.assertRaisesRegex(ValueError, message):
                    Align.read(StringIO(text), "stockholm")

    def test_gf_feature_before_its_opener(self):
        """Reject #=GF RM, RT, DC or NL lines before the RN, DR or NE they belong to."""
        for feature, opener in (("RM", "RN"), ("RT", "RN"), ("DC", "DR"), ("NL", "NE")):
            with self.subTest(feature=feature):
                stream = StringIO(f"# STOCKHOLM 1.0\n#=GF {feature} x\nA ACGT\n//\n")
                message = f"^Expected a #=GF {opener} line before:"
                with self.assertRaisesRegex(ValueError, message):
                    Align.read(stream, "stockholm")


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
