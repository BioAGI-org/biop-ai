# Copyright 2006-2016 by Peter Cock.  All rights reserved.
# Copyright 2021 by Michiel de Hoon.  All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Bio.Align support for alignment files in the Stockholm file format.

You are expected to use this module via the Bio.Align functions.

For example, consider this alignment from PFAM for the HAT helix motif::

    # STOCKHOLM 1.0
    #=GF ID   HAT
    #=GF AC   PF02184.18
    #=GF DE   HAT (Half-A-TPR) repeat
    #=GF AU   SMART;
    #=GF SE   Alignment kindly provided by SMART
    #=GF GA   21.00 21.00;
    #=GF TC   21.00 21.00;
    #=GF NC   20.90 20.90;
    #=GF BM   hmmbuild HMM.ann SEED.ann
    #=GF SM   hmmsearch -Z 57096847 -E 1000 --cpu 4 HMM pfamseq
    #=GF TP   Repeat
    #=GF CL   CL0020
    #=GF RN   [1]
    #=GF RM   9478129
    #=GF RT   The HAT helix, a repetitive motif implicated in RNA processing.
    #=GF RA   Preker PJ, Keller W;
    #=GF RL   Trends Biochem Sci 1998;23:15-16.
    #=GF DR   INTERPRO; IPR003107;
    #=GF DR   SMART; HAT;
    #=GF DR   SO; 0001068; polypeptide_repeat;
    #=GF CC   The HAT (Half A TPR) repeat is found in several RNA processing
    #=GF CC   proteins [1].
    #=GF SQ   3
    #=GS CRN_DROME/191-222     AC P17886.2
    #=GS CLF1_SCHPO/185-216    AC P87312.1
    #=GS CLF1_SCHPO/185-216    DR PDB; 3JB9 R; 185-216;
    #=GS O16376_CAEEL/201-233  AC O16376.2
    CRN_DROME/191-222                KEIDRAREIYERFVYVH.PDVKNWIKFARFEES
    CLF1_SCHPO/185-216               HENERARGIYERFVVVH.PEVTNWLRWARFEEE
    #=GR CLF1_SCHPO/185-216    SS    --HHHHHHHHHHHHHHS.--HHHHHHHHHHHHH
    O16376_CAEEL/201-233             KEIDRARSVYQRFLHVHGINVQNWIKYAKFEER
    #=GC SS_cons                     --HHHHHHHHHHHHHHS.--HHHHHHHHHHHHH
    #=GC seq_cons                    KEIDRARuIYERFVaVH.P-VpNWIKaARFEEc
    //

Parsing this file using Bio.Align stores the alignment, its annotations, as
well as the sequences and their annotations::

    >>> from Bio.Align import stockholm
    >>> alignments = stockholm.AlignmentIterator("Stockholm/example.sth")
    >>> alignment = next(alignments)
    >>> alignment.shape
    (3, 33)
    >>> alignment[0]
    'KEIDRAREIYERFVYVH-PDVKNWIKFARFEES'

Alignment meta-data are stored in alignment.annotations::

    >>> alignment.annotations["accession"]
    'PF02184.18'
    >>> alignment.annotations["references"][0]["title"]
    'The HAT helix, a repetitive motif implicated in RNA processing.'

Annotations of alignment columns are stored in alignment.column_annotations::

    >>> alignment.column_annotations["consensus secondary structure"]
    '--HHHHHHHHHHHHHHS.--HHHHHHHHHHHHH'

Sequences and their annotations are stored in alignment.sequences::

   >>> alignment.sequences[0].id
   'CRN_DROME/191-222'
   >>> alignment.sequences[0].seq
   Seq('KEIDRAREIYERFVYVHPDVKNWIKFARFEES')
   >>> alignment.sequences[1].letter_annotations["secondary structure"]
   '--HHHHHHHHHHHHHHS--HHHHHHHHHHHHH'

Slicing specific columns of an alignment will slice any per-column-annotations:

    >>> alignment.column_annotations["consensus secondary structure"]
    '--HHHHHHHHHHHHHHS.--HHHHHHHHHHHHH'
    >>> part_alignment = alignment[:,10:20]
    >>> part_alignment.column_annotations["consensus secondary structure"]
    'HHHHHHS.--'
"""

import textwrap
from collections import defaultdict

import numpy as np

from Bio.Align import Alignment
from Bio.Align import interfaces
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


class _StockholmState:
    """Mutable parse state for a single Stockholm alignment (PRIVATE)."""

    def __init__(self):
        self.records = []
        # The aligned sequences may be split over several blocks, each
        # listing every sequence once; store the pieces of each
        # sequence, and the width of each block, as they are read.
        self.aligned_sequences = {}  # seqname -> list of pieces
        self.widths = []  # of each block
        self.seqname = None  # of the last sequence line, which #=GR follows
        self.gr_features = set()  # of the #=GR lines read for it so far
        self.operations = bytearray()
        self.references = []
        self.reference_comments = []
        self.database_references = []
        self.nested_domains = []
        self.gf = defaultdict(list)
        self.gc = {}
        self.gc_widths = defaultdict(list)  # of the pieces of each feature
        self.gs = defaultdict(lambda: {"DR": []})
        self.gr = defaultdict(lambda: defaultdict(str))


class AlignmentIterator(interfaces.AlignmentIterator):
    """Alignment iterator for alignment files in the Stockholm format.

    The file may contain multiple concatenated alignments, which are loaded
    and returned incrementally.

    Alignment meta-data (lines starting with #=GF) are stored in the dictionary
    alignment.annotations. Column annotations (lines starting with #=GC) are
    stored in the dictionary alignment.column_annotations. Sequence names are
    stored in record.id. Sequence record meta-data (lines starting with #=GS)
    are stored in the dictionary record.annotations. Sequence letter
    annotations (lines starting with #=GR) are stored in the dictionary
    record.letter_annotations.

    Interleaved alignments are read: the aligned sequences may be split over
    several blocks, each listing every sequence once, in any order. Blank
    lines between blocks are optional. Within a block, the sequences and
    their #=GR and #=GC lines must all have the same width. The pieces of
    each sequence, and of each #=GR and #=GC line, are joined in block order.
    A sequence name that repeats in any other way raises a ValueError.

    For more information on the file format, please see:
    http://sonnhammer.sbc.su.se/Stockholm.html
    https://en.wikipedia.org/wiki/Stockholm_format
    """

    fmt = "Stockholm"

    gf_mapping = {
        "ID": "identifier",
        "AC": "accession",
        "DE": "definition",
        "AU": "author",
        "SE": "source of seed",
        "SS": "source of structure",
        "GA": "gathering method",
        "TC": "trusted cutoff",
        "NC": "noise cutoff",
        "BM": "build method",
        "SM": "search method",
        "TP": "type",
        "PI": "previous identifier",
        "CC": "comment",
        "CL": "clan",
        "WK": "wikipedia",
        "CB": "calibration method",
        "**": "**",  # Found in Rfam
    }

    gr_mapping = {
        "SS": "secondary structure",
        "PP": "posterior probability",
        "CSA": "Catalytic Site Atlas",  # used in CATH
        # These features are included in the Stockholm file format
        # documentation, but currently not used in the PFAM, RFAM, and CATH
        # databases:
        "SA": "surface accessibility",
        "TM": "transmembrane",
        "LI": "ligand binding",
        "AS": "active site",
        "pAS": "active site - Pfam predicted",
        "sAS": "active site - from SwissProt",
        "IN": "intron",
    }

    gc_mapping = {
        "RF": "reference coordinate annotation",
        "seq_cons": "consensus sequence",
        "scorecons": "consensus score",  # used in CATH
        "scorecons_70": "consensus score 70",  # used in CATH
        "scorecons_80": "consensus score 80",  # used in CATH
        "scorecons_90": "consensus score 90",  # used in CATH
        # This feature is included in the Stockholm file format
        # documentation, but currently not used in the PFAM, RFAM,
        # and CATH databases:
        "MM": "model mask",
    }
    # Add *_cons from GR mapping:
    for key, value in gr_mapping.items():
        gc_mapping[key + "_cons"] = "consensus " + value

    # These GC keywords are used in Rfam:
    for keyword in (
        "RNA_elements",
        "RNA_structural_element",
        "RNA_structural_elements",
        "RNA_ligand_AdoCbl",
        "RNA_ligand_AqCbl",
        "RNA_ligand_FMN",
        "RNA_ligand_Guanidinium",
        "RNA_ligand_SAM",
        "RNA_ligand_THF_1",
        "RNA_ligand_THF_2",
        "RNA_ligand_TPP",
        "RNA_ligand_preQ1",
        "RNA_motif_k_turn",
        "Repeat_unit",
        "2L3J_B_SS",
        "CORE",
        "PK",
        "PK_SS",
        "cons",
    ):
        gc_mapping[keyword] = keyword.replace("_", " ")
    gs_mapping = {
        "AC": "accession",
        # "DE": description,  # handled separately
        # "DR": "database_references",  # handled separately
        "OS": "organism",
        # These two features are included in the Stockholm file
        # format documentation, but currently not used in the PFAM,
        # RFAM, and CATH databases:
        "OC": "organism classification",
        "LO": "look",
    }

    @staticmethod
    def _store_per_file_annotations(alignment, gf, rows):
        for key, value in gf.items():
            if key == "WK":
                lines = iter(value)
                references = []
                for line in lines:
                    reference = ""
                    while line.endswith("/"):
                        reference += line[:-1]
                        line = next(lines)
                    reference += line
                    references.append(reference)
                value = references
            elif key in ("SM", "CC", "**"):
                value = " ".join(value)
            elif key == "SQ":
                if len(value) != 1:
                    raise ValueError(f"Expected one #=GF SQ line, found {len(value)}")
                if int(value.pop()) != rows:
                    raise ValueError("Inconsistent number of sequences in alignment")
                continue
            elif key == "AU":
                pass
            else:
                if len(value) != 1:
                    raise ValueError(
                        f"Expected one #=GF {key} line, found {len(value)}: {value}"
                    )
                value = value.pop()
            try:
                alignment.annotations[AlignmentIterator.gf_mapping[key]] = value
            except KeyError:
                pass

    @staticmethod
    def _store_per_column_annotations(alignment, gc, skipped_columns):
        if gc:
            alignment.column_annotations = {}
            for key, value in gc.items():
                if skipped_columns.size > 0:
                    value = "".join(
                        letter
                        for index, letter in enumerate(value)
                        if index not in skipped_columns
                    )
                alignment.column_annotations[
                    AlignmentIterator.gc_mapping.get(key, key)
                ] = value

    @staticmethod
    def _store_per_sequence_annotations(alignment, gs):
        for seqname, annotations in gs.items():
            for record in alignment.sequences:
                if record.id == seqname:
                    break
            else:
                raise ValueError(f"Failed to find seqname {seqname}")
            for key, value in annotations.items():
                if key == "DE":
                    record.description = value
                elif key == "DR":
                    record.dbxrefs = value
                else:
                    record.annotations[AlignmentIterator.gs_mapping.get(key, key)] = (
                        value
                    )

    @staticmethod
    def _store_per_sequence_and_per_column_annotations(
        alignment, gr, aligned_sequences, skipped_columns
    ):
        rows = {}
        for row, record in enumerate(alignment.sequences):
            rows.setdefault(record.id, row)
        skipped_columns = set(skipped_columns.tolist())
        for seqname, letter_annotations in gr.items():
            try:
                row = rows[seqname]
            except KeyError:
                raise ValueError(f"Failed to find seqname {seqname}") from None
            record = alignment.sequences[row]
            aligned_sequence = aligned_sequences[row]
            for key, letter_annotation in letter_annotations.items():
                feature = AlignmentIterator.gr_mapping.get(key, key)
                if skipped_columns:
                    letter_annotation = "".join(
                        letter
                        for index, letter in enumerate(letter_annotation)
                        if index not in skipped_columns
                    )
                if len(letter_annotation) != len(aligned_sequence):
                    raise ValueError(
                        f"#=GR {key} line of {seqname} has length "
                        f"{len(letter_annotation)}, expected {len(aligned_sequence)}"
                    )
                # One character per alignment column: keep those in the
                # columns where this sequence has a letter, drop its gaps.
                record.letter_annotations[feature] = "".join(
                    letter
                    for letter, residue in zip(letter_annotation, aligned_sequence)
                    if residue != ord("-")
                )

    @staticmethod
    def _check_blocks_complete(aligned_sequences, widths):
        """Raise ValueError unless every sequence has a piece in every block (PRIVATE)."""
        if any(len(pieces) != len(widths) for pieces in aligned_sequences.values()):
            raise ValueError(
                "Sequence names repeat, but not as blocks that each list all "
                f"{len(aligned_sequences)} sequences once"
            )

    @staticmethod
    def _parse_sequence_line(line, state):
        # Format: "<seqname> <sequence>"
        try:
            seqname, aligned_sequence = line.split(None, 1)
        except ValueError:
            # This might be someone attempting to store a zero length sequence?
            raise ValueError(
                "Could not split line into sequence name and aligned sequence:\n" + line
            ) from None
        pieces = state.aligned_sequences.setdefault(seqname, [])
        if len(pieces) == len(state.widths):
            # This sequence has a piece in every block read so far,
            # so it starts a new block; the previous one must be
            # complete. The first sequence line starts the first.
            AlignmentIterator._check_blocks_complete(
                state.aligned_sequences, state.widths
            )
            state.widths.append(len(aligned_sequence))
            state.operations.extend(b"M" * len(aligned_sequence))
        elif len(aligned_sequence) != state.widths[-1]:
            raise ValueError(
                f"Aligned sequence {seqname} consists of {len(aligned_sequence)} "
                f"letters, expected {state.widths[-1]} letters"
            )
        offset = len(state.operations) - state.widths[-1]  # columns before this block
        for i, letter in enumerate(aligned_sequence, offset):
            if letter == "-":
                if state.operations[i] == ord("I"):
                    raise ValueError(
                        f"Expected '.' in insert column {i + 1} of "
                        f"{seqname}, as in earlier sequences; found '-'"
                    )
                state.operations[i] = ord("D")  # deletion
            elif letter == ".":
                if state.operations[i] == ord("D"):
                    raise ValueError(
                        f"Expected '-' in match column {i + 1} of "
                        f"{seqname}, as in earlier sequences; found '.'"
                    )
                state.operations[i] = ord("I")  # insertion
        if not pieces:  # the first block introduces the sequences
            state.records.append(SeqRecord(None, id=seqname, description=""))
        pieces.append(aligned_sequence.replace(".", "-"))
        state.seqname = seqname
        state.gr_features = set()

    @staticmethod
    def _parse_gf_line(line, state):
        # Generic per-File annotation, free text
        # Format: #=GF <feature> <free text>
        try:
            feature, text = line[5:].strip().split(None, 1)
        except ValueError:
            raise ValueError(
                f"Expected '#=GF <feature> <text>', found:\n{line}"
            ) from None
        # These features add to the reference, database reference or
        # nested domain that the last RN, DR or NE line started.
        opener, started = {
            "RM": ("RN", state.references),
            "RT": ("RN", state.references),
            "RA": ("RN", state.references),
            "RL": ("RN", state.references),
            "DC": ("DR", state.database_references),
            "NL": ("NE", state.nested_domains),
        }.get(feature, (None, True))
        if not started:
            raise ValueError(f"Expected a #=GF {opener} line before:\n{line}")
        if feature == "RN":
            if not (text.startswith("[") and text.endswith("]")):
                raise ValueError(
                    f"Expected a reference number in square brackets, found:\n{line}"
                )
            reference = defaultdict(list)
            reference["number"] = int(text[1:-1])
            if state.reference_comments:
                reference["comment"] = " ".join(state.reference_comments)
                state.reference_comments = []
            state.references.append(reference)
        elif feature == "RM":
            reference = state.references[-1]
            if reference["medline"]:
                raise ValueError(
                    f"Expected one #=GF RM line for reference "
                    f"{reference['number']}, found a second one:\n{line}"
                )
            reference["medline"] = text
        elif feature in ("RT", "RA", "RL"):
            key = {"RT": "title", "RA": "author", "RL": "location"}[feature]
            state.references[-1][key].append(text)
        elif feature == "RC":
            state.reference_comments.append(text)
        elif feature == "DR":
            state.database_references.append({"reference": text})
        elif feature == "DC":
            database_reference = state.database_references[-1]
            if "comment" in database_reference:
                raise ValueError(
                    f"Expected one #=GF DC line for database reference "
                    f"{database_reference['reference']}, found a second one:\n{line}"
                )
            database_reference["comment"] = text
        elif feature == "NE":
            state.nested_domains.append({"accession": text})
        elif feature == "NL":
            nested_domain = state.nested_domains[-1]
            if "location" in nested_domain:
                raise ValueError(
                    f"Expected one #=GF NL line for nested domain "
                    f"{nested_domain['accession']}, found a second one:\n{line}"
                )
            nested_domain["location"] = text
        else:
            # Each feature key could be used more than once,
            # so store the entries as a list of strings.
            state.gf[feature].append(text)

    @staticmethod
    def _parse_gc_line(line, state):
        # Generic per-Column annotation, exactly 1 char per column
        # Format: "#=GC <feature> <exactly 1 char per column>"
        try:
            feature, text = line[5:].strip().split(None, 2)
        except ValueError:
            raise ValueError(
                f"Expected '#=GC <feature> <annotation>', found:\n{line}"
            ) from None
        text = text.strip()
        state.gc[feature] = state.gc.get(feature, "") + text
        # Might be interleaved blocks; the widths are checked at //
        state.gc_widths[feature].append(len(text))

    @staticmethod
    def _parse_gs_line(line, state):
        # Generic per-Sequence annotation, free text
        # Format: "#=GS <seqname> <feature> <free text>"
        # Not state.seqname: a #=GS line may name another sequence, and
        # must not break the link from a sequence line to its #=GR.
        try:
            name, feature, text = line[5:].strip().split(None, 2)
        except ValueError:
            # Free text can sometimes be empty, which a one line split throws an error for.
            # See https://github.com/biopython/biopython/issues/2982 for more details
            try:
                name, feature = line[5:].strip().split(None, 1)
            except ValueError:
                raise ValueError(
                    f"Expected '#=GS <seqname> <feature> <text>', found:\n{line}"
                ) from None
            text = ""
        if feature == "DR":
            state.gs[name][feature].append(text)
        else:
            if feature in state.gs[name]:
                raise ValueError(
                    f"Expected one #=GS {feature} line for {name}, "
                    f"found a second one:\n{line}"
                )
            state.gs[name][feature] = text

    @staticmethod
    def _parse_gr_line(line, state):
        # Generic per-Sequence AND per-Column markup
        # Format: "#=GR <seqname> <feature> <exactly 1 char per column>"
        terms = line[5:].split(None, 2)
        if len(terms) != 3:
            raise ValueError(
                f"Expected '#=GR <seqname> <feature> <annotation>', found:\n{line}"
            )
        if terms[0] != state.seqname:
            raise ValueError(
                f"Expected #=GR line for {state.seqname} (the preceding "
                f"sequence), found:\n{line}"
            )
        feature = terms[1]
        if feature in state.gr_features:
            raise ValueError(
                f"Expected one #=GR {feature} line for {state.seqname} in "
                f"this block, found a second one:\n{line}"
            )
        state.gr_features.add(feature)
        text = terms[2].strip()
        if len(text) != state.widths[-1]:  # the width of seqname's block
            raise ValueError(
                f"#=GR {feature} line of {state.seqname} has length "
                f"{len(text)}, expected {state.widths[-1]}"
            )
        state.gr[state.seqname][feature] += text  # append to any previous piece

    @classmethod
    def _finalize_alignment(cls, state):
        if not state.aligned_sequences:
            raise ValueError("Found '//' before any sequence lines")
        cls._check_blocks_complete(state.aligned_sequences, state.widths)
        for feature, lengths in state.gc_widths.items():
            # A #=GC line may come before or after the sequences of
            # its block, so match the pieces to the blocks by order.
            if lengths != state.widths:
                raise ValueError(
                    f"#=GC {feature} lines have lengths {lengths}, "
                    f"expected the block widths {state.widths}"
                )
        aligned_sequences = [
            "".join(pieces) for pieces in state.aligned_sequences.values()
        ]
        aligned_sequences = np.array(
            [np.frombuffer(row.encode(), np.int8) for row in aligned_sequences]
        )
        skipped_columns = np.nonzero((aligned_sequences == ord("-")).all(0))[0]
        aligned_sequences = np.delete(aligned_sequences, skipped_columns, 1)
        aligned_sequences = [row.tobytes() for row in aligned_sequences]
        sequences, coordinates = Alignment.parse_printed_alignment(aligned_sequences)
        for sequence, record in zip(sequences, state.records):
            record.seq = Seq(sequence)
        alignment = Alignment(state.records, coordinates)
        for index in sorted(skipped_columns, reverse=True):
            del state.operations[index]
        alignment.operations = state.operations
        alignment.annotations = {}
        if state.references:
            references = []
            for entry in state.references:
                reference = dict(entry)
                for key in ("title", "author", "location"):
                    reference[key] = " ".join(reference[key])
                references.append(reference)
            alignment.annotations["references"] = references
        if state.database_references:
            alignment.annotations["database references"] = state.database_references
        if state.nested_domains:
            alignment.annotations["nested domains"] = state.nested_domains
        rows, _columns = alignment.shape
        cls._store_per_file_annotations(alignment, state.gf, rows)
        cls._store_per_column_annotations(alignment, state.gc, skipped_columns)
        cls._store_per_sequence_annotations(alignment, state.gs)
        cls._store_per_sequence_and_per_column_annotations(
            alignment, state.gr, aligned_sequences, skipped_columns
        )
        return alignment

    def _read_next_alignment(self, stream):
        state = None  # until the header starts an alignment
        markup_handlers = {
            "#=GF": self._parse_gf_line,
            "#=GC": self._parse_gc_line,
            "#=GS": self._parse_gs_line,
            "#=GR": self._parse_gr_line,
        }
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if line == "# STOCKHOLM 1.0":
                if state is not None:
                    raise ValueError(
                        "Expected '//' to end the alignment, found the next "
                        "'# STOCKHOLM 1.0' header"
                    )
                state = _StockholmState()
            elif state is None:
                if line.startswith("#") and not line.startswith("#="):
                    continue  # a comment outside an alignment
                raise ValueError(
                    f"Expected the '# STOCKHOLM 1.0' header, found:\n{line}"
                )
            elif line == "//":
                return self._finalize_alignment(state)
            elif not line.startswith("#"):
                self._parse_sequence_line(line, state)
            else:
                # The markup tag is followed by a space or a tab; compare it
                # without that, so that a bare tag is not taken for a comment.
                handler = markup_handlers.get(line[:5].rstrip())
                if handler is not None:
                    handler(line, state)
        if state is not None:
            raise ValueError("Expected '//' to end the alignment, found end of file")


class AlignmentWriter(interfaces.AlignmentWriter):
    """Alignment file writer for the Stockholm file format."""

    gf_mapping = {value: key for key, value in AlignmentIterator.gf_mapping.items()}
    gs_mapping = {value: key for key, value in AlignmentIterator.gs_mapping.items()}
    gr_mapping = {value: key for key, value in AlignmentIterator.gr_mapping.items()}
    gc_mapping = {value: key for key, value in AlignmentIterator.gc_mapping.items()}

    fmt = "Stockholm"

    def _format_gf_annotations(self, alignment_annotations, rows):
        def entries(key):
            value = alignment_annotations.get(key)
            return () if value is None else value

        lines = []
        # #=GF Above the alignment; alignment.annotations
        for key, feature in self.gf_mapping.items():
            if key == "comment":
                # write this last
                continue
            value = alignment_annotations.get(key)
            if value is not None:
                if key in ("author", "wikipedia"):
                    for item in value:
                        lines.append(f"#=GF {feature}   {item}\n")
                else:
                    lines.append(f"#=GF {feature}   {value}\n")
        for nested_domain in entries("nested domains"):
            if (accession := nested_domain.get("accession")) is not None:
                lines.append(f"#=GF NE   {accession}\n")
            if (location := nested_domain.get("location")) is not None:
                lines.append(f"#=GF NL   {location}\n")
        for reference in entries("references"):
            lines.append(
                AlignmentWriter._format_long_text(
                    "#=GF RC   ", reference.get("comment")
                )
            )
            lines.append(f"#=GF RN   [{reference['number']}]\n")
            lines.append(f"#=GF RM   {reference['medline']}\n")
            lines.append(
                AlignmentWriter._format_long_text("#=GF RT   ", reference["title"])
            )
            lines.append(f"#=GF RA   {reference['author']}\n")
            lines.append(f"#=GF RL   {reference['location']}\n")
        for database_reference in entries("database references"):
            lines.append(f"#=GF DR   {database_reference['reference']}\n")
            if (comment := database_reference.get("comment")) is not None:
                lines.append(f"#=GF DC   {comment}\n")
        if (comment := alignment_annotations.get("comment")) is not None:
            prefix = "#=GF %s   " % self.gf_mapping["comment"]
            lines.append(AlignmentWriter._format_long_text(prefix, comment))
        known_extra = {"nested domains", "references", "database references"}
        for key in alignment_annotations:
            if key not in self.gf_mapping and key not in known_extra:
                raise ValueError(
                    "Unknown annotation %s found in alignment.annotations" % key
                )
        lines.append("#=GF SQ   %i\n" % rows)
        return lines

    def format_alignment(self, alignment):
        """Return a string with a single alignment in the Stockholm format."""
        rows, columns = alignment.shape

        if rows == 0:
            raise ValueError("Must have at least one sequence")
        if columns == 0:
            raise ValueError("Non-empty sequences are required")

        alignment_annotations = getattr(alignment, "annotations", {})
        lines = ["# STOCKHOLM 1.0\n"]
        lines.extend(self._format_gf_annotations(alignment_annotations, rows))
        # #=GS Above the alignment or just below the corresponding sequence;
        #    record.annotations
        # #=GR Just below the corresponding sequence;
        #    record.letter_annotations
        width = max(len(record.id) for record in alignment.sequences)
        start = max(width, 20) + 12
        for record in alignment.sequences:
            name = record.id.ljust(width)
            for key, value in record.annotations.items():
                feature = self.gs_mapping.get(key, key)
                lines.append(f"#=GS {name}  {feature} {value}\n")
            if record.description:
                lines.append(f"#=GS {name}  DE {record.description}\n")
            for value in record.dbxrefs:
                lines.append(f"#=GS {name}  DR {value}\n")

        try:
            operations = alignment.operations
        except AttributeError:
            operations = bytes(b"M" * columns)
        else:
            if len(operations) != columns:
                raise ValueError(
                    f"Expected one operation per alignment column ({columns}), "
                    f"found {len(operations)} in alignment.operations"
                )
        for aligned_sequence, record in zip(alignment, alignment.sequences):
            aligned_sequence = "".join(
                "." if letter == "-" and operation == ord("I") else letter
                for operation, letter in zip(operations, aligned_sequence)
            )
            lines.extend(
                AlignmentWriter._format_record(width, start, aligned_sequence, record)
            )
        # #=GC Below the alignment;
        #    alignment.column_annotations
        column_annotations = getattr(alignment, "column_annotations", None)
        if column_annotations is not None:
            for key, value in column_annotations.items():
                feature = self.gc_mapping.get(key, key)
                lines.append(f"#=GC {feature} ".ljust(start) + value + "\n")
        lines.append("//\n")
        return "".join(lines)

    @staticmethod
    def _format_long_text(prefix, text):
        """Format the text as wrapped lines (PRIVATE)."""
        if text is None:
            return ""
        return (
            textwrap.fill(
                text,
                width=79,
                break_long_words=False,
                initial_indent=prefix,
                subsequent_indent=prefix,
            )
            + "\n"
        )

    @staticmethod
    def _format_record(width, start, aligned_sequence, record):
        """Format lines for a single SeqRecord (PRIVATE)."""
        yield record.id.ljust(start) + aligned_sequence + "\n"
        name = record.id.ljust(width)
        for key, value in record.letter_annotations.items():
            feature = AlignmentWriter.gr_mapping.get(key, key)
            j = 0
            values = bytearray(b"." * len(aligned_sequence))
            for i, letter in enumerate(aligned_sequence):
                if letter not in ".-":
                    values[i] = ord(value[j])
                    j += 1
            yield f"#=GR {name}  {feature} ".ljust(start) + values.decode() + "\n"


if __name__ == "__main__":
    from Bio._utils import run_doctest

    run_doctest()
