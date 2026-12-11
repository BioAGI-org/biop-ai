# Copyright 2008-2016 by Peter Cock.  All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Bio.AlignIO support for "fasta-m10" output from Bill Pearson's FASTA tools.

You are expected to use this module via the Bio.AlignIO functions (or the
Bio.SeqIO functions if you want to work directly with the gapped sequences).

This module contains a parser for the pairwise alignments produced by Bill
Pearson's FASTA tools, for use from the Bio.AlignIO interface where it is
referred to as the "fasta-m10" file format (as we only support the machine
readable output format selected with the -m 10 command line option).

This module does NOT cover the generic "fasta" file format originally
developed as an input format to the FASTA tools.  The Bio.AlignIO and
Bio.SeqIO both use the Bio.SeqIO.FastaIO module to deal with these files,
which can also be used to store a multiple sequence alignments.
"""

from Bio.Align import MultipleSeqAlignment
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


def _extract_alignment_region(alignment_seq_with_flanking, annotation):
    """Extract alignment region (PRIVATE).

    Helper function for the main parsing code.

    To get the actual pairwise alignment sequences, we must first
    translate the un-gapped sequence based coordinates into positions
    in the gapped sequence (which may have a flanking region shown
    using leading - characters).  To date, I have never seen any
    trailing flanking region shown in the m10 file, but the
    following code should also cope with that.

    Note that this code seems to work fine even when the "sq_offset"
    entries are present as a result of using the -X command line option.
    """
    align_stripped = alignment_seq_with_flanking.strip("-")
    display_start = int(annotation["al_display_start"])
    if int(annotation["al_start"]) <= int(annotation["al_stop"]):
        start = int(annotation["al_start"]) - display_start
        end = int(annotation["al_stop"]) - display_start + 1
    else:
        # FASTA has flipped this sequence...
        start = display_start - int(annotation["al_start"])
        end = display_start - int(annotation["al_stop"]) + 1

    end += align_stripped.count("-")
    if start < 0 or start >= end or end > len(align_stripped):
        raise ValueError(
            "Problem with sequence start/stop,\n%s[%i:%i]\n%s"
            % (alignment_seq_with_flanking, start, end, annotation)
        )
    return align_stripped[start:end]


_STATE_PREAMBLE = -1
_STATE_NONE = 0
_STATE_QUERY_HEADER = 1
_STATE_ALIGN_HEADER = 2
_STATE_ALIGN_QUERY = 3
_STATE_ALIGN_MATCH = 4
_STATE_ALIGN_CONS = 5

_MOLECULE_TYPES = {"D": "DNA", "p": "protein"}


def _build_seq_record(seq_str, seq_id, name, descr, tags):
    """Build a query or match SeqRecord from FASTA -m 10 tags."""
    record = SeqRecord(
        Seq(seq_str),
        id=seq_id,
        name=name,
        description=descr,
        annotations={"original_length": int(tags["sq_len"])},
    )
    # TODO - handle start/end coordinates properly. Short term hack for now:
    record._al_start = int(tags["al_start"])
    record._al_stop = int(tags["al_stop"])

    # TODO - Can FASTA output RNA?
    mol_type = _MOLECULE_TYPES.get(tags.get("sq_type"))
    if mol_type is not None:
        record.annotations["molecule_type"] = mol_type
    return record


def _parse_tag_line(line):
    """Parse a '; key: value' tag line (handling lalign36 missing-colon quirk)."""
    if ": " in line:
        return tuple(s.strip() for s in line[2:].split(": ", 1))
    import warnings

    from Bio import BiopythonParserWarning

    # Seen in lalign36, specifically version 36.3.4 Apr, 2011
    # Fixed in version 36.3.5b Oct, 2011(preload8)
    warnings.warn(f"Missing colon in line: {line!r}", BiopythonParserWarning)
    try:
        key, value = (s.strip() for s in line[2:].split(" ", 1))
    except ValueError:
        raise ValueError(f"Bad line: {line!r}") from None
    return key, value


class _FastaM10Parser:
    """State-machine parser for Bill Pearson's FASTA -m 10 output."""

    def __init__(self, handle):
        self.handle = handle
        self.state = _STATE_PREAMBLE
        self.query_id = None
        self.match_id = None
        self.query_descr = ""
        self.match_descr = ""
        self.global_tags = {}
        self.header_tags = {}
        self.align_tags = {}
        self.query_tags = {}
        self.match_tags = {}
        self.query_seq = ""
        self.match_seq = ""
        self.cons_seq = ""

    def _reset_hsp(self):
        self.align_tags = {}
        self.query_tags = {}
        self.match_tags = {}
        self.query_seq = ""
        self.match_seq = ""
        self.cons_seq = ""

    def _reset_query(self):
        self.match_id = None
        self.header_tags = {}
        self._reset_hsp()

    def build_hsp(self):
        if not self.query_tags and not self.match_tags:
            raise ValueError(
                f"No data for query {self.query_id!r}, match {self.match_id!r}"
            )
        if not self.query_tags:
            raise ValueError(
                f"No query sequence data for query {self.query_id!r}, match {self.match_id!r}"
            )
        if not self.match_tags:
            raise ValueError(
                f"No match sequence data for query {self.query_id!r}, match {self.match_id!r}"
            )
        tool = self.global_tags.get("tool", "").upper()

        q = _extract_alignment_region(self.query_seq, self.query_tags)
        if tool == "TFASTX" and len(self.match_seq) == len(q):
            m = self.match_seq
            # Quick hack until I can work out how -, * and / characters
            # and the apparent mix of aa and bp coordinates works.
        else:
            m = _extract_alignment_region(self.match_seq, self.match_tags)
        if len(q) != len(m):
            raise ValueError(
                f"""\
Darn... amino acids vs nucleotide coordinates?
tool: {tool}
query_seq: {self.query_seq}
query_tags: {self.query_tags}
{q} length: {len(q)}
match_seq: {self.match_seq}
match_tags: {self.match_tags}
{m} length: {len(m)}
handle.name: {self.handle.name}
"""
            )

        # Want to record both the query header tags, and the alignment tags.
        annotations = {**self.header_tags, **self.align_tags}
        records = [
            _build_seq_record(
                q, self.query_id, "query", self.query_descr, self.query_tags
            ),
            _build_seq_record(
                m, self.match_id, "match", self.match_descr, self.match_tags
            ),
        ]
        return MultipleSeqAlignment(records, annotations=annotations)

    def _start_query(self, line):
        self.state = _STATE_NONE
        self.query_descr = line[line.find(">>>") + 3 :].strip()
        if not self.query_descr:
            raise ValueError(f"Query start line with no identifier: {line!r}")
        self.query_id = self.query_descr.split(None, 1)[0]
        self._reset_query()

    def _handle_no_hits(self, line):
        # e.g. "!! No library sequences with E() < 0.5"
        if self.state != _STATE_NONE:
            raise ValueError(
                "'No hits' line must come after a query start line and"
                f" before its alignments: {line!r}"
            )
        self.query_id = None

    def _start_query_header(self, line):
        if self.query_id is None:
            raise ValueError(f"Query header line before any query start line: {line!r}")
        if line[3:].split(", ", 1)[0] != self.query_id:
            raise ValueError(
                f"Expected query header line for {self.query_id!r}, not: {line!r}"
            )
        if self.match_id is not None or self.header_tags:
            raise ValueError(
                f"Query header line in the middle of query {self.query_id!r}: {line!r}"
            )
        self.state = _STATE_QUERY_HEADER

    def _start_match(self, line):
        self._reset_hsp()
        self.match_descr = line[2:].strip()
        if not self.match_descr:
            raise ValueError(f"Match line with no identifier: {line!r}")
        self.match_id = self.match_descr.split(None, 1)[0]
        self.state = _STATE_ALIGN_HEADER

    def _handle_seq_header(self, line):
        if self.state == _STATE_ALIGN_HEADER:
            if self.query_id is None:
                raise ValueError(
                    f"Query alignment line before any query start line: {line!r}"
                )
            parts = line[1:].split(None, 1)
            if not parts or not self.query_id.startswith(parts[0]):
                raise ValueError(
                    f"Expected query alignment line for {self.query_id!r}, not: {line!r}"
                )
            self.state = _STATE_ALIGN_QUERY
        elif self.state == _STATE_ALIGN_QUERY:
            parts = line[1:].split(None, 1)
            if not parts or not self.match_id.startswith(parts[0]):
                raise ValueError(
                    f"Expected match alignment line for {self.match_id!r}, not: {line!r}"
                )
            self.state = _STATE_ALIGN_MATCH
        elif self.state == _STATE_NONE:
            # Can get > as the last line of a histogram
            pass
        else:
            raise RuntimeError("state %i got %r" % (self.state, line))

    def _handle_tag(self, line):
        key, value = _parse_tag_line(line)
        target_by_state = {
            _STATE_QUERY_HEADER: self.header_tags,
            _STATE_ALIGN_HEADER: self.align_tags,
            _STATE_ALIGN_QUERY: self.query_tags,
            _STATE_ALIGN_MATCH: self.match_tags,
        }
        target = target_by_state.get(self.state)
        if target is None:
            raise RuntimeError(f"Unexpected state {self.state!r}, {line!r}")
        target[key] = value

    def _handle_body_line(self, line):
        if self.state == _STATE_ALIGN_QUERY:
            self.query_seq += line.strip()
        elif self.state == _STATE_ALIGN_MATCH:
            self.match_seq += line.strip()
        elif self.state == _STATE_ALIGN_CONS:
            self.cons_seq += line.strip("\n")
        elif self.state == _STATE_PREAMBLE:
            if line.startswith("#"):
                self.global_tags["command"] = line[1:].strip()
            elif line.startswith(" version "):
                self.global_tags["version"] = line[9:].strip()
            elif " compares a " in line:
                self.global_tags["tool"] = line[: line.find(" compares a ")].strip()
            elif " searches a " in line:
                self.global_tags["tool"] = line[: line.find(" searches a ")].strip()

    def _handle_non_hsp_line(self, line):
        if line.startswith("!! No "):
            self._handle_no_hits(line)
        elif line.startswith(">>>"):
            self._start_query_header(line)
        elif line.startswith(">"):
            self._handle_seq_header(line)
        elif line.startswith("; al_cons"):
            if self.state != _STATE_ALIGN_MATCH:
                raise ValueError(
                    f"Consensus line must follow a match alignment sequence: {line!r}"
                )
            self.state = _STATE_ALIGN_CONS
        elif line.startswith("; "):
            self._handle_tag(line)
        else:
            self._handle_body_line(line)

    def parse(self):
        for line in self.handle:
            if ">>>" in line and not line.startswith(">>>"):
                if self.query_id and self.match_id:
                    # Old FASTA output lacked an end of query >>><<< marker line.
                    yield self.build_hsp()
                self._start_query(line)
            elif line.strip() in (">>><<<", ">>>///"):
                # End of query, possible end of all queries
                if self.query_id and self.match_id:
                    yield self.build_hsp()
                self.state = _STATE_NONE
                self.query_id = None
                self._reset_query()
            elif line.startswith(">>") and not line.startswith(">>>"):
                if self.query_id and self.match_id:
                    yield self.build_hsp()
                self._start_match(line)
            elif line.startswith(">--"):
                # End of one HSP
                if not (self.query_id and self.match_id):
                    raise ValueError(
                        f"End of alignment line outside an alignment: {line!r}"
                    )
                yield self.build_hsp()
                # Clean up ready for next HSP, but reuse header_tags
                self._reset_hsp()
                self.state = _STATE_ALIGN_HEADER
            else:
                self._handle_non_hsp_line(line)


def FastaM10Iterator(handle, seq_count=None):
    """Alignment iterator for the FASTA tool's pairwise alignment output.

    This is for reading the pairwise alignments output by Bill Pearson's
    FASTA program when called with the -m 10 command line option for machine
    readable output.  For more details about the FASTA tools, see the website
    http://fasta.bioch.virginia.edu/ and the paper:

         W.R. Pearson & D.J. Lipman PNAS (1988) 85:2444-2448

    This class is intended to be used via the Bio.AlignIO.parse() function
    by specifying the format as "fasta-m10" as shown in the following code::

        from Bio import AlignIO
        handle = ...
        for a in AlignIO.parse(handle, "fasta-m10"):
            assert len(a) == 2, "Should be pairwise!"
            print("Alignment length %i" % a.get_alignment_length())
            for record in a:
                print("%s %s %s" % (record.seq, record.name, record.id))

    Note that this is not a full blown parser for all the information
    in the FASTA output - for example, most of the header and all of the
    footer is ignored.  Also, the alignments are not batched according to
    the input queries.

    Also note that there can be up to about 30 letters of flanking region
    included in the raw FASTA output as contextual information.  This is NOT
    part of the alignment itself, and is not included in the resulting
    MultipleSeqAlignment objects returned.
    """
    yield from _FastaM10Parser(handle).parse()
