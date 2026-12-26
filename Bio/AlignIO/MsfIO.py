# Copyright 2019, National Marrow Donor Program (NMPD).  All rights reserved.
# Written by Peter Cock, The James Hutton Institute, under contract to NMDP.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Bio.AlignIO support for GCG MSF format.

The file format was produced by the GCG PileUp and and LocalPileUp tools,
and later tools such as T-COFFEE and MUSCLE support it as an optional
output format.

The original GCG tool would write gaps at ends of each sequence which could
be missing data as tildes (``~``), whereas internal gaps were periods (``.``)
instead. This parser replaces both with minus signs (``-``) for consistency
with the rest of ``Bio.AlignIO``.

You are expected to use this module via the Bio.AlignIO functions (or the
Bio.SeqIO functions if you want to work directly with the gapped sequences).
"""

from Bio.Align import MultipleSeqAlignment
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from .Interfaces import AlignmentIterator

# Whitelisted headers we know about.
_KNOWN_HEADERS = ("!!NA_MULTIPLE_ALIGNMENT", "!!AA_MULTIPLE_ALIGNMENT", "PileUp")


def _parse_msf_header(handle, line):
    """Validate the GCG MSF header and return the expected alignment length."""
    # Examples in "Molecular Biology Software Training Manual GCG version 10"
    # by BBSRC Bioscuences IT Services (BITS), Harpenden, UK, Copyright 1996-2001
    # would often start with "!!AA_MUTIPLE_ALIGNMENT 1.0" / "PileUp of: ...",
    # followed by free format text before the MSF/Type/Check line.
    # MUSCLE uses "PileUp", while other sources use "!!AA_MULTIPLE_ALIGNMENT"
    # or "!!NA_MULTIPLE_ALIGNMENT".
    words = line.split()
    if not words:
        raise ValueError(
            "blank first line is not a known GCG MSF header: %s"
            % ", ".join(_KNOWN_HEADERS)
        )
    if words[0] not in _KNOWN_HEADERS:
        raise ValueError(
            "%s is not a known GCG MSF header: %s"
            % (words[0], ", ".join(_KNOWN_HEADERS))
        )

    while line and " MSF: " not in line:
        line = handle.readline()

    if not line:
        raise ValueError("Reached end of file without MSF/Type/Check header line")

    # Header line format (e.g. GCG, MUSCLE, EMBOSS which uses CompCheck:):
    #   <optional text> MSF: <int> Type: <P|N> <optional date> Check: <int> ..
    parts = line.strip("\n").split()
    offset = parts.index("MSF:")
    if (
        parts[offset + 2] != "Type:"
        or parts[-3] not in ("Check:", "CompCheck:")
        or parts[-1] != ".."
    ):
        raise ValueError(
            "GCG MSF header line should be "
            "'<optional text> MSF: <int> Type: <letter> <optional date> Check: <int> ..', "
            " not: %r" % line
        )
    try:
        aln_length = int(parts[offset + 1])
    except ValueError:
        aln_length = -1
    if aln_length < 0:
        raise ValueError(
            "GCG MSF header line should have MDF: <int> for column count, not %r"
            % parts[offset + 1]
        )
    seq_type = parts[offset + 3]
    if seq_type not in ("P", "N"):
        raise ValueError(
            "GCG MSF header line should have 'Type: P' (protein) "
            "or 'Type: N' (nucleotide), not 'Type: %s'" % seq_type
        )
    return aln_length


def _parse_name_lines(handle, aln_length):
    """Parse the Name: lines up to // and verify the following blank line."""
    # Note: T-COFFEE v12.00 adds 'oo' after sequence names.
    ids = []
    lengths = []
    weights = []
    line = handle.readline()
    while line and line.strip() != "//":
        line = handle.readline()
        if not line.strip().startswith("Name: "):
            continue
        if not (" Len: " in line and " Check: " in line and " Weight: " in line):
            raise ValueError(f"Malformed GCG MSF name line: {line!r}")
        rest = line[line.index("Name: ") + 6 :].strip()
        name, rest = rest.split(" Len: ")
        length, rest = rest.split(" Check: ")
        check, weight = rest.split(" Weight: ")
        # T-COFFEE oddity: strip trailing " oo" from sequence names
        name = name.strip().removesuffix(" oo")
        if name in ids:
            raise ValueError(f"Duplicated ID of {name!r}")
        if " " in name:
            raise NotImplementedError(f"Space in ID {name!r}")
        ids.append(name)
        lengths.append(int(length.strip()))
        int(check.strip())  # validate checksum is an integer
        weights.append(float(weight.strip()))

    if not line:
        raise ValueError("End of file while looking for end of header // line.")

    max_length = max(lengths)
    if aln_length != max_length:
        # In broken examples from IMGTHLA was possible to continue
        # https://github.com/ANHIG/IMGTHLA/issues/201
        max_count = sum(1 for length in lengths if length == max_length)
        raise ValueError(
            "GCG MSF header said alignment length %i, but %s of %i sequences said Len: %s"
            % (aln_length, max_count, len(ids), max_length)
        )

    line = handle.readline()
    if not line:
        raise ValueError("End of file after // line, expected sequences.")
    if line.strip():
        raise ValueError("After // line, expected blank line before sequences.")

    return ids, lengths, weights


def _validate_coord_line(words, line, completed_length, aln_length):
    """Validate an optional coordinate header line at the start of a block."""
    try:
        start = int(words[0])
    except ValueError:
        start = -1
    if start != completed_length + 1:
        raise ValueError(
            "Expected GCG MSF coordinate line starting %i, got: %r"
            % (completed_length + 1, line)
        )
    if len(words) > 1:
        # Final block usually not full 50 chars, so expect start only.
        if len(words) != 2:
            end = -1
        else:
            try:
                end = int(words[1])
            except ValueError:
                end = -1
        expected_end = min(aln_length, completed_length + 50)
        if end != expected_end:
            raise ValueError(
                "Expected GCG MSF coordinate line %i to %i, got: %r"
                % (completed_length + 1, expected_end, line)
            )


def _read_sequence_blocks(handle, ids, lengths, aln_length):
    """Read interleaved sequence blocks until aln_length columns are covered."""
    seqs = [[] for _ in ids]
    completed_length = 0
    while completed_length < aln_length:
        for idx, name in enumerate(ids):
            line = handle.readline()
            if idx == 0 and not line.strip():
                # T-COFFEE uses two blank lines between blocks, rather than one
                while line and not line.strip():
                    line = handle.readline()
            if not line:
                raise ValueError("End of file where expecting sequence data.")
            words = line.strip().split()
            if idx == 0 and words and words[0] != name:
                _validate_coord_line(words, line, completed_length, aln_length)
                line = handle.readline()
                words = line.strip().split()

            if not words:
                # Should be sequence here, but perhaps it's a short one?
                if (
                    lengths[idx] < aln_length
                    and len("".join(seqs[idx])) == lengths[idx]
                ):
                    pass
                else:
                    raise ValueError(f"Expected sequence for {name}, got: {line!r}")
            elif words[0] == name:
                if len(words) == 1:
                    raise ValueError(f"Expected sequence after {name!r}, got: {line!r}")
                seqs[idx].extend(words[1:])
            else:
                raise ValueError(f"Expected sequence for {name!r}, got: {line!r}")

        completed_length += 50
        line = handle.readline()
        if line.strip():
            raise ValueError(f"Expected blank line, got: {line!r}")
    return seqs


def _skip_trailing_lines(handle):
    """Skip trailing blank lines and return the next alignment header, or None."""
    while True:
        line = handle.readline()
        if not line:
            return None
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.split()[0] in _KNOWN_HEADERS:
            return line
        raise ValueError(f"Unexpected line after GCG MSF alignment: {line!r}")


def _finalize_sequences(seqs, lengths, aln_length):
    """Join sequence fragments, remap gap characters, and pad truncated seqs."""
    joined = ["".join(s).replace("~", "-").replace(".", "-") for s in seqs]
    padded = False
    for idx, (length, s) in enumerate(zip(lengths, joined)):
        if len(s) < aln_length and len(s) == length:
            padded = True
            joined[idx] = s + "-" * (aln_length - len(s))
    if padded:
        import warnings

        from Bio import BiopythonParserWarning

        warnings.warn(
            "One of more alignment sequences were truncated and have been gap padded",
            BiopythonParserWarning,
        )
    return joined


class MsfIterator(AlignmentIterator):
    """GCG MSF alignment iterator."""

    _header = None  # for caching lines between __next__ calls

    def __next__(self):
        """Parse the next alignment from the handle."""
        handle = self.handle

        if self._header is None:
            line = handle.readline()
        else:
            # Header we saved from when we were parsing
            # the previous alignment.
            line = self._header
            self._header = None

        if not line:
            raise StopIteration

        aln_length = _parse_msf_header(handle, line)
        ids, lengths, weights = _parse_name_lines(handle, aln_length)
        seqs = _read_sequence_blocks(handle, ids, lengths, aln_length)
        self._header = _skip_trailing_lines(handle)
        seqs = _finalize_sequences(seqs, lengths, aln_length)

        records = (
            SeqRecord(Seq(s), id=i, name=i, description=i, annotations={"weight": w})
            for (i, s, w) in zip(ids, seqs, weights)
        )

        # This will check alignment lengths are self-consistent:
        align = MultipleSeqAlignment(records)
        # Check matches the header:
        if align.get_alignment_length() != aln_length:
            raise ValueError(
                "GCG MSF headers said alignment length %i, but have %i"
                % (aln_length, align.get_alignment_length())
            )
        return align
