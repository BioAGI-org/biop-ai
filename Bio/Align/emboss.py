# Copyright 2008-2016 by Peter Cock.  All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Bio.Align support for "emboss" alignment output from EMBOSS tools.

This module contains a parser for the EMBOSS srspair/pair/simple file format,
for example from the needle, water, and stretcher tools.
"""

from Bio.Align import Alignment
from Bio.Align import interfaces
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


def _parse_ratio_numerator(value):
    return int(value.strip().split("/")[0])


def _parse_stripped(value):
    return value.strip()


def _parse_float(value):
    return float(value.strip())


_METADATA_CONVERTERS = {
    "Matrix": _parse_stripped,
    "Gap_penalty": _parse_float,
    "Extend_penalty": _parse_float,
    "Identity": _parse_ratio_numerator,
    "Similarity": _parse_ratio_numerator,
    "Gaps": _parse_ratio_numerator,
    "Score": _parse_float,
    # TODO:
    # The following are generated if the -nobrief command line
    # argument used. We could simply calculate them from the
    # alignment, but then we have to define what we mean by
    # "similar". For now, simply store them as an annotation.
    "Longest_Identity": _parse_stripped,
    "Longest_Similarity": _parse_stripped,
    "Shortest_Identity": _parse_stripped,
    "Shortest_Similarity": _parse_stripped,
}


class AlignmentIterator(interfaces.AlignmentIterator):
    """Emboss alignment iterator.

    For reading the (pairwise) alignments from EMBOSS tools in what they
    call the "pairs" and "simple" formats.
    """

    fmt = "EMBOSS"

    def _read_header(self, stream):
        line = stream.readline()
        if not line:
            raise ValueError("Empty file.")
        if line.rstrip() != "########################################":
            raise ValueError("Unexpected line: %s" % line)

        # assume srspair format (default) if not specified explicitly in
        # the output file
        self.metadata = {}
        self.metadata["Align_format"] = "srspair"
        commandline = None
        for line in stream:
            if line.rstrip() == "########################################":
                break
            if not line.startswith("# "):
                raise ValueError("Unexpected line: %s" % line)
            if commandline is not None:
                if line.startswith("#    "):
                    commandline += " " + line[1:].strip()
                    continue
                self.metadata["Command line"] = commandline
                commandline = None
            key, value = line[2:].split(":", 1)
            if key == "Program":
                self.metadata["Program"] = value.strip()
            elif key == "Rundate":
                self.metadata["Rundate"] = value.strip()
            elif key == "Report_file":
                self.metadata["Report_file"] = value.strip()
            elif key == "Align_format":
                self.metadata["Align_format"] = value.strip()
            elif key == "Commandline":
                commandline = value.strip()

    @staticmethod
    def _read_alignment_metadata(stream):
        for line in stream:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#---------------------------------------"):
                continue
            if line.startswith("#======================================="):
                break
            raise ValueError("Unexpected line: %s" % line)
        identifiers = []
        ncols = None
        annotations = {}
        for line in stream:
            line = line.rstrip("\r\n")
            if line == "#=======================================":
                break
            if line.strip() == "#":
                continue
            if not line.startswith("# "):
                raise ValueError("Unexpected line: %s" % line)
            try:
                key, value = line[2:].split(":", 1)
            except ValueError:
                # An equal sign is used for Longest_Identity,
                # Longest_Similarity, Shortest_Identity, and
                # Shortest_Similarity, which are included if command line
                # argument -nobrief was used.
                key, value = line[2:].split(" = ", 1)
            if key == "Aligned_sequences":
                number_of_sequences = int(value.strip())
                if identifiers:
                    raise ValueError(
                        f"Expected one Aligned_sequences line per alignment, "
                        f"found a second one:\n{line}"
                    )
                for i, seq_line in enumerate(stream):
                    if not seq_line.startswith("# "):
                        raise ValueError("Unexpected line: %s" % seq_line)
                    number, identifier = seq_line[2:].split(":")
                    if int(number) != i + 1:
                        raise ValueError(
                            f"Expected sequence number {i + 1}, found {number.strip()} "
                            f"in line:\n{seq_line}"
                        )
                    identifiers.append(identifier.strip())
                    if len(identifiers) == number_of_sequences:
                        break
            elif key == "Length":
                ncols = int(value.strip())
            elif key in _METADATA_CONVERTERS:
                annotations[key] = _METADATA_CONVERTERS[key](value)
            else:
                raise ValueError("Failed to parse line '%s'" % line)
        else:
            return None
        if not identifiers:
            raise ValueError("Number of sequences missing!")
        if ncols is None:
            raise ValueError("Length of alignment missing!")
        return identifiers, ncols, annotations

    def _validate_block_coords(
        self, identifier, start, end, seq_len, prev_len, prev_start, prev_end, line
    ):
        if prev_len == 0 and seq_len > 0:
            if start < end:
                start -= 1  # Python counting
                expected = start + seq_len
            else:
                end -= 1  # Python counting
                expected = start - seq_len
            if end != expected:
                raise ValueError(
                    f"Expected the coordinates of {identifier} to span "
                    f"the {seq_len} letters in line:\n{line}"
                )
            return start, end
        forward = prev_start <= prev_end
        if self.metadata["Align_format"] == "srspair" and seq_len == 0:
            expected_start = prev_end if forward else prev_end + 1
            if start != expected_start or end != start:
                raise ValueError(
                    f"Expected a line without letters of "
                    f"{identifier} to give its previous end "
                    f"{expected_start} as start and end, found:"
                    f"\n{line}"
                )
            return prev_start, end
        if forward:
            start -= 1
            expected = start + seq_len
        else:
            end -= 1
            expected = start - seq_len
        if end != expected:
            raise ValueError(
                f"Expected the coordinates of {identifier} to span "
                f"the {seq_len} letters in line:\n{line}"
            )
        return prev_start, end

    def _read_alignment_blocks(self, stream, identifiers, ncols):
        number_of_sequences = len(identifiers)
        sequences = [""] * number_of_sequences
        aligned_sequences = [""] * number_of_sequences
        consensus = ""
        starts = [0] * number_of_sequences
        ends = [0] * number_of_sequences
        column = 0
        index = 0
        for line in stream:
            line = line.rstrip("\r\n")
            if not line:
                if index == number_of_sequences:
                    if column == ncols:
                        break
                    index = 0
                continue
            prefix = line[:21].strip()
            if prefix == "":
                # match line
                consensus += line[21:71]
                continue
            identifier, start_str = prefix.split(None, 1)
            if not identifiers[index].startswith(identifier):
                raise ValueError(
                    f"Expected sequence {identifiers[index]}, found "
                    f"{identifier} in line:\n{line}"
                )
            aligned_sequence, end_str = line[21:].split(None, 1)
            sequence = aligned_sequence.replace("-", "")
            starts[index], ends[index] = self._validate_block_coords(
                identifiers[index],
                int(start_str),
                int(end_str),
                len(sequence),
                len(sequences[index]),
                starts[index],
                ends[index],
                line,
            )
            sequences[index] += sequence
            aligned_sequences[index] += aligned_sequence
            if index == 0:
                column += len(aligned_sequence)
            elif len(aligned_sequences[index]) != column:
                raise ValueError(
                    f"Expected {column} aligned columns so far for "
                    f"{identifiers[index]}, as for {identifiers[0]}, found "
                    f"{len(aligned_sequences[index])}"
                )
            index += 1
        return aligned_sequences, starts, ends, consensus

    @staticmethod
    def _build_alignment(
        identifiers, aligned_sequences, starts, ends, annotations, consensus
    ):
        encoded = [seq.encode() for seq in aligned_sequences]
        sequences, coordinates = Alignment.parse_printed_alignment(encoded)
        records = []
        for i, (data, identifier, start, end) in enumerate(
            zip(sequences, identifiers, starts, ends)
        ):
            if start == 0:
                sequence = Seq(data)
            elif start < end:
                coordinates[i, :] += start
                # create a partially defined sequence
                sequence = Seq({start: data}, length=end)
            else:
                start, end = end, start
                coordinates[i, :] = end - coordinates[i, :]
                # create a partially defined sequence
                sequence = Seq({0: data}, length=end).reverse_complement()
            records.append(SeqRecord(sequence, identifier))
        alignment = Alignment(records, coordinates)
        if annotations:
            alignment.annotations = annotations
        if consensus:
            alignment.column_annotations = {"emboss_consensus": consensus}
        return alignment

    def _read_next_alignment(self, stream):
        metadata = self._read_alignment_metadata(stream)
        if metadata is None:
            return
        identifiers, ncols, annotations = metadata
        aligned_sequences, starts, ends, consensus = self._read_alignment_blocks(
            stream, identifiers, ncols
        )
        return self._build_alignment(
            identifiers, aligned_sequences, starts, ends, annotations, consensus
        )
