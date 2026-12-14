# Copyright 2022 by Michiel de Hoon.  All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Bio.Align support for Exonerate output format.

This module provides support for Exonerate outputs. Exonerate is a generic
tool for pairwise sequence comparison that allows you to align sequences using
several different models.

Bio.Align.exonerate was tested on the following Exonerate versions and models:

    - version: 2.2
    - models:
      - affine:local                - cdna2genome
      - coding2coding               - est2genome
      - genome2genome               - ner
      - protein2dna                 - protein2genome
      - ungapped                    - ungapped:translated

Although model testing were not exhaustive, the parser should be able to cope
with all Exonerate models. Please file a bug report if you stumble upon an
unparsable file.

You are expected to use this module via the Bio.Align functions.
"""

import numpy as np

from Bio.Align import Alignment
from Bio.Align import interfaces
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


def _get_molecule_type(record):
    try:
        return record.annotations["molecule_type"]
    except (AttributeError, KeyError):
        return None


def _get_strand_and_steps(start, end, molecule_type, step_row):
    if molecule_type == "protein":
        return "."
    if start <= end:
        return "+"
    step_row[:] = -step_row[:]
    return "-"


def _validate_match_step(
    target_step, query_step, target_molecule_type, query_molecule_type
):
    if target_step == query_step:
        return target_step
    if target_step == 3 * query_step:
        if query_molecule_type != "protein" or target_molecule_type == "protein":
            raise ValueError(
                f"Expected a protein query and a nucleotide target "
                f"for operation 'M' with steps target {target_step}, "
                f"query {query_step}; found molecule types "
                f"{target_molecule_type} (target), "
                f"{query_molecule_type} (query)"
            )
        return target_step
    if query_step == 3 * target_step:
        if query_molecule_type == "protein" or target_molecule_type != "protein":
            raise ValueError(
                f"Expected a nucleotide query and a protein target "
                f"for operation 'M' with steps target {target_step}, "
                f"query {query_step}; found molecule types "
                f"{target_molecule_type} (target), "
                f"{query_molecule_type} (query)"
            )
        return query_step
    raise ValueError(
        "Unexpected steps target %d, query %d for operation 'M'"
        % (target_step, query_step)
    )


def _prepare_format_words(alignment, prefix):
    if not isinstance(alignment, Alignment):
        raise TypeError("Expected an Alignment object")
    coordinates = alignment.coordinates
    target_start = coordinates[0, 0]
    target_end = coordinates[0, -1]
    query_start = coordinates[1, 0]
    query_end = coordinates[1, -1]
    steps = np.diff(coordinates)
    query = alignment.query
    target = alignment.target
    query_id = getattr(query, "id", "query")
    target_id = getattr(target, "id", "target")
    target_molecule_type = _get_molecule_type(target)
    target_strand = _get_strand_and_steps(
        target_start, target_end, target_molecule_type, steps[0]
    )
    query_molecule_type = _get_molecule_type(query)
    query_strand = _get_strand_and_steps(
        query_start, query_end, query_molecule_type, steps[1]
    )
    score = format(alignment.score, "g")
    words = [
        prefix,
        query_id,
        str(query_start),
        str(query_end),
        query_strand,
        target_id,
        str(target_start),
        str(target_end),
        target_strand,
        score,
    ]
    return words, steps, target_molecule_type, query_molecule_type


class AlignmentWriter(interfaces.AlignmentWriter):
    """Alignment file writer for the Exonerate cigar and vulgar file format."""

    fmt = "Exonerate"

    def __init__(self, target, fmt="vulgar"):
        """Create an AlignmentWriter object.

        Arguments:
         - target    - output stream or file name
         - fmt       - write alignments in the vulgar (Verbose Useful Labelled
                       Gapped Alignment Report) format (fmt="vulgar") or in
                       the cigar (Compact Idiosyncratic Gapped Alignment Report)
                       format (fmt="cigar").
                       Default value is 'vulgar'.

        """
        super().__init__(target)
        if fmt == "vulgar":
            self.format_alignment = self._format_alignment_vulgar
        elif fmt == "cigar":
            self.format_alignment = self._format_alignment_cigar
        else:
            raise ValueError(
                "argument fmt should be 'vulgar' or 'cigar' (received %s)" % fmt
            )

    def write_header(self, stream, alignments):
        """Write the header."""
        try:
            metadata = alignments.metadata
        except AttributeError:
            commandline = ""
            hostname = ""
        else:
            commandline = metadata.get("Command line", "")
            hostname = metadata.get("Hostname", "")
        stream.write(f"Command line: [{commandline}]\n")
        stream.write(f"Hostname: [{hostname}]\n")

    def write_footer(self, stream):
        """Write the footer."""
        stream.write("-- completed exonerate analysis\n")

    @staticmethod
    def _format_cigar_without_operations(
        words, steps, target_molecule_type, query_molecule_type
    ):
        for target_step, query_step in steps.transpose():
            if target_step == query_step:
                operation, step = "M", target_step
            elif query_step == 0:
                operation, step = "D", target_step  # Deletion
            elif target_step == 0:
                operation, step = "I", query_step  # Insertion
            elif target_molecule_type != "protein" and query_molecule_type == "protein":
                operation, step = "M", target_step
            elif target_molecule_type == "protein" and query_molecule_type != "protein":
                operation, step = "M", query_step
            else:
                raise ValueError(
                    "Unexpected step target %d, query %d for molecule type %s, %s"
                    % (
                        target_step,
                        query_step,
                        target_molecule_type,
                        query_molecule_type,
                    )
                )
            words.append(operation)
            words.append(str(step))

    @staticmethod
    def _format_cigar_operation(
        words,
        operation,
        target_step,
        query_step,
        target_molecule_type,
        query_molecule_type,
    ):
        if operation == "M":
            step = _validate_match_step(
                target_step, query_step, target_molecule_type, query_molecule_type
            )
            words.extend(("M", str(step)))
        elif operation in ("5", "3"):  # 5' or 3' splice site
            if query_step == 0:
                words.extend(("D", str(target_step)))
            elif target_step == 0:
                words.extend(("I", str(query_step)))
            elif query_step == target_step:
                words.extend(("M", str(target_step)))
            else:
                raise ValueError(
                    f"Expected equal steps for operation '{operation}' "
                    f"({operation}' splice site), found steps target "
                    f"{target_step}, query {query_step}"
                )
        elif operation == "N":  # Intron
            if query_step == 0:
                words.extend(("D", str(target_step)))
            elif target_step == 0:
                words.extend(("I", str(query_step)))
            else:
                raise ValueError(
                    "Unexpected intron with steps target %d, query %d"
                    % (target_step, query_step)
                )
        elif operation == "C":  # Codon
            if target_step != query_step:
                raise ValueError(
                    f"Expected equal steps for operation 'C' (codon), "
                    f"found steps target {target_step}, query {query_step}"
                )
            words.extend(("M", str(target_step)))
        elif operation == "D":  # Deletion
            if query_step != 0:
                raise ValueError(
                    f"Expected a query step of 0 for operation 'D' "
                    f"(deletion), found steps target {target_step}, "
                    f"query {query_step}"
                )
            words.extend(("D", str(target_step)))
        elif operation == "I":  # Insertion
            if target_step != 0:
                raise ValueError(
                    f"Expected a target step of 0 for operation 'I' "
                    f"(insertion), found steps target {target_step}, "
                    f"query {query_step}"
                )
            words.extend(("I", str(query_step)))
        elif operation in ("U", "S"):  # Non-equivalenced region or split codon
            if target_step > 0:
                words.extend(("D", str(target_step)))
            if query_step > 0:
                words.extend(("I", str(query_step)))
        elif operation == "F":  # Frame shift
            if target_step == 0:
                words.extend(("I", str(query_step)))
            elif query_step == 0:
                words.extend(("D", str(target_step)))
            else:
                raise ValueError("Expected target step or query step to be 0")
        else:
            raise ValueError("Unknown operation %s" % operation)

    def _format_alignment_cigar(self, alignment):
        """Return a string with a single alignment formatted as a cigar line."""
        words, steps, target_molecule_type, query_molecule_type = _prepare_format_words(
            alignment, "cigar:"
        )
        try:
            operations = alignment.operations
        except AttributeError:
            self._format_cigar_without_operations(
                words, steps, target_molecule_type, query_molecule_type
            )
        else:
            for (target_step, query_step), operation in zip(
                steps.transpose(), operations.decode()
            ):
                self._format_cigar_operation(
                    words,
                    operation,
                    target_step,
                    query_step,
                    target_molecule_type,
                    query_molecule_type,
                )
        return " ".join(words) + "\n"

    @staticmethod
    def _format_vulgar_without_operations(
        words, steps, target_molecule_type, query_molecule_type
    ):
        for target_step, query_step in steps.transpose():
            if target_step == query_step:
                operation = "M"
            elif query_step == 0 or target_step == 0:
                operation = "G"  # Gap; exonerate definition
            elif (
                query_molecule_type == "protein" and target_molecule_type != "protein"
            ) or (
                query_molecule_type != "protein" and target_molecule_type == "protein"
            ):
                operation = "M"
            else:
                raise ValueError("Both target and query step are zero")
            words.extend((operation, str(query_step), str(target_step)))

    @staticmethod
    def _consume_vulgar_unaligned(steps, operations, i):
        target_step, query_step = steps[i]
        if target_step == 0:
            if query_step <= 0:
                raise ValueError(
                    f"Expected a positive step for operation 'U' "
                    f"(non-equivalenced region), found steps target "
                    f"{target_step}, query {query_step}"
                )
            i += 1
            target_step, dummy = steps[i]
            if dummy != 0:
                raise ValueError(
                    f"Expected the query-only step of operation 'U' "
                    f"(non-equivalenced region) to be followed by a "
                    f"target-only step, found steps target "
                    f"{target_step}, query {dummy}"
                )
        if query_step == 0:
            if target_step <= 0:
                raise ValueError(
                    f"Expected a positive step for operation 'U' "
                    f"(non-equivalenced region), found steps target "
                    f"{target_step}, query {query_step}"
                )
            i += 1
            dummy, query_step = steps[i]
            if dummy != 0:
                raise ValueError(
                    f"Expected the target-only step of operation 'U' "
                    f"(non-equivalenced region) to be followed by a "
                    f"query-only step, found steps target {dummy}, "
                    f"query {query_step}"
                )
        operation = operations[i]
        if operation != "U":
            raise ValueError(
                f"Expected operation 'U' (non-equivalenced region) to "
                f"span a target-only and a query-only step, found "
                f"operation '{operation}' for the second step"
            )
        return i, target_step, query_step

    @staticmethod
    def _validate_vulgar_operation(
        operation, target_step, query_step, target_molecule_type, query_molecule_type
    ):
        if operation == "M":
            _validate_match_step(
                target_step, query_step, target_molecule_type, query_molecule_type
            )
            return "M"
        if operation in ("5", "3"):  # 5' or 3' splice site
            if target_step != 2 and query_step != 2:
                raise ValueError(
                    f"Expected a step of 2 for operation '{operation}' "
                    f"({operation}' splice site), found steps target {target_step}, "
                    f"query {query_step}"
                )
            return operation
        if operation == "N":  # Intron
            if query_step != 0 and target_step != 0:
                raise ValueError(
                    f"Expected a target or query step of 0 for operation "
                    f"'N' (intron), found steps target {target_step}, "
                    f"query {query_step}"
                )
            return "I"  # Intron; exonerate definition
        if operation == "C":  # Codon
            if target_step != query_step:
                raise ValueError(
                    f"Expected equal steps for operation 'C' (codon), "
                    f"found steps target {target_step}, query {query_step}"
                )
            return "C"
        if operation == "D":  # Deletion
            if query_step != 0:
                raise ValueError(
                    f"Expected a query step of 0 for operation 'D' "
                    f"(deletion), found steps target {target_step}, "
                    f"query {query_step}"
                )
            return "G"  # Gap; exonerate definition
        if operation == "I":  # Insertion
            if target_step != 0:
                raise ValueError(
                    f"Expected a target step of 0 for operation 'I' "
                    f"(insertion), found steps target {target_step}, "
                    f"query {query_step}"
                )
            return "G"  # Gap; exonerate definition
        if operation in ("S", "F"):  # Split codon or frame shift
            return operation
        raise ValueError("Unknown operation %s" % operation)

    def _format_alignment_vulgar(self, alignment):
        """Return a string with a single alignment formatted as one vulgar line."""
        words, steps, target_molecule_type, query_molecule_type = _prepare_format_words(
            alignment, "vulgar:"
        )
        try:
            operations = alignment.operations
        except AttributeError:
            self._format_vulgar_without_operations(
                words, steps, target_molecule_type, query_molecule_type
            )
        else:
            steps = steps.transpose()
            operations = operations.decode()
            n = len(operations)
            i = 0
            while i < n:
                target_step, query_step = steps[i]
                operation = operations[i]
                if operation == "U":  # Non-equivalenced (unaligned) region
                    i, target_step, query_step = self._consume_vulgar_unaligned(
                        steps, operations, i
                    )
                    operation = "N"  # Non-equivalenced region; exonerate definition
                else:
                    operation = self._validate_vulgar_operation(
                        operation,
                        target_step,
                        query_step,
                        target_molecule_type,
                        query_molecule_type,
                    )
                words.extend((operation, str(query_step), str(target_step)))
                i += 1
        return " ".join(words) + "\n"


class AlignmentIterator(interfaces.AlignmentIterator):
    """Alignment iterator for the Exonerate text, cigar, and vulgar formats.

    Each line in the file contains one pairwise alignment, which are loaded
    and returned incrementally.  Alignment score information such as the number
    of matches and mismatches are stored as attributes of each alignment.
    """

    fmt = "Exonerate"

    @staticmethod
    def _parse_header_line(line, prefix, ordinal, label):
        if not line.startswith(prefix):
            raise ValueError(
                f"Expected the {ordinal} line to start with {prefix!r}, found:\n{line}"
            )
        value = line[len(prefix) :].strip()
        if not (value.startswith("[") and value.endswith("]")):
            raise ValueError(
                f"Expected the {label} to be enclosed in square brackets, "
                f"found:\n{line}"
            )
        return value[1:-1]

    def _read_header(self, stream):
        self.metadata = {
            "Program": "exonerate",
            "Command line": self._parse_header_line(
                stream.readline(), "Command line: ", "first", "command line"
            ),
            "Hostname": self._parse_header_line(
                stream.readline(), "Hostname: ", "second", "hostname"
            ),
        }

    @staticmethod
    def _parse_header_words(words):
        return (
            words[0],
            int(words[1]),
            int(words[2]),
            words[3],
            words[4],
            int(words[5]),
            int(words[6]),
            words[7],
            float(words[8]),
        )

    @staticmethod
    def _adjust_strand_coordinates(
        row, strand, other_strand, start, end, scale_protein=False
    ):
        if strand == "+":
            row[:] += start
            return end, None
        if strand == "-":
            row[:] = start - row[:]
            return start, None
        if strand == ".":  # protein
            if scale_protein and other_strand != ".":
                # Round up without adding to a potentially maximal coordinate.
                codons, remainder = np.divmod(row, 3)
                row[:] = codons + (remainder != 0)
            row[:] += start
            return end, "protein"
        raise ValueError(f"Unexpected strand {strand!r}")

    @classmethod
    def _build_alignment(
        cls,
        coordinates,
        query_id,
        query_start,
        query_end,
        query_strand,
        target_id,
        target_start,
        target_end,
        target_strand,
        score,
        scale_protein=False,
    ):
        target_length, target_molecule_type = cls._adjust_strand_coordinates(
            coordinates[0],
            target_strand,
            query_strand,
            target_start,
            target_end,
            scale_protein=scale_protein,
        )
        query_length, query_molecule_type = cls._adjust_strand_coordinates(
            coordinates[1],
            query_strand,
            target_strand,
            query_start,
            query_end,
            scale_protein=scale_protein,
        )
        target = SeqRecord(
            Seq(None, length=target_length), id=target_id, description=""
        )
        query = SeqRecord(Seq(None, length=query_length), id=query_id, description="")
        if target_molecule_type is not None:
            target.annotations["molecule_type"] = target_molecule_type
        if query_molecule_type is not None:
            query.annotations["molecule_type"] = query_molecule_type
        alignment = Alignment([target, query], coordinates)
        alignment.score = score
        return alignment

    @classmethod
    def _parse_cigar(cls, words):
        (
            query_id,
            query_start,
            query_end,
            query_strand,
            target_id,
            target_start,
            target_end,
            target_strand,
            score,
        ) = cls._parse_header_words(words)
        qs = 0
        ts = 0
        n = (len(words) - 8) // 2
        coordinates = np.empty((2, n + 1), np.intp)
        coordinates[0, 0] = ts
        coordinates[1, 0] = qs
        for i, (operation, step) in enumerate(zip(words[9::2], words[10::2])):
            step = int(step)
            if operation == "M":  # match or mismatch
                ts += step
                qs += step
            elif operation == "I":  # insertion
                qs += (
                    step * 3 if (query_strand == "." and target_strand != ".") else step
                )
            elif operation == "D":  # deletion
                ts += (
                    step * 3 if (target_strand == "." and query_strand != ".") else step
                )
            else:
                raise ValueError("Unknown operation %s in cigar string" % operation)
            coordinates[0, i + 1] = ts
            coordinates[1, i + 1] = qs
        return cls._build_alignment(
            coordinates,
            query_id,
            query_start,
            query_end,
            query_strand,
            target_id,
            target_start,
            target_end,
            target_strand,
            score,
            scale_protein=True,
        )

    @staticmethod
    def _map_vulgar_operation(operation, query_step, target_step):
        if operation in ("M", "S", "F"):  # Match, Split codon, Frame shift
            return operation
        if operation in ("5", "3"):  # 5' or 3' splice site
            if target_step != 2 and query_step != 2:
                raise ValueError(
                    f"Expected a length of 2 for operation '{operation}' "
                    f"({operation}' splice site) in vulgar line, found query "
                    f"length {query_step} and target length {target_step}"
                )
            return operation
        if operation == "I":  # Intron
            return "N"  # use SAM/BAM definitions of operations
        if operation == "C":  # Codon
            if target_step % 3 != 0 or query_step % 3 != 0:
                raise ValueError(
                    f"Expected lengths that are multiples of 3 for operation "
                    f"'C' (codon) in vulgar line, found query length "
                    f"{query_step} and target length {target_step}"
                )
            return "C"
        if operation == "G":  # Gap
            if query_step == 0:
                return "D"  # Deletion
            if target_step == 0:
                return "I"  # Insertion
            raise ValueError(
                "Unexpected gap operation with steps %d, %d in vulgar line"
                % (query_step, target_step)
            )
        raise ValueError("Unknown operation %s in vulgar string" % operation)

    @classmethod
    def _parse_vulgar(cls, words):
        (
            query_id,
            query_start,
            query_end,
            query_strand,
            target_id,
            target_start,
            target_end,
            target_strand,
            score,
        ) = cls._parse_header_words(words)
        ops = words[9::3]
        qs = 0
        ts = 0
        n = (len(words) - 8) // 3 + ops.count("N")
        coordinates = np.empty((2, n + 1), np.intp)
        coordinates[0, 0] = ts
        coordinates[1, 0] = qs
        operations = bytearray(n)
        i = 0
        for operation, query_step, target_step in zip(ops, words[10::3], words[11::3]):
            query_step = int(query_step)
            target_step = int(target_step)
            if operation == "N":  # Non-equivalenced (unaligned) region
                op_byte = ord("U")  # 'N' is already used for introns in SAM/BAM
                if target_step > 0:
                    ts += target_step
                    coordinates[0, i + 1] = ts
                    coordinates[1, i + 1] = qs
                    operations[i] = op_byte
                    i += 1
                if query_step > 0:
                    qs += query_step
                    coordinates[0, i + 1] = ts
                    coordinates[1, i + 1] = qs
                    operations[i] = op_byte
                    i += 1
                continue
            operation = cls._map_vulgar_operation(operation, query_step, target_step)
            ts += target_step
            qs += query_step
            coordinates[0, i + 1] = ts
            coordinates[1, i + 1] = qs
            operations[i] = ord(operation)
            i += 1
        alignment = cls._build_alignment(
            coordinates,
            query_id,
            query_start,
            query_end,
            query_strand,
            target_id,
            target_start,
            target_end,
            target_strand,
            score,
        )
        alignment.operations = operations
        return alignment

    def _read_next_alignment(self, stream):
        for line in stream:
            line = line.strip()
            if line == "-- completed exonerate analysis":
                line = stream.readline()
                if line:
                    raise ValueError(
                        "Found additional data after 'completed exonerate analysis'; corrupt file?"
                    )
                return
            if line.startswith("vulgar: "):
                words = line[8:].split()
                alignment = self._parse_vulgar(words)
            elif line.startswith("cigar: "):
                words = line[7:].split()
                alignment = self._parse_cigar(words)
            return alignment
        raise ValueError(
            "Failed to find 'completed exonerate analysis'; truncated file?"
        )
