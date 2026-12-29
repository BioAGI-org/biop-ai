# Copyright 2022 by Michiel de Hoon.  All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Bio.Align support for the "sam" pairwise alignment format.

The Sequence Alignment/Map (SAM) format, created by Heng Li and Richard Durbin
at the Wellcome Trust Sanger Institute, stores a series of alignments to the
genome in a single file. Typically they are used for next-generation sequencing
data. SAM files store the alignment positions for mapped sequences, and may
also store the aligned sequences and other information associated with the
sequence.

See http://www.htslib.org/ for more information.

You are expected to use this module via the Bio.Align functions.

Coordinates in the SAM format are defined in terms of one-based start
positions; the parser converts these to zero-based coordinates to be consistent
with Python and other alignment formats.
"""

import copy
from itertools import chain

import numpy as np

from Bio.Align import Alignment
from Bio.Align import interfaces
from Bio.Seq import reverse_complement
from Bio.Seq import Seq
from Bio.Seq import UndefinedSequenceError
from Bio.SeqRecord import SeqRecord

_SQ_WRITE_TAGS = {
    "alternate_locus": "AH",
    "assembly": "AS",
    "MD5": "M5",
    "species": "SP",
    "URI": "UR",
}

_SQ_READ_TAGS = {
    "AH": "alternate_locus",
    "AS": "assembly",
    "M5": "MD5",
    "SP": "species",
    "UR": "URI",
}


class AlignmentWriter(interfaces.AlignmentWriter):
    """Alignment file writer for the Sequence Alignment/Map (SAM) file format."""

    fmt = "SAM"

    def __init__(self, target, md=False):
        """Create an AlignmentWriter object.

        Arguments:
         - md - If True, calculate the MD tag from the alignment and include it
                in the output.
                If False (default), do not include the MD tag in the output.

        """
        super().__init__(target)
        self.md = md

    @staticmethod
    def _format_sq_header(record):
        fields = ["@SQ", f"SN:{record.id}", f"LN:{len(record.seq)}"]
        for key, value in record.annotations.items():
            if key in _SQ_WRITE_TAGS:
                fields.append(f"{_SQ_WRITE_TAGS[key]}:{value}")
            elif key == "names":
                fields.append(f"AN:{','.join(value)}")
            elif key == "topology":
                if value not in ("linear", "circular"):
                    raise ValueError(
                        f"Expected topology 'linear' or 'circular' for "
                        f"target {record.id}, found {value!r}"
                    )
                fields.append(f"PP:{value}")
            else:
                fields.append(f"{key[:2]}:{value}")
        description = getattr(record, "description", "<unknown description>")
        if description != "<unknown description>":
            fields.append(f"DS:{description}")
        return "\t".join(fields) + "\n"

    def write_header(self, stream, alignments):
        """Write the SAM header."""
        metadata = getattr(alignments, "metadata", {})
        targets = getattr(alignments, "targets", {})
        values = metadata.get("HD")
        if values is not None:
            # if HD is present, then VN is required and must come first
            fields = ["@HD", f"VN:{values['VN']}"]
            fields.extend(
                f"{key}:{value}" for key, value in values.items() if key != "VN"
            )
            stream.write("\t".join(fields) + "\n")
        for record in targets:
            stream.write(self._format_sq_header(record))
        for tag, rows in metadata.items():
            if tag == "HD":  # already written
                continue
            for row in rows:
                fields = ["@" + tag] + [f"{key}:{value}" for key, value in row.items()]
                stream.write("\t".join(fields) + "\n")

    @staticmethod
    def _format_cigar(coordinates, qSize, hard_clip_left, hard_clip_right, operations):
        tStart, qStart = coordinates[0, :]
        parts = []
        if hard_clip_left is not None:
            parts.append("%dH" % hard_clip_left)
        if qStart > 0:
            parts.append("%dS" % qStart)
        qEnd = qStart
        op_iter = (
            zip(operations, coordinates[1:, :])
            if operations is not None
            else ((None, coord) for coord in coordinates[1:, :])
        )
        for operation, (tEnd, qEnd) in op_iter:
            tCount = tEnd - tStart
            qCount = qEnd - qStart
            if tCount == 0:
                if operation is not None and operation != ord("I"):
                    raise ValueError(
                        "Expected operation 'I' for a step that consumes "
                        "only the query, found '%c'" % operation
                    )
                parts.append("%dI" % qCount)  # insertion to the reference
                qStart = qEnd
            elif qCount == 0:
                if operation is None or operation == ord("D"):
                    parts.append("%dD" % tCount)  # deletion from the reference
                elif operation == ord("N"):
                    parts.append("%dN" % tCount)  # skipped region from the reference
                else:
                    raise ValueError(f"Unexpected operation {operation}")
                tStart = tEnd
            else:
                if tCount != qCount:
                    raise ValueError("Unequal step sizes in alignment")
                if operation is not None and operation != ord("M"):
                    raise ValueError(
                        "Expected operation 'M' for a step that consumes "
                        "both target and query, found '%c'" % operation
                    )
                parts.append("%dM" % tCount)
                tStart = tEnd
                qStart = qEnd
        if qEnd < qSize:
            parts.append("%dS" % (qSize - qEnd))
        if hard_clip_right is not None:
            parts.append("%dH" % hard_clip_right)
        return "".join(parts)

    @staticmethod
    def _calculate_md(coordinates, target, query, operations):
        if query == "*":
            raise ValueError("requested MD tag with undefined sequence")
        tStart, qStart = coordinates[0, :]
        number = 0
        md_parts = []
        op_iter = (
            zip(operations, coordinates[1:, :])
            if operations is not None
            else ((None, coord) for coord in coordinates[1:, :])
        )
        for operation, (tEnd, qEnd) in op_iter:
            tCount = tEnd - tStart
            qCount = qEnd - qStart
            if tCount == 0:
                # insertion to the reference
                qStart = qEnd
            elif qCount == 0:
                if operation != ord("N"):
                    # deletion from the reference
                    if number:
                        md_parts.append(str(number))
                        number = 0
                    md_parts.append(f"^{target[tStart:tEnd]}")
                tStart = tEnd
            else:
                # alignment match
                if tCount != qCount:
                    raise ValueError("Unequal step sizes in alignment")
                for tc, qc in zip(target[tStart:tEnd], query[qStart:qEnd]):
                    if tc == qc:
                        number += 1
                    else:
                        md_parts.append(str(number) + tc)
                        number = 0
                tStart = tEnd
                qStart = qEnd
        if number:
            md_parts.append(str(number))
        return "MD:Z:" + "".join(md_parts)

    @staticmethod
    def _format_annotations(annotations):
        fields = []
        for key, value in annotations.items():
            if isinstance(value, int):
                datatype = "i"
                value = str(value)
            elif isinstance(value, float):
                datatype = "f"
                value = str(value)
            elif isinstance(value, str):
                datatype = "A" if len(value) == 1 else "Z"
            elif isinstance(value, bytes):
                datatype = "H"
                value = "".join(map(str, value))
            elif isinstance(value, np.array):
                datatype = "B"
                if not (
                    np.issubdtype(value.dtype, np.integer)
                    or np.issubdtype(value.dtype, float)
                ):
                    raise ValueError(
                        f"Array of incompatible data type {value.dtype} in annotation '{key}'"
                    )
                value = "".join(map(str, value))
            fields.append(f"{key}:{datatype}:{value}")
        return fields

    def format_alignment(self, alignment, md=None, tlen=None):
        """Return a string with a single alignment formatted as one SAM line."""
        if not isinstance(alignment, Alignment):
            raise TypeError("Expected an Alignment object")
        coordinates = alignment.coordinates.transpose()
        target, query = alignment.sequences
        hard_clip_left = None
        hard_clip_right = None
        try:
            qName = query.id
        except AttributeError:
            qName = "query"
            qual = "*"
        else:
            annotations = getattr(query, "annotations", {})
            hard_clip_left = annotations.get("hard_clip_left")
            hard_clip_right = annotations.get("hard_clip_right")
            phred = getattr(query, "letter_annotations", {}).get("phred_quality")
            qual = "*" if phred is None else "".join(chr(v + 33) for v in phred)
            query = query.seq
        qSize = len(query)
        try:
            rname = target.id
        except AttributeError:
            rname = "target"
        else:
            target = target.seq
        if coordinates[0, 0] > coordinates[-1, 0]:
            coordinates = coordinates[::-1, :]
        flag = getattr(alignment, "flag", 0)
        qStart, qEnd = coordinates[0, 1], coordinates[-1, 1]
        # If no query letters are aligned, only the flag gives the strand.
        if qStart > qEnd or (qStart == qEnd and flag & 16):  # reverse strand
            flag |= 16
            query = reverse_complement(query)
            coordinates = np.array(coordinates, np.intp)
            coordinates[:, 1] = qSize - coordinates[:, 1]
            hard_clip_left, hard_clip_right = hard_clip_right, hard_clip_left
        try:
            query = str(bytes(query), "ASCII")
        except TypeError:  # string
            pass
        except UndefinedSequenceError:
            query = "*"
        pos = coordinates[0, 0] + 1  # 1-based coordinate
        operations = getattr(alignment, "operations", None)
        cigar = self._format_cigar(
            coordinates, qSize, hard_clip_left, hard_clip_right, operations
        )
        mapq = getattr(alignment, "mapq", 255)  # 255 = not available
        try:
            rnext = alignment.rnext
        except AttributeError:
            rnext = "*"
        else:
            if rnext == rname:
                rnext = "="
        try:
            pnext = alignment.pnext + 1  # 1-based coordinates
        except AttributeError:
            pnext = 0
        if tlen is None:
            tlen = getattr(alignment, "tlen", 0)
        # CIGAR, SEQ and QUAL are "*" if there is nothing to write
        fields = [
            qName,
            str(flag),
            rname,
            str(pos),
            str(mapq),
            cigar or "*",
            rnext,
            str(pnext),
            str(tlen),
            query or "*",
            qual or "*",
        ]
        if md is None:
            md = self.md
        if md is True:
            fields.append(self._calculate_md(coordinates, target, query, operations))
        try:
            score = alignment.score
        except AttributeError:
            pass
        else:
            fields.append(f"AS:i:{score:.0f}")
        try:
            alignment_annotations = alignment.annotations
        except AttributeError:
            pass
        else:
            fields.extend(self._format_annotations(alignment_annotations))
        return "\t".join(fields) + "\n"

    def write_alignments(self, stream, alignments):
        """Write alignments to the output file, and return the number of alignments."""
        if not isinstance(alignments, (list, tuple)):
            return super().write_alignments(stream, alignments)
        tlens = self._calculate_tlens(alignments)
        for index, alignment in enumerate(alignments):
            line = self.format_alignment(alignment, tlen=tlens.get(index))
            stream.write(line)
        return len(alignments)

    def _calculate_tlens(self, alignments):
        """Calculate TLEN values for paired alignments."""
        records = {}
        tlens = {}
        for index, alignment in enumerate(alignments):
            if hasattr(alignment, "tlen"):
                continue
            record = self._get_tlen_record(alignment)
            if record is None:
                continue
            qname, rname, pnext, t_start, t_end = record
            records.setdefault(qname, []).append((index, rname, pnext, t_start, t_end))
        for records_by_qname in records.values():
            if len(records_by_qname) != 2:
                continue
            record1, record2 = records_by_qname
            index1, rname1, pnext1, start1, end1 = record1
            index2, rname2, pnext2, start2, end2 = record2
            if rname1 != rname2 or pnext1 != start2 or pnext2 != start1:
                continue
            tlen = max(end1, end2) - min(start1, start2)
            if tlen == 0:
                continue
            if start1 < start2 or (start1 == start2 and end1 <= end2):
                tlens[index1] = tlen
                tlens[index2] = -tlen
            else:
                tlens[index1] = -tlen
                tlens[index2] = tlen
        return tlens

    def _get_tlen_record(self, alignment):
        """Return the information needed to calculate TLEN for an alignment."""
        try:
            flag = alignment.flag
        except AttributeError:
            return None
        if not flag & 0x1 or flag & (0x4 | 0x8 | 0x100 | 0x800):
            return None
        try:
            pnext = alignment.pnext
        except AttributeError:
            return None
        if pnext < 0:
            return None
        try:
            target, query = alignment.sequences
            qname = query.id
            rname = target.id
        except AttributeError:
            return None
        try:
            rnext = alignment.rnext
        except AttributeError:
            return None
        if rnext not in ("=", rname):
            return None
        coordinates = alignment.coordinates
        if coordinates is None:
            return None
        t_coordinates = coordinates[0, :]
        t_start = min(t_coordinates)
        t_end = max(t_coordinates)
        if t_start == t_end:
            return None
        return qname, rname, pnext, t_start, t_end


class AlignmentIterator(interfaces.AlignmentIterator):
    """Alignment iterator for Sequence Alignment/Map (SAM) files.

    Each line in the file contains one genomic alignment, which are loaded
    and returned incrementally.  The following columns are stored as attributes
    of the alignment:

      - flag: The FLAG combination of bitwise flags;
      - mapq: Mapping Quality (only stored if available)
      - rnext: Reference sequence name of the primary alignment of the next read
               in the alignment (only stored if available)
      - pnext: Zero-based position of the primary alignment of the next read in
               the template (only stored if available)
      - tlen: signed observed template length (only stored if available)

    Other information associated with the alignment by its tags are stored in
    the annotations attribute of each alignment.

    Any hard clipping (clipped sequences not present in the query sequence)
    are stored as 'hard_clip_left' and 'hard_clip_right' in the annotations
    dictionary attribute of the query sequence record.

    The sequence quality, if available, is stored as 'phred_quality' in the
    letter_annotations dictionary attribute of the query sequence record.
    """

    fmt = "SAM"

    @staticmethod
    def _parse_sq_header(fields):
        annotations = {}
        description = None
        for field in fields:
            key, value = field.split(":", 1)
            if len(key) != 2:
                raise ValueError(
                    f"Expected a two-letter tag in @SQ header field "
                    f"{field!r}, found {key!r}"
                )
            if key == "SN":
                rname = value
            elif key == "LN":
                length = int(value)
            elif key in _SQ_READ_TAGS:
                annotations[_SQ_READ_TAGS[key]] = value
            elif key == "AN":
                annotations["names"] = value.split(",")
            elif key == "DS":
                description = value
            elif key == "TP":
                if value not in ("linear", "circular"):
                    raise ValueError(
                        f"Expected TP:linear or TP:circular in @SQ "
                        f"header line, found {field!r}"
                    )
                annotations["topology"] = value
            else:
                annotations[key] = value
        record = SeqRecord(
            Seq(None, length=length), id=rname, description="", annotations=annotations
        )
        if description is not None:
            record.description = description
        return record

    def _read_header(self, stream):
        self.metadata = {}
        self.targets = []
        for line in stream:
            if not line.startswith("@"):
                self._line = line
                break
            fields = line[1:].strip().split("\t")
            tag = fields[0]
            if tag == "SQ":
                self.targets.append(self._parse_sq_header(fields[1:]))
            else:
                values = {}
                for field in fields[1:]:
                    key, value = field.split(":", 1)
                    if len(key) != 2:
                        raise ValueError(
                            f"Expected a two-letter tag in @{tag} header field "
                            f"{field!r}, found {key!r}"
                        )
                    values[key] = value
                if tag == "HD":
                    self.metadata[tag] = values
                else:
                    self.metadata.setdefault(tag, []).append(values)
        self._target_indices = {
            record.id: index for index, record in enumerate(self.targets)
        }

    @staticmethod
    def _parse_optional_tags(fields, qname):
        md = None
        score = None
        annotations = {}
        for field in fields:
            tag, datatype, value = field.split(":", 2)
            if tag == "AS":
                if datatype != "i":
                    raise ValueError(
                        f"Expected type 'i' for tag AS of {qname}, found {field!r}"
                    )
                score = int(value)
            elif tag == "MD":
                if datatype != "Z":
                    raise ValueError(
                        f"Expected type 'Z' for tag MD of {qname}, found {field!r}"
                    )
                md = value
            else:
                if datatype == "i":
                    value = int(value)
                elif datatype == "f":
                    value = float(value)
                elif datatype in ("A", "Z"):  # string
                    pass
                elif datatype == "H":
                    n = len(value)
                    value = bytes(int(value[i : i + 2]) for i in range(0, n, 2))
                elif datatype == "B":
                    letter = value[0]
                    if letter in "cCsSiI":
                        dtype = int
                    elif letter == "f":
                        dtype = float
                    else:
                        raise ValueError(
                            f"Unknown number type '{letter}' in tag '{field}'"
                        )
                    value = np.array(value[1:].split(","), dtype)
                annotations[tag] = value
        return md, score, annotations

    @staticmethod
    def _parse_cigar(cigar, target_pos, query=None):
        query_pos = 0
        coordinates = [[target_pos, query_pos]]
        number = ""
        operations = bytearray()
        store_operations = False
        hard_clip_left = None
        hard_clip_right = None
        collect_md = query is not None
        target_pieces = [] if collect_md else None
        starts = [target_pos] if collect_md else None
        sizes = [] if collect_md else None
        size = 0
        q_idx = 0
        for letter in cigar:
            if letter in "M=X":
                length = int(number)
                target_pos += length
                query_pos += length
                if letter != "M":
                    store_operations = True
                if collect_md:
                    target_pieces.append(query[q_idx : q_idx + length])
                    q_idx += length
                    size += length
            elif letter == "I":
                # I: insertion to the reference
                length = int(number)
                query_pos += length
                if collect_md:
                    q_idx += length
            elif letter == "S":
                # S: soft clipping
                length = int(number)
                if query_pos == 0:
                    coordinates[0][1] += length
                query_pos += length
                if collect_md:
                    q_idx += length
                number = ""
                continue
            elif letter in "DN":
                # D: deletion from the reference; N: skipped region
                length = int(number)
                target_pos += length
                if letter == "N":
                    store_operations = True
                if collect_md:
                    if letter == "D":
                        size += length
                    starts.append(target_pos)
                    sizes.append(size)
                    size = 0
            elif letter == "H":  # hard clipping
                if query_pos == 0:
                    hard_clip_left = int(number)
                else:
                    hard_clip_right = int(number)
                number = ""
                continue
            elif letter == "P":  # padding
                raise NotImplementedError("padding operator is not yet implemented")
            else:
                number += letter
                continue
            coordinates.append([target_pos, query_pos])
            operations.append(ord(letter))
            number = ""
        if collect_md:
            sizes.append(size)
            target_seq = "".join(target_pieces)
        else:
            target_seq = None
        return (
            coordinates,
            operations,
            store_operations,
            query_pos,
            hard_clip_left,
            hard_clip_right,
            target_seq,
            starts,
            sizes,
        )

    def _reconstruct_target_from_md(self, md, seq, rname, starts, sizes):
        target_parts = []
        seq_idx = 0
        number = ""
        letters = iter(md)
        for letter in letters:
            if letter in "ACGTNacgtn":
                if number:
                    step = int(number)
                    target_parts.append(seq[seq_idx : seq_idx + step])
                    seq_idx += step
                    number = ""
                target_parts.append(letter)
                seq_idx += 1
            elif letter == "^":
                if number:
                    step = int(number)
                    target_parts.append(seq[seq_idx : seq_idx + step])
                    seq_idx += step
                    number = ""
                for letter in letters:
                    if letter not in "ACGTNacgtn":
                        break
                    target_parts.append(letter)
                else:
                    break
                number = letter
            else:
                number += letter
        if number:
            step = int(number)
            target_parts.append(seq[seq_idx : seq_idx + step])
        reconstructed = "".join(target_parts)
        rname_target = self.targets[self._target_indices[rname]]
        length = len(rname_target.seq)
        data = {}
        index = 0
        for start, size in zip(starts, sizes):
            data[start] = reconstructed[index : index + size]
            index += size
        return SeqRecord._from_validated(
            Seq(data, length=length),
            rname_target.id,
            rname_target.name,
            rname_target.description,
            annotations={
                key: copy.copy(val) for key, val in rname_target.annotations.items()
            },
        )

    def _get_target_record(self, rname):
        index = self._target_indices.get(rname)
        if index is None:
            if self.targets:
                raise ValueError(f"Found target {rname} missing from header")
            return SeqRecord(None, id=rname, description="")
        return self.targets[index]

    @staticmethod
    def _build_query_record(
        query,
        query_pos,
        qname,
        cigar,
        flag,
        strand,
        hard_clip_left,
        hard_clip_right,
        qual,
    ):
        if query == "*":
            sequence = Seq(None, length=query_pos)
        else:
            sequence = Seq(query)
            if not (flag & 0x4):  # not unmapped
                if len(query) != query_pos:
                    raise ValueError(
                        f"Expected {query_pos} letters in the sequence of "
                        f"{qname} (from CIGAR {cigar}), found {len(query)}"
                    )
                if strand == "-":
                    sequence = sequence.reverse_complement()
        query_record = SeqRecord(sequence, id=qname, description="")
        if hard_clip_left is not None:
            query_record.annotations["hard_clip_left"] = hard_clip_left
        if hard_clip_right is not None:
            query_record.annotations["hard_clip_right"] = hard_clip_right
        if qual != "*":
            query_record.letter_annotations["phred_quality"] = [
                ord(c) - 33 for c in qual
            ]
        return query_record

    def _read_next_alignment(self, stream):
        try:
            line = self._line
        except AttributeError:
            lines = stream
        else:
            lines = chain([line], stream)
            del self._line
        for line in lines:
            fields = line.split()
            if len(fields) < 11:
                raise ValueError(
                    f"line has {len(fields)} columns; expected at least 11"
                )
            qname = fields[0]
            flag = int(fields[1])
            rname = fields[2]
            target_pos = int(fields[3]) - 1
            mapq = int(fields[4])
            cigar = fields[5]
            rnext = fields[6]
            pnext = int(fields[7]) - 1
            tlen = int(fields[8])
            query = fields[9]
            qual = fields[10]
            md, score, annotations = self._parse_optional_tags(fields[11:], qname)
            strand = "-" if (flag & 0x10) else "+"
            hard_clip_left = None
            hard_clip_right = None
            store_operations = False
            query_pos = 0
            if flag & 0x4:  # unmapped
                target = None
                coordinates = None
            else:
                (
                    coordinates,
                    operations,
                    store_operations,
                    query_pos,
                    hard_clip_left,
                    hard_clip_right,
                    target_seq,
                    starts,
                    sizes,
                ) = self._parse_cigar(
                    cigar, target_pos, query=query if md is not None else None
                )
                target = (
                    self._get_target_record(rname)
                    if md is None
                    else self._reconstruct_target_from_md(
                        md, target_seq, rname, starts, sizes
                    )
                )
                coordinates = np.array(coordinates, np.intp).transpose()
                if strand == "-":
                    coordinates[1, :] = query_pos - coordinates[1, :]
            if strand == "-":
                hard_clip_left, hard_clip_right = hard_clip_right, hard_clip_left
            query_record = self._build_query_record(
                query,
                query_pos,
                qname,
                cigar,
                flag,
                strand,
                hard_clip_left,
                hard_clip_right,
                qual,
            )
            alignment = Alignment([target, query_record], coordinates)
            alignment.flag = flag
            if mapq != 255:
                alignment.mapq = mapq
            if rnext == "=":
                alignment.rnext = rname
            elif rnext != "*":
                alignment.rnext = rnext
            if pnext >= 0:
                alignment.pnext = pnext
            if tlen != 0:
                alignment.tlen = tlen
            if score is not None:
                alignment.score = score
            if annotations:
                alignment.annotations = annotations
            if hard_clip_left is not None:
                alignment.hard_clip_left = hard_clip_left
            if hard_clip_right is not None:
                alignment.hard_clip_right = hard_clip_right
            if store_operations:
                alignment.operations = operations
            return alignment
