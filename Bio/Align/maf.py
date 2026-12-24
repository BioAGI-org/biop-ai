# Copyright 2011, 2012 by Andrew Sczesnak.  All rights reserved.
# Revisions Copyright 2011, 2017 by Peter Cock.  All rights reserved.
# Revisions Copyright 2014, 2015 by Adam Novak.  All rights reserved.
# Revisions Copyright 2015, 2017 by Blaise Li.  All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Bio.Align support for the "maf" multiple alignment format.

The Multiple Alignment Format, described by UCSC, stores a series of
multiple alignments in a single file. It is suitable for whole-genome
to whole-genome alignments, metadata such as source chromosome, start
position, size, and strand can be stored.

See http://genome.ucsc.edu/FAQ/FAQformat.html#format5

You are expected to use this module via the Bio.Align functions.

Coordinates in the MAF format are defined in terms of zero-based start
positions (like Python) and aligning region sizes.

A minimal aligned region of length one and starting at first position in the
source sequence would have ``start == 0`` and ``size == 1``.

As we can see on this example, ``start + size`` will give one more than the
zero-based end position. We can therefore manipulate ``start`` and
``start + size`` as python list slice boundaries.
"""

import shlex

from Bio.Align import Alignment
from Bio.Align import interfaces
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

_TRACK_PLAIN_KEYS = ("name", "description", "frames")
_TRACK_ALLOWED_VALUES = {
    "mafDot": ("on", "off"),
    "visibility": ("dense", "pack", "full"),
}
_TRACK_KEYS = (*_TRACK_PLAIN_KEYS, *_TRACK_ALLOWED_VALUES, "speciesOrder")
_HEADER_TO_META = {
    "version": "MAF Version",
    "scoring": "Scoring",
    "program": "Program",
}
_META_TO_HEADER = {v: k for k, v in _HEADER_TO_META.items()}


def _maf_coords(start, end, length, inclusive_forward=False):
    if start < end or (inclusive_forward and start == end):
        return start, end - start, "+"
    return length - start, start - end, "-"


def _build_alignment(records, coordinates, origins, annotations, score):
    """Build the alignment using forward source coordinates for each row."""
    # A reverse-complemented row of gaps has no defined sequence range.
    # Its start is still present in the MAF s line.
    for record, row, (start, reverse) in zip(records, coordinates, origins):
        if reverse:
            row[:] = len(record) - start - row
            record.seq = record.seq.reverse_complement()
        else:
            row += start
    alignment = Alignment(records, coordinates)
    alignment.annotations = annotations
    if score is not None:
        alignment.score = score
    return alignment


def _format_seq_annotations(record, record_id, text, name_width, quality_width):
    annotations = getattr(record, "annotations", None)
    if annotations is None:
        return []
    lines = []
    quality = annotations.get("quality")
    if quality is not None:
        index = 0
        gapped_quality = ""
        for letter in text:
            if letter == "-":
                gapped_quality += "-"
            else:
                gapped_quality += quality[index]
                index += 1
        lines.append(f"q {record_id.ljust(quality_width)} {gapped_quality}\n")
    try:
        leftStatus = annotations["leftStatus"]
        leftCount = annotations["leftCount"]
        rightStatus = annotations["rightStatus"]
        rightCount = annotations["rightCount"]
    except KeyError:
        pass
    else:
        lines.append(
            f"i {record_id.ljust(name_width)} {leftStatus} {leftCount} "
            f"{rightStatus} {rightCount}\n"
        )
    return lines


class AlignmentWriter(interfaces.AlignmentWriter):
    """Accepts Alignment objects, writes a MAF file."""

    fmt = "MAF"

    def _write_trackline(self, stream, metadata):
        stream.write("track")
        for key, value in metadata.items():
            if key in _TRACK_PLAIN_KEYS:
                pass
            elif key in _TRACK_ALLOWED_VALUES:
                allowed = _TRACK_ALLOWED_VALUES[key]
                if value not in allowed:
                    allowed_str = (
                        f"'{allowed[0]}' or '{allowed[1]}'"
                        if len(allowed) == 2
                        else ", ".join(f"'{v}'" for v in allowed[:-1])
                        + f", or '{allowed[-1]}'"
                    )
                    raise ValueError(
                        f"{key} value must be {allowed_str} (received '{value}')"
                    )
            elif key == "speciesOrder":
                value = " ".join(value)
            else:
                continue
            if " " in value:
                value = f'"{value}"'
            stream.write(f" {key}={value}")
        stream.write("\n")

    def write_header(self, stream, alignments):
        """Write the MAF header."""
        metadata = getattr(alignments, "metadata", {"MAF Version": "1"})
        if any(key in metadata for key in _TRACK_KEYS):
            self._write_trackline(stream, metadata)
        stream.write("##maf")
        for key, value in metadata.items():
            if key in _TRACK_KEYS or key == "Comments":
                continue
            if key == "MAF Version" and value != "1":
                raise ValueError("MAF version must be 1")
            header_key = _META_TO_HEADER.get(key)
            if header_key is None:
                raise ValueError(f"Unexpected key '{key}' for header")
            stream.write(f" {header_key}={value}")
        stream.write("\n")
        comments = metadata.get("Comments")
        if comments is not None:
            for comment in comments:
                stream.write(f"# {comment}\n")
            stream.write("\n")

    def _format_score_line(self, alignment, annotations):
        try:
            score = alignment.score
        except AttributeError:
            line = "a"
        else:
            line = f"a score={score:.6f}"
        value = annotations.get("pass")
        if value is not None:
            line += f" pass={value}"
        return line + "\n"

    def format_alignment(self, alignment):
        """Return a string with a single alignment formatted as a MAF block."""
        if not isinstance(alignment, Alignment):
            raise TypeError("Expected an Alignment object")
        alignment_annotations = getattr(alignment, "annotations", {})
        s_rows = []
        for i, (record, coordinates) in enumerate(
            zip(alignment.sequences, alignment.coordinates)
        ):
            record_id = getattr(record, "id", "sequence_%d" % i)
            length = len(record)
            start, size, strand = _maf_coords(coordinates[0], coordinates[-1], length)
            s_rows.append(
                (record, record_id, str(start), str(size), strand, str(length))
            )
        n = len(s_rows)
        e_rows = []
        for i, (record, (start, end), status) in enumerate(
            alignment_annotations.get("empty", [])
        ):
            name = getattr(record, "id", "sequence_%d" % (i + n))
            length = len(record.seq)
            start, size, strand = _maf_coords(
                start, end, length, inclusive_forward=True
            )
            e_rows.append((name, str(start), str(size), strand, str(length), status))
        all_widths = [(r[1], r[2], r[3], r[5]) for r in s_rows] + [
            (r[0], r[1], r[2], r[4]) for r in e_rows
        ]
        name_width = max((len(r[0]) for r in all_widths), default=0)
        start_width = max((len(r[1]) for r in all_widths), default=0)
        size_width = max((len(r[2]) for r in all_widths), default=0)
        length_width = max((len(r[3]) for r in all_widths), default=0)
        quality_width = name_width + start_width + size_width + length_width + 5
        lines = [self._format_score_line(alignment, alignment_annotations)]
        for i, (record, record_id, start, size, strand, length) in enumerate(s_rows):
            text = alignment[i]
            lines.append(
                f"s {record_id.ljust(name_width)} {start.rjust(start_width)} "
                f"{size.rjust(size_width)} {strand} {length.rjust(length_width)} {text}\n"
            )
            lines.extend(
                _format_seq_annotations(
                    record, record_id, text, name_width, quality_width
                )
            )
        for name, start, size, strand, length, status in e_rows:
            lines.append(
                f"e {name.ljust(name_width)} {start.rjust(start_width)} "
                f"{size.rjust(size_width)} {strand} {length.rjust(length_width)} {status}\n"
            )
        lines.append("\n")
        return "".join(lines)


class AlignmentIterator(interfaces.AlignmentIterator):
    """Alignment iterator for Multiple Alignment Format files.

    The file may contain multiple concatenated alignments, which are loaded
    and returned incrementally.

    File meta-data are stored in the ``.metadata`` attribute of the returned
    iterator.  Alignment annotations are stored in the ``.annotations``
    attribute of the ``Alignment`` object, except for the alignment score,
    which is stored as an attribute.  Sequence information of empty parts in
    the alignment block (sequences that connect the previous alignment block to
    the next alignment block, but do not align to the current alignment block)
    is stored in the alignment annotations under the ``"empty"`` key.
    Annotations specific to each line in the alignment are stored in the
    ``.annotations`` attribute of the corresponding sequence record.
    """

    fmt = "MAF"

    status_characters = ("C", "I", "N", "n", "M", "T")
    empty_status_characters = ("C", "I", "M", "n")

    def _parse_trackline(self, line, metadata):
        for word in shlex.split(line)[1:]:
            key, value = word.split("=")
            if key in _TRACK_PLAIN_KEYS:
                pass
            elif key in _TRACK_ALLOWED_VALUES:
                if value not in _TRACK_ALLOWED_VALUES[key]:
                    raise ValueError(
                        f"Variable {key} in track line has unexpected value '{value}'"
                    )
            elif key == "speciesOrder":
                value = value.split()
            else:
                raise ValueError(f"Unexpected variable '{key}' in track line")
            metadata[key] = value

    def _read_header(self, stream):
        metadata = {}
        line = stream.readline()
        if line.startswith("track "):
            self._parse_trackline(line, metadata)
            line = stream.readline()
        words = line.split()
        if words[0] != "##maf":
            raise ValueError("header line does not start with ##maf")
        for word in words[1:]:
            key, value = word.split("=")
            meta_key = _HEADER_TO_META.get(key)
            if meta_key is None:
                raise ValueError(f"Unexpected variable '{key}' in header line")
            metadata[meta_key] = value
        if metadata.get("MAF Version") != "1":
            raise ValueError("MAF version must be 1")
        comments = []
        for line in stream:
            if not line.strip():
                continue
            if line.startswith("#"):
                comments.append(line[1:].strip())
                continue
            if not line.startswith("a"):
                raise ValueError(
                    f"Expected an 'a' line to start the first alignment "
                    f"block, found:\n{line}"
                )
            self._aline = line
            break
        else:
            self._close()
        if comments:
            metadata["Comments"] = comments
        self.metadata = metadata

    @staticmethod
    def _parse_a_line(words, annotations):
        score = None
        for word in words:
            key, value = word.split("=")
            if key == "score":
                score = float(value)
            elif key == "pass":
                pass_val = int(value)
                if pass_val <= 0:
                    raise ValueError(
                        "pass value must be positive (found %d)" % pass_val
                    )
                annotations["pass"] = pass_val
            else:
                raise ValueError(f"Unknown annotation variable '{key}'")
        return score

    @staticmethod
    def _parse_i_line(words, line, target):
        if len(words) != 6:
            raise ValueError(
                f"Expected 6 fields in 'i' line, found {len(words)}:\n{line}"
            )
        if target is None:
            raise ValueError(
                f"Found 'i' line that does not follow an 's' line:\n{line}"
            )
        if words[1] != target.id:
            raise ValueError(
                f"Expected 'i' line for {target.id} (the preceding 's' line), "
                f"found {words[1]}:\n{line}"
            )
        leftStatus, leftCount, rightStatus, rightCount = (
            words[2],
            int(words[3]),
            words[4],
            int(words[5]),
        )
        for status in (leftStatus, rightStatus):
            if status not in AlignmentIterator.status_characters:
                raise ValueError(
                    f"Expected a status character from "
                    f"{', '.join(AlignmentIterator.status_characters)} "
                    f"in 'i' line, found '{status}':\n{line}"
                )
        target.annotations.update(
            leftStatus=leftStatus,
            leftCount=leftCount,
            rightStatus=rightStatus,
            rightCount=rightCount,
        )

    @staticmethod
    def _parse_e_line(words, line, annotations):
        if len(words) != 6:
            raise ValueError(
                f"Expected 7 fields in 'e' line, found {len(words) + 1}:\n{line}"
            )
        src, start, size, strand, srcSize, status = (
            words[0],
            int(words[1]),
            int(words[2]),
            words[3],
            int(words[4]),
            words[5],
        )
        if status not in AlignmentIterator.empty_status_characters:
            raise ValueError(
                f"Expected a status character from "
                f"{', '.join(AlignmentIterator.empty_status_characters)} "
                f"in 'e' line, found '{status}':\n{line}"
            )
        record = SeqRecord(Seq(None, length=srcSize), id=src, name="", description="")
        end = start + size
        segment = (start, end) if strand == "+" else (srcSize - start, srcSize - end)
        annotations.setdefault("empty", []).append((record, segment, status))

    @staticmethod
    def _parse_q_line(words, line, target):
        if len(words) != 3:
            raise ValueError(
                f"Expected 3 fields in 'q' line, found {len(words)}:\n{line}"
            )
        if target is None:
            raise ValueError(
                f"Found 'q' line that does not follow an 's' line:\n{line}"
            )
        if words[1] != target.id:
            raise ValueError(
                f"Expected 'q' line for {target.id} (the preceding 's' line), "
                f"found {words[1]}:\n{line}"
            )
        target.annotations["quality"] = words[2].replace("-", "")

    def _read_next_alignment(self, stream):
        aline = self._aline
        if aline is None:
            return
        records = []
        origins = []
        sizes = []
        aligned_sequences = []
        annotations = {}
        score = self._parse_a_line(aline[1:].split(), annotations)

        target = None  # the record of the preceding 's' line
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            if line.startswith("a"):
                self._aline = line
                break
            if line.startswith("s "):
                words = line.strip().split()
                if len(words) != 7:
                    raise ValueError(
                        "Error parsing alignment - 's' line must have 7 fields"
                    )
                text = words[6]
                for gap_char in ".=_":
                    text = text.replace(gap_char, "-")
                aligned_sequences.append(text.encode())
                record = SeqRecord(
                    Seq(None, length=int(words[5])),
                    id=words[1],
                    name="",
                    description="",
                )
                target = record
                records.append(record)
                origins.append((int(words[2]), words[4] == "-"))
                sizes.append(int(words[3]))
            elif line.startswith("i "):
                self._parse_i_line(line.strip().split(), line, target)
            elif line.startswith("e"):
                self._parse_e_line(line[1:].split(), line, annotations)
                target = None
            elif line.startswith("q "):
                self._parse_q_line(line.strip().split(), line, target)
            else:
                raise ValueError(f"Error parsing alignment - unexpected line:\n{line}")
        else:
            self._aline = None
        sequences, coordinates = Alignment.parse_printed_alignment(aligned_sequences)
        for (start, _), size, sequence, record in zip(
            origins, sizes, sequences, records
        ):
            if len(sequence) != size:
                raise ValueError(
                    "sequence size is incorrect (found %d, expected %d)"
                    % (len(sequence), size)
                )
            record.seq = Seq({start: sequence}, length=len(record.seq))
        return _build_alignment(records, coordinates, origins, annotations, score)
