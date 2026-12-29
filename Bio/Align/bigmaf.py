# Copyright 2022 by Michiel de Hoon.  All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Bio.Align support for the "bigmaf" multiple alignment format.

The bigMaf format stores multiple alignments in a format compatible with
the MAF (Multiple Alignment Format) format. BigMaf files are binary and are
indexed as a bigBed file.

See https://genome.ucsc.edu/goldenPath/help/bigMaf.html
"""

import re
import struct

import numpy as np

from Bio.Align import _aligncore
from Bio.Align import Alignment
from Bio.Align import Alignments
from Bio.Align import bigbed
from Bio.Align import maf
from Bio.Align.bigbed import AutoSQLTable
from Bio.Align.bigbed import Field
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

declaration = AutoSQLTable(
    "bedMaf",
    "Bed3 with MAF block",
    [
        Field(
            as_type="string",
            name="chrom",
            comment="Reference sequence chromosome or scaffold",
        ),
        Field(
            as_type="uint",
            name="chromStart",
            comment="Start position in chromosome",
        ),
        Field(
            as_type="uint",
            name="chromEnd",
            comment="End position in chromosome",
        ),
        Field(
            as_type="lstring",
            name="mafBlock",
            comment="MAF block",
        ),
    ],
)


class AlignmentWriter(bigbed.AlignmentWriter):
    """Alignment file writer for the bigMaf file format."""

    fmt = "bigMaf"

    def __init__(
        self,
        target,
        targets=None,
        compress=True,
        blockSize=256,
        itemsPerSlot=512,
    ):
        """Create an AlignmentWriter object.

        Arguments:
         - target       - output stream or file name.
         - targets      - A list of SeqRecord objects with the chromosomes in
                          the order as they appear in the alignments. The
                          sequence contents in each SeqRecord may be undefined,
                          but the sequence length must be defined, as in this
                          example:

                          SeqRecord(Seq(None, length=248956422), id="chr1")

                          If targets is None (the default value), the alignments
                          must have an attribute .targets providing the list of
                          SeqRecord objects.
         - compress     - If True (default), compress data using zlib.
                          If False, do not compress data.
                          Use compress=False for faster searching.
         - blockSize    - Number of items to bundle in r-tree.
                          See UCSC's bedToBigBed program for more information.
                          Default value is 256.
         - itemsPerSlot - Number of data points bundled at lowest level.
                          See UCSC's bedToBigBed program for more information.
                          Use itemsPerSlot=1 for faster searching.
                          Default value is 512.

        """
        super().__init__(
            target,
            bedN=3,
            declaration=declaration,
            targets=targets,
            compress=compress,
            blockSize=blockSize,
            itemsPerSlot=itemsPerSlot,
        )

    def write_file(self, stream, alignments):
        """Write the file."""
        # Check before reading, so that a one-pass iterator is not used up.
        targets = self._get_targets(alignments)
        fixed_alignments = Alignments()
        reference = None
        chromosomes = {}
        for alignment in alignments:
            if not isinstance(alignment, Alignment):
                raise TypeError("Expected an Alignment object")
            coordinates = alignment.coordinates
            if not coordinates.size:  # alignment consists of gaps only
                continue
            record = alignment.sequences[0]
            prefix, chromosome = record.id.split(".", 1)
            if reference is None:
                reference = prefix
            elif reference != prefix:
                raise ValueError(
                    f"Expected the same reference {reference!r} in every block, "
                    f"found {prefix!r} (the reference must be the first row of "
                    f"each block)"
                )
            if coordinates[0, 0] >= coordinates[0, -1]:
                raise ValueError(
                    f"Expected the reference sequence {reference}.{chromosome} to "
                    f"be aligned on the forward strand over at least one base, "
                    f"found start {coordinates[0, 0]} and end {coordinates[0, -1]}"
                )
            # The BED index uses bare chromosome names, while the embedded
            # MAF block and the caller's records keep the reference prefix.
            if chromosome not in chromosomes:
                chromosomes[chromosome] = SeqRecord(record.seq, id=chromosome)
            # BED3 needs only the endpoints of the reference row.
            entry = Alignment([chromosomes[chromosome]], coordinates[:1, [0, -1]])
            entry.annotations = {
                "mafBlock": format(alignment, "maf")[:-1].replace("\n", ";")
            }
            fixed_alignments.append(entry)
        if reference is None:
            raise ValueError("A bigMaf file requires a reference alignment")
        fixed_alignments.sort(
            key=lambda alignment: (alignment.target.id, alignment.coordinates[0, 0])
        )
        targets = [
            SeqRecord(record.seq, id=record.id.removeprefix(reference + "."))
            for record in targets
        ]
        return self._write_file(stream, fixed_alignments, targets)


_LINE_RE = re.compile(b"[^;\0]*")
_S_PREFIX_RE = re.compile(rb"s\s*\S*\s*\d*\s*\d*\s*[+-]\s*\d*\s*")


def _extract_bigmaf_line(buffer, i):
    m = _LINE_RE.match(buffer, i)
    j = m.end()
    return j, buffer[i:j].tobytes()


class AlignmentIterator(bigbed.AlignmentIterator, maf.AlignmentIterator):
    """Alignment iterator for bigMaf files.

    The file may contain multiple alignments, which are loaded and returned
    incrementally.

    Alignment annotations are stored in the ``.annotations`` attribute of the
    ``Alignment`` object, except for the alignment score, which is stored as an
    attribute.  Sequence information of empty parts in the alignment block
    (sequences that connect the previous alignment block to the next alignment
    block, but do not align to the current alignment block) is stored in the
    alignment annotations under the ``"empty"`` key.  Annotations specific to
    each line in the alignment are stored in the ``.annotations`` attribute of
    the corresponding sequence record.
    """

    fmt = "bigMaf"
    mode = "b"

    def __init__(self, source):
        """Create an AlignmentIterator object.

        Arguments:
        - source - input file stream, or path to input file
        """
        self.reference = None
        super().__init__(source)

    def _read_reference(self, stream):
        # Supplemental Table 12: Binary BED-data format
        # chromId     4 bytes, unsigned
        # chromStart  4 bytes, unsigned
        # chromEnd    4 bytes, unsigned
        # rest        zero-terminated string in tab-separated format
        size = struct.calcsize(self.byteorder + "III")
        node = self.tree
        while True:
            try:
                children = node.children
            except AttributeError:
                break
            if not children:
                raise ValueError("The R tree index has no data blocks")
            node = children[0]
        filepos = stream.tell()
        # The first item of the block holds the first MAF block, after the
        # chromosome number, start and end, with semicolons in place of
        # newlines, and ended by a NUL byte. The block may be far larger, so
        # read and decompress it 64 kB at a time, only up to that NUL byte,
        # with the checks of reading the whole block: a block that is
        # malformed before that byte raises the same ValueError.
        data = bytearray()
        end = -1
        for piece in self._read_block_pieces(stream, node, 65536):
            data += piece
            end = data.find(b"\0", max(len(data) - len(piece), size))
            if end >= 0:
                break
        # The first 's' line of the item names the reference sequence, and
        # must hold all 7 fields of an 's' line. Walk the lines by offset
        # and split only an 's' line, so that a large item costs no more
        # than one pass over it.
        words = []
        start = size
        while 0 <= start <= end:
            stop = data.find(b";", start, end)
            if stop < 0:
                stop = end
            if data.startswith(b"s", start, stop):
                words = data[start:stop].split(None, 7)
                if words[0] == b"s":
                    break
                words = []
            start = stop + 1
        if len(words) != 7:
            raise ValueError(
                f"The first data block, at offset {node.dataOffset}, has no "
                "'s' line naming the reference sequence"
            )
        stream.seek(filepos)
        reference, _ = words[1].split(b".", 1)
        return reference.decode()

    def _read_header(self, stream):
        super()._read_header(stream)
        if self.reference is None:
            self.reference = self._read_reference(stream)
            self._index = 0
        for target in self.targets:
            target.id = f"{self.reference}.{target.id}"

    @staticmethod
    def _parse_bigmaf_s_line(buffer, i, data, dataStart, parser):
        m = _S_PREFIX_RE.match(buffer, i)
        if m is None:
            _, line = _extract_bigmaf_line(buffer, i)
            raise ValueError(
                f"Error parsing alignment - malformed 's' line:\n"
                f"{line.decode(errors='replace')}"
            )
        j = m.end()
        words = buffer[i:j].tobytes().split(None, 5)
        if len(words) != 6:
            raise ValueError("Error parsing alignment - 's' line must have 7 fields")
        src = words[1].decode()
        start = int(words[2])
        size = int(words[3])
        strand = words[4]
        srcSize = int(words[5])
        n, sequence = parser.feed(data, dataStart + j)
        if len(sequence) != size:
            raise ValueError(
                "sequence size is incorrect (found %d, expected %d)"
                % (len(sequence), size)
            )
        record = SeqRecord(
            Seq({start: sequence}, length=srcSize), id=src, name="", description=""
        )
        return j + n, record, strand

    def _create_alignment(
        self, chromId, chromStart, chromEnd, data, dataStart, dataEnd
    ):
        if data[dataEnd - 1] != 0:
            raise ValueError(
                f"Expected the data of the bigMaf item at {chromStart}-{chromEnd} "
                f"to end with a NUL byte, found {data[dataEnd - 1 : dataEnd]!r}"
            )
        buffer = memoryview(data)[dataStart:dataEnd]
        records = []
        strands = []
        annotations = {}
        score = None
        printed_alignment_parser = _aligncore.PrintedAlignmentParser(b";")
        # The record of the last 's' line, which 'i' and 'q' lines annotate.
        # An 'e' line ends it, as the lines after an 'e' line do not follow
        # an 's' line.
        target = None
        # Split the lines as bytes, as str.split also splits at non-ASCII
        # white space, such as a nonbreaking space in a name or quality.
        j = -1
        while True:
            i = j + 1
            prefix = buffer[i : i + 1]
            if prefix == b"#":
                j, _ = _extract_bigmaf_line(buffer, i)
            elif prefix == b"a":
                j, raw = _extract_bigmaf_line(buffer, i)
                words = [word.decode() for word in raw[1:].split()]
                value = AlignmentIterator._parse_a_line(words, annotations)
                if value is not None:
                    score = value
            elif prefix == b"s":
                j, record, strand = AlignmentIterator._parse_bigmaf_s_line(
                    buffer, i, data, dataStart, printed_alignment_parser
                )
                records.append(record)
                strands.append(strand)
                target = record
            elif prefix == b"i":
                j, raw = _extract_bigmaf_line(buffer, i)
                words = [word.decode() for word in raw.split(None, 5)]
                AlignmentIterator._parse_i_line(words, raw.decode(), target)
            elif prefix == b"e":
                j, raw = _extract_bigmaf_line(buffer, i)
                words = [word.decode() for word in raw.split(None, 6)]
                AlignmentIterator._parse_e_line(words[1:], raw.decode(), annotations)
                target = None
            elif prefix == b"q":
                j, raw = _extract_bigmaf_line(buffer, i)
                words = [word.decode() for word in raw.split(None, 2)]
                AlignmentIterator._parse_q_line(words, raw.decode(), target)
            elif prefix == b"\00":
                break
            elif prefix == b"":
                raise ValueError(
                    f"bigMaf item at {chromStart}-{chromEnd}: "
                    "last line is not followed by ';'"
                )
            else:
                _, raw = _extract_bigmaf_line(buffer, i)
                raise ValueError(
                    f"Error parsing alignment - unexpected line:\n"
                    f"{raw.decode(errors='replace')}"
                )
        coordinates = np.empty(printed_alignment_parser.shape, np.intp)
        printed_alignment_parser.fill(coordinates)
        for record, strand, row in zip(records, strands, coordinates):
            if strand == b"+":
                row += record.seq.defined_ranges[0][0]
            else:  # strand == b"-"
                record.seq = record.seq.reverse_complement()
                row[:] = record.seq.defined_ranges[0][1] - row
        alignment = Alignment(records, coordinates)
        alignment.annotations = annotations
        if score is not None:
            alignment.score = score
        return alignment
