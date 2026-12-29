# Copyright 2022 by Michiel de Hoon.  All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Bio.Align support for BED (Browser Extensible Data) files.

The Browser Extensible Data (BED) format, stores a series of pairwise
alignments in a single file. Typically they are used for transcript to genome
alignments. BED files store the alignment positions and alignment scores, but
not the aligned sequences.

See http://genome.ucsc.edu/FAQ/FAQformat.html#format1

You are expected to use this module via the Bio.Align functions.

Coordinates in the BED format are defined in terms of zero-based start
positions (like Python) and aligning region sizes.

A minimal aligned region of length one and starting at first position in the
source sequence would have ``start == 0`` and ``size == 1``.

As we can see in this example, ``start + size`` will give one more than the
zero-based end position. We can therefore manipulate ``start`` and
``start + size`` as python list slice boundaries.
"""

import sys

import numpy as np

from Bio.Align import Alignment
from Bio.Align import interfaces
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


def _extract_bed_blocks(coordinates):
    if coordinates[0, 0] > coordinates[0, -1]:
        # read the alignment right-to-left to be consistent with BED
        coordinates = coordinates[:, ::-1]
    strand = "-" if coordinates[1, 0] > coordinates[1, -1] else "+"
    blockSizes = []
    blockStarts = []
    tStart, qStart = coordinates[:, 0]
    for tEnd, qEnd in coordinates[:, 1:].transpose():
        if tStart == tEnd:
            qStart = qEnd
        elif qStart == qEnd:
            tStart = tEnd
        else:
            blockStarts.append(tStart)
            blockSizes.append(tEnd - tStart)
            tStart = tEnd
            qStart = qEnd
    if blockStarts:
        chromStart = blockStarts[0]
        chromEnd = blockStarts[-1] + blockSizes[-1]
    else:
        chromStart = chromEnd = tStart
    return strand, blockSizes, blockStarts, chromStart, chromEnd


def _parse_bed_coordinates(chromStart, chromEnd, strand, words, block_offset):
    if block_offset is not None:
        blockCount = int(words[block_offset])
        blockSizes = np.fromiter(words[block_offset + 1].rstrip(",").split(","), int)
        blockStarts = np.fromiter(words[block_offset + 2].rstrip(",").split(","), int)
        if min(blockSizes) < 0:
            raise ValueError("Negative block size %d" % min(blockSizes))
        if len(blockSizes) != blockCount:
            raise ValueError(
                "Inconsistent number of block sizes (%d found, expected %d)"
                % (len(blockSizes), blockCount)
            )
        if len(blockStarts) != blockCount:
            raise ValueError(
                "Inconsistent number of block start positions (%d found, expected %d)"
                % (len(blockStarts), blockCount)
            )
        tPosition = 0
        qPosition = 0
        coordinates = [[tPosition, qPosition]]
        for blockSize, blockStart in zip(blockSizes, blockStarts):
            if blockStart != tPosition:
                coordinates.append([blockStart, qPosition])
                tPosition = blockStart
            tPosition += blockSize
            qPosition += blockSize
            coordinates.append([tPosition, qPosition])
        coordinates = np.array(coordinates, np.intp).transpose()
        qSize = sum(blockSizes)
    else:
        blockSize = chromEnd - chromStart
        coordinates = np.array([[0, blockSize], [0, blockSize]], np.intp)
        qSize = blockSize
    coordinates[0, :] += chromStart
    if strand == "-":
        coordinates[1, :] = qSize - coordinates[1, :]
    if chromStart != coordinates[0, 0]:
        raise ValueError(
            "Inconsistent chromStart found (%d, expected %d)"
            % (chromStart, coordinates[0, 0])
        )
    if chromEnd != coordinates[0, -1]:
        raise ValueError(
            "Inconsistent chromEnd found (%d, expected %d)"
            % (chromEnd, coordinates[0, -1])
        )
    return coordinates, qSize


def _set_bed_attributes(alignment, bedN, words, offset=0, int_score=False):
    if bedN <= 4:
        return
    score = words[4 - offset]
    try:
        score = float(score)
    except ValueError:
        pass
    else:
        if int_score and score.is_integer():
            score = int(score)
    alignment.score = score
    if bedN > 6:
        alignment.thickStart = int(words[6 - offset])
    if bedN > 7:
        alignment.thickEnd = int(words[7 - offset])
    if bedN > 8:
        alignment.itemRgb = words[8 - offset]


class AlignmentWriter(interfaces.AlignmentWriter):
    """Alignment file writer for the Browser Extensible Data (BED) file format."""

    def __init__(self, target, bedN=12):
        """Create an AlignmentWriter object.

        Arguments:
         - target    - output stream or file name
         - bedN      - number of columns in the BED file.
                       This must be between 3 and 12; default value is 12.

        """
        if bedN < 3 or bedN > 12:
            raise ValueError("bedN must be between 3 and 12")
        super().__init__(target)
        self.bedN = bedN

    def format_alignment(self, alignment):
        """Return a string with one alignment formatted as a BED line."""
        if not isinstance(alignment, Alignment):
            raise TypeError("Expected an Alignment object")
        coordinates = alignment.coordinates
        if not coordinates.size:  # alignment consists of gaps only
            return ""
        bedN = self.bedN
        target, query = alignment.sequences
        chrom = getattr(target, "id", None)
        if chrom is None:
            chrom = "target"
        strand, blockSizes, blockStarts, chromStart, chromEnd = _extract_bed_blocks(
            coordinates
        )
        fields = [chrom, str(chromStart), str(chromEnd)]
        if bedN > 3:
            name = getattr(query, "id", None)
            fields.append("query" if name is None else name)
        if bedN > 4:
            fields.append(format(getattr(alignment, "score", 0), "g"))
        if bedN > 5:
            fields.append(strand)
        if bedN > 6:
            fields.append(str(getattr(alignment, "thickStart", chromStart)))
        if bedN > 7:
            fields.append(str(getattr(alignment, "thickEnd", chromEnd)))
        if bedN > 8:
            fields.append(str(getattr(alignment, "itemRgb", "0")))
        if bedN > 9:
            fields.append(str(len(blockSizes)))
        if bedN > 10:
            fields.append(",".join(map(str, blockSizes)) + ",")
        if bedN > 11:
            fields.append(",".join(str(s - chromStart) for s in blockStarts) + ",")
        return "\t".join(fields) + "\n"


class AlignmentIterator(interfaces.AlignmentIterator):
    """Alignment iterator for Browser Extensible Data (BED) files.

    Each line in the file contains one pairwise alignment, which are loaded
    and returned incrementally.  Additional alignment information is stored as
    attributes of each alignment.
    """

    fmt = "BED"

    def _read_next_alignment(self, stream):
        for line in stream:
            # note that we cannot extract one line by calling next, as stream
            # may be iterable but not an iterator (for example, TemporaryFile
            # or NamedTemporaryFile objects in tempfile).
            words = line.split()
            bedN = len(words)
            if bedN < 3 or bedN > 12:
                raise ValueError("expected between 3 and 12 columns, found %d" % bedN)
            chrom = words[0]
            chromStart = int(words[1])
            chromEnd = int(words[2])
            name = words[3] if bedN > 3 else None
            strand = words[5] if bedN > 5 else "+"
            coordinates, qSize = _parse_bed_coordinates(
                chromStart, chromEnd, strand, words, 9 if bedN > 9 else None
            )
            query_record = SeqRecord(Seq(None, length=qSize), id=name, description="")
            target_record = SeqRecord(
                Seq(None, length=sys.maxsize), id=chrom, description=""
            )
            alignment = Alignment([target_record, query_record], coordinates)
            _set_bed_attributes(alignment, bedN, words)
            return alignment
