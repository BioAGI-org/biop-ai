# Copyright 2022 by Michiel de Hoon.  All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Bio.Align support for the "psl" pairwise alignment format.

The Pattern Space Layout (PSL) format, described by UCSC, stores a series
of pairwise alignments in a single file. Typically they are used for
transcript to genome alignments. PSL files store the alignment positions
and alignment scores, but do not store the aligned sequences.

See http://genome.ucsc.edu/FAQ/FAQformat.html#format2

You are expected to use this module via the Bio.Align functions.

Coordinates in the PSL format are defined in terms of zero-based start
positions (like Python) and aligning region sizes.

A minimal aligned region of length one and starting at first position in the
source sequence would have ``start == 0`` and ``size == 1``.

As we can see in this example, ``start + size`` will give one more than the
zero-based end position. We can therefore manipulate ``start`` and
``start + size`` as python list slice boundaries.
"""

from itertools import chain
from itertools import compress

import numpy as np

from Bio.Align import Alignment
from Bio.Align import interfaces
from Bio.Seq import reverse_complement
from Bio.Seq import Seq
from Bio.Seq import UndefinedSequenceError
from Bio.SeqFeature import CompoundLocation
from Bio.SeqFeature import ExactPosition
from Bio.SeqFeature import SeqFeature
from Bio.SeqFeature import SimpleLocation
from Bio.SeqRecord import SeqRecord


def _seq_to_bytes(seq):
    try:
        return bytes(seq)
    except TypeError:  # string
        return bytes(seq, "ASCII")
    except UndefinedSequenceError:  # sequence contents is unknown
        return None


def _count_block_matches(tSeq, qSeq, qCount, mask, wildcard):
    t_bytes = _seq_to_bytes(tSeq)
    q_bytes = _seq_to_bytes(qSeq)
    if t_bytes is None or q_bytes is None:
        # contents of at least one sequence is unknown;
        # count all aligned letters as matches:
        return qCount, 0, 0, 0
    matches = 0
    misMatches = 0
    repMatches = 0
    nCount = 0
    if mask in ("lower", "upper"):
        if mask == "lower":
            t_norm, q_norm = t_bytes.upper(), q_bytes.upper()
        else:
            t_norm, q_norm = t_bytes.lower(), q_bytes.lower()
        for u1, u2, c1 in zip(t_norm, q_norm, t_bytes):
            if u1 == wildcard or u2 == wildcard:
                nCount += 1
            elif u1 == u2:
                if u1 == c1:
                    matches += 1
                else:
                    repMatches += 1
            else:
                misMatches += 1
    else:
        for u1, u2 in zip(t_bytes.upper(), q_bytes.upper()):
            if u1 == wildcard or u2 == wildcard:
                nCount += 1
            elif u1 == u2:
                matches += 1
            else:
                misMatches += 1
    return matches, misMatches, repMatches, nCount


def _validate_block_lists(blockCount, blockSizes, qStarts, tStarts):
    if min(blockSizes) < 0:
        raise ValueError("Negative block size %d" % min(blockSizes))
    if len(blockSizes) != blockCount:
        raise ValueError(
            "Inconsistent number of blocks (%d found, expected %d)"
            % (len(blockSizes), blockCount)
        )
    if len(qStarts) != blockCount:
        raise ValueError(
            "Inconsistent number of query start positions (%d found, expected %d)"
            % (len(qStarts), blockCount)
        )
    if len(tStarts) != blockCount:
        raise ValueError(
            "Inconsistent number of target start positions (%d found, expected %d)"
            % (len(tStarts), blockCount)
        )


def _build_coordinates_from_blocks(tBlockSizes, qBlockSizes, tStarts, qStarts):
    qPosition = qStarts[0]
    tPosition = tStarts[0]
    coordinates = [[tPosition, qPosition]]
    for tBlockSize, qBlockSize, tStart, qStart in zip(
        tBlockSizes, qBlockSizes, tStarts, qStarts
    ):
        if tStart != tPosition:
            coordinates.append([tStart, qPosition])
            tPosition = tStart
        if qStart != qPosition:
            coordinates.append([tPosition, qStart])
            qPosition = qStart
        tPosition += tBlockSize
        qPosition += qBlockSize
        coordinates.append([tPosition, qPosition])
    return np.array(coordinates, np.intp).transpose()


def _validate_endpoints(coordinates, tStart, tEnd, qStart, qEnd):
    checks = (
        ("tStart", tStart, coordinates[0, 0]),
        ("tEnd", tEnd, coordinates[0, -1]),
        ("qStart", qStart, coordinates[1, 0]),
        ("qEnd", qEnd, coordinates[1, -1]),
    )
    for name, found, expected in checks:
        if found != expected:
            raise ValueError(
                "Inconsistent %s found (%d, expected %d)" % (name, found, expected)
            )


class AlignmentWriter(interfaces.AlignmentWriter):
    """Alignment file writer for the Pattern Space Layout (PSL) file format."""

    fmt = "PSL"

    def __init__(self, target, header=True, mask=None, wildcard="N"):
        """Create an AlignmentWriter object.

        Arguments:
         - target    - output stream or file name
         - header    - If True (default), write the PSL header consisting of
                       five lines containing the PSL format version and a
                       header for each column.
                       If False, suppress the PSL header, resulting in a simple
                       tab-delimited file.
         - mask      - Specify if repeat regions in the target sequence are
                       masked and should be reported in the `repMatches` field
                       of the PSL file instead of in the `matches` field.
                       Acceptable values are
                       None   : no masking (default);
                       "lower": masking by lower-case characters;
                       "upper": masking by upper-case characters.
         - wildcard  - Report alignments to the wildcard character in the
                       target or query sequence in the `nCount` field of the
                       PSL file instead of in the `matches`, `misMatches`, or
                       `repMatches` fields.
                       Default value is 'N'.

        """
        super().__init__(target)
        self.header = header
        if wildcard is not None:
            if mask == "upper":
                wildcard = ord(wildcard.lower())
            else:
                wildcard = ord(wildcard.upper())
        self.wildcard = wildcard
        self.mask = mask

    def write_header(self, stream, alignments):
        """Write the PSL header."""
        if not self.header:
            return
        try:
            metadata = alignments.metadata
        except AttributeError:
            version = "3"
        else:
            version = metadata.get("psLayout version", "3")
        # fmt: off
        stream.write(
            f"""\
psLayout version {version}

match	mis- 	rep. 	N's	Q gap	Q gap	T gap	T gap	strand	Q        	Q   	Q    	Q  	T        	T   	T    	T  	block	blockSizes 	qStarts	 tStarts
     	match	match	   	count	bases	count	bases	      	name     	size	start	end	name     	size	start	end	count
---------------------------------------------------------------------------------------------------------------------------------------------------------------
"""  # noqa: W191, E101
        )
        # fmt: on

    @staticmethod
    def _normalize_orientation(coordinates, target, query, tSize, qSize):
        steps = abs(np.diff(coordinates, 1))
        aligned = steps.min(0) > 0
        tCount, qCount = steps[:, aligned].sum(1)
        if tCount == qCount:
            dnax = False
            if coordinates[0, 0] > coordinates[0, -1]:
                coordinates = coordinates[:, ::-1]
            if coordinates[1, 0] > coordinates[1, -1]:
                # DNA/RNA mapped to reverse strand of DNA/RNA
                strand = "-"
                query = reverse_complement(query)
                coordinates = coordinates.copy()
                coordinates[1, :] = qSize - coordinates[1, :]
            else:
                strand = "+"
        elif tCount == 3 * qCount:
            dnax = True
            if coordinates[0, 0] > coordinates[0, -1]:
                # protein mapped to reverse strand of DNA
                strand = "-"
                target = reverse_complement(target)
                coordinates = coordinates.copy()
                coordinates[0, :] = tSize - coordinates[0, :]
            else:
                strand = "+"
        else:
            raise ValueError("inconsistent step sizes %d, %d" % (tCount, qCount))
        return coordinates, target, query, strand, dnax

    def _extract_blocks_and_counts(
        self, coordinates, target, query, tSize, qSize, dnax
    ):
        matches = misMatches = repMatches = nCount = 0
        qNumInsert = qBaseInsert = tNumInsert = tBaseInsert = 0
        blockSizes = []
        qStarts = []
        tStarts = []
        tStart, qStart = coordinates[:, 0]
        tCount = qCount = 0
        for tEnd, qEnd in coordinates[:, 1:].transpose():
            if tStart == tEnd:
                if qStart > 0 and qEnd < qSize:
                    qNumInsert += 1
                    qBaseInsert += qEnd - qStart
                qStart = qEnd
            elif qStart == qEnd:
                if tStart > 0 and tEnd < tSize:
                    tNumInsert += 1
                    tBaseInsert += tEnd - tStart
                tStart = tEnd
            else:
                tCount = tEnd - tStart
                qCount = qEnd - qStart
                tStarts.append(tStart)
                qStarts.append(qStart)
                blockSizes.append(qCount)
                if tCount == qCount:
                    if dnax:
                        raise ValueError(
                            f"Expected target steps three times the query steps "
                            f"in every aligned block (translated DNA aligned to "
                            f"protein), found steps {tCount}, {qCount}"
                        )
                elif tCount != 3 * qCount or not dnax:
                    # translated DNA aligned to protein, typically generated by
                    # blat -t=dnax -q=prot
                    raise ValueError(
                        f"Expected equal target and query steps in every "
                        f"aligned block, or target steps three times the "
                        f"query steps in every block, found steps "
                        f"{tCount}, {qCount}"
                    )
                m, mm, rm, nc = _count_block_matches(
                    target[tStart:tEnd],
                    query[qStart:qEnd],
                    qCount,
                    self.mask,
                    self.wildcard,
                )
                matches += m
                misMatches += mm
                repMatches += rm
                nCount += nc
                tStart = tEnd
                qStart = qEnd
        return (
            matches,
            misMatches,
            repMatches,
            nCount,
            qNumInsert,
            qBaseInsert,
            tNumInsert,
            tBaseInsert,
            blockSizes,
            qStarts,
            tStarts,
            tCount,
            qCount,
        )

    def format_alignment(self, alignment):
        """Return a string with a single alignment formatted as one PSL line."""
        if not isinstance(alignment, Alignment):
            raise TypeError("Expected an Alignment object")
        coordinates = alignment.coordinates
        if not coordinates.size:  # alignment consists of gaps only
            return ""
        target, query = alignment.sequences
        qName = getattr(query, "id", "query")
        query = getattr(query, "seq", query)
        tName = getattr(target, "id", "target")
        target = getattr(target, "seq", target)
        tSize = len(target)
        qSize = len(query)
        coordinates, target, query, strand, dnax = self._normalize_orientation(
            coordinates, target, query, tSize, qSize
        )
        (
            matches,
            misMatches,
            repMatches,
            nCount,
            qNumInsert,
            qBaseInsert,
            tNumInsert,
            tBaseInsert,
            blockSizes,
            qStarts,
            tStarts,
            tCount,
            qCount,
        ) = self._extract_blocks_and_counts(
            coordinates, target, query, tSize, qSize, dnax
        )
        matches = getattr(alignment, "matches", matches)
        misMatches = getattr(alignment, "misMatches", misMatches)
        repMatches = getattr(alignment, "repMatches", repMatches)
        nCount = getattr(alignment, "nCount", nCount)
        tStart = tStarts[0]  # start of alignment in target
        qStart = qStarts[0]  # start of alignment in query
        tEnd = tStarts[-1] + tCount  # end of alignment in target
        qEnd = qStarts[-1] + qCount  # end of alignment in query
        if strand == "-":
            if dnax is True:
                tStart, tEnd = tSize - tEnd, tSize - tStart
            else:
                qStart, qEnd = qSize - qEnd, qSize - qStart
        if dnax:
            strand = "+" + strand
        words = [
            str(matches),
            str(misMatches),
            str(repMatches),
            str(nCount),
            str(qNumInsert),
            str(qBaseInsert),
            str(tNumInsert),
            str(tBaseInsert),
            strand,
            qName,
            str(qSize),
            str(qStart),
            str(qEnd),
            tName,
            str(tSize),
            str(tStart),
            str(tEnd),
            str(len(blockSizes)),
            ",".join(map(str, blockSizes)) + ",",
            ",".join(map(str, qStarts)) + ",",
            ",".join(map(str, tStarts)) + ",",
        ]
        return "\t".join(words) + "\n"


class AlignmentIterator(interfaces.AlignmentIterator):
    """Alignment iterator for Pattern Space Layout (PSL) files.

    Each line in the file contains one pairwise alignment, which are loaded
    and returned incrementally.  Alignment score information such as the number
    of matches and mismatches are stored as attributes of each alignment.
    """

    fmt = "PSL"

    def _read_header(self, stream):
        line = stream.readline()
        if line.startswith("psLayout "):
            words = line.split()
            if words[1] != "version":
                raise ValueError("Unexpected word '%s' in header line" % words[1])
            self.metadata = {"psLayout version": words[2]}
            line = stream.readline()
            line = stream.readline()
            line = stream.readline()
            line = stream.readline()
            if line.lstrip("-").strip() != "":
                raise ValueError("End of header not found")
        else:
            self._line = line

    @staticmethod
    def _validate_inserts(coordinates, qSize, tSize, words):
        qNumInsert = qBaseInsert = tNumInsert = tBaseInsert = 0
        tStart, qStart = coordinates[:, 0]
        for tEnd, qEnd in coordinates[:, 1:].transpose():
            tCount = tEnd - tStart
            qCount = qEnd - qStart
            if tCount == 0:
                if qStart > 0 and qEnd < qSize:
                    qNumInsert += 1
                    qBaseInsert += qCount
                qStart = qEnd
            elif qCount == 0:
                if tStart > 0 and tEnd < tSize:
                    tNumInsert += 1
                    tBaseInsert += tCount
                tStart = tEnd
            else:
                tStart = tEnd
                qStart = qEnd
        checks = (
            ("qNumInsert", words[4], qNumInsert),
            ("qBaseInsert", words[5], qBaseInsert),
            ("tNumInsert", words[6], tNumInsert),
            ("tBaseInsert", words[7], tBaseInsert),
        )
        for name, raw, expected in checks:
            if expected != int(raw):
                raise ValueError(
                    "Inconsistent %s found (%s, expected %d)" % (name, raw, expected)
                )

    @staticmethod
    def _build_cds_feature(coordinates, tSeqs, strand):
        tPrev, qStart = coordinates[:, 0]
        locations = []
        strand_sign = +1 if strand == "++" else -1
        for tCurr, qEnd in coordinates[:, 1:].transpose():
            tLow, tHigh = (tPrev, tCurr) if strand == "++" else (tCurr, tPrev)
            if qStart < qEnd and tLow < tHigh:
                locations.append(
                    SimpleLocation(
                        ExactPosition(tLow),
                        ExactPosition(tHigh),
                        strand=strand_sign,
                    )
                )
            tPrev = tCurr
            qStart = qEnd
        location = (
            CompoundLocation(locations, "join") if len(locations) > 1 else locations[0]
        )
        return SeqFeature(
            location, type="CDS", qualifiers={"translation": ["".join(tSeqs)]}
        )

    @classmethod
    def _parse_pslx_sequences(
        cls, words, nonempty, qStarts, tStarts, qSize, tSize, strand, coordinates
    ):
        qSeqs = list(compress(words[21].rstrip(",").split(","), nonempty))
        tSeqs = list(compress(words[22].rstrip(",").split(","), nonempty))
        qSeq = dict(zip(qStarts, qSeqs))
        feature = None
        if strand in ("++", "+-"):
            # protein sequence aligned against translated DNA sequence
            target_sequence = Seq(None, length=tSize)
            query_sequence = Seq(qSeq, length=qSize)
            feature = cls._build_cds_feature(coordinates, tSeqs, strand)
        else:
            tSeq = dict(zip(tStarts, tSeqs))
            target_sequence = Seq(tSeq, length=tSize)
            query_sequence = Seq(qSeq, length=qSize)
            if strand == "-":
                query_sequence = query_sequence.reverse_complement()
        return target_sequence, query_sequence, feature

    def _read_next_alignment(self, stream):
        try:
            line = self._line
        except AttributeError:
            lines = stream
        else:
            del self._line
            lines = chain([line], stream)
        for line in lines:
            words = line.split()
            if len(words) == 23:
                pslx = True
            elif len(words) == 21:
                pslx = False
            else:
                raise ValueError("line has %d columns; expected 21 or 23" % len(words))
            strand = words[8]
            qName = words[9]
            qSize = int(words[10])
            tName = words[13]
            tSize = int(words[14])
            blockCount = int(words[17])
            blockSizes = [int(b) for b in words[18].rstrip(",").split(",")]
            qStarts = [int(s) for s in words[19].rstrip(",").split(",")]
            tStarts = [int(s) for s in words[20].rstrip(",").split(",")]
            _validate_block_lists(blockCount, blockSizes, qStarts, tStarts)
            # UCSC tools accept a zero-size block. It has no aligned columns,
            # so drop it; the insert counts are then checked without it.
            nonempty = [blockSize > 0 for blockSize in blockSizes]
            if not any(nonempty):
                raise ValueError("No block of positive size")
            qStarts = np.array(list(compress(qStarts, nonempty)))
            tStarts = np.array(list(compress(tStarts, nonempty)))
            qBlockSizes = np.array(list(compress(blockSizes, nonempty)))
            tBlockSizes = 3 * qBlockSizes if strand in ("++", "+-") else qBlockSizes
            coordinates = _build_coordinates_from_blocks(
                tBlockSizes, qBlockSizes, tStarts, qStarts
            )
            self._validate_inserts(coordinates, qSize, tSize, words)
            qStart, qEnd = int(words[11]), int(words[12])
            tStart, tEnd = int(words[15]), int(words[16])
            if strand == "-":
                qStart, qEnd = qEnd, qStart
                coordinates[1, :] = qSize - coordinates[1, :]
            elif strand == "+-":
                tStart, tEnd = tEnd, tStart
                coordinates[0, :] = tSize - coordinates[0, :]
            _validate_endpoints(coordinates, tStart, tEnd, qStart, qEnd)
            if pslx:
                target_sequence, query_sequence, feature = self._parse_pslx_sequences(
                    words, nonempty, qStarts, tStarts, qSize, tSize, strand, coordinates
                )
            else:
                target_sequence = Seq(None, length=tSize)
                query_sequence = Seq(None, length=qSize)
                feature = None
            target_record = SeqRecord(target_sequence, id=tName, description="")
            query_record = SeqRecord(query_sequence, id=qName, description="")
            if feature is not None:
                target_record.features.append(feature)
            alignment = Alignment([target_record, query_record], coordinates)
            alignment.matches = int(words[0])
            alignment.misMatches = int(words[1])
            alignment.repMatches = int(words[2])
            alignment.nCount = int(words[3])
            return alignment
