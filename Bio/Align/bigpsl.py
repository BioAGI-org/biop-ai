# Copyright 2022 by Michiel de Hoon.  All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Bio.Align support for alignment files in the bigPsl format.

A bigPsl file is a bigBed file with a BED12+13 format consisting of the 12
predefined BED fields and 13 custom fields defined in the autoSql file
bigPsl.as. This module uses the Bio.Align.bigbed module to parse the file,
but stores the data in a PSL-consistent manner as defined in bigPsl.as. As the
bigPsl format is a special case of the bigBed format, bigPsl files are binary
and are indexed as bigBed files.

See http://genome.ucsc.edu/goldenPath/help/bigPsl.html for more information.

You are expected to use this module via the Bio.Align functions.
"""

import numpy as np

from Bio.Align import Alignment
from Bio.Align import Alignments
from Bio.Align import bigbed
from Bio.Align.bigbed import AutoSQLTable
from Bio.Align.bigbed import Field
from Bio.Align.psl import _build_coordinates_from_blocks
from Bio.Align.psl import _count_block_matches
from Bio.Align.psl import _validate_block_lists
from Bio.Align.psl import _validate_endpoints
from Bio.Seq import reverse_complement
from Bio.Seq import Seq
from Bio.SeqFeature import Location
from Bio.SeqFeature import SeqFeature
from Bio.SeqIO.InsdcIO import _insdc_location_string
from Bio.SeqRecord import SeqRecord

declaration = AutoSQLTable(
    "bigPsl",
    "bigPsl pairwise alignment",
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
            as_type="string",
            name="name",
            comment="Name or ID of item, ideally both human readable and unique",
        ),
        Field(
            as_type="uint",
            name="score",
            comment="Score (0-1000)",
        ),
        Field(
            as_type="char[1]",
            name="strand",
            comment="+ or - indicates whether the query aligns to the + or - strand on the reference",
        ),
        Field(
            as_type="uint",
            name="thickStart",
            comment="Start of where display should be thick (start codon)",
        ),
        Field(
            as_type="uint",
            name="thickEnd",
            comment="End of where display should be thick (stop codon)",
        ),
        Field(
            as_type="uint",
            name="reserved",
            comment="RGB value (use R,G,B string in input file)",
        ),
        Field(
            as_type="int",
            name="blockCount",
            comment="Number of blocks",
        ),
        Field(
            as_type="int[blockCount]",
            name="blockSizes",
            comment="Comma separated list of block sizes",
        ),
        Field(
            as_type="int[blockCount]",
            name="chromStarts",
            comment="Start positions relative to chromStart",
        ),
        Field(
            as_type="uint",
            name="oChromStart",
            comment="Start position in other chromosome",
        ),
        Field(
            as_type="uint",
            name="oChromEnd",
            comment="End position in other chromosome",
        ),
        Field(
            as_type="char[1]",
            name="oStrand",
            comment="+ or -, - means that psl was reversed into BED-compatible coordinates",
        ),
        Field(
            as_type="uint",
            name="oChromSize",
            comment="Size of other chromosome.",
        ),
        Field(
            as_type="int[blockCount]",
            name="oChromStarts",
            comment="Start positions relative to oChromStart or from oChromStart+oChromSize depending on strand",
        ),
        Field(
            as_type="lstring",
            name="oSequence",
            comment="Sequence on other chrom (or edit list, or empty)",
        ),
        Field(
            as_type="string",
            name="oCDS",
            comment="CDS in NCBI format",
        ),
        Field(
            as_type="uint",
            name="chromSize",
            comment="Size of target chromosome",
        ),
        Field(
            as_type="uint",
            name="match",
            comment="Number of bases matched.",
        ),
        Field(
            as_type="uint",
            name="misMatch",
            comment="Number of bases that don't match",
        ),
        Field(
            as_type="uint",
            name="repMatch",
            comment="Number of bases that match but are part of repeats",
        ),
        Field(
            as_type="uint",
            name="nCount",
            comment="Number of 'N' bases",
        ),
        Field(
            as_type="uint",
            name="seqType",
            comment="0=empty, 1=nucleotide, 2=amino_acid",
        ),
    ],
)


class AlignmentWriter(bigbed.AlignmentWriter):
    """Alignment file writer for the bigPsl file format."""

    fmt = "bigPsl"

    def __init__(
        self,
        target,
        targets=None,
        compress=True,
        extraIndex=(),
        cds=False,
        fa=False,
        mask=None,
        wildcard="N",
    ):
        """Create an AlignmentWriter object.

        Arguments:
         - target      - output stream or file name.
         - targets     - A list of SeqRecord objects with the chromosomes in the
                         order as they appear in the alignments. The sequence
                         contents in each SeqRecord may be undefined, but the
                         sequence length must be defined, as in this example:

                         SeqRecord(Seq(None, length=248956422), id="chr1")

                         If targets is None (the default value), the alignments
                         must have an attribute .targets providing the list of
                         SeqRecord objects.
         - compress    - If True (default), compress data using zlib.
                         If False, do not compress data.
         - extraIndex  - List of strings with the names of extra columns to be
                         indexed.
                         Default value is an empty list.
         - cds         - If True, look for a query feature of type CDS and write
                         it in NCBI style in the PSL file (default: False).
         - fa          - If True, include the query sequence in the PSL file
                         (default: False).
         - mask        - Specify if repeat regions in the target sequence are
                         masked and should be reported in the `repMatches` field
                         instead of in the `matches` field.
                         Acceptable values are
                         None   : no masking (default);
                         "lower": masking by lower-case characters;
                         "upper": masking by upper-case characters.
         - wildcard    - Report alignments to the wildcard character in the
                         target or query sequence in the `nCount` field instead
                         of in the `matches`, `misMatches`, or `repMatches`
                         fields.
                         Default value is 'N'.
        """
        super().__init__(
            target,
            bedN=12,
            declaration=declaration,
            targets=targets,
            compress=compress,
            extraIndex=extraIndex,
        )
        self.cds = cds
        self.fa = fa
        self.mask = mask
        self.wildcard = wildcard

    def _extract_blocks_and_counts(self, coordinates, target, query, dnax):
        matches = misMatches = repMatches = nCount = 0
        blockSizes = []
        qStarts = []
        tStarts = []
        tStart, qStart = coordinates[:, 0]
        qCount = 0
        for tEnd, qEnd in coordinates[:, 1:].transpose():
            if tStart == tEnd:
                qStart = qEnd
            elif qStart == qEnd:
                tStart = tEnd
            else:
                tCount = tEnd - tStart
                qCount = qEnd - qStart
                tStarts.append(tStart)
                qStarts.append(qStart)
                blockSizes.append(qCount)
                if tCount == qCount:
                    if dnax is True:
                        raise ValueError(
                            f"Expected target steps three times the query "
                            f"steps in every aligned block (translated DNA "
                            f"aligned to protein), found steps {tCount}, "
                            f"{qCount}"
                        )
                    dnax = False
                elif tCount != 3 * qCount or dnax is False:
                    # translated DNA aligned to protein, typically generated by
                    # blat -t=dnax -q=prot
                    raise ValueError(
                        f"Expected equal target and query steps in every "
                        f"aligned block, or target steps three times the "
                        f"query steps in every block, found steps "
                        f"{tCount}, {qCount}"
                    )
                else:
                    dnax = True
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
            np.array(blockSizes),
            np.array(qStarts),
            qCount,
            dnax,
        )

    def _prepare_alignment(self, alignment):
        if not isinstance(alignment, Alignment):
            raise TypeError("Expected an Alignment object")
        coordinates = alignment.coordinates
        if not coordinates.size:  # alignment consists of gaps only
            return False
        target, query = alignment.sequences
        query = getattr(query, "seq", query)
        target = getattr(target, "seq", target)
        tSize = len(target)
        qSize = len(query)
        # dnax: True for translated DNA aligned to protein, False for DNA/RNA to DNA/RNA
        dnax = None
        if coordinates[1, 0] > coordinates[1, -1]:
            # DNA/RNA mapped to reverse strand of DNA/RNA
            strand = "-"
            query = reverse_complement(query)
            coordinates = coordinates.copy()
            coordinates[1, :] = qSize - coordinates[1, :]
        elif coordinates[0, 0] > coordinates[0, -1]:
            # protein mapped to reverse strand of DNA
            strand = "-"
            target = reverse_complement(target)
            coordinates = coordinates.copy()
            coordinates[0, :] = tSize - coordinates[0, :]
            dnax = True
        else:
            strand = "+"
        (
            matches,
            misMatches,
            repMatches,
            nCount,
            blockSizes,
            qStarts,
            qCount,
            dnax,
        ) = self._extract_blocks_and_counts(coordinates, target, query, dnax)
        matches = getattr(alignment, "matches", matches)
        misMatches = getattr(alignment, "misMatches", misMatches)
        repMatches = getattr(alignment, "repMatches", repMatches)
        nCount = getattr(alignment, "nCount", nCount)
        qStart = qStarts[0]  # start of alignment in query
        qEnd = qStarts[-1] + qCount  # end of alignment in query
        oStrand = "+"
        if strand == "-":
            if dnax is True:
                oStrand = "-"
                qStarts = (qSize - (qStarts + blockSizes))[::-1]
                alignment.coordinates = alignment.coordinates[:, ::-1]
            else:
                qStart, qEnd = qSize - qEnd, qSize - qStart
        oSequence = str(alignment.query.seq) if self.fa is True else ""
        if self.cds is True:
            for feature in alignment.query.features:
                if feature.type == "CDS":
                    oCDS = _insdc_location_string(
                        feature.location, len(alignment.query)
                    )
                    break
            else:
                oCDS = "n/a"
        else:
            oCDS = ""
        molecule_type = alignment.query.annotations.get("molecule_type")
        seqType = {"DNA": "1", "protein": "2"}.get(molecule_type, "0")
        alignment.annotations.update(
            {
                "oChromStart": str(qStart),
                "oChromEnd": str(qEnd),
                "oStrand": oStrand,
                "oChromSize": str(qSize),
                "oChromStarts": ",".join(map(str, qStarts)),
                "oSequence": oSequence,
                "oCDS": oCDS,
                "chromSize": str(tSize),
                "match": str(matches),
                "misMatch": str(misMatches),
                "repMatch": str(repMatches),
                "nCount": str(nCount),
                "seqType": seqType,
            }
        )
        return True

    def write_file(self, stream, alignments):
        """Write the file."""
        fixed_alignments = Alignments()
        for alignment in alignments:
            if self._prepare_alignment(alignment):
                fixed_alignments.append(alignment)
        fixed_alignments.sort(
            key=lambda alignment: (alignment.target.id, alignment.coordinates[0, 0])
        )
        fixed_alignments.targets = alignments.targets
        bigbed.AlignmentWriter(
            stream, bedN=12, declaration=declaration, compress=self.compress
        ).write(fixed_alignments)


class AlignmentIterator(bigbed.AlignmentIterator):
    """Alignment iterator for bigPsl files.

    The pairwise alignments stored in the bigPsl file are loaded and returned
    incrementally.  Additional alignment information is stored as attributes
    of each alignment.
    """

    fmt = "bigPsl"

    def _analyze_fields(self, fields, fieldCount, definedFieldCount):
        names = (
            "chrom",
            "chromStart",
            "chromEnd",
            "name",  # 0
            "score",  # 1
            "strand",  # 2
            "thickStart",  # 3
            "thickEnd",  # 4
            "reserved",  # 5
            "blockCount",  # 6
            "blockSizes",  # 7
            "chromStarts",  # 8
            "oChromStart",  # 9
            "oChromEnd",  # 10
            "oStrand",  # 11
            "oChromSize",  # 12
            "oChromStarts",  # 13
            "oSequence",  # 14
            "oCDS",  # 15
            "chromSize",  # 16
            "match",  # 17
            "misMatch",  # 18
            "repMatch",  # 19
            "nCount",  # 20
            "seqType",  # 21
        )
        for i, name in enumerate(names):
            if name != fields[i].name:
                raise ValueError(
                    f"Expected field name '{name}'; found '{fields[i].name}'"
                )

    @staticmethod
    def _build_query_record(words, qName, qSize, tBlockSizes):
        query_sequence = words[14]
        if query_sequence == "":
            query_sequence = Seq(None, length=qSize)
        else:
            query_sequence = Seq(query_sequence)
            if len(query_sequence) != qSize:
                raise ValueError(
                    "Inconsistent query sequence length (%d, expected %d)"
                    % (len(query_sequence), qSize)
                )
        query_record = SeqRecord(query_sequence, id=qName)
        cds = words[15]
        if cds and cds != "n/a":
            query_record.features.append(
                SeqFeature(Location.fromstring(cds), type="CDS")
            )
        seqType = words[21]
        if seqType == "0":
            qBlockSizes = tBlockSizes
        elif seqType == "1":
            query_record.annotations["molecule_type"] = "DNA"
            qBlockSizes = tBlockSizes
        elif seqType == "2":
            query_record.annotations["molecule_type"] = "protein"
            qBlockSizes = tBlockSizes // 3
        else:
            raise ValueError("Unexpected sequence type '%s'" % seqType)
        return query_record, qBlockSizes

    def _create_alignment(self, chromId, tStart, tEnd, rest, dataStart, dataEnd):
        if rest[dataEnd - 1] != 0:
            raise ValueError(
                f"Expected the data of the bigPsl item at {tStart}-{tEnd} "
                f"to end with a NUL byte, found {rest[dataEnd - 1 : dataEnd]!r}"
            )
        words = rest[dataStart : dataEnd - 1].decode().split("\t")
        if len(words) != 22:
            raise ValueError(
                "Unexpected number of fields (%d, expected 22)" % len(words)
            )
        target_record = self.targets[chromId]
        tSize = int(words[16])
        if len(target_record) != tSize:
            raise ValueError(
                "Unexpected chromosome size %d (expected %d)"
                % (tSize, len(target_record))
            )
        strand = words[2]
        qName = words[0]
        qSize = int(words[12])
        blockCount = int(words[6])
        blockSizes = [int(b) for b in words[7].rstrip(",").split(",")]
        tStarts = [int(s) for s in words[8].rstrip(",").split(",")]
        qStarts = [int(s) for s in words[13].rstrip(",").split(",")]
        _validate_block_lists(blockCount, blockSizes, qStarts, tStarts)
        qStarts = np.array(qStarts)
        tStarts = np.array(tStarts) + tStart
        tBlockSizes = np.array(blockSizes)
        query_record, qBlockSizes = self._build_query_record(
            words, qName, qSize, tBlockSizes
        )
        qStrand = words[11]
        if qStrand == "-" and strand == "-":
            tStart, tEnd = tEnd, tStart
            qStarts = (qSize - qStarts - qBlockSizes)[::-1]
            tStarts = (tSize - tStarts - tBlockSizes)[::-1]
            qBlockSizes = qBlockSizes[::-1]
            tBlockSizes = tBlockSizes[::-1]
        coordinates = _build_coordinates_from_blocks(
            tBlockSizes, qBlockSizes, tStarts, qStarts
        )
        qStart, qEnd = int(words[9]), int(words[10])
        if strand == "-":
            if qStrand == "-":
                coordinates[0, :] = tSize - coordinates[0, :]
            else:
                qStart, qEnd = qEnd, qStart
                coordinates[1, :] = qSize - coordinates[1, :]
        _validate_endpoints(coordinates, tStart, tEnd, qStart, qEnd)
        alignment = Alignment([target_record, query_record], coordinates)
        alignment.annotations = {}
        score = words[1]
        try:
            score = float(score)
        except ValueError:
            pass
        else:
            if score.is_integer():
                score = int(score)
        alignment.score = score
        alignment.thickStart = int(words[3])
        alignment.thickEnd = int(words[4])
        alignment.itemRgb = words[5]
        alignment.matches = int(words[17])
        alignment.misMatches = int(words[18])
        alignment.repMatches = int(words[19])
        alignment.nCount = int(words[20])
        return alignment
