# Copyright 2000, 2004 by Brad Chapman.
# Revisions copyright 2010-2013, 2015-2018 by Peter Cock.
# All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Code for dealing with sequence alignments.

One of the most important things in this module is the MultipleSeqAlignment
class, used in the Bio.AlignIO module.

"""

__all__ = [
    "Alignment",
    "Alignments",
    "AlignmentsAbstractBaseClass",
    "CodonAligner",
    "MultipleSeqAlignment",
    "PairwiseAligner",
    "PairwiseAlignments",
    "codon_align",
    "formats",
    "global_align",
    "local_align",
    "parse",
    "read",
    "register_format",
    "write",
]

import copy
import numbers
import sys
from abc import ABC
from abc import abstractmethod
from itertools import zip_longest

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Please install NumPy if you want to use Bio.Align. See http://www.numpy.org/"
    ) from None

from Bio._io_registry import FormatRegistry as _FormatRegistry
from Bio.Align import _aligncore
from Bio.Align import _alignmentcounts
from Bio.Align import _codonaligner
from Bio.Align import _pairwisealigner
from Bio.Align import substitution_matrices
from Bio.Data import CodonTable
from Bio.Seq import _dna_complement_table
from Bio.Seq import _PartiallyDefinedSequenceData
from Bio.Seq import _rna_complement_table
from Bio.Seq import _UndefinedSequenceData
from Bio.Seq import MutableSeq
from Bio.Seq import reverse_complement
from Bio.Seq import Seq
from Bio.Seq import SequenceDataAbstractBaseClass
from Bio.Seq import translate
from Bio.Seq import UndefinedSequenceError
from Bio.SeqRecord import _RestrictedDict
from Bio.SeqRecord import SeqRecord

# Import errors may occur here if a compiled _pairwisealigner.c file or
# compiled _codonaligner.c file (_pairwisealigner.pyd or _pairwisealigner.so,
# or _codonaligner.pyd or _codonaligner.so) is missing or if the user is
# importing from within the Biopython source tree, see PR #2007:
# https://github.com/biopython/biopython/pull/2007


def _extract_bytes(sequence, start, end):
    """Extract sequence[start:end] as bytes, or None to trigger fallback.

    A str must be ASCII, because the original loops encode it as UTF-8,
    which gives more bytes than letters otherwise. Bytes, bytearray, Seq and
    MutableSeq contents are returned as they are, whatever their byte values;
    callers that need ASCII must check for themselves. Returns None for
    other types and for undefined sequence contents.
    """
    if start == end:
        return b""
    try:
        seq = sequence.seq
    except AttributeError:
        seq = sequence
    if isinstance(seq, str):
        sub = seq[start:end]
        if not sub.isascii():
            return None
        return sub.encode("ascii")
    if isinstance(seq, (bytes, bytearray)):
        return seq[start:end]
    if isinstance(seq, (Seq, MutableSeq)):
        try:
            return bytes(seq[start:end])
        except UndefinedSequenceError:
            return None
    return None


def _forward_steps(steps):
    """Return True if no step goes backwards, reading unsigned steps as signed.

    Unsigned coordinates that go backwards give steps that wrap around to
    huge values. The original loops handle those, so the vectorised paths
    leave them to the loops.
    """
    if steps.size == 0:
        return True
    if steps.dtype.kind == "u":
        return bool(steps.max() <= np.iinfo(np.intp).max)
    return bool(steps.min() >= 0)


def _letter_set(seq):
    """Return set(seq) for a Seq or MutableSeq, reading it a chunk at a time.

    The letters are added in the order in which set(seq) adds them, so the
    set iterates in the same order, without the memory of str(seq).
    """
    letters = set()
    for start in range(0, len(seq), 1 << 16):
        letters.update(str(seq[start : start + (1 << 16)]))
    return letters


def _equal_steps(steps, gaps):
    """Return True if each step is 0 or less, or equal to the gap of its column.

    The same as ``((steps == gaps) | (steps <= 0)).all()``, a few rows at a
    time, so that the temporaries stay small however many columns there are.
    """
    rows = max(1, (1 << 16) // max(1, steps.shape[1]))
    for i in range(0, len(steps), rows):
        block = steps[i : i + rows]
        if not ((block == gaps) | (block <= 0)).all():
            return False
    return True


def _complement_data(sequence):
    """Return the letters of a sequence and the table to complement them.

    The letters are a str, or the contents of a Seq or MutableSeq, and the
    table is the one that reverse_complement(sequence) uses. Returns None to
    trigger fallback if reverse_complement(sequence) may fail, or may depend
    on anything but the letters, as for lazily loaded sequences and subclasses.
    """
    if type(sequence) is str:
        return (sequence, _dna_complement_table) if sequence.isascii() else None
    table = _dna_complement_table
    if type(sequence) is SeqRecord:
        features = sequence.features
        if type(features) is not list or features or sequence._per_letter_annotations:
            return None  # these are reversed too, which may fail
        molecule_type = sequence.annotations.get("molecule_type", "")
        if type(molecule_type) is not str or "protein" in molecule_type:
            return None
        if "RNA" in molecule_type:
            table = _rna_complement_table
        sequence = sequence.seq
    if type(sequence) is Seq or type(sequence) is MutableSeq:
        data = sequence._data
        if type(data) in (
            bytes,
            bytearray,
            _PartiallyDefinedSequenceData,
            _UndefinedSequenceData,
        ):
            return data, table
    return None


def _vectorizable(coordinates):
    """Return True if the vectorised paths can handle these coordinates.

    They need a 2D array of 32- or 64-bit integers, all of which fit in an
    intp. Anything else (floats, objects, small or huge integers) takes the
    original loops, which keep their own results and errors.
    """
    if not isinstance(coordinates, np.ndarray) or coordinates.ndim != 2:
        return False
    dtype = coordinates.dtype
    if dtype.kind == "i":
        return dtype.itemsize >= 4
    if dtype.kind == "u":
        return dtype.itemsize >= 4 and (
            coordinates.size == 0 or coordinates.max() <= np.iinfo(np.intp).max
        )
    return False


def _plain_weights(weights):
    """Return weights as a float64 array, or None to trigger fallback.

    Only built-in floats and ints exactly representable as float64 are
    accepted, so the vectorised paths do the same float64 arithmetic as the
    original loops. Anything else (strings, None, numpy scalars, subclasses,
    huge ints) takes the original loop, which keeps its arithmetic and errors.
    """
    for weight in weights:
        if type(weight) is float:
            continue
        if type(weight) is int and abs(weight) <= 2**53:
            continue
        return None
    return np.array(weights, dtype=np.float64)


# Below these sizes the original loops are faster than the vectorised paths,
# so they are used instead (the values come from timing both):
# - the strand check and reading a column, for alignments of at most this
#   many rows;
_SMALL_ROWS = 3
# - Alignment.__array__, for coordinates of at most this many cells;
_SMALL_COORDINATES = 64
# - Alignment.substitutions, for at most this many cells (rows times columns);
_SMALL_SUBSTITUTIONS = 256
# - Alignment.frequencies, indices and inverse_indices, for at most this many
#   cells or letters.
_SMALL_LETTERS = 2000

# Number of alignment columns the vectorised paths handle at a time, so that
# their temporaries stay small next to the output however long the alignment.
_COLUMN_CHUNK = 1 << 12


def _column_chunks(gaps):
    """Yield the columns of an alignment in chunks of _COLUMN_CHUNK.

    Arguments:
     - gaps - the width of each block, as an intp array.

    For each chunk of columns start:end this yields (start, end, first,
    last, widths): blocks first:last overlap the chunk, and widths holds the
    number of columns each of them has in it. The block boundaries depend
    only on gaps, so all rows share them.
    """
    if len(gaps) == 0:
        return
    column_ends = np.cumsum(gaps)
    length = int(column_ends[-1])
    if length <= _COLUMN_CHUNK:  # the usual case, in one chunk
        if length > 0:
            yield 0, length, 0, len(gaps), gaps
        return
    column_starts = column_ends - gaps
    for start in range(0, length, _COLUMN_CHUNK):
        end = min(start + _COLUMN_CHUNK, length)
        first = int(np.searchsorted(column_ends, start, side="right"))
        last = int(np.searchsorted(column_starts, end, side="left"))
        widths = np.minimum(column_ends[first:last], end) - np.maximum(
            column_starts[first:last], start
        )
        yield start, end, first, last, widths


def _row_chunks(steps, gaps):
    """Yield the columns of one alignment row in chunks of _COLUMN_CHUNK.

    Arguments:
     - steps - the non-negative steps of the row; each is 0 or equal to the
               width of its block.
     - gaps  - the width of each block, as an intp array.

    For each chunk of columns start:end this yields (start, end, mask,
    offset, count): mask marks the columns of the chunk that hold a letter,
    offset is the index of the first of those letters counted from the start
    of the row, and count is the number of letters in the chunk.
    """
    offset = 0
    for start, end, first, last, widths in _column_chunks(gaps):
        mask = np.repeat(steps[first:last] > 0, widths)
        count = int(np.count_nonzero(mask))
        yield start, end, mask, offset, count
        offset += count


def _block_groups(gaps):
    """Split the blocks of an alignment into groups of columns to copy.

    Arguments:
     - gaps - the width of each block, as an intp array.

    Yields (first, last, begin, end): blocks first:last fill columns
    begin:end. A block wider than _COLUMN_CHUNK is a group of its own, so
    that a row can copy it as one slice. Narrower blocks are grouped by the
    chunk of _COLUMN_CHUNK columns they start in, so these groups span fewer
    than 2 * _COLUMN_CHUNK columns.
    """
    if len(gaps) == 0:
        return
    ends = np.cumsum(gaps)
    starts = ends - gaps
    wide = gaps > _COLUMN_CHUNK
    chunk = starts // _COLUMN_CHUNK
    new = np.ones(len(gaps), dtype=bool)
    new[1:] = (chunk[1:] != chunk[:-1]) | wide[1:] | wide[:-1]
    firsts = np.flatnonzero(new).tolist()
    lasts = firsts[1:] + [len(gaps)]
    for first, last in zip(firsts, lasts):
        yield first, last, int(starts[first]), int(ends[last - 1])


class _SegmentReader:
    """Read letters from parts of a sequence as if they were joined up.

    Arguments:
     - sequence - the sequence.
     - starts   - the start of each part in the sequence, as an intp array.
     - ends     - the end of each part in the sequence, as an intp array.

    read(offset, count) returns count letters as bytes, starting offset
    letters into the joined parts, or None if they cannot be read (see
    _extract_bytes).
    """

    def __init__(self, sequence, starts, ends):
        self.sequence = sequence
        keep = ends > starts
        self.starts = starts[keep]
        # the offset of the end of each part in the joined letters
        self.offsets = np.cumsum(ends[keep] - self.starts)

    def read(self, offset, count):
        if count == 0:
            return b""
        offsets = self.offsets
        first = int(np.searchsorted(offsets, offset, side="right"))
        last = int(np.searchsorted(offsets, offset + count - 1, side="right"))
        if last >= len(offsets):
            return None
        starts = self.starts[first : last + 1].tolist()
        ends = offsets[first : last + 1].tolist()
        # the offset of the start of each part in the joined letters
        begins = [int(offsets[first - 1]) if first else 0, *ends[:-1]]
        pieces = []
        for start, begin, end in zip(starts, begins, ends):
            skip = max(offset - begin, 0)
            size = min(count, end - begin - skip)
            piece = _extract_bytes(self.sequence, start + skip, start + skip + size)
            if piece is None or len(piece) != size:
                return None
            pieces.append(piece)
            offset += size
            count -= size
        if len(pieces) == 1:
            return pieces[0]
        return b"".join(pieces)


class MultipleSeqAlignment:
    """Represents a classical multiple sequence alignment (MSA).

    By this we mean a collection of sequences (usually shown as rows) which
    are all the same length (usually with gap characters for insertions or
    padding). The data can then be regarded as a matrix of letters, with well
    defined columns.

    You would typically create an MSA by loading an alignment file with the
    AlignIO module:

    >>> from Bio import AlignIO
    >>> align = AlignIO.read("Clustalw/opuntia.aln", "clustal")
    >>> print(align)
    Alignment with 7 rows and 156 columns
    TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273285|gb|AF191659.1|AF191
    TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273284|gb|AF191658.1|AF191
    TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273287|gb|AF191661.1|AF191
    TATACATAAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273286|gb|AF191660.1|AF191
    TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273290|gb|AF191664.1|AF191
    TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273289|gb|AF191663.1|AF191
    TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273291|gb|AF191665.1|AF191

    In some respects you can treat these objects as lists of SeqRecord objects,
    each representing a row of the alignment. Iterating over an alignment gives
    the SeqRecord object for each row:

    >>> len(align)
    7
    >>> for record in align:
    ...     print("%s %i" % (record.id, len(record)))
    ...
    gi|6273285|gb|AF191659.1|AF191 156
    gi|6273284|gb|AF191658.1|AF191 156
    gi|6273287|gb|AF191661.1|AF191 156
    gi|6273286|gb|AF191660.1|AF191 156
    gi|6273290|gb|AF191664.1|AF191 156
    gi|6273289|gb|AF191663.1|AF191 156
    gi|6273291|gb|AF191665.1|AF191 156

    You can also access individual rows as SeqRecord objects via their index:

    >>> print(align[0].id)
    gi|6273285|gb|AF191659.1|AF191
    >>> print(align[-1].id)
    gi|6273291|gb|AF191665.1|AF191

    And extract columns as strings:

    >>> print(align[:, 1])
    AAAAAAA

    Or, take just the first ten columns as a sub-alignment:

    >>> print(align[:, :10])
    Alignment with 7 rows and 10 columns
    TATACATTAA gi|6273285|gb|AF191659.1|AF191
    TATACATTAA gi|6273284|gb|AF191658.1|AF191
    TATACATTAA gi|6273287|gb|AF191661.1|AF191
    TATACATAAA gi|6273286|gb|AF191660.1|AF191
    TATACATTAA gi|6273290|gb|AF191664.1|AF191
    TATACATTAA gi|6273289|gb|AF191663.1|AF191
    TATACATTAA gi|6273291|gb|AF191665.1|AF191

    Combining this alignment slicing with alignment addition allows you to
    remove a section of the alignment. For example, taking just the first
    and last ten columns:

    >>> print(align[:, :10] + align[:, -10:])
    Alignment with 7 rows and 20 columns
    TATACATTAAGTGTACCAGA gi|6273285|gb|AF191659.1|AF191
    TATACATTAAGTGTACCAGA gi|6273284|gb|AF191658.1|AF191
    TATACATTAAGTGTACCAGA gi|6273287|gb|AF191661.1|AF191
    TATACATAAAGTGTACCAGA gi|6273286|gb|AF191660.1|AF191
    TATACATTAAGTGTACCAGA gi|6273290|gb|AF191664.1|AF191
    TATACATTAAGTATACCAGA gi|6273289|gb|AF191663.1|AF191
    TATACATTAAGTGTACCAGA gi|6273291|gb|AF191665.1|AF191

    Note - This object does NOT attempt to model the kind of alignments used
    in next generation sequencing with multiple sequencing reads which are
    much shorter than the alignment, and where there is usually a consensus or
    reference sequence with special status.
    """

    def __init__(
        self, records, alphabet=None, annotations=None, column_annotations=None
    ):
        """Initialize a new MultipleSeqAlignment object.

        Arguments:
         - records - A list (or iterator) of SeqRecord objects, whose
                     sequences are all the same length.  This may be an empty
                     list.
         - alphabet - For backward compatibility only; its value should always
                      be None.
         - annotations - Information about the whole alignment (dictionary).
         - column_annotations - Per column annotation (restricted dictionary).
                      This holds Python sequences (lists, strings, tuples)
                      whose length matches the number of columns. A typical
                      use would be a secondary structure consensus string.

        You would normally load a MSA from a file using Bio.AlignIO, but you
        can do this from a list of SeqRecord objects too:

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> from Bio.Align import MultipleSeqAlignment
        >>> a = SeqRecord(Seq("AAAACGT"), id="Alpha")
        >>> b = SeqRecord(Seq("AAA-CGT"), id="Beta")
        >>> c = SeqRecord(Seq("AAAAGGT"), id="Gamma")
        >>> align = MultipleSeqAlignment([a, b, c],
        ...                              annotations={"tool": "demo"},
        ...                              column_annotations={"stats": "CCCXCCC"})
        >>> print(align)
        Alignment with 3 rows and 7 columns
        AAAACGT Alpha
        AAA-CGT Beta
        AAAAGGT Gamma
        >>> align.annotations
        {'tool': 'demo'}
        >>> align.column_annotations
        {'stats': 'CCCXCCC'}
        """
        if alphabet is not None:
            raise ValueError("The alphabet argument is no longer supported")

        self._records = []
        if records:
            self.extend(records)

        # Annotations about the whole alignment
        if annotations is None:
            annotations = {}
        elif not isinstance(annotations, dict):
            raise TypeError("annotations argument should be a dict")
        self.annotations = annotations

        # Annotations about each column of the alignment
        if column_annotations is None:
            column_annotations = {}
        # Handle this via the property set function which will validate it
        self.column_annotations = column_annotations

    def _set_per_column_annotations(self, value):
        if not isinstance(value, dict):
            raise TypeError(
                "The per-column-annotations should be a (restricted) dictionary."
            )
        # Turn this into a restricted-dictionary (and check the entries)
        if len(self):
            # Use the standard method to get the length
            expected_length = self.get_alignment_length()
            self._per_col_annotations = _RestrictedDict(length=expected_length)
            self._per_col_annotations.update(value)
        else:
            # Bit of a problem case... number of columns is undefined
            self._per_col_annotations = None
            if value:
                raise ValueError(
                    "Can't set per-column-annotations without an alignment"
                )

    def _get_per_column_annotations(self):
        if self._per_col_annotations is None:
            # This happens if empty at initialisation
            if len(self):
                # Use the standard method to get the length
                expected_length = self.get_alignment_length()
            else:
                # Should this raise an exception? Compare SeqRecord behaviour...
                expected_length = 0
            self._per_col_annotations = _RestrictedDict(length=expected_length)
        return self._per_col_annotations

    column_annotations = property(
        fget=_get_per_column_annotations,
        fset=_set_per_column_annotations,
        doc="""Dictionary of per-letter-annotation for the sequence.""",
    )

    def _str_line(self, record, length=50):
        """Return a truncated string representation of a SeqRecord (PRIVATE).

        This is a PRIVATE function used by the __str__ method.
        """
        if record.seq.__class__.__name__ == "CodonSeq":
            if len(record.seq) <= length:
                return f"{record.seq} {record.id}"
            else:
                return f"{record.seq[:length - 3]}...{record.seq[-3:]} {record.id}"
        else:
            if len(record.seq) <= length:
                return f"{record.seq} {record.id}"
            else:
                return f"{record.seq[:length - 6]}...{record.seq[-3:]} {record.id}"

    def __str__(self):
        """Return a multi-line string summary of the alignment.

        This output is intended to be readable, but large alignments are
        shown truncated.  A maximum of 20 rows (sequences) and 50 columns
        are shown, with the record identifiers.  This should fit nicely on a
        single screen. e.g.

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> from Bio.Align import MultipleSeqAlignment
        >>> a = SeqRecord(Seq("ACTGCTAGCTAG"), id="Alpha")
        >>> b = SeqRecord(Seq("ACT-CTAGCTAG"), id="Beta")
        >>> c = SeqRecord(Seq("ACTGCTAGATAG"), id="Gamma")
        >>> align = MultipleSeqAlignment([a, b, c])
        >>> print(align)
        Alignment with 3 rows and 12 columns
        ACTGCTAGCTAG Alpha
        ACT-CTAGCTAG Beta
        ACTGCTAGATAG Gamma

        See also the alignment's format method.
        """
        rows = len(self._records)
        lines = [
            "Alignment with %i rows and %i columns"
            % (rows, self.get_alignment_length())
        ]
        if rows <= 20:
            lines.extend(self._str_line(rec) for rec in self._records)
        else:
            lines.extend(self._str_line(rec) for rec in self._records[:18])
            lines.append("...")
            lines.append(self._str_line(self._records[-1]))
        return "\n".join(lines)

    def __repr__(self):
        """Return a representation of the object for debugging.

        The representation cannot be used with eval() to recreate the object,
        which is usually possible with simple python objects.  For example:

        <Bio.Align.MultipleSeqAlignment instance (2 records of length 14)
        at a3c184c>

        The hex string is the memory address of the object, see help(id).
        This provides a simple way to visually distinguish alignments of
        the same size.
        """
        # A doctest for __repr__ would be nice, but __class__ comes out differently
        # if run via the __main__ trick.
        return "<%s instance (%i records of length %i) at %x>" % (
            self.__class__,
            len(self._records),
            self.get_alignment_length(),
            id(self),
        )
        # This version is useful for doing eval(repr(alignment)),
        # but it can be VERY long:
        # return "%s(%r)" \
        #       % (self.__class__, self._records)

    def __format__(self, format_spec):
        """Return the alignment as a string in the specified file format.

        The format should be a lower case string supported as an output
        format by Bio.AlignIO (such as "fasta", "clustal", "phylip",
        "stockholm", etc), which is used to turn the alignment into a
        string.

        e.g.

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> from Bio.Align import MultipleSeqAlignment
        >>> a = SeqRecord(Seq("ACTGCTAGCTAG"), id="Alpha", description="")
        >>> b = SeqRecord(Seq("ACT-CTAGCTAG"), id="Beta", description="")
        >>> c = SeqRecord(Seq("ACTGCTAGATAG"), id="Gamma", description="")
        >>> align = MultipleSeqAlignment([a, b, c])
        >>> print(format(align, "fasta"))
        >Alpha
        ACTGCTAGCTAG
        >Beta
        ACT-CTAGCTAG
        >Gamma
        ACTGCTAGATAG
        <BLANKLINE>
        >>> print(format(align, "phylip"))
         3 12
        Alpha      ACTGCTAGCT AG
        Beta       ACT-CTAGCT AG
        Gamma      ACTGCTAGAT AG
        <BLANKLINE>
        """
        if format_spec:
            from io import StringIO

            from Bio import AlignIO

            handle = StringIO()
            AlignIO.write([self], handle, format_spec)
            return handle.getvalue()
        else:
            # Follow python convention and default to using __str__
            return str(self)

    def __iter__(self):
        """Iterate over alignment rows as SeqRecord objects.

        e.g.

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> from Bio.Align import MultipleSeqAlignment
        >>> a = SeqRecord(Seq("ACTGCTAGCTAG"), id="Alpha")
        >>> b = SeqRecord(Seq("ACT-CTAGCTAG"), id="Beta")
        >>> c = SeqRecord(Seq("ACTGCTAGATAG"), id="Gamma")
        >>> align = MultipleSeqAlignment([a, b, c])
        >>> for record in align:
        ...    print(record.id)
        ...    print(record.seq)
        ...
        Alpha
        ACTGCTAGCTAG
        Beta
        ACT-CTAGCTAG
        Gamma
        ACTGCTAGATAG
        """
        return iter(self._records)

    def __len__(self):
        """Return the number of sequences in the alignment.

        Use len(alignment) to get the number of sequences (i.e. the number of
        rows), and alignment.get_alignment_length() to get the length of the
        longest sequence (i.e. the number of columns).

        This is easy to remember if you think of the alignment as being like a
        list of SeqRecord objects.
        """
        return len(self._records)

    def get_alignment_length(self):
        """Return the maximum length of the alignment.

        All objects in the alignment should (hopefully) have the same
        length. This function will go through and find this length
        by finding the maximum length of sequences in the alignment.

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> from Bio.Align import MultipleSeqAlignment
        >>> a = SeqRecord(Seq("ACTGCTAGCTAG"), id="Alpha")
        >>> b = SeqRecord(Seq("ACT-CTAGCTAG"), id="Beta")
        >>> c = SeqRecord(Seq("ACTGCTAGATAG"), id="Gamma")
        >>> align = MultipleSeqAlignment([a, b, c])
        >>> align.get_alignment_length()
        12

        If you want to know the number of sequences in the alignment,
        use len(align) instead:

        >>> len(align)
        3

        """
        max_length = 0

        for record in self._records:
            max_length = max(max_length, len(record.seq))

        return max_length

    def extend(self, records):
        """Add more SeqRecord objects to the alignment as rows.

        They must all have the same length as the original alignment. For
        example,

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> from Bio.Align import MultipleSeqAlignment
        >>> a = SeqRecord(Seq("AAAACGT"), id="Alpha")
        >>> b = SeqRecord(Seq("AAA-CGT"), id="Beta")
        >>> c = SeqRecord(Seq("AAAAGGT"), id="Gamma")
        >>> d = SeqRecord(Seq("AAAACGT"), id="Delta")
        >>> e = SeqRecord(Seq("AAA-GGT"), id="Epsilon")

        First we create a small alignment (three rows):

        >>> align = MultipleSeqAlignment([a, b, c])
        >>> print(align)
        Alignment with 3 rows and 7 columns
        AAAACGT Alpha
        AAA-CGT Beta
        AAAAGGT Gamma

        Now we can extend this alignment with another two rows:

        >>> align.extend([d, e])
        >>> print(align)
        Alignment with 5 rows and 7 columns
        AAAACGT Alpha
        AAA-CGT Beta
        AAAAGGT Gamma
        AAAACGT Delta
        AAA-GGT Epsilon

        Because the alignment object allows iteration over the rows as
        SeqRecords, you can use the extend method with a second alignment
        (provided its sequences have the same length as the original alignment).
        """
        if len(self):
            # Use the standard method to get the length
            expected_length = self.get_alignment_length()
        else:
            # Take the first record's length
            records = iter(records)  # records arg could be list or iterator
            try:
                rec = next(records)
            except StopIteration:
                # Special case, no records
                return
            expected_length = len(rec)
            self._append(rec, expected_length)
            # Can now setup the per-column-annotations as well, set to None
            # while missing the length:
            self.column_annotations = {}
            # Now continue to the rest of the records as usual

        for rec in records:
            self._append(rec, expected_length)

    def append(self, record):
        """Add one more SeqRecord object to the alignment as a new row.

        This must have the same length as the original alignment (unless this is
        the first record).

        >>> from Bio import AlignIO
        >>> align = AlignIO.read("Clustalw/opuntia.aln", "clustal")
        >>> print(align)
        Alignment with 7 rows and 156 columns
        TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273285|gb|AF191659.1|AF191
        TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273284|gb|AF191658.1|AF191
        TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273287|gb|AF191661.1|AF191
        TATACATAAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273286|gb|AF191660.1|AF191
        TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273290|gb|AF191664.1|AF191
        TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273289|gb|AF191663.1|AF191
        TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273291|gb|AF191665.1|AF191
        >>> len(align)
        7

        We'll now construct a dummy record to append as an example:

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> dummy = SeqRecord(Seq("N"*156), id="dummy")

        Now append this to the alignment,

        >>> align.append(dummy)
        >>> print(align)
        Alignment with 8 rows and 156 columns
        TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273285|gb|AF191659.1|AF191
        TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273284|gb|AF191658.1|AF191
        TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273287|gb|AF191661.1|AF191
        TATACATAAAAGAAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273286|gb|AF191660.1|AF191
        TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273290|gb|AF191664.1|AF191
        TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273289|gb|AF191663.1|AF191
        TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCGAAAG...AGA gi|6273291|gb|AF191665.1|AF191
        NNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNN...NNN dummy
        >>> len(align)
        8

        """
        if self._records:
            self._append(record, self.get_alignment_length())
        else:
            self._append(record)

    def _append(self, record, expected_length=None):
        """Validate and append a record (PRIVATE)."""
        if not isinstance(record, SeqRecord):
            raise TypeError("New sequence is not a SeqRecord object")

        # Currently the get_alignment_length() call is expensive, so we need
        # to avoid calling it repeatedly for __init__ and extend, hence this
        # private _append method
        if expected_length is not None and len(record) != expected_length:
            # TODO - Use the following more helpful error, but update unit tests
            # raise ValueError("New sequence is not of length %i"
            #                  % self.get_alignment_length())
            raise ValueError("Sequences must all be the same length")

        self._records.append(record)

    def __add__(self, other):
        """Combine two alignments with the same number of rows by adding them.

        If you have two multiple sequence alignments (MSAs), there are two ways to think
        about adding them - by row or by column. Using the extend method adds by row.
        Using the addition operator adds by column. For example,

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> from Bio.Align import MultipleSeqAlignment
        >>> a1 = SeqRecord(Seq("AAAAC"), id="Alpha")
        >>> b1 = SeqRecord(Seq("AAA-C"), id="Beta")
        >>> c1 = SeqRecord(Seq("AAAAG"), id="Gamma")
        >>> a2 = SeqRecord(Seq("GT"), id="Alpha")
        >>> b2 = SeqRecord(Seq("GT"), id="Beta")
        >>> c2 = SeqRecord(Seq("GT"), id="Gamma")
        >>> left = MultipleSeqAlignment([a1, b1, c1],
        ...                             annotations={"tool": "demo", "name": "start"},
        ...                             column_annotations={"stats": "CCCXC"})
        >>> right = MultipleSeqAlignment([a2, b2, c2],
        ...                             annotations={"tool": "demo", "name": "end"},
        ...                             column_annotations={"stats": "CC"})

        Now, let's look at these two alignments:

        >>> print(left)
        Alignment with 3 rows and 5 columns
        AAAAC Alpha
        AAA-C Beta
        AAAAG Gamma
        >>> print(right)
        Alignment with 3 rows and 2 columns
        GT Alpha
        GT Beta
        GT Gamma

        And add them:

        >>> combined = left + right
        >>> print(combined)
        Alignment with 3 rows and 7 columns
        AAAACGT Alpha
        AAA-CGT Beta
        AAAAGGT Gamma

        For this to work, both alignments must have the same number of records (here
        they both have 3 rows):

        >>> len(left)
        3
        >>> len(right)
        3
        >>> len(combined)
        3

        The individual rows are SeqRecord objects, and these can be added together. Refer
        to the SeqRecord documentation for details of how the annotation is handled. This
        example is a special case in that both original alignments shared the same names,
        meaning when the rows are added they also get the same name.

        Any common annotations are preserved, but differing annotation is lost. This is
        the same behaviour used in the SeqRecord annotations and is designed to prevent
        accidental propagation of inappropriate values:

        >>> combined.annotations
        {'tool': 'demo'}

        Similarly any common per-column-annotations are combined:

        >>> combined.column_annotations
        {'stats': 'CCCXCCC'}

        """
        if not isinstance(other, MultipleSeqAlignment):
            raise NotImplementedError
        if len(self) != len(other):
            raise ValueError(
                "When adding two alignments they must have the same length"
                " (i.e. same number of rows)"
            )
        merged = (left + right for left, right in zip(self, other))
        # Take any common annotation:
        annotations = {}
        for k, v in self.annotations.items():
            if k in other.annotations and other.annotations[k] == v:
                annotations[k] = v
        column_annotations = {}
        for k, v in self.column_annotations.items():
            if k in other.column_annotations:
                column_annotations[k] = v + other.column_annotations[k]
        return MultipleSeqAlignment(
            merged, annotations=annotations, column_annotations=column_annotations
        )

    def __getitem__(self, index):
        """Access part of the alignment.

        Depending on the indices, you can get a SeqRecord object
        (representing a single row), a Seq object (for a single column),
        a string (for a single character) or another alignment
        (representing some part or all of the alignment).

        align[r,c] gives a single character as a string
        align[r] gives a row as a SeqRecord
        align[r,:] gives a row as a SeqRecord
        align[:,c] gives a column as a Seq

        align[:] and align[:,:] give a copy of the alignment

        Anything else gives a sub alignment, e.g.
        align[0:2] or align[0:2,:] uses only row 0 and 1
        align[:,1:3] uses only columns 1 and 2
        align[0:2,1:3] uses only rows 0 & 1 and only cols 1 & 2

        We'll use the following example alignment here for illustration:

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> from Bio.Align import MultipleSeqAlignment
        >>> a = SeqRecord(Seq("AAAACGT"), id="Alpha")
        >>> b = SeqRecord(Seq("AAA-CGT"), id="Beta")
        >>> c = SeqRecord(Seq("AAAAGGT"), id="Gamma")
        >>> d = SeqRecord(Seq("AAAACGT"), id="Delta")
        >>> e = SeqRecord(Seq("AAA-GGT"), id="Epsilon")
        >>> align = MultipleSeqAlignment([a, b, c, d, e])

        You can access a row of the alignment as a SeqRecord using an integer
        index (think of the alignment as a list of SeqRecord objects here):

        >>> first_record = align[0]
        >>> print("%s %s" % (first_record.id, first_record.seq))
        Alpha AAAACGT
        >>> last_record = align[-1]
        >>> print("%s %s" % (last_record.id, last_record.seq))
        Epsilon AAA-GGT

        You can also access use python's slice notation to create a sub-alignment
        containing only some of the SeqRecord objects:

        >>> sub_alignment = align[2:5]
        >>> print(sub_alignment)
        Alignment with 3 rows and 7 columns
        AAAAGGT Gamma
        AAAACGT Delta
        AAA-GGT Epsilon

        This includes support for a step, i.e. align[start:end:step], which
        can be used to select every second sequence:

        >>> sub_alignment = align[::2]
        >>> print(sub_alignment)
        Alignment with 3 rows and 7 columns
        AAAACGT Alpha
        AAAAGGT Gamma
        AAA-GGT Epsilon

        Or to get a copy of the alignment with the rows in reverse order:

        >>> rev_alignment = align[::-1]
        >>> print(rev_alignment)
        Alignment with 5 rows and 7 columns
        AAA-GGT Epsilon
        AAAACGT Delta
        AAAAGGT Gamma
        AAA-CGT Beta
        AAAACGT Alpha

        You can also use two indices to specify both rows and columns. Using simple
        integers gives you the entry as a single character string. e.g.

        >>> align[3, 4]
        'C'

        This is equivalent to:

        >>> align[3][4]
        'C'

        or:

        >>> align[3].seq[4]
        'C'

        To get a single column (as a string) use this syntax:

        >>> align[:, 4]
        'CCGCG'

        Or, to get part of a column,

        >>> align[1:3, 4]
        'CG'

        However, in general you get a sub-alignment,

        >>> print(align[1:5, 3:6])
        Alignment with 4 rows and 3 columns
        -CG Beta
        AGG Gamma
        ACG Delta
        -GG Epsilon

        This should all seem familiar to anyone who has used the NumPy
        array or matrix objects.
        """
        if isinstance(index, int):
            # e.g. result = align[x]
            # Return a SeqRecord
            return self._records[index]
        elif isinstance(index, slice):
            # e.g. sub_align = align[i:j:k]
            new = MultipleSeqAlignment(self._records[index])
            if self.column_annotations and len(new) == len(self):
                # All rows kept (although could have been reversed)
                # Preserve the column annotations too,
                for k, v in self.column_annotations.items():
                    new.column_annotations[k] = v
            return new
        elif len(index) != 2:
            raise TypeError("Invalid index type.")

        # Handle double indexing
        row_index, col_index = index
        if isinstance(row_index, int):
            # e.g. row_or_part_row = align[6, 1:4], gives a SeqRecord
            return self._records[row_index][col_index]
        elif isinstance(col_index, int):
            # e.g. col_or_part_col = align[1:5, 6], gives a string
            return "".join(rec[col_index] for rec in self._records[row_index])
        else:
            # e.g. sub_align = align[1:4, 5:7], gives another alignment
            new = MultipleSeqAlignment(
                rec[col_index] for rec in self._records[row_index]
            )
            if self.column_annotations and len(new) == len(self):
                # All rows kept (although could have been reversed)
                # Preserve the column annotations too,
                for k, v in self.column_annotations.items():
                    new.column_annotations[k] = v[col_index]
            return new

    def __delitem__(self, index):
        """Delete SeqRecord by index or multiple SeqRecords by slice."""
        if not isinstance(index, int) and not isinstance(index, slice):
            raise TypeError("Invalid index type.")

        del self._records[index]

    def sort(self, key=None, reverse=False):
        """Sort the rows (SeqRecord objects) of the alignment in place.

        This sorts the rows alphabetically using the SeqRecord object id by
        default. The sorting can be controlled by supplying a key function
        which must map each SeqRecord to a sort value.

        This is useful if you want to add two alignments which use the same
        record identifiers, but in a different order. For example,

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> from Bio.Align import MultipleSeqAlignment
        >>> align1 = MultipleSeqAlignment([
        ...              SeqRecord(Seq("ACGT"), id="Human"),
        ...              SeqRecord(Seq("ACGG"), id="Mouse"),
        ...              SeqRecord(Seq("ACGC"), id="Chicken"),
        ...          ])
        >>> align2 = MultipleSeqAlignment([
        ...              SeqRecord(Seq("CGGT"), id="Mouse"),
        ...              SeqRecord(Seq("CGTT"), id="Human"),
        ...              SeqRecord(Seq("CGCT"), id="Chicken"),
        ...          ])

        If you simple try and add these without sorting, you get this:

        >>> print(align1 + align2)
        Alignment with 3 rows and 8 columns
        ACGTCGGT <unknown id>
        ACGGCGTT <unknown id>
        ACGCCGCT Chicken

        Consult the SeqRecord documentation which explains why you get a
        default value when annotation like the identifier doesn't match up.
        However, if we sort the alignments first, then add them we get the
        desired result:

        >>> align1.sort()
        >>> align2.sort()
        >>> print(align1 + align2)
        Alignment with 3 rows and 8 columns
        ACGCCGCT Chicken
        ACGTCGTT Human
        ACGGCGGT Mouse

        As an example using a different sort order, you could sort on the
        GC content of each sequence.

        >>> from Bio.SeqUtils import gc_fraction
        >>> print(align1)
        Alignment with 3 rows and 4 columns
        ACGC Chicken
        ACGT Human
        ACGG Mouse
        >>> align1.sort(key = lambda record: gc_fraction(record.seq))
        >>> print(align1)
        Alignment with 3 rows and 4 columns
        ACGT Human
        ACGC Chicken
        ACGG Mouse

        There is also a reverse argument, so if you wanted to sort by ID
        but backwards:

        >>> align1.sort(reverse=True)
        >>> print(align1)
        Alignment with 3 rows and 4 columns
        ACGG Mouse
        ACGT Human
        ACGC Chicken

        """
        if key is None:
            self._records.sort(key=lambda r: r.id, reverse=reverse)
        else:
            self._records.sort(key=key, reverse=reverse)

    @property
    def substitutions(self):
        """Return an Array with the number of substitutions of letters in the alignment.

        As an example, consider a multiple sequence alignment of three DNA sequences:

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> from Bio.Align import MultipleSeqAlignment
        >>> seq1 = SeqRecord(Seq("ACGT"), id="seq1")
        >>> seq2 = SeqRecord(Seq("A--A"), id="seq2")
        >>> seq3 = SeqRecord(Seq("ACGT"), id="seq3")
        >>> seq4 = SeqRecord(Seq("TTTC"), id="seq4")
        >>> alignment = MultipleSeqAlignment([seq1, seq2, seq3, seq4])
        >>> print(alignment)
        Alignment with 4 rows and 4 columns
        ACGT seq1
        A--A seq2
        ACGT seq3
        TTTC seq4

        >>> m = alignment.substitutions
        >>> print(m)
            A   C   G   T
        A 3.0 0.5 0.0 2.5
        C 0.5 1.0 0.0 2.0
        G 0.0 0.0 1.0 1.0
        T 2.5 2.0 1.0 1.0
        <BLANKLINE>

        Note that the matrix is symmetric, with counts divided equally on both
        sides of the diagonal. For example, the total number of substitutions
        between A and T in the alignment is 3.5 + 3.5 = 7.

        Any weights associated with the sequences are taken into account when
        calculating the substitution matrix.  For example, given the following
        multiple sequence alignment::

            GTATC  0.5
            AT--C  0.8
            CTGTC  1.0

        For the first column we have::

            ('A', 'G') : 0.5 * 0.8 = 0.4
            ('C', 'G') : 0.5 * 1.0 = 0.5
            ('A', 'C') : 0.8 * 1.0 = 0.8

        """
        n = len(self)
        length = self.get_alignment_length()
        weights = _plain_weights(
            [record.annotations.get("weight", 1.0) for record in self]
        )
        if weights is not None and n > 0:  # an empty alignment takes the loop
            sequences = [record.seq for record in self]
            m = self._fast_substitutions(sequences, length, weights)
            if m is not None:
                return m
        letters = set.union(*(set(record.seq) for record in self))
        try:
            letters.remove("-")
        except KeyError:
            pass
        letters = "".join(sorted(letters))
        m = substitution_matrices.Array(letters, dims=2)
        for rec_num1, alignment1 in enumerate(self):
            seq1 = alignment1.seq
            weight1 = alignment1.annotations.get("weight", 1.0)
            for rec_num2, alignment2 in enumerate(self):
                if rec_num1 == rec_num2:
                    break
                seq2 = alignment2.seq
                weight2 = alignment2.annotations.get("weight", 1.0)
                for residue1, residue2 in zip(seq1, seq2):
                    if residue1 == "-":
                        continue
                    if residue2 == "-":
                        continue
                    m[residue1, residue2] += weight1 * weight2

        m += m.transpose()
        m /= 2.0

        return m

    @staticmethod
    def _fast_substitutions(sequences, length, weights):
        """Return the substitutions as an Array, or None to fall back to the loop.

        Arguments:
         - sequences - the sequence of each record.
         - length    - the length of the alignment.
         - weights   - the weight of each record, as a float64 array.

        Returns None unless each sequence can be read as ASCII bytes (see
        _extract_bytes) for the full length. The sequences are read a chunk
        of columns at a time and their letters mapped to small codes, so the
        temporaries stay at the chunk size; the weighted sums also keep the
        codes of one record, one byte per letter.
        """
        n = len(sequences)
        present = np.zeros(256, dtype=bool)
        for sequence in sequences:
            for begin in range(0, length, _COLUMN_CHUNK):
                end = min(begin + _COLUMN_CHUNK, length)
                raw = _extract_bytes(sequence, begin, end)
                if raw is None or len(raw) != end - begin or not raw.isascii():
                    return None
                present[np.frombuffer(raw, dtype=np.uint8)] = True
        present[45] = False  # "-"
        unique_bytes = np.flatnonzero(present)
        letters = "".join(chr(b) for b in unique_bytes.tolist())
        m = substitution_matrices.Array(letters, dims=2)
        k = len(unique_bytes)
        if k == 0 or n < 2 or length == 0:
            return m
        lut = np.full(256, -1, dtype=np.int8)  # -1 for "-"
        lut[unique_bytes] = np.arange(k)  # k <= 128, as the letters are ASCII

        def read_codes(sequence, begin, end):
            raw = _extract_bytes(sequence, begin, end)
            return lut[np.frombuffer(raw, dtype=np.uint8)]

        if (weights == 1.0).all():
            # Integer pair counts, exact: C[a, b] summed over columns counts
            # the ordered pairs of rows with letters a and b, including each
            # row paired with itself on the diagonal.
            pairs = np.zeros((k, k), dtype=np.int64)
            diagonal = np.zeros(k, dtype=np.int64)
            one_hot = np.zeros((k, min(length, _COLUMN_CHUNK)), dtype=np.int64)
            for begin in range(0, length, _COLUMN_CHUNK):
                end = min(begin + _COLUMN_CHUNK, length)
                block = one_hot[:, : end - begin]
                block[...] = 0
                for sequence in sequences:
                    codes = read_codes(sequence, begin, end)
                    columns = np.flatnonzero(codes >= 0)
                    block[codes[columns], columns] += 1
                pairs += block @ block.T
                diagonal += block.sum(axis=1)
            pairs[np.diag_indices(k)] -= diagonal
            m[:, :] = pairs / 2.0
            return m
        # Weighted: add w1 * w2 in the same order as the original loop
        # (record, earlier record, column), so the sums are bit-identical.
        # For each record, the earlier records are read again one at a time,
        # a chunk of columns at a time, so only the codes of the current
        # record are kept in full. The products are added a quarter chunk at
        # a time, to keep the index arrays small.
        counts = np.zeros(k * k)
        part = max(1, _COLUMN_CHUNK // 4)
        weights = weights.tolist()  # Python floats, whose products never warn
        codes1 = np.empty(length, dtype=np.int8)
        # Python float sums never warn either, as for inf - inf.
        with np.errstate(over="ignore", invalid="ignore"):
            for i in range(1, n):
                for begin in range(0, length, _COLUMN_CHUNK):
                    end = min(begin + _COLUMN_CHUNK, length)
                    codes1[begin:end] = read_codes(sequences[i], begin, end)
                weight1 = weights[i]
                for weight2, sequence in zip(weights[:i], sequences):
                    product = weight1 * weight2
                    for begin in range(0, length, _COLUMN_CHUNK):
                        end = min(begin + _COLUMN_CHUNK, length)
                        codes2 = read_codes(sequence, begin, end)
                        for start in range(begin, end, part):
                            stop = min(start + part, end)
                            row1 = codes1[start:stop]
                            row2 = codes2[start - begin : stop - begin]
                            valid = (row1 >= 0) & (row2 >= 0)
                            cells = row1[valid].astype(np.intp)
                            cells *= k
                            cells += row2[valid]
                            np.add.at(counts, cells, product)
        counts = counts.reshape(k, k)
        m[:, :] = counts
        m += m.transpose()
        m /= 2.0
        return m

    @property
    def alignment(self):
        """Return an Alignment object based on the MultipleSeqAlignment object.

        This makes a copy of each SeqRecord with a gap-less sequence. Any
        future changes to the original records in the MultipleSeqAlignment will
        not affect the new records in the Alignment.
        """
        records = [copy.copy(record) for record in self._records]
        if records:
            lines = [bytes(record.seq) for record in records]
            seqdata, coordinates = Alignment.parse_printed_alignment(lines)
            for record, seqrow in zip(records, seqdata):
                if record.letter_annotations:
                    indices = [i for i, c in enumerate(record.seq) if c != "-"]
                    letter_annotations = dict(record.letter_annotations)
                    record.letter_annotations.clear()
                    record.seq = Seq(seqrow)
                    for key, value in letter_annotations.items():
                        if isinstance(value, str):
                            value = "".join([value[i] for i in indices])
                        else:  # list, tuple
                            cls = type(value)
                            value = cls(value[i] for i in indices)
                        letter_annotations[key] = value
                    record.letter_annotations = letter_annotations
                else:
                    record.seq = Seq(seqrow)
            alignment = Alignment(records, coordinates)
        else:
            alignment = Alignment([])
        alignment.annotations = self.annotations
        alignment.column_annotations = self.column_annotations
        return alignment


def _map_letters(sequence, substitution_matrix, letters):
    """Return the items of a sequence, such as a list, as the C code takes them (PRIVATE).

    The items become their index in the alphabet of the substitution matrix.
    But if the matrix's alphabet is a string, the C code maps code points
    through it itself, so the items become their code points instead, as
    the letters of a str do; mapping them here as well would map them twice.

    Without a matrix, the C code only compares the values with each other
    and with the code point of the wildcard.  So a letter (anything ord
    takes) becomes its code point, as in a str: a list of letters then
    matches a str, and the wildcard in it is seen.  Any other item, such as
    a word or a number, becomes its index in the list letters, which
    collects such items of all the sequences given, plus one past the last
    code point, so that it never equals a letter or the wildcard.

    PairwiseAligner.score, PairwiseAligner.align and Alignment.counts all
    use this, so that they map lists alike.
    """
    if substitution_matrix is None:

        def number(item):
            try:
                return ord(item)
            except TypeError:
                pass
            for index, letter in enumerate(letters):
                if item == letter:
                    break
            else:
                index = len(letters)
                letters.append(item)
            return sys.maxunicode + 1 + index

        return np.fromiter(
            (number(item) for item in sequence), dtype=np.int32, count=len(sequence)
        )
    alphabet = substitution_matrix.alphabet
    # The same test as _prepare_indices in _pairwisealigner.c:
    if isinstance(alphabet, str) and isinstance(
        substitution_matrix, substitution_matrices._arraycore.Array
    ):
        return np.fromiter(map(ord, sequence), dtype=np.int32, count=len(sequence))
    return np.fromiter(
        map(alphabet.index, sequence), dtype=np.int32, count=len(sequence)
    )


class Alignment:
    """Represents a sequence alignment.

    An Alignment object has a `.sequences` attribute storing the sequences
    (Seq, MutableSeq, SeqRecord, or string objects) that were aligned, as well
    as a `.coordinates` attribute storing the sequence coordinates defining the
    alignment as a NumPy array.

    Other commonly used attributes (which may or may not be present) are:
         - annotations        - A dictionary with annotations describing the
                                alignment;
         - column_annotations - A dictionary with annotations describing each
                                column in the alignment;
         - score              - The alignment score.
    """

    @classmethod
    def parse_printed_alignment(cls, lines):
        """Infer the sequences and coordinates from a printed alignment.

        This method is primarily employed in Biopython's alignment parsers,
        though it may be useful for other purposes.

        For an alignment consisting of N sequences, printed as N lines with
        the same number of columns, where gaps are represented by dashes,
        this method will calculate the sequence coordinates that define the
        alignment. It returns the tuple (sequences, coordinates), where
        sequences is the list of N sequences after removing the gaps, and
        the coordinates is a 2D NumPy array of integers. Together, the
        sequences and coordinates can be used to create an Alignment object.

        This is an example for the alignment of three sequences TAGGCATACGTG,
        AACGTACGT, and ACGCATACTTG, with gaps in the second and third sequence.
        Note that the input sequences are bytes objects.

        >>> from Bio.Align import Alignment
        >>> from Bio.Seq import Seq
        >>> lines = [b"TAGGCATACGTG",
        ...          b"AACG--TACGT-",
        ...          b"-ACGCATACTTG",
        ...         ]
        >>> sequences, coordinates = Alignment.parse_printed_alignment(lines)
        >>> sequences
        [b'TAGGCATACGTG', b'AACGTACGT', b'ACGCATACTTG']
        >>> print(coordinates)
        [[ 0  1  4  6 11 12]
         [ 0  1  4  4  9  9]
         [ 0  0  3  5 10 11]]
        >>> sequences = [Seq(sequence) for sequence in sequences]
        >>> sequences
        [Seq('TAGGCATACGTG'), Seq('AACGTACGT'), Seq('ACGCATACTTG')]
        >>> alignment = Alignment(sequences, coordinates)
        >>> print(alignment)
                          0 TAGGCATACGTG 12
                          0 AACG--TACGT-  9
                          0 -ACGCATACTTG 11
        <BLANKLINE>
        """
        parser = _aligncore.PrintedAlignmentParser(b"\0")
        sequences = []
        for line in lines:
            nbytes, sequence = parser.feed(line)
            sequences.append(sequence)
        shape = parser.shape
        coordinates = np.empty(shape, np.intp)
        parser.fill(coordinates)
        return sequences, coordinates

    @classmethod
    def from_alignments_with_same_reference(
        cls, alignments: list["Alignment"] | tuple["Alignment"]
    ) -> "Alignment":
        """Create an Alignment from a list of alignments in which the first sequence is the same (reference sequence).

        This method combines multiple alignments into a single multiple sequence alignment.
        All alignments must share the same reference sequence (ignoring gaps).

        Args:
            alignments: A list or tuple of Alignment objects.

        Returns:
            An Alignment object representing a multiple sequence alignment.

        Raises:
            ValueError: If no alignments are provided or if the reference
            sequences do not match across all alignments.

        Example 1: Basic Usage with Strings
            >>> from Bio.Seq import Seq
            >>> from Bio.SeqRecord import SeqRecord
            >>> from Bio.Align import PairwiseAligner, Alignment
            >>> import numpy as np

            Consider the following reference and sequences:
            >>> reference_str = "ACGT"
            >>> seq1_str = "ACT"
            >>> seq2_str = "ACGGT"
            >>> seq3_str = "AT"

            To produce a pairwise alignment:
            >>> aligner = PairwiseAligner()
            >>> pwa = next(aligner.align(reference_str, seq1_str))

            To produce a three sequence alignment:
            >>> coords = np.array([
            ...     [0, 1, 2, 3, 3, 4],
            ...     [0, 1, 2, 3, 4, 5],
            ...     [0, 1, 1, 1, 1, 2]
            ... ])

            >>> not_pwa = Alignment([reference_str, seq2_str, seq3_str], coords)

            The pairwise alignment would look like
            >>> print(f"Reference: {pwa[0]}")
            Reference: ACGT
            >>> print(f"Seq1:      {pwa[1]}")
            Seq1:      AC-T

            The three sequence alignment would look like
            >>> str(not_pwa[0])
            'ACG-T'
            >>> str(not_pwa[1])
            'ACGGT'
            >>> str(not_pwa[2])
            'A---T'

            Now, we can combine these alignments into a multiple sequence alignment:
            >>> msa = Alignment.from_alignments_with_same_reference([pwa, not_pwa])
            >>> str(msa[0])
            'ACG-T'
            >>> str(msa[1])
            'AC--T'
            >>> str(msa[2])
            'ACGGT'
            >>> str(msa[3])
            'A---T'

        Example 2: Using SeqRecord Objects with Metadata
            Consider the following reference and sequences with metadata:
            >>> reference_seqr = SeqRecord(Seq("ACGT"), id="reference", description="desc 1")
            >>> seq1 = SeqRecord(Seq("ACGGT"), id="seq1", description="desc 2")
            >>> seq2 = SeqRecord(Seq("AT"), id="seq2", description="desc 3")

            To produce pairwise alignments:
            >>> aligner = PairwiseAligner()
            >>> pwa1 = next(aligner.align(reference_seqr, seq1))
            >>> pwa2 = next(aligner.align(reference_seqr, seq2))

            The msa retains the metadata from the original SeqRecord objects:
            >>> msa = Alignment.from_alignments_with_same_reference([pwa1, pwa2])
            >>> print(msa.format("fasta"))
            >reference desc 1
            ACG-T
            >seq1 desc 2
            ACGGT
            >seq2 desc 3
            A---T
            <BLANKLINE>

        """

        if len(alignments) == 0:
            raise ValueError("No pairwise alignments provided.")

        # Validate that all pairwise alignments share the same reference
        first_seqs = [alignment.sequences[0] for alignment in alignments]
        # Same length (all types of references)
        if not all(len(first_seq) == len(first_seqs[0]) for first_seq in first_seqs):
            raise ValueError("All reference sequences must have the same length.")

        # Same sequence (defined sequences only)
        string_first_seqs = set()
        for first_seq in first_seqs:
            try:
                # Extract Seq from SeqRecord
                first_seq = first_seq.seq
            except AttributeError:  # Seq or string
                pass
            try:
                # Convert Seq or string to uppercase string
                string_first_seqs.add(str(first_seq).upper())
            except UndefinedSequenceError:
                continue

        if len(string_first_seqs) > 1:
            raise ValueError("All reference sequences must match (excluding gaps).")

        # Collect sequences
        reference_seq = alignments[0].sequences[0]
        other_sequences = [
            seq for alignment in alignments for seq in alignment.sequences[1:]
        ]
        sequences = [reference_seq] + other_sequences

        # Build per-query pairwise coordinate arrays of reference vs query.
        paired_coordinates = []
        for alignment in alignments:
            coords = alignment.coordinates
            for row_index in range(1, coords.shape[0]):
                paired_coordinates.append(coords[[0, row_index], :].transpose())

        # Validate that reference coordinate start and end positions are the same
        reference_starts = {c[0, 0] for c in paired_coordinates}
        reference_ends = {c[-1, 0] for c in paired_coordinates}
        if len(reference_starts) != 1 or len(reference_ends) != 1:
            raise ValueError(
                "Reference coordinates do not align consistently across pairwise alignments."
            )

        reference_position = reference_starts.pop()
        # Create iterators for each pairwise coordinate array
        coordinates = [iter(c) for c in paired_coordinates]

        msa_coordinates = []
        # Initialize positions and next_positions arrays
        # Use np.intp, whatever the input coordinates' integer type (such as
        # int32 or uint32), so that the steps can be added to the positions.
        positions = np.array([next(c) for c in coordinates], dtype=np.intp)
        # A pairwise alignment with a single column (e.g. of two empty
        # sequences) has no next position. Use np.intp so that sys.maxsize,
        # which marks a used-up pairwise alignment, fits even if the input
        # coordinates are int32.
        next_positions = np.array(
            [next(c, (sys.maxsize, sys.maxsize)) for c in coordinates], dtype=np.intp
        )
        # Add initial positions
        msa_coordinates.append([reference_position] + list(positions[:, 1]))

        while True:
            # Iterate until all sequences are fully processed
            if (next_positions == sys.maxsize).all():
                break
            # For each sequence, determine the step size to the next reference position
            target_steps = next_positions[:, 0] - reference_position
            # Find the minimum positive step size
            index = np.argmin(target_steps)
            target_step = target_steps[index]
            # For each sequence, determine the step size to the next non-reference position
            query_steps = next_positions[:, 1] - positions[:, 1]
            query_step = query_steps[index]
            # Move the reference position forward to the next
            reference_position += target_step
            # Update positions and next_positions for the sequence with the minimum step
            positions[index, :] = next_positions[index, :]
            next_positions[index, :] = next(coordinates[index], sys.maxsize)
            # If the reference and query both didn't advance, don't change positions
            if target_step == 0:
                if query_step == 0:
                    continue
            else:
                # The reference did advance
                for i, query_step in enumerate(query_steps):
                    if i != index:  # Skip the sequence that just advanced
                        if query_step > 0:
                            # The query also advanced, so move both reference and query positions
                            positions[i, :] += target_step
                        else:
                            # The query did not advance, so move only the reference position
                            positions[i, 0] += target_step
            # Append the current positions to msa_coordinates
            msa_coordinates.append([reference_position] + list(positions[:, 1]))

        return cls(sequences, np.array(msa_coordinates).transpose())

    def __init__(self, sequences, coordinates=None):
        """Initialize a new Alignment object.

        Arguments:
         - sequences   - A list of the sequences (Seq, MutableSeq, SeqRecord,
                         or string objects) that were aligned.
         - coordinates - The sequence coordinates that define the alignment.
                         If None (the default value), assume that the sequences
                         align to each other without any gaps.
        """
        self.sequences = sequences
        if coordinates is None:
            try:
                lengths = {len(sequence) for sequence in sequences}
            except TypeError:
                # this may happen if sequences contain a SeqRecord where
                # the seq attribute is None, as neither the sequence nor
                # its length are known.
                pass
            else:
                if len(lengths) == 0:
                    coordinates = np.empty((0, 0), np.intp)
                elif len(lengths) == 1:
                    length = lengths.pop()
                    coordinates = np.array([[0, length]] * len(sequences), np.intp)
                else:
                    raise ValueError(
                        "sequences must have the same length if coordinates is None"
                    )
        self.coordinates = coordinates

    def _strand_steps(self):
        """Return the steps per row and a flag marking reverse-strand rows.

        Steps of reverse-strand rows are negated, so they are non-negative
        for a consistent alignment. Raises ValueError if a row has both
        positive and negative steps in aligned columns.
        """
        coordinates = self.coordinates
        if len(coordinates) > _SMALL_ROWS and _vectorizable(coordinates):
            steps, rcs, bad = self._find_strands(coordinates)
            if bad is not None:
                raise ValueError(f"Inconsistent steps in row {bad}")
            for i in np.flatnonzero(rcs).tolist():
                np.negative(steps[i], out=steps[i])
            return steps, rcs
        steps = np.diff(coordinates, 1)
        aligned = sum(steps != 0, 0) > 1
        # True for steps in which at least two sequences align, False if a gap
        rcs = np.zeros(len(steps), bool)
        for i in range(len(steps)):
            row = steps[i, aligned]
            if (row >= 0).all():
                pass
            elif (row <= 0).all():
                steps[i, :] = -steps[i, :]
                rcs[i] = True
            else:
                raise ValueError(f"Inconsistent steps in row {i}")
        return steps, rcs

    @staticmethod
    def _find_strands(coordinates):
        """Return the steps, the reverse-strand rows, and the first bad row.

        The vectorised form of the strand check of the original loops, for
        coordinates accepted by _vectorizable. A row is on the reverse strand
        if it steps back in a column in which at least two rows advance; it
        is inconsistent if it steps both ways in such columns. Returns the
        steps as they are, a flag per row marking the reverse-strand rows
        before the first inconsistent row, and the index of that row (None if
        there is none). The temporaries are the size of one row or column.
        """
        steps = np.diff(coordinates, 1)
        aligned = np.count_nonzero(steps, axis=0) > 1
        # True for steps in which at least two sequences align, False if a gap
        forward = np.max(steps, axis=1, where=aligned, initial=0) > 0
        rcs = np.min(steps, axis=1, where=aligned, initial=0) < 0
        inconsistent = forward & rcs
        bad = None
        if inconsistent.any():
            bad = int(np.argmax(inconsistent))
            rcs[bad:] = False
        return steps, rcs, bad

    @staticmethod
    def _find_blocks(coordinates):
        """Return the width of each block and the indices of reverse-strand rows.

        For signed coordinates accepted by _vectorizable, of at least two rows
        and one block. This finds what __getitem__ finds from the steps of
        _normalize_strands, but a few rows at a time, so that the temporaries
        stay small and in the processor cache. Returns None to trigger
        fallback if a row has inconsistent steps or a block has unequal steps.
        """
        count = max(1, (1 << 15) // coordinates.shape[1])
        chunks = range(0, len(coordinates), count)
        gaps = np.zeros(coordinates.shape[1] - 1, coordinates.dtype)
        aligned = None
        reverse = []
        for i in chunks:
            block = coordinates[i : i + count]
            steps = block[:, 1:] - block[:, :-1]
            if steps.min() < 0:
                if aligned is None:  # most alignments never need this
                    aligned = np.zeros(len(gaps), np.intp)
                    for k in chunks:
                        block = coordinates[k : k + count]
                        aligned += (block[:, 1:] != block[:, :-1]).sum(0)
                        if aligned.min() > 1:
                            break
                    aligned = (aligned > 1).astype(steps.dtype)
                    # 1 for steps in which at least two sequences align, else 0
                rows = np.flatnonzero(steps.min(1) < 0)
                aligned_steps = steps[rows] * aligned
                rcs = aligned_steps.min(1) < 0
                if (aligned_steps.max(1)[rcs] > 0).any():
                    return None
                rows = rows[rcs]
                steps[rows] *= -1
                reverse.extend((i + rows).tolist())
            largest = steps.max(0)
            equal = steps == largest
            equal |= steps <= 0
            if not equal.all():
                return None
            # each block must also have the same width as in the rows before
            if ((largest != gaps) & (largest > 0) & (gaps > 0)).any():
                return None
            np.maximum(gaps, largest, out=gaps)
        return gaps, reverse

    def _normalize_strands(self, getitem=False):
        """Return sequences, coordinates and steps mapped to the forward strand.

        Reverse-strand rows get their sequence reverse-complemented, their
        coordinates mirrored and their steps negated, row by row in the order
        of the original loops (that of __getitem__ if getitem is True), so
        that errors come in the same order. Neither ``self.sequences`` nor
        ``self.coordinates`` is modified.
        """
        if getitem:
            sequences = list(self.sequences)
            coordinates = self.coordinates.copy()
        else:
            coordinates = self.coordinates.copy()
            sequences = list(self.sequences)
        if (
            len(coordinates) > _SMALL_ROWS
            and len(sequences) == len(coordinates)
            and _vectorizable(self.coordinates)
        ):
            steps, rcs, bad = self._find_strands(self.coordinates)
            for i in np.flatnonzero(rcs).tolist():
                self._flip_row(i, sequences, coordinates, steps, getitem)
            if bad is not None:
                raise ValueError(f"Inconsistent steps in row {bad}")
            return sequences, coordinates, steps
        steps = np.diff(self.coordinates, 1)
        aligned = sum(steps != 0, 0) > 1
        # True for steps in which at least two sequences align, False if a gap
        for i, sequence in enumerate(sequences):
            row = steps[i, aligned]
            if (row >= 0).all():
                pass
            elif (row <= 0).all():
                self._flip_row(i, sequences, coordinates, steps, getitem)
            else:
                raise ValueError(f"Inconsistent steps in row {i}")
        return sequences, coordinates, steps

    @staticmethod
    def _flip_row(i, sequences, coordinates, steps, getitem):
        """Map row i to the forward strand, in the order of the original loop."""
        sequence = sequences[i]
        if getitem:
            steps[i, :] = -steps[i, :]
            coordinates[i, :] = len(sequence) - coordinates[i, :]
            sequences[i] = reverse_complement(sequence)
            try:
                sequences[i].id = sequence.id
            except AttributeError:
                pass
        else:
            sequences[i] = reverse_complement(sequence)
            coordinates[i, :] = len(sequence) - coordinates[i, :]
            steps[i, :] = -steps[i, :]

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError(
                "As calling array on an alignment must return a new array, the copy argument cannot be False"
            )
        sequences, coordinates, steps = self._normalize_strands()
        n = len(steps)
        gaps = steps.max(0)
        if not ((steps == gaps) | (steps <= 0)).all():
            raise ValueError("Unequal step sizes in alignment")
        length = sum(gaps)
        data = np.empty((n, length), dtype="S1")
        rows = range(n)
        if (
            coordinates.size > _SMALL_COORDINATES
            and len(sequences) == n
            and _vectorizable(coordinates)
            and _forward_steps(steps)
        ):
            rows = []  # rows that need the per-block loop below
            gaps = gaps.astype(np.intp)
            groups = list(_block_groups(gaps))
            firsts = [first for first, last, begin, end in groups]
            for i, (row, sequence, start) in enumerate(
                zip(data, sequences, coordinates[:, 0])
            ):
                start = int(start)
                if not self._copy_row(
                    row, sequence, start, steps[i], gaps, groups, firsts
                ):
                    rows.append(i)
        for i in rows:
            sequence = sequences[i]
            k = coordinates[i, 0]
            col = 0
            for step, gap in zip(steps[i], gaps):
                if step > 0:
                    j = k + step
                    end_col = col + step
                    try:
                        subsequence = bytes(sequence[k:j])
                    except TypeError:  # str
                        subsequence = bytes(sequence[k:j], "UTF8")
                    data[i, :].data.cast("B")[col:end_col] = subsequence
                    k = j
                    col = end_col
                elif step < 0:
                    k += step
                else:  # step == 0
                    end_col = col + gap
                    data[i, col:end_col] = b"-"
                    col = end_col
        if dtype is not None:
            data = np.array(data, dtype)
        return data

    @staticmethod
    def _copy_row(row, sequence, start, steps, gaps, groups, firsts):
        """Copy one alignment row into row, a group of blocks at a time.

        Arguments:
         - row      - the output row, of dtype S1.
         - sequence - the sequence of the row, on the forward strand.
         - start    - the start coordinate of the row.
         - steps    - the non-negative steps of the row; each is 0 or equal to
                      the width of its block.
         - gaps     - the width of each block, as an intp array.
         - groups   - the groups of blocks from _block_groups(gaps).
         - firsts   - the first block of each group.

        A group in which the row has letters in every column, such as a wide
        block, is copied as one slice; a group with gaps and letters goes
        through a mask no wider than the group. Returns False if the letters
        cannot be read as bytes, so the caller falls back to the loop.
        """
        if not groups:
            return True
        counts = np.add.reduceat(steps, firsts).tolist()
        for (first, last, begin, end), count in zip(groups, counts):
            if count == 0:
                row[begin:end] = b"-"
                continue
            raw = _extract_bytes(sequence, start, start + count)
            if raw is None or len(raw) != count:
                return False
            letters = np.frombuffer(raw, dtype="S1")
            if count == end - begin:
                row[begin:end] = letters
            else:
                mask = np.repeat(steps[first:last] > 0, gaps[first:last])
                part = row[begin:end]
                part[~mask] = b"-"
                part[mask] = letters
            start += count
        return True

    def __add__(self, other):
        """Combine two alignments by adding them row-wise.

        For example,

        >>> import numpy as np
        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> from Bio.Align import Alignment
        >>> a1 = SeqRecord(Seq("AAAAC"), id="Alpha")
        >>> b1 = SeqRecord(Seq("AAAC"), id="Beta")
        >>> c1 = SeqRecord(Seq("AAAAG"), id="Gamma")
        >>> a2 = SeqRecord(Seq("GTT"), id="Alpha")
        >>> b2 = SeqRecord(Seq("TT"), id="Beta")
        >>> c2 = SeqRecord(Seq("GT"), id="Gamma")
        >>> left = Alignment([a1, b1, c1],
        ...                  coordinates=np.array([[0, 3, 4, 5],
        ...                                        [0, 3, 3, 4],
        ...                                        [0, 3, 4, 5]]))
        >>> left.annotations = {"tool": "demo", "name": "start"}
        >>> left.column_annotations = {"stats": "CCCXC"}
        >>> right = Alignment([a2, b2, c2],
        ...                   coordinates=np.array([[0, 1, 2, 3],
        ...                                         [0, 0, 1, 2],
        ...                                         [0, 1, 1, 2]]))
        >>> right.annotations = {"tool": "demo", "name": "end"}
        >>> right.column_annotations = {"stats": "CXC"}

        Now, let's look at these two alignments:

        >>> print(left)
        Alpha             0 AAAAC 5
        Beta              0 AAA-C 4
        Gamma             0 AAAAG 5
        <BLANKLINE>
        >>> print(right)
        Alpha             0 GTT 3
        Beta              0 -TT 2
        Gamma             0 G-T 2
        <BLANKLINE>

        And add them:

        >>> combined = left + right
        >>> print(combined)
        Alpha             0 AAAACGTT 8
        Beta              0 AAA-C-TT 6
        Gamma             0 AAAAGG-T 7
        <BLANKLINE>

        For this to work, both alignments must have the same number of sequences
        (here they both have 3 rows):

        >>> len(left)
        3
        >>> len(right)
        3
        >>> len(combined)
        3

        The sequences are SeqRecord objects, and these can be added together. Refer
        to the SeqRecord documentation for details of how the annotation is handled. This
        example is a special case in that both original alignments shared the same names,
        meaning when the rows are added they also get the same name.

        Any common annotations are preserved, but differing annotation is lost. This is
        the same behavior used in the SeqRecord annotations and is designed to prevent
        accidental propagation of inappropriate values:

        >>> combined.annotations
        {'tool': 'demo'}

        Similarly any common per-column-annotations are combined:

        >>> combined.column_annotations
        {'stats': 'CCCXCCXC'}

        """
        if not isinstance(other, Alignment):
            raise NotImplementedError
        if len(self) != len(other):
            raise ValueError(
                "When adding two alignments they must have the same length"
                " (i.e. same number of rows)"
            )
        starts1 = self.coordinates[:, 0]
        ends1 = self.coordinates[:, -1]
        sequences1 = self.sequences
        starts2 = other.coordinates[:, 0]
        ends2 = other.coordinates[:, -1]
        sequences2 = other.sequences
        sequences = []
        for start1, end1, seq1, start2, end2, seq2 in zip(
            starts1, ends1, sequences1, starts2, ends2, sequences2
        ):
            sequence = seq1[start1:end1] + seq2[start2:end2]
            sequences.append(sequence)
        offset = starts2 - ends1 + starts1
        coordinates1 = self.coordinates - starts1[:, None]
        coordinates2 = other.coordinates - offset[:, None]
        coordinates = np.append(coordinates1, coordinates2, axis=1)
        alignment = Alignment(sequences, coordinates)
        # Take any common annotation:
        annotations = {}
        try:
            for k, v in self.annotations.items():
                try:
                    if other.annotations[k] == v:
                        annotations[k] = v
                except KeyError:
                    continue
        except AttributeError:
            pass
        else:
            alignment.annotations = annotations
        column_annotations = {}
        try:
            for k, v in self.column_annotations.items():
                try:
                    column_annotations[k] = v + other.column_annotations[k]
                except KeyError:
                    continue
        except AttributeError:
            pass
        else:
            alignment.column_annotations = column_annotations
        return alignment

    @property
    def frequencies(self):
        """Return the frequency of each letter in each column of the alignment.

        Gaps are represented by a dash ("-") character.
        For example,

        >>> from Bio import Align
        >>> aligner = Align.PairwiseAligner()
        >>> aligner.mode = "global"
        >>> alignments = aligner.align("GACCTG", "CGATCG")
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 -GACCTG 6
                          0 -||.|-| 7
        query             0 CGATC-G 6
        <BLANKLINE>
        >>> alignment.frequencies
        {'-': array([1., 0., 0., 0., 0., 1., 0.]), 'G': array([0., 2., 0., 0., 0., 0., 2.]), 'A': array([0., 0., 2., 0., 0., 0., 0.]), 'C': array([1., 0., 0., 1., 2., 0., 0.]), 'T': array([0., 0., 0., 1., 0., 1., 0.])}
        >>> aligner.mode = "local"
        >>> alignments = aligner.align("GACCTG", "CGATCG")
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 GACC 4
                          0 ||.| 4
        query             1 GATC 5
        <BLANKLINE>
        >>> alignment.frequencies
        {'G': array([2., 0., 0., 0.]), 'A': array([0., 2., 0., 0.]), 'C': array([0., 0., 1., 2.]), 'T': array([0., 0., 1., 0.])}
        """
        sequences, coordinates, steps = self._normalize_strands()
        n = len(steps)
        gaps = steps.max(0)
        if not ((steps == gaps) | (steps <= 0)).all():
            raise ValueError("Unequal step sizes in alignment")
        length = sum(gaps)
        if (
            _vectorizable(coordinates)
            and n * int(length) > _SMALL_LETTERS
            and _forward_steps(steps)
            and (gaps > 0).all()
        ):
            weights = []
            for sequence in sequences:
                try:
                    weights.append(sequence.annotations.get("weight", 1.0))
                except AttributeError:
                    weights.append(1.0)
            weights = _plain_weights(weights)
            if weights is not None:
                counts = self._fast_frequencies(
                    sequences, coordinates, steps, gaps.astype(np.intp), weights
                )
                if counts is not None:
                    return counts
        counts = {}
        for i in range(n):
            sequence = sequences[i]
            try:
                weight = sequence.annotations.get("weight", 1.0)
            except AttributeError:
                weight = 1.0
            k = coordinates[i, 0]
            m = 0
            for step, gap in zip(steps[i], gaps):
                if step > 0:
                    j = k + step
                    end_col = m + step
                    try:
                        subsequence = bytes(sequence[k:j])
                    except TypeError:  # str
                        subsequence = bytes(sequence[k:j], "UTF8")
                    for index, letter in zip(range(m, end_col), subsequence):
                        character = chr(letter)
                        row = counts.get(character)
                        if row is None:
                            row = np.zeros(length)
                            counts[character] = row
                        row[index] += weight
                    k = j
                    m = end_col
                elif step < 0:
                    k += step
                else:  # step == 0
                    end_col = m + gap
                    character = "-"
                    row = counts.get(character)
                    if row is None:
                        row = np.zeros(length)
                        counts[character] = row
                    row[m:end_col] += weight
                    m = end_col
        return counts

    @staticmethod
    def _fast_frequencies(sequences, coordinates, steps, gaps, weights):
        """Return the frequencies as a dict, or None to fall back to the loop.

        Arguments:
         - sequences   - the sequences, on the forward strand.
         - coordinates - their coordinates, on the forward strand.
         - steps       - the non-negative steps; each is 0 or the block width.
         - gaps        - the width of each block, all positive, as intp.
         - weights     - the weight of each row, as a float64 array.

        The columns are read a chunk at a time, and the rows with letters in
        a chunk a few at a time, as a small array of letters. The first pass
        finds the letters in the order in which the loop first meets them.
        The second adds the rows into one small buffer per chunk and copies
        that into the count array of each letter. Rows without letters in a
        chunk are added to the gap counts as one slice. If all weights are 1,
        the counts are integers, so they are added in any order; otherwise
        the rows are added one at a time, in the order of the loop. Either
        way the sums match the loop exactly, and memory stays at the size of
        the output.
        """
        n = len(steps)
        column_ends = np.cumsum(gaps)
        column_starts = column_ends - gaps
        length = int(column_ends[-1])
        bounds = list(range(0, length, _COLUMN_CHUNK)) + [length]
        origin = coordinates[:, 0].astype(np.intp)
        # rows per batch, so that a batch has at most 2**14 cells
        batch = max(1, (1 << 14) // min(length, _COLUMN_CHUNK))

        def letters_before(column):
            # the number of letters of each row before the column
            if column == length:
                before = coordinates[:, -1].astype(np.intp)
            else:
                block = int(np.searchsorted(column_ends, column, side="right"))
                before = coordinates[:, block].astype(np.intp)
                before += np.minimum(
                    steps[:, block].astype(np.intp),
                    column - int(column_starts[block]),
                )
            before -= origin
            return before

        def chunks():
            # Yield the columns of each chunk, and the number of letters of
            # each row before it and in it.
            after = letters_before(0)
            for begin, end in zip(bounds[:-1], bounds[1:]):
                before = after
                after = letters_before(end)
                yield begin, end, before, after - before

        def read(rows, begin, end, before, counts):
            # the letters of these rows in columns begin:end, "-" for gaps,
            # as a 2D uint8 array, or None if they cannot be read as bytes
            pieces = []
            for i in rows.tolist():
                start = int(origin[i] + before[i])
                count = int(counts[i])
                raw = _extract_bytes(sequences[i], start, start + count)
                if raw is None or len(raw) != count:
                    return None
                pieces.append(raw)
            width = end - begin
            letters = np.frombuffer(b"".join(pieces), dtype=np.uint8)
            if len(letters) == len(rows) * width:  # no gaps
                return letters.reshape(len(rows), width)
            first = int(np.searchsorted(column_ends, begin, side="right"))
            last = int(np.searchsorted(column_starts, end, side="left"))
            widths = np.minimum(column_ends[first:last], end) - np.maximum(
                column_starts[first:last], begin
            )
            chars = np.full((len(rows), width), 45, dtype=np.uint8)  # "-"
            chars[np.repeat(steps[rows, first:last] > 0, widths, axis=1)] = letters
            return chars

        # Pass 1: find the first cell of each letter in the order of the loop
        # (row by row), as row * length + column.
        firsts = [None] * 256
        for begin, end, before, counts in chunks():
            active = np.flatnonzero(counts)
            if len(active) < n and (firsts[45] is None or firsts[45] > begin):
                row = int(np.argmax(counts == 0))  # the first without letters
                cell = row * length + begin
                if firsts[45] is None or cell < firsts[45]:
                    firsts[45] = cell
            for start in range(0, len(active), batch):
                rows = active[start : start + batch]
                chars = read(rows, begin, end, before, counts)
                if chars is None:
                    return None
                lowest = int(rows[0]) * length + begin
                chars = chars.ravel()
                present = np.flatnonzero(np.bincount(chars, minlength=256))
                for letter in present.tolist():
                    if firsts[letter] is not None and firsts[letter] < lowest:
                        continue
                    row, column = divmod(int(np.argmax(chars == letter)), end - begin)
                    cell = int(rows[row]) * length + begin + column
                    if firsts[letter] is None or cell < firsts[letter]:
                        firsts[letter] = cell
        letters = [
            letter
            for cell, letter in sorted(
                (cell, letter) for letter, cell in enumerate(firsts) if cell is not None
            )
        ]
        k = len(letters)
        lut = np.zeros(256, dtype=np.intp)
        lut[letters] = np.arange(k)
        gap = int(lut[45])
        # Pass 2: add up the counts.
        counts = [np.zeros(length) for _ in letters]
        buffer = np.empty((k, min(length, _COLUMN_CHUNK)))
        unit = bool((weights == 1.0).all())
        for begin, end, before, row_counts in chunks():
            width = end - begin
            block = buffer[:, :width]
            block[...] = 0.0
            if unit:
                active = np.flatnonzero(row_counts)
                columns = np.arange(width)
                for start in range(0, len(active), batch):
                    rows = active[start : start + batch]
                    chars = read(rows, begin, end, before, row_counts)
                    if chars is None:
                        return None
                    cells = lut[chars]
                    cells *= width
                    cells += columns
                    block += np.bincount(cells.ravel(), minlength=k * width).reshape(
                        k, width
                    )
                if len(active) < n:
                    block[gap] += n - len(active)
            else:
                columns = np.arange(width)
                for i in range(n):
                    if row_counts[i] == 0:
                        block[gap] += weights[i]
                        continue
                    rows = np.array([i])
                    chars = read(rows, begin, end, before, row_counts)
                    if chars is None:
                        return None
                    block[lut[chars[0]], columns] += weights[i]
            for row, values in zip(counts, block):
                row[begin:end] = values
        return {chr(letter): row for letter, row in zip(letters, counts)}

    @property
    def target(self):
        """Return self.sequences[0] for a pairwise alignment."""
        n = len(self.sequences)
        if n > 2:
            # also allow alignments in which only the target alignment is defined
            raise ValueError(
                "self.target is defined for pairwise alignments only (found alignment of %d sequences)"
                % n
            )
        return self.sequences[0]

    @target.setter
    def target(self, value):
        """For a pairwise alignment, set self.sequences[0]."""
        n = len(self.sequences)
        if n != 2:
            raise ValueError(
                "self.target is defined for pairwise alignments only (found alignment of %d sequences)"
                % n
            )
        self.sequences[0] = value

    @property
    def query(self):
        """Return self.sequences[1] for a pairwise alignment."""
        n = len(self.sequences)
        if n != 2:
            raise ValueError(
                "self.query is defined for pairwise alignments only (found alignment of %d sequences)"
                % n
            )
        return self.sequences[1]

    @query.setter
    def query(self, value):
        """For a pairwise alignment, set self.sequences[1]."""
        n = len(self.sequences)
        if n != 2:
            raise ValueError(
                "self.query is defined for pairwise alignments only (found alignment of %d sequences)"
                % n
            )
        self.sequences[1] = value

    def __eq__(self, other):
        """Check if two Alignment objects specify the same alignment."""
        for left, right in zip_longest(self.sequences, other.sequences):
            try:
                left = left.seq
            except AttributeError:
                pass
            try:
                right = right.seq
            except AttributeError:
                pass
            if left != right:
                return False
        return np.array_equal(self.coordinates, other.coordinates)

    def __ne__(self, other):
        """Check if two Alignment objects have different alignments."""
        for left, right in zip_longest(self.sequences, other.sequences):
            try:
                left = left.seq
            except AttributeError:
                pass
            try:
                right = right.seq
            except AttributeError:
                pass
            if left != right:
                return True

        return not np.array_equal(self.coordinates, other.coordinates)

    def __lt__(self, other):
        """Check if self should come before other."""
        for left, right in zip_longest(self.sequences, other.sequences):
            try:
                left = left.seq
            except AttributeError:
                pass
            try:
                right = right.seq
            except AttributeError:
                pass
            if left < right:
                return True
            if left > right:
                return False
        for left, right in zip(
            self.coordinates.transpose(), other.coordinates.transpose()
        ):
            left, right = tuple(left), tuple(right)
            if left < right:
                return True
            if left > right:
                return False
        return False

    def __le__(self, other):
        """Check if self should come before or is equal to other."""
        for left, right in zip_longest(self.sequences, other.sequences):
            try:
                left = left.seq
            except AttributeError:
                pass
            try:
                right = right.seq
            except AttributeError:
                pass
            if left < right:
                return True
            if left > right:
                return False
        for left, right in zip(
            self.coordinates.transpose(), other.coordinates.transpose()
        ):
            left, right = tuple(left), tuple(right)
            if left < right:
                return True
            if left > right:
                return False
        return True

    def __gt__(self, other):
        """Check if self should come after other."""
        for left, right in zip_longest(self.sequences, other.sequences):
            try:
                left = left.seq
            except AttributeError:
                pass
            try:
                right = right.seq
            except AttributeError:
                pass
            if left < right:
                return False
            if left > right:
                return True
        for left, right in zip(
            self.coordinates.transpose(), other.coordinates.transpose()
        ):
            left, right = tuple(left), tuple(right)
            if left > right:
                return True
            if left < right:
                return False
        return False

    def __ge__(self, other):
        """Check if self should come after or is equal to other."""
        for left, right in zip_longest(self.sequences, other.sequences):
            try:
                left = left.seq
            except AttributeError:
                pass
            try:
                right = right.seq
            except AttributeError:
                pass
            if left < right:
                return False
            if left > right:
                return True
        for left, right in zip(
            self.coordinates.transpose(), other.coordinates.transpose()
        ):
            left, right = tuple(left), tuple(right)
            if left > right:
                return True
            if left < right:
                return False
        return True

    def _get_row(self, index):
        """Return self[index], where index is an integer (PRIVATE).

        This method is called by __getitem__ for invocations of the form

        self[row]

        where row is an integer.
        Return value is a string if the aligned sequences are string, Seq,
        or SeqRecord objects, otherwise the return value is a list.
        """
        steps = np.diff(self.coordinates, 1)
        n = len(steps)
        if index < 0:
            index += n
            if index < 0:
                raise IndexError("row index out of range")
        elif index >= n:
            raise IndexError("row index out of range")
        aligned = sum(steps != 0, 0) > 1
        # True for steps in which at least two sequences align, False if a gap
        coordinates = self.coordinates[index, :]
        sequence = self.sequences[index]
        for i in range(n):
            aligned_steps = steps[i, aligned]
            if sum(aligned_steps > 0) < sum(aligned_steps < 0):
                steps[i, :] = -steps[i, :]
                if i == index:
                    sequence = reverse_complement(sequence)
                    coordinates = len(sequence) - coordinates
        gaps = steps.max(0)
        try:
            sequence = sequence.seq  # SeqRecord confusion
        except AttributeError:
            pass
        steps = steps[index]
        k = coordinates[0]
        if isinstance(sequence, (str, Seq)):
            line = ""
            for step, gap in zip(steps, gaps):
                if step > 0:
                    j = k + step
                    line += str(sequence[k:j])
                    k = j
                elif step < 0:
                    k += step
                else:  # step == 0
                    line += "-" * gap
        else:
            line = []
            for step, gap in zip(steps, gaps):
                if step > 0:
                    j = k + step
                    line.extend(sequence[k:j])
                    k = j
                else:
                    line.extend([None] * gap)
        return line

    def _get_rows(self, key):
        """Return self[key], where key is a slice object (PRIVATE).

        This method is called by __getitem__ for invocations of the form

        self[rows]

        where rows is a slice object. Return value is an Alignment object.
        """
        sequences = self.sequences[key]
        coordinates = self.coordinates[key].copy()
        alignment = Alignment(sequences, coordinates)
        if np.array_equal(self.coordinates, coordinates):
            try:
                alignment.score = self.score
            except AttributeError:
                pass
            try:
                alignment.column_annotations = self.column_annotations
            except AttributeError:
                pass
        return alignment

    def _get_row_col(self, j, col, steps, gaps, sequence):
        """Return the sequence contents at alignment column j (PRIVATE).

        This method is called by __getitem__ for invocations of the form

        self[row, col]

        where both row and col are integers.
        Return value is a string of length 1.
        """
        indices = gaps.cumsum()
        index = indices.searchsorted(col, side="right")
        if steps[index]:
            offset = col - indices[index]
            j += sum(steps[: index + 1]) + offset
            return sequence[j]
        else:
            return "-"

    def _get_row_cols_slice(
        self, coordinate, start_index, stop_index, steps, gaps, sequence
    ):
        """Return the alignment contents of one row and consecutive columns (PRIVATE).

        This method is called by __getitem__ for invocations of the form

        self[row, cols]

        where row is an integer and cols is a slice object with step 1.
        Return value is a string if the aligned sequences are string, Seq,
        or SeqRecord objects, otherwise the return value is a list.
        """
        indices = gaps.cumsum()
        i = indices.searchsorted(start_index, side="right")
        j = i + indices[i:].searchsorted(stop_index, side="right")
        try:
            sequence = sequence.seq  # stupid SeqRecord
        except AttributeError:
            pass
        if isinstance(sequence, (str, Seq)):
            if i == j:
                length = stop_index - start_index
                if steps[i] == 0:
                    line = "-" * length
                else:
                    start = coordinate[i] + start_index
                    if i > 0:
                        start -= indices[i - 1]
                    stop = start + length
                    line = str(sequence[start:stop])
            else:
                length = indices[i] - start_index
                if steps[i] == 0:
                    line = "-" * length
                else:
                    stop = coordinate[i + 1]
                    start = stop - length
                    line = str(sequence[start:stop])
                i += 1
                while i < j:
                    step = gaps[i]
                    if steps[i] == 0:
                        line += "-" * step
                    else:
                        start = coordinate[i]
                        stop = coordinate[i + 1]
                        line += str(sequence[start:stop])
                    i += 1
                length = stop_index - indices[i - 1]
                if length > 0:
                    if steps[i] == 0:
                        line += "-" * length
                    else:
                        start = coordinate[i]
                        stop = start + length
                        line += str(sequence[start:stop])
        else:
            if i == j:
                length = stop_index - start_index
                if steps[i] == 0:
                    line = [None] * length
                else:
                    start = coordinate[i] + start_index
                    if i > 0:
                        start -= indices[i - 1]
                    stop = start + length
                    line = sequence[start:stop]
            else:
                length = indices[i] - start_index
                if steps[i] == 0:
                    line = [None] * length
                else:
                    stop = coordinate[i + 1]
                    start = stop - length
                    line = sequence[start:stop]
                i += 1
                while i < j:
                    step = gaps[i]
                    if steps[i] == 0:
                        line.extend([None] * step)
                    else:
                        start = coordinate[i]
                        stop = coordinate[i + 1]
                        line.extend(sequence[start:stop])
                    i += 1
                length = stop_index - indices[i - 1]
                if length > 0:
                    if steps[j] == 0:
                        line.extend([None] * length)
                    else:
                        start = coordinate[i]
                        stop = start + length
                        line.extend(sequence[start:stop])
        return line

    def _get_row_cols_iterable(self, coordinate, cols, gaps, sequence):
        """Return the alignment contents of one row and multiple columns (PRIVATE).

        This method is called by __getitem__ for invocations of the form

        self[row, cols]

        where row is an integer and cols is an iterable of integers.
        Return value is a string if the aligned sequences are string, Seq,
        or SeqRecord objects, otherwise the return value is a list.
        """
        try:
            sequence = sequence.seq  # stupid SeqRecord
        except AttributeError:
            pass
        if isinstance(sequence, (str, Seq)):
            line = ""
            start = coordinate[0]
            for end, gap in zip(coordinate[1:], gaps):
                if start < end:
                    line += str(sequence[start:end])
                else:
                    line += "-" * gap
                start = end
            try:
                line = "".join(line[col] for col in cols)
            except IndexError:
                raise
            except Exception:
                raise TypeError(
                    "second index must be an integer, slice, or iterable of integers"
                ) from None
        else:
            line = []
            start = coordinate[0]
            for end, gap in zip(coordinate[1:], gaps):
                if start < end:
                    line.extend(sequence[start:end])
                else:
                    line.extend([None] * gap)
                start = end
            try:
                line = [line[col] for col in cols]
            except IndexError:
                raise
            except Exception:
                raise TypeError(
                    "second index must be an integer, slice, or iterable of integers"
                ) from None
        return line

    def _get_rows_col(self, coordinates, col, steps, gaps, sequences):
        """Return the alignment contents of multiple rows and one column (PRIVATE).

        This method is called by __getitem__ for invocations of the form

        self[rows, col]

        where rows is a slice object, and col is an integer.
        Return value is a string.
        """
        indices = gaps.cumsum()
        j = indices.searchsorted(col, side="right")
        offset = indices[j] - col
        line = ""
        for sequence, coordinate, step in zip(sequences, coordinates, steps):
            if step[j] == 0:
                line += "-"
            else:
                index = coordinate[j] + step[j] - offset
                line += sequence[index]
        return line

    def _get_column(self, rows, col):
        """Return self[rows, col], or None to trigger fallback (PRIVATE).

        This method is called by __getitem__ for invocations of the form

        self[rows, col]

        where rows is a slice object, and col is an integer. It reads one
        letter of each sequence, instead of reverse-complementing the whole
        sequence of each reverse-strand row. Anything unusual, such as an
        invalid alignment or a column index out of range, is left to the code
        in __getitem__, which raises the errors.
        """
        coordinates = self.coordinates
        sequences = self.sequences
        if (
            type(coordinates) is not np.ndarray
            or coordinates.dtype.kind != "i"
            or not _vectorizable(coordinates)
            or len(coordinates) <= max(1, _SMALL_ROWS)
            or coordinates.shape[1] < 2
            or type(sequences) not in (list, tuple)
            or len(sequences) != len(coordinates)
        ):
            return None
        blocks = self._find_blocks(coordinates)
        if blocks is None:
            return None
        gaps, reverse = blocks
        if gaps.sum(dtype=float) >= np.iinfo(gaps.dtype).max // 2:
            return None  # the length may overflow
        ends = gaps.cumsum()
        length = int(ends[-1])
        col = int(col)
        if col < 0:
            col += length
        if col < 0 or col >= length:
            return None
        complements = [None] * len(sequences)
        largest = np.iinfo(coordinates.dtype).max
        for i in reverse:
            complements[i] = _complement_data(sequences[i])
            if complements[i] is None or len(complements[i][0]) > largest:
                return None
        j = int(ends.searchsorted(col, side="right"))
        starts = coordinates[:, j]
        letters = (starts != coordinates[:, j + 1])[rows].tolist()
        # the number of letters of the block before this column
        offset = col - int(ends[j]) + int(gaps[j])
        starts = starts[rows].tolist()
        line = ""
        for sequence, start, letter, complement in zip(
            sequences[rows], starts, letters, complements[rows]
        ):
            if not letter:
                line += "-"
                continue
            if complement is not None:
                data, table = complement
                index = start - offset - 1
                if index < 0 or index >= len(data):
                    return None
                try:
                    code = data[index]
                except UndefinedSequenceError:
                    return None
                line += chr(table[ord(code) if type(data) is str else code])
                continue
            # the same steps as sequence[index], without the calls in between
            index = start + offset
            seq = sequence.seq if type(sequence) is SeqRecord else sequence
            if type(seq) is Seq and type(seq._data) is bytes:
                line += chr(seq._data[index])
            elif type(seq) is str:
                line += seq[index]
            else:
                line += sequence[np.intp(index)]
        return line

    def _get_rows_cols_slice(
        self, coordinates, row, start_index, stop_index, steps, gaps
    ):
        """Return a subalignment of multiple rows and consecutive columns (PRIVATE).

        This method is called by __getitem__ for invocations of the form

        self[rows, cols]

        where rows is an arbitrary slice object, and cols is a slice object
        with step 1, allowing the alignment sequences to be reused in the
        subalignment. Return value is an Alignment object.
        """
        rcs = np.any(coordinates != self.coordinates[row], axis=1)
        indices = gaps.cumsum()
        i = indices.searchsorted(start_index, side="right")
        j = i + indices[i:].searchsorted(stop_index, side="left") + 1
        offset = steps[:, i] - indices[i] + start_index
        coordinates[:, i] += offset * (steps[:, i] > 0)
        offset = indices[j - 1] - stop_index
        coordinates[:, j] -= offset * (steps[:, j - 1] > 0)
        coordinates = coordinates[:, i : j + 1]
        sequences = self.sequences[row]
        for coordinate, rc, sequence in zip(coordinates, rcs, sequences):
            if rc:
                # mapped to reverse strand
                coordinate[:] = len(sequence) - coordinate[:]
        alignment = Alignment(sequences, coordinates)
        if np.array_equal(self.coordinates, coordinates):
            try:
                alignment.score = self.score
            except AttributeError:
                pass
        try:
            column_annotations = self.column_annotations
        except AttributeError:
            pass
        else:
            alignment.column_annotations = {}
            for key, value in column_annotations.items():
                value = value[start_index:stop_index]
                try:
                    value = value.copy()
                except AttributeError:
                    # immutable tuples like str, tuple
                    pass
                alignment.column_annotations[key] = value
        return alignment

    def _get_rows_cols_iterable(self, coordinates, col, steps, gaps, sequences):
        """Return a subalignment of multiple rows and columns (PRIVATE).

        This method is called by __getitem__ for invocations of the form

        self[rows, cols]

        where rows is a slice object and cols is an iterable of integers.
        This method will create new sequences for use by the subalignment
        object. Return value is an Alignment object.
        """
        indices = tuple(col)
        lines = []
        for i, sequence in enumerate(sequences):
            try:
                s = sequence.seq  # stupid SeqRecord
            except AttributeError:
                s = sequence
            line = ""
            k = coordinates[i, 0]
            for step, gap in zip(steps[i], gaps):
                if step:
                    j = k + step
                    line += str(s[k:j])
                    k = j
                else:
                    line += "-" * gap
            try:
                line = "".join(line[index] for index in indices)
            except IndexError:
                raise
            except Exception:
                raise TypeError(
                    "second index must be an integer, slice, or iterable of integers"
                ) from None
            line = line.encode()
            lines.append(line)
        seqdata, coordinates = self.parse_printed_alignment(lines)
        for i, sequence in enumerate(sequences):
            line = seqdata[i]
            try:
                s = sequence.seq
            except AttributeError:
                if isinstance(sequence, str):  # str
                    sequence = line.decode()
                else:
                    sequence = sequence.__class__(line)  # Seq, MutableSeq
            else:  # SeqRecord
                sequence = copy.deepcopy(sequence)
                sequence.seq = s.__class__(line)
            sequences[i] = sequence
        alignment = Alignment(sequences, coordinates)
        try:
            column_annotations = self.column_annotations
        except AttributeError:
            pass
        else:
            alignment.column_annotations = {}
            for key, value in column_annotations.items():
                values = (value[index] for index in indices)
                if isinstance(value, str):
                    value = "".join(values)
                else:
                    value = value.__class__(values)
                alignment.column_annotations[key] = value
        return alignment

    def __getitem__(self, key):
        """Return self[key].

        Indices of the form

        self[:, :]

        return a copy of the Alignment object;

        self[:, i:]
        self[:, :j]
        self[:, i:j]
        self[:, iterable] (where iterable returns integers)

        return a new Alignment object spanning the selected columns;

        self[k, i]
        self[k, i:]
        self[k, :j]
        self[k, i:j]
        self[k, iterable] (where iterable returns integers)
        self[k] (equivalent to self[k, :])

        return a string with the aligned sequence (including gaps) for the
        selected columns, where k = 0 represents the target and k = 1
        represents the query sequence; and

        self[:, i]

        returns a string with the selected column in the alignment.

        >>> from Bio.Align import PairwiseAligner
        >>> aligner = PairwiseAligner()
        >>> alignments = aligner.align("ACCGGTTT", "ACGGGTT")
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 ACCGGTTT 8
                          0 ||.||||- 8
        query             0 ACGGGTT- 7
        <BLANKLINE>
        >>> alignment[0, :]
        'ACCGGTTT'
        >>> alignment[1, :]
        'ACGGGTT-'
        >>> alignment[0]
        'ACCGGTTT'
        >>> alignment[1]
        'ACGGGTT-'
        >>> alignment[0, 1:-2]
        'CCGGT'
        >>> alignment[1, 1:-2]
        'CGGGT'
        >>> alignment[1, (1, 7, 2)]
        'C-G'
        >>> alignment[1, ::2]
        'AGGT'
        >>> alignment[1, range(0, 8, 2)]
        'AGGT'
        >>> alignment[:, 0]
        'AA'
        >>> alignment[:, 5]
        'TT'
        >>> alignment[:, 1:]  # doctest:+ELLIPSIS
        <Alignment object (2 rows x 7 columns) at 0x...>
        >>> print(alignment[:, 1:])
        target            1 CCGGTTT 8
                          0 |.||||- 7
        query             1 CGGGTT- 7
        <BLANKLINE>
        >>> print(alignment[:, 2:])
        target            2 CGGTTT 8
                          0 .||||- 6
        query             2 GGGTT- 7
        <BLANKLINE>
        >>> print(alignment[:, 3:])
        target            3 GGTTT 8
                          0 ||||- 5
        query             3 GGTT- 7
        <BLANKLINE>
        >>> print(alignment[:, 3:-1])
        target            3 GGTT 7
                          0 |||| 4
        query             3 GGTT 7
        <BLANKLINE>
        >>> print(alignment[:, ::2])
        target            0 ACGT 4
                          0 |.|| 4
        query             0 AGGT 4
        <BLANKLINE>
        >>> print(alignment[:, range(1, 8, 2)])
        target            0 CGTT 4
                          0 |||- 4
        query             0 CGT- 3
        <BLANKLINE>
        >>> print(alignment[:, (2, 7, 3)])
        target            0 CTG 3
                          0 .-| 3
        query             0 G-G 2
        <BLANKLINE>
        """
        if isinstance(key, numbers.Integral):
            return self._get_row(key)
        if isinstance(key, slice):
            return self._get_rows(key)
        if (
            type(key) is tuple
            and len(key) == 2
            and isinstance(key[0], slice)
            and isinstance(key[1], (int, np.signedinteger))
            and not isinstance(key[1], np.timedelta64)  # a signedinteger too
        ):
            column = self._get_column(*key)
            if column is not None:
                return column
        sequences, coordinates, steps = self._normalize_strands(getitem=True)
        gaps = steps.max(0)
        if not ((steps == gaps) | (steps <= 0)).all():
            raise ValueError("Unequal step sizes in alignment")
        m = sum(gaps)
        if isinstance(key, tuple):
            try:
                row, col = key
            except ValueError:
                raise ValueError("only tuples of length 2 can be alignment indices")
        else:
            raise TypeError("alignment indices must be integers, slices, or tuples")
        if isinstance(col, numbers.Integral):
            if col < 0:
                col += m
            if col < 0 or col >= m:
                raise IndexError(
                    "column index %d is out of bounds (%d columns)" % (col, m)
                )
        steps = steps[row]
        if isinstance(row, numbers.Integral):
            sequence = sequences[row]
            if isinstance(col, numbers.Integral):
                return self._get_row_col(
                    coordinates[row, 0], col, steps, gaps, sequence
                )
            coordinate = coordinates[row, :]
            if isinstance(col, slice):
                start_index, stop_index, step = col.indices(m)
                if start_index < stop_index and step == 1:
                    return self._get_row_cols_slice(
                        coordinate, start_index, stop_index, steps, gaps, sequence
                    )
                # make an iterable if step != 1
                col = range(start_index, stop_index, step)
            return self._get_row_cols_iterable(coordinate, col, gaps, sequence)
        if isinstance(row, slice):
            sequences = sequences[row]
            coordinates = coordinates[row]
            if isinstance(col, numbers.Integral):
                return self._get_rows_col(coordinates, col, steps, gaps, sequences)
            if isinstance(col, slice):
                start_index, stop_index, step = col.indices(m)
                if start_index < stop_index and step == 1:
                    return self._get_rows_cols_slice(
                        coordinates,
                        row,
                        start_index,
                        stop_index,
                        steps,
                        gaps,
                    )
                # make an iterable if step != 1
                col = range(start_index, stop_index, step)
            # try if we can use col as an iterable
            return self._get_rows_cols_iterable(
                coordinates, col, steps, gaps, sequences
            )
        raise TypeError("first index must be an integer or slice")

    def _convert_sequence_string(self, sequence):
        """Convert given sequence to string using the appropriate method (PRIVATE)."""
        if isinstance(sequence, (bytes, bytearray)):
            return sequence.decode()
        if isinstance(sequence, str):
            return sequence
        if isinstance(sequence, Seq):
            return str(sequence)
        try:  # check if target is a SeqRecord
            sequence = sequence.seq
        except AttributeError:
            pass
        else:
            return str(sequence)
        try:
            view = memoryview(sequence)
        except TypeError:
            pass
        else:
            if view.format == "c":
                return str(sequence)
        return None

    def __format__(self, format_spec):
        """Return the alignment as a string in the specified file format.

        Wrapper for self.format().
        """
        return self.format(format_spec)

    def format(self, fmt="", *args, **kwargs):
        """Return the alignment as a string in the specified file format.

        Arguments:
         - fmt       - File format. Acceptable values are an empty string to
                       create a human-readable representation of the alignment,
                       or any of the alignment file formats supported by
                       `Bio.Align` (some have not yet been implemented).
         - scoring  - Optional keyword-only parameter; default=None.
                       If provided, can be:

                     - A substitution matrix (typically from the
                        `Bio.Align.substitution_matrices` submodule)
                         used to mark positive matches (:) in the alignment string
                         when two different residues have a positive score.

                     - A PairwiseAligner object, in which case its substitution
                         matrix and settings are used for determining positive matches.

         - line_width - Optional keyword-only parameter, used only for the
                       human-readable representation (fmt is an empty
                       string); default=80. The width at which lines wrap,
                       including the 20 columns taken by the sequence name and
                       coordinate, so it must be at least 21. The default
                       output does not depend on the terminal width. For a
                       pairwise alignment, the last line of a block can be
                       one column wider than line_width when its end
                       coordinate only just fits. Alignments of non-ASCII or
                       generalized (list of strings) sequences are never
                       wrapped, so line_width has no effect on them. Any
                       other argument raises TypeError for this format.

        All other arguments are passed to the format-specific writer functions:
         - mask      - PSL format only. Specify if repeat regions in the target
                       sequence are masked and should be reported in the
                       `repMatches` field of the PSL file instead of in the
                       `matches` field. Acceptable values are
                       None   : no masking (default);
                       "lower": masking by lower-case characters;
                       "upper": masking by upper-case characters.
         - wildcard  - PSL format only. Report alignments to the wildcard
                       character in the target or query sequence in the
                       `nCount` field of the PSL file instead of in the
                       `matches`, `misMatches`, or `repMatches` fields.
                       Default value is 'N'.
         - md        - SAM format only. If True, calculate the MD tag from
                       the alignment and include it in the output. If False
                       (default), do not include the MD tag in the output.
        """
        scoring = kwargs.pop("scoring", None)
        substitution_matrix = None
        if scoring is None and args:
            first = args[0]
            if isinstance(first, PairwiseAligner):
                substitution_matrix = first.substitution_matrix
                args = args[1:]
            elif isinstance(first, (np.ndarray, substitution_matrices.Array)):
                substitution_matrix = first
                args = args[1:]
        if substitution_matrix is None and scoring is not None:
            if isinstance(scoring, PairwiseAligner):
                substitution_matrix = scoring.substitution_matrix
            elif isinstance(scoring, (np.ndarray, substitution_matrices.Array)):
                substitution_matrix = scoring
        if fmt == "":
            line_width = kwargs.pop("line_width", 80)
            if args:
                raise TypeError(
                    "unexpected positional argument for the human-readable "
                    f"format: {args[0]!r}"
                )
            if kwargs:
                name = next(iter(kwargs))
                raise TypeError(
                    "unexpected keyword argument for the human-readable "
                    f"format: {name!r}"
                )
            return self._format_pretty(substitution_matrix, line_width)
        module = _load(fmt)
        if module.AlignmentIterator.mode == "b":
            raise ValueError(f"{fmt} is a binary file format")
        try:
            writer = module.AlignmentWriter
        except AttributeError:
            raise ValueError(
                f"Formatting alignments has not yet been implemented for the {fmt} format"
            ) from None
        writer = writer(None, *args, **kwargs)
        return writer.format_alignment(self)

    def _format_pretty(self, matrix=None, line_width=80):
        """Return default string representation (PRIVATE).

        Helper for self.format().

        Arguments:
         - matrix  - Optional; default=None
                     A substitution matrix (typically from the
                     `Bio.Align.substitution_matrices` submodule)
                     used to mark positive matches (:) in the alignment string
                     when two different residues have a positive score.
         - line_width - Optional; default=80
                     The width at which lines wrap, including the sequence
                     name and coordinate columns.
        """
        name_width = 10
        prefix_width = 10
        position_width = 10
        if isinstance(line_width, bool) or not isinstance(line_width, numbers.Integral):
            raise TypeError(
                f"line_width must be an integer, not {type(line_width).__name__}"
            )
        minimum_width = prefix_width + position_width + 1
        if line_width < minimum_width:
            raise ValueError(
                f"line_width must be at least {minimum_width} (got {line_width})"
            )
        n = len(self.sequences)
        if n == 2:
            write_pattern = True
        else:
            write_pattern = False
        steps = np.diff(self.coordinates, 1)
        aligned = sum(steps != 0, 0) > 1
        # True for steps in which at least two sequences align, False if a gap
        names = []
        seqs = []
        indices = np.zeros(self.coordinates.shape, np.intp)
        for i, (seq, positions, row) in enumerate(
            zip(self.sequences, self.coordinates, indices)
        ):
            try:
                name = seq.id
                if name is None:
                    raise AttributeError
            except AttributeError:
                if n == 2:
                    if i == 0:
                        name = "target"
                    else:
                        name = "query"
                else:
                    name = ""
            else:
                name = name[: name_width - 1]
            name = name.ljust(name_width)
            names.append(name)
            try:
                seq = seq.seq  # SeqRecord confusion
            except AttributeError:
                pass
            start = min(positions)
            end = max(positions)
            seq = seq[start:end]
            aligned_steps = steps[i, aligned]
            if len(aligned_steps) == 0:
                aligned_steps = steps[i]
            if sum(aligned_steps > 0) >= sum(aligned_steps < 0):
                start = min(positions)
                row[:] = positions - start
            else:
                steps[i, :] = -steps[i, :]
                seq = reverse_complement(seq)
                end = max(positions)
                row[:] = end - positions
            if isinstance(seq, str):
                if not seq.isascii():
                    return self._format_unicode(matrix)
            elif isinstance(seq, (Seq, MutableSeq)):
                try:
                    seq = bytes(seq)
                except UndefinedSequenceError:
                    s = bytearray(b"?" * (end - start))
                    for start, end in seq.defined_ranges:
                        s[start:end] = bytes(seq[start:end])
                    seq = s
                seq = seq.decode()
            else:
                return self._format_generalized(matrix)
            seqs.append(seq)
        minstep = steps.min(0)
        maxstep = steps.max(0)
        steps = np.where(-minstep > maxstep, minstep, maxstep)
        for i, row in enumerate(indices):
            row_steps = np.diff(row)
            row_aligned = (row_steps > 0) & aligned
            row_steps = row_steps[row_aligned]
            aligned_steps = steps[row_aligned]
            if (row_steps == aligned_steps).all():
                pass
            elif (3 * row_steps == aligned_steps).all():
                row[:] *= 3
                seqs[i] = "  ".join(seqs[i]) + "  "
                write_pattern = False
            else:
                raise ValueError("Inconsistent coordinates")
        lines = []
        steps = indices[:, 1:] - indices[:, :-1]
        minstep = steps.min(0)
        maxstep = steps.max(0)
        steps = np.where(-minstep > maxstep, minstep, maxstep)
        for name, seq, positions, row in zip(names, seqs, self.coordinates, indices):
            start = positions[0]
            column = line_width
            start_index = row[0]
            for step, end, end_index in zip(steps, positions[1:], row[1:]):
                if step < 0:
                    if prefix_width + position_width < column:
                        position_text = str(start)
                        offset = position_width - len(position_text) - 1
                        if offset < 0:
                            lines[-1] += " .." + position_text[-offset + 3 :]
                        else:
                            lines[-1] += " " + position_text
                    column = line_width
                    start = end
                    start_index = end_index
                    continue
                elif end_index == start_index:
                    s = "-" * step
                else:
                    s = seq[start_index:end_index]
                segment_start = start
                segment_start_index = start_index
                # Index into s instead of slicing off what has been written,
                # which would copy the rest of a long segment for every line.
                written = 0
                while column + len(s) - written >= line_width:
                    rest = line_width - column
                    if rest > 0:
                        lines[-1] += s[written : written + rest]
                        written += rest
                        if start != end:
                            if (end_index - segment_start_index) == abs(
                                end - segment_start
                            ):
                                step = rest
                                if start < end:
                                    start += step
                                else:
                                    start -= step
                            else:
                                # protein to dna alignment; count the
                                # residues from the start of the segment,
                                # rounding a partial codon up, so that the
                                # rounding does not accumulate over lines:
                                columns = start_index + rest - segment_start_index
                                step = -(columns // -3)
                                if segment_start < end:
                                    start = segment_start + step
                                else:
                                    start = segment_start - step
                        start_index += rest
                    line = name
                    position_text = str(start)
                    offset = position_width - len(position_text) - 1
                    if offset < 0:
                        line += " .." + position_text[-offset + 3 :]
                    else:
                        line += " " * offset + position_text
                    line += " "
                    lines.append(line)
                    column = name_width + position_width
                lines[-1] += s[written:]
                if start_index != end_index:
                    start_index = end_index
                    start = end
                column += len(s) - written
        if write_pattern is True:
            dash = "-"
            position = 0
            m = len(lines) // 2
            lines1 = lines[:m]
            lines2 = lines[m:]
            pattern_lines = []
            for line1, line2 in zip(lines1, lines2):
                aligned_seq1 = line1[name_width + position_width :]
                aligned_seq2 = line2[name_width + position_width :]
                pattern = ""
                for c1, c2 in zip(aligned_seq1, aligned_seq2):
                    if c1 == c2:
                        if c1 == " ":
                            break
                        c = "|"
                    elif c1 == dash or c2 == dash:
                        c = "-"
                    else:
                        c = "."
                        if matrix is not None and c1 != " " and c2 != " ":
                            c1u, c2u = c1.upper(), c2.upper()
                            if matrix[c1u, c2u] > 0:
                                c = ":"
                    pattern += c
                pattern_line = "          %9d %s" % (position, pattern)
                pattern_lines.append(pattern_line)
                position += len(pattern)
            final_position_width = len(str(max(max(self.coordinates[:, -1]), position)))
            if column + final_position_width <= line_width:
                if prefix_width + position_width < column:
                    fmt = f" %{final_position_width}d"
                    lines1[-1] += fmt % self.coordinates[0, -1]
                    lines2[-1] += fmt % self.coordinates[1, -1]
                    pattern_lines[-1] += fmt % position
            else:
                name1, name2 = names
                fmt = "%s%9d"
                line = name1 + format(self.coordinates[0, -1], "9d")
                lines1.append(line)
                line = fmt % ("          ", position)
                pattern_lines.append(line)
                line = fmt % (name2, self.coordinates[1, -1])
                lines2.append(line)
                lines.append("")
            return "\n".join(
                f"{line1}\n{pattern_line}\n{line2}\n"
                for (line1, line2, pattern_line) in zip(lines1, lines2, pattern_lines)
            )
        else:
            m = len(lines) // n
            final_position_width = len(str(max(self.coordinates[:, -1])))
            if column + final_position_width < line_width:
                if prefix_width + position_width < column:
                    fmt = f" %{final_position_width}d"
                    for i in range(n):
                        lines[m - 1 + i * m] += fmt % self.coordinates[i, -1]
                blocks = ["\n".join(lines[j::m]) + "\n" for j in range(m)]
            else:
                blocks = ["\n".join(lines[j::m]) + "\n" for j in range(m)]
                lines = []
                fmt = "%s%9d"
                for i in range(n):
                    line = names[i] + format(self.coordinates[i, -1], "9d")
                    lines.append(line)
                block = "\n".join(lines) + "\n"
                blocks.append(block)
            return "\n".join(blocks)

    def _format_unicode(self, matrix=None):
        """Return default string representation (PRIVATE).

        Helper for self.format().

        Arguments:
         - matrix  - Optional; default=None
                     A substitution matrix (typically from the
                     `Bio.Align.substitution_matrices` submodule)
                     used to mark positive matches (:) in the alignment string
                     when two different residues have a positive score.
        """
        seqs = []
        names = []
        coordinates = self.coordinates.copy()
        for seq, row in zip(self.sequences, coordinates):
            seq = self._convert_sequence_string(seq)
            if seq is None:
                return self._format_generalized(matrix)
            if row[0] > row[-1]:  # mapped to reverse strand
                row[:] = len(seq) - row[:]
                seq = reverse_complement(seq)
            seqs.append(seq)
            try:
                name = seq.id
            except AttributeError:
                if len(self.sequences) == 2:
                    if len(names) == 0:
                        name = "target"
                    else:
                        name = "query"
                else:
                    name = ""
            else:
                name = name[:9]
            name = name.ljust(10)
            names.append(name)
        steps = np.diff(coordinates, 1).max(0)
        aligned_seqs = []
        for row, seq in zip(coordinates, seqs):
            aligned_seq = ""
            start = row[0]
            for step, end in zip(steps, row[1:]):
                if end == start:
                    aligned_seq += "-" * step
                else:
                    aligned_seq += seq[start:end]
                start = end
            aligned_seqs.append(aligned_seq)
        if len(seqs) > 2:
            return "\n".join(aligned_seqs) + "\n"
        aligned_seq1, aligned_seq2 = aligned_seqs
        pattern = ""
        for c1, c2 in zip(aligned_seq1, aligned_seq2):
            if c1 == c2:
                c = "|"
            elif c1 == "-" or c2 == "-":
                c = "-"
            else:
                c = "."
                if matrix is not None and c1 != " " and c2 != " ":
                    c1u, c2u = c1.upper(), c2.upper()
                    if matrix[c1u, c2u] > 0:
                        c = ":"
            pattern += c
        return f"{aligned_seq1}\n{pattern}\n{aligned_seq2}\n"

    def _format_generalized(self, matrix=None):
        """Return generalized string representation (PRIVATE).

        Helper for self._format_pretty().

        Arguments:
         - matrix  - Optional; default=None
                     A substitution matrix (typically from the
                     `Bio.Align.substitution_matrices` submodule)
                     used to mark positive matches (:) in the alignment string
                     when two different residues have a positive score.
        """
        seq1, seq2 = self.sequences
        aligned_seq1 = []
        aligned_seq2 = []
        pattern = []
        end1, end2 = self.coordinates[:, 0]
        if end1 > 0 or end2 > 0:
            if end1 <= end2:
                for c2 in seq2[: end2 - end1]:
                    s2 = str(c2)
                    s1 = " " * len(s2)
                    aligned_seq1.append(s1)
                    aligned_seq2.append(s2)
                    pattern.append(s1)
            else:  # end1 > end2
                for c1 in seq1[: end1 - end2]:
                    s1 = str(c1)
                    s2 = " " * len(s1)
                    aligned_seq1.append(s1)
                    aligned_seq2.append(s2)
                    pattern.append(s2)
        start1 = end1
        start2 = end2
        for end1, end2 in self.coordinates[:, 1:].transpose():
            if end1 == start1:
                for c2 in seq2[start2:end2]:
                    s2 = str(c2)
                    s1 = "-" * len(s2)
                    aligned_seq1.append(s1)
                    aligned_seq2.append(s2)
                    pattern.append(s1)
                start2 = end2
            elif end2 == start2:
                for c1 in seq1[start1:end1]:
                    s1 = str(c1)
                    s2 = "-" * len(s1)
                    aligned_seq1.append(s1)
                    aligned_seq2.append(s2)
                    pattern.append(s2)
                start1 = end1
            else:
                t1 = seq1[start1:end1]
                t2 = seq2[start2:end2]
                if len(t1) != len(t2):
                    raise ValueError("Unequal step sizes in alignment")
                for c1, c2 in zip(t1, t2):
                    s1 = str(c1)
                    s2 = str(c2)
                    m1 = len(s1)
                    m2 = len(s2)
                    if c1 == c2:
                        p = "|"
                    else:
                        p = "."
                        if matrix is not None:
                            c1u, c2u = c1.upper(), c2.upper()
                            if matrix[c1u, c2u] > 0:
                                p = ":"
                    if m1 < m2:
                        space = (m2 - m1) * " "
                        s1 += space
                        pattern.append(p * m1 + space)
                    elif m1 > m2:
                        space = (m1 - m2) * " "
                        s2 += space
                        pattern.append(p * m2 + space)
                    else:
                        pattern.append(p * m1)
                    aligned_seq1.append(s1)
                    aligned_seq2.append(s2)
                start1 = end1
                start2 = end2
        aligned_seq1 = " ".join(aligned_seq1)
        aligned_seq2 = " ".join(aligned_seq2)
        pattern = " ".join(pattern)
        return f"{aligned_seq1}\n{pattern}\n{aligned_seq2}\n"

    def __str__(self):
        """Return a human-readable string representation of the alignment.

        For sequence alignments, each line has at most 80 columns.
        The first 10 columns show the (possibly truncated) sequence name,
        which may be the id attribute of a SeqRecord, or otherwise 'target'
        or 'query' for pairwise alignments.
        The next 10 columns show the sequence coordinate, using zero-based
        counting as usual in Python.
        The remaining 60 columns shown the sequence, using dashes to represent
        gaps.
        At the end of the alignment, the end coordinates are shown on the right
        of the sequence, again in zero-based coordinates.

        Pairwise alignments have an additional line between the two sequences
        showing whether the sequences match ('|') or mismatch ('.'), or if
        there is a gap ('-').
        The coordinates shown for this line are the column indices, which can
        be useful when extracting a subalignment.

        For example,

        >>> from Bio.Align import PairwiseAligner
        >>> aligner = PairwiseAligner()

        >>> seqA = "TTAACCCCATTTG"
        >>> seqB = "AAGCCCCTTT"
        >>> seqC = "AAAGGGGCTT"

        >>> alignments = aligner.align(seqA, seqB)
        >>> len(alignments)
        3
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 TTAACCCCATTTG 13
                          0 .-|.||||-|||- 13
        query             0 A-AGCCCC-TTT- 10
        <BLANKLINE>
        >>> alignment = alignments[1]
        >>> print(alignment)
        target            0 TTAACCCCATTTG 13
                          0 -.|.||||-|||- 13
        query             0 -AAGCCCC-TTT- 10
        <BLANKLINE>
        >>> alignment = alignments[2]
        >>> print(alignment)
        target            0 TTAACCCCATTTG 13
                          0 --||.|||.|||- 13
        query             0 --AAGCCCCTTT- 10
        <BLANKLINE>

        Note that seqC is the reverse complement of seqB. Aligning it to the
        reverse strand gives the same alignment, but the query coordinates are
        switched:

        >>> alignments = aligner.align(seqA, seqC, strand="-")
        >>> len(alignments)
        3
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 TTAACCCCATTTG 13
                          0 .-|.||||-|||- 13
        query            10 A-AGCCCC-TTT-  0
        <BLANKLINE>
        >>> alignment = alignments[1]
        >>> print(alignment)
        target            0 TTAACCCCATTTG 13
                          0 -.|.||||-|||- 13
        query            10 -AAGCCCC-TTT-  0
        <BLANKLINE>
        >>> alignment = alignments[2]
        >>> print(alignment)
        target            0 TTAACCCCATTTG 13
                          0 --||.|||.|||- 13
        query            10 --AAGCCCCTTT-  0
        <BLANKLINE>

        """
        return self.format()

    def __repr__(self):
        """Return a representation of the alignment, including its shape.

        The representation cannot be used with eval() to recreate the object,
        which is usually possible with simple python objects.  For example:

        <Alignment object (2 rows x 14 columns) at 0x10403d850>

        The hex string is the memory address of the object and can be used to
        distinguish different Alignment objects.  See help(id) for more
        information.

        >>> import numpy as np
        >>> from Bio.Align import Alignment
        >>> alignment = Alignment(("ACCGT", "ACGT"),
        ...                       coordinates = np.array([[0, 2, 3, 5],
        ...                                               [0, 2, 2, 4],
        ...                                              ]))
        >>> print(alignment)
        target            0 ACCGT 5
                          0 ||-|| 5
        query             0 AC-GT 4
        <BLANKLINE>
        >>> alignment  # doctest:+ELLIPSIS
        <Alignment object (2 rows x 5 columns) at 0x...>
        """
        if self.coordinates is None:
            return f"<{self.__class__.__name__} object at 0x{id(self):x}>"
        n, m = self.shape
        return "<%s object (%i rows x %i columns) at 0x%x>" % (
            self.__class__.__name__,
            n,
            m,
            id(self),
        )

    def __len__(self):
        """Return the number of sequences in the alignment."""
        return len(self.sequences)

    @property
    def length(self):
        """Return the alignment length, i.e. the number of columns when printed..

        The alignment length is the number of columns in the alignment when it
        is printed, and is equal to the sum of the number of matches, number of
        mismatches, and the total length of gaps in the target and query.
        Sequence sections beyond the aligned segment are not included in the
        number of columns.

        For example,

        >>> from Bio import Align
        >>> aligner = Align.PairwiseAligner()
        >>> aligner.mode = "global"
        >>> alignments = aligner.align("GACCTG", "CGATCG")
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 -GACCTG 6
                          0 -||.|-| 7
        query             0 CGATC-G 6
        <BLANKLINE>
        >>> alignment.length
        7
        >>> aligner.mode = "local"
        >>> alignments = aligner.align("GACCTG", "CGATCG")
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 GACC 4
                          0 ||.| 4
        query             1 GATC 5
        <BLANKLINE>
        >>> len(alignment)
        2
        >>> alignment.length
        4
        """
        n = len(self.coordinates)
        if n == 0:  # no sequences
            return 0
        if n > _SMALL_ROWS:
            steps, _ = self._strand_steps()
        else:
            steps = np.diff(self.coordinates, 1)
            aligned = sum(steps != 0, 0) > 1
            # True for steps in which at least two sequences align, False if a gap
            for i in range(n):
                row = steps[i, aligned]
                if (row >= 0).all():
                    pass
                elif (row <= 0).all():
                    steps[i, :] = -steps[i, :]
                else:
                    raise ValueError(f"Inconsistent steps in row {i}")
        gaps = steps.max(0)
        if not ((steps == gaps) | (steps <= 0)).all():
            raise ValueError("Unequal step sizes in alignment")
        return int(sum(gaps))

    @property
    def shape(self):
        """Return the shape of the alignment as a tuple of two integer values.

        The first integer value is the number of sequences in the alignment as
        returned by len(alignment), which is always 2 for pairwise alignments.

        The second integer value is the number of columns in the alignment when
        it is printed, and is equal to the sum of the number of matches, number
        of mismatches, and the total length of gaps in the target and query.
        Sequence sections beyond the aligned segment are not included in the
        number of columns.

        For example,

        >>> from Bio import Align
        >>> aligner = Align.PairwiseAligner()
        >>> aligner.mode = "global"
        >>> alignments = aligner.align("GACCTG", "CGATCG")
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 -GACCTG 6
                          0 -||.|-| 7
        query             0 CGATC-G 6
        <BLANKLINE>
        >>> len(alignment)
        2
        >>> alignment.shape
        (2, 7)
        >>> aligner.mode = "local"
        >>> alignments = aligner.align("GACCTG", "CGATCG")
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 GACC 4
                          0 ||.| 4
        query             1 GATC 5
        <BLANKLINE>
        >>> len(alignment)
        2
        >>> alignment.shape
        (2, 4)
        """
        n = len(self.coordinates)
        m = self.length
        return (n, m)

    @property
    def aligned(self):
        """Return the indices of subsequences aligned to each other.

        This property returns the start and end indices of subsequences
        in the target and query sequence that were aligned to each other.
        If the alignment between target (t) and query (q) consists of N
        chunks, you get two tuples of length N:

            (((t_start1, t_end1), (t_start2, t_end2), ..., (t_startN, t_endN)),
             ((q_start1, q_end1), (q_start2, q_end2), ..., (q_startN, q_endN)))

        For example,

        >>> from Bio import Align
        >>> aligner = Align.PairwiseAligner()
        >>> alignments = aligner.align("GAACT", "GAT")
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 GAACT 5
                          0 ||--| 5
        query             0 GA--T 3
        <BLANKLINE>
        >>> alignment.aligned
        array([[[0, 2],
                [4, 5]],
        <BLANKLINE>
               [[0, 2],
                [2, 3]]])
        >>> alignment = alignments[1]
        >>> print(alignment)
        target            0 GAACT 5
                          0 |-|-| 5
        query             0 G-A-T 3
        <BLANKLINE>
        >>> alignment.aligned
        array([[[0, 1],
                [2, 3],
                [4, 5]],
        <BLANKLINE>
               [[0, 1],
                [1, 2],
                [2, 3]]])

        Note that different alignments may have the same subsequences
        aligned to each other. In particular, this may occur if alignments
        differ from each other in terms of their gap placement only:

        >>> aligner.mismatch_score = -10
        >>> alignments = aligner.align("AAACAAA", "AAAGAAA")
        >>> len(alignments)
        2
        >>> print(alignments[0])
        target            0 AAAC-AAA 7
                          0 |||--||| 8
        query             0 AAA-GAAA 7
        <BLANKLINE>
        >>> alignments[0].aligned
        array([[[0, 3],
                [4, 7]],
        <BLANKLINE>
               [[0, 3],
                [4, 7]]])
        >>> print(alignments[1])
        target            0 AAA-CAAA 7
                          0 |||--||| 8
        query             0 AAAG-AAA 7
        <BLANKLINE>
        >>> alignments[1].aligned
        array([[[0, 3],
                [4, 7]],
        <BLANKLINE>
               [[0, 3],
                [4, 7]]])

        The property can be used to identify alignments that are identical
        to each other in terms of their aligned sequences.
        """
        if len(self.sequences) > 2:
            raise NotImplementedError(
                "aligned is currently implemented for pairwise alignments only"
            )
        coordinates = self.coordinates.copy()
        _, rcs = self._strand_steps()
        if rcs.any():
            for i in np.flatnonzero(rcs):
                coordinates[i, :] = len(self.sequences[i]) - coordinates[i, :]
        coordinates = coordinates.transpose()
        steps = np.diff(coordinates, axis=0)
        steps = abs(steps).min(1)
        indices = np.flatnonzero(steps)
        starts = coordinates[indices, :]
        ends = coordinates[indices + 1, :]
        segments = np.stack([starts, ends], axis=0).transpose()
        if rcs.any():
            for i in np.flatnonzero(rcs):
                segments[i, :] = len(self.sequences[i]) - segments[i, :]
        return segments

    @property
    def indices(self):
        """Return the sequence index of each lettter in the alignment.

        This property returns a 2D NumPy array with the sequence index of each
        letter in the alignment. Gaps are indicated by -1.  The array has the
        same number of rows and columns as the alignment, as given by
        `self.shape`.

        For example,

        >>> from Bio import Align
        >>> aligner = Align.PairwiseAligner()
        >>> aligner.mode = "local"

        >>> alignments = aligner.align("GAACTGG", "AATG")
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            1 AACTG 6
                          0 ||-|| 5
        query             0 AA-TG 4
        <BLANKLINE>
        >>> alignment.indices
        array([[ 1,  2,  3,  4,  5],
               [ 0,  1, -1,  2,  3]])
        >>> alignment = alignments[1]
        >>> print(alignment)
        target            2 ACTG 6
                          0 |.|| 4
        query             0 AATG 4
        <BLANKLINE>
        >>> alignment.indices
        array([[2, 3, 4, 5],
               [0, 1, 2, 3]])

        >>> alignments = aligner.align("GAACTGG", "CATT", strand="-")
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            1 AACTG 6
                          0 ||-|| 5
        query             4 AA-TG 0
        <BLANKLINE>
        >>> alignment.indices
        array([[ 1,  2,  3,  4,  5],
               [ 3,  2, -1,  1,  0]])
        >>> alignment = alignments[1]
        >>> print(alignment)
        target            2 ACTG 6
                          0 |.|| 4
        query             4 AATG 0
        <BLANKLINE>
        >>> alignment.indices
        array([[2, 3, 4, 5],
               [3, 2, 1, 0]])

        """
        a = np.full(self.shape, -1, int)
        coordinates = self.coordinates
        n, m = coordinates.shape
        steps, rcs = self._strand_steps()
        if (
            a.size > _SMALL_LETTERS
            and _vectorizable(coordinates)
            and _forward_steps(steps)
        ):
            # Write each row straight into the output, a chunk of columns at
            # a time, so memory stays at the size of the output.
            gaps = steps.max(0).astype(np.intp)
            for row, row_steps, start, rc in zip(a, steps, coordinates[:, 0], rcs):
                start = int(start)
                for begin, end, mask, offset, count in _row_chunks(row_steps, gaps):
                    if rc:
                        first = start - 1 - offset
                        row[begin:end][mask] = np.arange(first, first - count, -1)
                    else:
                        first = start + offset
                        row[begin:end][mask] = np.arange(first, first + count)
            return a
        i = 0
        j = 0
        ends = coordinates[:, 0]
        for k in range(1, m):
            starts = ends
            ends = coordinates[:, k]
            for row, start, end, rc in zip(a, starts, ends, rcs):
                if rc == False and start < end:  # noqa: E712
                    j = i + end - start
                    row[i:j] = range(start, end)
                elif rc == True and start > end:  # noqa: E712
                    j = i + start - end
                    row[i:j] = range(start - 1, end - 1, -1)
            i = j
        return a

    @property
    def inverse_indices(self):
        """Return the alignment column index for each letter in each sequence.

        This property returns a list of 1D NumPy arrays; the number of arrays
        is equal to the number of aligned sequences, and the length of each
        array is equal to the length of the corresponding sequence. For each
        letter in each sequence, the array contains the corresponding column
        index in the alignment. Letters not included in the alignment are
        indicated by -1.

        This requires the full length of each sequence. If the length of a
        sequence is unknown, a ValueError is raised. This happens, for
        example, for alignments read from a BED file (which stores a
        placeholder length for the target) or from a SAM file without @SQ
        header lines.

        For example,

        >>> from Bio import Align
        >>> aligner = Align.PairwiseAligner()
        >>> aligner.mode = "local"

        >>> alignments = aligner.align("GAACTGG", "AATG")
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            1 AACTG 6
                          0 ||-|| 5
        query             0 AA-TG 4
        <BLANKLINE>
        >>> alignment.inverse_indices
        [array([-1,  0,  1,  2,  3,  4, -1]), array([0, 1, 3, 4])]
        >>> alignment = alignments[1]
        >>> print(alignment)
        target            2 ACTG 6
                          0 |.|| 4
        query             0 AATG 4
        <BLANKLINE>
        >>> alignment.inverse_indices
        [array([-1, -1,  0,  1,  2,  3, -1]), array([0, 1, 2, 3])]
        >>> alignments = aligner.align("GAACTGG", "CATT", strand="-")
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            1 AACTG 6
                          0 ||-|| 5
        query             4 AA-TG 0
        <BLANKLINE>
        >>> alignment.inverse_indices
        [array([-1,  0,  1,  2,  3,  4, -1]), array([4, 3, 1, 0])]
        >>> alignment = alignments[1]
        >>> print(alignment)
        target            2 ACTG 6
                          0 |.|| 4
        query             4 AATG 0
        <BLANKLINE>
        >>> alignment.inverse_indices
        [array([-1, -1,  0,  1,  2,  3, -1]), array([3, 2, 1, 0])]

        """
        lengths = [len(sequence) for sequence in self.sequences]
        # sys.maxsize is a placeholder length, set for example by the BED
        # parser; the SAM parser gives a target read without @SQ headers as a
        # SeqRecord with no sequence, of length 0.
        if sys.maxsize in lengths or any(
            isinstance(sequence, SeqRecord) and sequence.seq is None
            for sequence in self.sequences
        ):
            raise ValueError(
                "inverse_indices needs the full sequence lengths, but the "
                "length of a sequence is unknown (for example, because the "
                "alignment was read from a BED file, or from a SAM file "
                "without @SQ headers)"
            )
        a = [np.full(length, -1, int) for length in lengths]
        coordinates = self.coordinates
        n, m = coordinates.shape
        steps, rcs = self._strand_steps()
        if n == 0 or steps.shape[1] == 0:
            return a
        gaps = steps.max(0)
        if (
            sum(lengths) > _SMALL_LETTERS
            and _vectorizable(coordinates)
            # Coordinates outside the sequence take the loop below, which
            # clips them the way slicing does.
            and all(
                0 <= int(row.min()) and int(row.max()) <= length
                for row, length in zip(coordinates, lengths)
            )
            and _equal_steps(steps, gaps)
            and _forward_steps(steps)
        ):
            # Fill each row from the blocks in which it has letters. Rows
            # with up to _COLUMN_CHUNK letters are filled a batch of rows at
            # a time, longer rows a chunk of letters at a time, so memory
            # stays at the size of the output.
            gaps = gaps.astype(np.intp)
            column_starts = np.cumsum(gaps) - gaps
            views = []  # the letters of each row in alignment order
            for row, start, end, rc in zip(
                a, coordinates[:, 0].tolist(), coordinates[:, -1].tolist(), rcs
            ):
                views.append(row[end:start][::-1] if rc else row[start:end])
            short = [i for i, view in enumerate(views) if len(view) <= _COLUMN_CHUNK]
            # rows per batch, so that a batch has at most 2**16 cells
            batch = max(1, (1 << 16) // max(1, len(gaps)))
            group = []
            size = 0
            for i in short + [None]:
                if i is not None and len(group) < batch:
                    if size + len(views[i]) <= _COLUMN_CHUNK or not group:
                        group.append(i)
                        size += len(views[i])
                        continue
                if group:
                    # column of each letter = its index in the batch + the
                    # shift of its block
                    _, blocks = np.nonzero(steps[group] > 0)
                    widths = gaps[blocks]
                    shifts = column_starts[blocks] - (np.cumsum(widths) - widths)
                    columns = np.repeat(shifts, widths)
                    columns += np.arange(len(columns))
                    offset = 0
                    for j in group:
                        view = views[j]
                        view[:] = columns[offset : offset + len(view)]
                        offset += len(view)
                if i is not None:
                    group = [i]
                    size = len(views[i])
            for row_steps, row in zip(steps, views):
                if len(row) <= _COLUMN_CHUNK:
                    continue
                blocks = np.flatnonzero(row_steps > 0)
                widths = gaps[blocks]
                letter_ends = np.cumsum(widths)
                # column of each letter = letter index + shift of its block
                shifts = column_starts[blocks] - (letter_ends - widths)
                for begin in range(0, len(row), _COLUMN_CHUNK):
                    letters = np.arange(begin, min(begin + _COLUMN_CHUNK, len(row)))
                    block = np.searchsorted(letter_ends, letters, side="right")
                    row[begin : begin + len(letters)] = letters + shifts[block]
            return a
        i = 0
        j = 0
        for k in range(m - 1):
            starts = coordinates[:, k]
            ends = coordinates[:, k + 1]
            for row, start, end, rc in zip(a, starts, ends, rcs):
                if rc == False and start < end:  # noqa: E712
                    j = i + end - start
                    row[start:end] = range(i, j)
                elif rc == True and start > end:  # noqa: E712
                    j = i + start - end
                    if end > 0:
                        row[start - 1 : end - 1 : -1] = range(i, j)
                    elif start > 0:
                        row[start - 1 :: -1] = range(i, j)
            i = j
        return a

    def sort(self, key=None, reverse=False):
        """Sort the sequences of the alignment in place.

        By default, this sorts the sequences alphabetically using their id
        attribute if available, or by their sequence contents otherwise.
        For example,

        >>> from Bio.Align import PairwiseAligner
        >>> aligner = PairwiseAligner()
        >>> aligner.gap_score = -1
        >>> alignments = aligner.align("AATAA", "AAGAA")
        >>> len(alignments)
        1
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 AATAA 5
                          0 ||.|| 5
        query             0 AAGAA 5
        <BLANKLINE>
        >>> alignment.sort()
        >>> print(alignment)
        target            0 AAGAA 5
                          0 ||.|| 5
        query             0 AATAA 5
        <BLANKLINE>

        Alternatively, a key function can be supplied that maps each sequence
        to a sort value.  For example, you could sort on the GC content of each
        sequence.

        >>> from Bio.SeqUtils import gc_fraction
        >>> alignment.sort(key=gc_fraction)
        >>> print(alignment)
        target            0 AATAA 5
                          0 ||.|| 5
        query             0 AAGAA 5
        <BLANKLINE>

        You can reverse the sort order by passing `reverse=True`:

        >>> alignment.sort(key=gc_fraction, reverse=True)
        >>> print(alignment)
        target            0 AAGAA 5
                          0 ||.|| 5
        query             0 AATAA 5
        <BLANKLINE>

        The sequences are now sorted by decreasing GC content value.
        """
        sequences = self.sequences
        if key is None:
            try:
                values = [sequence.id for sequence in sequences]
            except AttributeError:
                values = sequences
        else:
            values = [key(sequence) for sequence in sequences]
        indices = sorted(range(len(sequences)), key=values.__getitem__, reverse=reverse)
        self.sequences = [sequences[index] for index in indices]
        self.coordinates = self.coordinates.take(indices, 0)

    def map(self, alignment):
        r"""Map the alignment to self.target and return the resulting alignment.

        Here, self.query and alignment.target are the same sequence.

        A typical example is where self is the pairwise alignment between a
        chromosome and a transcript, the argument is the pairwise alignment
        between the transcript and a sequence (e.g., as obtained by RNA-seq),
        and we want to find the alignment of the sequence to the chromosome:

        >>> from Bio import Align
        >>> aligner = Align.PairwiseAligner()
        >>> aligner.mode = 'local'
        >>> aligner.open_gap_score = -1
        >>> aligner.extend_gap_score = 0
        >>> chromosome = "AAAAAAAACCCCCCCAAAAAAAAAAAGGGGGGAAAAAAAA"
        >>> transcript = "CCCCCCCGGGGGG"
        >>> alignments1 = aligner.align(chromosome, transcript)
        >>> len(alignments1)
        1
        >>> alignment1 = alignments1[0]
        >>> print(alignment1)
        target            8 CCCCCCCAAAAAAAAAAAGGGGGG 32
                          0 |||||||-----------|||||| 24
        query             0 CCCCCCC-----------GGGGGG 13
        <BLANKLINE>
        >>> sequence = "CCCCGGGG"
        >>> alignments2 = aligner.align(transcript, sequence)
        >>> len(alignments2)
        1
        >>> alignment2 = alignments2[0]
        >>> print(alignment2)
        target            3 CCCCGGGG 11
                          0 ||||||||  8
        query             0 CCCCGGGG  8
        <BLANKLINE>
        >>> alignment = alignment1.map(alignment2)
        >>> print(alignment)
        target           11 CCCCAAAAAAAAAAAGGGG 30
                          0 ||||-----------|||| 19
        query             0 CCCC-----------GGGG  8
        <BLANKLINE>
        >>> format(alignment, "psl")
        '8\t0\t0\t0\t0\t0\t1\t11\t+\tquery\t8\t0\t8\ttarget\t40\t11\t30\t2\t4,4,\t0,4,\t11,26,\n'

        Mapping the alignment does not depend on the sequence contents. If we
        delete the sequence contents, the same alignment is found in PSL format
        (though we obviously lose the ability to print the sequence alignment):

        >>> alignment1.target = Seq(None, len(alignment1.target))
        >>> alignment1.query = Seq(None, len(alignment1.query))
        >>> alignment2.target = Seq(None, len(alignment2.target))
        >>> alignment2.query = Seq(None, len(alignment2.query))
        >>> alignment = alignment1.map(alignment2)
        >>> format(alignment, "psl")
        '8\t0\t0\t0\t0\t0\t1\t11\t+\tquery\t8\t0\t8\ttarget\t40\t11\t30\t2\t4,4,\t0,4,\t11,26,\n'

        The map method can also be used to lift over an alignment between
        different genome assemblies. In this case, self is a DNA alignment
        between two genome assemblies, and the argument is an alignment of a
        transcript against one of the genome assemblies:

        >>> np.set_printoptions(threshold=5)  # print 5 array elements per row
        >>> chain = Align.read("Blat/panTro5ToPanTro6.over.chain", "chain")
        >>> chain.sequences[0].id
        'chr1'
        >>> len(chain.sequences[0].seq)
        228573443
        >>> chain.sequences[1].id
        'chr1'
        >>> len(chain.sequences[1].seq)
        224244399
        >>> print(chain.coordinates)
        [[122250000 122250400 122250400 ... 122909818 122909819 122909835]
         [111776384 111776784 111776785 ... 112019962 112019962 112019978]]

        showing that the range 122250000:122909835 of chr1 on chimpanzee genome
        assembly panTro5 aligns to range 111776384:112019978 of chr1 of
        chimpanzee genome assembly panTro6.

        >>> alignment = Align.read("Blat/est.panTro5.psl", "psl")
        >>> alignment.sequences[0].id
        'chr1'
        >>> len(alignment.sequences[0].seq)
        228573443
        >>> alignment.sequences[1].id
        'DC525629'
        >>> len(alignment.sequences[1].seq)
        407
        >>> print(alignment.coordinates)
        [[122835789 122835847 122840993 122841145 122907212 122907314]
         [       32        90        90       242       242       344]]

        This shows that nucleotide range 32:344 of expressed sequence tag
        DC525629 aligns to range 122835789:122907314 of chr1 of chimpanzee
        genome assembly panTro5.

        Note that the target sequence chain.sequences[0].seq and the target
        sequence alignment.sequences[0] have the same length:

        >>> len(chain.sequences[0].seq) == len(alignment.sequences[0].seq)
        True

        We swap the target and query of the chain such that the query of the
        chain corresponds to the target of alignment:

        >>> chain = chain[::-1]
        >>> chain.sequences[0].id
        'chr1'
        >>> len(chain.sequences[0].seq)
        224244399
        >>> chain.sequences[1].id
        'chr1'
        >>> len(chain.sequences[1].seq)
        228573443
        >>> print(chain.coordinates)
        [[111776384 111776784 111776785 ... 112019962 112019962 112019978]
         [122250000 122250400 122250400 ... 122909818 122909819 122909835]]

        Now we can get the coordinates of DC525629 against chimpanzee genome
        assembly panTro6 by calling map on the chain, with alignment as the
        argument:

        >>> lifted_alignment = chain.map(alignment)
        >>> lifted_alignment.sequences[0].id
        'chr1'
        >>> len(lifted_alignment.sequences[0].seq)
        224244399
        >>> lifted_alignment.sequences[1].id
        'DC525629'
        >>> len(lifted_alignment.sequences[1].seq)
        407
        >>> print(lifted_alignment.coordinates)
        [[111982717 111982775 111987921 111988073 112009200 112009302]
         [       32        90        90       242       242       344]]

        This shows that nucleotide range 32:344 of expressed sequence tag
        DC525629 aligns to range 111982717:112009302 of chr1 of chimpanzee
        genome assembly panTro6. Note that the genome span of DC525629 on
        chimpanzee genome assembly panTro5 is 122907314 - 122835789 = 71525 bp,
        while on panTro6 the genome span is 112009302 - 111982717 = 26585 bp.
        """
        alignment1, alignment2 = self, alignment
        if len(alignment1.query) != len(alignment2.target):
            raise ValueError(
                "length of alignment1 query sequence (%d) != length of alignment2 target sequence (%d)"
                % (len(alignment1.query), len(alignment2.target))
            )
        target = alignment1.target
        query = alignment2.query
        coordinates1 = alignment1.coordinates
        coordinates2 = alignment2.coordinates
        n1 = len(alignment1.query)
        n2 = len(alignment2.query)
        steps1 = np.diff(coordinates1, 1)
        row = np.prod(np.sign(steps1), 0)
        if (row >= 0).all():
            strand1 = "+"
        elif (row <= 0).all():
            strand1 = "-"
        else:
            raise ValueError("Inconsistent steps in the first alignment")
        steps2 = np.diff(coordinates2, 1)
        row = np.prod(np.sign(steps2), 0)
        if (row >= 0).all():
            strand2 = "+"
        elif (row <= 0).all():
            strand2 = "-"
        else:
            raise ValueError("Inconsistent steps in the second alignment")
        if strand1 == "+":
            if strand2 == "-":  # mapped to reverse strand
                coordinates2 = coordinates2.copy()
                coordinates2[1, :] = n2 - coordinates2[1, :]
        else:  # mapped to reverse strand
            coordinates1 = coordinates1.copy()
            coordinates1[1, :] = n1 - coordinates1[1, :]
            coordinates2 = coordinates2.copy()
            coordinates2[0, :] = n1 - coordinates2[0, ::-1]
            if strand2 == "+":
                coordinates2[1, :] = n2 - coordinates2[1, ::-1]
            else:  # mapped to reverse strand
                coordinates2[1, :] = coordinates2[1, ::-1]
        steps1 = np.diff(coordinates1, 1)
        gaps1 = steps1.max(0)
        if not ((steps1 == gaps1) | (steps1 <= 0)).all():
            raise ValueError("Unequal step sizes in first alignment")
        steps2 = np.diff(coordinates2, 1)
        gaps2 = steps2.max(0)
        if not ((steps2 == gaps2) | (steps2 <= 0)).all():
            raise ValueError("Unequal step sizes in second alignment")
        path = []
        tEnd, qEnd = sys.maxsize, sys.maxsize
        coordinates1 = iter(coordinates1.transpose())
        tStart1, qStart1 = sys.maxsize, sys.maxsize
        for tEnd1, qEnd1 in coordinates1:
            if tStart1 < tEnd1 and qStart1 < qEnd1:
                break
            tStart1, qStart1 = tEnd1, qEnd1
        tStart2, qStart2 = sys.maxsize, sys.maxsize
        for tEnd2, qEnd2 in coordinates2.transpose():
            while qStart2 < qEnd2 and tStart2 < tEnd2:
                while True:
                    if tStart2 < qStart1:
                        if tEnd2 < qStart1:
                            size = tEnd2 - tStart2
                        else:
                            size = qStart1 - tStart2
                        break
                    if tStart2 < qEnd1:
                        offset = tStart2 - qStart1
                        if tEnd2 < qEnd1:
                            size = tEnd2 - tStart2
                        else:
                            size = qEnd1 - tStart2
                        qStart = qStart2
                        tStart = tStart1 + offset
                        if tStart != tEnd or qStart != qEnd:
                            if tStart > tEnd and qStart > qEnd:
                                # adding a gap both in target and in query;
                                # add gap to target first:
                                path.append([tStart, qEnd])
                            path.append([tStart, qStart])
                        qEnd = qStart2 + size
                        tEnd = tStart + size
                        path.append([tEnd, qEnd])
                        break
                    tStart1, qStart1 = tEnd1, qEnd1
                    for tEnd1, qEnd1 in coordinates1:
                        if tStart1 < tEnd1 and qStart1 < qEnd1:
                            break
                        tStart1, qStart1 = tEnd1, qEnd1
                    else:
                        size = qEnd2 - qStart2
                        break
                qStart2 += size
                tStart2 += size
            tStart2, qStart2 = tEnd2, qEnd2
        coordinates = np.array(path, dtype=np.intp).transpose()
        if strand1 != strand2:
            coordinates[1, :] = n2 - coordinates[1, :]
        sequences = [target, query]
        alignment = Alignment(sequences, coordinates)
        return alignment

    def mapall(self, alignments):
        """Map each of the alignments to self, and return the mapped alignment."""
        factor = None
        alignments = list(alignments)
        for alignment in alignments:
            steps = np.diff(alignment.coordinates, 1)
            aligned = sum(steps != 0, 0) > 1
            steps = steps[:, aligned]
            step1, step2 = steps.sum(1)
            if step1 == step2:
                step = 1  # nucleotide-nucleotide or protein-protein alignment
            elif step1 == -step2:
                step = 1  # nucleotide-nucleotide alignment on reverse strand
            elif step2 == 3 * step1:
                step = 3  # protein-nucleotide alignment
            else:
                raise ValueError(f"unexpected steps {step1}, {step2}")
            if factor is None:
                factor = step
            elif factor != step:
                raise ValueError("inconsistent step sizes in alignments")
        steps = abs(self.coordinates[:, 1:] - self.coordinates[:, :-1]).max(0).clip(0)
        coordinates = np.empty((2, len(steps) + 1), np.intp)
        coordinates[0, 0] = 0
        coordinates[0, 1:] = factor * np.cumsum(steps)
        sequences = [Seq(None, length=coordinates[0, -1]), None]
        for i, alignment in enumerate(alignments):
            coordinates[1, :] = factor * self.coordinates[i, :]
            sequences[1] = Seq(None, length=coordinates[1, -1])
            alignment1 = Alignment(sequences, coordinates)
            coordinates2 = alignment.coordinates.copy()
            coordinates2[0, :] *= factor
            sequences2 = [sequences[1], alignment.sequences[1]]
            alignment2 = Alignment(sequences2, coordinates2)
            alignments[i] = alignment1.map(alignment2)
        coordinates = [[] for i in range(len(alignments))]
        done = False
        while done is False:
            done = True
            position = min(
                alignment.coordinates[0, 0]
                for alignment in alignments
                if alignment.coordinates.size
            )
            for i, alignment in enumerate(alignments):
                if alignment.coordinates.size == 0:
                    coordinates[i].append(coordinates[i][-1])
                elif alignment.coordinates[0, 0] == position:
                    coordinates[i].append(alignment.coordinates[1, 0])
                    alignment.coordinates = alignment.coordinates[:, 1:]
                    if alignment.coordinates.any():
                        done = False
                elif alignment.coordinates[0, 0] > position:
                    if len(coordinates[i]):
                        if alignment.coordinates[1, 0] > coordinates[i][-1]:
                            step = position - previous  # noqa: F821
                        else:
                            step = 0
                        coordinates[i].append(coordinates[i][-1] + step)
                    else:
                        coordinates[i].append(alignment.coordinates[1, 0])
                else:
                    raise Exception
            previous = position
        sequences = [alignment.sequences[1] for alignment in alignments]
        coordinates = np.array(coordinates, np.intp)
        alignment = Alignment(sequences, coordinates)
        return alignment

    @property
    def substitutions(self):
        """Return an Array with the number of substitutions of letters in the alignment.

        As an example, consider a sequence alignment of two RNA sequences:

        >>> from Bio.Align import PairwiseAligner
        >>> target = "ATACTTACCTGGCAGGGGAGATACCATGATCACGAAGGTGGTTTTCCCAGGGCGAGGCTTATCCATTGCACTCCGGATGTGCTGACCCCTGCGATTTCCCCAAATGTGGGAAACTCGACTGCATAATTTGTGGTAGTGGGGGACTGCGTTCGCGCTTTCCCCTG"  # human spliceosomal small nuclear RNA U1
        >>> query = "ATACTTACCTGACAGGGGAGGCACCATGATCACACAGGTGGTCCTCCCAGGGCGAGGCTCTTCCATTGCACTGCGGGAGGGTTGACCCCTGCGATTTCCCCAAATGTGGGAAACTCGACTGTATAATTTGTGGTAGTGGGGGACTGCGTTCGCGCTATCCCCCG"  # sea lamprey spliceosomal small RNA U1
        >>> aligner = PairwiseAligner()
        >>> aligner.gap_score = -10
        >>> alignments = aligner.align(target, query)
        >>> len(alignments)
        1
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 ATACTTACCTGGCAGGGGAGATACCATGATCACGAAGGTGGTTTTCCCAGGGCGAGGCTT
                          0 |||||||||||.||||||||..|||||||||||..|||||||..|||||||||||||||.
        query             0 ATACTTACCTGACAGGGGAGGCACCATGATCACACAGGTGGTCCTCCCAGGGCGAGGCTC
        <BLANKLINE>
        target           60 ATCCATTGCACTCCGGATGTGCTGACCCCTGCGATTTCCCCAAATGTGGGAAACTCGACT
                         60 .|||||||||||.|||..|.|.||||||||||||||||||||||||||||||||||||||
        query            60 TTCCATTGCACTGCGGGAGGGTTGACCCCTGCGATTTCCCCAAATGTGGGAAACTCGACT
        <BLANKLINE>
        target          120 GCATAATTTGTGGTAGTGGGGGACTGCGTTCGCGCTTTCCCCTG 164
                        120 |.||||||||||||||||||||||||||||||||||.|||||.| 164
        query           120 GTATAATTTGTGGTAGTGGGGGACTGCGTTCGCGCTATCCCCCG 164
        <BLANKLINE>
        >>> m = alignment.substitutions
        >>> print(m)
             A    C    G    T
        A 28.0  1.0  2.0  1.0
        C  0.0 39.0  1.0  2.0
        G  2.0  0.0 45.0  0.0
        T  2.0  5.0  1.0 35.0
        <BLANKLINE>

        Note that the matrix is not symmetric: rows correspond to the target
        sequence, and columns to the query sequence.  For example, the number
        of T's in the target sequence that are aligned to a C in the query
        sequence is

        >>> m['T', 'C']
        5.0

        and the number of C's in the query sequence tat are aligned to a T in
        the query sequence is

        >>> m['C', 'T']
        2.0

        For some applications (for example, to define a scoring matrix from
        the substitution matrix), a symmetric matrix may be preferred, which
        can be calculated as follows:

        >>> m += m.transpose()
        >>> m /= 2.0
        >>> print(m)
             A    C    G    T
        A 28.0  0.5  2.0  1.5
        C  0.5 39.0  0.5  3.5
        G  2.0  0.5 45.0  0.5
        T  1.5  3.5  0.5 35.0
        <BLANKLINE>

        The matrix is now symmetric, with counts divided equally on both sides
        of the diagonal:

        >>> m['C', 'T']
        3.5
        >>> m['T', 'C']
        3.5

        The total number of substitutions between T's and C's in the alignment
        is 3.5 + 3.5 = 7.
        """
        sequences, coordinates, steps = self._normalize_strands()
        letters = set()
        for sequence in sequences:
            try:
                seq = sequence.seq  # SeqRecord confusion
            except AttributeError:
                seq = sequence
            # Each set is made first and then added, as in the original loop,
            # so that letters iterates in the same order (which shows in the
            # error message if str and int letters cannot be sorted).
            if isinstance(seq, (Seq, MutableSeq)):
                try:
                    s = _letter_set(seq)
                except UndefinedSequenceError:
                    for start, end in seq.defined_ranges:
                        s = _letter_set(seq[start:end])
                        letters.update(s)
                else:
                    letters.update(s)
            else:
                try:
                    s = set(sequence)
                except UndefinedSequenceError:
                    for start, end in seq.defined_ranges:
                        s = set(seq[start:end])
                        letters.update(s)
                else:
                    letters.update(s)
        letters = "".join(sorted(letters))
        m = substitution_matrices.Array(letters, dims=2)
        n = len(sequences)
        if n < 2 or steps.shape[1] == 0:
            return m
        if (
            _vectorizable(coordinates)
            and _forward_steps(steps)
            and n * int(steps.max(0).sum()) > _SMALL_SUBSTITUTIONS
            and letters.isascii()
            and len(letters) > 0
            and _equal_steps(steps, steps.max(0))
        ):
            counts = self._fast_substitutions(sequences, coordinates, steps, letters)
            if counts is not None:
                m[:, :] = counts
                return m
        for i1 in range(n):
            sequence1 = sequences[i1]
            coordinates1 = coordinates[i1, :]
            for i2 in range(i1 + 1, n):
                sequence2 = sequences[i2]
                coordinates2 = coordinates[i2, :]
                start1, start2 = sys.maxsize, sys.maxsize
                for end1, end2 in zip(coordinates1, coordinates2):
                    if start1 < end1 and start2 < end2:  # aligned
                        segment1 = sequence1[start1:end1]
                        segment2 = sequence2[start2:end2]
                        if len(segment1) != len(segment2):
                            raise ValueError("Unequal step sizes in alignment")
                        for c1, c2 in zip(segment1, segment2):
                            m[c1, c2] += 1.0
                    start1, start2 = end1, end2
        return m

    @staticmethod
    def _fast_substitutions(sequences, coordinates, steps, letters):
        """Return the substitution counts as an array, or None for the loop.

        Arguments:
         - sequences   - the sequences, on the forward strand.
         - coordinates - their coordinates, on the forward strand.
         - steps       - the non-negative steps; each is 0 or the block width.
         - letters     - the sorted ASCII letters of the sequences.

        Only blocks in which at least two rows advance hold pairs, so each
        row's insertions are skipped. The other columns are read a chunk at a
        time as small letter codes, so memory stays at a few arrays of the
        chunk size. The counts are integers, so they are exact in any order.
        """
        n = len(sequences)
        k = len(letters)
        aligned = np.count_nonzero(steps, axis=0) > 1
        readers = []
        for sequence, row, row_steps in zip(sequences, coordinates, steps):
            # the blocks in which this row has letters but no other row does
            breaks = np.flatnonzero((row_steps > 0) & ~aligned)
            starts = np.empty(len(breaks) + 1, dtype=np.intp)
            starts[0] = row[0]
            starts[1:] = row[breaks + 1]
            ends = np.empty(len(breaks) + 1, dtype=np.intp)
            ends[:-1] = row[breaks]
            ends[-1] = row[-1]
            readers.append(_SegmentReader(sequence, starts, ends))
        blocks = np.flatnonzero(aligned)
        gaps = steps.max(0)[blocks].astype(np.intp)
        lut = np.full(256, -1, dtype=np.int8)
        lut[np.frombuffer(letters.encode("ascii"), dtype=np.uint8)] = np.arange(k)
        if n == 2:
            counts = np.zeros(k * k, dtype=np.int64)
        else:
            counts = np.zeros((k, k), dtype=np.float64)
            prefix = np.zeros((k, min(int(gaps.sum()), _COLUMN_CHUNK)))
            one_hot = np.zeros((min(int(gaps.sum()), _COLUMN_CHUNK), k))
        offsets = [0] * n
        for begin, end, first, last, widths in _column_chunks(gaps):
            width = end - begin
            chunk_blocks = blocks[first:last]
            rows = []
            for i, reader in enumerate(readers):
                active = steps[i, chunk_blocks] > 0
                count = int(widths[active].sum())
                raw = reader.read(offsets[i], count)
                if raw is None:
                    return None
                offsets[i] += count
                if count == width:
                    codes = lut[np.frombuffer(raw, dtype=np.uint8)]
                else:
                    codes = np.full(width, -1, dtype=np.int8)
                    if count:
                        mask = np.repeat(active, widths)
                        codes[mask] = lut[np.frombuffer(raw, dtype=np.uint8)]
                if n == 2:
                    rows.append(codes)
                    continue
                # Add the pairs of this row with the rows before it, by letter
                # of the earlier rows (prefix) and of this row (one_hot).
                columns = np.flatnonzero(codes >= 0)
                codes = codes[columns]
                if i > 0:
                    one_hot[columns, codes] = 1.0
                    counts += prefix[:, :width] @ one_hot[:width]
                    one_hot[columns, codes] = 0.0
                prefix[codes, columns] += 1.0
            if n == 2:
                valid = (rows[0] >= 0) & (rows[1] >= 0)
                pairs = rows[0][valid].astype(np.intp) * k + rows[1][valid]
                counts += np.bincount(pairs, minlength=k * k)
            else:
                prefix[:, :width] = 0.0
        if n == 2:
            counts = counts.reshape(k, k)
        return counts

    def counts(self, scoring=None):
        """Count the number of identities, mismatches, and gaps of an alignment.

        This method takes a single optional argument named scoring, which can be either None
        (default), a substitution matrix, a wildcard character, or a pairwise
        aligner object:

         - If the argument is a substitution matrix, (typically from the
           ``Bio.Align.substitution_matrices`` submodule), then use it to
           calculate the total substitution score for the alignment, as well as
           the number of positive matches.
         - If the argument is a single character, then it is interpreted as the
           wildcard character. This character is ignored in the calculation of
           the number of matches, mismatches, and positives.
         - If the argument is pairwise aligner object, then use it to set the
           wildcard character (if set) and also calculate the alignment score,
           the gap scores, and the total substitution score. If the aligner has
           an associated substitution matrix, then use it to calculate these
           scores, and also calculate the number of positive matches.

        >>> aligner = PairwiseAligner(mode='global', match_score=2, mismatch_score=-1)
        >>> for alignment in aligner.align("TACCG", "ACG"):
        ...     print("Score = %.1f:" % alignment.score)
        ...     c = alignment.counts()
        ...     print(f"{c.gaps} gaps, {c.identities} identities, {c.mismatches} mismatches")
        ...     print(alignment)
        ...
        Score = 4.0:
        2 gaps, 3 identities, 0 mismatches
        target            0 TACCG 5
                          0 -||-| 5
        query             0 -AC-G 3
        <BLANKLINE>
        Score = 4.0:
        2 gaps, 3 identities, 0 mismatches
        target            0 TACCG 5
                          0 -|-|| 5
        query             0 -A-CG 3
        <BLANKLINE>

        The counts are calculated by summing over all pairs of sequences in the
        alignment.

        An `AlignmentCounts` object has the following properties:

         - score                      - the alignment score (calculated only if the
                                        argument is a pairwise aligner, and set to None
                                        otherwise);
         - aligned                    - the number of letters aligned to each other in
                                        the alignment;
         - substitution_score         - the total substitution score of letters aligned
                                        to each other (calculated only if the argument
                                        is a pairwise aligner or a substitution matrix,
                                        and set to None otherwise);
         - identities                 - the number of identical letters in the
                                        alignment;
         - mismatches                 - the number of mismatched letters in the
                                        alignment;
         - positives                  - the number of aligned letters with a positive
                                        score (set to None if no substitution matrix is
                                        defined);
         - gap_score                  - the total gap score (calculated only if the
                                        argument is a pairwise aligner, and set to None
                                        otherwise);
         - gaps                       - the total gap length;
         - open_gaps                  - the number of gaps opened in the alignment;
         - extend_gaps                - the number of gap extensions in the alignment;
         - open_left_gaps             - the number of gaps opened on the left side of
                                        the alignment;
         - open_right_gaps            - the number of gaps opened on the right side of
                                        the alignment;
         - open_internal_gaps         - the number of gaps opened in the interior of the
                                        alignment;
         - extend_left_gaps           - the number of gap extensions on the left side of
                                        the alignment;
         - extend_right_gaps          - the number of gap extensions on the right side
                                        of the alignment;
         - extend_internal_gaps       - the number of gap extensions in the interior of
                                        the alignment;
         - open_left_insertions       - the number of insertion gaps opened on the left
                                        side of the alignment;
         - open_left_deletions        - the number of deletion gaps opened on the left
                                        side of the alignment;
         - open_right_insertions      - the number of insertion gaps opened on the right
                                        side of the alignment;
         - open_right_deletions       - the number of deletion gaps opened on the right
                                        side of the alignment;
         - open_internal_insertions   - the number of insertion gaps opened in the
                                        interior of the alignment;
         - open_internal_deletions    - the number of deletion gaps opened in the
                                        interior of the alignment;
         - extend_left_insertions     - the number of insertion gap extensions on the
                                        left side of the alignment;
         - extend_left_deletions      - the number of deletion gap extensions on the
                                        left side of the alignment;
         - extend_right_insertions    - the number of insertion gap extensions on the
                                        right side of the alignment;
         - extend_right_deletions     - the number of deletion gap extensions on the
                                        right side of the alignment;
         - extend_internal_insertions - the number of insertion gap extensions in the
                                        interior of the alignment;
         - extend_internal_deletions  - the number of deletion gap extensions in the
                                        interior of the alignment;
         - left_insertions            - the number of letters inserted on the left side
                                        of the alignment;
         - left_deletions             - the number of letters deleted on the left side
                                        of the alignment;
         - right_insertions           - the number of letters inserted on the right side
                                        of the alignment;
         - right_deletions            - the number of letters deleted on the right side
                                        of the alignment;
         - internal_insertions        - the number of letters inserted in the interior
                                        of the alignment;
         - internal_deletions         - the number of letters deleted in the interior of
                                        the alignment;
         - insertions                 - the total number of letters inserted;
         - deletions                  - the total number of letters deleted;
         - left_gaps                  - the total gap length on the left side of the
                                        alignment;
         - right_gaps                 - the total gap length on the right side of the
                                        alignment;
         - internal_gaps              - the total gap length in the interior of the
                                        alignment.
        """
        aligner = None
        wildcard = None
        substitution_matrix = None
        if isinstance(scoring, PairwiseAligner):
            aligner = scoring
            substitution_matrix = aligner.substitution_matrix
        elif isinstance(scoring, str):
            wildcard = scoring
        elif isinstance(scoring, (np.ndarray, substitution_matrices.Array)):
            substitution_matrix = scoring
        elif scoring is not None:
            raise ValueError(f"unexpected argument {scoring!r}")
        letters = []  # without a substitution matrix, list items other than letters
        codec = "utf-32-le" if sys.byteorder == "little" else "utf-32-be"
        n = len(self.sequences)
        sequences = [None] * n
        strands = np.zeros(n, bool)
        coordinates = self.coordinates.copy()
        steps = np.diff(coordinates, 1)
        aligned_flags = sum(steps != 0, 0) > 1
        # True for steps in which at least two sequences align, False if a gap
        for i, sequence in enumerate(self.sequences):
            aligned_steps = steps[i, aligned_flags]
            if sum(aligned_steps > 0) < sum(aligned_steps < 0):
                sequence = reverse_complement(sequence)
                coordinates[i, :] = len(sequence) - coordinates[i, :]
                strands[i] = True
            try:
                sequence = sequence.seq  # stupid SeqRecord
            except AttributeError:
                pass
            try:
                data = sequence._data
            except AttributeError:
                data = sequence
            if isinstance(data, (bytes, bytearray)):
                sequences[i] = data
            elif isinstance(data, str):
                sequences[i] = np.frombuffer(bytearray(data, codec), dtype="i")
            elif isinstance(data, SequenceDataAbstractBaseClass):
                sequences[i] = data
            elif isinstance(data, np.ndarray):
                # The C code reads the buffer of a one-dimensional, contiguous,
                # aligned array of int32 (or of int8 or uint8); it would compare
                # no letters at all in any other array, such as int64, a
                # strided view or an unaligned int32 array, so refuse those.
                if not (
                    data.ndim == 1
                    and data.dtype in (np.int32, np.int8, np.uint8)
                    and data.flags.c_contiguous
                    and data.flags.aligned
                ):
                    raise ValueError(
                        "a numpy array sequence must be one-dimensional, "
                        "C-contiguous, aligned and of dtype int32, int8 or uint8"
                    )
                sequences[i] = data
            elif data is None:
                sequences[i] = data
            else:
                try:
                    view = memoryview(data)
                except TypeError:
                    view = None
                if (
                    view is not None
                    and view.ndim == 1
                    and view.format in ("i", "l")
                    and view.itemsize == 4
                    and view.c_contiguous
                ):
                    # a contiguous array of int32, such as array.array("i"),
                    # as PairwiseAligner.score and .align take it; the C code
                    # asks for a contiguous buffer, so a strided view is
                    # mapped as a sequence instead
                    sequences[i] = data
                else:
                    sequences[i] = _map_letters(data, substitution_matrix, letters)
        if aligner is not None:
            return _alignmentcounts.AlignmentCounts(
                sequences, coordinates, strands, aligner
            )
        elif wildcard is not None:
            return _alignmentcounts.AlignmentCounts(
                sequences, coordinates, strands, wildcard
            )
        elif substitution_matrix is not None:
            return _alignmentcounts.AlignmentCounts(
                sequences, coordinates, strands, substitution_matrix
            )
        else:
            return _alignmentcounts.AlignmentCounts(sequences, coordinates, strands)

    def reverse_complement(self):
        """Reverse-complement the alignment and return it.

        >>> sequences = ["ATCG", "AAG", "ATC"]
        >>> coordinates = np.array([[0, 2, 3, 4], [0, 2, 2, 3], [0, 2, 3, 3]])
        >>> alignment = Alignment(sequences, coordinates)
        >>> print(alignment)
                          0 ATCG 4
                          0 AA-G 3
                          0 ATC- 3
        <BLANKLINE>
        >>> rc_alignment = alignment.reverse_complement()
        >>> print(rc_alignment)
                          0 CGAT 4
                          0 C-TT 3
                          0 -GAT 3
        <BLANKLINE>

        The attribute `column_annotations`, if present, is associated with the
        reverse-complemented alignment, with its values in reverse order.

        >>> alignment.column_annotations = {"score": [3, 2, 2, 2]}
        >>> rc_alignment = alignment.reverse_complement()
        >>> print(rc_alignment.column_annotations)
        {'score': [2, 2, 2, 3]}
        """
        sequences = [reverse_complement(sequence) for sequence in self.sequences]
        coordinates = np.array(
            [
                len(sequence) - row[::-1]
                for sequence, row in zip(sequences, self.coordinates)
            ],
            dtype=np.intp,
        )
        alignment = Alignment(sequences, coordinates)
        try:
            column_annotations = self.column_annotations
        except AttributeError:
            pass
        else:
            alignment.column_annotations = {}
            for key, value in column_annotations.items():
                if isinstance(value, np.ndarray):
                    value = value[::-1].copy()
                else:
                    value = value[::-1]
                alignment.column_annotations[key] = value
        return alignment


class AlignmentsAbstractBaseClass(ABC):
    """Abstract base class for sequence alignments.

    Most users will not need to use this class. It is used internally as a base
    class for the list-like Alignments class, and for the AlignmentIterator
    class in Bio.Align.interfaces, which itself is the abstract base class for
    the alignment parsers in Bio/Align/.
    """

    def __iter__(self):
        """Iterate over the alignments as Alignment objects.

        This method SHOULD NOT be overridden by any subclass.
        """
        self.rewind()
        return self

    @abstractmethod
    def __next__(self):
        """Return the next alignment."""

    @abstractmethod
    def rewind(self):
        """Rewind the iterator to let it loop over the alignments from the beginning."""

    @abstractmethod
    def __len__(self):
        """Return the number of alignments."""


class Alignments(AlignmentsAbstractBaseClass, list):  # noqa: D101
    def __init__(self, alignments=()):  # noqa: D107
        super().__init__(alignments)
        self._index = -1

    def __next__(self):
        index = self._index + 1
        try:
            item = self[index]
        except IndexError:
            raise StopIteration
        self._index = index
        return item

    def rewind(self):  # noqa: D102
        self._index = -1

    def __len__(self):
        return list.__len__(self)


class PairwiseAlignments(AlignmentsAbstractBaseClass):
    """Implements an iterator over pairwise alignments returned by the aligner.

    This class also supports indexing, which is fast for increasing indices,
    but may be slow for random access of a large number of alignments.

    Note that pairwise aligners can return an astronomical number of alignments,
    even for relatively short sequences, if they align poorly to each other. We
    therefore recommend to first check the number of alignments, accessible as
    len(alignments), which can be calculated quickly even if the number of
    alignments is very large. For long sequences aligned globally or locally
    with linear or affine gap scores, the score, len(alignments) and
    alignments[0] use little memory, but going past the first alignment builds
    the full traceback matrix, of about len(target) x len(query) bytes, twice
    that with affine gap scores.
    """

    def __init__(self, seqA, seqB, score, paths):
        """Initialize a new PairwiseAlignments object.

        Arguments:
         - seqA  - The first sequence, as a plain string, without gaps.
         - seqB  - The second sequence, as a plain string, without gaps.
         - score - The alignment score.
         - paths - An iterator over the paths in the traceback matrix;
                   each path defines one alignment.

        You would normally obtain a PairwiseAlignments object by calling
        aligner.align(seqA, seqB), where aligner is a PairwiseAligner object
        or a CodonAligner object.
        """
        self.sequences = [seqA, seqB]
        self.score = score
        self._paths = paths
        self._index = -1

    def __len__(self):
        return len(self._paths)

    def __repr__(self):
        try:
            length = len(self._paths)
        except OverflowError:
            length = f">{sys.maxsize} alignments"
        else:
            if length == 1:
                length = "1 alignment"
            else:
                length = f"{length} alignments"
        pointer = hex(id(self))
        score = format(self.score, "g")
        return f"<PairwiseAlignments object ({length}; score={score}) at {pointer}>"

    def __getitem__(self, index):
        if not isinstance(index, int):
            raise TypeError(f"index must be an integer, not {index.__class__.__name__}")
        if index < 0:
            index += len(self._paths)
        if index == self._index:
            return self._alignment
        if index < self._index:
            self._paths.reset()
            self._index = -1
        while True:
            try:
                alignment = next(self)
            except StopIteration:
                raise IndexError("index out of range") from None
            if self._index == index:
                break
        return alignment

    def __next__(self):
        path = next(self._paths)
        self._index += 1
        coordinates = np.array(path, dtype=np.intp)
        alignment = Alignment(self.sequences, coordinates)
        alignment.score = self.score
        self._alignment = alignment
        return alignment

    def rewind(self):  # noqa: D102
        self._paths.reset()
        self._index = -1


class PairwiseAligner(_pairwisealigner.PairwiseAligner):
    """Performs pairwise sequence alignment using dynamic programming.

    This provides functions to get global and local alignments between two
    sequences.  A global alignment finds the best concordance between all
    characters in two sequences.  A local alignment finds just the
    subsequences that align the best.

    To perform a pairwise sequence alignment, first create a PairwiseAligner
    object.  This object stores the match and mismatch scores, as well as the
    gap scores.  Typically, match scores are positive, while mismatch scores
    and gap scores are negative or zero.  By default, the match score is 1,
    and the mismatch and gap scores are zero.  Based on the values of the gap
    scores, a PairwiseAligner object automatically chooses the appropriate
    alignment algorithm (the Needleman-Wunsch, Smith-Waterman, Gotoh, or
    Waterman-Smith-Beyer global or local alignment algorithm, or the Fast
    Optimal Global Sequence Alignment Algorithm).

    The Fast Optimal Global Sequence Alignment Algorithm (FOGSAA) will never be
    automatically selected. If you wish to use FOGSAA, you must set the "mode"
    attribute to "fogsaa". As its name suggests, it only finds global
    alignments and cannot be used for local alignment. FOGSAA will raise a
    warning and may return incorrect results if the match score is less than
    the mismatch score or any gap score or if any gap score is greater than the
    mismatch score.

    Calling the "score" method on the aligner with two sequences as arguments
    will calculate the alignment score between the two sequences.
    Calling the "align" method on the aligner with two sequences as arguments
    will return a generator yielding the alignments between the two
    sequences.

    Some examples:

    >>> from Bio import Align
    >>> aligner = Align.PairwiseAligner()
    >>> alignments = aligner.align("TACCG", "ACG")
    >>> for alignment in sorted(alignments):
    ...     print("Score = %.1f:" % alignment.score)
    ...     print(alignment)
    ...
    Score = 1.0:
    target            0 TACCG 5
                      0 -|-|| 5
    query             0 -A-CG 3
    <BLANKLINE>
    Score = 1.0:
    target            0 TACCG 5
                      0 -||-| 5
    query             0 -AC-G 3
    <BLANKLINE>

    Specify the aligner mode as local to generate local alignments:

    >>> aligner.mode = 'local'
    >>> alignments = aligner.align("TACCG", "ACG")
    >>> for alignment in sorted(alignments):
    ...     print("Score = %.1f:" % alignment.score)
    ...     print(alignment)
    ...
    Score = 2.0:
    target            1 AC 3
                      0 || 2
    query             0 AC 2
    <BLANKLINE>
    Score = 2.0:
    target            3 CG 5
                      0 || 2
    query             1 CG 3
    <BLANKLINE>

    Do a global alignment.  Identical characters are given 2 points,
    1 point is deducted for each non-identical character.

    >>> aligner.mode = 'global'
    >>> aligner.match_score = 2
    >>> aligner.mismatch_score = -1
    >>> for alignment in aligner.align("TACCG", "ACG"):
    ...     print("Score = %.1f:" % alignment.score)
    ...     print(alignment)
    ...
    Score = 4.0:
    target            0 TACCG 5
                      0 -||-| 5
    query             0 -AC-G 3
    <BLANKLINE>
    Score = 4.0:
    target            0 TACCG 5
                      0 -|-|| 5
    query             0 -A-CG 3
    <BLANKLINE>

    Same as above, except now 0.5 points are deducted when opening a
    gap, and 0.1 points are deducted when extending it.

    >>> aligner.open_gap_score = -0.5
    >>> aligner.extend_gap_score = -0.1
    >>> aligner.end_gap_score = 0.0
    >>> for alignment in aligner.align("TACCG", "ACG"):
    ...     print("Score = %.1f:" % alignment.score)
    ...     print(alignment)
    ...
    Score = 5.5:
    target            0 TACCG 5
                      0 -|-|| 5
    query             0 -A-CG 3
    <BLANKLINE>
    Score = 5.5:
    target            0 TACCG 5
                      0 -||-| 5
    query             0 -AC-G 3
    <BLANKLINE>

    The alignment function can also use known matrices already included in
    Biopython:

    >>> from Bio.Align import substitution_matrices
    >>> aligner = Align.PairwiseAligner()
    >>> aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    >>> alignments = aligner.align("KEVLA", "EVL")
    >>> alignments = list(alignments)
    >>> print("Number of alignments: %d" % len(alignments))
    Number of alignments: 1
    >>> alignment = alignments[0]
    >>> print("Score = %.1f" % alignment.score)
    Score = 11.0
    >>> print(alignment)
    target            0 KEVLA 5
                      0 -|||- 5
    query             0 -EVL- 3
    <BLANKLINE>

    You can also set the value of attributes directly during construction
    of the PairwiseAligner object by providing them as keyword arguments:

    >>> aligner = Align.PairwiseAligner(mode='global', match_score=2, mismatch_score=-1)
    >>> for alignment in aligner.align("TACCG", "ACG"):
    ...     print("Score = %.1f:" % alignment.score)
    ...     print(alignment)
    ...
    Score = 4.0:
    target            0 TACCG 5
                      0 -||-| 5
    query             0 -AC-G 3
    <BLANKLINE>
    Score = 4.0:
    target            0 TACCG 5
                      0 -|-|| 5
    query             0 -A-CG 3
    <BLANKLINE>

    """

    codec = "utf-32-le" if sys.byteorder == "little" else "utf-32-be"

    def __init__(self, scoring=None, **kwargs):
        """Initialize a PairwiseAligner as specified by the keyword arguments.

        If scoring is None, use the default scoring scheme match = 1.0,
        mismatch = 0.0, gap score = -1.0.
        If scoring is "blastn", "megablast", or "blastp", use the default
        substitution matrix and gap scores for BLASTN, MEGABLAST, or BLASTP,
        respectively.

        Any further keyword arguments are set as attributes on the object.
        """
        super().__init__()
        if scoring is None:
            # use default values:
            # match = 1.0
            # mismatch = 0.0
            # gap_score = -1.0
            pass
        elif scoring == "blastn":
            self.substitution_matrix = substitution_matrices.load("BLASTN")
            self.open_gap_score = -7.0
            self.extend_gap_score = -2.0
        elif scoring == "megablast":
            self.substitution_matrix = substitution_matrices.load("MEGABLAST")
            self.open_gap_score = -2.5
            self.extend_gap_score = -2.5
        elif scoring == "blastp":
            self.substitution_matrix = substitution_matrices.load("BLASTP")
            self.open_gap_score = -12.0
            self.extend_gap_score = -1.0
        else:
            raise ValueError(f"Unknown scoring scheme '{scoring}'")
        for name, value in kwargs.items():
            if name == "m":
                match_score, mismatch_score = value
                self.match_score = match_score
                self.mismatch_score = mismatch_score
                continue
            elif name == "g":
                name = "gap_score"
            elif name == "i":
                try:
                    open_insertion_score, extend_insertion_score = value
                except TypeError:
                    name = "insertion_score"
                else:
                    self.open_insertion_score = open_insertion_score
                    self.extend_insertion_score = extend_insertion_score
                    continue
            elif name == "d":
                try:
                    open_deletion_score, extend_deletion_score = value
                except TypeError:
                    name = "deletion_score"
                else:
                    self.open_deletion_score = open_deletion_score
                    self.extend_deletion_score = extend_deletion_score
                    continue
            elif name == "o":
                try:
                    open_insertion_score, open_deletion_score = value
                except TypeError:
                    name = "open_gap_score"
                else:
                    self.open_insertion_score = open_insertion_score
                    self.open_deletion_score = open_deletion_score
                    continue
            elif name == "x":
                try:
                    extend_insertion_score, extend_deletion_score = value
                except TypeError:
                    name = "extend_gap_score"
                else:
                    self.extend_insertion_score = extend_insertion_score
                    self.extend_deletion_score = extend_deletion_score
                    continue
            elif name == "e":
                try:
                    end_insertion_score, end_deletion_score = value
                except TypeError:
                    name = "end_gap_score"
                else:
                    self.end_insertion_score = end_insertion_score
                    self.end_deletion_score = end_deletion_score
                    continue
            elif name == "s":
                name = "substitution_matrix"
            setattr(self, name, value)

    def __setattr__(self, key, value):
        if key not in dir(_pairwisealigner.PairwiseAligner):
            # To prevent confusion, don't allow users to create new attributes.
            # On CPython, __slots__ can be used for this, but currently
            # __slots__ does not behave the same way on PyPy at least.
            raise AttributeError(f"'PairwiseAligner' object has no attribute '{key}'")
        _pairwisealigner.PairwiseAligner.__setattr__(self, key, value)

    def _prepare_sequences(self, seqA, seqB, strand):
        """Return both sequences in the form the C code takes (PRIVATE).

        Both align and score use this, so that they accept the same inputs.
        With strand "-", seqB is reverse-complemented first.  The callers
        keep the original objects for the alignments they return.
        """
        letters = []  # without a substitution matrix, list items other than letters
        sA = self._convert_sequence(seqA, letters)
        if strand == "-":
            seqB = reverse_complement(seqB)
        sB = self._convert_sequence(seqB, letters)
        return sA, sB

    def _convert_sequence(self, sequence, letters):
        """Return one sequence in the form the C code takes (PRIVATE).

        The letters of a str, bytes, Seq, MutableSeq or SeqRecord become
        their code points.  An object supporting the buffer protocol, such
        as a NumPy array, is returned unchanged, and the C code checks it.
        The items of any other sequence, such as a list, are mapped by
        _map_letters, with the list letters collecting the items of both
        sequences that are not letters.
        """
        if isinstance(sequence, (bytes, Seq, MutableSeq, SeqRecord)):
            sequence = bytes(sequence)
            return np.frombuffer(sequence, dtype=np.uint8).astype(np.int32)
        if isinstance(sequence, str):
            return np.frombuffer(bytearray(sequence, self.codec), dtype=np.int32)
        try:
            memoryview(sequence)
        except TypeError:
            pass
        else:
            return sequence  # the C code checks the data type
        return _map_letters(sequence, self.substitution_matrix, letters)

    def align(self, seqA, seqB, strand="+"):
        """Return the alignments of two sequences using PairwiseAligner."""
        sA, sB = self._prepare_sequences(seqA, seqB, strand)
        score, paths = super().align(sA, sB, strand)
        alignments = PairwiseAlignments(seqA, seqB, score, paths)
        return alignments

    def score(self, seqA, seqB, strand="+"):
        """Return the alignment score of two sequences using PairwiseAligner."""
        sA, sB = self._prepare_sequences(seqA, seqB, strand)
        return super().score(sA, sB, strand)

    def __getstate__(self):
        state = {
            "wildcard": self.wildcard,
            "open_internal_insertion_score": self.open_internal_insertion_score,
            "extend_internal_insertion_score": self.extend_internal_insertion_score,
            "open_left_insertion_score": self.open_left_insertion_score,
            "extend_left_insertion_score": self.extend_left_insertion_score,
            "open_right_insertion_score": self.open_right_insertion_score,
            "extend_right_insertion_score": self.extend_right_insertion_score,
            "open_internal_deletion_score": self.open_internal_deletion_score,
            "extend_internal_deletion_score": self.extend_internal_deletion_score,
            "open_left_deletion_score": self.open_left_deletion_score,
            "extend_left_deletion_score": self.extend_left_deletion_score,
            "open_right_deletion_score": self.open_right_deletion_score,
            "extend_right_deletion_score": self.extend_right_deletion_score,
            "mode": self.mode,
            "epsilon": self.epsilon,
        }
        if self.substitution_matrix is None:
            state["match_score"] = self.match_score
            state["mismatch_score"] = self.mismatch_score
        else:
            state["substitution_matrix"] = self.substitution_matrix
        return state

    def __setstate__(self, state):
        self.wildcard = state["wildcard"]
        self.open_internal_insertion_score = state["open_internal_insertion_score"]
        self.extend_internal_insertion_score = state["extend_internal_insertion_score"]
        self.open_left_insertion_score = state["open_left_insertion_score"]
        self.extend_left_insertion_score = state["extend_left_insertion_score"]
        self.open_right_insertion_score = state["open_right_insertion_score"]
        self.extend_right_insertion_score = state["extend_right_insertion_score"]
        self.open_internal_deletion_score = state["open_internal_deletion_score"]
        self.extend_internal_deletion_score = state["extend_internal_deletion_score"]
        self.open_left_deletion_score = state["open_left_deletion_score"]
        self.extend_left_deletion_score = state["extend_left_deletion_score"]
        self.open_right_deletion_score = state["open_right_deletion_score"]
        self.extend_right_deletion_score = state["extend_right_deletion_score"]
        self.mode = state["mode"]
        self.epsilon = state["epsilon"]
        substitution_matrix = state.get("substitution_matrix")
        if substitution_matrix is None:
            self.match_score = state["match_score"]
            self.mismatch_score = state["mismatch_score"]
        else:
            self.substitution_matrix = substitution_matrix


def _create_aligner(args, kwargs, mode):
    kwargs = dict(kwargs)
    if "mode" in kwargs:
        raise TypeError("received an unexpected keyword argument 'mode'")
    kwargs["mode"] = mode
    strand = None
    scoring = None
    if "scoring" in kwargs:
        scoring = kwargs["scoring"]
        del kwargs["scoring"]
    if "strand" in kwargs:
        strand = kwargs["strand"]
        del kwargs["strand"]
    clean_args = list(args)
    for arg in args:
        if isinstance(arg, str):
            if arg in ("+", "-"):
                if strand is not None:
                    raise ValueError("strand specified more than once")
                strand = arg
            else:
                if scoring is not None:
                    raise ValueError("scoring specified more than once")
                scoring = arg
            clean_args.remove(arg)
    aligner = PairwiseAligner(scoring=scoring, **kwargs)
    if strand is None:
        strand = "+"
    return strand, aligner


def global_align(seqA, seqB, *args, **kwargs):
    """Return the optimal global pairwise alignments for the two sequences.

    This function creates a PairwiseAligner object and uses it to perform a
    global pairwise sequence alignment of seqA and seqB.

    Arguments:
     - seqA   - the target sequence.
     - seqB   - the query sequence.
     - strand - if '+' (default), align seqB against seqA. If '-', align the
       reverse complement of seqB against seqA.

    Other keyword arguments are passed to the PairwiseAligner initializer (see
    the PairwiseAligner documentation for details). This includes the following
    mnemonics:

    * m: (match_score, mismatch_score).
    * g: gap_score.
    * i: insertion_score (if one value);
      (open_insertion_score, extend_insertion_score) if two values.
    * d: deletion_score (if one value);
      (open_deletion_score, extend_deletion_score) if two values.
    * o: open_gap_score (if one value);
      (open_insertion_score, open_deletion_score) if two values.
    * x: extend_gap_score (if one value);
      (extend_insertion_score, extend_deletion_score) if two values.
    * e: end_gap_score (if one value);
      (end_insertion_score, end_deletion_score) if two values.
    * s: substitution_matrix.

    Non-keyword arguments '+' or '-' are interpreted as the strand (see above).
    Other non-keyword string arguments are interpreted as the scoring scheme
    (e.g. "blastn" for the BLASTN gap scores and default substitution matrix;
    see the PairwiseAligner documentation for details).

        >>> from Bio.Align import global_align
        >>> alignments = global_align("ACCGT", "ACG")
        >>> print(alignments)
        <PairwiseAlignments object (2 alignments; score=1) at 0x...>
        >>> alignments.score
        1.0

    The ``alignments`` object is an iterater that also supports indexing:

        >>> alignment = alignments[0]
        >>> alignment.score
        1.0

    Print out the alignment to visualize it:

        >>> print(alignment)
        target            0 ACCGT 5
                          0 ||-|- 5
        query             0 AC-G- 3
        <BLANKLINE>

    This alignment uses the default score parameters of the PairwiseAligner:
    +1.0 for matches, 0.0 for mismatches, and -1.0 for gaps. To use different
    parameter values, provide them explicitly as keyword arguments, or use the
    mnemonic codes:

        >>> alignments = global_align("ACCGT", "ACG",
        ...                           match_score=2,
        ...                           mismatch_score=-1)
        >>> alignments
        <PairwiseAlignments object (2 alignments; score=4) at 0x...>
        >>> alignments = global_align("ACCGT", "ACG", m=(2,-1))
        >>> alignments
        <PairwiseAlignments object (2 alignments; score=4) at 0x...>
        >>> for alignment in alignments:
        ...     print(alignment)
        ...
        target            0 ACCGT 5
                          0 ||-|- 5
        query             0 AC-G- 3
        <BLANKLINE>
        target            0 ACCGT 5
                          0 |-||- 5
        query             0 A-CG- 3
        <BLANKLINE>

    Same as above, except now 0.5 points are deducted when opening a gap,
    and 0.1 points are deducted when extending it.

        >>> for a in global_align("ACCGT", "ACG", m=(2,-1), o=-0.5, x=-0.1):
        ...     print(a, f"score = {a.score}")
        ...
        target            0 ACCGT 5
                          0 |-||- 5
        query             0 A-CG- 3
         score = 5.0
        target            0 ACCGT 5
                          0 ||-|- 5
        query             0 AC-G- 3
         score = 5.0

    Usually you would use the mnenonic `g` to specify the gap penalty. However,
    you can also use it to specify your own gap functions:

        >>> from math import log
        >>> def gap_function(x, y):  # x is gap position in seq, y is gap length
        ...     if y == 0:  # No gap
        ...         return 0
        ...     elif y == 1:  # Gap open penalty
        ...         return -2
        ...     return - (2 + y/4.0 + log(y)/2.0)
        ...
        >>> for a in global_align("ACCCCCGT", "ACG", m=(5,-4), g=gap_function):
        ...     print(a)
        target            0 ACCCCCGT 8
                          0 |----||- 8
        query             0 A----CG- 3
        <BLANKLINE>
        target            0 ACCCCCGT 8
                          0 ||----|- 8
        query             0 AC----G- 3
        <BLANKLINE>

    Use `i` and `d` (or `insertion_score`, `deletion_score` to specify different
    gap scores or gap functions for insertions and deletions (i.e., gaps in the
    target or in the query sequence).

    The alignment function can use known substitution matrices included in
    Biopython (in ``Bio.Align.substitution_matrices``):

        >>> from Bio.Align import substitution_matrices
        >>> matrix = substitution_matrices.load("BLOSUM62")
        >>> for a in global_align("KEVLA", "EVL", s=matrix):
        ...     print(a, f"score = {a.score}")
        target            0 KEVLA 5
                          0 -|||- 5
        query             0 -EVL- 3
         score = 11.0

    You can also use one of the predefined scoring schemes:

        >>> alignments = global_align("ACCGT", "ACG", "blastn")
        >>> alignments
        <PairwiseAlignments object (4 alignments; score=-8) at 0x...>
    """
    strand, aligner = _create_aligner(args, kwargs, "global")
    alignments = aligner.align(seqA, seqB, strand)
    return alignments


def local_align(seqA, seqB, *args, **kwargs):
    """Return the optimal local pairwise alignments for the two sequences.

    This function creates a PairwiseAligner object and uses it to perform a
    local pairwise sequence alignment of seqA and seqB.

    Arguments:
     - seqA   - the target sequence.
     - seqB   - the query sequence.
     - strand - if '+' (default), align seqB against seqA. If '-', align the
       reverse complement of seqB against seqA.

    Other keyword arguments are passed to the PairwiseAligner initializer (see
    the PairwiseAligner documentation for details). This includes the following
    mnemonics:

    * m: (match_score, mismatch_score).
    * g: gap_score.
    * i: insertion_score (if one value);
      (open_insertion_score, extend_insertion_score) if two values.
    * d: deletion_score (if one value);
      (open_deletion_score, extend_deletion_score) if two values.
    * o: open_gap_score (if one value);
      (open_insertion_score, open_deletion_score) if two values.
    * x: extend_gap_score (if one value);
      (extend_insertion_score, extend_deletion_score) if two values.
    * e: end_gap_score (if one value);
      (end_insertion_score, end_deletion_score) if two values.
    * s: substitution_matrix.

    Non-keyword arguments '+' or '-' are interpreted as the strand (see above).
    Other non-keyword string arguments are interpreted as the scoring scheme
    (e.g. "blastn" for the BLASTN gap scores and default substitution matrix;
    see the PairwiseAligner documentation for details).

        >>> from Bio.Align import local_align
        >>> alignments = local_align("ACCGT", "ACG")
        >>> print(alignments)
        <PairwiseAlignments object (2 alignments; score=2) at 0x...>
        >>> alignments.score
        2.0

    The ``alignments`` object is an iterater that also supports indexing:

        >>> alignment = alignments[0]
        >>> alignment.score
        2.0

    Print out the alignment to visualize it:

        >>> print(alignment)
        target            0 AC 2
                          0 || 2
        query             0 AC 2
        <BLANKLINE>

    This alignment uses the default score parameters of the PairwiseAligner:
    +1.0 for matches, 0.0 for mismatches, and -1.0 for gaps. To use different
    parameter values, provide them explicitly as keyword arguments, or use the
    mnemonic codes:

        >>> alignments = local_align("ACCGT", "ACG",
        ...                          match_score=2,
        ...                          mismatch_score=-1)
        >>> alignments
        <PairwiseAlignments object (2 alignments; score=5) at 0x...>
        >>> alignments = local_align("ACCGT", "ACG", m=(2,-1))
        >>> alignments
        <PairwiseAlignments object (2 alignments; score=5) at 0x...>
        >>> for alignment in alignments:
        ...     print(alignment)
        ...
        target            0 ACCG 4
                          0 ||-| 4
        query             0 AC-G 3
        <BLANKLINE>
        target            0 ACCG 4
                          0 |-|| 4
        query             0 A-CG 3
        <BLANKLINE>

    Same as above, except now 0.5 points are deducted when opening a gap,
    and 0.1 points are deducted when extending it.

        >>> for a in local_align("ACCGT", "ACG", m=(2,-1), o=-0.5, x=-0.1):
        ...     print(a, f"score = {a.score}")
        ...
        target            0 ACCG 4
                          0 |-|| 4
        query             0 A-CG 3
         score = 5.5
        target            0 ACCG 4
                          0 ||-| 4
        query             0 AC-G 3
         score = 5.5

    Usually you would use the mnenonic `g` to specify the gap penalty. However,
    you can also use it to specify your own gap functions:

        >>> from math import log
        >>> def gap_function(x, y):  # x is gap position in seq, y is gap length
        ...     if y == 0:  # No gap
        ...         return 0
        ...     elif y == 1:  # Gap open penalty
        ...         return -2
        ...     return - (2 + y/4.0 + log(y)/2.0)
        ...
        >>> for a in local_align("ACCCCCGT", "ACG", m=(5,-4), g=gap_function):
        ...     print(a)
        target            0 ACCCCCG 7
                          0 |----|| 7
        query             0 A----CG 3
        <BLANKLINE>
        target            0 ACCCCCG 7
                          0 ||----| 7
        query             0 AC----G 3
        <BLANKLINE>

    Use `i` and `d` (or `insertion_score`, `deletion_score` to specify different
    gap scores or gap functions for insertions and deletions (i.e., gaps in the
    target or in the query sequence).

    The alignment function can use known substitution matrices included in
    Biopython (in ``Bio.Align.substitution_matrices``):

        >>> from Bio.Align import substitution_matrices
        >>> matrix = substitution_matrices.load("BLOSUM62")
        >>> for a in local_align("KEVLA", "EVL", s=matrix):
        ...     print(a, f"score = {a.score}")
        target            1 EVL 4
                          0 ||| 3
        query             0 EVL 3
         score = 13.0

    You can also use one of the predefined scoring schemes:

        >>> alignments = local_align("ACCGT", "ACG", "blastn")
        >>> alignments
        <PairwiseAlignments object (2 alignments; score=4) at 0x...>
    """
    strand, aligner = _create_aligner(args, kwargs, "local")
    alignments = aligner.align(seqA, seqB, strand)
    return alignments


class CodonAligner(_codonaligner.CodonAligner):
    """Aligns a nucleotide sequence to an amino acid sequence.

    This class implements a dynamic programming algorithm to align a nucleotide
    sequence to an amino acid sequence.
    """

    def __init__(self, codon_table=None, **kwargs):
        """Initialize a CodonAligner for a specific genetic code.

        Arguments:
         - codon_table - a CodonTable object representing the genetic code.
           If codon_table is None, the standard genetic code is used.

        Any further keyword arguments are set as attributes on the object.
        """
        super().__init__()
        if codon_table is None:
            codon_table = CodonTable.generic_by_id[1]
        elif not isinstance(codon_table, CodonTable.CodonTable):
            raise TypeError("Input table is not a CodonTable object")
        self.codon_table = codon_table
        for name, value in kwargs.items():
            if name == "m":
                match_score, mismatch_score = value
                self.match_score = match_score
                self.mismatch_score = mismatch_score
                continue
            if name == "f":
                name = "frameshift_score"
            elif name == "n":  # negative
                name = "frameshift_minus_score"
            elif name == "p":
                name = "frameshift_plus_score"
            elif name == "o":
                name = "frameshift_one_score"
            elif name == "t":
                name = "frameshift_two_score"
            setattr(self, name, value)

    def _prepare_sequences(self, seqA, seqB):
        """Return seqA and the three reading frames of seqB, translated (PRIVATE).

        Both score and align use this, so that they accept the same inputs.
        """
        codon_table = self.codon_table
        if isinstance(seqA, (Seq, MutableSeq, SeqRecord)):
            sA = bytes(seqA)
        elif isinstance(seqA, str):
            sA = seqA.encode()
        else:
            raise ValueError(
                "seqA must be a string, Seq, MutableSeq, or SeqRecord object"
            )
        if len(seqB) < 3:
            # Check here, as the three reading frames passed to the C code
            # are all empty for any sequence shorter than three nucleotides.
            raise ValueError(
                "at least 3 nucleotides are needed for a codon alignment; "
                f"{len(seqB)} received"
            )
        seqB0 = seqB[: 3 * (len(seqB) // 3)]
        seqB1 = seqB[1 : 1 + 3 * ((len(seqB) - 1) // 3)]
        seqB2 = seqB[2 : 2 + 3 * ((len(seqB) - 2) // 3)]
        if isinstance(seqB, (Seq, MutableSeq, SeqRecord)):
            sB0 = seqB0.translate(codon_table)
            sB1 = seqB1.translate(codon_table)
            sB2 = seqB2.translate(codon_table)
            sB0 = bytes(sB0)
            sB1 = bytes(sB1)
            sB2 = bytes(sB2)
        elif isinstance(seqB, str):
            sB0 = translate(seqB0, codon_table)
            sB1 = translate(seqB1, codon_table)
            sB2 = translate(seqB2, codon_table)
            sB0 = sB0.encode()
            sB1 = sB1.encode()
            sB2 = sB2.encode()
        else:
            raise ValueError(
                "seqB must be a string, Seq, MutableSeq, or SeqRecord object"
            )
        return sA, sB0, sB1, sB2

    def score(self, seqA, seqB):
        """Return the alignment score of a protein sequence and nucleotide sequence.

        Arguments:
         - seqA  - the protein sequence of amino acids (plain string, Seq,
           MutableSeq, or SeqRecord).
         - seqB  - the nucleotide sequence (plain string, Seq, MutableSeq, or
           SeqRecord); both DNA and RNA sequences are accepted.

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> aligner = CodonAligner()
        >>> dna = SeqRecord(Seq('ATGTCTCGT'), id='dna')
        >>> pro = SeqRecord(Seq('MSR'), id='pro')
        >>> score = aligner.score(pro, dna)
        >>> print(score)
        3.0
        >>> rna = SeqRecord(Seq('AUGUCUCGU'), id='rna')
        >>> score = aligner.score(pro, rna)
        >>> print(score)
        3.0

        This is an example with a frame shift in the DNA sequence:

        >>> dna = "ATGCTGGGCTCGAACGAGTCCGTGTATGCCCTAAGCTGAGCCCGTCG"
        >>> pro = "MLGSNESRVCPKLSPS"
        >>> len(pro)
        16
        >>> aligner.frameshift_score = -3.0
        >>> score = aligner.score(pro, dna)
        >>> print(score)
        13.0

        In the following example, the position of the frame shift is ambiguous:

        >>> dna = 'TTTAAAAAAAAAAATTT'
        >>> pro = 'FKKKKF'
        >>> len(pro)
        6
        >>> aligner.frameshift_score = -1.0
        >>> alignments = aligner.align(pro, dna)
        >>> print(alignments.score)
        5.0
        >>> len(alignments)
        3
        >>> print(next(alignments))
        target            0 F  K  K  K   4
        query             0 TTTAAAAAAAAA 12
        <BLANKLINE>
        target            4 K  F    6
        query            11 AAATTT 17
        <BLANKLINE>
        >>> print(next(alignments))
        target            0 F  K  K   3
        query             0 TTTAAAAAA 9
        <BLANKLINE>
        target            3 K  K  F    6
        query             8 AAAAAATTT 17
        <BLANKLINE>
        >>> print(next(alignments))
        target            0 F  K   2
        query             0 TTTAAA 6
        <BLANKLINE>
        target            2 K  K  K  F    6
        query             5 AAAAAAAAATTT 17
        <BLANKLINE>
        >>> print(next(alignments))
        Traceback (most recent call last):
        ...
        StopIteration

        """
        return super().score(*self._prepare_sequences(seqA, seqB))

    def align(self, seqA, seqB):
        """Align a nucleotide sequence to its corresponding protein sequence.

        Arguments:
         - seqA  - the protein sequence of amino acids (plain string, Seq,
           MutableSeq, or SeqRecord).
         - seqB  - the nucleotide sequence (plain string, Seq, MutableSeq, or
           SeqRecord); both DNA and RNA sequences are accepted.

        Returns an iterator of Alignment objects.

        >>> from Bio.Seq import Seq
        >>> from Bio.SeqRecord import SeqRecord
        >>> aligner = CodonAligner()
        >>> dna = SeqRecord(Seq('ATGTCTCGT'), id='dna')
        >>> pro = SeqRecord(Seq('MSR'), id='pro')
        >>> alignments = aligner.align(pro, dna)
        >>> alignment = alignments[0]
        >>> print(alignment)
        pro               0 M  S  R   3
        dna               0 ATGTCTCGT 9
        <BLANKLINE>
        >>> rna = SeqRecord(Seq('AUGUCUCGU'), id='rna')
        >>> alignments = aligner.align(pro, rna)
        >>> alignment = alignments[0]
        >>> print(alignment)
        pro               0 M  S  R   3
        rna               0 AUGUCUCGU 9
        <BLANKLINE>

        This is an example with a frame shift in the DNA sequence:

        >>> dna = "ATGCTGGGCTCGAACGAGTCCGTGTATGCCCTAAGCTGAGCCCGTCG"
        >>> pro = "MLGSNESRVCPKLSPS"
        >>> alignments = aligner.align(pro, dna)
        >>> alignment = alignments[0]
        >>> print(alignment)
        target            0 M  L  G  S  N  E  S   7
        query             0 ATGCTGGGCTCGAACGAGTCC 21
        <BLANKLINE>
        target            7 R  V  C  P  K  L  S  P  S   16
        query            20 CGTGTATGCCCTAAGCTGAGCCCGTCG 47
        <BLANKLINE>

        """
        score, paths = super().align(*self._prepare_sequences(seqA, seqB))
        alignments = PairwiseAlignments(seqA, seqB, score, paths)
        return alignments
        # alignment.column_annotations = {"consensus": consensus}


def codon_align(seqA, seqB, codon_table=None, **kwargs):
    """Return the optimal alignment of a nucleotide sequence to an amino acid sequence.

    This function creates a CodonAligner object and uses it to find the
    optimal codon alignment of an amino acid sequence seqA and a nucleotide
    sequence seqB using a dynamic programming algorithm.

    Arguments:
     - seqA        - the amino acid sequence (plain string, Seq, MutableSeq, or
       SeqRecord).
     - seqB        - the nucleotide sequence (plain string, Seq, MutableSeq, or
       SeqRecord); both DNA and RNA sequences are accepted.
     - codon_table - a CodonTable object representing the genetic code.
       If codon_table is None, the standard genetic code is used.

    Other keyword arguments are passed to the CodonAligner initializer (see
    the CodonAligner documentation for details).  This includes the following
    mnemonics:

    * m: (match_score, mismatch_score).
    * f: frameshift_score.
    * n: frameshift_minus_score  # negative
    * p: frameshift_plus_score
    * o: frameshift_one_score
    * t: frameshift_two_score

    If seqA is an amino acid sequence, returns an iterator of Alignment
    objects.  If seqA is an Alignment of amino acid sequences, seqB must be an
    iterable (such as a list) of the corresponding nucleotide sequences, one
    for each row of seqA, and a single Alignment of the nucleotide sequences
    is returned.

    >>> from Bio.Seq import Seq
    >>> from Bio.SeqRecord import SeqRecord
    >>> from Bio.Align import codon_align
    >>> dna = SeqRecord(Seq('ATGTCTCGT'), id='dna')
    >>> pro = SeqRecord(Seq('MSR'), id='pro')
    >>> alignments = codon_align(pro, dna)
    >>> alignment = alignments[0]
    >>> print(alignment)
    pro               0 M  S  R   3
    dna               0 ATGTCTCGT 9
    <BLANKLINE>
    >>> rna = SeqRecord(Seq('AUGUCUCGU'), id='rna')
    >>> alignments = codon_align(pro, rna)
    >>> alignment = alignments[0]
    >>> print(alignment)
    pro               0 M  S  R   3
    rna               0 AUGUCUCGU 9
    <BLANKLINE>

    This is an example with a frame shift in the DNA sequence:

    >>> dna = "ATGCTGGGCTCGAACGAGTCCGTGTATGCCCTAAGCTGAGCCCGTCG"
    >>> pro = "MLGSNESRVCPKLSPS"
    >>> alignments = codon_align(pro, dna)
    >>> print(alignments[0])
    target            0 M  L  G  S  N  E  S   7
    query             0 ATGCTGGGCTCGAACGAGTCC 21
    <BLANKLINE>
    target            7 R  V  C  P  K  L  S  P  S   16
    query            20 CGTGTATGCCCTAAGCTGAGCCCGTCG 47
    <BLANKLINE>

    You can also use this function to generate a nucleotide
    alignment, given a protein alignment and the nucleotide
    sequences corresponding to each protein:

    >>> dna1 = "TCAGGGACTTCGAGAACCAAGCGCTCCTGCTGCTGGCTGCGCTCGGC"
    >>> dna2 = "TCAGGGACTGCGAGAACCAAGCTACTGCTGCTGCTGGCTGCGCTCTGC"
    >>> pro1 = "SGTSRTKRLLLLAALG"
    >>> pro2 = "SGTARTKLLLLLAALC"
    >>> protein_alignment = Alignment([pro1, pro2])
    >>> print(protein_alignment)
    target            0 SGTSRTKRLLLLAALG 16
                      0 |||.|||.|||||||. 16
    query             0 SGTARTKLLLLLAALC 16
    <BLANKLINE>
    >>> alignment = codon_align(protein_alignment, [dna1, dna2])
    >>> print(alignment)
    target            0 TCAGGGACTTCGAGAACCAAGCGC 24
                      0 |||||||||.||||||||||||..
    query             0 TCAGGGACTGCGAGAACCAAGCTA 24
    <BLANKLINE>
    target           23 CTCCTGCTGCTGGCTGCGCTCGGC 47
                     24 ||.||||||||||||||||||.|| 48
    query            24 CTGCTGCTGCTGGCTGCGCTCTGC 48
    <BLANKLINE>

    """
    aligner = CodonAligner(codon_table=codon_table, **kwargs)
    if isinstance(seqA, Alignment):
        protein_alignment = seqA
        protein_sequences = protein_alignment.sequences
        nucleotide_sequences = list(seqB)
        if len(protein_sequences) != len(nucleotide_sequences):
            raise ValueError(
                f"the protein alignment has {len(protein_sequences)} sequences, "
                f"but {len(nucleotide_sequences)} nucleotide sequences were given"
            )
        alignments = []
        for pro_seq, nuc_seq in zip(protein_sequences, nucleotide_sequences):
            alignment = aligner.align(pro_seq, nuc_seq)[0]
            alignments.append(alignment)
        codon_alignment = protein_alignment.mapall(alignments)
        return codon_alignment
    else:
        alignments = aligner.align(seqA, seqB)
        return alignments


# The built-in format names only: formats added with register_format are
# never listed here.
# fmt: off
formats = (
    "a2m",        # A2M files created by align2model or hmmscore
    "bed",        # BED (Browser Extensible Data) files
    "bigbed",     # bigBed format
    "bigmaf",     # MAF file saved as a bigBed file
    "bigpsl",     # PSL file saved as a bigBed file
    "chain",      # UCSC chain file format
    "clustal",    # clustal output from CLUSTAL W and other tools.
    "emboss",     # emboss output from EMBOSS tools such as needle, water
    "exonerate",  # Exonerate pairwise alignment output
    "fasta",      # FASTA format with gaps represented by dashes
    "hhr",        # hhr files generated by HHsearch, HHblits in HH-suite
    "maf",        # MAF (Multiple Alignment Format) format.
    "mauve",      # xmfa output from Mauve/ProgressiveMauve
    "msf",        # MSF format produced by GCG PileUp and LocalPileUp
    "nexus",      # Nexus file format
    "phylip",     # Alignment format for input files for PHYLIP tools
    "phylip-relaxed",  # PHYLIP with names of any length, as RAxML reads
    "psl",        # Pattern Space Layout (PSL) format generated by Blat
    "sam",        # Sequence Alignment/Map (SAM) format
    "stockholm",  # Stockholm file format used by PFAM and others
    "tabular",    # Tabular output from BLAST or FASTA
)
# fmt: on


def _plugin_format_name(name):
    """Return an entry point's name as a format name, in lower case (PRIVATE)."""
    if not name:
        raise ValueError("Format required (non-empty string)")
    return name.lower()


# Format name (in lower case) to the module that reads and writes it, imported
# on first use.  Any object with the same AlignmentIterator and (optionally)
# AlignmentWriter attributes can stand in for a module, as one in
# Bio.Align.phylip does for phylip-relaxed, which has no module of its own.
_registry = _FormatRegistry(
    {
        fmt: (
            "Bio.Align.phylip:_relaxed"
            if fmt == "phylip-relaxed"
            else f"Bio.Align.{fmt}"
        )
        for fmt in formats
    },
    group="biop_ai.align",
    deprecated_groups=("biopaithon.align",),
    name_rule=_plugin_format_name,
)


def _load(fmt):
    """Return the module handling this file format, importing it if needed (PRIVATE)."""
    fmt = fmt.lower()
    if fmt not in _registry:
        raise ValueError(f"Unknown file format {fmt}")
    return _registry[fmt]


def register_format(name, module, *, replace=False):
    """Add an alignment file format to Bio.Align, or replace one.

    Arguments:
     - name    - string naming the format.  Like the fmt argument of parse,
       read, write and Alignment.format, it is case-insensitive, and it is
       stored in lower case.
     - module  - what reads and writes the format: a module, or any other
       object, with an AlignmentIterator attribute and, if the format can be
       written, an AlignmentWriter attribute.  Or a "package.module" or
       "package.module:attr" string naming one, which is imported when the
       format is first used.
     - replace - must be True to replace a format that already exists, built
       in or registered.  A format that an entry-point plugin gave is
       replaced without it.

    Registering the module a format already has does nothing.

    Registration lasts until the Python process ends, so register at the top
    level of a module.  Then the worker processes that multiprocessing starts
    with "spawn" or "forkserver" register too, as they import that module.

    Bio.Align.formats lists the built-in formats only, and does not change.
    """
    if not isinstance(name, str):
        raise TypeError(f"Need a string for the file format, not {name!r}")
    if not name:
        raise ValueError("Format required (non-empty string)")
    if not isinstance(module, str) and not hasattr(module, "AlignmentIterator"):
        raise TypeError(f"{module!r} has no AlignmentIterator")
    _registry.register(name.lower(), module, replace=replace)


def write(alignments, target, fmt, *args, **kwargs):
    """Write alignments to a file.

    Arguments:
     - alignments - An Alignments object, an iterator of Alignment objects, or
       a single Alignment.
     - target     - File or file-like object to write to, or filename as string.
     - fmt        - String describing the file format (case-insensitive).

    Note if providing a file or file-like object, your code should close the
    target after calling this function, or call .flush(), to ensure the data
    gets flushed to disk.

    Returns the number of alignments written (as an integer).
    """
    if isinstance(alignments, Alignment):
        alignments = [alignments]

    module = _load(fmt)
    try:
        writer = module.AlignmentWriter
    except AttributeError:
        raise ValueError(
            f"File writing has not yet been implemented for the {fmt} format"
        )
    return writer(target, *args, **kwargs).write(alignments)


def parse(source, fmt):
    """Parse an alignment file and return an iterator over alignments.

    Arguments:
     - source - File or file-like object to read from, or filename as string.
     - fmt    - String describing the file format (case-insensitive).

    Typical usage, opening a file to read in, and looping over the alignments:

    >>> from Bio import Align
    >>> filename = "Exonerate/exn_22_m_ner_cigar.exn"
    >>> for alignment in Align.parse(filename, "exonerate"):
    ...    print("Number of sequences in alignment", len(alignment))
    ...    print("Alignment score:", alignment.score)
    Number of sequences in alignment 2
    Alignment score: 6150.0
    Number of sequences in alignment 2
    Alignment score: 502.0
    Number of sequences in alignment 2
    Alignment score: 440.0

    For lazy-loading file formats such as bigMaf, for which the file contents
    is read on demand only, ensure that the file remains open while extracting
    alignment data.

    You can use the Bio.Align.read(...) function when the file contains only
    one alignment.
    """
    module = _load(fmt)
    alignments = module.AlignmentIterator(source)
    return alignments


def read(handle, fmt):
    """Parse a file containing one alignment, and return it.

    Arguments:
     - handle - File or file-like object to read from, or filename as string.
     - fmt    - String describing the file format (case-insensitive).

    This function is for use parsing alignment files containing exactly one
    alignment.  For example, reading a Clustal file:

    >>> from Bio import Align
    >>> alignment = Align.read("Clustalw/opuntia.aln", "clustal")
    >>> print("Alignment shape:", alignment.shape)
    Alignment shape: (7, 156)
    >>> for sequence in alignment.sequences:
    ...     print(sequence.id, len(sequence))
    gi|6273285|gb|AF191659.1|AF191 146
    gi|6273284|gb|AF191658.1|AF191 148
    gi|6273287|gb|AF191661.1|AF191 146
    gi|6273286|gb|AF191660.1|AF191 146
    gi|6273290|gb|AF191664.1|AF191 150
    gi|6273289|gb|AF191663.1|AF191 150
    gi|6273291|gb|AF191665.1|AF191 156

    If the file contains no records, or more than one record, an exception is
    raised.  For example:

    >>> from Bio import Align
    >>> filename = "Exonerate/exn_22_m_ner_cigar.exn"
    >>> alignment = Align.read(filename, "exonerate")
    Traceback (most recent call last):
        ...
    ValueError: More than one alignment found in file

    Use the Bio.Align.parse function if you want to read a file containing
    more than one alignment.
    """
    with parse(handle, fmt) as alignments:
        try:
            alignment = next(alignments)
        except StopIteration:
            raise ValueError("No alignments found in file") from None
        try:
            next(alignments)
            raise ValueError("More than one alignment found in file")
        except StopIteration:
            pass
    return alignment


if __name__ == "__main__":
    from Bio._utils import run_doctest

    run_doctest()
