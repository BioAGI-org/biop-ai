# Copyright (C) 2013 by Yanbo Ye (yeyanbo289@gmail.com)
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Classes and methods for tree construction."""

import copy
import itertools
import numbers

import numpy as np

from Bio.Align import Alignment
from Bio.Align import MultipleSeqAlignment
from Bio.Align import substitution_matrices
from Bio.Phylo import BaseTree
from Bio.Seq import MutableSeq
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

# flake8: noqa


class _Matrix:
    """Base class for distance matrix or scoring matrix.

    Accepts a list of names and a lower triangular matrix.::

        matrix = [[0],
                  [1, 0],
                  [2, 3, 0],
                  [4, 5, 6, 0]]
        represents the symmetric matrix of
        [0,1,2,4]
        [1,0,3,5]
        [2,3,0,6]
        [4,5,6,0]

    :Parameters:
        names : list
            names of elements, used for indexing
        matrix : list
            nested list of numerical lists in lower triangular format

    Examples
    --------
    >>> from Bio.Phylo.TreeConstruction import _Matrix
    >>> names = ['Alpha', 'Beta', 'Gamma', 'Delta']
    >>> matrix = [[0], [1, 0], [2, 3, 0], [4, 5, 6, 0]]
    >>> m = _Matrix(names, matrix)
    >>> m
    _Matrix(names=['Alpha', 'Beta', 'Gamma', 'Delta'], matrix=[[0], [1, 0], [2, 3, 0], [4, 5, 6, 0]])

    You can use two indices to get or assign an element in the matrix.

    >>> m[1,2]
    3
    >>> m['Beta','Gamma']
    3
    >>> m['Beta','Gamma'] = 4
    >>> m['Beta','Gamma']
    4

    Further more, you can use one index to get or assign a list of elements related to that index.

    >>> m[0]
    [0, 1, 2, 4]
    >>> m['Alpha']
    [0, 1, 2, 4]
    >>> m['Alpha'] = [0, 7, 8, 9]
    >>> m[0]
    [0, 7, 8, 9]
    >>> m[0,1]
    7

    Also you can delete or insert a column&row of elements by index.

    >>> m
    _Matrix(names=['Alpha', 'Beta', 'Gamma', 'Delta'], matrix=[[0], [7, 0], [8, 4, 0], [9, 5, 6, 0]])
    >>> del m['Alpha']
    >>> m
    _Matrix(names=['Beta', 'Gamma', 'Delta'], matrix=[[0], [4, 0], [5, 6, 0]])
    >>> m.insert('Alpha', [0, 7, 8, 9] , 0)
    >>> m
    _Matrix(names=['Alpha', 'Beta', 'Gamma', 'Delta'], matrix=[[0], [7, 0], [8, 4, 0], [9, 5, 6, 0]])

    """

    def __init__(self, names, matrix=None):
        """Initialize matrix.

        Arguments are a list of names, and optionally a list of lower
        triangular matrix data (zero matrix used by default).
        """
        # check names
        if isinstance(names, list) and all(isinstance(s, str) for s in names):
            if len(set(names)) == len(names):
                self.names = names
            else:
                raise ValueError("Duplicate names found")
        else:
            raise TypeError("'names' should be a list of strings")

        # check matrix
        if matrix is None:
            # create a new one with 0 if matrix is not assigned
            matrix = [[0] * i for i in range(1, len(self) + 1)]
            self.matrix = matrix
        else:
            # check if all elements are numbers
            if (
                isinstance(matrix, list)
                and all(isinstance(row, list) for row in matrix)
                and all(
                    isinstance(item, numbers.Number) for row in matrix for item in row
                )
            ):
                # check if the same length with names
                if len(matrix) == len(names):
                    # check if is lower triangle format
                    if [len(row) for row in matrix] == list(range(1, len(self) + 1)):
                        self.matrix = matrix
                    else:
                        raise ValueError("'matrix' should be in lower triangle format")
                else:
                    raise ValueError("'names' and 'matrix' should be the same size")
            else:
                raise TypeError("'matrix' should be a list of numerical lists")

    def __getitem__(self, item):
        """Access value(s) by the index(s) or name(s).

        For a _Matrix object 'dm'::

            dm[i]                   get a value list from the given 'i' to others;
            dm[i, j]                get the value between 'i' and 'j';
            dm['name']              map name to index first
            dm['name1', 'name2']    map name to index first

        """
        # Handle single indexing
        if isinstance(item, (int, str)):
            index = None
            if isinstance(item, int):
                index = item
            elif isinstance(item, str):
                if item in self.names:
                    index = self.names.index(item)
                else:
                    raise ValueError("Item not found.")
            else:
                raise TypeError("Invalid index type.")
            # check index
            if index > len(self) - 1:
                raise IndexError("Index out of range.")
            return [self.matrix[index][i] for i in range(0, index)] + [
                self.matrix[i][index] for i in range(index, len(self))
            ]
        # Handle double indexing
        elif len(item) == 2:
            row_index = None
            col_index = None
            if all(isinstance(i, int) for i in item):
                row_index, col_index = item
            elif all(isinstance(i, str) for i in item):
                row_name, col_name = item
                if row_name in self.names and col_name in self.names:
                    row_index = self.names.index(row_name)
                    col_index = self.names.index(col_name)
                else:
                    raise ValueError("Item not found.")
            else:
                raise TypeError("Invalid index type.")
            # check index
            if row_index > len(self) - 1 or col_index > len(self) - 1:
                raise IndexError("Index out of range.")
            if row_index > col_index:
                return self.matrix[row_index][col_index]
            else:
                return self.matrix[col_index][row_index]
        else:
            raise TypeError("Invalid index type.")

    def __setitem__(self, item, value):
        """Set value by the index(s) or name(s).

        Similar to __getitem__::

            dm[1] = [1, 0, 3, 4]    set values from '1' to others;
            dm[i, j] = 2            set the value from 'i' to 'j'

        """
        # Handle single indexing
        if isinstance(item, (int, str)):
            index = None
            if isinstance(item, int):
                index = item
            elif isinstance(item, str):
                if item in self.names:
                    index = self.names.index(item)
                else:
                    raise ValueError("Item not found.")
            else:
                raise TypeError("Invalid index type.")
            # check index
            if index > len(self) - 1:
                raise IndexError("Index out of range.")
            # check and assign value
            if isinstance(value, list) and all(
                isinstance(n, numbers.Number) for n in value
            ):
                if len(value) == len(self):
                    for i in range(0, index):
                        self.matrix[index][i] = value[i]
                    for i in range(index, len(self)):
                        self.matrix[i][index] = value[i]
                else:
                    raise ValueError("Value not the same size.")
            else:
                raise TypeError("Invalid value type.")
        # Handle double indexing
        elif len(item) == 2:
            row_index = None
            col_index = None
            if all(isinstance(i, int) for i in item):
                row_index, col_index = item
            elif all(isinstance(i, str) for i in item):
                row_name, col_name = item
                if row_name in self.names and col_name in self.names:
                    row_index = self.names.index(row_name)
                    col_index = self.names.index(col_name)
                else:
                    raise ValueError("Item not found.")
            else:
                raise TypeError("Invalid index type.")
            # check index
            if row_index > len(self) - 1 or col_index > len(self) - 1:
                raise IndexError("Index out of range.")
            # check and assign value
            if isinstance(value, numbers.Number):
                if row_index > col_index:
                    self.matrix[row_index][col_index] = value
                else:
                    self.matrix[col_index][row_index] = value
            else:
                raise TypeError("Invalid value type.")
        else:
            raise TypeError("Invalid index type.")

    def __delitem__(self, item):
        """Delete related distances by the index or name."""
        index = None
        if isinstance(item, int):
            index = item
        elif isinstance(item, str):
            index = self.names.index(item)
        else:
            raise TypeError("Invalid index type.")
        # remove distances related to index
        for i in range(index + 1, len(self)):
            del self.matrix[i][index]
        del self.matrix[index]
        # remove name
        del self.names[index]

    def insert(self, name, value, index=None):
        """Insert distances given the name and value.

        :Parameters:
            name : str
                name of a row/col to be inserted
            value : list
                a row/col of values to be inserted

        """
        if isinstance(name, str):
            # insert at the given index or at the end
            if index is None:
                index = len(self)
            if not isinstance(index, int):
                raise TypeError("Invalid index type.")
            # insert name
            self.names.insert(index, name)
            # insert elements of 0, to be assigned
            self.matrix.insert(index, [0] * index)
            for i in range(index, len(self)):
                self.matrix[i].insert(index, 0)
            # assign value
            self[index] = value
        else:
            raise TypeError("Invalid name type.")

    def __len__(self):
        """Matrix length."""
        return len(self.names)

    def __repr__(self):
        """Return Matrix as a string."""
        return self.__class__.__name__ + "(names=%s, matrix=%s)" % tuple(
            map(repr, (self.names, self.matrix))
        )

    def __str__(self):
        """Get a lower triangular matrix string."""
        matrix_string = "\n".join(
            [
                self.names[i]
                + "\t"
                + "\t".join([format(n, "f") for n in self.matrix[i]])
                for i in range(0, len(self))
            ]
        )
        matrix_string = matrix_string + "\n\t" + "\t".join(self.names)
        return matrix_string.expandtabs(tabsize=4)


class DistanceMatrix(_Matrix):
    """Distance matrix class that can be used for distance based tree algorithms.

    All diagonal elements will be zero no matter what the users provide.
    """

    def __init__(self, names, matrix=None):
        """Initialize the class."""
        _Matrix.__init__(self, names, matrix)
        self._set_zero_diagonal()

    def __setitem__(self, item, value):
        """Set Matrix's items to values."""
        _Matrix.__setitem__(self, item, value)
        self._set_zero_diagonal()

    def _set_zero_diagonal(self):
        """Set all diagonal elements to zero (PRIVATE)."""
        for i in range(0, len(self)):
            self.matrix[i][i] = 0

    def format_phylip(self, handle):
        """Write data in Phylip format to a given file-like object or handle.

        The output stream is the input distance matrix format used with Phylip
        programs (e.g. 'neighbor'). See:
        http://evolution.genetics.washington.edu/phylip/doc/neighbor.html

        :Parameters:
            handle : file or file-like object
                A writeable text mode file handle or other object supporting
                the 'write' method, such as StringIO or sys.stdout.

        """
        handle.write(f"    {len(self.names)}\n")
        # Phylip needs space-separated, vertically aligned columns
        name_width = max(12, max(map(len, self.names)) + 1)
        value_fmts = ("{" + str(x) + ":.4f}" for x in range(1, len(self.matrix) + 1))
        row_fmt = "{0:" + str(name_width) + "s}" + "  ".join(value_fmts) + "\n"
        for i, (name, values) in enumerate(zip(self.names, self.matrix)):
            # Mirror the matrix values across the diagonal
            mirror_values = (self.matrix[j][i] for j in range(i + 1, len(self.matrix)))
            fields = itertools.chain([name], values, mirror_values)
            handle.write(row_fmt.format(*fields))


# Shim for compatibility with Biopython<1.70 (#1304)
_DistanceMatrix = DistanceMatrix


def _sequential_sum(values):
    """Sum each row of a 2D array from left to right (PRIVATE).

    ``values.sum(axis=1)`` uses pairwise summation, which can round
    differently in the last bit from adding the values one at a time, as the
    pure Python code did. That last bit decides ties in the tree
    construction methods, so the order of the additions is kept here.
    """
    return np.cumsum(values, axis=1)[:, -1]


def _distances_list(dists, max_score_is_zero):
    """Return distances as a list, with int 1 where max_score is 0 (PRIVATE)."""
    dists = dists.tolist()
    if max_score_is_zero.any():
        return [1 if z else d for z, d in zip(max_score_is_zero.tolist(), dists)]
    return dists


def _float_distances(distance_matrix):
    """Return a DistanceMatrix as a symmetric float64 array, or None (PRIVATE).

    The numpy versions of UPGMA, WPGMA and NJ give the same trees as the
    scalar code only for finite int or float distances and a zero diagonal
    (NJ adds up whole rows, diagonal included). For anything else, such as
    numpy float32 or Fraction values, nan, or a diagonal edited directly in
    ``matrix``, this returns None and the scalar code is used.
    """
    n = len(distance_matrix)
    D = np.zeros((n, n), dtype=np.float64)
    for i, row in enumerate(distance_matrix.matrix):
        if row[i] != 0 or not all(type(v) is float or type(v) is int for v in row):
            return None
        D[i, :i] = row[:i]
        D[:i, i] = row[:i]
    if not np.isfinite(D).all():
        return None
    return D


def _drop_index(D, i, m):
    """Remove row and column i from the leading m x m block of D (PRIVATE).

    The rows and columns after i move up by one, in place, so the remaining
    distances fill the leading (m - 1) x (m - 1) block.
    """
    if i < m - 1:
        D[i : m - 1, :m] = D[i + 1 : m, :m]
        D[: m - 1, i : m - 1] = D[: m - 1, i + 1 : m]


def _nj_root(clades, inner_clade, last_dist):
    """Join the last two NJ clades and return the unrooted tree (PRIVATE).

    The last inner clade becomes the root, with the other clade as its child
    at the given distance.
    """
    if clades[0] == inner_clade:
        clades[0].branch_length = 0
        clades[1].branch_length = last_dist
        clades[0].clades.append(clades[1])
        root = clades[0]
    else:
        clades[0].branch_length = last_dist
        clades[1].branch_length = 0
        clades[1].clades.append(clades[0])
        root = clades[1]
    return BaseTree.Tree(root, rooted=False)


class DistanceCalculator:
    """Calculates the distance matrix from a DNA or protein sequence alignment.

    This class calculates the distance matrix from a multiple sequence alignment
    of DNA or protein sequences, and the given name of the substitution model.

    Currently only scoring matrices are used.

    :Parameters:
        model : str
            Name of the model matrix to be used to calculate distance.
            The attribute ``dna_models`` contains the available model
            names for DNA sequences and ``protein_models`` for protein
            sequences.

    The distance between two sequences is ``1 - score / max_score``,
    ignoring the columns where either letter is in ``skip_letters``. With the
    'identity' model, the score counts the identical letters and
    ``max_score`` the columns, so the distance runs from 0 (identical) to 1
    (no letter in common). With a substitution matrix, the score sums the
    matrix entries for each pair of letters, and ``max_score`` is the higher
    of the two sequences' scores against themselves. Identical sequences
    give 0, unless their score against themselves is 0, in which case the
    distance is 1. When ``max_score`` is positive, as it is for sequences
    of ordinary letters, a negative score gives a distance above 1, and
    there is no fixed upper limit: it depends on the matrix (3 for
    'megablast' on AAAA against CCCC). Distances are not capped at 1. In the
    'blastn' (NUC.4.4) and 'megablast' matrices the ambiguity codes (S, W, N
    and so on) all score negatively against themselves, so ``max_score`` can
    be negative, and two sequences made only of such letters can even give a
    distance below 0 (-3 for 'blastn' on SSSS against WWWW).

    Examples
    --------
    Loading a small PHYLIP alignment from which to compute distances::

      >>> from Bio.Phylo.TreeConstruction import DistanceCalculator
      >>> from Bio import AlignIO
      >>> aln = AlignIO.read(open('TreeConstruction/msa.phy'), 'phylip')
      >>> print(aln)  # doctest:+NORMALIZE_WHITESPACE
      Alignment with 5 rows and 13 columns
      AACGTGGCCACAT Alpha
      AAGGTCGCCACAC Beta
      CAGTTCGCCACAA Gamma
      GAGATTTCCGCCT Delta
      GAGATCTCCGCCC Epsilon

    DNA calculator with 'identity' model::

      >>> calculator = DistanceCalculator('identity')
      >>> dm = calculator.get_distance(aln)
      >>> print(dm)  # doctest:+NORMALIZE_WHITESPACE
        Alpha   0.000000
        Beta    0.230769    0.000000
        Gamma   0.384615    0.230769    0.000000
        Delta   0.538462    0.538462    0.538462    0.000000
        Epsilon 0.615385    0.384615    0.461538    0.153846    0.000000
            Alpha   Beta    Gamma   Delta   Epsilon

    Protein calculator with 'blosum62' model::

      >>> calculator = DistanceCalculator('blosum62')
      >>> dm = calculator.get_distance(aln)
      >>> print(dm)  # doctest:+NORMALIZE_WHITESPACE
      Alpha   0.000000
      Beta    0.369048    0.000000
      Gamma   0.493976    0.250000    0.000000
      Delta   0.585366    0.547619    0.566265    0.000000
      Epsilon 0.700000    0.355556    0.488889    0.222222    0.000000
          Alpha   Beta    Gamma   Delta   Epsilon

    Same calculation, using the new Alignment object::

      >>> from Bio.Phylo.TreeConstruction import DistanceCalculator
      >>> from Bio import Align
      >>> aln = Align.read('TreeConstruction/msa.phy', 'phylip')
      >>> print(aln)  # doctest:+NORMALIZE_WHITESPACE
      Alpha             0 AACGTGGCCACAT 13
      Beta              0 AAGGTCGCCACAC 13
      Gamma             0 CAGTTCGCCACAA 13
      Delta             0 GAGATTTCCGCCT 13
      Epsilon           0 GAGATCTCCGCCC 13
      <BLANKLINE>

    DNA calculator with 'identity' model::

      >>> calculator = DistanceCalculator('identity')
      >>> dm = calculator.get_distance(aln)
      >>> print(dm)  # doctest:+NORMALIZE_WHITESPACE
      Alpha   0.000000
      Beta    0.230769    0.000000
      Gamma   0.384615    0.230769    0.000000
      Delta   0.538462    0.538462    0.538462    0.000000
      Epsilon 0.615385    0.384615    0.461538    0.153846    0.000000
          Alpha   Beta    Gamma   Delta   Epsilon

    Protein calculator with 'blosum62' model::

      >>> calculator = DistanceCalculator('blosum62')
      >>> dm = calculator.get_distance(aln)
      >>> print(dm)  # doctest:+NORMALIZE_WHITESPACE
      Alpha   0.000000
      Beta    0.369048    0.000000
      Gamma   0.493976    0.250000    0.000000
      Delta   0.585366    0.547619    0.566265    0.000000
      Epsilon 0.700000    0.355556    0.488889    0.222222    0.000000
          Alpha   Beta    Gamma   Delta   Epsilon

    For sequences of A, C, G and T, a substitution-matrix distance is above
    1 when the score is negative::

      >>> from io import StringIO
      >>> aln = Align.read(StringIO(">one\\nAAAA\\n>two\\nCCCC\\n"), "fasta")
      >>> DistanceCalculator('identity').get_distance(aln)["one", "two"]
      1.0
      >>> DistanceCalculator('megablast').get_distance(aln)["one", "two"]
      3.0

    """

    protein_alphabet = set("ABCDEFGHIKLMNPQRSTVWXYZ")

    dna_models = []
    protein_models = []

    # matrices available
    names = substitution_matrices.load()
    for name in names:
        matrix = substitution_matrices.load(name)
        if name == "NUC.4.4":
            # BLAST nucleic acid scoring matrix
            name = "blastn"
        else:
            name = name.lower()
        if protein_alphabet.issubset(set(matrix.alphabet)):
            protein_models.append(name)
        else:
            dna_models.append(name)

    del protein_alphabet
    del name
    del names
    del matrix

    models = ["identity"] + dna_models + protein_models

    def __init__(self, model="identity", skip_letters=None):
        """Initialize with a distance model."""
        # Shim for backward compatibility (#491)
        if skip_letters:
            self.skip_letters = skip_letters
        elif model == "identity":
            self.skip_letters = ()
        else:
            self.skip_letters = ("-", "*")

        if model == "identity":
            self.scoring_matrix = None
        elif model in self.models:
            if model == "blastn":
                name = "NUC.4.4"
            else:
                name = model.upper()
            self.scoring_matrix = substitution_matrices.load(name)
        else:
            raise ValueError(
                "Model not supported. Available models: " + ", ".join(self.models)
            )

    def _pairwise(self, seq1, seq2):
        """Calculate pairwise distance from two sequences (PRIVATE).

        Returns ``1 - score / max_score``. That is 1 when ``max_score`` is 0
        (for example when every column is skipped, or seq1 is an empty
        string), and otherwise 0 for identical sequences. With the
        'identity' model it is at most 1. With a substitution matrix it is
        above 1 when the score and ``max_score`` have opposite signs, and
        below 0 when both are negative and the score is lower than
        ``max_score`` (see the class docstring).
        """
        score = 0
        max_score = 0
        if self.scoring_matrix is None:
            # Score by character identity over the columns where neither
            # letter is in skip_letters (by default, none are skipped)
            for l1, l2 in zip(seq1, seq2):
                if l1 in self.skip_letters or l2 in self.skip_letters:
                    continue
                max_score += 1
                if l1 == l2:
                    score += 1
        else:
            max_score1 = 0
            max_score2 = 0
            for i in range(0, len(seq1)):
                l1 = seq1[i]
                l2 = seq2[i]
                if l1 in self.skip_letters or l2 in self.skip_letters:
                    continue
                try:
                    max_score1 += self.scoring_matrix[l1, l1]
                except IndexError:
                    raise ValueError(
                        f"Bad letter '{l1}' in sequence '{seq1.id}' at position '{i}'"
                    ) from None
                try:
                    max_score2 += self.scoring_matrix[l2, l2]
                except IndexError:
                    raise ValueError(
                        f"Bad letter '{l2}' in sequence '{seq2.id}' at position '{i}'"
                    ) from None
                score += self.scoring_matrix[l1, l2]
            # Take the higher score if the matrix is asymmetrical
            max_score = max(max_score1, max_score2)
        if max_score == 0:
            return 1  # max possible scaled distance
        return 1 - (score / max_score)

    def _vector_input(self, rows):
        """Return what get_distance needs to score the rows with numpy (PRIVATE).

        That is the rows as a 2D array of bytes, a mask of the skipped bytes
        and the bytes of the scoring matrix alphabet (None for 'identity').
        It returns None, so that every pair goes through _pairwise, for any
        input the numpy code might not score exactly as _pairwise does: rows
        that are not str, or SeqRecord objects of a Seq or MutableSeq, of
        single-byte letters and of the same non-zero length; skip_letters
        that is not a plain set, list, tuple, str or dict (an iterator would
        be used up); a scoring matrix that is not a float64 Array with finite
        entries and a str alphabet; or a letter that is neither skipped nor
        in that alphabet, so _pairwise decides which pair raises, if any.
        """
        texts = []
        for row in rows:
            if type(row) is SeqRecord and type(row.seq) in (Seq, MutableSeq):
                try:
                    row = str(row.seq)
                except ValueError:  # undefined, or not ASCII
                    return None
            elif type(row) is not str:
                return None
            texts.append(row)
        length = len(texts[0])
        if length == 0 or any(len(text) != length for text in texts):
            return None
        try:
            data = "".join(texts).encode("latin1")
        except UnicodeEncodeError:
            return None
        arr = np.frombuffer(data, dtype=np.uint8).reshape(len(texts), length)
        skip_letters = self.skip_letters
        if type(skip_letters) not in (set, frozenset, list, tuple, str, dict):
            return None
        skip_mask = np.zeros(256, dtype=bool)
        if all(type(letter) is str and len(letter) == 1 for letter in skip_letters):
            for letter in skip_letters:
                if ord(letter) < 256:
                    skip_mask[ord(letter)] = True
        else:
            skip_mask[:] = [chr(code) in skip_letters for code in range(256)]
        matrix = self.scoring_matrix
        if matrix is None:
            return arr, skip_mask, None
        if not (
            type(matrix) is substitution_matrices.Array
            and matrix.dtype == np.float64
            and matrix.ndim == 2
            and type(matrix.alphabet) is str
            and np.isfinite(np.asarray(matrix)).all()
        ):
            return None
        try:
            alpha_idx = np.frombuffer(matrix.alphabet.encode("latin1"), dtype=np.uint8)
        except UnicodeEncodeError:
            return None
        known = skip_mask.copy()
        known[alpha_idx] = True
        if not known[arr].all():
            return None
        return arr, skip_mask, alpha_idx

    def get_distance(self, msa):
        """Return a DistanceMatrix for an Alignment or MultipleSeqAlignment object.

        :Parameters:
            msa : Alignment or MultipleSeqAlignment object representing a
                DNA or protein multiple sequence alignment.

        """
        if isinstance(msa, Alignment):
            names = [s.id for s in msa.sequences]
            is_alignment = True
        elif isinstance(msa, MultipleSeqAlignment):
            names = [s.id for s in msa]
            is_alignment = False
        else:
            raise TypeError(
                "Must provide an Alignment object or a MultipleSeqAlignment object."
            )

        dm = DistanceMatrix(names)
        n = len(names)
        if n < 2:
            return dm
        if is_alignment:
            rows = [msa[i] for i in range(n)]
        else:
            rows = list(msa)

        # For a few short rows, scoring the pairs one by one is quicker than
        # setting up the arrays (a rough fit to the timings of both)
        if self.scoring_matrix is None:
            few = (n - 1) * (len(rows[0]) + 50) < 200
        else:
            few = (n - 1) * len(rows[0]) < 12
        vector_input = None if few else self._vector_input(rows)
        if vector_input is None:
            # Score each pair, in the order and with the arguments as before
            if is_alignment:
                pairs = ((i1, i2) for i1 in range(n) for i2 in range(i1))
            else:
                pairs = itertools.combinations(range(n), 2)
            for i1, i2 in pairs:
                dm[i1, i2] = self._pairwise(rows[i1], rows[i2])
            return dm

        arr, skip_mask, alpha_idx = vector_input
        seq_len = arr.shape[1]
        block = max(1, 2_000_000 // seq_len)
        not_skip = ~skip_mask[arr]
        has_skips = not bool(not_skip.all())

        if alpha_idx is None:
            if not has_skips:
                for i1 in range(1, n):
                    row1 = arr[i1]
                    row_out = dm.matrix[i1]
                    for start in range(0, i1, block):
                        end = min(start + block, i1)
                        matches = (arr[start:end] == row1).sum(axis=1)
                        row_out[start:end] = (1.0 - matches / seq_len).tolist()
            else:
                for i1 in range(1, n):
                    row1 = arr[i1]
                    ns1 = not_skip[i1]
                    row_out = dm.matrix[i1]
                    for start in range(0, i1, block):
                        end = min(start + block, i1)
                        mask = not_skip[start:end] & ns1
                        max_scores = mask.sum(axis=1)
                        matches = ((arr[start:end] == row1) & mask).sum(axis=1)
                        safe_max = np.where(max_scores == 0, 1, max_scores)
                        dists = 1.0 - matches / safe_max
                        row_out[start:end] = _distances_list(dists, max_scores == 0)
            return dm

        # Number the alphabet letters 0 to k - 1 and the skipped letters k,
        # whose row and column of the scoring table are zero
        k = len(alpha_idx)
        codes = np.full(256, k, dtype=np.min_scalar_type(k))
        codes[alpha_idx] = np.arange(k)
        codes[skip_mask] = k
        arr = codes[arr]
        lut = np.zeros((k + 1, k + 1), dtype=np.float64)
        lut[:k, :k] = np.asarray(self.scoring_matrix)
        diag = np.diag(lut)

        if has_skips:
            self_scores = diag[arr]
        else:
            self_sums = np.empty(n, dtype=np.float64)
            for start in range(0, n, block):
                end = min(start + block, n)
                self_sums[start:end] = _sequential_sum(diag[arr[start:end]])

        for i1 in range(1, n):
            row1 = arr[i1]
            row_out = dm.matrix[i1]
            for start in range(0, i1, block):
                end = min(start + block, i1)
                rows2 = arr[start:end]
                if is_alignment:
                    scores = _sequential_sum(lut[row1, rows2])
                else:
                    scores = _sequential_sum(lut[rows2, row1])
                if has_skips:
                    mask = not_skip[start:end] & not_skip[i1]
                    max_score1 = _sequential_sum(mask * self_scores[i1])
                    max_score2 = _sequential_sum(mask * self_scores[start:end])
                    max_scores = np.maximum(max_score1, max_score2)
                else:
                    max_scores = np.maximum(self_sums[i1], self_sums[start:end])
                safe_max = np.where(max_scores == 0, 1.0, max_scores)
                dists = 1.0 - scores / safe_max
                row_out[start:end] = _distances_list(dists, max_scores == 0)

        return dm


class TreeConstructor:
    """Base class for all tree constructor."""

    def build_tree(self, msa):
        """Caller to build the tree from an Alignment or MultipleSeqAlignment object.

        This should be implemented in subclass.
        """
        raise NotImplementedError("Method not implemented!")


class DistanceTreeConstructor(TreeConstructor):
    """Distance based tree constructor.

    :Parameters:
        method : str
            Distance tree construction method, 'nj'(default), 'upgma' or
            'wpgma'.
        distance_calculator : DistanceCalculator
            The distance matrix calculator for multiple sequence alignment.
            It must be provided if ``build_tree`` will be called.

    Examples
    --------
    Loading a small PHYLIP alignment from which to compute distances, and then
    build a upgma Tree::

      >>> from Bio.Phylo.TreeConstruction import DistanceTreeConstructor
      >>> from Bio.Phylo.TreeConstruction import DistanceCalculator
      >>> from Bio import AlignIO
      >>> aln = AlignIO.read(open('TreeConstruction/msa.phy'), 'phylip')
      >>> constructor = DistanceTreeConstructor()
      >>> calculator = DistanceCalculator('identity')
      >>> dm = calculator.get_distance(aln)
      >>> upgmatree = constructor.upgma(dm)
      >>> print(upgmatree)
      Tree(rooted=True)
          Clade(branch_length=0, name='Inner4')
              Clade(branch_length=0.17948717948717946, name='Inner1')
                  Clade(branch_length=0.07692307692307693, name='Epsilon')
                  Clade(branch_length=0.07692307692307693, name='Delta')
              Clade(branch_length=0.10256410256410256, name='Inner3')
                  Clade(branch_length=0.038461538461538464, name='Inner2')
                      Clade(branch_length=0.11538461538461536, name='Gamma')
                      Clade(branch_length=0.11538461538461536, name='Beta')
                  Clade(branch_length=0.15384615384615383, name='Alpha')

    Build a NJ Tree::

      >>> njtree = constructor.nj(dm)
      >>> print(njtree)
      Tree(rooted=False)
          Clade(branch_length=0, name='Inner3')
              Clade(branch_length=0.18269230769230765, name='Alpha')
              Clade(branch_length=0.04807692307692307, name='Beta')
              Clade(branch_length=0.04807692307692307, name='Inner2')
                  Clade(branch_length=0.27884615384615385, name='Inner1')
                      Clade(branch_length=0.051282051282051266, name='Epsilon')
                      Clade(branch_length=0.10256410256410259, name='Delta')
                  Clade(branch_length=0.14423076923076922, name='Gamma')

    Same example, using the new Alignment class::

      >>> from Bio.Phylo.TreeConstruction import DistanceTreeConstructor
      >>> from Bio.Phylo.TreeConstruction import DistanceCalculator
      >>> from Bio import Align
      >>> aln = Align.read(open('TreeConstruction/msa.phy'), 'phylip')
      >>> constructor = DistanceTreeConstructor()
      >>> calculator = DistanceCalculator('identity')
      >>> dm = calculator.get_distance(aln)
      >>> upgmatree = constructor.upgma(dm)
      >>> print(upgmatree)
      Tree(rooted=True)
          Clade(branch_length=0, name='Inner4')
              Clade(branch_length=0.17948717948717946, name='Inner1')
                  Clade(branch_length=0.07692307692307693, name='Epsilon')
                  Clade(branch_length=0.07692307692307693, name='Delta')
              Clade(branch_length=0.10256410256410256, name='Inner3')
                  Clade(branch_length=0.038461538461538464, name='Inner2')
                      Clade(branch_length=0.11538461538461536, name='Gamma')
                      Clade(branch_length=0.11538461538461536, name='Beta')
                  Clade(branch_length=0.15384615384615383, name='Alpha')

    Build a NJ Tree::

      >>> njtree = constructor.nj(dm)
      >>> print(njtree)
      Tree(rooted=False)
          Clade(branch_length=0, name='Inner3')
              Clade(branch_length=0.18269230769230765, name='Alpha')
              Clade(branch_length=0.04807692307692307, name='Beta')
              Clade(branch_length=0.04807692307692307, name='Inner2')
                  Clade(branch_length=0.27884615384615385, name='Inner1')
                      Clade(branch_length=0.051282051282051266, name='Epsilon')
                      Clade(branch_length=0.10256410256410259, name='Delta')
                  Clade(branch_length=0.14423076923076922, name='Gamma')

    """

    methods = ["nj", "upgma", "wpgma"]

    def __init__(self, distance_calculator=None, method="nj"):
        """Initialize the class."""
        if distance_calculator is None or isinstance(
            distance_calculator, DistanceCalculator
        ):
            self.distance_calculator = distance_calculator
        else:
            raise TypeError("Must provide a DistanceCalculator object.")
        if method in self.methods:
            self.method = method
        else:
            raise TypeError(
                "Bad method: "
                + method
                + ". Available methods: "
                + ", ".join(self.methods)
            )

    def build_tree(self, msa):
        """Construct and return a Tree, Neighbor Joining, UPGMA or WPGMA."""
        if self.distance_calculator:
            dm = self.distance_calculator.get_distance(msa)
            tree = None
            if self.method == "upgma":
                tree = self.upgma(dm)
            elif self.method == "wpgma":
                tree = self.wpgma(dm)
            else:
                tree = self.nj(dm)
            return tree
        else:
            raise TypeError("Must provide a DistanceCalculator object.")

    def upgma(self, distance_matrix):
        """Construct and return an UPGMA tree.

        Constructs and returns an Unweighted Pair Group Method
        with Arithmetic mean (UPGMA) tree.

        The two closest clusters are joined at each step, and the distance
        from the new cluster to any other is the mean distance over all pairs
        of their members, so that every sequence counts equally. Before
        biop-ai 1.89 this method returned the WPGMA tree instead; see
        ``wpgma``.

        :Parameters:
            distance_matrix : DistanceMatrix
                The distance matrix for tree construction.

        """
        return self._pair_group(distance_matrix, weighted=False)

    def wpgma(self, distance_matrix):
        """Construct and return a WPGMA tree.

        Constructs and returns a Weighted Pair Group Method
        with Arithmetic mean (WPGMA) tree.

        This is UPGMA except that the distance from a new cluster to any
        other is the plain mean of the distances from its two parts, whatever
        their sizes, so that a sequence in the smaller part counts for more.
        Before biop-ai 1.89, ``upgma`` returned this tree.

        :Parameters:
            distance_matrix : DistanceMatrix
                The distance matrix for tree construction.

        """
        return self._pair_group(distance_matrix, weighted=True)

    def _pair_group(self, distance_matrix, weighted):
        """Construct a UPGMA tree, or a WPGMA tree if weighted (PRIVATE)."""
        if not isinstance(distance_matrix, DistanceMatrix):
            raise TypeError("Must provide a DistanceMatrix object.")
        distances = _float_distances(distance_matrix)
        if distances is not None:
            return self._pair_group_numpy(distance_matrix.names, distances, weighted)

        # make a copy of the distance matrix to be used
        dm = copy.deepcopy(distance_matrix)
        # init terminal clades
        clades = [BaseTree.Clade(None, name) for name in dm.names]
        # number of terminals in each cluster
        sizes = [1] * len(dm)
        # init minimum index
        min_i = 0
        min_j = 0
        inner_count = 0
        while len(dm) > 1:
            min_dist = dm[1, 0]
            # find minimum index
            for i in range(1, len(dm)):
                for j in range(0, i):
                    if min_dist >= dm[i, j]:
                        min_dist = dm[i, j]
                        min_i = i
                        min_j = j

            # create clade
            clade1 = clades[min_i]
            clade2 = clades[min_j]
            inner_count += 1
            inner_clade = BaseTree.Clade(None, "Inner" + str(inner_count))
            inner_clade.clades.append(clade1)
            inner_clade.clades.append(clade2)
            # assign branch length
            clade1.branch_length = min_dist * 1.0 / 2 - self._height_of(clade1)
            clade2.branch_length = min_dist * 1.0 / 2 - self._height_of(clade2)

            # update node list
            clades[min_j] = inner_clade
            del clades[min_i]

            # rebuild distance matrix,
            # set the distances of new node at the index of min_j,
            # weighting the two merged clusters by their sizes for UPGMA
            if weighted:
                size_i = size_j = 1
            else:
                size_i = sizes[min_i]
                size_j = sizes[min_j]
            for k in range(0, len(dm)):
                if k != min_i and k != min_j:
                    dm[min_j, k] = (size_i * dm[min_i, k] + size_j * dm[min_j, k]) / (
                        size_i + size_j
                    )
            sizes[min_j] += sizes[min_i]
            del sizes[min_i]

            dm.names[min_j] = "Inner" + str(inner_count)

            del dm[min_i]
        inner_clade.branch_length = 0
        return BaseTree.Tree(inner_clade)

    def _pair_group_numpy(self, names, D, weighted):
        """Construct a UPGMA or WPGMA tree from a float64 array (PRIVATE)."""
        n = len(names)
        D[np.diag_indices(n)] = np.inf

        # init terminal clades, cluster sizes, and heights
        clades = [BaseTree.Clade(None, name) for name in names]
        sizes = [1] * n
        heights = [0.0] * n
        inner_count = 0
        m = n
        while m > 1:
            # Find minimum distance; on ties, pick last (i, j) with i > j in row-major order
            row_mins = D[:m, :m].min(axis=1)
            min_i = m - 1 - int(np.argmin(row_mins[::-1]))
            min_j = min_i - 1 - int(np.argmin(D[min_i, :min_i][::-1]))
            min_dist = float(D[min_i, min_j])

            # create clade
            clade1 = clades[min_i]
            clade2 = clades[min_j]
            inner_count += 1
            inner_clade = BaseTree.Clade(None, "Inner" + str(inner_count))
            inner_clade.clades.append(clade1)
            inner_clade.clades.append(clade2)
            # assign branch length
            half_dist = min_dist * 1.0 / 2
            clade1.branch_length = half_dist - heights[min_i]
            clade2.branch_length = half_dist - heights[min_j]

            # update node list and heights
            clades[min_j] = inner_clade
            del clades[min_i]
            # Same sum as the clade height used to be computed from, so the
            # branch lengths match to the last bit
            heights[min_j] = max(
                heights[min_i] + clade1.branch_length,
                heights[min_j] + clade2.branch_length,
            )
            del heights[min_i]

            # rebuild distance matrix,
            # set the distances of new node at the index of min_j,
            # weighting the two merged clusters by their sizes for UPGMA
            if weighted:
                new_row = 0.5 * (D[min_i, :m] + D[min_j, :m])
            else:
                size_i = sizes[min_i]
                size_j = sizes[min_j]
                new_row = (size_i * D[min_i, :m] + size_j * D[min_j, :m]) / (
                    size_i + size_j
                )
            D[min_j, :m] = new_row
            D[:m, min_j] = new_row
            D[min_j, min_j] = np.inf

            sizes[min_j] += sizes[min_i]
            del sizes[min_i]

            _drop_index(D, min_i, m)
            m -= 1
        inner_clade.branch_length = 0
        return BaseTree.Tree(inner_clade)

    def nj(self, distance_matrix):
        """Construct and return a Neighbor Joining tree.

        :Parameters:
            distance_matrix : DistanceMatrix
                The distance matrix for tree construction.

        """
        if not isinstance(distance_matrix, DistanceMatrix):
            raise TypeError("Must provide a DistanceMatrix object.")
        if len(distance_matrix) > 2:
            distances = _float_distances(distance_matrix)
            if distances is not None:
                return self._nj_numpy(distance_matrix.names, distances)

        # make a copy of the distance matrix to be used
        dm = copy.deepcopy(distance_matrix)
        # init terminal clades
        clades = [BaseTree.Clade(None, name) for name in dm.names]
        # init node distance
        node_dist = [0] * len(dm)
        # init minimum index
        min_i = 0
        min_j = 0
        inner_count = 0
        # special cases for Minimum Alignment Matrices
        if len(dm) == 1:
            root = clades[0]

            return BaseTree.Tree(root, rooted=False)
        elif len(dm) == 2:
            # minimum distance will always be [1,0]
            min_i = 1
            min_j = 0
            clade1 = clades[min_i]
            clade2 = clades[min_j]
            clade1.branch_length = dm[min_i, min_j] / 2.0
            clade2.branch_length = dm[min_i, min_j] - clade1.branch_length
            inner_clade = BaseTree.Clade(None, "Inner")
            inner_clade.clades.append(clade1)
            inner_clade.clades.append(clade2)
            clades[0] = inner_clade
            root = clades[0]

            return BaseTree.Tree(root, rooted=False)
        while len(dm) > 2:
            # calculate nodeDist
            for i in range(0, len(dm)):
                node_dist[i] = 0
                for j in range(0, len(dm)):
                    node_dist[i] += dm[i, j]
                node_dist[i] = node_dist[i] / (len(dm) - 2)

            # find minimum distance pair
            min_dist = dm[1, 0] - node_dist[1] - node_dist[0]
            min_i = 0
            min_j = 1
            for i in range(1, len(dm)):
                for j in range(0, i):
                    temp = dm[i, j] - node_dist[i] - node_dist[j]
                    if min_dist > temp:
                        min_dist = temp
                        min_i = i
                        min_j = j
            # create clade
            clade1 = clades[min_i]
            clade2 = clades[min_j]
            inner_count += 1
            inner_clade = BaseTree.Clade(None, "Inner" + str(inner_count))
            inner_clade.clades.append(clade1)
            inner_clade.clades.append(clade2)
            # assign branch length
            clade1.branch_length = (
                dm[min_i, min_j] + node_dist[min_i] - node_dist[min_j]
            ) / 2.0
            clade2.branch_length = dm[min_i, min_j] - clade1.branch_length

            # update node list
            clades[min_j] = inner_clade
            del clades[min_i]

            # rebuild distance matrix,
            # set the distances of new node at the index of min_j
            for k in range(0, len(dm)):
                if k != min_i and k != min_j:
                    dm[min_j, k] = (
                        dm[min_i, k] + dm[min_j, k] - dm[min_i, min_j]
                    ) / 2.0

            dm.names[min_j] = "Inner" + str(inner_count)
            del dm[min_i]

        # set the last clade as one of the child of the inner_clade; read the
        # last distance first so an empty matrix raises IndexError, as before
        last_dist = dm[1, 0]
        return _nj_root(clades, inner_clade, last_dist)

    def _nj_numpy(self, names, D):
        """Construct a Neighbor Joining tree from a float64 array (PRIVATE).

        This takes three or more taxa; nj handles one or two itself.
        """
        n = len(names)
        # init terminal clades
        clades = [BaseTree.Clade(None, name) for name in names]

        triu_mask = np.triu(np.ones((n, n), dtype=bool))
        inner_count = 0
        m = n
        while m > 2:
            # calculate nodeDist
            node_dist = _sequential_sum(D[:m, :m]) / (m - 2)

            # find minimum distance pair (first in row-major lower-triangle order)
            q_mat = D[:m, :m] - node_dist[:, None] - node_dist[None, :]
            q_mat[triu_mask[:m, :m]] = np.inf
            flat_idx = int(np.argmin(q_mat))
            min_i, min_j = divmod(flat_idx, m)
            if min_i == 1 and min_j == 0:
                # Preserve historical child order when (1, 0) is the minimum
                min_i, min_j = 0, 1

            # create clade
            clade1 = clades[min_i]
            clade2 = clades[min_j]
            inner_count += 1
            inner_clade = BaseTree.Clade(None, "Inner" + str(inner_count))
            inner_clade.clades.append(clade1)
            inner_clade.clades.append(clade2)
            # assign branch length
            d_ij = float(D[min_i, min_j])
            clade1.branch_length = (
                d_ij + float(node_dist[min_i]) - float(node_dist[min_j])
            ) / 2.0
            clade2.branch_length = d_ij - clade1.branch_length

            # update node list
            clades[min_j] = inner_clade
            del clades[min_i]

            # rebuild distance matrix,
            # set the distances of new node at the index of min_j
            new_row = 0.5 * (D[min_i, :m] + D[min_j, :m] - d_ij)
            D[min_j, :m] = new_row
            D[:m, min_j] = new_row
            D[min_j, min_j] = 0.0

            _drop_index(D, min_i, m)
            m -= 1

        # set the last clade as one of the child of the inner_clade
        return _nj_root(clades, inner_clade, float(D[1, 0]))

    def _height_of(self, clade):
        """Calculate clade height -- the longest path to any terminal (PRIVATE)."""
        if clade.is_terminal():
            height = 0
        else:
            height = max(self._height_of(c) + c.branch_length for c in clade.clades)

        return height


# #################### Tree Scoring and Searching Classes #####################


class Scorer:
    """Base class for all tree scoring methods."""

    def get_score(self, tree, alignment):
        """Caller to get the score of a tree for the given alignment.

        This should be implemented in subclass.
        """
        raise NotImplementedError("Method not implemented!")


class TreeSearcher:
    """Base class for all tree searching methods."""

    def search(self, starting_tree, alignment):
        """Caller to search the best tree with a starting tree.

        This should be implemented in subclass.
        """
        raise NotImplementedError("Method not implemented!")


class NNITreeSearcher(TreeSearcher):
    """Tree searching with Nearest Neighbor Interchanges (NNI) algorithm.

    :Parameters:
        scorer : ParsimonyScorer
            parsimony scorer to calculate the parsimony score of
            different trees during NNI algorithm.

    """

    def __init__(self, scorer):
        """Initialize the class."""
        if isinstance(scorer, Scorer):
            self.scorer = scorer
        else:
            raise TypeError("Must provide a Scorer object.")

    def search(self, starting_tree, alignment):
        """Implement the TreeSearcher.search method.

        :Parameters:
           starting_tree : Tree
               starting tree of NNI method.
           alignment : Alignment or MultipleSeqAlignment object
               multiple sequence alignment used to calculate parsimony
               score of different NNI trees.

        """
        return self._nni(starting_tree, alignment)

    def _nni(self, starting_tree, alignment):
        """Search for the best parsimony tree using the NNI algorithm (PRIVATE)."""
        best_tree = starting_tree
        while True:
            best_score = self.scorer.get_score(best_tree, alignment)
            temp = best_score
            for t in self._get_neighbors(best_tree):
                score = self.scorer.get_score(t, alignment)
                if score < best_score:
                    best_score = score
                    best_tree = t
            # stop if no smaller score exist
            if best_score >= temp:
                break
        return best_tree

    def _get_neighbors(self, tree):
        """Get all neighbor trees of the given tree (PRIVATE).

        Currently only for binary rooted trees.
        """
        # make child to parent dict
        parents = {}
        for clade in tree.find_clades():
            if clade != tree.root:
                node_path = tree.get_path(clade)
                # cannot get the parent if the parent is root. Bug?
                if len(node_path) == 1:
                    parents[clade] = tree.root
                else:
                    parents[clade] = node_path[-2]
        neighbors = []
        root_childs = []
        for clade in tree.get_nonterminals(order="level"):
            if clade == tree.root:
                left = clade.clades[0]
                right = clade.clades[1]
                root_childs.append(left)
                root_childs.append(right)
                if not left.is_terminal() and not right.is_terminal():
                    # make changes around the left_left clade
                    # left_left = left.clades[0]
                    left_right = left.clades[1]
                    right_left = right.clades[0]
                    right_right = right.clades[1]
                    # neighbor 1 (left_left + right_right)
                    del left.clades[1]
                    del right.clades[1]
                    left.clades.append(right_right)
                    right.clades.append(left_right)
                    temp_tree = copy.deepcopy(tree)
                    neighbors.append(temp_tree)
                    # neighbor 2 (left_left + right_left)
                    del left.clades[1]
                    del right.clades[0]
                    left.clades.append(right_left)
                    right.clades.append(right_right)
                    temp_tree = copy.deepcopy(tree)
                    neighbors.append(temp_tree)
                    # change back (left_left + left_right)
                    del left.clades[1]
                    del right.clades[0]
                    left.clades.append(left_right)
                    right.clades.insert(0, right_left)
            elif clade in root_childs:
                # skip root child
                continue
            else:
                # method for other clades
                # make changes around the parent clade
                left = clade.clades[0]
                right = clade.clades[1]
                parent = parents[clade]
                if clade == parent.clades[0]:
                    sister = parent.clades[1]
                    # neighbor 1 (parent + right)
                    del parent.clades[1]
                    del clade.clades[1]
                    parent.clades.append(right)
                    clade.clades.append(sister)
                    temp_tree = copy.deepcopy(tree)
                    neighbors.append(temp_tree)
                    # neighbor 2 (parent + left)
                    del parent.clades[1]
                    del clade.clades[0]
                    parent.clades.append(left)
                    clade.clades.append(right)
                    temp_tree = copy.deepcopy(tree)
                    neighbors.append(temp_tree)
                    # change back (parent + sister)
                    del parent.clades[1]
                    del clade.clades[0]
                    parent.clades.append(sister)
                    clade.clades.insert(0, left)
                else:
                    sister = parent.clades[0]
                    # neighbor 1 (parent + right)
                    del parent.clades[0]
                    del clade.clades[1]
                    parent.clades.insert(0, right)
                    clade.clades.append(sister)
                    temp_tree = copy.deepcopy(tree)
                    neighbors.append(temp_tree)
                    # neighbor 2 (parent + left)
                    del parent.clades[0]
                    del clade.clades[0]
                    parent.clades.insert(0, left)
                    clade.clades.append(right)
                    temp_tree = copy.deepcopy(tree)
                    neighbors.append(temp_tree)
                    # change back (parent + sister)
                    del parent.clades[0]
                    del clade.clades[0]
                    parent.clades.insert(0, sister)
                    clade.clades.insert(0, left)
        return neighbors


# ######################## Parsimony Classes ##########################


def _informative_columns(alignment):
    """Return the columns with different letters as a 2D uint8 array (PRIVATE).

    Each row of the array has the letters that ``alignment[:, i]`` gives for
    one row of the alignment. Returns None unless the alignment is a plain
    Alignment or MultipleSeqAlignment of SeqRecord objects with a Seq or
    MutableSeq, and its rows can be read and are as long as the first one.
    Records with features are also not read from an Alignment.
    """
    if type(alignment) is MultipleSeqAlignment:
        records = list(alignment)
    elif type(alignment) is Alignment:
        records = alignment.sequences
    else:
        return None
    if not all(
        type(record) is SeqRecord and type(record.seq) in (Seq, MutableSeq)
        for record in records
    ):
        return None
    length = len(alignment[0])
    try:
        if type(alignment) is Alignment:
            if any(record.features for record in records):
                return None  # np.array may slice these, and so warn or fail
            arr = np.array(alignment).view(np.uint8)
        else:
            data = b"".join([bytes(record.seq) for record in records])
            if any(len(record.seq) != length for record in records):
                return None
            arr = np.frombuffer(data, dtype=np.uint8).reshape(len(records), length)
    except (TypeError, ValueError):  # for example, an undefined sequence
        return None
    if arr.shape != (len(records), length):
        return None
    return arr[:, (arr != arr[0]).any(axis=0)]


def _fitch_score(clades, rows, arr, letters):
    """Return the Fitch score of all columns of arr (PRIVATE).

    Arguments:
     - clades  - the internal clades, children before parents.
     - rows    - dictionary from each terminal clade to its row in arr.
     - arr     - the letters, as a (taxa x columns) uint8 array.
     - letters - the different letters in arr, at most 64.

    The set of states of a clade in a column is an integer with one bit for
    each letter.
    """
    bits = np.zeros(256, dtype=np.min_scalar_type(1 << (len(letters) - 1)))
    bits[letters] = [1 << i for i in range(len(letters))]
    states = {}
    score = 0
    for clade in clades:
        # A child's states are not needed after this, so they are dropped
        left, right = (
            bits[arr[rows[child]]] if child in rows else states.pop(child)
            for child in clade.clades[:2]
        )
        state = left & right
        disjoint = state == 0
        score += int(np.count_nonzero(disjoint))
        np.bitwise_or(left, right, out=state, where=disjoint)
        states[clade] = state
    return score


def _step_costs(matrix, num_additions):
    """Return the scoring matrix as arrays for _sankoff_score (PRIVATE).

    Returns the matrix as a float64 array, and a boolean array that is True
    where the entry is a float rather than an int. Returns None if an entry
    is of another type, nan or minus infinity, or if a sum of num_additions
    entries might be too large for float64 arithmetic to be exact for ints.
    """
    names = matrix.names
    entries = [[matrix[name1, name2] for name2 in names] for name1 in names]
    limit = 2**53 // num_additions
    for row in entries:
        for value in row:
            if type(value) is not int and type(value) is not float:
                return None
            if not (abs(value) <= limit or value == float("inf")):
                return None
    is_float = np.array([[type(value) is float for value in row] for row in entries])
    # adding 0.0 turns -0.0 into 0.0, as adding the score 0 of a letter does
    return np.array(entries, dtype=np.float64) + 0.0, is_float


def _sankoff_score(clades, rows, arr, codes, costs, is_float):
    """Return the Sankoff score of all columns of arr (PRIVATE).

    Arguments:
     - clades   - the internal clades, children before parents.
     - rows     - dictionary from each terminal clade to its row in arr.
     - arr      - the letters, as a (taxa x columns) uint8 array.
     - codes    - the index in the scoring matrix of each letter.
     - costs    - the scoring matrix, as a float64 array.
     - is_float - True for the entries that are floats, False for ints.

    Adding up Python numbers gives an int if they are all ints. If the matrix
    has both types, this follows the types of the entries that make up each
    minimum (the first one, if several are equal) to return the same type.
    """
    size = len(costs)
    any_float = is_float.all()  # whether any column has a float score
    mixed = is_float.any() and not any_float

    def step(child, letters):
        """Return the lowest cost below child for each state of its parent."""
        if child in rows:
            index = codes[letters[rows[child]]]
            return costs[:, index], is_float[:, index] if mixed else None
        below, below_float = scores.pop(child)
        best = np.full(below.shape, np.inf)
        best_float = np.ones(below.shape, dtype=bool) if mixed else None
        for state in range(size):
            total = costs[:, state, np.newaxis] + below[state]
            if mixed:
                total_float = is_float[:, state, np.newaxis] | below_float[state]
                np.copyto(best_float, total_float, where=total < best)
            np.minimum(best, total, out=best)
        return best, best_float

    column_scores = np.empty(arr.shape[1])
    # Blocks of columns keep the arrays small, whatever the alignment length
    block = max(1, 32768 // size)
    for start in range(0, arr.shape[1], block):
        letters = arr[:, start : start + block]
        scores = {}
        for clade in clades:
            left, left_float = step(clade.clades[0], letters)
            right, right_float = step(clade.clades[1], letters)
            scores[clade] = left + right, left_float | right_float if mixed else None
        root, root_float = scores[clade]
        column_scores[start : start + block] = root.min(axis=0)
        if mixed:
            first = root.argmin(axis=0)
            any_float |= root_float[first, np.arange(len(first))].any()
    # one at a time from left to right, as sum() may round differently
    score = np.cumsum(column_scores)[-1].item()
    return score if any_float else int(score)


class ParsimonyScorer(Scorer):
    """Parsimony scorer with a scoring matrix.

    This is a combination of Fitch algorithm and Sankoff algorithm.
    See ParsimonyTreeConstructor for usage.

    :Parameters:
        matrix : _Matrix
            scoring matrix used in parsimony score calculation.

    """

    def __init__(self, matrix=None):
        """Initialize the class."""
        if not matrix or isinstance(matrix, _Matrix):
            self.matrix = matrix
        else:
            raise TypeError("Must provide a _Matrix object.")

    def get_score(self, tree, alignment):
        """Calculate parsimony score using the Fitch algorithm.

        Calculate and return the parsimony score given a tree and the
        MSA using either the Fitch algorithm (without a penalty matrix)
        or the Sankoff algorithm (with a matrix).
        """
        # make sure the tree is rooted and bifurcating
        if not tree.is_bifurcating():
            raise ValueError("The tree provided should be bifurcating.")
        if not tree.rooted:
            tree.root_at_midpoint()
        # sort tree terminals and alignment
        terms = tree.get_terminals()
        terms.sort(key=lambda term: term.name)
        alignment.sort()
        if isinstance(alignment, MultipleSeqAlignment):
            if not all(t.name == a.id for t, a in zip(terms, alignment)):
                raise ValueError(
                    "Taxon names of the input tree should be the same with the alignment."
                )
        else:  # Alignment object
            if not all(t.name == s.id for t, s in zip(terms, alignment.sequences)):
                raise ValueError(
                    "Taxon names of the input tree should be the same with the alignment."
                )
        # term_align = dict(zip(terms, alignment))
        score = self._vector_score(tree, terms, alignment)
        if score is not None:
            return score
        # Score the columns one by one
        score = 0
        for i in range(len(alignment[0])):
            # parsimony score for column_i
            score_i = 0
            # get column
            column_i = alignment[:, i]
            # skip non-informative column
            if column_i == len(column_i) * column_i[0]:
                continue

            # start calculating score_i using the tree and column_i

            # Fitch algorithm without the penalty matrix
            if not self.matrix:
                # init by mapping terminal clades and states in column_i
                clade_states = dict(zip(terms, [{c} for c in column_i]))
                for clade in tree.get_nonterminals(order="postorder"):
                    clade_childs = clade.clades
                    left_state = clade_states[clade_childs[0]]
                    right_state = clade_states[clade_childs[1]]
                    state = left_state & right_state
                    if not state:
                        state = left_state | right_state
                        score_i += 1
                    clade_states[clade] = state
            # Sankoff algorithm with the penalty matrix
            else:
                inf = float("inf")
                # init score arrays for terminal clades
                alphabet = self.matrix.names
                length = len(alphabet)
                clade_scores = {}
                for j in range(len(column_i)):
                    array = [inf] * length
                    index = alphabet.index(column_i[j])
                    array[index] = 0
                    clade_scores[terms[j]] = array
                # bottom up calculation
                for clade in tree.get_nonterminals(order="postorder"):
                    clade_childs = clade.clades
                    left_score = clade_scores[clade_childs[0]]
                    right_score = clade_scores[clade_childs[1]]
                    array = []
                    for m in range(length):
                        min_l = inf
                        min_r = inf
                        for n in range(length):
                            sl = self.matrix[alphabet[m], alphabet[n]] + left_score[n]
                            sr = self.matrix[alphabet[m], alphabet[n]] + right_score[n]
                            if min_l > sl:
                                min_l = sl
                            if min_r > sr:
                                min_r = sr
                        array.append(min_l + min_r)
                    clade_scores[clade] = array
                # minimum from root score
                score_i = min(array)
                # TODO: resolve internal states
            score += score_i
        return score

    def _vector_score(self, tree, terms, alignment):
        """Return the score using numpy on all columns at once (PRIVATE).

        It returns None, so that get_score goes through the columns one by
        one, for any input that might not give exactly the same result, or
        exception, here: a tree and an alignment that do not have the same
        number of taxa, or have only one; a tree with the same clade object
        in two places; rows that _informative_columns does not read; more
        than 64 different letters, without a matrix; a matrix class with its
        own lookup; a letter that is not in the matrix; or matrix entries that
        _step_costs does not take.
        """
        num_rows = len(alignment)
        if num_rows != len(terms) or num_rows < 2:
            return None
        arr = _informative_columns(alignment)
        if arr is None:
            return None
        if arr.shape[1] == 0:
            return 0
        seen = np.zeros(256, dtype=bool)
        for row in arr:
            seen[row] = True
        letters = np.flatnonzero(seen).tolist()
        clades = tree.get_nonterminals(order="postorder")
        if len(set(clades)) != len(clades):
            return None
        rows = {term: i for i, term in enumerate(terms)}
        if not self.matrix:
            if len(letters) > 64:
                return None
            return _fitch_score(clades, rows, arr, letters)
        if type(self.matrix).__getitem__ is not _Matrix.__getitem__:
            return None
        alphabet = self.matrix.names
        codes = np.zeros(256, dtype=np.intp)
        for letter in letters:
            if chr(letter) not in alphabet:
                return None
            codes[letter] = alphabet.index(chr(letter))
        costs = _step_costs(self.matrix, 2 * num_rows * arr.shape[1])
        if costs is None:
            return None
        return _sankoff_score(clades, rows, arr, codes, *costs)


class ParsimonyTreeConstructor(TreeConstructor):
    """Parsimony tree constructor.

    :Parameters:
        searcher : TreeSearcher
            tree searcher to search the best parsimony tree.
        starting_tree : Tree
            starting tree provided to the searcher.

    Examples
    --------
    We will load an alignment, and then load various trees which have already been computed from it::

      >>> from Bio import AlignIO, Phylo
      >>> aln = AlignIO.read(open('TreeConstruction/msa.phy'), 'phylip')
      >>> print(aln)
      Alignment with 5 rows and 13 columns
      AACGTGGCCACAT Alpha
      AAGGTCGCCACAC Beta
      CAGTTCGCCACAA Gamma
      GAGATTTCCGCCT Delta
      GAGATCTCCGCCC Epsilon

    Load a starting tree::

      >>> starting_tree = Phylo.read('TreeConstruction/nj.tre', 'newick')
      >>> print(starting_tree)
      Tree(rooted=False, weight=1.0)
          Clade(branch_length=0.0, name='Inner3')
              Clade(branch_length=0.01421, name='Inner2')
                  Clade(branch_length=0.23927, name='Inner1')
                      Clade(branch_length=0.08531, name='Epsilon')
                      Clade(branch_length=0.13691, name='Delta')
                  Clade(branch_length=0.2923, name='Alpha')
              Clade(branch_length=0.07477, name='Beta')
              Clade(branch_length=0.17523, name='Gamma')

    Build the Parsimony tree from the starting tree::

      >>> scorer = Phylo.TreeConstruction.ParsimonyScorer()
      >>> searcher = Phylo.TreeConstruction.NNITreeSearcher(scorer)
      >>> constructor = Phylo.TreeConstruction.ParsimonyTreeConstructor(searcher, starting_tree)
      >>> pars_tree = constructor.build_tree(aln)
      >>> print(pars_tree)
      Tree(rooted=True, weight=1.0)
          Clade(branch_length=0.0)
              Clade(branch_length=0.19732999999999998, name='Inner1')
                  Clade(branch_length=0.13691, name='Delta')
                  Clade(branch_length=0.08531, name='Epsilon')
              Clade(branch_length=0.04194000000000003, name='Inner2')
                  Clade(branch_length=0.01421, name='Inner3')
                      Clade(branch_length=0.17523, name='Gamma')
                      Clade(branch_length=0.07477, name='Beta')
                  Clade(branch_length=0.2923, name='Alpha')

    Same example, using the new Alignment class::

      >>> from Bio import Align, Phylo
      >>> alignment = Align.read(open('TreeConstruction/msa.phy'), 'phylip')
      >>> print(alignment)
      Alpha             0 AACGTGGCCACAT 13
      Beta              0 AAGGTCGCCACAC 13
      Gamma             0 CAGTTCGCCACAA 13
      Delta             0 GAGATTTCCGCCT 13
      Epsilon           0 GAGATCTCCGCCC 13
      <BLANKLINE>

    Load a starting tree::

      >>> starting_tree = Phylo.read('TreeConstruction/nj.tre', 'newick')
      >>> print(starting_tree)
      Tree(rooted=False, weight=1.0)
          Clade(branch_length=0.0, name='Inner3')
              Clade(branch_length=0.01421, name='Inner2')
                  Clade(branch_length=0.23927, name='Inner1')
                      Clade(branch_length=0.08531, name='Epsilon')
                      Clade(branch_length=0.13691, name='Delta')
                  Clade(branch_length=0.2923, name='Alpha')
              Clade(branch_length=0.07477, name='Beta')
              Clade(branch_length=0.17523, name='Gamma')

    Build the Parsimony tree from the starting tree::

      >>> scorer = Phylo.TreeConstruction.ParsimonyScorer()
      >>> searcher = Phylo.TreeConstruction.NNITreeSearcher(scorer)
      >>> constructor = Phylo.TreeConstruction.ParsimonyTreeConstructor(searcher, starting_tree)
      >>> pars_tree = constructor.build_tree(alignment)
      >>> print(pars_tree)
      Tree(rooted=True, weight=1.0)
          Clade(branch_length=0.0)
              Clade(branch_length=0.19732999999999998, name='Inner1')
                  Clade(branch_length=0.13691, name='Delta')
                  Clade(branch_length=0.08531, name='Epsilon')
              Clade(branch_length=0.04194000000000003, name='Inner2')
                  Clade(branch_length=0.01421, name='Inner3')
                      Clade(branch_length=0.17523, name='Gamma')
                      Clade(branch_length=0.07477, name='Beta')
                  Clade(branch_length=0.2923, name='Alpha')

    """

    def __init__(self, searcher, starting_tree=None):
        """Initialize the class."""
        self.searcher = searcher
        self.starting_tree = starting_tree

    def build_tree(self, alignment):
        """Build the tree.

        :Parameters:
            alignment : MultipleSeqAlignment
                multiple sequence alignment to calculate parsimony tree.

        """
        # if starting_tree is none,
        # create a upgma tree with 'identity' scoring matrix
        if self.starting_tree is None:
            dtc = DistanceTreeConstructor(DistanceCalculator("identity"), "upgma")
            self.starting_tree = dtc.build_tree(alignment)
        return self.searcher.search(self.starting_tree, alignment)


if __name__ == "__main__":
    from Bio._utils import run_doctest

    run_doctest()
