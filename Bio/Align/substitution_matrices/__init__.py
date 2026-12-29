# Copyright 2019 by Michiel de Hoon.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Substitution matrices."""

__all__ = [
    "Array",
    "load",
    "read",
]

import inspect
import os
import string

import numpy as np

from Bio.Align.substitution_matrices import _arraycore
from Bio.File import as_handle

# The elements in the results of these numpy functions do not correspond to
# letters, even if there happen to be as many of them.
_position_functions = frozenset((np.gradient, np.roll, np.unique))


def _keeps_alphabet(shape, alphabet, *sources):
    """Check if a result calculated from arrays labelled by alphabet is too.

    Arguments:
     - shape - the shape of the result;
     - alphabet - the alphabet of the arrays it was calculated from, or None;
     - sources - the shapes of the arrays it was calculated from.

    Every axis of the result must have one entry for each letter. The one
    exception is a vector turned into a single row or column, such as
    ``background[:, None]``, as used to calculate an outer product. A single
    row or column of a matrix does not qualify, as looking up a letter along
    its short axis would silently return the score of another letter.

    A reduction with ``keepdims=True`` is never labelled. For an alphabet of
    one letter its shape does fit, so the callers check for keepdims first.
    """
    if alphabet is None:
        return False
    n = len(alphabet)
    if shape in ((n,), (n, n)):
        return True
    return shape in ((n, 1), (1, n)) and (n, n) not in sources


def _drop_label(result):
    """Replace each Array not labelled by its alphabet by a plain numpy array.

    Its alphabet is None, or, if numpy changed the shape after creating the
    Array (as ``view`` does for a data type of another size), does not fit.
    """
    if isinstance(result, Array):
        if not _keeps_alphabet(result.shape, result.alphabet):
            return result.view(np.ndarray)
    elif isinstance(result, (list, tuple)):
        items = [_drop_label(item) for item in result]
        if any(new is not old for new, old in zip(items, result)):
            if hasattr(result, "_make"):  # namedtuple
                return result._make(items)
            return type(result)(items)
    return result


def _as_plain(value):
    """Return a plain numpy array if value is an Array, otherwise value."""
    return value.view(np.ndarray) if isinstance(value, Array) else value


def _wrap_method(name):
    """Wrap a numpy method that may return an array of a different shape.

    These methods are implemented in C, and create the Array they return
    without calling __array_function__ or __array_ufunc__.
    """
    method = getattr(np.ndarray, name)

    def wrapper(self, *args, **kwargs):
        result = method(self, *args, **kwargs)
        if self.alphabet is None:
            return result
        if kwargs.get("keepdims") and kwargs.get("out") is None:
            return _as_plain(result)
        return _drop_label(result)

    wrapper.__name__ = name
    wrapper.__qualname__ = f"Array.{name}"
    wrapper.__doc__ = (
        f"Call numpy.ndarray.{name}; if letters do not apply, return a plain array."
    )
    return wrapper


# These numpy functions calculate order statistics by sorting the data, so
# their intermediate results are not in the order of the alphabet.
_order_statistics = frozenset(
    (
        np.median,
        np.nanmedian,
        np.percentile,
        np.nanpercentile,
        np.quantile,
        np.nanquantile,
    )
)


class Array(_arraycore.Array):
    """numpy array subclass indexed by integers and by letters."""

    def __new__(cls, alphabet=None, dims=None, data=None, dtype=float):
        """Create a new Array instance."""
        if isinstance(data, dict):
            if dims is not None:
                raise ValueError("dims must be None if data is a dict")
            if alphabet is None:
                letters = []
                single_letters = True
                for key in data:
                    if isinstance(key, str):
                        if dims is None:
                            dims = 1
                        elif dims != 1:
                            raise ValueError("inconsistent dimensions in data")
                        if len(key) != 1:
                            single_letters = False
                        letters.append(key)
                    elif isinstance(key, tuple):
                        if dims is None:
                            dims = len(key)
                        elif dims != len(key):
                            raise ValueError("inconsistent dimensions in data")
                        if dims == 1:
                            (letter,) = key
                            if not isinstance(letter, str):
                                raise ValueError("expected string")
                            if len(letter) != 1:
                                single_letters = False
                            letters.append(letter)
                        elif dims == 2:
                            for letter in key:
                                if not isinstance(letter, str):
                                    raise ValueError("expected string")
                                if len(letter) != 1:
                                    single_letters = False
                                letters.append(letter)
                        else:
                            raise ValueError(
                                "data array should be 1- or 2- dimensional "
                                "(found %d dimensions) in key" % dims
                            )
                    else:
                        raise ValueError("expected string or tuple")
                letters = sorted(set(letters))
                if single_letters:
                    alphabet = "".join(letters)
                else:
                    alphabet = tuple(letters)
            else:
                if not isinstance(alphabet, (str, tuple)):
                    raise ValueError("alphabet should be a string or a tuple")
                alphabet_set = set()
                for letter in alphabet:
                    if letter in alphabet_set:
                        raise ValueError(f"alphabet contains '{letter}' more than once")
                    alphabet_set.add(letter)
                for key in data:
                    if key in alphabet_set:
                        key_dims = 1
                    elif isinstance(key, tuple):
                        key_dims = len(key)
                        if key_dims not in (1, 2):
                            raise ValueError(
                                "data array should be 1- or 2- dimensional "
                                "(found %d dimensions) in key" % key_dims
                            )
                        for letter in key:
                            if letter not in alphabet_set:
                                raise ValueError(
                                    f"data contains key {letter!r} not in alphabet"
                                )
                    else:
                        raise ValueError(f"data contains key {key!r} not in alphabet")
                    if dims is None:
                        dims = key_dims
                    elif dims != key_dims:
                        raise ValueError("inconsistent dimensions in data")
            n = len(alphabet)
            if dims == 1:
                shape = (n,)
            elif dims == 2:
                shape = (n, n)
            else:  # dims is None
                raise ValueError("data is an empty dictionary")
            obj = super().__new__(cls, shape, dtype)
            if dims == 1:
                # A letter can be given as itself or as a 1-tuple
                known = set(alphabet)
                values = {
                    key if key in known else key[0]: value
                    for key, value in data.items()
                }
                if len(values) < len(data):
                    raise ValueError("data contains the same letter twice")
                for i, letter in enumerate(alphabet):
                    obj[i] = values.get(letter, 0.0)
            elif dims == 2:
                for i1, letter1 in enumerate(alphabet):
                    for i2, letter2 in enumerate(alphabet):
                        obj[i1, i2] = data.get((letter1, letter2), 0.0)
        else:
            if alphabet is None:
                alphabet = string.ascii_uppercase
            elif not (isinstance(alphabet, (str, tuple))):
                raise ValueError("alphabet should be a string or a tuple")
            n = len(alphabet)
            if data is None:
                if dims is None:
                    dims = 1
                elif dims not in (1, 2):
                    raise ValueError(f"dims should be 1 or 2 (found {dims})")
                shape = (n,) * dims
            else:
                if dims is None:
                    shape = data.shape
                    dims = len(shape)
                    if dims == 1:
                        pass
                    elif dims == 2:
                        if shape[0] != shape[1]:
                            raise ValueError("data array is not square")
                    else:
                        raise ValueError(
                            "data array should be 1- or 2- dimensional "
                            "(found %d dimensions) " % dims
                        )
                else:
                    shape = (n,) * dims
                    if data.shape != shape:
                        raise ValueError(
                            "data shape has inconsistent shape (expected (%s), found (%s))"
                            % (shape, data.shape)
                        )
            obj = super().__new__(cls, shape, dtype)
            if data is None:
                obj[:] = 0.0
            else:
                obj[:] = data
        obj.alphabet = alphabet
        return obj

    def __array_finalize__(self, obj):
        try:
            alphabet = obj.alphabet
        except AttributeError:
            # None, or plain numpy array
            pass
        else:
            # If the alphabet does not fit, leave it unset. Python does not
            # allow us to change the type of self here, so the methods below
            # replace such an Array by a plain numpy array.
            if _keeps_alphabet(self.shape, alphabet, obj.shape):
                self.alphabet = alphabet

    def _convert_key(self, key):
        if isinstance(key, tuple):
            indices = []
            for index in key:
                if isinstance(index, str):
                    try:
                        index = self.alphabet.index(index)
                    except ValueError:
                        raise IndexError(f"'{index}'") from None
                indices.append(index)
            key = tuple(indices)
        elif isinstance(key, str):
            try:
                key = self.alphabet.index(key)
            except ValueError:
                raise IndexError(f"'{key}'") from None
        return key

    def __getitem__(self, key):
        key = self._convert_key(key)
        value = np.ndarray.__getitem__(self, key)
        if value.ndim == 0:
            return value.item()
        if value.alphabet is None or self._is_matrix_mask(key):
            return value.view(np.ndarray)
        return value.view(Array)

    def _is_matrix_mask(self, key):
        # The number of elements selected by a boolean matrix may happen to be
        # equal to the number of letters, but they do not correspond to them.
        if self.ndim != 2:
            return False
        items = key if isinstance(key, tuple) else (key,)
        return any(
            isinstance(item, (list, np.ndarray))
            and np.ndim(item) == 2
            and np.asarray(item).dtype == bool
            for item in items
        )

    def __setitem__(self, key, value):
        key = self._convert_key(key)
        np.ndarray.__setitem__(self, key, value)

    def __contains__(self, key):
        # Follow dict definition of __contains__
        return key in self.keys()

    def __array_prepare__(self, out_arr, context=None):
        # needed for numpy older than 1.13.0
        ufunc, inputs, i = context
        alphabet = self.alphabet
        for arg in inputs:
            if isinstance(arg, Array):
                if arg.alphabet != alphabet:
                    raise ValueError("alphabets are inconsistent")
        return np.ndarray.__array_prepare__(self, out_arr, context)

    def __array_wrap__(self, out_arr, context=None, return_scalar=False):
        # numpy 2.0 and later provide return_scalar, and warn if we do not take it
        if out_arr.ndim == 0:
            return out_arr[()] if return_scalar else np.asarray(out_arr)
        if len(out_arr) == 1:
            return out_arr[0]
        return np.ndarray.__array_wrap__(self, out_arr, context)

    argmax = _wrap_method("argmax")
    argmin = _wrap_method("argmin")
    argpartition = _wrap_method("argpartition")
    argsort = _wrap_method("argsort")
    choose = _wrap_method("choose")
    cumprod = _wrap_method("cumprod")
    cumsum = _wrap_method("cumsum")
    diagonal = _wrap_method("diagonal")
    dot = _wrap_method("dot")
    getfield = _wrap_method("getfield")
    repeat = _wrap_method("repeat")
    reshape = _wrap_method("reshape")
    searchsorted = _wrap_method("searchsorted")
    squeeze = _wrap_method("squeeze")
    trace = _wrap_method("trace")
    view = _wrap_method("view")

    def flatten(self, order="C"):
        """Return a flattened copy; for a matrix, this is a plain numpy array."""
        return _drop_label(np.ndarray.flatten(self, order))

    def ravel(self, order="C"):
        """Return a flattened array; for a matrix, this is a plain numpy array."""
        return _drop_label(np.ndarray.ravel(self, order))

    def take(self, indices, axis=None, out=None, mode="raise"):
        """Return the elements at the given indices along the given axis."""
        array = self
        if axis is None and self.ndim == 2:
            # Indices into the flattened matrix do not correspond to letters.
            array = self.view(np.ndarray)
        return _drop_label(np.ndarray.take(array, indices, axis, out, mode))

    def compress(self, condition, axis=None, out=None):
        """Return the elements for which condition is true along the given axis."""
        array = self
        if axis is None and self.ndim == 2:
            array = self.view(np.ndarray)
        return _drop_label(np.ndarray.compress(array, condition, axis, out))

    @property
    def flat(self):
        """Iterator over the elements; its slices are plain numpy arrays."""
        return self.view(np.ndarray).flat

    @flat.setter
    def flat(self, value):
        self.view(np.ndarray).flat = value

    def __array_function__(self, func, types, args, kwargs):
        if func in _order_statistics:
            return self._order_statistic(func, types, args, kwargs)
        if func in _position_functions:
            args = tuple(_as_plain(arg) for arg in args)
            kwargs = {key: _as_plain(arg) for key, arg in kwargs.items()}
        result = super().__array_function__(func, types, args, kwargs)
        if self.alphabet is None:
            return result
        return _drop_label(result)

    def _order_statistic(self, func, types, args, kwargs):
        # Calculate from plain numpy arrays, and label the result afterwards.
        bound = inspect.signature(func).bind(*args, **kwargs)
        arguments = bound.arguments
        a = arguments["a"]
        for key, value in arguments.items():
            if key != "out":
                arguments[key] = _as_plain(value)
        result = super().__array_function__(func, types, bound.args, bound.kwargs)
        if (
            isinstance(a, Array)
            and arguments.get("out") is None
            and isinstance(result, np.ndarray)
            # With several quantiles, the first axis is not that of the letters.
            and np.ndim(arguments.get("q", 0)) == 0
            and not arguments.get("keepdims")
            and _keeps_alphabet(result.shape, a.alphabet, a.shape)
        ):
            result = result.view(Array)
            result.alphabet = a.alphabet
        return result

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        args = []
        alphabet = self.alphabet
        shapes = []
        for arg in inputs:
            if isinstance(arg, Array):
                if arg.alphabet != alphabet:
                    raise ValueError("alphabets are inconsistent")
                args.append(arg.view(np.ndarray))
                shapes.append(arg.shape)
            else:
                args.append(arg)

        outputs = kwargs.pop("out", None)
        if outputs:
            out_args = []
            for arg in outputs:
                if isinstance(arg, Array):
                    if arg.alphabet != alphabet:
                        raise ValueError("alphabets are inconsistent")
                    out_args.append(arg.view(np.ndarray))
                else:
                    out_args.append(arg)
            kwargs["out"] = tuple(out_args)
        else:
            outputs = (None,) * ufunc.nout

        raw_results = super().__array_ufunc__(ufunc, method, *args, **kwargs)
        if raw_results is NotImplemented:
            return NotImplemented

        if method == "at":
            return

        if ufunc.nout == 1:
            raw_results = (raw_results,)

        results = []
        for raw_result, output in zip(raw_results, outputs):
            if raw_result.ndim == 0:
                result = raw_result
            elif output is None:
                result = np.asarray(raw_result)
                if not kwargs.get("keepdims") and _keeps_alphabet(
                    result.shape, alphabet, *shapes
                ):
                    result = result.view(Array)
                    result.alphabet = alphabet
            else:
                result = output
            results.append(result)

        return results[0] if len(results) == 1 else results

    def __reduce__(self):
        import pickle

        values = np.array(self)
        state = pickle.dumps(values)
        alphabet = self.alphabet
        dims = len(self.shape)
        dtype = self.dtype
        arguments = (Array, alphabet, dims, None, dtype)
        return (Array.__new__, arguments, state)

    def __setstate__(self, state):
        import pickle

        self[:, :] = pickle.loads(state)

    def get(self, key, value=None):
        """Return the value of the key if found; return value otherwise."""
        try:
            return self[key]
        except IndexError:
            return value

    def items(self):
        """Return an iterator of (key, value) pairs in the array."""
        dims = len(self.shape)
        if dims == 1:
            for index, key in enumerate(self.alphabet):
                value = np.ndarray.__getitem__(self, index)
                yield key, value
        elif dims == 2:
            for i1, c1 in enumerate(self.alphabet):
                for i2, c2 in enumerate(self.alphabet):
                    key = (c1, c2)
                    value = np.ndarray.__getitem__(self, (i1, i2))
                    yield key, value
        else:
            raise RuntimeError(f"array has unexpected shape {self.shape}")

    def keys(self):
        """Return a tuple with the keys associated with the array."""
        dims = len(self.shape)
        alphabet = self.alphabet
        if dims == 1:
            return tuple(alphabet)
        elif dims == 2:
            return tuple((c1, c2) for c2 in alphabet for c1 in alphabet)
        else:
            raise RuntimeError(f"array has unexpected shape {self.shape}")

    def values(self):
        """Return a tuple with the values stored in the array."""
        dims = len(self.shape)
        alphabet = self.alphabet
        if dims == 1:
            return tuple(self)
        elif dims == 2:
            n1, n2 = self.shape
            return tuple(
                np.ndarray.__getitem__(self, (i1, i2))
                for i2 in range(n2)
                for i1 in range(n1)
            )
        else:
            raise RuntimeError(f"array has unexpected shape {self.shape}")

    def update(self, E=None, **F):
        """Update the array from dict/iterable E and F."""
        if E is not None:
            try:
                alphabet = E.keys()
            except AttributeError:
                for key, value in E:
                    self[key] = value
            else:
                for key in E:
                    self[key] = E[key]
        for key in F:
            self[key] = F[key]

    def select(self, alphabet):
        """Subset the array by selecting the letters from the specified alphabet."""
        ii = []
        jj = []
        for i, key in enumerate(alphabet):
            try:
                j = self.alphabet.index(key)
            except ValueError:
                continue
            ii.append(i)
            jj.append(j)
        dims = len(self.shape)
        a = Array(alphabet, dims=dims)
        ii = np.ix_(*[ii] * dims)
        jj = np.ix_(*[jj] * dims)
        a[ii] = self.view(np.ndarray)[jj]
        return a

    def _format_1D(self, fmt):
        alphabet = self.alphabet
        n = len(alphabet)
        words = [None] * n
        lines = []
        try:
            header = self.header
        except AttributeError:
            pass
        else:
            for line in header:
                line = f"#  {line}\n"
                lines.append(line)
        maxwidth = 0
        for i, key in enumerate(alphabet):
            value = self[key]
            word = fmt % value
            width = len(word)
            maxwidth = max(maxwidth, width)
            words[i] = word
        fmt2 = " %" + str(maxwidth) + "s"
        for letter, word in zip(alphabet, words):
            word = fmt2 % word
            line = letter + word + "\n"
            lines.append(line)
        text = "".join(lines)
        return text

    def _format_2D(self, fmt):
        alphabet = self.alphabet
        n = len(alphabet)
        words = [[None] * n for _ in range(n)]
        lines = []
        try:
            header = self.header
        except AttributeError:
            pass
        else:
            for line in header:
                line = f"#  {line}\n"
                lines.append(line)
        keywidth = max(len(c) for c in alphabet)
        keyfmt = "%" + str(keywidth) + "s"
        line = " " * keywidth
        for j, c2 in enumerate(alphabet):
            maxwidth = 0
            for i, c1 in enumerate(alphabet):
                key = (c1, c2)
                value = self[key]
                word = fmt % value
                width = len(word)
                maxwidth = max(maxwidth, width)
                words[i][j] = word
            fmt2 = " %" + str(maxwidth) + "s"
            word = fmt2 % c2
            line += word
            for i, c1 in enumerate(alphabet):
                word = words[i][j]
                words[i][j] = fmt2 % word
        line = line.rstrip() + "\n"
        lines.append(line)
        for letter, row in zip(alphabet, words):
            key = keyfmt % letter
            line = key + "".join(row) + "\n"
            lines.append(line)
        text = "".join(lines)
        return text

    def __format__(self, fmt):
        return self.format(fmt)

    def format(self, fmt=""):
        """Return a string representation of the array.

        The argument ``fmt`` specifies the number format to be used.
        By default, the number format is "%i" if the array contains integer
        numbers, and "%.1f" otherwise.

        """
        if fmt == "":
            if np.issubdtype(self.dtype, np.integer):
                fmt = "%i"
            else:
                fmt = "%.1f"
        n = len(self.shape)
        if n == 1:
            return self._format_1D(fmt)
        elif n == 2:
            return self._format_2D(fmt)
        else:
            raise RuntimeError("Array has unexpected rank %d" % n)

    def __str__(self):
        return self.format()

    def __repr__(self):
        text = np.ndarray.__repr__(self)
        alphabet = self.alphabet
        if isinstance(alphabet, str):
            assert text.endswith(")")
            text = text[:-1] + f",\n         alphabet='{self.alphabet}')"
        return text


def read(handle, dtype=float):
    """Parse the file and return an Array object."""
    with as_handle(handle) as fp:
        lines = fp.readlines()

    header = []
    for i, line in enumerate(lines):
        if not line.startswith("#"):
            break
        header.append(line[1:].strip())
    rows = [line.split() for line in lines[i:]]
    if len(rows[0]) == len(rows[1]) == 2:
        alphabet = [key for key, value in rows]
        for key in alphabet:
            if len(key) > 1:
                alphabet = tuple(alphabet)
                break
        else:
            alphabet = "".join(alphabet)
        matrix = Array(alphabet=alphabet, dims=1, dtype=dtype)
        matrix.update(rows)
    else:
        alphabet = rows.pop(0)
        for key in alphabet:
            if len(key) > 1:
                alphabet = tuple(alphabet)
                break
        else:
            alphabet = "".join(alphabet)
        matrix = Array(alphabet=alphabet, dims=2, dtype=dtype)
        for letter1, row in zip(alphabet, rows):
            letter = row.pop(0)
            if letter != letter1:
                raise ValueError(
                    f"Expected the row for {letter1!r}, in the order of the "
                    f"column header, found the row for {letter!r}"
                )
            for letter2, word in zip(alphabet, row):
                matrix[letter1, letter2] = float(word)
    matrix.header = header
    return matrix


def load(name=None):
    """Load and return a precalculated substitution matrix.

    >>> from Bio.Align import substitution_matrices
    >>> names = substitution_matrices.load()
    """
    path = os.path.realpath(__file__)
    directory = os.path.dirname(path)
    subdirectory = os.path.join(directory, "data")
    if name is None:
        filenames = os.listdir(subdirectory)
        try:
            filenames.remove("README.txt")
            # The README.txt file is not present in usual Biopython
            # installations, but is included in a development install.
        except ValueError:
            pass
        return sorted(filenames)
    name = os.fspath(name)
    if os.path.basename(name) != name or name in ("", os.curdir, os.pardir):
        # Without this check, os.path.join would accept an absolute path or
        # a name with "..", and read() would open a file outside data/.
        raise ValueError(
            f"{name!r} is not the name of a substitution matrix; "
            "use read() to read a matrix from a file"
        )
    path = os.path.join(subdirectory, name)
    matrix = read(path)
    return matrix
