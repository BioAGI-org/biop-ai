# This code is part of the biop-ai distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for the linear-space traceback of PairwiseAligner.align().

Needleman-Wunsch, Smith-Waterman and Gotoh global and local alignments use
it where their traceback matrix would be over 512 MiB; the private
_set_traceback_limits changes that.
It must give the full traceback matrix's score, number of paths, and paths in
the same order. BIOP_AI_SLOW_TESTS=1 adds a soak and alignments of over
INT_MAX cells.
"""

import contextlib
import functools
import itertools
import math
import os
import platform
import random
import signal
import struct
import sys
import threading
import unittest

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy if you want to use Bio.Align."
    ) from None

import support
import test_pairwise_aligner
from memory_growth import requires_growth_measurement

from Bio import Align
from Bio import SeqIO
from Bio.Align import _pairwisealigner
from Bio.Align import substitution_matrices
from Bio.Seq import reverse_complement

set_limits = _pairwisealigner._set_traceback_limits
DEFAULT = set_limits(None, 1, 1)
set_limits(*DEFAULT)

ALWAYS = -1
SLOW = "1" in (
    os.environ.get("BIOP_AI_SLOW_TESTS"),
    os.environ.get("BIOPAITHON_SLOW_TESTS"),
)

NW = "Needleman-Wunsch"
GOTOH = "Gotoh global alignment algorithm"
SW = "Smith-Waterman"
GOTOH_LOCAL = "Gotoh local alignment algorithm"
WSB_LOCAL = "Waterman-Smith-Beyer local alignment algorithm"
LOCAL = (SW, GOTOH_LOCAL)
AFFINE = (GOTOH, GOTOH_LOCAL)


@contextlib.contextmanager
def limits(threshold, checkpoint_bytes, block_bytes):
    """Set the traceback limits for the duration of a with block."""
    previous = set_limits(threshold, checkpoint_bytes, block_bytes)
    try:
        yield
    finally:
        set_limits(*previous)


def _make_aligner(expected_alg, defaults, **scores):
    aligner = Align.PairwiseAligner(**{**defaults, **scores})
    assert aligner.algorithm == expected_alg, aligner.algorithm
    return aligner


def nw_aligner(**scores):
    return _make_aligner(NW, {"mismatch_score": -1, "gap_score": -1}, **scores)


def gotoh_aligner(**scores):
    return _make_aligner(
        GOTOH,
        {"mismatch_score": -1, "open_gap_score": -2, "extend_gap_score": -1},
        **scores,
    )


def sw_aligner(**scores):
    return _make_aligner(
        SW, {"mode": "local", "mismatch_score": -1, "gap_score": -1}, **scores
    )


def gotoh_local_aligner(**scores):
    return _make_aligner(
        GOTOH_LOCAL,
        {
            "mode": "local",
            "mismatch_score": -1,
            "open_gap_score": -2,
            "extend_gap_score": -1,
        },
        **scores,
    )


def forced_align(aligner, *args, budgets=(1 << 16, 1 << 12)):
    """Align with the linear-space traceback, and these budgets in bytes."""
    with limits(ALWAYS, *budgets):
        return aligner.align(*args)


def random_dna(rng, length):
    return "".join(rng.choice("ACGT") for _ in range(length))


with limits(ALWAYS, 1, 1):
    LinearPaths = type(nw_aligner().align("A", "A")._paths)
PathGenerator = type(nw_aligner().align("A", "A")._paths)


def coordinates(alignments, limit):
    """Return the coordinates of the first limit alignments, in order, as lists."""
    result = []
    try:
        for alignment in itertools.islice(alignments, limit):
            result.append(alignment.coordinates.tolist())
    except RuntimeError as exception:
        result.append(repr(exception))
    return result


def outcome(alignments, index):
    """Return the coordinates of alignments[index] as lists, or the error."""
    try:
        return alignments[index].coordinates.tolist()
    except (IndexError, RuntimeError) as exception:
        return repr(exception)


def count(alignments):
    """Return len(alignments), or the OverflowError message if it overflows."""
    try:
        return len(alignments)
    except OverflowError as exception:
        return str(exception)


def traced_peak(function, *args):
    """Return the most memory traced while calling function with args."""
    import tracemalloc

    tracemalloc.start()
    try:
        function(*args)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def random_case(rng, lengths, algorithm=NW):
    """Return a random aligner and its align() arguments."""
    alphabet = rng.choice(["ACGT", "AC", "A"])
    if rng.random() < 0.5:
        alphabet += "N"
    seqA = "".join(rng.choice(alphabet) for _ in range(rng.randint(*lengths)))
    seqB = "".join(rng.choice(alphabet) for _ in range(rng.randint(*lengths)))
    values = [0, 0.5, 1, -0.1, -0.3, -0.7, -1, -2]
    aligner = Align.PairwiseAligner(mode="local" if algorithm in LOCAL else "global")
    scoring = rng.choice(["compare", "array", "numpy"])
    if scoring == "compare":
        aligner.match_score = rng.choice([1, 2, 1.1, 0.3])
        aligner.mismatch_score = rng.choice([0, -1, -0.3, -0.7])
        if "N" in alphabet:
            aligner.wildcard = "N"
    else:
        size = len(alphabet)
        matrix = np.array(
            [rng.choice(values) for _ in range(size * size)], float
        ).reshape(size, size)
        if scoring == "array":
            array = substitution_matrices.Array(alphabet, dims=2)
            array[:, :] = matrix
            aligner.substitution_matrix = array
        else:
            aligner.substitution_matrix = matrix
            seqA = np.array([alphabet.index(c) for c in seqA], np.int32)
            seqB = np.array([alphabet.index(c) for c in seqB], np.int32)
    while True:
        for end in ("left", "internal", "right"):
            choices = (
                [v for v in values if v <= 0]
                if (end == "internal" and algorithm in LOCAL)
                else values
            )
            for gap in ("insertion", "deletion"):
                if algorithm in AFFINE:
                    setattr(aligner, f"open_{end}_{gap}_score", rng.choice(choices))
                    setattr(aligner, f"extend_{end}_{gap}_score", rng.choice(choices))
                else:
                    setattr(aligner, f"{end}_{gap}_score", rng.choice(choices))
        if aligner.algorithm == algorithm:
            break
    epsilons = [None, 0, 0.05, 0.31] + (
        [0.5, 1, -1e-6, -0.05, -1] if algorithm in LOCAL else []
    )
    epsilon = rng.choice(epsilons)
    if epsilon is not None:
        aligner.epsilon = epsilon
    if scoring != "numpy" and rng.random() < 0.5:
        args = (seqA, reverse_complement(seqB), "-")
    else:
        args = (seqA, seqB, "+")
    return aligner, args


def random_budgets(rng, nB, algorithm=NW):
    """Return a checkpoint and a block budget, from one cell or row to large."""
    scores, trace_bytes = (3, 2) if algorithm in AFFINE else (1, 1)
    carried = 6 if algorithm in LOCAL else 0
    row = 8 * (carried + scores * (nB + 1))
    trace = trace_bytes * (nB + 1)
    checkpoint_bytes = rng.choice([1, row, rng.randint(1, 16 * row), 1 << 30])
    block_bytes = rng.choice([1, trace, rng.randint(1, 16 * trace), 1 << 30])
    return checkpoint_bytes, block_bytes


def path_coordinates(start, moves):
    """Return the coordinates of a path from start by moves, as tuples."""
    i, j = start
    points = [(i, j)]
    for k, move in enumerate(moves):
        i += move != "H"
        j += move != "V"
        if k > 0 and move == moves[k - 1]:
            points[-1] = (i, j)
        else:
            points.append((i, j))
    return tuple(zip(*points))


def _best_paths(found):
    best = max([total for total, _, _, _ in found if total > 0] or [0])
    paths = {
        path_coordinates(start, moves)
        for total, prefix, start, moves in found
        if best > 0 and total == best and prefix < best
    }
    return best, paths


def _random_tiny_scoring(rng, values):
    alphabet = rng.choice(["AC", "ACG"])
    seqA = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 5)))
    seqB = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 5)))
    if rng.random() < 0.5:
        match = rng.choice([1, 2, 0.5])
        mismatch = rng.choice([-1, 0, -0.5])
        scores = {"match_score": match, "mismatch_score": mismatch}

        def substitution(a, b, match=match, mismatch=mismatch):
            return match if a == b else mismatch

    else:
        matrix = substitution_matrices.Array(alphabet, dims=2)
        matrix[:, :] = [[rng.choice(values) for _ in alphabet] for _ in alphabet]
        scores = {"substitution_matrix": matrix}

        def substitution(a, b, matrix=matrix):
            return matrix[a, b]

    return seqA, seqB, scores, substitution


def brute_force_sw(seqA, seqB, substitution, insertion, deletion):
    """Return the score and coordinates of the optimal local alignments."""
    nA, nB = len(seqA), len(seqB)
    found = []

    def extend(start, i, j, moves, score, prefix):
        for move in "DHV":
            di, dj = move != "H", move != "V"
            if i + di > nA or j + dj > nB or i + di == 0 or j + dj == 0:
                continue
            step = (
                substitution(seqA[i], seqB[j])
                if move == "D"
                else (insertion if move == "H" else deletion)
            )
            total = score + step
            if move == "D":
                found.append((total, prefix, start, moves + move))
            if total > 0:
                extend(
                    start,
                    i + di,
                    j + dj,
                    moves + move,
                    total,
                    max(prefix, total) if move == "D" else prefix,
                )

    for i in range(nA + 1):
        for j in range(nB + 1):
            extend((i, j), i, j, "", 0, -math.inf)
    return _best_paths(found)


def brute_force_gotoh_local(
    seqA, seqB, substitution, open_A, extend_A, open_B, extend_B
):
    """Return the score and coordinates of the optimal Gotoh local alignments."""
    nA, nB = len(seqA), len(seqB)
    found = []

    def extend(start, i, j, moves, score, prefix):
        for move in "DHV":
            ni, nj = i + (move != "H"), j + (move != "V")
            if ni > nA or nj > nB:
                continue
            if move == "D":
                step = substitution(seqA[i], seqB[j])
            elif ni == 0 or nj == 0 or ni == nA or nj == nB:
                continue
            elif move == "H":
                step = extend_A if moves.endswith("H") else open_A
            else:
                step = extend_B if moves.endswith("V") else open_B
            total = score + step
            if move == "D":
                found.append((total, prefix, start, moves + move))
            if total > 0:
                extend(
                    start,
                    ni,
                    nj,
                    moves + move,
                    total,
                    max(prefix, total) if move == "D" else prefix,
                )

    for i in range(nA + 1):
        for j in range(nB + 1):
            extend((i, j), i, j, "", 0, -math.inf)
    return _best_paths(found)


def brute_force_wsb_local(seqA, seqB, substitution, insertion, deletion):
    """Return the score and coordinates of the optimal WSB local alignments."""
    nA, nB = len(seqA), len(seqB)
    found = []

    def extend(start, i, j, moves, score, prefix):
        if i < nA and j < nB:
            total = score + substitution(seqA[i], seqB[j])
            found.append((total, prefix, start, moves + "D"))
            if total > 0:
                extend(start, i + 1, j + 1, moves + "D", total, max(prefix, total))
        for move, function in (("V", deletion), ("H", insertion)):
            if moves.endswith(move):
                continue
            for k in range(1, max(nA, nB)):
                ni, nj = i + k * (move == "V"), j + k * (move == "H")
                if not (0 < ni < nA and 0 < nj < nB):
                    break
                total = score + function(k)
                if total > 0:
                    extend(start, ni, nj, moves + move * k, total, prefix)

    for i in range(nA + 1):
        for j in range(nB + 1):
            extend((i, j), i, j, "", 0, -math.inf)
    return _best_paths(found)


def _select_tied(epsilon, candidates):
    (score, source), *others = candidates
    trace = {source}
    for value, source in others:
        if value > score + epsilon:
            score, trace = value, {source}
        elif value > score - epsilon:
            trace.add(source)
    return score, trace


def _trace_tied_local(scores, traces, epsilon):
    starts = {cell for cell in traces if traces[cell]["M"] is None}
    best = max([s["M"] for cell, s in scores.items() if cell not in starts] or [0])
    ends = {
        cell
        for cell, s in scores.items()
        if cell not in starts and s["M"] > best - epsilon
    }
    moves = {"M": "D", "Ix": "V", "Iy": "H"}
    paths = set()

    def trace_back(i, j, matrix, path):
        trace = traces[i, j][matrix]
        if trace is None:
            paths.add(path_coordinates((i, j), path))
            return
        move = moves[matrix]
        for source, k in trace:
            ni, nj = i - k * (move != "H"), j - k * (move != "V")
            if source != "M" or (ni, nj) not in ends:
                trace_back(ni, nj, source, move * k + path)

    for i, j in ends:
        trace_back(i, j, "M", "")
    return best, paths


def tied_gotoh_local(
    seqA, seqB, substitution, open_A, extend_A, open_B, extend_B, epsilon
):
    """Return the score and coordinates of Gotoh local alignments with ties."""
    nA, nB = len(seqA), len(seqB)
    scores, traces = {}, {}
    for i in range(nA + 1):
        for j in range(nB + 1):
            if i == 0 or j == 0:
                scores[i, j] = {"M": 0, "Ix": -math.inf, "Iy": -math.inf}
                traces[i, j] = {"M": None}
                continue
            last = scores[i - 1, j - 1]
            score, trace = _select_tied(
                epsilon, [(last[m], (m, 1)) for m in ("M", "Ix", "Iy")]
            )
            score += substitution(seqA[i - 1], seqB[j - 1])
            if score < epsilon:
                score, trace = 0, None
            scores[i, j] = {"M": score, "Ix": -math.inf, "Iy": -math.inf}
            traces[i, j] = {"M": trace, "Ix": set(), "Iy": set()}
            if i == nA or j == nB:
                continue
            for gap, prev, opening, extension in (
                ("Ix", scores[i - 1, j], open_B, extend_B),
                ("Iy", scores[i, j - 1], open_A, extend_A),
            ):
                score, trace = _select_tied(
                    epsilon,
                    [
                        (prev[m] + (extension if m == gap else opening), (m, 1))
                        for m in ("M", "Ix", "Iy")
                    ],
                )
                if score >= epsilon:
                    scores[i, j][gap] = score
                    traces[i, j][gap] = trace
    return _trace_tied_local(scores, traces, epsilon)


def tied_wsb_local(seqA, seqB, substitution, insertion, deletion, epsilon):
    """Return the score and coordinates of WSB local alignments with ties."""
    nA, nB = len(seqA), len(seqB)
    scores, traces = {}, {}
    for i in range(nA + 1):
        for j in range(nB + 1):
            if i == 0 or j == 0:
                scores[i, j] = {"M": 0, "Ix": -math.inf, "Iy": -math.inf}
                traces[i, j] = {"M": None}
                continue
            last = scores[i - 1, j - 1]
            score, trace = _select_tied(
                epsilon, [(last[m], (m, 1)) for m in ("M", "Ix", "Iy")]
            )
            score += substitution(seqA[i - 1], seqB[j - 1])
            if score < epsilon:
                score, trace = 0, None
            scores[i, j] = {"M": score, "Ix": -math.inf, "Iy": -math.inf}
            traces[i, j] = {"M": trace, "Ix": set(), "Iy": set()}
            if i == nA or j == nB:
                continue
            for gap, other, length, function in (
                ("Ix", "Iy", i, deletion),
                ("Iy", "Ix", j, insertion),
            ):
                candidates = [
                    (
                        scores[(i - k, j) if gap == "Ix" else (i, j - k)][m]
                        + function(k),
                        (m, k),
                    )
                    for k in range(1, length + 1)
                    for m in ("M", other)
                ]
                score, trace = _select_tied(epsilon, candidates)
                if score >= epsilon:
                    scores[i, j][gap] = score
                    traces[i, j][gap] = trace
    return _trace_tied_local(scores, traces, epsilon)


class TestDefaults(unittest.TestCase):
    """Alignments above 512 MiB of traceback matrix, and nothing else."""

    def test_defaults(self):
        self.assertEqual(DEFAULT, (512 << 20, 32 << 20, 16 << 20))
        self.assertIsNot(LinearPaths, PathGenerator)

    def test_routing(self):
        pointer = struct.calcsize("P")
        for aligner, size, n in ((nw_aligner(), 1, 23000), (gotoh_aligner(), 2, 16000)):
            while (n + 1) * size * (n + 1 + pointer) <= DEFAULT[0]:
                n += 1
            rng = random.Random(n)
            seqA, seqB = random_dna(rng, n), random_dna(rng, n)
            self.assertIs(
                type(aligner.align(seqA, seqB)._paths), LinearPaths, aligner.algorithm
            )
            self.assertIs(
                type(aligner.align(seqA[:20000], seqB[:2000])._paths),
                PathGenerator,
                aligner.algorithm,
            )

    def test_algorithms(self):
        aligners = [
            (make(), LinearPaths)
            for make in (nw_aligner, gotoh_aligner, sw_aligner, gotoh_local_aligner)
        ] + [
            (
                Align.PairwiseAligner(mode="local", gap_score=lambda i, n: -n),
                PathGenerator,
            ),
            (Align.PairwiseAligner(gap_score=lambda i, n: -n), PathGenerator),
            (
                Align.PairwiseAligner(mode="fogsaa", mismatch_score=-1, gap_score=-2),
                PathGenerator,
            ),
        ]
        for aligner, expected in aligners:
            with limits(ALWAYS, 1, 1):
                alignments = aligner.align("ACGT", "AGT")
            self.assertIs(type(alignments._paths), expected, aligner.algorithm)

    def test_threshold(self):
        pointer = struct.calcsize("P")
        seqs = ("ACGT" * 50, "AGCT" * 50)
        for aligner, size in (
            (nw_aligner(), 1),
            (gotoh_aligner(), 2),
            (sw_aligner(), 1),
            (gotoh_local_aligner(), 2),
        ):
            nbytes = 201 * size * (201 + pointer)
            with limits(nbytes, 1, 1):
                self.assertIs(
                    type(aligner.align(*seqs)._paths), PathGenerator, aligner.algorithm
                )
            with limits(nbytes - 1, 1, 1):
                self.assertIs(
                    type(aligner.align(*seqs)._paths), LinearPaths, aligner.algorithm
                )

    def test_set_traceback_limits(self):
        with limits(*DEFAULT):
            self.assertEqual(set_limits(5, 6, 7), DEFAULT)
            self.assertEqual(set_limits(None, 1, 2), (5, 6, 7))
            self.assertEqual(set_limits(ALWAYS, 3, 4), (None, 1, 2))
            self.assertEqual(set_limits(*DEFAULT), (ALWAYS, 3, 4))
            self.assertRaises(ValueError, set_limits, None, 0, 1)
            self.assertRaises(ValueError, set_limits, None, 1, 0)
            self.assertEqual(set_limits(*DEFAULT), DEFAULT)

    def test_laziness(self):
        for aligner in (
            nw_aligner(mismatch_score=0, gap_score=0),
            gotoh_aligner(mismatch_score=0, open_gap_score=-0.5, extend_gap_score=0),
            sw_aligner(mismatch_score=0, gap_score=0),
            gotoh_local_aligner(
                mismatch_score=0, open_gap_score=-0.5, extend_gap_score=0
            ),
        ):
            expected = aligner.align("TACCG", "ACG")
            self.assertGreater(len(expected), 1)
            alignments = forced_align(aligner, "TACCG", "ACG")
            self.assertIs(type(alignments._paths), LinearPaths)
            self.assertEqual(
                repr(alignments),
                repr(expected).replace(hex(id(expected)), hex(id(alignments))),
            )
            self.assertEqual(len(alignments), len(expected))
            self.assertTrue(alignments)
            alignments[0]
            self.assertFalse(alignments._paths._materialized)
            alignments[1]
            self.assertTrue(alignments._paths._materialized)
            self.assertEqual(len(alignments), len(expected))


@requires_growth_measurement
class TestMemory(unittest.TestCase):
    """The linear-space traceback is used only where it holds less memory."""

    def peak(self, aligner, seqs, threshold):
        result = []

        def function():
            with limits(threshold, 1, 1):
                alignments = aligner.align(*seqs)
            alignments[0]
            result.append(alignments)

        peak = traced_peak(function)
        return result[0], peak

    def check(self, aligner, seqs, routed):
        alignments, full = self.peak(aligner, seqs, None)
        self.assertIs(type(alignments._paths), PathGenerator)
        alignments, linear = self.peak(aligner, seqs, ALWAYS)
        self.assertIs(type(alignments._paths), LinearPaths)
        shape = (len(seqs[0]), len(seqs[1]))
        self.assertEqual(linear < full, routed, (shape, linear, full))
        with limits(0, 1, 1):
            alignments = aligner.align(*seqs)
        self.assertEqual(type(alignments._paths) is LinearPaths, routed, shape)

    def test_memory(self):
        rng = random.Random(8)
        for make, mid in (
            (nw_aligner, 50),
            (gotoh_aligner, 100),
            (sw_aligner, 50),
            (gotoh_local_aligner, 100),
        ):
            for nA, nB, routed in (
                (20, 100000, False),
                (mid, 100000, True),
                (100000, 50, True),
            ):
                self.check(make(), (random_dna(rng, nA), random_dna(rng, nB)), routed)

    def test_substitution_matrix(self):
        rng = np.random.default_rng(400)
        for make, size, routed in (
            (nw_aligner, 100, True),
            (nw_aligner, 400, False),
            (gotoh_aligner, 100, True),
            (gotoh_aligner, 600, False),
            (sw_aligner, 100, True),
            (sw_aligner, 400, False),
            (gotoh_local_aligner, 100, True),
            (gotoh_local_aligner, 600, False),
        ):
            aligner = make(substitution_matrix=rng.random((size, size)))
            seqA, seqB = rng.integers(size, size=(2, 1000), dtype=np.int32)
            self.check(aligner, (seqA, seqB), routed)

    def peaks(self, aligner, seqs):
        routes = {ALWAYS: LinearPaths, None: PathGenerator}

        def function(threshold):
            with limits(threshold, 1 << 16, 1 << 12):
                alignments = aligner.align(*seqs)
            repr(alignments)
            alignments[0]
            self.assertIs(type(alignments._paths), routes[threshold])

        return [traced_peak(function, threshold) for threshold in routes]

    def test_count(self):
        rng = random.Random(3000)
        seqs = (random_dna(rng, 3000), random_dna(rng, 3000))
        for aligner, size in (
            (nw_aligner(), 9_000_000),
            (gotoh_aligner(), 18_000_000),
            (sw_aligner(), 9_000_000),
            (gotoh_local_aligner(), 18_000_000),
        ):
            linear, full = self.peaks(aligner, seqs)
            self.assertLess(linear, 2_000_000, aligner.algorithm)
            self.assertGreater(full, size, aligner.algorithm)

    def test_skewed(self):
        rng = np.random.default_rng(1000000)
        seqA = rng.integers(4, size=1000000, dtype=np.int32)
        seqB = np.array([0, 1, 2, 3, 0, 1, 2, 3], np.int32)
        for aligner in (
            nw_aligner(),
            gotoh_aligner(),
            sw_aligner(),
            gotoh_local_aligner(),
        ):
            linear, full = self.peaks(aligner, (seqA, seqB))
            self.assertLess(3 * linear, full, aligner.algorithm)


class TestDifferential(unittest.TestCase):
    """The linear-space traceback against the full traceback matrix."""

    def check(self, aligner, args, budgets):
        message = f"{aligner} {args} {budgets}"
        forced = forced_align(aligner, *args, budgets=budgets)
        expected = aligner.align(*args)
        self.assertIs(type(forced._paths), LinearPaths, message)
        self.assertIs(type(expected._paths), PathGenerator, message)
        self.assertEqual(forced.score, expected.score, message)
        first = outcome(expected, 0)
        self.assertEqual(outcome(forced, 0), first, message)
        self.assertEqual(outcome(forced, 1), outcome(expected, 1), message)
        length = count(expected)
        self.assertEqual(count(forced), length, message)
        if isinstance(length, int) and length <= 50:
            limit = length + 1
            paths = coordinates(expected, limit)
            self.assertEqual(coordinates(forced, limit), paths, message)
            self.assertEqual(len(paths), length, message)
        forced.rewind()
        expected.rewind()
        self.assertEqual(outcome(expected, 0), first, message)
        self.assertEqual(outcome(forced, 0), first, message)
        forced = forced_align(aligner, *args, budgets=budgets)
        self.assertEqual(count(forced), length, message)
        self.assertEqual(outcome(forced, 0), first, message)
        self.assertFalse(forced._paths._materialized, message)

    def _assert_paths_match(self, alignments, score, paths, message):
        self.assertEqual(alignments.score, score, message)
        self.assertEqual(len(alignments), len(paths), message)
        found = [
            tuple(map(tuple, coords))
            for coords in coordinates(alignments, len(paths) + 1)
        ]
        self.assertEqual(len(found), len(paths), message)
        self.assertEqual(set(found), paths, message)
        return found

    def run_cases(self, seed, n, lengths, algorithm=NW):
        rng = random.Random(seed)
        for _ in range(n):
            aligner, args = random_case(rng, lengths, algorithm)
            self.check(aligner, args, random_budgets(rng, len(args[1]), algorithm))

    def test_short(self):
        self.run_cases(seed=2026, n=2000, lengths=(1, 40))

    def test_short_gotoh(self):
        self.run_cases(seed=2027, n=2000, lengths=(1, 40), algorithm=GOTOH)

    def test_short_sw(self):
        self.run_cases(seed=2028, n=2000, lengths=(1, 40), algorithm=SW)

    def test_short_gotoh_local(self):
        self.run_cases(seed=2029, n=2000, lengths=(1, 40), algorithm=GOTOH_LOCAL)

    def test_sw_brute_force(self):
        rng = random.Random(2030)
        values = [-2, -1, -0.5, 0, 0.5, 1]
        gap_values = [v for v in values if v <= 0]
        for _ in range(1500):
            seqA, seqB, scores, substitution = _random_tiny_scoring(rng, values)
            insertion = rng.choice(gap_values)
            deletion = rng.choice(gap_values) if rng.random() < 0.3 else insertion
            aligner = sw_aligner(
                insertion_score=insertion,
                deletion_score=deletion,
                epsilon=rng.choice([1e-6, 0.25]),
                **scores,
            )
            message = f"{aligner} {seqA} {seqB}"
            score, paths = brute_force_sw(seqA, seqB, substitution, insertion, deletion)
            self.assertEqual(aligner.score(seqA, seqB), score, message)
            self._assert_paths_match(aligner.align(seqA, seqB), score, paths, message)
            self.check(aligner, (seqA, seqB, "+"), random_budgets(rng, len(seqB), SW))

    def test_gotoh_local_brute_force(self):
        rng = random.Random(2031)
        values = [-2, -1, -0.5, 0, 0.5, 1]
        gap_values = [v for v in values if v <= 0]
        for _ in range(1500):
            seqA, seqB, scores, substitution = _random_tiny_scoring(rng, values)
            while True:
                gaps = [rng.choice(gap_values) for _ in range(4)]
                if rng.random() < 0.7:
                    gaps[2:] = gaps[:2]
                open_A, extend_A, open_B, extend_B = gaps
                aligner = Align.PairwiseAligner(
                    mode="local",
                    open_insertion_score=open_A,
                    extend_insertion_score=extend_A,
                    open_deletion_score=open_B,
                    extend_deletion_score=extend_B,
                    **scores,
                )
                if aligner.algorithm == GOTOH_LOCAL:
                    break
            aligner.epsilon = rng.choice([1e-6, 0.25, 0.5, 1, 2, 5])
            message = f"{aligner} {seqA} {seqB}"
            best, paths = brute_force_gotoh_local(seqA, seqB, substitution, *gaps)
            self.assertEqual(aligner.score(seqA, seqB), best, message)
            tied = tied_gotoh_local(seqA, seqB, substitution, *gaps, aligner.epsilon)
            if aligner.epsilon < 0.5:
                self.assertEqual(tied, (best, paths), message)
            best, paths = tied
            self._assert_paths_match(aligner.align(seqA, seqB), best, paths, message)
            self.check(
                aligner, (seqA, seqB, "+"), random_budgets(rng, len(seqB), GOTOH_LOCAL)
            )

    def run_long_cases(self, seed, n, algorithm):
        rng = random.Random(seed)
        values = [-0.1, -0.3, -0.7, -1.3]
        mode = "local" if algorithm in LOCAL else "global"
        for _ in range(n):
            seqA = random_dna(rng, rng.randint(300, 3000))
            seqB = random_dna(rng, rng.randint(300, 3000))
            aligner = Align.PairwiseAligner(
                mode=mode, match_score=1.1, mismatch_score=-0.7
            )
            for end in ("left", "internal", "right"):
                for gap in ("insertion", "deletion"):
                    if algorithm in AFFINE:
                        setattr(aligner, f"open_{end}_{gap}_score", rng.choice(values))
                        setattr(
                            aligner, f"extend_{end}_{gap}_score", rng.choice(values)
                        )
                    else:
                        setattr(aligner, f"{end}_{gap}_score", rng.choice(values))
            if aligner.algorithm != algorithm:
                aligner.open_internal_insertion_score = -2.9
            aligner.epsilon = rng.choice([1e-6, 0, 0.05, 0.31])
            self.check(
                aligner,
                (seqA, seqB, rng.choice("+-")),
                random_budgets(rng, len(seqB), algorithm),
            )

    def test_long(self):
        self.run_long_cases(seed=17, n=20, algorithm=NW)

    def test_long_gotoh(self):
        self.run_long_cases(seed=18, n=12, algorithm=GOTOH)

    def test_long_sw(self):
        self.run_long_cases(seed=19, n=12, algorithm=SW)

    def test_long_gotoh_local(self):
        self.run_long_cases(seed=20, n=12, algorithm=GOTOH_LOCAL)

    def test_read(self):
        rng = random.Random(1912)
        for _ in range(8):
            seqA = random_dna(rng, rng.randint(1000, 4000))
            start = rng.randrange(len(seqA) - 500)
            seqB = list(seqA[start : start + rng.randint(100, 500)])
            for _ in range(len(seqB) // 20):
                pos = rng.randrange(len(seqB))
                change = rng.choice("sid")
                if change == "s":
                    seqB[pos] = rng.choice("ACGT")
                elif change == "i":
                    seqB.insert(pos, rng.choice("ACGT"))
                else:
                    del seqB[pos]
            seqB = random_dna(rng, 50) + "".join(seqB) + random_dna(rng, 50)
            algorithm = rng.choice(LOCAL)
            make = sw_aligner if algorithm == SW else gotoh_local_aligner
            aligner = make(
                match_score=rng.choice([1, 2, 1.1]), epsilon=rng.choice([1e-6, 0, 0.05])
            )
            args = (
                (seqA, reverse_complement(seqB), "-")
                if rng.random() < 0.5
                else (seqA, seqB, "+")
            )
            self.check(aligner, args, random_budgets(rng, len(seqB), algorithm))

    def test_presets(self):
        rng = random.Random(1255)
        for scoring, alphabet, strands in (
            ("blastn", "ACGT", "+-"),
            ("blastp", "ACDEFGHIKLMNPQRSTVWY", "+"),
        ):
            for mode, algorithm in (("global", GOTOH), ("local", GOTOH_LOCAL)):
                aligner = Align.PairwiseAligner(scoring=scoring, mode=mode)
                self.assertEqual(aligner.algorithm, algorithm)
                for _ in range(4):
                    seqA = "".join(rng.choices(alphabet, k=rng.randint(100, 1500)))
                    seqB = "".join(rng.choices(alphabet, k=rng.randint(100, 1500)))
                    self.check(
                        aligner,
                        (seqA, seqB, rng.choice(strands)),
                        random_budgets(rng, len(seqB), algorithm),
                    )

    def test_stopped(self):
        # Infinite/NaN scores or infinite epsilon leave unreachable traces that fall back cleanly.
        no_end_del = gotoh_aligner(end_deletion_score=-math.inf)
        no_end_ins = gotoh_aligner(end_insertion_score=-math.inf)
        no_gaps = gotoh_aligner(open_gap_score=-math.inf)
        nan = gotoh_aligner(open_gap_score=math.nan)
        inf_gap = gotoh_aligner(
            gap_score=math.inf, open_left_gap_score=-1, epsilon=-math.inf
        )
        every_tie = gotoh_aligner(epsilon=math.inf)
        for aligner, seqA, seqB, paths in (
            (no_end_del, "AA", "A", 0),
            (no_gaps, "AACGTTGCA", "ACG", 0),
            (nan, "GGGGAACGT", "AACG", 0),
            (no_end_ins, "A", "AA", 0),
            (no_gaps, "ACG", "AACGTTGCA", 0),
            (nan, "AACG", "GGGGAACGT", 0),
            (inf_gap, "GT", "A", 0),
            (every_tie, "ACGT", "AGT", 129),
        ):
            message = f"{aligner.algorithm} {seqA} {seqB}"
            expected = aligner.align(seqA, seqB)
            forced = forced_align(aligner, seqA, seqB, budgets=(1, 1))
            self.assertIs(type(forced._paths), LinearPaths, message)
            self.assertEqual(repr(forced.score), repr(expected.score), message)
            self.assertEqual(len(expected), paths, message)
            self.assertEqual(len(forced), paths, message)
            self.assertFalse(forced._paths._materialized, message)
            found = [a.coordinates.tolist() for a in expected]
            self.assertEqual(len(found), paths, message)
            self.assertEqual(outcome(forced, 0), outcome(expected, 0), message)
            self.assertTrue(forced._paths._materialized, message)
            self.assertEqual([a.coordinates.tolist() for a in forced], found, message)

    def test_no_paths(self):
        for aligner, seqA, seqB in (
            (gotoh_aligner(epsilon=-1), "ACGT", "AGT"),
            (gotoh_aligner(epsilon=-1e-6), "GAACT", "GAT"),
            (Align.PairwiseAligner(scoring="blastn", epsilon=-1e-9), "GAACT", "GAT"),
        ):
            message = f"{aligner.algorithm} {seqA} {seqB} {aligner.epsilon}"
            expected = aligner.align(seqA, seqB)
            forced = forced_align(aligner, seqA, seqB, budgets=(1, 1))
            self.assertIs(type(forced._paths), LinearPaths, message)
            self.assertEqual(forced.score, expected.score, message)
            self.assertEqual((len(expected), list(expected)), (0, []), message)
            with self.assertRaises(IndexError):
                forced[0]
            self.assertEqual(list(forced), [], message)
            with self.assertRaises(StopIteration):
                next(forced._paths)
            self.assertEqual(len(forced), 0, message)
            self.assertFalse(forced, message)
            forced.rewind()
            self.assertEqual(list(forced), [], message)
            self.assertFalse(forced._paths._materialized, message)
        self.check(nw_aligner(epsilon=-1), ("ACGT", "AGT", "+"), (1, 1))

    def test_no_paths_local(self):
        for aligner, seqA, seqB, score in (
            (sw_aligner(), "AAA", "CCC", 0),
            (sw_aligner(epsilon=-1), "ACGT", "ACGT", 4),
            (gotoh_local_aligner(), "AAA", "CCC", 0),
        ):
            message = f"{aligner.algorithm} {seqA} {seqB} {aligner.epsilon}"
            expected = aligner.align(seqA, seqB)
            forced = forced_align(aligner, seqA, seqB, budgets=(1, 1))
            self.assertIs(type(forced._paths), LinearPaths, message)
            self.assertEqual((expected.score, forced.score), (score, score), message)
            self.assertEqual((len(expected), list(expected)), (0, []), message)
            with self.assertRaises(IndexError):
                forced[0]
            self.assertEqual(
                (list(forced), len(forced), bool(forced)), ([], 0, False), message
            )
            self.assertFalse(forced._paths._materialized, message)

    def test_unreached(self):
        unreached = gotoh_local_aligner(open_gap_score=-1, extend_gap_score=math.inf)
        nan_Ix = gotoh_local_aligner(
            match_score=math.nan, open_deletion_score=-1, extend_deletion_score=math.inf
        )
        nan_Iy = gotoh_local_aligner(
            mismatch_score=math.nan,
            open_insertion_score=-1,
            extend_insertion_score=math.inf,
            open_deletion_score=-math.inf,
            extend_deletion_score=math.nan,
        )
        for aligner, seqA, seqB, name in (
            (unreached, "CC", "CA", "extend_internal_insertion_score"),
            (
                unreached,
                "AGAACTTATCGCTTGACGTAAC",
                "ACGTTAAC",
                "extend_internal_insertion_score",
            ),
            (nan_Ix, "ACCCC", "AA", "extend_internal_deletion_score"),
            (nan_Iy, "CA", "ACCCA", "extend_internal_insertion_score"),
        ):
            msg = f"^gap scores must be 0 or less in local mode, but {name} is inf$"
            for fn in (
                aligner.align,
                lambda a, b, aligner=aligner: forced_align(
                    aligner, a, b, budgets=(1, 1)
                ),
                aligner.score,
            ):
                with self.assertRaisesRegex(ValueError, msg):
                    fn(seqA, seqB)

    def test_gotoh_local_score_epsilon(self):
        aligner = gotoh_local_aligner(epsilon=1)
        for seqA, seqB, score, paths in (
            ("A", "A", 1, [[[0, 1], [0, 1]]]),
            ("GAT", "TA", 1, [[[1, 2], [1, 2]], [[2, 3], [0, 1]]]),
            ("A", "C", 0, []),
        ):
            message = f"{seqA} {seqB}"
            expected = aligner.align(seqA, seqB)
            forced = forced_align(aligner, seqA, seqB, budgets=(1, 1))
            self.assertIs(type(forced._paths), LinearPaths, message)
            self.assertEqual(aligner.score(seqA, seqB), score, message)
            for alignments in (expected, forced):
                self.assertEqual(alignments.score, score, message)
                self.assertEqual(len(alignments), len(paths), message)
                for idx, path in enumerate(paths):
                    self.assertEqual(outcome(alignments, idx), path, message)
                with self.assertRaises(IndexError):
                    alignments[len(paths)]
                self.assertEqual(
                    [a.coordinates.tolist() for a in alignments], paths, message
                )
            forced = forced_align(aligner, seqA, seqB, budgets=(1, 1))
            if paths:
                self.assertEqual(outcome(forced, 0), paths[0], message)
            self.assertEqual(len(forced), len(paths), message)
            self.assertFalse(forced._paths._materialized, message)

    def test_sw_upstream(self):
        aligner = sw_aligner(gap_score=0.5)
        msg = "^gap scores must be 0 or less in local mode, but open_internal_insertion_score is 0.5$"
        for seqA, seqB in (("AAA", "CAACC"), ("ACC", "CACAA")):
            for fn in (
                aligner.align,
                lambda a, b, aligner=aligner: forced_align(
                    aligner, a, b, budgets=(1, 1)
                ),
                aligner.score,
            ):
                with self.assertRaisesRegex(ValueError, msg):
                    fn(seqA, seqB)

        aligner = sw_aligner(epsilon=1)
        for seqA, seqB in (("CC", "CC"), ("AC", "AC")):
            for alignments in (
                aligner.align(seqA, seqB),
                forced_align(aligner, seqA, seqB, budgets=(1, 1)),
            ):
                self.assertEqual((alignments.score, len(alignments)), (2, 1))
                self.assertEqual(coordinates(alignments, 2), [[[0, 2], [0, 2]]])

        aligner = sw_aligner(gap_score=0)
        seqA = (
            "AACAAACAAAACCACCCAACCCACACCCCCCAACCAAACCACAACACAACACAACCACCAACAAAC"
            "CCCCCACCCCAAAACAAACCAAACACCCCCACCCAACCCCCACCCCACACACCCACACAAAACCCC"
            "CAACCAACCCCCCCCCAACCCC"
        )
        seqB = (
            "AACAACCAACAAAACACAACCCCCACACACAACCCCAAAAAAACCCAAAACCCAACACACACACAA"
            "CCACACACCCCCCAAAAAACACCACAACACCACCACCACACCAAACAACACAACCCAAAACCAAAC"
            "ACACCAAACAAAAAACACAACA"
        )
        expected = aligner.align(seqA, seqB)
        forced = forced_align(aligner, seqA, seqB, budgets=(1, 1))
        overflow = f"number of optimal alignments is larger than {sys.maxsize}"
        self.assertEqual((count(expected), count(forced)), (overflow, overflow))
        self.assertEqual(forced.score, expected.score)
        paths = coordinates(expected, 100)
        self.assertEqual(len(set(map(str, paths))), 100)
        self.assertEqual(coordinates(forced, 100), paths)

    def test_interior_start(self):
        paths = [[[0, 1], [1, 2]], [[1, 2], [1, 2]]]
        for aligner in (sw_aligner(), gotoh_local_aligner()):
            expected = aligner.align("AA", "BA")
            forced = forced_align(aligner, "AA", "BA", budgets=(1, 1))
            for alignments in (expected, forced):
                self.assertEqual((alignments.score, len(alignments)), (1, 2))
            self.assertFalse(forced._paths._materialized)
            for alignments in (expected, forced):
                self.assertEqual(coordinates(alignments, 3), paths)

    def test_overflow(self):
        seqA = SeqIO.read(support.DATA / "Align" / "bsubtilis.fa", "fasta").seq
        seqB = SeqIO.read(support.DATA / "Align" / "ecoli.fa", "fasta").seq
        cases = [
            (
                Align.PairwiseAligner(gap_score=0),
                seqA,
                seqB,
                f">{sys.maxsize} alignments; score=1286",
            ),
            (
                Align.PairwiseAligner(open_gap_score=-0.5, extend_gap_score=0),
                seqA,
                seqB,
                f">{sys.maxsize} alignments; score=1228.5",
            ),
            (
                Align.PairwiseAligner(open_gap_score=-1, extend_gap_score=0),
                seqA,
                seqB,
                "5650532794368000 alignments; score=1201",
            ),
            (sw_aligner(), seqA, seqB, f">{sys.maxsize} alignments; score=945"),
            (
                sw_aligner(),
                seqA[:700],
                seqB[:700],
                "4314952315699200 alignments; score=380",
            ),
            (
                gotoh_local_aligner(
                    mismatch_score=0, open_gap_score=-0.5, extend_gap_score=0
                ),
                seqA,
                seqB,
                f">{sys.maxsize} alignments; score=1228.5",
            ),
            (
                gotoh_local_aligner(
                    mismatch_score=0, open_gap_score=-1, extend_gap_score=0
                ),
                seqA,
                seqB,
                "11301065588736000 alignments; score=1201",
            ),
        ]
        for aligner, sA, sB, desc in cases:
            expected = aligner.align(sA, sB)
            forced = forced_align(aligner, sA, sB)
            self.assertEqual(
                repr(forced),
                f"<PairwiseAlignments object ({desc}) at {hex(id(forced))}>",
            )
            self.assertEqual(count(forced), count(expected))
            self.assertTrue(
                np.array_equal(forced[0].coordinates, expected[0].coordinates)
            )
            self.assertFalse(forced._paths._materialized)

        aligner = nw_aligner(match_score=0, mismatch_score=0, gap_score=0)
        overflow = f"number of optimal alignments is larger than {sys.maxsize}"
        for n, expected_count in (
            (26, 8970232353223635949),
            (27, overflow),
            (37, overflow),
        ):
            forced = forced_align(aligner, "A" * n, "C" * n)
            self.assertEqual(count(forced), expected_count, n)
            self.assertEqual(count(aligner.align("A" * n, "C" * n)), expected_count, n)
            self.assertFalse(forced._paths._materialized)

    @unittest.skipUnless(SLOW, "set BIOP_AI_SLOW_TESTS=1 to run")
    def test_soak(self):
        for i, alg in enumerate((NW, GOTOH, SW, GOTOH_LOCAL)):
            self.run_cases(seed=4589 + i, n=50000, lengths=(1, 60), algorithm=alg)
            self.run_cases(seed=3407 + i, n=300, lengths=(100, 1500), algorithm=alg)

    @unittest.skipUnless(SLOW, "set BIOP_AI_SLOW_TESTS=1 to run")
    def test_more_than_int_max_cells(self):
        rng = random.Random(47000)
        seqA = random_dna(rng, 47000)
        seqB = list(seqA)
        for _ in range(20):
            pos = rng.randrange(len(seqB))
            if rng.random() < 0.5:
                del seqB[pos : pos + rng.randint(1, 30)]
            else:
                seqB[pos:pos] = rng.choices("ACGT", k=rng.randint(1, 30))
        seqB = "".join(seqB)
        self.assertGreater((len(seqA) + 1) * (len(seqB) + 1), 2**31 - 1)
        for aligner in (
            nw_aligner(),
            gotoh_aligner(),
            sw_aligner(),
            gotoh_local_aligner(),
        ):
            alignments = forced_align(aligner, seqA, seqB, budgets=DEFAULT[1:])
            alignment = alignments[0]
            self.assertEqual(alignment.counts(aligner).score, alignments.score)
            self.assertEqual(alignments.score, aligner.score(seqA, seqB))
            if aligner.mode == "global":
                self.assertEqual(
                    alignment.coordinates[:, -1].tolist(), [len(seqA), len(seqB)]
                )

    @unittest.skipUnless(SLOW, "set BIOP_AI_SLOW_TESTS=1 to run")
    def test_read_against_genome(self):
        rng = random.Random(2200000)
        seqA = random_dna(rng, 2200000)
        seqB = list(seqA[1100000:1101000])
        for _ in range(20):
            seqB[rng.randrange(len(seqB))] = rng.choice("ACGT")
        seqB = "".join(seqB)
        self.assertGreater((len(seqA) + 1) * (len(seqB) + 1), 2**31 - 1)
        for aligner in (
            nw_aligner(),
            gotoh_aligner(),
            sw_aligner(),
            gotoh_local_aligner(),
        ):
            alignments = aligner.align(seqA, seqB)
            self.assertIs(type(alignments._paths), LinearPaths)
            alignment = alignments[0]
            self.assertEqual(alignment.counts(aligner).score, alignments.score)
            self.assertEqual(alignments.score, aligner.score(seqA, seqB))
            self.assertFalse(alignments._paths._materialized)
            if aligner.mode == "local":
                start, end = alignment.coordinates[0, [0, -1]].tolist()
                self.assertLessEqual(1100000, start)
                self.assertLessEqual(end, 1101000)
                self.assertGreater(end - start, 900)


class TestWatermanSmithBeyerLocal(unittest.TestCase):
    """The Waterman-Smith-Beyer local full matrix against brute force."""

    def test_brute_force(self):
        rng = random.Random(2032)
        values = [-2, -1, -0.5, 0, 0.5, 1]
        gap_values = [v for v in values if v <= 0]
        for _ in range(1500):
            seqA, seqB, scores, substitution = _random_tiny_scoring(rng, values)
            tables = []
            for _ in range(2):
                if rng.random() < 0.5:
                    opening, extension = rng.choice(gap_values), rng.choice(gap_values)
                    tables.append([opening + extension * k for k in range(5)])
                else:
                    tables.append([rng.choice(gap_values) for _ in range(5)])
            if rng.random() < 0.7:
                tables[1] = tables[0]
            ins_tbl, del_tbl = tables

            def insertion(n, table=ins_tbl):
                return table[n - 1]

            def deletion(n, table=del_tbl):
                return table[n - 1]

            aligner = Align.PairwiseAligner(
                mode="local",
                insertion_score=lambda i, n: insertion(n),
                deletion_score=lambda i, n: deletion(n),
                epsilon=rng.choice([1e-6, 0.25, 0.5, 1, 2, 5]),
                **scores,
            )
            self.assertEqual(aligner.algorithm, WSB_LOCAL)
            message = f"{aligner} {seqA} {seqB} {ins_tbl} {del_tbl}"
            best, paths = brute_force_wsb_local(
                seqA, seqB, substitution, insertion, deletion
            )
            self.assertEqual(aligner.score(seqA, seqB), best, message)
            tied = tied_wsb_local(
                seqA, seqB, substitution, insertion, deletion, aligner.epsilon
            )
            if aligner.epsilon < 0.5:
                self.assertEqual(tied, (best, paths), message)
            best, paths = tied
            alignments = aligner.align(seqA, seqB)
            self.assertEqual(
                (alignments.score, len(alignments)), (best, len(paths)), message
            )
            found = [
                tuple(map(tuple, c)) for c in coordinates(alignments, len(paths) + 1)
            ]
            self.assertEqual((len(found), set(found)), (len(paths), paths), message)
            indexed = [
                tuple(map(tuple, alignments[k].coordinates.tolist()))
                for k in range(len(paths))
            ]
            self.assertEqual(indexed, found, message)


class TestSnapshot(unittest.TestCase):
    """Changes made after align() do not change the alignments."""

    def check(self, aligner, seqA, seqB, change):
        expected = aligner.align(seqA, seqB)
        reference = (expected[0].coordinates, expected[1].coordinates, len(expected))
        self.assertGreater(reference[2], 2)
        forced = forced_align(aligner, seqA, seqB, budgets=(1, 1))
        self.assertIs(type(forced._paths), LinearPaths, aligner.algorithm)
        change()
        self.assertTrue(np.array_equal(forced[0].coordinates, reference[0]))
        self.assertTrue(np.array_equal(forced[1].coordinates, reference[1]))
        self.assertEqual(len(forced), reference[2])

    def test_scores(self):
        seqA, seqB = "GAACTNGACGTTANCC", "GACNTGACGTAACCA"

        def change(aligner):
            aligner.match_score, aligner.mismatch_score, aligner.gap_score = -3, 2, 0.5
            aligner.open_internal_deletion_score, aligner.epsilon, aligner.wildcard = (
                -1.5,
                10,
                "A",
            )

        for aligner in (
            nw_aligner(wildcard="N"),
            gotoh_aligner(
                wildcard="N", mismatch_score=0, open_gap_score=-0.5, extend_gap_score=0
            ),
            sw_aligner(wildcard="N", mismatch_score=0, gap_score=0),
            gotoh_local_aligner(
                wildcard="N", mismatch_score=0, open_gap_score=-0.5, extend_gap_score=0
            ),
        ):
            self.check(aligner, seqA, seqB, functools.partial(change, aligner))

    def test_array(self):
        seqA, seqB = "GAACTTGACGTTAGCC", "GACATGACGTAACCA"

        def change(matrix):
            for letter in "ACGT":
                matrix[letter, letter] = -10

        for make in (nw_aligner, gotoh_aligner, sw_aligner, gotoh_local_aligner):
            matrix = substitution_matrices.load("NUC.4.4")
            self.check(
                make(substitution_matrix=matrix),
                seqA,
                seqB,
                functools.partial(change, matrix),
            )

    def test_caller_arrays(self):
        def change(seqA, seqB, matrix):
            seqA[:], seqB[:], matrix[:, :] = 0, 1, 5

        gotoh_local = functools.partial(
            gotoh_local_aligner, open_gap_score=-1, extend_gap_score=-0.5
        )
        for make in (nw_aligner, gotoh_aligner, sw_aligner, gotoh_local):
            matrix = 2 * np.identity(4) - 1
            seqA = np.array(["ACGT".index(c) for c in "GAACTTGACGTTAGCCTA"], np.int32)
            seqB = np.array(["ACGT".index(c) for c in "GACATGACGTAACCA"], np.int32)
            self.check(
                make(substitution_matrix=matrix),
                seqA,
                seqB,
                functools.partial(change, seqA, seqB, matrix),
            )


class TestThreads(unittest.TestCase):
    """Concurrent next(), len() and reset() on one paths object."""

    def test_threads(self):
        for aligner in (
            nw_aligner(mismatch_score=0, gap_score=0),
            gotoh_aligner(open_gap_score=-0.5, extend_gap_score=-1),
            sw_aligner(mismatch_score=0, gap_score=0),
            gotoh_local_aligner(open_gap_score=-0.5, extend_gap_score=-1),
        ):
            with self.subTest(algorithm=aligner.algorithm):
                self.check(aligner)

    def check(self, aligner):
        seqA, seqB = "GAACTTGACGTTAGCCTA", "GACATGACGTAACCA"
        expected = aligner.align(seqA, seqB)
        length = len(expected)
        self.assertGreater(length, 10)
        paths = set(expected._paths)
        self.assertEqual(len(paths), length)
        shared = forced_align(aligner, seqA, seqB, budgets=(1, 1))._paths
        self.assertIs(type(shared), LinearPaths)
        barrier = threading.Barrier(4)
        errors = []

        def work(seed):
            rng = random.Random(seed)
            try:
                barrier.wait()
                for _ in range(50):
                    action = rng.choice("nnnlr")
                    if action == "n":
                        try:
                            path = next(shared)
                        except StopIteration:
                            continue
                        if path not in paths:
                            errors.append(f"unexpected path {path}")
                    elif action == "l":
                        if len(shared) != length:
                            errors.append(f"unexpected length {len(shared)}")
                    else:
                        shared.reset()
            except Exception as exception:  # noqa: BLE001
                errors.append(repr(exception))

        threads = [threading.Thread(target=work, args=(seed,)) for seed in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])


@unittest.skipUnless(hasattr(signal, "setitimer"), "requires POSIX interval timers")
@unittest.skipUnless(
    platform.python_implementation() == "CPython",
    "PyPy runs Python signal handlers only once a C call has returned",
)
class TestInterrupt(unittest.TestCase):
    """KeyboardInterrupt during the traceback leaves the object usable."""

    @classmethod
    def setUpClass(cls):
        rng = random.Random(3000)
        cls.seqs = (random_dna(rng, 3000), random_dna(rng, 3000))
        # A short local alignment of random sequences may finish before the
        # third 1 ms timer tick. The repeat gives two long local paths.
        block = random_dna(rng, 2000)
        mutated = "".join(
            rng.choice("ACGT") if rng.random() < 0.15 else c for c in block
        )
        cls.gotoh_local_seqs = (block + block, mutated)
        cls.cases = [
            (nw_aligner(), cls.seqs),
            (gotoh_aligner(), cls.seqs),
            (sw_aligner(), cls.seqs),
            (gotoh_local_aligner(), cls.gotoh_local_seqs),
        ]
        cls.expected = [(a, s, a.align(*s)) for a, s in cls.cases]

    @contextlib.contextmanager
    def alarms(self, handler, delay, interval=0):
        previous = signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, delay, interval)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            # Discard SIGALRM still pending for another thread, such as a
            # pytest-xdist worker's. Restoring the default first could end
            # the process.
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
            signal.signal(signal.SIGALRM, previous)

    def interrupt(self, paths, returned, call=next):
        calls = 0

        def handler(signum, frame):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise KeyboardInterrupt

        with self.alarms(handler, 0.001, 0.001):
            returned.append(call(paths))

    def test_interrupt(self):
        stages = (("first path", 5), ("full matrix", 5), ("count", 3))
        for aligner, seqs, expected in self.expected:
            with self.subTest(algorithm=aligner.algorithm):
                reference = (
                    expected[0].coordinates,
                    expected[1].coordinates,
                    count(expected),
                )
                for stage, repeats in stages:
                    for _ in range(repeats):
                        alignments = forced_align(aligner, *seqs, budgets=DEFAULT[1:])
                        paths = alignments._paths
                        if stage == "full matrix":
                            next(paths)
                        returned = []
                        call = len if stage == "count" else next
                        with self.assertRaises(KeyboardInterrupt, msg=stage):
                            self.interrupt(paths, returned, call)
                        self.assertEqual(returned, [], stage)
                        self.assertFalse(paths._materialized, stage)
                        alignments.rewind()
                        if stage == "count":
                            self.assertEqual(count(alignments), reference[2])
                            self.assertFalse(paths._materialized)
                        self.assertTrue(
                            np.array_equal(alignments[0].coordinates, reference[0])
                        )
                        self.assertTrue(
                            np.array_equal(alignments[1].coordinates, reference[1])
                        )
                        self.assertEqual(count(alignments), reference[2])

    def test_reentry(self):
        aligner, seqs, expected = self.expected[0]

        def handler(signum, frame):
            try:
                paths.reset()
            except RuntimeError:
                signal.setitimer(signal.ITIMER_REAL, 0)
                with self.assertRaisesRegex(RuntimeError, "being computed"):
                    len(paths)
                raise

        alignments = forced_align(aligner, *seqs)
        paths = alignments._paths
        with (
            self.alarms(handler, 0.001, 0.001),
            self.assertRaisesRegex(RuntimeError, "being computed"),
        ):
            next(paths)
        self.assertTrue(
            np.array_equal(alignments[0].coordinates, expected[0].coordinates)
        )


original_align = Align.PairwiseAligner.align
align_lock = threading.Lock()
calls = {"tests": 0, NW: 0, GOTOH: 0, SW: 0, GOTOH_LOCAL: 0}


def checked_align(self, *args, **kwargs):
    """Check [0] against the full matrix, then align in linear space."""
    with align_lock:
        forced = original_align(self, *args, **kwargs)
        algorithm = self.algorithm
        if algorithm not in (NW, GOTOH, SW, GOTOH_LOCAL):
            return forced
        assert type(forced._paths) is LinearPaths, type(forced._paths)
        calls[algorithm] += 1
        with limits(*DEFAULT):
            expected = original_align(self, *args, **kwargs)
        assert forced.score == expected.score, (forced.score, expected.score)
        assert np.array_equal(forced[0].coordinates, expected[0].coordinates)
        return original_align(self, *args, **kwargs)


class Forced:
    """Mixin running a test case of test_pairwise_aligner in linear space."""

    def setUp(self):
        calls["tests"] += 1
        previous = set_limits(ALWAYS, 1 << 16, 1 << 12)
        self.addCleanup(set_limits, *previous)
        Align.PairwiseAligner.align = checked_align
        self.addCleanup(setattr, Align.PairwiseAligner, "align", original_align)
        super().setUp()


NOT_FORCED = {"TestMatrixAllocationGuards"}


def forced_classes(module):
    """Return a forced re-run class for each test case class of a module."""
    return {
        f"Forced{name}": type(f"Forced{name}", (Forced, value), {})
        for name, value in vars(module).items()
        if (
            isinstance(value, type)
            and issubclass(value, unittest.TestCase)
            and value.__module__ == module.__name__
            and name not in NOT_FORCED
        )
    }


FORCED = forced_classes(test_pairwise_aligner)
globals().update(FORCED)


def skipped(test):
    return getattr(test, "__unittest_skip__", False)


class TestForcedRerun(unittest.TestCase):
    """Check the forced re-run as a whole; its classes sort before this one."""

    def test_routed(self):
        loader = unittest.TestLoader()
        tests = [
            name
            for cls in FORCED.values()
            if not skipped(cls)
            for name in loader.getTestCaseNames(cls)
            if not skipped(getattr(cls, name))
        ]
        if calls["tests"] < len(tests):
            self.skipTest("needs the whole forced re-run in this process")
        self.assertGreater(calls[NW], 50)
        self.assertGreater(calls[GOTOH], 50)
        self.assertGreater(calls[SW], 40)
        self.assertGreater(calls[GOTOH_LOCAL], 50)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
