# Copyright 2003, 2007 by Sebastian Bassi. sbassi@genesdigitales.com
# All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Local Composition Complexity."""

import math

from Bio.Seq import MutableSeq
from Bio.Seq import Seq


def lcc_mult(seq, wsize):
    """Calculate Local Composition Complexity (LCC) values over sliding window.

    Returns a list of floats, the LCC values for a sliding window over
    the sequence.

    seq - an unambiguous DNA sequence (a string or Seq object)
    wsize - window size, integer

    The result is the same as applying lcc_simp multiple times, but this
    version is optimized for speed. The optimization works by using the
    value of previous window as a base to compute the next one.
    """
    l4 = math.log(4)
    s = seq.upper()
    if not s or wsize < 1:
        # No first window to slide from: the IndexError the sequence's own
        # indexing gives, as before
        s[:0][0]
    if isinstance(s, (Seq, MutableSeq)):
        # Faster to slice and iterate; one letter per byte, as indexing gives
        s = bytes(s).decode("latin-1")
    compone = [0] + [
        ((i + 1) / wsize) * math.log((i + 1) / wsize) / l4 for i in range(wsize)
    ]
    window = s[:wsize]
    cant_a = window.count("A")
    cant_c = window.count("C")
    cant_t = window.count("T")
    cant_g = window.count("G")
    term_a = compone[cant_a]
    term_c = compone[cant_c]
    term_t = compone[cant_t]
    term_g = compone[cant_g]
    lcc = -(term_a + term_c + term_t + term_g)
    lccsal = [lcc]
    append = lccsal.append
    for out_base, in_base in zip(s, s[wsize:]):
        if out_base == in_base:
            append(lcc)
            continue
        if out_base == "A":
            cant_a -= 1
        elif out_base == "C":
            cant_c -= 1
        elif out_base == "T":
            cant_t -= 1
        elif out_base == "G":
            cant_g -= 1
        else:
            continue
        if in_base == "A":
            cant_a += 1
            term_a = compone[cant_a]
        elif in_base == "C":
            cant_c += 1
            term_c = compone[cant_c]
        elif in_base == "T":
            cant_t += 1
            term_t = compone[cant_t]
        elif in_base == "G":
            cant_g += 1
            term_g = compone[cant_g]
        else:
            continue
        if out_base == "A":
            term_a = compone[cant_a]
        elif out_base == "C":
            term_c = compone[cant_c]
        elif out_base == "T":
            term_t = compone[cant_t]
        else:
            term_g = compone[cant_g]
        lcc = -(term_a + term_c + term_t + term_g)
        append(lcc)
    return lccsal


def lcc_simp(seq):
    """Calculate Local Composition Complexity (LCC) for a sequence.

    seq - an unambiguous DNA sequence (a string or Seq object)

    Returns the Local Composition Complexity (LCC) value for the entire
    sequence (as a float).

    Reference:
    Andrzej K Konopka (2005) Sequence Complexity and Composition
    https://doi.org/10.1038/npg.els.0005260
    """
    wsize = len(seq)
    seq = seq.upper()
    l4 = math.log(4)
    total = 0
    for base in ("A", "C", "T", "G"):
        count = seq.count(base)
        if count:
            freq = count / wsize
            total += freq * math.log(freq) / l4
    return -total
