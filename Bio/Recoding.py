# Copyright 2026 by Dan Bolser.  All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Translate genes that a table of three-letter codons cannot describe.

The translate method of a Seq object reads three letters at a time, and gives
each codon one meaning. Some genes need more than that:

 - codons of two or four letters, read by unusual or engineered tRNAs
 - one codon with its own meaning at one place, such as selenocysteine at TGA
 - ribosomes that slip by a letter (a programmed frameshift) or skip many

This module reads such genes when you know the rules, and records which letters
gave each residue:

>>> from Bio.Recoding import GeneticCode, Jump, Recode
>>> code = GeneticCode(1, extra={"AGGA": "S"})
>>> reading = code.decode("ATGAGGAAAATAA")
>>> reading.protein
Seq('MSK*')
>>> reading.codons[1]
Codon(start=3, end=7, residue='S')

Exceptions at one place are given as events. Positions count from zero, as in
Python slices. Here the second codon is selenocysteine, and then the ribosome
slips forward over one letter:

>>> code = GeneticCode(1)
>>> code.decode("ATGTGACAAATAA", [Recode(3, 6, "U"), Jump(6, 7)]).protein
Seq('MUK*')

If you know the code but not where its extra codons are used, find_readings
looks for every way to read the sequence as one complete gene. In this one the
AGGA must be read as four letters, or the reader misses the stop codon:

>>> code = GeneticCode(1, extra={"AGGA": "S"})
>>> [str(reading.protein) for reading in code.find_readings("ATGAGGACTAAACTAA")]
['MSLN*']

If you have a related protein, rank_readings puts first the readings that are
most like it. It can also try frameshifts at every codon.

Some molecules are not read off one stretch of DNA, but put together from
pieces: trans-spliced and edited RNA, or genes unscrambled by ciliates. A
CompoundLocation can describe how, and its extract method builds the product.
The functions to_source and to_product then say where a place in the product came
from, and where a place in a source ended up.

This module is experimental, so it may change without a deprecation period.
"""

import heapq
import random
import warnings
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from itertools import count
from itertools import islice
from string import ascii_letters
from types import MappingProxyType
from typing import Any
from typing import NamedTuple
from typing import TYPE_CHECKING

from Bio import BiopythonExperimentalWarning
from Bio import BiopythonWarning
from Bio.Data import CodonTable
from Bio.Data import IUPACData
from Bio.Seq import MutableSeq
from Bio.Seq import Seq
from Bio.SeqFeature import CompoundLocation
from Bio.SeqFeature import SimpleLocation

if TYPE_CHECKING:
    import numpy as np

    from Bio.Align.substitution_matrices import Array

warnings.warn(
    "Bio.Recoding is an experimental module which may undergo significant changes"
    " prior to its future official release.",
    BiopythonExperimentalWarning,
)


class Codon(NamedTuple):
    """The letters from start to end of a sequence, read as one residue."""

    start: int
    end: int
    residue: str


class Recode(NamedTuple):
    """Read the letters from start to end as this residue ("*" for a stop)."""

    start: int
    end: int
    residue: str


class Jump(NamedTuple):
    """On reaching start, carry on reading from end.

    This is a +1 frameshift if end is start + 1, a -1 frameshift if it is
    start - 1, and a bypass if it is further on. It happens once.
    """

    start: int
    end: int


@dataclass(frozen=True)
class Reading:
    """One way to read a sequence, as the codons in the order they are read."""

    codons: tuple[Codon, ...]

    @property
    def protein(self) -> Seq:
        """The protein sequence, with "*" for a stop codon."""
        return Seq("".join(codon.residue for codon in self.codons))

    @property
    def jumps(self) -> tuple[Jump, ...]:
        """The places where a codon does not start where the last one ended."""
        ends = [0, *(codon.end for codon in self.codons)]
        return tuple(
            Jump(end, codon.start)
            for end, codon in zip(ends, self.codons)
            if end != codon.start
        )


class RankedReading(NamedTuple):
    """A reading, and how well its protein aligns to a related one."""

    score: float
    reading: Reading


def _normalise(sequence: str) -> str:
    """Return a sequence in upper case DNA letters (PRIVATE)."""
    return sequence.upper().replace("U", "T")


def _could_be(letters: str, codon: str) -> bool:
    """Check if these letters, maybe ambiguous, could be the codon (PRIVATE)."""
    values = IUPACData.ambiguous_dna_values
    return len(letters) == len(codon) and all(
        base in values.get(letter, "")
        for letter, base in zip(letters, codon, strict=True)
    )


class GeneticCode:
    """An NCBI codon table with extra codons, which can be of any length.

    In decode an extra codon always wins over the codon table. If more than one
    matches, the longest wins. For example, if AGGA is an extra codon then AGG is
    only read from the table when the next letter is not an A.

    >>> from Bio.Recoding import GeneticCode
    >>> GeneticCode(4).decode("ATGTGATAA").protein
    Seq('MW*')
    >>> GeneticCode(1, extra={"AGGA": "S"}).decode("ATGAGGATAA").protein
    Seq('MS*')
    """

    def __init__(
        self, table: int | str = 1, extra: Mapping[str, str] | None = None
    ) -> None:
        """Initialize the class.

        Arguments:
         - table - the number or name of an NCBI codon table.
         - extra - a dictionary of codons, of any length, to residues. Use "*"
           for a stop codon. DNA or RNA letters can be used. A codon of three
           letters changes the meaning of that codon.

        """
        if isinstance(table, int):
            self._table = CodonTable.ambiguous_dna_by_id[table]
        else:
            self._table = CodonTable.ambiguous_dna_by_name[table]
        residues: dict[str, str] = {}
        for codon, residue in (extra or {}).items():
            codon = _normalise(codon)
            if residues.setdefault(codon, residue) != residue:
                raise ValueError(f"Extra codon {codon!r} is given two residues")
            if not codon or set(codon) - set("ACGT"):
                raise ValueError(f"Extra codon {codon!r} is not made of A, C, G and T")
            _check_residue(residue)
        self._extra = MappingProxyType(residues)
        self._longest_first = sorted(residues, key=len, reverse=True)
        self._stop_codons = frozenset(self._table.stop_codons)
        # Some tables have codons that can be a stop codon or an amino acid
        self._dual_coding = [
            codon
            for codon in sorted(self._stop_codons)
            if set(codon) <= set("ACGT") and codon in self._table.forward_table
        ]

    @property
    def extra(self) -> Mapping[str, str]:
        """The extra codons and their residues, in DNA letters. Read-only."""
        return self._extra

    def _read_table(self, letters: str) -> str:
        """Return the residue for three letters from the codon table (PRIVATE)."""
        try:
            return self._table.forward_table[letters]
        except KeyError:
            if letters in self._stop_codons:
                return "*"
        except CodonTable.TranslationError:
            pass  # such as TAN, which could be a stop codon or an amino acid
        if set(letters) - set(IUPACData.ambiguous_dna_letters):
            raise CodonTable.TranslationError(f"Codon '{letters}' is invalid")
        return "X"

    def decode(
        self,
        sequence: str | Seq | MutableSeq,
        events: Iterable[Recode | Jump] = (),
        to_stop: bool = False,
    ) -> Reading:
        """Read a sequence from its first letter, by known rules.

        Arguments:
         - sequence - the DNA or RNA to read.
         - events - Recode and Jump objects, for what happens at one place only.
           These win over the extra codons and the codon table.
         - to_stop - stop at the first stop codon, and leave it out? If not (the
           default) reading carries on to the end of the sequence.

        There is one answer, as each step depends only on where the last ended.
        An event that the reader never reaches, such as one in another reading
        frame, raises a ValueError.

        In a few codon tables, such as 27, a codon can be a stop codon or an
        amino acid. It is read as the amino acid with a warning, or with to_stop
        raises a TranslationError. Use a Recode event to say which it is.
        """
        letters = _normalise(str(sequence))
        recodes: dict[int, Recode] = {}
        jumps: dict[int, Jump] = {}
        for event in events:
            if isinstance(event, Recode):
                valid = 0 <= event.start < event.end <= len(letters)
                _check_residue(event.residue)
                repeated = event.start in recodes
                recodes[event.start] = event
            elif isinstance(event, Jump):
                valid = 0 <= event.start <= len(letters) >= event.end >= 0
                repeated = event.start in jumps
                jumps[event.start] = event
            else:
                raise TypeError(f"Expected a Recode or Jump, not {event!r}")
            if not valid:
                raise ValueError(f"{event} does not fit in the sequence")
            if repeated:
                raise ValueError(f"{event} starts at the same place as another")
        codons = []
        position = 0
        stopped = False
        dual_coding = None
        while True:
            if position in jumps:
                position = jumps.pop(position).end
                continue
            if position in recodes:
                codon = Codon(*recodes.pop(position))
            else:
                extra = self._find_extra(letters, position)
                if extra:
                    end = position + len(extra)
                    codon = Codon(position, end, self.extra[extra])
                elif position + 3 <= len(letters):
                    end = position + 3
                    triplet = letters[position:end]
                    residue = self._read_table(triplet)
                    # An X already says that the codon is not known
                    if residue != "X" and any(
                        _could_be(triplet, codon) for codon in self._dual_coding
                    ):
                        place = f"'{triplet}' at position {position}"
                        dual_coding = dual_coding or place
                        if to_stop:
                            raise CodonTable.TranslationError(
                                f"Codon {place} can be a stop codon or an amino acid"
                            )
                    codon = Codon(position, end, residue)
                else:
                    break
            if to_stop and codon.residue == "*":
                stopped = True
                break
            codons.append(codon)
            position = codon.end
        unused: list[Recode | Jump] = [*recodes.values(), *jumps.values()]
        if unused:
            raise ValueError(f"{unused[0]} was not used, as no codon starts there")
        if dual_coding:
            warnings.warn(
                f"Codon {dual_coding} can be a stop codon, but was read as an amino"
                " acid",
                BiopythonWarning,
            )
        if position < len(letters) and not stopped:
            warnings.warn(
                f"The last {len(letters) - position} letters are not a whole codon",
                BiopythonWarning,
            )
        return Reading(tuple(codons))

    def _find_extra(self, letters: str, position: int) -> str | None:
        """Return the extra codon to read at this position, if any (PRIVATE)."""
        for codon in self._longest_first:
            found = letters[position : position + len(codon)]
            if found == codon:
                return codon
            if _could_be(found, codon):
                raise CodonTable.TranslationError(
                    f"Cannot tell if '{found}' at position {position} is the codon"
                    f" '{codon}'"
                )
        return None

    def find_readings(self, sequence: str | Seq | MutableSeq) -> Iterator[Reading]:
        """Find every way to read a sequence as one complete gene.

        Reading starts at the first letter, and must end with a stop codon at
        the last letter, with no stop codon before it. At each extra codon both
        that and the codon table are tried, so unlike in decode an extra codon
        need not be used every time it could be.

        The readings are found as you ask for them, those which use the fewest
        extra codons first. There can be a great many, so use itertools.islice
        to take a few, or count_readings to count them all quickly.

        An open reading frame is weak evidence, above all in a short gene. If
        there is more than one reading, compare the proteins to related ones.

        Ambiguous letters such as N raise a TranslationError, as they could hide
        a stop codon or an extra codon.
        """
        letters = _normalise(str(sequence))
        choices = self._list_choices(letters)
        # The fewest extra codons needed from each position to the end, if the
        # end can be reached at all. Each step then only takes a way that leads
        # there, so there is no backtracking.
        fewest: dict[int, int] = {len(letters): 0}
        for position in reversed(range(len(letters))):
            costs = [
                fewest[codon.end] + is_extra
                for codon, is_extra in choices[position]
                if codon.end in fewest
            ]
            if costs:
                fewest[position] = min(costs)
        if not letters or 0 not in fewest:
            return
        # Take the reading with the lowest total first, and of those with equal
        # totals the newest, which is the one nearest to the end.
        order = count(0, -1)
        # Each path is its last codon and the path before that
        heap: list[tuple[int, int, int, int, tuple | None]]
        heap = [(fewest[0], next(order), 0, 0, None)]
        while heap:
            _, _, used, position, path = heapq.heappop(heap)
            if position == len(letters):
                codons = []
                while path:
                    codon, path = path
                    codons.append(codon)
                yield Reading(tuple(reversed(codons)))
                continue
            for codon, is_extra in choices[position]:
                if codon.end in fewest:
                    total = used + is_extra + fewest[codon.end]
                    heapq.heappush(
                        heap,
                        (
                            total,
                            next(order),
                            used + is_extra,
                            codon.end,
                            (codon, path),
                        ),
                    )

    def count_readings(self, sequence: str | Seq | MutableSeq) -> int:
        """Count the readings that find_readings would give, without listing them.

        >>> from Bio.Recoding import GeneticCode
        >>> code = GeneticCode(1, extra={"AGGAGG": "S"})
        >>> code.count_readings("ATG" + "AGGAGGCCC" * 100 + "TAA") == 2**100
        True
        """
        letters = _normalise(str(sequence))
        if not letters:
            return 0
        choices = self._list_choices(letters)
        ways = [0] * len(letters) + [1]
        for position in reversed(range(len(letters))):
            ways[position] = sum(ways[codon.end] for codon, _ in choices[position])
        return ways[0]

    def rank_readings(
        self,
        sequence: str | Seq | MutableSeq,
        protein: str | Seq | MutableSeq,
        jumps: Iterable[int] = (),
        jump_score: float = -47,
        extra_score: float = 0,
        substitution_matrix: "str | Array" = "BLASTP",
        open_gap_score: float = -12,
        extend_gap_score: float = -1,
    ) -> Iterator[RankedReading]:
        """Find the readings most like a related protein, the best first.

        Arguments:
         - sequence - the DNA or RNA of one complete gene, as for find_readings.
         - protein - a related protein, such as the same one in another species.
         - jumps - the lengths of jumps to try between any two codons. For
           example, (1, -1) tries +1 and -1 frameshifts everywhere. By default
           none are tried. The codon after a jump back must end further on than
           the one before it.
         - jump_score - a score to add for each jump. The default is for an
           event at one codon in 3 million. This is how often genes with a
           programmed frameshift are annotated in ten genomes from E. coli to
           human, leaving out transposons.
         - extra_score - a score to add for each extra codon used. Make it
           negative to use them only if they improve the alignment that much.
           For an event with a chance of p at each such codon, use about
           log(p) / 0.32. In E. coli, 1 in 400 TGA codons at the end of a gene or
           in one is selenocysteine, which gives -19.
         - substitution_matrix - a name for Bio.Align.substitution_matrices.load
           or an Array. The default, which BLAST uses, scores selenocysteine
           as cysteine. Residues that are not in the matrix are scored as X.
         - open_gap_score, extend_gap_score - scores for the first residue of a
           gap in either protein, and for each one after it.

        The score is that of the best global alignment of the two proteins, as
        from Bio.Align.PairwiseAligner, plus those for jumps and extra codons.
        All readings are considered, not only likely ones, and they are found as
        you ask for them.

        Human antizyme needs a +1 frameshift. This is a short made-up gene with
        one, and part of a related protein:

        >>> from Bio.Recoding import GeneticCode
        >>> ranked = GeneticCode(1).rank_readings(
        ...     "ATGTGGTGCTCCTGATGCCCCGCACCCATAA", "MWCSDAPHP", jumps=(1, -1)
        ... )
        >>> score, reading = next(ranked)
        >>> reading.protein
        Seq('MWCSDAPHP*')

        Look at the second reading too, if there is one. If its score is close
        to the first, the protein does not say which is right. A frameshift can often
        be moved a codon or two with little change, for example. And the first
        reading is the best even if the proteins are not related, so compare
        the score to those from shuffled_scores.

        To find the first reading, time and memory grow with the length of the
        sequence times that of the protein. With both frameshifts, a gene of
        3,000 letters takes about 2 seconds and 80 MB. Each further reading
        adds to this, and there can be a great many.
        """
        import numpy as np

        letters = _normalise(str(sequence))
        if not np.isfinite(
            [jump_score, extra_score, open_gap_score, extend_gap_score]
        ).all():
            raise ValueError("The scores must be finite numbers")
        jumps = set(jumps)
        if 0 in jumps:
            raise ValueError("A jump cannot have a length of zero")
        choices = self._list_choices(letters)
        # The codons that could be read next from each position, with a score
        steps: list[list[tuple[Codon, float]]] = []
        reachable = {0}
        for position in range(len(letters)):
            if position not in reachable:
                steps.append([])
                continue
            here = [(codon, extra_score * extra) for codon, extra in choices[position]]
            if position:
                for length in jumps:
                    if 0 <= position + length < len(letters):
                        here += [
                            (codon, jump_score + extra_score * extra)
                            for codon, extra in choices[position + length]
                            # A jump back must not go on for ever
                            if codon.end > position
                        ]
            steps.append(here)
            reachable.update(codon.end for codon, _ in here)
        protein = _clean_protein(protein)
        score_residue = _load_scores(protein, substitution_matrix)
        size = len(protein) + 1
        ramp = extend_gap_score * np.arange(size)

        def close_gap(best: "np.ndarray") -> "np.ndarray":
            """Return the best score if a gap here takes in residues of the protein."""
            # The gap ends at any later residue
            reach = np.maximum.accumulate((best + ramp)[::-1])[::-1] - ramp
            closed = np.full(size, -np.inf)
            closed[:-1] = reach[1:] + open_gap_score
            return closed

        # The best score from each position to the end, for each number of
        # residues of the protein already used: after a pair of residues, and
        # after a codon with a gap in the protein, which costs less to extend.
        after_pair: dict[int, np.ndarray] = {}
        after_gap: dict[int, np.ndarray] = {}
        for position in reversed(range(len(letters))):
            pair = np.full(size, -np.inf)
            gap = np.full(size, -np.inf)
            for codon, score in steps[position]:
                if codon.residue == "*":
                    pair[-1] = max(pair[-1], score)
                elif codon.end in after_pair:
                    np.maximum(
                        pair[:-1],
                        after_pair[codon.end][1:]
                        + score_residue(codon.residue)
                        + score,
                        out=pair[:-1],
                    )
                    np.maximum(gap, after_gap[codon.end] + score, out=gap)
            opened = np.maximum(pair, gap + open_gap_score)
            extended = np.maximum(pair, gap + extend_gap_score)
            closed = close_gap(opened)
            if opened.max() > -np.inf or closed.max() > -np.inf:
                after_pair[position] = np.maximum(opened, closed)
                after_gap[position] = np.maximum(extended, closed)
        if 0 not in after_pair:
            return
        # As in find_readings, extend the reading with the best possible total.
        # Each has the best scores so far, after a pair and after a gap.
        order = count(0, -1)
        pair = np.full(size, -np.inf)
        pair[0] = 0
        gap = np.full(size, -np.inf)
        heap: list[tuple]
        heap = [(-after_pair[0][0], next(order), 0, None, pair, gap)]
        while heap:
            total, _, position, path, pair, gap = heapq.heappop(heap)
            if position == len(letters):
                codons = []
                while path:
                    codon, path = path
                    codons.append(codon)
                yield RankedReading(-float(total), Reading(tuple(reversed(codons))))
                continue
            # Allow for a gap in this reading before the next codon
            best = np.maximum(pair, gap)
            skipped = np.full(size, -np.inf)
            skipped[1:] = (np.maximum.accumulate(best - ramp) + ramp)[:-1]
            skipped += open_gap_score
            best = np.maximum(best, skipped)
            for codon, score in steps[position]:
                if codon.residue == "*":
                    reached = best[-1] + score
                    new_pair = new_gap = None
                elif codon.end in after_pair:
                    new_pair = np.full(size, -np.inf)
                    new_pair[1:] = best[:-1] + score_residue(codon.residue) + score
                    new_gap = np.maximum(
                        np.maximum(pair, skipped) + open_gap_score,
                        gap + extend_gap_score,
                    )
                    new_gap += score
                    reached = max(
                        (new_pair + after_pair[codon.end]).max(),
                        (new_gap + after_gap[codon.end]).max(),
                    )
                else:
                    continue
                if reached > -np.inf:
                    heapq.heappush(
                        heap,
                        (
                            -reached,
                            next(order),
                            codon.end,
                            (codon, path),
                            new_pair,
                            new_gap,
                        ),
                    )

    def shuffled_scores(
        self,
        sequence: str | Seq | MutableSeq,
        protein: str | Seq | MutableSeq,
        count: int = 100,
        seed: int | None = None,
        **options: Any,
    ) -> list[float]:
        """Return the best score for each of many shuffled copies of a protein.

        Arguments:
         - sequence, protein - as for rank_readings.
         - count - how many shuffled copies to try.
         - seed - a number, to get the same shuffled copies each time.
         - options - any others of rank_readings. Use the same ones.

        The shuffled proteins have the right residues in the wrong order, so
        they show what score the gene can get by chance, given all the ways there
        are to read it. The more of them that do as well as the related protein,
        the weaker the evidence for the reading.

        >>> from Bio.Recoding import GeneticCode
        >>> code = GeneticCode(1)
        >>> gene, protein = "ATGTGGTGCTCCTGATGCCCCGCACCCATAA", "MWCSDAPHP"
        >>> score, reading = next(code.rank_readings(gene, protein, jumps=(1, -1)))
        >>> chance = code.shuffled_scores(gene, protein, seed=1, jumps=(1, -1))
        >>> len(chance), score > max(chance)
        (100, True)
        """
        rng = random.Random(seed)
        residues = list(_clean_protein(protein))
        if "jumps" in options:  # it may be an iterator
            options["jumps"] = tuple(options["jumps"])
        scores = []
        for _ in range(count):
            rng.shuffle(residues)
            ranked = self.rank_readings(sequence, "".join(residues), **options)
            scores += [score for score, _ in islice(ranked, 1)]
        return scores

    def _list_choices(self, letters: str) -> list[list[tuple[Codon, bool]]]:
        """List the codons that could be read at each position (PRIVATE).

        Each comes with whether it is an extra codon. Stop codons are left out
        unless they end at the last letter, where nothing else can be.
        """
        unknown = set(letters) - set("ACGT")
        if unknown:
            raise CodonTable.TranslationError(
                f"Cannot search a sequence with the letter '{min(unknown)}'"
            )
        choices = []
        for position in range(len(letters)):
            here = [
                (Codon(position, position + len(extra), self.extra[extra]), True)
                for extra in self._longest_first
                if letters.startswith(extra, position)
            ]
            end = position + 3
            triplet = letters[position:end]
            if len(triplet) == 3:
                if end == len(letters) and triplet in self._stop_codons:
                    residue = "*"
                else:
                    residue = self._read_table(triplet)
                codon = Codon(position, end, residue)
                # The same reading must not be found twice
                here = [choice for choice in here if choice[0] != codon]
                here.append((codon, False))
            choices.append(
                [
                    (codon, is_extra)
                    for codon, is_extra in here
                    if (codon.residue == "*") == (codon.end == len(letters))
                ]
            )
        return choices


def _clean_protein(protein: str | Seq | MutableSeq) -> str:
    """Return a protein in upper case without a final stop codon (PRIVATE)."""
    letters = str(protein).removesuffix("*")
    if not letters or set(letters) - set(ascii_letters):
        raise ValueError("The protein is empty, or has characters but letters")
    return letters.upper()


def to_source(
    location: SimpleLocation | CompoundLocation,
    recipe: SimpleLocation | CompoundLocation,
) -> SimpleLocation | CompoundLocation:
    """Return where a location in a product came from in its sources.

    Arguments:
     - location - a location in the product, without a ref.
     - recipe - the location which makes the product when extracted. Its parts
       can be in any order, on either strand, and in several records, each named
       by its ref. Each must be within its source, which is not checked.

    The result gives the same letters from the sources as location does from the
    product, if all are in DNA letters, as extract does not keep the U of RNA on
    the reverse strand. A strand of None is taken as forward. Here the product is three letters from the end of one record, and
    then four from the reverse strand of another:

    >>> from Bio.Recoding import to_source
    >>> from Bio.SeqFeature import CompoundLocation, SimpleLocation
    >>> sources = {"A": "AAACCC", "B": "GGGTTT"}
    >>> recipe = CompoundLocation(
    ...     [SimpleLocation(3, 6, 1, ref="A"), SimpleLocation(1, 5, -1, ref="B")]
    ... )
    >>> product = recipe.extract("", references=sources)
    >>> product
    'CCCAACC'
    >>> place = to_source(SimpleLocation(2, 5, 1), recipe)
    >>> print(place)
    join{A[5:6](+), B[3:5](-)}
    >>> place.extract("", references=sources) == product[2:5]
    True

    To insert letters, give the recipe a part from a record of them, such as "C".
    To delete letters, leave them out between two parts.

    If a product is made in steps, use this to join the recipes into one: the
    recipe of the second step is a location in the product of the first. Any of
    its parts which have a ref are in other records, and are kept as they are.
    """
    parts: list[SimpleLocation] = []
    for part in location.parts:
        if part.ref or part.ref_db:  # as in extract
            parts.append(part)
            continue
        start, end = int(part.start), int(part.end)
        if not 0 <= start < end <= len(recipe):
            raise ValueError(f"{part} is empty, or not in the product")
        pieces = []
        offset = 0
        for piece in recipe.parts:
            first, last = max(start, offset), min(end, offset + len(piece))
            if first < last:
                strand = piece.strand or 1
                if strand == -1:
                    source = int(piece.end) - (last - offset)
                else:
                    source = int(piece.start) + first - offset
                pieces.append(
                    SimpleLocation(
                        source,
                        source + last - first,
                        strand * (part.strand or 1),
                        ref=piece.ref,
                        ref_db=piece.ref_db,
                    )
                )
            offset += len(piece)
        parts += pieces[::-1] if part.strand == -1 else pieces
    merged = parts[:1]
    for part in parts[1:]:
        joined = _join(merged[-1], part)
        if joined:
            merged[-1] = joined
        else:
            merged.append(part)
    return merged[0] if len(merged) == 1 else CompoundLocation(merged)


def to_product(
    location: SimpleLocation | CompoundLocation,
    recipe: SimpleLocation | CompoundLocation,
) -> list[SimpleLocation]:
    """Return every place in a product which came from a location in a source.

    Arguments:
     - location - a location in one of the sources, named by its ref. It must be
       the same as the ref in the recipe, or None in both.
     - recipe - as for to_source.

    The places are in the order of the location. There can be several, as the
    location may be split, or used more than once. Letters which are not in the
    product are left out, so the list may be empty.

    >>> from Bio.Recoding import to_product
    >>> from Bio.SeqFeature import CompoundLocation, SimpleLocation
    >>> recipe = CompoundLocation(
    ...     [SimpleLocation(3, 6, 1, ref="A"), SimpleLocation(1, 5, -1, ref="B")]
    ... )
    >>> [str(place) for place in to_product(SimpleLocation(0, 4, 1, ref="B"), recipe)]
    ['[4:7](-)']
    >>> to_product(SimpleLocation(0, 3, 1, ref="A"), recipe)
    []
    """
    # Each place, and how far along the location it starts
    found: list[tuple[int, SimpleLocation]] = []
    done = 0
    for part in location.parts:
        start, end = int(part.start), int(part.end)
        hits = []
        offset = 0
        for piece in recipe.parts:
            first, last = max(start, int(piece.start)), min(end, int(piece.end))
            if piece.ref == part.ref and first < last:
                strand = piece.strand or 1
                skip = first - int(piece.start)
                if strand == -1:
                    skip = int(piece.end) - last
                place = SimpleLocation(
                    offset + skip,
                    offset + skip + last - first,
                    strand * (part.strand or 1),
                )
                along = end - last if part.strand == -1 else first - start
                hits.append((done + along, place))
            offset += len(piece)
        # In the order of the location, then of the product
        found += sorted(hits, key=lambda hit: (hit[0], hit[1].start))
        done += len(part)
    merged: list[SimpleLocation] = []
    # Which place to carry on, by how far along the location it ends, and where in
    # the product. Two copies can be side by side, so the product is not enough.
    ends: dict[tuple[int, int, int | None], int] = {}
    for along, place in found:
        reverse = place.strand == -1
        edge = place.end if reverse else place.start
        last = ends.pop((along, edge, place.strand), -1)
        joined = _join(merged[last], place) if last >= 0 else None
        if joined:
            merged[last] = joined
        else:
            last = len(merged)
            merged.append(place)
        edge = place.start if reverse else place.end
        ends[along + len(place), edge, place.strand] = last
    return merged


def _join(last: SimpleLocation, part: SimpleLocation) -> SimpleLocation | None:
    """Return two locations as one if the second carries straight on (PRIVATE)."""
    if (last.strand, last.ref, last.ref_db) == (part.strand, part.ref, part.ref_db):
        first, second = (part, last) if part.strand == -1 else (last, part)
        if first.end == second.start:
            return SimpleLocation(
                first.start, second.end, part.strand, part.ref, part.ref_db
            )
    return None


def _load_scores(
    protein: str, substitution_matrix: "str | Array"
) -> "Callable[[str], np.ndarray]":
    """Return a function to score a residue against all of a protein (PRIVATE)."""
    import numpy as np

    from Bio.Align import substitution_matrices

    if isinstance(substitution_matrix, str):
        matrix = substitution_matrices.load(substitution_matrix)
    else:
        matrix = substitution_matrix
    known = list(matrix.alphabet)

    def find(letter: str) -> int:
        for name in (letter, "X"):
            if name in known:
                return known.index(name)
        raise ValueError(f"Residue {letter!r} is not in the substitution matrix")

    columns = [find(letter) for letter in protein]
    table = np.asarray(matrix)
    # As needed, since a residue in no complete reading may not be in the matrix
    return cache(lambda residue: table[find(residue.upper())][columns])


def _check_residue(residue: str) -> None:
    """Raise a ValueError if this is not one letter or "*" (PRIVATE)."""
    if len(residue) != 1 or residue not in ascii_letters + "*":
        raise ValueError(f"Residue {residue!r} is not one letter, or '*' for a stop")
