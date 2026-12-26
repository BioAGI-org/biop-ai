# Copyright 2021-2022 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Shared helpers for Bio.Align format tests (MAF, PSL, BED and big* variants)."""

from tempfile import NamedTemporaryFile
from tempfile import TemporaryFile

import support

try:
    import numpy as np
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install numpy to run the alignment format tests."
    ) from None

from Bio import Align
from Bio import SeqIO
from Bio.Seq import Seq


def load_blat_dna_rna():
    """Load hg38 chr3 partial DNA segments and RNA sequences for Blat tests."""
    dna = {}
    with SeqIO.parse(support.DATA / "Blat" / "dna.fa", "fasta") as records:
        for record in records:
            name, start_end = record.id.split(":")
            if name != "chr3":
                raise ValueError(f"Expected chr3, got {name}")
            start, end = (int(x) for x in start_end.split("-"))
            sequence = str(record.seq)
            if len(sequence) != end - start:
                raise ValueError(
                    f"Length mismatch for {record.id}: {len(sequence)} != {end - start}"
                )
            dna[start] = sequence
    with SeqIO.parse(support.DATA / "Blat" / "rna.fa", "fasta") as records:
        rna = {record.id: record.seq for record in records}
    return dna, rna


def read_blat_dna(name, record):
    """Build a partially defined Seq for ``record`` from ``Blat/{name}.fa``."""
    data = {}
    with SeqIO.parse(support.DATA / "Blat" / f"{name}.fa", "fasta") as records:
        for seq_record in records:
            chrom, start_end = seq_record.id.split(":")
            if chrom != record.id:
                continue
            start, end = (int(x) for x in start_end.split("-"))
            sequence = str(seq_record.seq)
            if len(sequence) != end - start:
                raise ValueError(
                    f"Length mismatch for {seq_record.id}: {len(sequence)} != {end - start}"
                )
            data[start] = sequence
    return Seq(data, length=len(record.seq))


def assert_parse_lifecycle(
    test_case,
    path,
    fmt,
    check,
    *,
    check_tempfile=False,
    check_slice=False,
):
    """Verify context manager, re-iteration, closing, and optional stream/slice parsing."""
    with Align.parse(path, fmt) as alignments:
        check(alignments)
        alignments = iter(alignments)
        check(alignments)
        if check_slice:
            sliced = alignments[:]
    if check_slice:
        check(sliced)
    with Align.parse(path, fmt) as alignments:
        check(alignments)
    with test_case.assertRaises(AttributeError):
        alignments._stream
    with Align.parse(path, fmt) as alignments:
        pass
    with test_case.assertRaises(AttributeError):
        alignments._stream
    if check_tempfile:
        with open(path) as stream:
            data = stream.read()
        with NamedTemporaryFile("w+t") as stream:
            stream.write(data)
            stream.seek(0)
            alignments = Align.parse(stream, fmt)
            check(alignments)


def check_binary_roundtrip(path, fmt, check, **options):
    """Write a fresh copy of a binary fixture and check the reopened stream."""
    with TemporaryFile() as output:
        with Align.parse(path, fmt) as alignments:
            Align.write(alignments, output, fmt, **options)
        output.seek(0)
        with Align.parse(output, fmt) as reopened:
            return check(reopened)


def assert_counts_summary(test_case, alignment, aligned, identities, mismatches, gaps):
    """Check key AlignmentCounts summary attributes."""
    counts = alignment.counts()
    test_case.assertEqual(counts.aligned, aligned)
    test_case.assertEqual(counts.identities, identities)
    test_case.assertEqual(counts.mismatches, mismatches)
    test_case.assertEqual(counts.gaps, gaps)


def _alignment_sort_key(alignment):
    """Deterministic sort key for comparing text and coordinate-sorted big* alignments."""
    return (
        alignment.target.id,
        int(alignment.coordinates[0, 0]),
        int(alignment.coordinates[0, -1]),
        alignment.query.id,
        tuple(alignment.coordinates.ravel().tolist()),
    )


def sorted_alignment_pairs(actual, expected):
    """Pair coordinate-sorted binary records with text records in another order."""
    return zip(
        sorted(actual, key=_alignment_sort_key),
        sorted(expected, key=_alignment_sort_key),
        strict=True,
    )


def _empty_annotations_signature(alignment):
    if "empty" not in alignment.annotations:
        return None
    return [
        (rec.id, len(rec.seq), rec.annotations, rest)
        for rec, *rest in alignment.annotations["empty"]
    ]


def assert_maf_alignment_equal(test_case, aln1, aln2, msg=None):
    """Assert two MAF/bigMaf Alignment objects match in all fields."""
    test_case.assertAlmostEqual(aln1.score, aln2.score, msg=msg)
    test_case.assertEqual(len(aln1.sequences), len(aln2.sequences), msg=msg)
    test_case.assertEqual(
        [s.id for s in aln1.sequences], [s.id for s in aln2.sequences], msg=msg
    )
    test_case.assertEqual(
        [len(s) for s in aln1.sequences], [len(s) for s in aln2.sequences], msg=msg
    )
    test_case.assertEqual(
        [aln1[i] for i in range(len(aln1))],
        [aln2[i] for i in range(len(aln2))],
        msg=msg,
    )
    test_case.assertEqual(
        [s.annotations for s in aln1.sequences],
        [s.annotations for s in aln2.sequences],
        msg=msg,
    )
    test_case.assertEqual(
        _empty_annotations_signature(aln1),
        _empty_annotations_signature(aln2),
        msg=msg,
    )
    test_case.assertTrue(np.array_equal(aln1.coordinates, aln2.coordinates), msg=msg)
    test_case.assertEqual(format(aln1, "maf"), format(aln2, "maf"), msg=msg)


def assert_psl_alignment_equal(
    test_case,
    aln1,
    aln2,
    *,
    check_bed_fields=False,
    check_features=False,
    msg=None,
):
    """Assert two PSL/bigPsl Alignment objects match."""
    test_case.assertEqual(aln1.target.id, aln2.target.id, msg=msg)
    test_case.assertEqual(aln1.query.id, aln2.query.id, msg=msg)
    test_case.assertEqual(len(aln1.target), len(aln2.target), msg=msg)
    test_case.assertEqual(len(aln1.query), len(aln2.query), msg=msg)
    test_case.assertEqual(aln1.matches, aln2.matches, msg=msg)
    test_case.assertEqual(aln1.misMatches, aln2.misMatches, msg=msg)
    test_case.assertEqual(aln1.repMatches, aln2.repMatches, msg=msg)
    test_case.assertEqual(aln1.nCount, aln2.nCount, msg=msg)
    test_case.assertTrue(np.array_equal(aln1.coordinates, aln2.coordinates), msg=msg)
    if check_bed_fields:
        test_case.assertEqual(aln1.score, aln2.score, msg=msg)
        test_case.assertEqual(aln1.thickStart, aln2.thickStart, msg=msg)
        test_case.assertEqual(aln1.thickEnd, aln2.thickEnd, msg=msg)
        test_case.assertEqual(aln1.itemRgb, aln2.itemRgb, msg=msg)
    if check_features:
        test_case.assertEqual(aln1.query.features, aln2.query.features, msg=msg)


def assert_bed_alignment_equal(test_case, aln1, aln2, *, bedN=12, msg=None):
    """Assert two BED/bigBed Alignment objects match for the given bedN."""
    test_case.assertEqual(aln1.target.id, aln2.target.id, msg=msg)
    test_case.assertTrue(np.array_equal(aln1.coordinates, aln2.coordinates), msg=msg)
    if bedN >= 4:
        test_case.assertEqual(aln1.query.id, aln2.query.id, msg=msg)
    if bedN >= 5:
        test_case.assertEqual(aln1.score, aln2.score, msg=msg)
    if bedN >= 7:
        test_case.assertEqual(aln1.thickStart, aln2.thickStart, msg=msg)
    if bedN >= 8:
        test_case.assertEqual(aln1.thickEnd, aln2.thickEnd, msg=msg)
    if bedN >= 9:
        test_case.assertEqual(aln1.itemRgb, aln2.itemRgb, msg=msg)
    test_case.assertEqual(
        getattr(aln1, "annotations", None),
        getattr(aln2, "annotations", None),
        msg=msg,
    )


class BigBedSearchTestsMixin:
    """Shared search tests for bigbedtest.{bb,psl.bb}."""

    search_path = None
    search_fmt = None

    def test_search_chromosome(self):
        with Align.parse(self.search_path, self.search_fmt) as alignments:
            selected = alignments.search("chr2")
            names = [alignment.query.id for alignment in selected]
        self.assertEqual(names, ["name4", "name5", "name6", "name7"])

    def test_search_region(self):
        cases = [
            (("chr2", 105, 1000), ["name5", "name6", "name7"]),
            (("chr2", 110, 1000), ["name6", "name7"]),
            (("chr2", 40, 50), ["name4"]),
            (("chr2", 50, 50), ["name4"]),
            (("chr2", 50, 200), ["name4", "name5"]),
            (("chr2", 200, 220), ["name6", "name7"]),
            (("chr2", 220, 220), ["name7"]),
        ]
        with Align.parse(self.search_path, self.search_fmt) as alignments:
            for args, expected in cases:
                with self.subTest(args=args):
                    names = [a.query.id for a in alignments.search(*args)]
                    self.assertEqual(names, expected)

    def test_search_position(self):
        with Align.parse(self.search_path, self.search_fmt) as alignments:
            names = [a.query.id for a in alignments.search("chr1", 250)]
        self.assertEqual(names, ["name3"])

    def test_three_iterators(self):
        """Create three iterators and use them concurrently."""
        with Align.parse(self.search_path, self.search_fmt) as alignments1:
            alignments2 = alignments1.search("chr2")
            alignments3 = alignments1.search("chr2", 110, 1000)
            self.assertEqual(next(alignments1).query.id, "name1")
            self.assertEqual(next(alignments1).query.id, "name2")
            self.assertEqual(next(alignments2).query.id, "name4")
            self.assertEqual(next(alignments2).query.id, "name5")
            self.assertEqual(next(alignments2).query.id, "name6")
            self.assertEqual(next(alignments3).query.id, "name6")
            self.assertEqual(next(alignments3).query.id, "name7")
            self.assertEqual(next(alignments1).query.id, "name3")
            self.assertEqual(next(alignments1).query.id, "name4")
            self.assertEqual(next(alignments1).query.id, "name5")
            self.assertEqual(next(alignments2).query.id, "name7")
            self.assertRaises(StopIteration, next, alignments2)
            self.assertEqual(next(alignments1).query.id, "name6")
            self.assertEqual(next(alignments1).query.id, "name7")
            self.assertRaises(StopIteration, next, alignments3)
            self.assertEqual(next(alignments1).query.id, "name8")
            self.assertRaises(StopIteration, next, alignments1)
