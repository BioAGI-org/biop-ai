# Copyright 2001 by Brad Chapman.  All rights reserved.
# Revisions copyright 2011-2013 by Peter Cock. All rights reserved.
# Copyright 2015-2017 by Kai Blin.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests Bio.SeqFeature."""

import os
import re
import subprocess
import sys
import unittest
import warnings
from copy import deepcopy
from io import StringIO

import support

import Bio
from Bio import BiopythonParserWarning
from Bio import BiopythonWarning
from Bio import SeqFeature as SeqFeatureModule
from Bio import Seq
from Bio import SeqIO
from Bio import SeqRecord
from Bio.Data.CodonTable import TranslationError
from Bio.SeqFeature import AfterPosition
from Bio.SeqFeature import BeforePosition
from Bio.SeqFeature import BetweenPosition
from Bio.SeqFeature import CompoundLocation
from Bio.SeqFeature import ExactPosition
from Bio.SeqFeature import Location
from Bio.SeqFeature import LocationParserError
from Bio.SeqFeature import OneOfPosition
from Bio.SeqFeature import Position
from Bio.SeqFeature import SeqFeature
from Bio.SeqFeature import SimpleLocation
from Bio.SeqFeature import UnknownPosition
from Bio.SeqFeature import WithinPosition


class TestReference(unittest.TestCase):
    """Tests for the SeqFeature.Reference class."""

    def test_eq_identical(self):
        """Test two identical references eq() to True."""
        testfile = support.DATA / "GenBank" / "origin_line.gb"
        rec1 = SeqIO.read(testfile, "genbank")
        rec2 = SeqIO.read(testfile, "genbank")

        self.assertEqual(
            rec1.annotations["references"][0], rec1.annotations["references"][0]
        )
        self.assertEqual(
            rec1.annotations["references"][0], rec2.annotations["references"][0]
        )
        self.assertNotEqual(
            rec1.annotations["references"][0], rec1.annotations["references"][1]
        )
        self.assertNotEqual(
            rec1.annotations["references"][0], rec2.annotations["references"][1]
        )
        self.assertEqual(
            rec1.annotations["references"][1], rec1.annotations["references"][1]
        )
        self.assertEqual(
            rec1.annotations["references"][1], rec2.annotations["references"][1]
        )


class TestSimpleLocation(unittest.TestCase):
    """Tests for the SeqFeature.SimpleLocation class."""

    def test_bool(self):
        self.assertTrue(SimpleLocation(5, 5))
        self.assertTrue(SimpleLocation(5, 10))

    def test_offsets(self):
        """Test adding and subtracting integer offsets."""
        loc1 = SimpleLocation(23, 42, -1)
        loc2 = SimpleLocation(123, 142, -1)
        self.assertEqual(loc1 + 100, loc2)
        self.assertEqual(loc1, loc2 + (-100))
        self.assertEqual(loc1, loc2 - 100)
        self.assertEqual(loc1 + 50, loc2 - 50)
        with self.assertRaises(TypeError):
            loc1 + "Hello"
        with self.assertRaises(TypeError):
            loc1 - "Hello"

    def test_eq_identical(self):
        """Test two identical locations are equal."""
        loc1 = SimpleLocation(23, 42, 1)
        loc2 = SimpleLocation(23, 42, 1)
        self.assertEqual(loc1, loc2)

        loc1 = SimpleLocation(23, 42, -1)
        loc2 = SimpleLocation(23, 42, -1)
        self.assertEqual(loc1, loc2)

        loc1 = SimpleLocation(BeforePosition(23), AfterPosition(42), 1)
        loc2 = SimpleLocation(23, 42, 1)
        self.assertEqual(loc1, loc2)

        loc1 = SimpleLocation(23, 42, 1, "foo", "bar")
        loc2 = SimpleLocation(23, 42, 1, "foo", "bar")
        self.assertEqual(loc1, loc2)

    def test_eq_not_identical(self):
        """Test two different locations are not equal."""
        loc1 = SimpleLocation(22, 42, 1)
        loc2 = SimpleLocation(23, 42, 1)
        self.assertNotEqual(loc1, loc2)

        loc1 = SimpleLocation(23, 42, 1)
        loc2 = SimpleLocation(23, 43, 1)
        self.assertNotEqual(loc1, loc2)

        loc1 = SimpleLocation(23, 42, 1)
        loc2 = SimpleLocation(23, 42, -1)
        self.assertNotEqual(loc1, loc2)

        loc1 = SimpleLocation(23, 42, 1)
        loc2 = (23, 42, 1)
        self.assertNotEqual(loc1, loc2)

        loc1 = SimpleLocation(23, 42, 1, "foo")
        loc2 = SimpleLocation(23, 42, 1, "bar")
        self.assertNotEqual(loc1, loc2)

        loc1 = SimpleLocation(23, 42, 1, "foo", "bar")
        loc2 = SimpleLocation(23, 42, 1, "foo", "baz")
        self.assertNotEqual(loc1, loc2)

    def test_hash_consistent_with_eq(self):
        """Test equal locations hash equally, and can be used in a set."""
        loc1 = SimpleLocation(23, 42, 1)
        loc2 = SimpleLocation(23, 42, 1)
        self.assertEqual(loc1, loc2)
        self.assertEqual(hash(loc1), hash(loc2))

        loc1 = SimpleLocation(23, 42, 1, "foo", "bar")
        loc2 = SimpleLocation(23, 42, 1, "foo", "bar")
        self.assertEqual(loc1, loc2)
        self.assertEqual(hash(loc1), hash(loc2))

        loc1 = SimpleLocation(23, 42, 1, "foo")
        loc2 = SimpleLocation(23, 42, 1, "bar")
        self.assertNotEqual(loc1, loc2)
        self.assertNotEqual(hash(loc1), hash(loc2))

        loc1 = SimpleLocation(23, 42, 1, "foo", "bar")
        loc2 = SimpleLocation(23, 42, 1, "foo", "baz")
        self.assertNotEqual(loc1, loc2)
        self.assertNotEqual(hash(loc1), hash(loc2))

    def test_hash_in_set(self):
        """Test that equal locations collapse into one entry in a set."""
        loc_a = SimpleLocation(23, 42, 1, "foo", "bar")
        loc_b = SimpleLocation(23, 42, 1, "foo", "bar")  # equal to loc_a
        loc_c = SimpleLocation(23, 43, 1, "foo", "bar")  # different end

        locations1 = {loc_a, loc_b, loc_c}
        locations2 = {loc_c, loc_a, loc_b}
        self.assertEqual(locations1, locations2)
        self.assertEqual(hash(frozenset(locations1)), hash(frozenset(locations2)))
        self.assertEqual(len(locations1), 2)
        self.assertIn(loc_a, locations1)
        self.assertIn(loc_c, locations1)

    def test_hash_consistent_with_eq_fuzzy_positions(self):
        """Test fuzzy positions hash consistently with the equality they satisfy."""
        # BeforePosition(23) compares equal to plain int 23, so a location
        # built from it should be equal, and hash equal, to one built from 23.
        loc1 = SimpleLocation(BeforePosition(23), 42, 1)
        loc2 = SimpleLocation(23, 42, 1)
        self.assertEqual(loc1, loc2)
        self.assertEqual(hash(loc1), hash(loc2))

        # WithinPosition compares equal based on its integer value alone,
        # regardless of its left/right fuzziness bounds.
        loc1 = SimpleLocation(WithinPosition(10, left=10, right=13), 42, 1)
        loc2 = SimpleLocation(WithinPosition(10, left=8, right=10), 42, 1)
        self.assertEqual(loc1, loc2)
        self.assertEqual(hash(loc1), hash(loc2))

    def test_hash_unknown_position(self):
        """Test UnknownPosition hashes as None, even though instances are not equal."""
        loc1 = SimpleLocation(UnknownPosition(), 42, 1)
        loc2 = SimpleLocation(UnknownPosition(), 42, 1)
        # UnknownPosition does not define __eq__, so distinct instances
        # compare by identity and are not equal to each other...
        self.assertNotEqual(loc1, loc2)
        # ...but UnknownPosition.__hash__ always returns hash(None), so
        # locations built from different UnknownPosition instances still
        # hash equal. This is a legitimate hash collision (equal objects
        # must hash equal, but the converse isn't required), so it should
        # not cause them to collapse in a set.
        self.assertEqual(hash(loc1), hash(loc2))
        self.assertEqual(len({loc1, loc2}), 2)

    def test_start_before_end(self):
        expected = "must be greater than or equal to start location"
        with self.assertRaises(ValueError) as err:
            SimpleLocation(42, 23, 1)
        self.assertIn(expected, str(err.exception))

        with self.assertRaises(ValueError) as err:
            SimpleLocation(42, 0, 1)
        self.assertIn(expected, str(err.exception))

        with self.assertRaises(ValueError) as err:
            SimpleLocation(BeforePosition(42), AfterPosition(23), -1)
        self.assertIn(expected, str(err.exception))

        with self.assertRaises(ValueError) as err:
            SimpleLocation(42, AfterPosition(0), 1)
        self.assertIn(expected, str(err.exception))

        # Features with UnknownPositions should pass check
        SimpleLocation(42, UnknownPosition())
        SimpleLocation(UnknownPosition(), 42)

        # Same start and end should pass check
        SimpleLocation(42, 42)


class TestCompoundLocation(unittest.TestCase):
    """Tests for the SeqFeature.CompoundLocation class."""

    def test_bool(self):
        location = CompoundLocation([SimpleLocation(5, 5), SimpleLocation(10, 10)])
        self.assertEqual(len(location), 0)
        self.assertTrue(location)
        location = CompoundLocation([SimpleLocation(5, 10), SimpleLocation(15, 20)])
        self.assertTrue(location)

    def test_eq_identical(self):
        """Test two identical locations are equal."""
        loc1 = SimpleLocation(12, 17, 1) + SimpleLocation(23, 42, 1)
        loc2 = SimpleLocation(12, 17, 1) + SimpleLocation(23, 42, 1)
        self.assertEqual(loc1, loc2)

        loc1 = SimpleLocation(12, 17, 1) + SimpleLocation(23, 42, 1)
        loc2 = CompoundLocation([SimpleLocation(12, 17, 1), SimpleLocation(23, 42, 1)])
        self.assertEqual(loc1, loc2)

    def test_eq_not_identical(self):
        """Test two different locations are not equal."""
        loc1 = SimpleLocation(12, 17, 1) + SimpleLocation(23, 42, 1)
        loc2 = (
            SimpleLocation(12, 17, 1)
            + SimpleLocation(23, 42, 1)
            + SimpleLocation(50, 60, 1)
        )
        self.assertNotEqual(loc1, loc2)

        loc1 = SimpleLocation(12, 17, 1) + SimpleLocation(23, 42, 1)
        loc2 = SimpleLocation(12, 17, -1) + SimpleLocation(23, 42, -1)
        self.assertNotEqual(loc1, loc2)

        loc1 = CompoundLocation([SimpleLocation(12, 17, 1), SimpleLocation(23, 42, 1)])
        loc2 = CompoundLocation(
            [SimpleLocation(12, 17, 1), SimpleLocation(23, 42, 1)], "order"
        )
        self.assertNotEqual(loc1, loc2)

        loc1 = SimpleLocation(12, 17, 1) + SimpleLocation(23, 42, 1)
        loc2 = 5
        self.assertNotEqual(loc1, loc2)

    def test_hash_consistent_with_eq(self):
        """Test equal locations hash equally, and can be used in a set."""
        loc1 = SimpleLocation(12, 17, 1) + SimpleLocation(23, 42, 1)
        loc2 = SimpleLocation(12, 17, 1) + SimpleLocation(23, 42, 1)
        self.assertEqual(loc1, loc2)
        self.assertEqual(hash(loc1), hash(loc2))

        loc1 = SimpleLocation(12, 17, 1) + SimpleLocation(23, 42, 1)
        loc2 = CompoundLocation([SimpleLocation(12, 17, 1), SimpleLocation(23, 42, 1)])
        self.assertEqual(loc1, loc2)
        self.assertEqual(hash(loc1), hash(loc2))

        loc1 = CompoundLocation([SimpleLocation(12, 17, 1), SimpleLocation(23, 42, 1)])
        loc2 = CompoundLocation(
            [SimpleLocation(12, 17, 1), SimpleLocation(23, 42, 1)], "order"
        )
        self.assertNotEqual(loc1, loc2)
        self.assertNotEqual(hash(loc1), hash(loc2))

        loc1 = SimpleLocation(12, 17, 1) + SimpleLocation(23, 42, 1)
        loc2 = SimpleLocation(12, 17, -1) + SimpleLocation(23, 42, -1)
        self.assertNotEqual(loc1, loc2)
        self.assertNotEqual(hash(loc1), hash(loc2))

    def test_hash_in_set(self):
        """Test that equal locations collapse into one entry in a set."""
        loc_a = SimpleLocation(12, 17, 1) + SimpleLocation(23, 42, 1)
        loc_b = SimpleLocation(12, 17, 1) + SimpleLocation(23, 42, 1)  # equal to loc_a
        loc_c = (
            SimpleLocation(12, 17, 1)
            + SimpleLocation(23, 42, 1)
            + SimpleLocation(50, 60, 1)
        )

        locations1 = {loc_a, loc_b, loc_c}
        locations2 = {loc_c, loc_a, loc_b}
        self.assertEqual(locations1, locations2)
        self.assertEqual(hash(frozenset(locations1)), hash(frozenset(locations2)))
        self.assertEqual(len(locations1), 2)
        self.assertIn(loc_a, locations1)
        self.assertIn(loc_c, locations1)

    def test_hash_consistent_with_eq_fuzzy_positions(self):
        """Test fuzzy positions hash consistently with the equality they satisfy."""
        # BeforePosition(23) compares equal to plain int 23, so a compound
        # location built from it should be equal, and hash equal, to one
        # built from 23.
        loc1 = SimpleLocation(BeforePosition(23), 42, 1) + SimpleLocation(50, 60, 1)
        loc2 = SimpleLocation(23, 42, 1) + SimpleLocation(50, 60, 1)
        self.assertEqual(loc1, loc2)
        self.assertEqual(hash(loc1), hash(loc2))

        # WithinPosition compares equal based on its integer value alone,
        # regardless of its left/right fuzziness bounds.
        loc1 = SimpleLocation(
            WithinPosition(10, left=10, right=13), 42, 1
        ) + SimpleLocation(50, 60, 1)
        loc2 = SimpleLocation(
            WithinPosition(10, left=8, right=10), 42, 1
        ) + SimpleLocation(50, 60, 1)
        self.assertEqual(loc1, loc2)
        self.assertEqual(hash(loc1), hash(loc2))

    def test_hash_unknown_position(self):
        """Test UnknownPosition hashes as None, even though instances are not equal."""
        loc1 = SimpleLocation(UnknownPosition(), 42, 1) + SimpleLocation(50, 60, 1)
        loc2 = SimpleLocation(UnknownPosition(), 42, 1) + SimpleLocation(50, 60, 1)
        # UnknownPosition does not define __eq__, so distinct instances
        # compare by identity, which makes the underlying SimpleLocation
        # parts (and therefore these CompoundLocation objects) not equal...
        self.assertNotEqual(loc1, loc2)
        # ...but UnknownPosition.__hash__ always returns hash(None), so
        # compound locations built from different UnknownPosition instances
        # still hash equal. This is a legitimate hash collision (equal
        # objects must hash equal, but the converse isn't required), so it
        # should not cause them to collapse in a set.
        self.assertEqual(hash(loc1), hash(loc2))
        self.assertEqual(len({loc1, loc2}), 2)


class TestSeqFeature(unittest.TestCase):
    """Tests for the SeqFeature.SeqFeature class."""

    def test_eq_identical(self):
        f1 = SeqFeature(
            type="CDS",
            location=SimpleLocation(0, 182, 1),
            qualifiers={
                "product": ["interferon beta, fibroblast"],
            },
        )
        f2 = deepcopy(f1)
        self.assertEqual(f1, f2)

    def test_translation_checks_cds(self):
        """Test that a CDS feature is subject to respective checks."""
        seq = Seq.Seq("GGTTACACTTACCGATAATGTCTCTGATGA")
        f = SeqFeature(SimpleLocation(0, 30), type="CDS")
        f.qualifiers["transl_table"] = [11]
        with self.assertRaises(TranslationError):
            f.translate(seq)

    def _cds(self, location, *exceptions, **qualifiers):
        """Return a CDS feature with the given transl_except qualifiers."""
        qualifiers = {key: [value] for key, value in qualifiers.items()}
        qualifiers["transl_except"] = list(exceptions)
        return SeqFeature(location, type="CDS", qualifiers=qualifiers)

    def test_transl_except_real_selenoprotein(self):
        """The translation matches the one in the GenBank record."""
        path = support.DATA / "GenBank" / "selenoprotein.gb"
        record = SeqIO.read(path, "genbank")
        (cds,) = (f for f in record.features if f.type == "CDS")
        self.assertIn("transl_except", cds.qualifiers)
        expected = cds.qualifiers["translation"][0]
        self.assertIn("U", expected)
        self.assertEqual(cds.translate(record.seq), expected)
        self.assertEqual(cds.translate(record).seq, expected)
        with self.assertRaisesRegex(TranslationError, "Extra in frame stop codon"):
            cds.translate(record.seq, apply_exceptions=False)

    def test_transl_except_residues(self):
        """Only the codon named changes, whatever the residue."""
        seq = Seq.Seq("ATGTGAAAATGA")
        for name, letter in (
            ("Sec", "U"),
            ("Pyl", "O"),
            ("Trp", "W"),
            ("OTHER", "X"),
            ("sec", "U"),
            (" Sec ", "U"),
        ):
            with self.subTest(name=name):
                f = self._cds(SimpleLocation(0, 12, 1), f"(pos:4..6,aa:{name})")
                self.assertEqual(f.translate(seq), f"M{letter}K")
                self.assertEqual(f.translate(seq, cds=False), f"M{letter}K*")
                self.assertEqual(
                    f.translate(seq, cds=False, to_stop=True), f"M{letter}K"
                )

    def test_transl_except_sense_and_start_codons(self):
        """A codon which is not a stop codon can have an exception too."""
        seq = Seq.Seq("ACGCTGAAATAA")
        f = self._cds(
            SimpleLocation(0, 12, 1), "(pos:1..3,aa:Met)", "(pos:4..6,aa:Ser)"
        )
        self.assertEqual(f.translate(seq), "MSK")
        self.assertEqual(f.translate(seq, cds=False), "MSK*")

    def test_transl_except_reverse_strand_and_exons(self):
        """Positions are those of the parent, even across a splice junction."""
        mrna = Seq.Seq("ATGTGAAAATGA")
        gene = mrna[:4] + "GTCCAG" + mrna[4:]
        joined = CompoundLocation([SimpleLocation(0, 4, 1), SimpleLocation(10, 18, 1)])
        f = self._cds(joined, "(pos:join(4,11..12),aa:Sec)")
        self.assertEqual(f.translate(gene), "MUK")
        reverse = CompoundLocation(
            [SimpleLocation(14, 18, -1), SimpleLocation(0, 8, -1)]
        )
        f = self._cds(reverse, "(pos:complement(join(7..8,15)),aa:Sec)")
        self.assertEqual(f.translate(gene.reverse_complement()), "MUK")

    def test_transl_except_partial_stop_codon(self):
        """A stop codon can be completed by the poly(A) tail."""
        for tail, position in (("T", "7"), ("TA", "7..8")):
            with self.subTest(tail=tail):
                seq = Seq.Seq("ATGAAA" + tail)
                f = self._cds(
                    SimpleLocation(0, len(seq), 1),
                    f"(pos:{position},aa:TERM)",
                    transl_table="2",
                )
                self.assertEqual(f.translate(seq), "MK")
                self.assertEqual(f.translate(seq, cds=False), "MK*")
                self.assertEqual(f.translate(seq, cds=False, stop_symbol="@"), "MK@")
                record = SeqRecord.SeqRecord(
                    seq, letter_annotations={"q": [1] * len(seq)}
                )
                self.assertEqual(f.translate(record).seq, "MK")
                self.assertEqual(len(record), len(seq))  # not changed

    def test_transl_except_frameshift(self):
        """A base read twice, by a -1 frameshift, does not confuse the frame."""
        seq = Seq.Seq("ATGAAATGAAATAA")
        location = CompoundLocation([SimpleLocation(0, 6, 1), SimpleLocation(5, 14, 1)])
        self.assertEqual(location.extract(seq), "ATGAAAATGAAATAA")
        f = self._cds(location, "(pos:6..8,aa:Sec)")
        self.assertEqual(f.translate(seq), "MKUK")

    def test_transl_except_codon_start(self):
        seq = Seq.Seq("CATGTGAAAA")
        f = self._cds(SimpleLocation(0, 10, 1), "(pos:5..7,aa:Sec)", codon_start="2")
        self.assertEqual(f.translate(seq, cds=False), "MUK")

    def test_transl_except_at_final_codon(self):
        """If the last codon is an amino acid the CDS is not complete."""
        f = self._cds(SimpleLocation(0, 9, 1), "(pos:7..9,aa:Sec)")
        seq = Seq.Seq("ATGAAATGA")
        self.assertEqual(f.translate(seq, cds=False), "MKU")
        with self.assertRaisesRegex(TranslationError, "Final codon 'TGA'"):
            f.translate(seq)

    def test_transl_except_with_other_stop_codons(self):
        """A stop codon before it does not move an exception."""
        seq = Seq.Seq("ATGTAATGATAA")
        f = self._cds(SimpleLocation(0, 12, 1), "(pos:7..9,aa:Sec)")
        for stop in ("*", "STOP", ""):
            with self.subTest(stop=stop):
                protein = f.translate(seq, cds=False, stop_symbol=stop)
                self.assertEqual(protein, f"M{stop}U{stop}")

    def test_transl_except_stop_codon_before_the_end(self):
        """This is not a complete CDS, even if the codon can be an amino acid."""
        f = self._cds(SimpleLocation(0, 9, 1), "(pos:4..6,aa:TERM)", transl_table="27")
        with self.assertRaisesRegex(TranslationError, "before the end"):
            f.translate(Seq.Seq("ATGAAATGA"))

    def test_location_with_missing_bracket(self):
        """The last digit must not be taken for the missing bracket."""
        for text in (
            "join(4..60",
            "join(complement(4..60)",
            "order(1..3,5..60",
            "bond(4,60",
            "complement(join(1..3,5..60)",
        ):
            with self.subTest(text=text):
                with self.assertRaises(LocationParserError):
                    Location.fromstring(text)
        with self.assertRaises(LocationParserError):
            SimpleLocation.fromstring("complement(4..60")

    def test_transl_except_past_the_end_of_the_sequence(self):
        """No residue is made up for a codon which is not there."""
        seq = Seq.Seq("ATGTGAAAATGA")
        f = self._cds(SimpleLocation(0, 15, 1), "(pos:13..15,aa:Sec)")
        with self.assertWarnsRegex(BiopythonWarning, "does not match a codon"):
            self.assertEqual(f.translate(seq, cds=False), "M*K*")
        # A whole codon is not a partial stop codon, though the sequence ends in it
        f = self._cds(SimpleLocation(0, 9, 1), "(pos:7..9,aa:TERM)")
        with self.assertWarnsRegex(BiopythonWarning, "does not match a codon"):
            self.assertEqual(f.translate(seq[:6] + "T", cds=False), "M*")

    def test_transl_except_ignored_with_warning(self):
        """Positions off the feature or its frame, and bad values, are ignored."""
        seq = Seq.Seq("ATGTGAAAATGA")
        for value in (
            "(pos:104..106,aa:Sec)",  # not in the feature
            "(pos:5..7,aa:Sec)",  # out of frame
            "(pos:4..5,aa:TERM)",  # partial, but not at the end
            "(pos:4..9,aa:Sec)",  # two codons
            "(pos:X22222:4..6,aa:Sec)",  # in another record
            "(pos:4..6,aa:Foo)",
            "(pos:foo,aa:Sec)",
            "(pos:8..4,aa:Sec)",
            "(pos:complement(4..6,aa:Sec)",
            "(pos:complement(4..6),aa:Sec)",  # on the other strand
            "(pos:join(4,4,5..6),aa:Sec)",
            "Sec",
        ):
            with self.subTest(value=value):
                f = self._cds(SimpleLocation(0, 12, 1), value)
                with self.assertWarnsRegex(BiopythonWarning, "Ignoring transl_except"):
                    self.assertEqual(f.translate(seq, cds=False), "M*K*")

    def test_transl_except_undefined_sequence(self):
        f = self._cds(SimpleLocation(0, 12, 1), "(pos:4..6,aa:Sec)")
        self.assertEqual(len(f.translate(Seq.Seq(None, 12), cds=False)), 4)

    def _assert_qualifiers_isolated(self, derive):
        """Editing a derived record's qualifier list must not reach the parent."""
        record = SeqRecord.SeqRecord(
            Seq.Seq("ACGTACGTAC"),
            features=[
                SeqFeature(
                    SimpleLocation(3, 6, 1), type="gene", qualifiers={"note": ["a"]}
                )
            ],
        )
        derived = derive(record)
        derived.features[0].qualifiers["note"].append("EVIL")
        self.assertEqual(record.features[0].qualifiers["note"], ["a"])

    def test_slice_isolates_qualifier_values(self):
        self._assert_qualifiers_isolated(lambda record: record[2:8])

    def test_reverse_complement_isolates_qualifier_values(self):
        self._assert_qualifiers_isolated(
            lambda record: record.reverse_complement(features=True)
        )

    def test_slice_isolates_nested_qualifier_values(self):
        """UniProt stores ligands as a list of dicts; those must not be shared."""
        record = SeqIO.read(support.DATA / "SwissProt" / "P62330.xml", "uniprot-xml")
        index = next(
            i for i, f in enumerate(record.features) if "ligands" in f.qualifiers
        )
        derived = record[:]
        derived.features[index].qualifiers["ligands"][0]["name"] = "EVIL"
        self.assertEqual(record.features[index].qualifiers["ligands"][0]["name"], "GTP")

    def test_uncopyable_qualifier_value_is_shared(self):
        """A value that cannot be copied is shared; the feature is kept."""
        generator = (x for x in "abc")
        record = SeqRecord.SeqRecord(
            Seq.Seq("ACGTACGTAC"),
            features=[
                SeqFeature(
                    SimpleLocation(3, 6, 1),
                    type="gene",
                    qualifiers={"note": generator},
                )
            ],
        )
        for derived in (record[2:8], record.reverse_complement(features=True)):
            self.assertEqual(len(derived.features), 1)
            self.assertIs(derived.features[0].qualifiers["note"], generator)


class TestHashing(unittest.TestCase):
    """Tests that the value objects defining __eq__ are usable in sets."""

    def test_simple_location(self):
        loc1 = SimpleLocation(23, 42, 1)
        loc2 = SimpleLocation(23, 42, 1)
        self.assertEqual(hash(loc1), hash(loc2))
        self.assertEqual(len({loc1, loc2}), 1)
        self.assertEqual(len({loc1, SimpleLocation(23, 42, -1)}), 2)
        self.assertEqual({loc1: "x"}[loc2], "x")

    def test_simple_location_fuzzy_positions(self):
        """A fuzzy position equals the plain integer, so it must hash alike."""
        loc1 = SimpleLocation(BeforePosition(5), AfterPosition(10))
        loc2 = SimpleLocation(ExactPosition(5), ExactPosition(10))
        self.assertEqual(loc1, loc2)
        self.assertEqual(hash(loc1), hash(loc2))

    def test_compound_location(self):
        loc1 = CompoundLocation([SimpleLocation(0, 5, 1), SimpleLocation(9, 12, 1)])
        loc2 = CompoundLocation([SimpleLocation(0, 5, 1), SimpleLocation(9, 12, 1)])
        self.assertEqual(hash(loc1), hash(loc2))
        self.assertEqual(len({loc1, loc2}), 1)
        reordered = CompoundLocation(list(reversed(loc1.parts)))
        self.assertNotEqual(loc1, reordered)
        self.assertEqual(len({loc1, reordered}), 2)

    def test_seq_feature(self):
        f1 = SeqFeature(SimpleLocation(0, 182, 1), type="CDS", id="a")
        f2 = deepcopy(f1)
        self.assertEqual(hash(f1), hash(f2))
        self.assertEqual(len({f1, f2}), 1)
        self.assertEqual(
            len({f1, SeqFeature(SimpleLocation(0, 182, 1), type="gene")}), 2
        )

    def test_seq_feature_ignores_qualifiers(self):
        """Qualifiers are mutable, so they are excluded from the hash.

        Two features differing only there are unequal, and so must still be
        two distinct members of a set -- they merely collide.
        """
        f1 = SeqFeature(SimpleLocation(0, 10, 1), type="CDS")
        f2 = SeqFeature(SimpleLocation(0, 10, 1), type="CDS", qualifiers={"a": ["b"]})
        self.assertNotEqual(f1, f2)
        self.assertEqual(hash(f1), hash(f2))
        self.assertEqual(len({f1, f2}), 2)

    def test_features_of_a_parsed_record(self):
        """The motivating case: deduplicating features across sources."""
        record = SeqIO.read(support.DATA / "GenBank" / "origin_line.gb", "genbank")
        self.assertEqual(len(set(record.features)), len(set(map(id, record.features))))

    def test_reference(self):
        record = SeqIO.read(support.DATA / "GenBank" / "origin_line.gb", "genbank")
        ref1, ref2 = record.annotations["references"][:2]
        self.assertNotEqual(ref1, ref2)
        self.assertEqual(len({ref1, ref2}), 2)
        self.assertEqual(hash(ref1), hash(deepcopy(ref1)))


class TestLocations(unittest.TestCase):
    def test_fuzzy(self):
        """Test fuzzy representations."""
        # check the positions alone
        exact_pos = ExactPosition(5)
        within_pos_s = WithinPosition(10, left=10, right=13)
        within_pos_e = WithinPosition(13, left=10, right=13)
        between_pos_e = BetweenPosition(24, left=20, right=24)
        before_pos = BeforePosition(15)
        after_pos = AfterPosition(40)
        self.assertEqual(int(within_pos_s), 10)
        self.assertEqual(str(within_pos_s), "(10.13)")
        self.assertEqual(int(within_pos_e), 13)
        self.assertEqual(str(within_pos_e), "(10.13)")
        self.assertEqual(int(between_pos_e), 24)
        self.assertEqual(str(between_pos_e), "(20^24)")
        self.assertEqual(str(before_pos), "<15")
        self.assertEqual(str(after_pos), ">40")
        # put these into Locations
        location1 = SimpleLocation(exact_pos, within_pos_e)
        location2 = SimpleLocation(before_pos, between_pos_e)
        location3 = SimpleLocation(within_pos_s, after_pos)
        self.assertEqual(str(location1), "[5:(10.13)]")
        self.assertEqual(str(location1.start), "5")
        self.assertEqual(str(location1.end), "(10.13)")
        self.assertEqual(str(location2), "[<15:(20^24)]")
        self.assertEqual(str(location2.start), "<15")
        self.assertEqual(str(location2.end), "(20^24)")
        self.assertEqual(str(location3), "[(10.13):>40]")
        self.assertEqual(str(location3.start), "(10.13)")
        self.assertEqual(str(location3.end), ">40")
        # --- test non-fuzzy representations
        self.assertEqual(int(location1.start), 5)
        self.assertEqual(int(location1.end), 13)
        self.assertEqual(int(location2.start), 15)
        self.assertEqual(int(location2.end), 24)
        self.assertEqual(int(location3.start), 10)
        self.assertEqual(int(location3.end), 40)

    def test_double_complement_message(self):
        """The double complement error shows the text it refers to."""
        with self.assertRaises(LocationParserError) as cm:
            Location.fromstring("complement(join(complement(1..5),10..20))")
        self.assertEqual(
            str(cm.exception), "double complement in 'join(complement(1..5),10..20)'?"
        )

    def test_oneof_long_digit_run(self):
        r"""A long run of digits in a bad one-of is rejected in linear time.

        The one-of pattern used the character class [,\d+] where a repeated
        group was meant, so it could split a run of digits in many ways, and
        Python's re tried every one. That took time quadratic in the length
        of the run: a GenBank file with a 32 kB feature location took 3 s.
        It still raised the right error in the end, so the long runs are
        parsed in a child process, and the timeout fails the test on the old
        pattern.
        """
        texts = [
            "one-of({})",  # start position, then no ".."
            "1..one-of({}x)",  # end position
            "join(one-of({}x)..5,10..20)",  # split into parts first
        ]
        # The old pattern took 1.2 to 2.5 seconds on 20,000 digits in each of
        # these and in Position.fromstring, four times as long for each
        # doubling, so 300,000 digits take it 4.5 to 9.5 minutes each. The
        # new pattern takes milliseconds.
        code = """\
import sys
from Bio.SeqFeature import Location
from Bio.SeqFeature import Position
digits = "1" * 300_000
for text in sys.argv[1:]:
    try:
        Location.fromstring(text.format(digits))
    except ValueError as err:
        print(type(err).__name__)
try:
    Position.fromstring("one-of(" + digits + "x")
except ValueError as err:
    print(type(err).__name__)
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.dirname(os.path.dirname(Bio.__file__)), env.get("PYTHONPATH")],
            )
        )
        result = subprocess.run(
            [sys.executable, "-c", code, *texts],
            timeout=60,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(
            result.stdout, "LocationParserError\n" * 3 + "ValueError\n", result.stderr
        )

        # Shorter runs give the usual error messages.
        digits = "1" * 1000
        for text in texts:
            with self.subTest(text=text):
                with self.assertRaises(LocationParserError) as cm:
                    Location.fromstring(text.format(digits))
                self.assertIn("Could not parse feature location", str(cm.exception))
        with self.assertRaisesRegex(ValueError, "invalid literal for int"):
            Position.fromstring(f"one-of({digits}x")
        # A long valid one-of still parses.
        location = Location.fromstring("one-of(" + "7," * 30000 + "9)..20")
        self.assertIsInstance(location.start, OneOfPosition)
        self.assertEqual(len(location.start.position_choices), 30001)
        self.assertEqual(location.start, 6)

    def test_oneof_choices(self):
        """A one-of with one or more choices parses."""
        location = Location.fromstring("one-of(12,15)..20")
        self.assertEqual(
            location.start.position_choices, [ExactPosition(11), ExactPosition(14)]
        )
        location = Location.fromstring("one-of(12)..20")
        self.assertEqual(location.start.position_choices, [ExactPosition(11)])
        with self.assertRaises(LocationParserError):
            Location.fromstring("one-of(3)..20")

    def test_oneof_same_language(self):
        r"""The one-of patterns accept exactly what one\-of\(\d+[,\d+]+\) did.

        That pattern took quadratic time on a long run of digits, and was
        replaced by one taking linear time. A first replacement accepted
        only two or more comma separated numbers, which broke reading back
        "one-of(12)", as SeqIO writes a OneOfPosition with one choice.
        """
        old = re.compile(r"one\-of\(\d+[,\d+]+\)")
        for text in (
            "one-of(12)",
            "one-of(3)",
            "one-of(12,15)",
            "one-of(1,2,3)",
            "one-of(1,+2)",
            "one-of(1+)",
            "one-of(1,,2)",
            "one-of(1,2,)",
            "one-of(+1,2)",
            "one-of(,1,2)",
            "one-of(1, 2)",
            "one-of(1.2)",
            "one-of(-1,2)",
            "one-of()",
            "one-of(1\u0662)",
        ):
            with self.subTest(text=text):
                expected = old.fullmatch(text) is not None
                # Position.fromstring uses this one.
                self.assertEqual(
                    SeqFeatureModule._re_oneof_position.fullmatch(text) is not None,
                    expected,
                )
                # Location.fromstring uses the other.
                match = SeqFeatureModule._re_location_category.match(f"{text}..20")
                self.assertEqual(
                    match is not None and match.lastgroup == "oneof", expected
                )

    def test_oneof_single_choice_round_trip(self):
        """A one-of with one choice survives a GenBank write and read."""
        start = OneOfPosition(11, choices=[ExactPosition(11)])
        end = OneOfPosition(30, choices=[ExactPosition(30)])
        locations = [
            SimpleLocation(start, ExactPosition(20), strand=1),
            SimpleLocation(ExactPosition(0), end, strand=1),
        ]
        record = SeqRecord.SeqRecord(
            Seq.Seq("A" * 40),
            id="test",
            annotations={"molecule_type": "DNA"},
            features=[SeqFeature(loc, type="misc_feature") for loc in locations],
        )
        handle = StringIO()
        SeqIO.write(record, handle, "genbank")
        self.assertIn(" one-of(12)..20\n", handle.getvalue())
        self.assertIn(" 1..one-of(30)\n", handle.getvalue())
        handle.seek(0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", BiopythonParserWarning)
            new = SeqIO.read(handle, "genbank")
        for feature, location in zip(new.features, locations, strict=True):
            self.assertEqual(repr(feature.location), repr(location))

    def test_fromstring_is_static(self):
        """Test whether Location.fromstring is static.
        See `#4984 <https://github.com/biopython/biopython/pull/4984#issuecomment-2758280951>`_.
        """
        is_static = isinstance(Location.__dict__["fromstring"], staticmethod)
        self.assertTrue(is_static)
        # with old implementation
        # behaviour of CompoundLocation.fromstring would change
        # depending on whether we call from instance or class
        f1 = SimpleLocation(10, 40)
        f2 = SimpleLocation(50, 59)
        instance = CompoundLocation([f1, f2])
        spec = "10..40"
        self.assertEqual(Location.fromstring(spec), instance.fromstring(spec))


class TestPositions(unittest.TestCase):
    def test_pickle(self):
        """Test pickle behaviour of position instances."""
        # setup
        import pickle

        within_pos = WithinPosition(10, left=10, right=13)
        between_pos = BetweenPosition(24, left=20, right=24)
        oneof_pos = OneOfPosition(1888, [ExactPosition(1888), ExactPosition(1901)])
        # test __getnewargs__
        self.assertEqual(within_pos.__getnewargs__(), (10, 10, 13))
        self.assertEqual(between_pos.__getnewargs__(), (24, 20, 24))
        self.assertEqual(
            oneof_pos.__getnewargs__(),
            (1888, [ExactPosition(1888), ExactPosition(1901)]),
        )
        # test pickle behaviour
        within_pos2 = pickle.loads(pickle.dumps(within_pos))
        between_pos2 = pickle.loads(pickle.dumps(between_pos))
        oneof_pos2 = pickle.loads(pickle.dumps(oneof_pos))
        self.assertEqual(within_pos, within_pos2)
        self.assertEqual(between_pos, between_pos2)
        self.assertEqual(oneof_pos, oneof_pos2)
        self.assertEqual(within_pos._left, within_pos2._left)
        self.assertEqual(within_pos._right, within_pos2._right)
        self.assertEqual(between_pos._left, between_pos2._left)
        self.assertEqual(between_pos._right, between_pos2._right)
        self.assertEqual(oneof_pos.position_choices, oneof_pos2.position_choices)

    def test_between_position_not_an_end(self):
        """BetweenPosition must be its left or right end."""
        with self.assertRaisesRegex(ValueError, "should match left 20 or right 24"):
            BetweenPosition(22, left=20, right=24)

    def test_location_with_trailing_text(self):
        """Location text that only partly matches is a LocationParserError."""
        for text in ("123..456abc", "5^6xyz", "(3.9)..10z"):
            with self.subTest(text=text):
                with self.assertRaises(LocationParserError) as cm:
                    Location.fromstring(text)
                self.assertIsInstance(cm.exception, ValueError)


class TestExtract(unittest.TestCase):
    def test_reference_in_location_record(self):
        """Test location with reference to another record."""
        parent_record = SeqRecord.SeqRecord(seq=Seq.Seq("actg"))
        another_record = SeqRecord.SeqRecord(seq=Seq.Seq("gtcagctac"))
        location = SimpleLocation(5, 8, ref="ANOTHER.7")
        with self.assertRaisesRegex(
            ValueError,
            r"Feature references another sequence \(ANOTHER\.7\), references mandatory",
        ):
            location.extract(parent_record)
        with self.assertRaisesRegex(
            ValueError,
            r"Feature references another sequence \(ANOTHER\.7\), not found in references",
        ):
            location.extract(parent_record, references={"SOMEOTHER.2": another_record})
        record = location.extract(
            parent_record, references={"ANOTHER.7": another_record}
        )
        self.assertEqual(type(record), SeqRecord.SeqRecord)
        self.assertEqual(record.seq, "cta")

    def test_reference_in_location_sequence(self):
        """Test location with reference to another sequence."""
        parent_sequence = Seq.Seq("actg")
        another_sequence = Seq.Seq("gtcagctac")
        location = SimpleLocation(5, 8, ref="ANOTHER.7")
        sequence = location.extract(
            parent_sequence, references={"ANOTHER.7": another_sequence}
        )
        self.assertEqual(type(sequence), Seq.Seq)
        self.assertEqual(sequence, "cta")

    def test_reference_in_compound_location_record(self):
        """Test compound location with reference to another record."""
        parent_record = SeqRecord.SeqRecord(Seq.Seq("aaccaaccaaccaaccaa"))
        another_record = SeqRecord.SeqRecord(Seq.Seq("ttggttggttggttggtt"))
        location = SimpleLocation(2, 6) + SimpleLocation(5, 8, ref="ANOTHER.7")
        with self.assertRaisesRegex(
            ValueError,
            r"Feature references another sequence \(ANOTHER\.7\), references mandatory",
        ):
            location.extract(parent_record)
        with self.assertRaisesRegex(
            ValueError,
            r"Feature references another sequence \(ANOTHER\.7\), not found in references",
        ):
            location.extract(parent_record, references={"SOMEOTHER.2": another_record})
        record = location.extract(
            parent_record, references={"ANOTHER.7": another_record}
        )
        self.assertEqual(type(record), SeqRecord.SeqRecord)
        self.assertEqual(record.seq, "ccaatgg")

    def test_reference_in_compound_location_sequence(self):
        """Test compound location with reference to another sequence."""
        parent_sequence = Seq.Seq("aaccaaccaaccaaccaa")
        another_sequence = Seq.Seq("ttggttggttggttggtt")
        location = SimpleLocation(2, 6) + SimpleLocation(5, 8, ref="ANOTHER.7")
        sequence = location.extract(
            parent_sequence, references={"ANOTHER.7": another_sequence}
        )
        self.assertEqual(type(sequence), Seq.Seq)
        self.assertEqual(sequence, "ccaatgg")

    def test_origin_spanning_location(self):
        """Test location spanning origin."""
        # Regular origin-spanning sequence
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=BiopythonParserWarning)
            self.assertEqual(
                str(SimpleLocation.fromstring("4..2", 4, True)), "join{[3:4], [0:2]}"
            )
            self.assertEqual(
                str(SimpleLocation.fromstring("complement(4..2)", 4, True)),
                "join{[0:2](-), [3:4](-)}",
            )

            # Origin-spanning location containing the entire sequence
            self.assertEqual(
                str(SimpleLocation.fromstring("3..2", 4, True)), "join{[2:4], [0:2]}"
            )
            self.assertEqual(
                str(SimpleLocation.fromstring("complement(3..2)", 4, True)),
                "join{[0:2](-), [2:4](-)}",
            )

    def test_insertion_as_descending_pair(self):
        """Test an insertion written N+1..N on a sequence that is not circular."""
        # Ensembl writes an insertion between bases 6 and 7 as 7..6, the
        # INSDC 6^7 (upstream issue #4969).
        with warnings.catch_warnings():
            warnings.simplefilter("error", category=BiopythonParserWarning)
            self.assertEqual(
                SimpleLocation.fromstring("7..6", 10), SimpleLocation(6, 6)
            )
            self.assertEqual(
                SimpleLocation.fromstring("complement(7..6)", 10),
                SimpleLocation(6, 6, strand=-1),
            )
        # Any further apart, and it still looks like origin wrapping:
        with self.assertRaises(LocationParserError):
            SimpleLocation.fromstring("8..6", 10)
        # An insertion before the first base would be [0:0], which would be
        # written as 0^1, not valid INSDC, so it stays an error:
        with self.assertRaises(LocationParserError):
            SimpleLocation.fromstring("1..0", 10)

    def check_joined_copy(self, feature, record, location):
        """Extract a feature from a record, checking the copy of it kept."""
        record.features.append(feature)
        sub = feature.extract(record)
        self.assertEqual(sub.seq, feature.extract(record.seq))
        copy = sub.features[0]
        self.assertIsNot(copy, feature)
        self.assertEqual(copy.location, location)
        # Equality ignores fuzziness, so compare the text as well:
        self.assertEqual(str(copy.location), str(location))
        self.assertEqual(len(copy), len(sub))
        self.assertEqual(copy.extract(sub.seq), sub.seq)
        self.assertEqual(copy.type, feature.type)
        self.assertEqual(copy.id, feature.id)
        self.assertEqual(copy.qualifiers, feature.qualifiers)
        # The qualifiers are copied, as when slicing a record:
        copy.qualifiers["gene"].append("changed")
        self.assertEqual(feature.qualifiers["gene"], ["g"])
        return sub

    def test_joined_feature_kept_from_record(self):
        """Test extracting a joined feature from a record keeps the feature."""
        # Upstream issue #4989: a simple location kept the feature, as the
        # record slice holds it, but a join silently dropped it.
        record = SeqRecord.SeqRecord(Seq.Seq("AAACCCGGGTTT"), id="chr1")
        inner = SeqFeature(SimpleLocation(7, 8, 1), type="misc_feature")
        record.features.append(inner)
        sub = self.check_joined_copy(
            SeqFeature(
                SimpleLocation(0, 3, 1) + SimpleLocation(6, 9, 1),
                type="CDS",
                id="cds1",
                qualifiers={"gene": ["g"]},
            ),
            record,
            SimpleLocation(0, 6, 1),
        )
        self.assertEqual(sub.seq, "AAAGGG")
        # Features wholly inside one part are still kept after the copy:
        self.assertEqual(len(sub.features), 2)
        self.assertEqual(sub.features[1].type, "misc_feature")
        self.assertEqual(sub.features[1].location, SimpleLocation(4, 5, 1))

    def test_joined_feature_kept_minus_strand(self):
        """Test a minus strand join gives a plus strand copy, as a slice does."""
        record = SeqRecord.SeqRecord(Seq.Seq("AAACCCGGGTTT"))
        sub = self.check_joined_copy(
            SeqFeature(
                SimpleLocation(6, 9, -1) + SimpleLocation(0, 3, -1),
                type="CDS",
                qualifiers={"gene": ["g"]},
            ),
            record,
            SimpleLocation(0, 6, 1),
        )
        self.assertEqual(sub.seq, "CCCTTT")

    def test_joined_feature_kept_mixed_strand(self):
        """Test a mixed strand join reads on the plus strand once extracted."""
        record = SeqRecord.SeqRecord(Seq.Seq("AAACCCGGGTTT"))
        self.check_joined_copy(
            SeqFeature(
                SimpleLocation(0, 3, 1) + SimpleLocation(6, 9, -1),
                type="misc_feature",
                qualifiers={"gene": ["g"]},
            ),
            record,
            SimpleLocation(0, 6, 1),
        )

    def test_joined_feature_kept_strandless(self):
        """Test a strandless join, such as a protein domain, stays strandless."""
        record = SeqRecord.SeqRecord(Seq.Seq("MKQHKAMIVALIVICITAVVAAL"))
        self.check_joined_copy(
            SeqFeature(
                SimpleLocation(2, 8) + SimpleLocation(10, 15),
                type="domain",
                qualifiers={"gene": ["g"]},
            ),
            record,
            SimpleLocation(0, 11),
        )

    def test_joined_feature_kept_origin_spanning(self):
        """Test an origin spanning join on a circular record keeps the feature."""
        record = SeqRecord.SeqRecord(
            Seq.Seq("AAACCCGGGTTT"), annotations={"topology": "circular"}
        )
        self.check_joined_copy(
            SeqFeature(
                SimpleLocation(9, 12, 1) + SimpleLocation(0, 2, 1),
                type="CDS",
                qualifiers={"gene": ["g"]},
            ),
            record,
            SimpleLocation(0, 5, 1),
        )

    def test_joined_feature_kept_fuzzy_ends(self):
        """Test the copy keeps the fuzzy ends of a partial joined feature."""
        record = SeqRecord.SeqRecord(Seq.Seq("AAACCCGGGTTT"))
        # join(<1..3,7..>9), the start of the feature, at the first part:
        self.check_joined_copy(
            SeqFeature(
                SimpleLocation(BeforePosition(0), 3, 1)
                + SimpleLocation(6, AfterPosition(9), 1),
                type="CDS",
                qualifiers={"gene": ["g"]},
            ),
            record,
            SimpleLocation(BeforePosition(0), AfterPosition(6), 1),
        )
        # complement(join(<1..3,7..>9)) starts at >9 and ends at <1:
        record = SeqRecord.SeqRecord(Seq.Seq("AAACCCGGGTTT"))
        self.check_joined_copy(
            SeqFeature(
                SimpleLocation(6, AfterPosition(9), -1)
                + SimpleLocation(BeforePosition(0), 3, -1),
                type="CDS",
                qualifiers={"gene": ["g"]},
            ),
            record,
            SimpleLocation(BeforePosition(0), AfterPosition(6), 1),
        )

    def test_joined_feature_kept_with_references(self):
        """Test a join with a part on another record keeps the feature."""
        parent_record = SeqRecord.SeqRecord(Seq.Seq("aaccaaccaaccaaccaa"))
        another_record = SeqRecord.SeqRecord(Seq.Seq("ttggttggttggttggtt"))
        feature = SeqFeature(
            SimpleLocation(2, 6) + SimpleLocation(5, 8, ref="ANOTHER.7"),
            type="misc_feature",
        )
        parent_record.features.append(feature)
        sub = feature.extract(parent_record, references={"ANOTHER.7": another_record})
        self.assertEqual(sub.seq, "ccaatgg")
        self.assertEqual(len(sub.features), 1)
        self.assertEqual(sub.features[0].location, SimpleLocation(0, 7))
        self.assertIsNone(sub.features[0].location.ref)

    def test_joined_feature_kept_fuzzy_ends_text(self):
        """Test the fuzzy ends of the copy are kept, not only their values."""
        record = SeqRecord.SeqRecord(Seq.Seq("AAACCCGGGTTT"))
        for location in (
            SimpleLocation(BeforePosition(0), 3, 1)
            + SimpleLocation(6, AfterPosition(9), 1),
            SimpleLocation(6, AfterPosition(9), -1)
            + SimpleLocation(BeforePosition(0), 3, -1),
        ):
            feature = SeqFeature(location, type="CDS")
            record.features = [feature]
            copy = feature.extract(record).features[0]
            self.assertEqual(str(copy.location), "[<0:>6](+)")
            self.assertIsInstance(copy.location.start, BeforePosition)
            self.assertIsInstance(copy.location.end, AfterPosition)

    def test_order_feature_kept(self):
        """Test an order location keeps a copy too, as extract joins its parts."""
        record = SeqRecord.SeqRecord(Seq.Seq("AAACCCGGGTTT"))
        feature = SeqFeature(
            CompoundLocation(
                [SimpleLocation(0, 3, 1), SimpleLocation(6, 9, 1)], "order"
            ),
            type="misc_feature",
        )
        record.features.append(feature)
        sub = feature.extract(record)
        self.assertEqual(sub.seq, "AAAGGG")
        self.assertEqual(len(sub.features), 1)
        self.assertEqual(str(sub.features[0].location), "[0:6](+)")

    def test_joined_feature_not_kept_if_record_lacks_it(self):
        """Test no copy is added when the record does not hold the feature."""
        # As for a simple location, whose slice only keeps the record's own.
        record = SeqRecord.SeqRecord(Seq.Seq("AAACCCGGGTTT"))
        joined = SeqFeature(SimpleLocation(0, 3, 1) + SimpleLocation(6, 9, 1))
        simple = SeqFeature(SimpleLocation(0, 3, 1))
        self.assertEqual(joined.extract(record).features, [])
        self.assertEqual(simple.extract(record).features, [])

    def test_joined_feature_not_duplicated(self):
        """Test a part covering the whole feature does not give it twice."""
        record = SeqRecord.SeqRecord(Seq.Seq("AAACCCGGGTTT"))
        feature = SeqFeature(
            SimpleLocation(0, 10, 1) + SimpleLocation(4, 10, 1), type="CDS"
        )
        record.features.append(feature)
        sub = feature.extract(record)
        self.assertEqual(len(sub), 16)
        # The first part's slice keeps the feature, as before the fix:
        self.assertEqual(
            [str(f.location) for f in sub.features],
            ["join{[0:10](+), [4:10](+)}"],
        )

    def test_joined_feature_not_added_to_plain_sequences(self):
        """Test extracting a joined feature from a Seq or str is unchanged."""
        feature = SeqFeature(SimpleLocation(0, 3) + SimpleLocation(6, 9))
        self.assertEqual(feature.extract(Seq.Seq("AAACCCGGGTTT")), "AAAGGG")
        self.assertEqual(feature.extract("AAACCCGGGTTT"), "AAAGGG")
        # The location's own extract has no feature to keep:
        record = SeqRecord.SeqRecord(Seq.Seq("AAACCCGGGTTT"))
        self.assertEqual(feature.location.extract(record).features, [])


class TestLocationAndExtractOptimizations(unittest.TestCase):
    """Tests for SimpleLocation, ExactPosition, Location.fromstring, and CompoundLocation.extract."""

    def test_simple_location_and_exact_position(self):
        """Test SimpleLocation fast paths, validation, and subclassing."""
        loc = SimpleLocation(10, 50, strand=1)
        self.assertIsInstance(loc.start, ExactPosition)
        self.assertIsInstance(loc.end, ExactPosition)
        self.assertEqual(loc.start, 10)
        self.assertEqual(loc.end, 50)
        self.assertEqual(loc.strand, 1)

        with self.assertRaises(ValueError):
            SimpleLocation(50, 10, strand=1)
        with self.assertRaises(ValueError):
            SimpleLocation(10, 50, strand=2)
        with self.assertRaises(TypeError):
            SimpleLocation("10", 50)
        with self.assertRaises(TypeError):
            SimpleLocation(10, "50")

        self.assertEqual(ExactPosition(5, 0), 5)
        with self.assertRaises(AttributeError):
            ExactPosition(5, 1)

        class CustomSimpleLocation(SimpleLocation):
            seen_strand = None

            @property
            def strand(self):
                return self._strand

            @strand.setter
            def strand(self, value):
                CustomSimpleLocation.seen_strand = value
                self._strand = value

        custom = CustomSimpleLocation(1, 5, strand=-1)
        self.assertEqual(custom.strand, -1)
        self.assertEqual(CustomSimpleLocation.seen_strand, -1)

    def test_location_fromstring_fast_paths(self):
        """Test Location.fromstring on simple, complement, and compound locations."""
        loc = Location.fromstring("123..456", 1000)
        self.assertEqual(loc, SimpleLocation(122, 456, strand=1))

        loc_comp = Location.fromstring("complement(123..456)", 1000)
        self.assertEqual(loc_comp, SimpleLocation(122, 456, strand=-1))

        loc_unstranded = Location.fromstring("123..456", 1000, stranded=False)
        self.assertEqual(loc_unstranded, SimpleLocation(122, 456, strand=None))

        loc_join = Location.fromstring("complement(join(1..10,20..30,40..50))", 100)
        self.assertIsInstance(loc_join, CompoundLocation)
        self.assertEqual(
            loc_join.parts,
            [
                SimpleLocation(39, 50, strand=-1),
                SimpleLocation(19, 30, strand=-1),
                SimpleLocation(0, 10, strand=-1),
            ],
        )

    def test_location_fromstring_single_part_compound(self):
        """Test a join/order/bond with one plain range gives a SimpleLocation."""
        for text, expected in [
            ("join(1..5)", SimpleLocation(0, 5, strand=1)),
            ("order(1..5)", SimpleLocation(0, 5, strand=1)),
            ("bond(3..4)", SimpleLocation(2, 4, strand=1)),
            ("complement(join(1..5))", SimpleLocation(0, 5, strand=-1)),
            ("complement(order(1..5))", SimpleLocation(0, 5, strand=-1)),
        ]:
            with self.subTest(text=text):
                loc = Location.fromstring(text, 100)
                self.assertIs(type(loc), SimpleLocation)
                self.assertEqual(loc, expected)
                self.assertEqual(loc.strand, expected.strand)

    def test_genbank_single_part_join_feature(self):
        """Test reading a GenBank feature whose location is join(1..5)."""
        record_text = """\
LOCUS       TEST                      10 bp    DNA     linear   UNK 01-JAN-1980
DEFINITION  test.
ACCESSION   TEST
VERSION     TEST
FEATURES             Location/Qualifiers
     CDS             join(1..5)
ORIGIN
        1 acgtacgtac
//
"""
        record = SeqIO.read(StringIO(record_text), "genbank")
        self.assertEqual(record.features[0].location, SimpleLocation(0, 5, strand=1))

    def test_compound_extract_str_seq_and_undefined_seq(self):
        """Test CompoundLocation.extract on str, Seq, and undefined Seq."""
        cloc = CompoundLocation(
            [
                SimpleLocation(0, 4, strand=1),
                SimpleLocation(8, 12, strand=-1),
                SimpleLocation(16, 20, strand=1),
            ]
        )
        seq_str = "AAAACCCCGGGGTTTTACGT"
        expected = "AAAACCCCACGT"
        self.assertEqual(cloc.extract(seq_str), expected)
        self.assertIs(type(cloc.extract(seq_str)), str)

        seq_obj = Seq.Seq(seq_str)
        extracted_seq = cloc.extract(seq_obj)
        self.assertEqual(extracted_seq, Seq.Seq(expected))
        self.assertIs(type(extracted_seq), Seq.Seq)

        undef_seq = Seq.Seq(None, length=20)
        extracted_undef = cloc.extract(undef_seq)
        self.assertEqual(len(extracted_undef), 12)
        self.assertIsInstance(extracted_undef, Seq.Seq)
        self.assertEqual(extracted_undef.defined_ranges, ())

    def test_compound_extract_seqrecord_matches_reduce(self):
        """Test CompoundLocation.extract on SeqRecord matches pairwise __add__."""
        import functools

        seq = Seq.Seq("ACGT" * 50)
        parts = [SimpleLocation(i * 10, i * 10 + 6, strand=1) for i in range(15)]
        cloc = CompoundLocation(parts)
        rec = SeqRecord.SeqRecord(
            seq,
            id="REC1",
            name="NAME1",
            description="desc",
            annotations={"molecule_type": "DNA", "shared_list": [1, 2]},
            dbxrefs=["DB:1", "DB:2"],
            letter_annotations={
                "phred_quality": list(range(len(seq))),
                "sec_struct": "H" * len(seq),
                "tup": tuple(range(len(seq))),
            },
            features=[
                SeqFeature(SimpleLocation(i * 10 + 1, i * 10 + 4, 1), type="misc")
                for i in range(15)
            ],
        )
        extracted = cloc.extract(rec)
        expected = functools.reduce(
            lambda x, y: x + y, [loc.extract(rec) for loc in cloc.parts]
        )
        self.assertEqual(extracted.seq, expected.seq)
        self.assertEqual(extracted.id, expected.id)
        self.assertEqual(extracted.name, expected.name)
        self.assertEqual(extracted.description, expected.description)
        self.assertEqual(extracted.annotations, expected.annotations)
        self.assertEqual(extracted.dbxrefs, expected.dbxrefs)
        self.assertEqual(extracted.letter_annotations, expected.letter_annotations)
        self.assertEqual(
            [str(f.location) for f in extracted.features],
            [str(f.location) for f in expected.features],
        )

    def test_compound_extract_seqrecord_differing_references(self):
        """Test CompoundLocation.extract with multiple SeqRecord references."""
        rec1 = SeqRecord.SeqRecord(
            Seq.Seq("AAACCCGGG"),
            id="R1",
            name="N1",
            description="D1",
            annotations={"common": "yes", "diff": "a", "only1": 1},
            dbxrefs=["X:1", "X:2"],
            letter_annotations={"q": [1] * 9, "only1": "a" * 9},
        )
        rec2 = SeqRecord.SeqRecord(
            Seq.Seq("TTTGGGCCC"),
            id="R2",
            name="N1",
            description="D2",
            annotations={"common": "yes", "diff": "b", "only2": 2},
            dbxrefs=["X:2", "X:3"],
            letter_annotations={"q": [2] * 9, "only2": "b" * 9},
        )
        cloc = CompoundLocation(
            [
                SimpleLocation(0, 3, strand=1, ref="R1"),
                SimpleLocation(0, 3, strand=1, ref="R2"),
                SimpleLocation(6, 9, strand=1, ref="R1"),
            ]
        )
        extracted = cloc.extract(rec1, references={"R1": rec1, "R2": rec2})
        self.assertEqual(str(extracted.seq), "AAATTTGGG")
        self.assertEqual(extracted.id, "<unknown id>")
        self.assertEqual(extracted.name, "N1")
        self.assertEqual(extracted.description, "<unknown description>")
        self.assertEqual(extracted.annotations, {})
        self.assertEqual(extracted.dbxrefs, [])
        self.assertEqual(
            extracted.letter_annotations, {"q": [1, 1, 1, 2, 2, 2, 1, 1, 1]}
        )

    def _extract_from_three_records(self, values):
        """Extract one 3 bp part from each of three records with letter annotation q."""
        records = {
            f"r{i}": SeqRecord.SeqRecord(
                Seq.Seq("ACG"), letter_annotations={} if q is None else {"q": q}
            )
            for i, q in enumerate(values)
        }
        cloc = CompoundLocation(
            [SimpleLocation(0, 3, strand=1, ref=ref) for ref in records]
        )
        return cloc.extract(records["r0"], references=records)

    def test_compound_extract_seqrecord_letter_annotation_errors(self):
        """Test the join raises as adding the parts one by one does."""
        import numpy as np

        # list + ndarray adds element-wise, so it is ndarray + str that fails.
        with self.assertRaisesRegex(TypeError, r"\(ndarray and str\)"):
            self._extract_from_three_records([[1, 2, 3], np.array([1, 2, 3]), "abc"])
        # The first two records clash, even though the third lacks the key.
        with self.assertRaisesRegex(TypeError, r"\(list and str\)"):
            self._extract_from_three_records([[1, 2, 3], "abc", None])
        extracted = self._extract_from_three_records([[1, 2, 3], [4, 5, 6], None])
        self.assertEqual(extracted.letter_annotations, {})

    def test_compound_extract_seqrecord_annotation_compared_after_copy(self):
        """Test an annotation is kept only if it survives each pairwise addition."""
        # Adding two records deep-copies a shared annotation, and the copy of
        # this object() no longer equals the original in the third record.
        value = [object()]
        records = {
            f"r{i}": SeqRecord.SeqRecord(
                Seq.Seq("ACG"), annotations={"molecule_type": value}
            )
            for i in range(3)
        }
        cloc = CompoundLocation(
            [SimpleLocation(0, 3, strand=1, ref=ref) for ref in records]
        )
        extracted = cloc.extract(records["r0"], references=records)
        self.assertEqual(extracted.annotations, {})

    def test_compound_extract_without_parts(self):
        """Test extract with no parts raises TypeError, as reduce does."""
        cloc = CompoundLocation([SimpleLocation(0, 2), SimpleLocation(4, 6)])
        cloc.parts.clear()
        with self.assertRaises(TypeError):
            cloc.extract(Seq.Seq("ACGTACGT"))

    def test_simple_location_subclass_validates_properties(self):
        """Test the start > end check uses a subclass's start property."""

        class ShiftedLocation(SimpleLocation):
            @property
            def start(self):
                return self._start + 10

        with self.assertRaises(ValueError):
            ShiftedLocation(0, 5)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
