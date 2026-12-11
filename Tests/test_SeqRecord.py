# Copyright 2009-2017 by Peter Cock.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""SeqFeature related tests for SeqRecord objects from Bio.SeqIO.

Initially this takes matched tests of GenBank and FASTA files from the NCBI
and confirms they are consistent using our different parsers.
"""

import unittest

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore

import support

from Bio import SeqIO
from Bio.Seq import MutableSeq
from Bio.Seq import Seq
from Bio.SeqFeature import AfterPosition
from Bio.SeqFeature import BeforePosition
from Bio.SeqFeature import ExactPosition
from Bio.SeqFeature import OneOfPosition
from Bio.SeqFeature import Reference
from Bio.SeqFeature import SeqFeature
from Bio.SeqFeature import SimpleLocation
from Bio.SeqFeature import UnknownPosition
from Bio.SeqFeature import WithinPosition
from Bio.SeqRecord import SeqRecord


class SeqRecordCreation(unittest.TestCase):
    """Test basic creation of SeqRecords."""

    def test_annotations(self):
        """Pass in annotations to SeqRecords."""
        rec = SeqRecord(Seq("ACGT"), id="Test", name="Test", description="Test")
        self.assertEqual(rec.annotations, {})
        rec = SeqRecord(
            Seq("ACGT"),
            id="Test",
            name="Test",
            description="Test",
            annotations={"test": ["a test"]},
        )
        self.assertEqual(rec.annotations["test"], ["a test"])

    def test_letter_annotations(self):
        """Pass in letter annotations to SeqRecords."""
        rec = SeqRecord(Seq("ACGT"), id="Test", name="Test", description="Test")
        self.assertEqual(rec.annotations, {})
        rec = SeqRecord(
            Seq("ACGT"),
            id="Test",
            name="Test",
            description="Test",
            letter_annotations={"test": [1, 2, 3, 4]},
        )
        self.assertEqual(rec.letter_annotations["test"], [1, 2, 3, 4])
        # Now try modifying it to a bad value...
        try:
            rec.letter_annotations["bad"] = "abc"
            self.fail("Adding a bad letter_annotation should fail!")
        except (TypeError, ValueError) as e:
            pass
        # Now try setting it afterwards to a bad value...
        rec = SeqRecord(Seq("ACGT"), id="Test", name="Test", description="Test")
        try:
            rec.letter_annotations = {"test": [1, 2, 3]}
            self.fail("Changing to bad letter_annotations should fail!")
        except (TypeError, ValueError) as e:
            pass
        # Now try setting it at creation time to a bad value...
        try:
            rec = SeqRecord(
                Seq("ACGT"),
                id="Test",
                name="Test",
                description="Test",
                letter_annotations={"test": [1, 2, 3]},
            )
            self.fail("Wrong length letter_annotations should fail!")
        except (TypeError, ValueError) as e:
            pass

    def test_replacing_seq(self):
        """Replacing .seq if .letter_annotation present."""
        rec = SeqRecord(
            Seq("ACGT"),
            id="Test",
            name="Test",
            description="Test",
            letter_annotations={"example": [1, 2, 3, 4]},
        )
        try:
            rec.seq = Seq("ACGTACGT")
            self.fail(
                "Changing .seq length with letter_annotations present should fail!"
            )
        except ValueError as e:
            self.assertEqual(str(e), "You must empty the letter annotations first!")
        # Check we can replace IF the length is the same
        self.assertEqual(rec.seq, "ACGT")
        self.assertEqual(rec.letter_annotations, {"example": [1, 2, 3, 4]})
        rec.seq = Seq("NNNN")
        self.assertEqual(rec.seq, "NNNN")
        self.assertEqual(rec.letter_annotations, {"example": [1, 2, 3, 4]})

    def test_valid_id(self):
        with self.assertRaises(TypeError):
            SeqRecord(Seq("ACGT"), id={})

    def test_valid_name(self):
        with self.assertRaises(TypeError):
            SeqRecord(Seq("ACGT"), name={})

    def test_valid_seq(self):
        with self.assertRaises(TypeError):
            SeqRecord("ACGT")

    def test_valid_description(self):
        with self.assertRaises(TypeError):
            SeqRecord(Seq("ACGT"), description={})

    def test_valid_dbxrefs(self):
        with self.assertRaises(TypeError):
            SeqRecord(Seq("ACGT"), dbxrefs={})

    def test_valid_annotations(self):
        with self.assertRaises(TypeError):
            SeqRecord(Seq("ACGT"), annotations=[])

    def test_valid_features(self):
        with self.assertRaises(TypeError):
            SeqRecord(Seq("ACGT"), features={})

    def test_default_properties(self):
        seqobj = Seq("A")
        default__dict__ = {
            "_seq": seqobj,
            "id": "<unknown id>",
            "name": "<unknown name>",
            "description": "<unknown description>",
            "dbxrefs": [],
            "annotations": {},
            "_per_letter_annotations": None,
            "features": [],
        }
        bsr = SeqRecord(seqobj)
        self.assertEqual(bsr.__dict__, default__dict__)


class SeqRecordMethods(unittest.TestCase):
    """Test SeqRecord methods."""

    def setUp(self):
        f0 = SeqFeature(
            SimpleLocation(0, 26),
            type="source",
            qualifiers={"mol_type": ["fake protein"]},
        )
        f1 = SeqFeature(SimpleLocation(0, ExactPosition(10)))
        f2 = SeqFeature(
            SimpleLocation(WithinPosition(12, left=12, right=15), BeforePosition(22))
        )
        f3 = SeqFeature(
            SimpleLocation(
                AfterPosition(16),
                OneOfPosition(26, [ExactPosition(25), AfterPosition(26)]),
            )
        )
        self.record = SeqRecord(
            Seq("ABCDEFGHIJKLMNOPQRSTUVWZYX"),
            id="TestID",
            name="TestName",
            description="TestDescr",
            dbxrefs=["TestXRef"],
            annotations={"k": "v"},
            letter_annotations={"fake": "X" * 26},
            features=[f0, f1, f2, f3],
        )

    def test_iter(self):
        for amino in self.record:
            self.assertEqual("A", amino)
            break

    def test_contains(self):
        self.assertIn(Seq("ABC"), self.record)

    def test_bytes(self):
        self.assertEqual(b"ABCDEFGHIJKLMNOPQRSTUVWZYX", bytes(self.record))

    def test_str(self):
        expected = """
ID: TestID
Name: TestName
Description: TestDescr
Database cross-references: TestXRef
Number of features: 4
/k=v
Per letter annotation for: fake
Seq('ABCDEFGHIJKLMNOPQRSTUVWZYX')"""
        self.assertEqual(expected.lstrip(), str(self.record))

    def test_repr(self):
        expected = (
            "SeqRecord(seq=Seq('ABCDEFGHIJKLMNOPQRSTUVWZYX'), "
            "id='TestID', name='TestName', description='TestDescr', dbxrefs=['TestXRef'])"
        )
        self.assertEqual(expected, repr(self.record))

    def test_format(self):
        expected = ">TestID TestDescr\nABCDEFGHIJKLMNOPQRSTUVWZYX\n"
        self.assertEqual(expected, self.record.format("fasta"))

    def test_format_str(self):
        expected = ">TestID TestDescr\nABCDEFGHIJKLMNOPQRSTUVWZYX\n"
        self.assertEqual(expected, f"{self.record:fasta}")

    def test_SeqRecord_format_invalid(self):
        record = SeqRecord(Seq("ATGC"))
        with self.assertRaisesRegex(ValueError, "Unknown format 'nope'"):
            record.format("nope")
        with self.assertRaisesRegex(ValueError, "Unknown format 'nope'"):
            f"{record:nope}"

    def test_format_str_binary(self):
        with self.assertRaisesRegex(
            ValueError, "Binary format sff cannot be used with SeqRecord format method"
        ):
            f"{self.record:sff}"

    def test_format_spaces(self):
        rec = SeqRecord(
            Seq("ABCDEFGHIJKLMNOPQRSTUVWZYX"),
            id="TestID",
            name="TestName",
            description="TestDescr",
        )
        rec.description = "TestDescr     with5spaces"
        expected = ">TestID TestDescr     with5spaces\nABCDEFGHIJKLMNOPQRSTUVWZYX\n"
        self.assertEqual(expected, rec.format("fasta"))

    def test_count(self):
        self.assertEqual(self.record.count("HIJK"), 1)
        self.assertRaises(TypeError, SeqRecord(Seq("AC777GT")).count, 7)
        self.assertRaises(TypeError, SeqRecord(Seq("AC777GT")).count, None)

    def test_upper(self):
        self.assertEqual("ABCDEFGHIJKLMNOPQRSTUVWZYX", self.record.lower().upper().seq)
        seqobj = Seq("A")
        default__dict__ = {
            "_seq": seqobj,
            "id": "<unknown id>",
            "name": "<unknown name>",
            "description": "<unknown description>",
            "dbxrefs": [],
            "annotations": {},
            "_per_letter_annotations": None,
            "features": [],
        }
        bsr = SeqRecord(seqobj)
        bsru = bsr.upper()
        self.assertEqual(bsru.__dict__, default__dict__)

    def test_lower(self):
        self.assertEqual("abcdefghijklmnopqrstuvwzyx", self.record.lower().seq)

    def test_isupper(self):
        self.assertTrue(self.record.isupper())
        self.assertFalse(self.record.lower().isupper())

    def test_islower(self):
        self.assertFalse(self.record.islower())
        self.assertTrue(self.record.lower().islower())

    def test_slicing(self):
        self.assertEqual("B", self.record[1])
        self.assertEqual("BC", self.record[1:3].seq)
        with self.assertRaises(ValueError):
            c = self.record["a"].seq
        if np is not None:
            start, stop = np.array([1, 3])  # numpy integers
            self.assertEqual("B", self.record[start])
            self.assertEqual("BC", self.record[start:stop].seq)

    def test_slice_variants(self):
        """Simple slices using different start/end values."""
        for start in list(range(-30, 30)) + [None]:
            for end in list(range(-30, 30)) + [None]:
                if start is None and end is None:
                    continue
                rec = self.record[start:end]
                seq = self.record.seq[start:end]
                seq_str = str(self.record.seq)[start:end]
                self.assertEqual(seq_str, str(seq))
                self.assertEqual(seq_str, str(rec.seq))
                self.assertEqual("X" * len(seq_str), rec.letter_annotations["fake"])

    def test_slice_simple(self):
        """Simple slice."""
        rec = self.record
        self.assertEqual(len(rec), 26)
        left = rec[:10]
        self.assertEqual(left.seq, rec.seq[:10])
        right = rec[-10:]
        self.assertEqual(right.seq, rec.seq[-10:])
        mid = rec[12:22]
        self.assertEqual(mid.seq, rec.seq[12:22])
        for sub in [left, right, mid]:
            self.assertEqual(len(sub), 10)
            self.assertEqual(sub.id, "TestID")
            self.assertEqual(sub.name, "TestName")
            self.assertEqual(sub.description, "TestDescr")
            self.assertEqual(sub.letter_annotations, {"fake": "X" * 10})
            self.assertEqual(sub.dbxrefs, [])  # May change this...
            self.assertEqual(sub.annotations, {})  # May change this...
            self.assertEqual(len(sub.features), 1)
            # By construction, each feature matches the full sliced region:
            self.assertEqual(sub.features[0].extract(sub.seq), sub.seq)
            self.assertEqual(sub.features[0].extract(sub.seq), sub.seq)

    def test_slice_zero(self):
        """Zero slice."""
        rec = self.record
        self.assertEqual(len(rec), 26)
        self.assertEqual(len(rec[2:-2]), 22)
        self.assertEqual(len(rec[5:2]), 0)
        self.assertEqual(len(rec[5:2][2:-2]), 0)

    def test_add_simple(self):
        """Simple addition."""
        rec = self.record + self.record
        self.assertEqual(len(rec), 52)
        self.assertEqual(rec.id, "TestID")
        self.assertEqual(rec.name, "TestName")
        self.assertEqual(rec.description, "TestDescr")
        self.assertEqual(rec.dbxrefs, ["TestXRef"])
        self.assertEqual(rec.annotations, {"k": "v"})
        self.assertEqual(rec.letter_annotations, {"fake": "X" * 52})
        self.assertEqual(len(rec.features), 2 * len(self.record.features))

    def test_add_seq(self):
        """Simple addition of Seq or string."""
        for other in [Seq("BIO"), "BIO"]:
            rec = self.record + other  # will use SeqRecord's __add__ method
            self.assertEqual(len(rec), 26 + 3)
            self.assertEqual(rec.seq, str(self.record.seq) + "BIO")
            self.assertEqual(rec.id, "TestID")
            self.assertEqual(rec.name, "TestName")
            self.assertEqual(rec.description, "TestDescr")
            self.assertEqual(rec.dbxrefs, ["TestXRef"])
            self.assertEqual(rec.annotations, {"k": "v"})
            self.assertEqual(rec.letter_annotations, {})
            self.assertEqual(len(rec.features), len(self.record.features))
            self.assertEqual(rec.features[0].type, "source")
            self.assertEqual(rec.features[0].location.start, 0)
            self.assertEqual(rec.features[0].location.end, 26)  # not +3

    def test_add_seqrecord(self):
        """Simple left addition of SeqRecord from genbank file."""
        other = SeqIO.read(support.DATA / "GenBank" / "dbsource_wrap.gb", "gb")
        other.dbxrefs = ["dummy"]
        rec = self.record + other
        self.assertEqual(len(rec), len(self.record) + len(other))
        self.assertEqual(rec.seq, self.record.seq + other.seq)
        self.assertEqual(rec.id, "<unknown id>")
        self.assertEqual(rec.name, "<unknown name>")
        self.assertEqual(rec.description, "<unknown description>")
        self.assertEqual(rec.dbxrefs, ["TestXRef", "dummy"])
        self.assertEqual(len(rec.annotations), 0)
        self.assertEqual(len(rec.letter_annotations), 0)
        self.assertEqual(
            len(rec.features), len(self.record.features) + len(other.features)
        )
        self.assertEqual(rec.features[0].type, "source")
        self.assertEqual(rec.features[0].location.start, 0)
        self.assertEqual(rec.features[0].location.end, len(self.record))  # not +3
        i = len(self.record.features)
        self.assertEqual(rec.features[i].type, "source")
        self.assertEqual(rec.features[i].location.start, len(self.record))
        self.assertEqual(rec.features[i].location.end, len(rec))

    def test_add_seq_left(self):
        """Simple left addition of Seq or string."""
        for other in [Seq("BIO"), "BIO"]:
            rec = other + self.record  # will use SeqRecord's __radd__ method
            self.assertEqual(len(rec), 26 + 3)
            self.assertEqual(rec.seq, "BIO" + self.record.seq)
            self.assertEqual(rec.id, "TestID")
            self.assertEqual(rec.name, "TestName")
            self.assertEqual(rec.description, "TestDescr")
            self.assertEqual(rec.dbxrefs, ["TestXRef"])
            self.assertEqual(rec.annotations, {"k": "v"})
            self.assertEqual(rec.letter_annotations, {})
            self.assertEqual(len(rec.features), len(self.record.features))
            self.assertEqual(rec.features[0].type, "source")
            self.assertEqual(rec.features[0].location.start, 3)
            self.assertEqual(rec.features[0].location.end, 26 + 3)

    def test_slice_add_simple(self):
        """Simple slice and add."""
        for cut in range(27):
            rec = self.record[:cut] + self.record[cut:]
            self.assertEqual(rec.seq, self.record.seq)
            self.assertEqual(len(rec), 26)
            self.assertEqual(rec.id, "TestID")
            self.assertEqual(rec.name, "TestName")
            self.assertEqual(rec.description, "TestDescr")
            self.assertEqual(rec.dbxrefs, [])  # May change this...
            self.assertEqual(rec.annotations, {})  # May change this...
            self.assertEqual(rec.letter_annotations, {"fake": "X" * 26})
            self.assertLessEqual(len(rec.features), len(self.record.features))

    def test_slice_add_shift(self):
        """Simple slice and add to shift."""
        for cut in range(27):
            rec = self.record[cut:] + self.record[:cut]
            self.assertEqual(rec.seq, self.record.seq[cut:] + self.record.seq[:cut])
            self.assertEqual(len(rec), 26)
            self.assertEqual(rec.id, "TestID")
            self.assertEqual(rec.name, "TestName")
            self.assertEqual(rec.description, "TestDescr")
            self.assertEqual(rec.dbxrefs, [])  # May change this...
            self.assertEqual(rec.annotations, {})  # May change this...
            self.assertEqual(rec.letter_annotations, {"fake": "X" * 26})
            self.assertLessEqual(len(rec.features), len(self.record.features))


class SeqRecordMethodsMore(unittest.TestCase):
    """Test SeqRecord methods cont."""

    # This class does not have a setUp defining self.record

    def test_reverse_complement_seq(self):
        s = SeqRecord(
            Seq("ACTG"),
            id="TestID",
            name="TestName",
            description="TestDescription",
            dbxrefs=["TestDbxrefs"],
            features=[SeqFeature(SimpleLocation(0, 3), type="Site")],
            annotations={"organism": "bombyx"},
            letter_annotations={"test": "abcd"},
        )
        rc = s.reverse_complement(
            id=True,
            name=True,
            description=True,
            dbxrefs=True,
            features=True,
            annotations=True,
            letter_annotations=True,
        )

        self.assertEqual("CAGT", rc.seq)
        self.assertEqual("TestID", rc.id)
        self.assertEqual("TestID", s.reverse_complement(id="TestID").id)

        self.assertEqual("TestName", rc.name)
        self.assertEqual("TestName", s.reverse_complement(name="TestName").name)

        self.assertEqual("TestDescription", rc.description)
        self.assertEqual(
            "TestDescription",
            s.reverse_complement(description="TestDescription").description,
        )

        self.assertEqual(["TestDbxrefs"], rc.dbxrefs)
        self.assertEqual(
            ["TestDbxrefs"], s.reverse_complement(dbxrefs=["TestDbxrefs"]).dbxrefs
        )

        self.assertEqual(
            "[SeqFeature(SimpleLocation(ExactPosition(1), ExactPosition(4)), type='Site')]",
            repr(rc.features),
        )
        rc2 = s.reverse_complement(
            features=[SeqFeature(SimpleLocation(1, 4), type="Site")]
        )
        self.assertEqual(
            "[SeqFeature(SimpleLocation(ExactPosition(1), ExactPosition(4)), type='Site')]",
            repr(rc2.features),
        )

        self.assertEqual({"organism": "bombyx"}, rc.annotations)
        self.assertEqual(
            {"organism": "bombyx"},
            s.reverse_complement(annotations={"organism": "bombyx"}).annotations,
        )

        self.assertEqual({"test": "dcba"}, rc.letter_annotations)
        self.assertEqual(
            {"test": "abcd"},
            s.reverse_complement(
                letter_annotations={"test": "abcd"}
            ).letter_annotations,
        )

    def test_reverse_complement_mutable_seq(self):
        s = SeqRecord(MutableSeq("ACTG"))
        self.assertEqual("CAGT", s.reverse_complement().seq)

    def test_reverse_complement_feature_order_with_unknown_positions(self):
        features = [
            SeqFeature(SimpleLocation(1, UnknownPosition()), type="unknown-a"),
            SeqFeature(SimpleLocation(2, 10), type="equal-a"),
            SeqFeature(SimpleLocation(3, UnknownPosition()), type="unknown-b"),
            SeqFeature(SimpleLocation(1, 5), type="known-late"),
            SeqFeature(SimpleLocation(10, 15), type="known-early"),
            SeqFeature(SimpleLocation(3, 10), type="equal-b"),
            SeqFeature(SimpleLocation(UnknownPosition(), 12), type="known-middle"),
        ]
        record = SeqRecord(Seq("A" * 20), features=features)

        reverse = record.reverse_complement()

        self.assertEqual(
            [
                "known-early",
                "known-middle",
                "equal-a",
                "equal-b",
                "known-late",
                "unknown-a",
                "unknown-b",
            ],
            [feature.type for feature in reverse.features],
        )

    def test_translate(self):
        s = SeqRecord(
            Seq("ATGGTGTAA"),
            id="TestID",
            name="TestName",
            description="TestDescription",
            dbxrefs=["TestDbxrefs"],
            features=[SeqFeature(SimpleLocation(0, 3), type="Site")],
            annotations={"organism": "bombyx"},
            letter_annotations={"test": "abcdefghi"},
        )

        t = s.translate()
        self.assertEqual(t.seq, "MV*")
        self.assertEqual(t.id, "<unknown id>")
        self.assertEqual(t.name, "<unknown name>")
        self.assertEqual(t.description, "<unknown description>")
        self.assertFalse(t.dbxrefs)
        self.assertFalse(t.features)
        self.assertEqual(t.annotations, {"molecule_type": "protein"})
        self.assertFalse(t.letter_annotations)

        t = s.translate(
            cds=True,
            id=True,
            name=True,
            description=True,
            dbxrefs=True,
            annotations=True,
        )
        self.assertEqual(t.seq, "MV")
        self.assertEqual(t.id, "TestID")
        self.assertEqual(t.name, "TestName")
        self.assertEqual(t.description, "TestDescription")
        self.assertEqual(t.dbxrefs, ["TestDbxrefs"])
        self.assertFalse(t.features)
        self.assertEqual(
            t.annotations, {"organism": "bombyx", "molecule_type": "protein"}
        )
        self.assertFalse(t.letter_annotations)

    def test_no_side_effects(self):
        a = SeqRecord(Seq("AAA"))
        self.assertIsNone(a._per_letter_annotations)
        a.reverse_complement()
        self.assertIsNone(a._per_letter_annotations)

        a = SeqRecord(Seq("AAA"))
        self.assertIsNone(a._per_letter_annotations)
        a.translate()
        self.assertIsNone(a._per_letter_annotations)

    def test_lt_exception(self):
        def lt():
            return SeqRecord(Seq("A")) < SeqRecord(Seq("A"))

        self.assertRaises(NotImplementedError, lt)

    def test_le_exception(self):
        def le():
            return SeqRecord(Seq("A")) <= SeqRecord(Seq("A"))  # type: ignore

        self.assertRaises(NotImplementedError, le)

    def test_eq_exception(self):
        def equality():
            return SeqRecord(Seq("A")) == SeqRecord(Seq("A"))  # type: ignore

        self.assertRaises(NotImplementedError, equality)

    def test_ne_exception(self):
        def notequality():
            return SeqRecord(Seq("A")) != SeqRecord(Seq("A"))  # type: ignore

        self.assertRaises(NotImplementedError, notequality)

    def test_gt_exception(self):
        def gt():
            return SeqRecord(Seq("A")) > SeqRecord(Seq("A"))  # type: ignore

        self.assertRaises(NotImplementedError, gt)

    def test_ge_exception(self):
        def ge():
            return SeqRecord(Seq("A")) >= SeqRecord(Seq("A"))  # type: ignore

        self.assertRaises(NotImplementedError, ge)

    def test_hash_exception(self):
        def hash1():
            hash(SeqRecord(Seq("A")))

        self.assertRaises(TypeError, hash1)

        def hash2():
            SeqRecord(Seq("A")).__hash__()

        self.assertRaises(TypeError, hash2)


class TestTranslation(unittest.TestCase):
    def setUp(self):
        self.s = SeqRecord(
            Seq("ATGGTGTAA"),
            id="TestID",
            name="TestName",
            description="TestDescription",
            dbxrefs=["TestDbxrefs"],
            features=[SeqFeature(SimpleLocation(0, 3), type="Site")],
            annotations={"organism": "bombyx"},
            letter_annotations={"test": "abcdefghi"},
        )

    def test_defaults(self):
        t = self.s.translate()
        self.assertEqual(t.seq, "MV*")
        self.assertEqual(t.id, "<unknown id>")
        self.assertEqual(t.name, "<unknown name>")
        self.assertEqual(t.description, "<unknown description>")
        self.assertFalse(t.dbxrefs)
        self.assertFalse(t.features)
        self.assertEqual(t.annotations, {"molecule_type": "protein"})
        self.assertFalse(t.letter_annotations)

    def test_preserve(self):
        t = self.s.translate(
            cds=True,
            id=True,
            name=True,
            description=True,
            dbxrefs=True,
            annotations=True,
        )
        self.assertEqual(t.seq, "MV")
        self.assertEqual(t.id, "TestID")
        self.assertEqual(t.name, "TestName")
        self.assertEqual(t.description, "TestDescription")
        self.assertEqual(t.dbxrefs, ["TestDbxrefs"])
        self.assertFalse(t.features)
        self.assertEqual(
            t.annotations, {"organism": "bombyx", "molecule_type": "protein"}
        )
        self.assertFalse(t.letter_annotations)

        # Should not preserve these
        self.assertRaises(TypeError, self.s.translate, features=True)
        self.assertRaises(TypeError, self.s.translate, letter_annotations=True)

    def test_new_annot(self):
        t = self.s.translate(
            1,
            to_stop=True,
            gap="-",
            id="Foo",
            name="Bar",
            description="Baz",
            dbxrefs=["Nope"],
            features=[SeqFeature(SimpleLocation(0, 3), type="Site")],
            annotations={"a": "team"},
            letter_annotations={"aa": ["Met", "Val"]},
        )
        self.assertEqual(t.seq, "MV")
        self.assertEqual(t.id, "Foo")
        self.assertEqual(t.name, "Bar")
        self.assertEqual(t.description, "Baz")
        self.assertEqual(t.dbxrefs, ["Nope"])
        self.assertEqual(len(t.features), 1)
        self.assertEqual(t.annotations, {"a": "team", "molecule_type": "protein"})
        self.assertEqual(t.letter_annotations, {"aa": ["Met", "Val"]})


class DerivedRecordIsolation(unittest.TestCase):
    """A record derived from another must not share its mutable annotations.

    Each method returns a new record; mutating that record's annotations, or a
    mutable value inside them, must leave the original untouched.
    """

    def setUp(self):
        self.parent = SeqRecord(
            Seq("ACGTACGT"),
            id="parent",
            annotations={"keywords": ["a", "b"], "molecule_type": "DNA"},
        )

    def _assert_isolated(self, derived):
        derived.annotations["keywords"].append("EVIL")
        self.assertEqual(
            self.parent.annotations["keywords"],
            ["a", "b"],
            "mutating the derived record's keywords changed the parent's",
        )

    def test_add_string_isolates_annotations(self):
        self._assert_isolated(self.parent + "TT")

    def test_radd_string_isolates_annotations(self):
        self._assert_isolated("TT" + self.parent)

    def test_add_two_records_isolates_shared_annotations(self):
        """Merging two records must not share the common annotation values.

        The merge keeps an annotation only when both records agree on it, and
        used to store the left record's value object directly, so the merged
        record shared it with both parents.
        """
        other = SeqRecord(
            Seq("TTTT"),
            id="other",
            annotations={"keywords": ["a", "b"], "molecule_type": "DNA"},
        )
        combined = self.parent + other
        self.assertEqual(combined.annotations["keywords"], ["a", "b"])
        combined.annotations["keywords"].append("EVIL")
        self.assertEqual(self.parent.annotations["keywords"], ["a", "b"])
        self.assertEqual(other.annotations["keywords"], ["a", "b"])

    def test_upper_isolates_annotations(self):
        self._assert_isolated(self.parent.upper())

    def test_lower_isolates_annotations(self):
        self._assert_isolated(self.parent.lower())

    def _assert_letter_annotations_isolated(self, method):
        parent = SeqRecord(
            Seq("acgt"), letter_annotations={"phred_quality": [10, 20, 30, 40]}
        )
        derived = method(parent)
        derived.letter_annotations["phred_quality"][0] = 99
        self.assertEqual(
            parent.letter_annotations["phred_quality"],
            [10, 20, 30, 40],
            "mutating the derived record's phred_quality changed the parent's",
        )

    def test_upper_isolates_letter_annotations(self):
        self._assert_letter_annotations_isolated(SeqRecord.upper)

    def test_lower_isolates_letter_annotations(self):
        self._assert_letter_annotations_isolated(SeqRecord.lower)

    def test_uncopyable_letter_annotation_does_not_break_upper_lower(self):
        """A per-letter value that cannot be copied is shared, not raised over."""
        view = memoryview(bytearray(4))
        rec = SeqRecord(Seq("acgt"), letter_annotations={"q": view})
        self.assertIs(rec.upper().letter_annotations["q"], view)
        self.assertIs(rec.lower().letter_annotations["q"], view)

    def test_reverse_complement_isolates_annotations(self):
        self._assert_isolated(self.parent.reverse_complement(annotations=True))

    def test_translate_isolates_annotations(self):
        coding = SeqRecord(
            Seq("ATGGTGTAA"),
            id="coding",
            annotations={"keywords": ["a", "b"], "molecule_type": "DNA"},
        )
        derived = coding.translate(annotations=True)
        derived.annotations["keywords"].append("EVIL")
        self.assertEqual(coding.annotations["keywords"], ["a", "b"])

    def test_uncopyable_annotation_value_does_not_break_derivation(self):
        """A value that cannot be deep-copied must not stop a record deriving.

        ``SeqRecord`` only requires annotations to be a dict, so a value such
        as an open file handle is legal. Deep-copying it raises; the helper
        falls back to sharing it, exactly as the old shallow copy did, rather
        than turning a previously working ``upper()`` into an error.
        """
        with open(__file__) as handle:
            rec = SeqRecord(Seq("ACGT"), annotations={"source": handle})
            derived = rec.upper()
            self.assertIs(derived.annotations["source"], handle)

    def test_concatenate_letter_annotation_typeerror_names_the_key(self):
        """A failed per-letter concatenation reports the key and types."""
        left = SeqRecord(Seq("AC"), letter_annotations={"q": [1, 2]})
        right = SeqRecord(Seq("GT"), letter_annotations={"q": "xy"})
        with self.assertRaisesRegex(TypeError, "per-letter annotation 'q'"):
            left + right

    def test_nested_containers_and_immutables_isolation(self):
        """Nested dicts, lists, and tuples are deep-copied while immutables are preserved."""
        raw_bytes = b"abc"
        annotations = {
            "str": "DNA",
            "int": 42,
            "float": 3.14,
            "bytes": raw_bytes,
            "bool": True,
            "none": None,
            "nested_dict": {"outer": {"inner": ["x", "y"]}},
            "tuple_with_list": (["a"], ("b", [1, 2])),
            "empty_tuple": (),
        }
        rec = SeqRecord(Seq("ACGT"), annotations=annotations)
        derived = rec.lower()

        # Immutables preserved
        self.assertEqual(derived.annotations["str"], "DNA")
        self.assertEqual(derived.annotations["int"], 42)
        self.assertEqual(derived.annotations["float"], 3.14)
        self.assertIs(derived.annotations["bytes"], raw_bytes)
        self.assertIs(derived.annotations["bool"], True)
        self.assertIsNone(derived.annotations["none"])
        self.assertEqual(derived.annotations["empty_tuple"], ())

        # Nested mutable containers isolated
        derived.annotations["nested_dict"]["outer"]["inner"].append("EVIL")
        derived.annotations["nested_dict"]["outer"]["new_key"] = "EVIL"
        self.assertEqual(
            rec.annotations["nested_dict"], {"outer": {"inner": ["x", "y"]}}
        )

        derived.annotations["tuple_with_list"][0].append("EVIL")
        derived.annotations["tuple_with_list"][1][1].append(99)
        self.assertEqual(rec.annotations["tuple_with_list"], (["a"], ("b", [1, 2])))

    def test_custom_objects_and_references_isolation(self):
        """Custom objects like Reference and SeqFeature are deep-copied."""
        ref = Reference()
        ref.authors = "Author A"
        ref.title = "Title A"
        feat = SeqFeature(SimpleLocation(0, 4), type="gene", qualifiers={"note": ["a"]})
        rec = SeqRecord(
            Seq("ACGT"),
            annotations={
                "references": [ref],
                "top_ref": ref,
                "feat": feat,
            },
        )
        derived = rec.lower()

        derived.annotations["references"][0].title = "MUTATED"
        self.assertEqual(ref.title, "Title A")

        derived.annotations["top_ref"].authors = "MUTATED"
        self.assertEqual(ref.authors, "Author A")

        derived.annotations["feat"].qualifiers["note"].append("MUTATED")
        self.assertEqual(feat.qualifiers["note"], ["a"])

    def test_cyclic_annotation_structures(self):
        """Cyclic lists and dicts fall back cleanly to copy.deepcopy without RecursionError."""
        cyclic_list: list = []
        cyclic_list.append(cyclic_list)

        cyclic_dict: dict = {}
        cyclic_dict["self"] = cyclic_dict

        mutual_list: list = []
        mutual_dict: dict = {"list": mutual_list}
        mutual_list.append(mutual_dict)

        rec = SeqRecord(
            Seq("ACGT"),
            annotations={
                "clist": cyclic_list,
                "cdict": cyclic_dict,
                "mutual": mutual_list,
            },
        )
        derived = rec.upper()

        copied_list = derived.annotations["clist"]
        self.assertIsNot(copied_list, cyclic_list)
        self.assertIs(copied_list[0], copied_list)

        copied_dict = derived.annotations["cdict"]
        self.assertIsNot(copied_dict, cyclic_dict)
        self.assertIs(copied_dict["self"], copied_dict)

        copied_mutual = derived.annotations["mutual"]
        self.assertIsNot(copied_mutual, mutual_list)
        self.assertIsNot(copied_mutual[0], mutual_dict)
        self.assertIs(copied_mutual[0]["list"], copied_mutual)

    def test_deeply_nested_annotations_beyond_fast_depth(self):
        """Containers nested deeper than the fast-copy depth limit still deep-copy."""
        inner = ["leaf"]
        nested: object = inner
        for _ in range(25):
            nested = [nested]

        rec = SeqRecord(Seq("ACGT"), annotations={"deep": nested})
        derived = rec.lower()

        cur = derived.annotations["deep"]
        for _ in range(25):
            cur = cur[0]
        cur.append("EVIL")
        self.assertEqual(inner, ["leaf"])

    def test_subclasses_of_builtins_in_annotations(self):
        """Subclasses of str/list/dict are not misclassified by the fast path."""

        class TaggedStr(str):
            def __new__(cls, value, meta=None):
                obj = super().__new__(cls, value)
                obj.meta = [] if meta is None else meta
                return obj

        class TaggedList(list):
            def __init__(self, items=(), tag=None):
                super().__init__(items)
                self.tag = [] if tag is None else tag

        class TaggedDict(dict):
            def __init__(self, data=(), tag=None):
                super().__init__(data)
                self.tag = [] if tag is None else tag

        tstr = TaggedStr("hello", ["orig"])
        tlist = TaggedList(["a"], ["orig"])
        tdict = TaggedDict({"k": "v"}, ["orig"])

        rec = SeqRecord(
            Seq("ACGT"),
            annotations={"tstr": tstr, "tlist": tlist, "tdict": tdict},
        )
        derived = rec.lower()

        self.assertIsInstance(derived.annotations["tstr"], TaggedStr)
        derived.annotations["tstr"].meta.append("EVIL")
        self.assertEqual(tstr.meta, ["orig"])

        self.assertIsInstance(derived.annotations["tlist"], TaggedList)
        derived.annotations["tlist"].append("EVIL")
        derived.annotations["tlist"].tag.append("EVIL")
        self.assertEqual(list(tlist), ["a"])
        self.assertEqual(tlist.tag, ["orig"])

        self.assertIsInstance(derived.annotations["tdict"], TaggedDict)
        derived.annotations["tdict"]["k2"] = "EVIL"
        derived.annotations["tdict"].tag.append("EVIL")
        self.assertEqual(dict(tdict), {"k": "v"})
        self.assertEqual(tdict.tag, ["orig"])

    def test_uncopyable_value_nested_in_container(self):
        """An uncopyable object inside a list falls back without raising."""
        with open(__file__) as handle:
            nested = [handle]
            rec = SeqRecord(Seq("ACGT"), annotations={"handles": nested})
            derived = rec.upper()
            self.assertIs(derived.annotations["handles"], nested)

    def test_slice_plain_and_subclass_seqrecord(self):
        """Slicing a plain SeqRecord or a custom subclass preserves type and data."""

        class CustomSeqRecord(SeqRecord):
            pass

        rec = SeqRecord(
            Seq("ACGTACGT"),
            id="plain",
            annotations={"molecule_type": "DNA"},
        )
        sliced = rec[2:6]
        self.assertIs(type(sliced), SeqRecord)
        self.assertEqual(str(sliced.seq), "GTAC")
        self.assertEqual(sliced.annotations, {"molecule_type": "DNA"})
        self.assertEqual(rec[0], "A")

        sub = CustomSeqRecord(
            Seq("ACGTACGT"),
            id="sub",
            letter_annotations={"phred_quality": [1, 2, 3, 4, 5, 6, 7, 8]},
        )
        sub_sliced = sub[1:5]
        self.assertIs(type(sub_sliced), CustomSeqRecord)
        self.assertEqual(str(sub_sliced.seq), "CGTA")
        self.assertEqual(sub_sliced.letter_annotations["phred_quality"], [2, 3, 4, 5])

    def test_shared_containers_stay_shared(self):
        """A list or dict used twice in one value is copied once, as deepcopy does."""
        inner = [1]
        inner_dict = {"k": [1]}
        rec = SeqRecord(
            Seq("ACGT"),
            annotations={
                "list": [inner, inner],
                "dict": {"x": inner_dict, "y": inner_dict},
                "tuple": ([inner], inner),
            },
        )
        derived = rec.lower()

        copied = derived.annotations["list"]
        self.assertIsNot(copied[0], inner)
        self.assertIs(copied[0], copied[1])
        copied[0].append(2)
        self.assertEqual(copied, [[1, 2], [1, 2]])
        self.assertEqual(inner, [1])

        copied = derived.annotations["dict"]
        self.assertIsNot(copied["x"], inner_dict)
        self.assertIs(copied["x"], copied["y"])

        copied = derived.annotations["tuple"]
        self.assertIsNot(copied[1], inner)
        self.assertIs(copied[0][0], copied[1])

    def test_tuple_of_immutables_is_not_rebuilt(self):
        """As with deepcopy, a tuple of immutable values is returned as itself."""
        value = ("a", ("b", 1), None)
        rec = SeqRecord(Seq("ACGT"), annotations={"t": value, "in_list": [value]})
        derived = rec.lower()
        self.assertIs(derived.annotations["t"], value)
        self.assertIs(derived.annotations["in_list"][0], value)

    def test_slice_uses_overridden_letter_annotations_property(self):
        """Slicing a subclass reads its letter_annotations property."""

        class LazyRecord(SeqRecord):
            source = False

            @property
            def letter_annotations(self):
                if self._per_letter_annotations is None and self.source:
                    self._per_letter_annotations = {"q": [7] * len(self)}
                return SeqRecord.letter_annotations.fget(self)

            @letter_annotations.setter
            def letter_annotations(self, value):
                SeqRecord.letter_annotations.fset(self, value)

        rec = LazyRecord(Seq("ACGT"))
        rec.source = True
        rec._per_letter_annotations = None
        self.assertEqual(dict(rec[1:3].letter_annotations), {"q": [7, 7]})

    def test_slice_uses_falsey_letter_annotations_from_subclass(self):
        """A subclass mapping that is falsey but has items is still sliced."""

        class FalseyView:
            def __init__(self, data):
                self.data = data

            def __bool__(self):
                return False

            def items(self):
                return self.data.items()

            def __setitem__(self, key, value):
                self.data[key] = value

        class ViewRecord(SeqRecord):
            @property
            def letter_annotations(self):
                return FalseyView(SeqRecord.letter_annotations.fget(self))

            @letter_annotations.setter
            def letter_annotations(self, value):
                SeqRecord.letter_annotations.fset(self, value)

        rec = ViewRecord(Seq("ACGT"), letter_annotations={"q": [1, 2, 3, 4]})
        self.assertEqual(rec[1:3].letter_annotations.data, {"q": [2, 3]})

    def test_annotation_with_unhashable_metaclass(self):
        """A value whose class cannot be hashed does not break copying."""

        class Meta(type):
            __hash__ = None  # type: ignore[assignment]

        class Odd(metaclass=Meta):
            pass

        odd = Odd()
        rec = SeqRecord(Seq("ACGT"), annotations={"odd": odd, "odds": [1, odd]})
        derived = rec.lower()
        self.assertIs(type(derived.annotations["odd"]), Odd)
        # A plain first item sends the list down the recursive fast path
        self.assertIs(type(derived.annotations["odds"][1]), Odd)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
