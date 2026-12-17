# Copyright 2007-2016,2020 by Peter Cock.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for SeqIO module."""

import copy
import gzip
import os
import subprocess
import sys
import unittest
import warnings
from contextlib import ExitStack
from io import BytesIO
from io import StringIO
from shutil import rmtree
from tempfile import mkdtemp
from tempfile import NamedTemporaryFile
from unittest import mock

import support

from Bio import AlignIO
from Bio import BiopythonParserWarning
from Bio import BiopythonWarning
from Bio import SeqIO
from Bio import StreamModeError
from Bio.Align import MultipleSeqAlignment
from Bio.AlignIO import PhylipIO
from Bio.PDB.PDBExceptions import PDBConstructionWarning
from Bio.Seq import Seq
from Bio.Seq import UndefinedSequenceError
from Bio.SeqIO.Interfaces import SequenceIterator
from Bio.SeqIO.Interfaces import SequenceWriter
from Bio.SeqRecord import SeqRecord

# TODO - Check that desired warnings are issued. Used to do that by capturing
# warnings to stdout and verifying via the print-and-compare check. However,
# there was some frustrating cross-platform inconsistency I couldn't resolve.

possible_unknown_seq_formats = {"embl", "genbank", "gb", "imgt", "qual", "gfa1", "gfa2"}

# List of formats including alignment only file formats we can read AND write.
# The list is initially hard coded to preserve the original order of the unit
# test output, with any new formats added since appended to the end.
test_write_read_alignment_formats = [
    "fasta",
    "clustal",
    "phylip",
    "stockholm",
    "phylip-relaxed",
]
for format in sorted(SeqIO._FormatToWriter):
    if format not in test_write_read_alignment_formats:
        test_write_read_alignment_formats.append(format)
for format in sorted(AlignIO._FormatToWriter):
    if format not in test_write_read_alignment_formats:
        test_write_read_alignment_formats.append(format)
test_write_read_alignment_formats.remove("gb")  # an alias for genbank
test_write_read_alignment_formats.remove("fastq-sanger")  # an alias for fastq


class SeqIOTestBaseClass(unittest.TestCase):
    """Base class for Bio.SeqIO unit tests."""

    modes = {}

    @classmethod
    def get_mode(cls, fmt):
        """Determine if file mode should be text ("t") or binary ("b") based on format."""
        mode = cls.modes.get(fmt)
        if mode is not None:
            return mode
        for mode, stream in (("t", StringIO()), ("b", BytesIO())):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                try:
                    SeqIO.read(stream, fmt)
                except StreamModeError:
                    continue
                except ValueError as exception:
                    # If the mode is correct, then SeqIO.read will complain
                    # that the stream is empty,
                    if str(exception) in ("Empty file.", "No records found in handle"):
                        cls.modes[fmt] = mode
                        return mode
                    # Some other ValueEror was caught
                    raise
        raise RuntimeError(f"Failed to find file mode for {fmt}")

    def compare_record(self, old, new, *args, msg=None, **kwargs):
        """Compare old SeqRecord to new SeqRecord."""
        self.assertEqual(old.id, new.id, msg=msg)
        self.assertTrue(
            old.description == new.description
            or (old.id + " " + old.description).strip() == new.description
            or new.description == "<unknown description>"
            or new.description == "",
            msg=f"'{old.description}' vs '{new.description}' ",
        )
        self.assertEqual(len(old.seq), len(new.seq))
        if len(old.seq) == 0:
            return
        try:
            bytes(old.seq)
            bytes(new.seq)
        except UndefinedSequenceError:
            return
        else:
            if len(old.seq) < 200:
                err_msg = f"'{old.seq}' vs '{new.seq}'"
            else:
                err_msg = f"'{old.seq[:100]}...' vs '{new.seq[:100]}...'"
            if msg is not None:
                err_msg = f"{msg}: {err_msg}"
            self.assertEqual(old.seq, new.seq, msg=err_msg)

    def compare_records(self, old_list, new_list, *args, **kwargs):
        """Check if two lists of SeqRecords are equal."""
        self.assertEqual(len(old_list), len(new_list))
        for old, new in zip(old_list, new_list):
            self.compare_record(old, new, *args, **kwargs)


class SeqIOConverterTestBaseClass(SeqIOTestBaseClass):
    """Base class for testing SeqIO.convert."""

    formats = tuple(SeqIO._converter.keys())

    def check_conversion(self, filename, in_format, out_format):
        """Test format conversion by SeqIO.write/SeqIO.parse and SeqIO.convert."""
        msg = f"Convert {filename} from {in_format} to {out_format}"
        records = list(SeqIO.parse(filename, in_format))
        # Write it out...
        handle = StringIO()
        with warnings.catch_warnings():
            SeqIO.write(records, handle, out_format)
        handle.seek(0)
        # Now load it back and check it agrees,
        records2 = list(SeqIO.parse(handle, out_format))
        self.assertEqual(len(records), len(records2), msg=msg)
        for record1, record2 in zip(records, records2):
            self.compare_record(record1, record2, msg=msg)
        # Finally, use the convert function, and check that agrees:
        handle2 = StringIO()
        with warnings.catch_warnings():
            SeqIO.convert(filename, in_format, handle2, out_format)
        # We could re-parse this, but it is simpler and stricter:
        self.assertEqual(handle.getvalue(), handle2.getvalue(), msg=msg)

    def failure_check(self, filename, in_format, out_format):
        """Test if SeqIO.convert raises the correct ValueError on broken files."""
        msg = "Confirm failure detection converting %s from %s to %s" % (
            filename,
            in_format,
            out_format,
        )
        # We want the SAME error message from parse/write as convert!
        with self.assertRaises(ValueError, msg=msg) as cm:
            records = list(SeqIO.parse(filename, in_format))
            self.write_records(records, out_format)
        err1 = str(cm.exception)
        # Now do the conversion...
        with self.assertRaises(ValueError, msg=msg) as cm:
            handle = StringIO()
            SeqIO.convert(filename, in_format, handle, out_format)
        err2 = str(cm.exception)
        # Verify that parse/write and convert give the same failure
        err_msg = f"{msg}: parse/write and convert gave different failures"
        self.assertEqual(err1, err2, msg=err_msg)


class ForwardOnlyHandle:
    """Mimic a network handle without seek and tell methods etc."""

    def __init__(self, handle):
        """Initialize the class."""
        self._handle = handle

    def __iter__(self):
        """Iterate."""
        return iter(self._handle)

    def __next__(self):
        """Get the next line."""
        return next(self._handle)

    def read(self, length=None):
        if length is None:
            return self._handle.read()
        else:
            return self._handle.read(length)

    def readline(self):
        return self._handle.readline()

    def readlines(self):
        return self._handle.readlines()

    def close(self):
        return self._handle.close()


def col_summary(col_text):
    if len(col_text) < 65:
        return col_text
    else:
        return col_text[:60] + "..." + col_text[-5:]


def alignment_summary(alignment, index=" "):
    """Return a concise summary of an Alignment object as a string."""
    answer = []
    alignment_len = alignment.get_alignment_length()
    rec_count = len(alignment)
    for i in range(min(5, alignment_len)):
        answer.append(index + col_summary(alignment[:, i]) + " alignment column %i" % i)
    if alignment_len > 5:
        i = alignment_len - 1
        answer.append(index + col_summary("|" * rec_count) + " ...")
        answer.append(index + col_summary(alignment[:, i]) + " alignment column %i" % i)
    return "\n".join(answer)


class TestZipped(unittest.TestCase):
    """Test parsing gzip compressed files in various formats."""

    def test_gzip_fastq(self):
        """Testing FASTQ with gzip."""
        with gzip.open(support.DATA / "Quality" / "example.fastq.gz", "rt") as handle:
            self.assertEqual(3, len(list(SeqIO.parse(handle, "fastq"))))
        with gzip.open(support.DATA / "Quality" / "example.fastq.gz") as handle:
            with self.assertRaisesRegex(
                ValueError, "Fastq files must be opened in text mode"
            ):
                list(SeqIO.parse(handle, "fastq"))

    def test_gzip_fasta(self):
        """Testing FASTA with gzip."""
        with gzip.open(support.DATA / "Fasta" / "flowers.pro.gz", "rt") as handle:
            self.assertEqual(3, len(list(SeqIO.parse(handle, "fasta"))))
        with gzip.open(support.DATA / "Fasta" / "flowers.pro.gz") as handle:
            with self.assertRaisesRegex(
                ValueError, "Fasta files must be opened in text mode"
            ):
                list(SeqIO.parse(handle, "fasta"))

    def test_gzip_genbank(self):
        """Testing GenBank with gzip."""
        # BGZG files are still GZIP files
        with gzip.open(support.DATA / "GenBank" / "cor6_6.gb.bgz", "rt") as handle:
            self.assertEqual(6, len(list(SeqIO.parse(handle, "gb"))))
        with gzip.open(support.DATA / "GenBank" / "cor6_6.gb.bgz") as handle:
            with self.assertRaisesRegex(
                ValueError, "GenBank files must be opened in text mode."
            ):
                list(SeqIO.parse(handle, "gb"))


class TestSeqIO(SeqIOTestBaseClass):
    def setUp(self):
        self.addTypeEqualityFunc(SeqRecord, self.compare_record)

    def compare_record(self, record_one, record_two, msg=None):
        """Attempt strict SeqRecord comparison."""
        self.assertIsInstance(record_one, SeqRecord, msg=msg)
        self.assertIsInstance(record_two, SeqRecord, msg=msg)
        self.assertIsNotNone(record_one.seq, msg=msg)
        self.assertIsNotNone(record_two.seq, msg=msg)
        self.assertEqual(record_one.id, record_two.id, msg=msg)
        self.assertEqual(record_one.name, record_two.name, msg=msg)
        self.assertEqual(record_one.description, record_two.description, msg=msg)
        self.assertEqual(len(record_one), len(record_two), msg=msg)
        seq_one = record_one.seq
        try:
            bytes(seq_one)
        except UndefinedSequenceError:
            seq_one = None
        seq_two = record_two.seq
        try:
            bytes(seq_two)
        except UndefinedSequenceError:
            seq_two = None
        self.assertEqual(seq_one, seq_two, msg=msg)
        # TODO - check features and annotation (see code for BioSQL tests)
        for key in set(record_one.letter_annotations).intersection(
            record_two.letter_annotations
        ):
            self.assertEqual(
                record_one.letter_annotations[key],
                record_two.letter_annotations[key],
                msg=msg,
            )

    def check_simple_write_read(
        self, records, t_format, t_count, messages, molecule_types
    ):
        """Check can write/read given records.

        messages is dictionary of error messages keyed by output format.
        Set this to a non-dictionary to see the suggested value.

        molecule_types is a dictionary of molecule types keyed by output
        format, e.g. {"seqxml": "DNA"}
        """
        if not isinstance(messages, dict):
            debug = True
            messages = {}
        else:
            debug = False
        unequal_length = len({len(_) for _ in records}) != 1

        for fmt in test_write_read_alignment_formats:
            if fmt not in possible_unknown_seq_formats and len(records[0].seq) > 100:
                try:
                    bytes(records[0].seq)
                except UndefinedSequenceError:
                    # Skipping for speed.  Some of the unknown sequences are
                    # rather long, and it seems a bit pointless to record them.
                    continue
            # Set the molecule type if the source format does not define it
            # while the destination format does require it, or if the molecule
            # type defined by the source format is not compatible with the
            # molecule type required by the destination format.
            records1 = copy.deepcopy(records)
            molecule_type = molecule_types.get(fmt)
            if molecule_type is not None:
                for record in records1:
                    record.annotations["molecule_type"] = molecule_type

            for test_type in ("IO", "NamedTemporaryFile"):
                with ExitStack() as exit_stack:
                    # Going to write to a handle...
                    mode = self.get_mode(fmt)
                    if test_type == "IO":
                        if mode == "t":
                            handle = exit_stack.enter_context(StringIO())
                        elif mode == "b":
                            handle = exit_stack.enter_context(BytesIO())

                    elif test_type == "NamedTemporaryFile":
                        file_mode = "wb+"
                        encoding = None
                        if mode == "t":
                            encoding = "utf8"
                            file_mode = "w+"

                        handle = exit_stack.enter_context(
                            NamedTemporaryFile(mode=file_mode, encoding=encoding)
                        )

                    else:
                        self.fail(f"test type is not recognized: {test_type}")

                    if unequal_length and fmt in AlignIO._FormatToWriter:
                        msg = "Sequences must all be the same length"
                    elif fmt in messages:
                        msg = messages[fmt]
                    elif debug:
                        msg = True
                    else:
                        msg = None

                    if msg:
                        # Should fail.
                        if debug:
                            try:
                                SeqIO.write(
                                    sequences=records1, handle=handle, format=fmt
                                )
                            except (ValueError, TypeError) as e:
                                messages[fmt] = str(e)
                        else:
                            message = f"{t_format} -> {fmt}"
                            with self.assertRaises(Exception, msg=message) as cm:
                                with warnings.catch_warnings():
                                    # e.g. data loss
                                    warnings.simplefilter("ignore", BiopythonWarning)
                                    SeqIO.write(
                                        sequences=records1, handle=handle, format=fmt
                                    )
                            self.assertTrue(
                                isinstance(cm.exception, (ValueError, TypeError)),
                                msg=message,
                            )
                            self.assertEqual(str(cm.exception), msg, msg=message)

                        # Carry on to the next format:
                        continue

                    # Should pass...
                    with warnings.catch_warnings():
                        # e.g. data loss
                        warnings.simplefilter("ignore", BiopythonWarning)
                        c = SeqIO.write(sequences=records1, handle=handle, format=fmt)
                    self.assertEqual(c, len(records1))

                    handle.flush()
                    handle.seek(0)
                    # Now ready to read back from the handle...
                    try:
                        records2 = list(SeqIO.parse(handle=handle, format=fmt))
                    except ValueError as e:
                        # This is BAD.  We can't read our own output.
                        # I want to see the output when called from the test harness,
                        # run_tests.py (which can be funny about new lines on Windows)
                        handle.seek(0)
                        message = f"{e!s}\n\n{handle.read()!r}\n\n{records1!r}"
                        self.fail(message)

                    self.assertEqual(len(records2), t_count)
                    for r1, r2 in zip(records1, records2):
                        # Check the bare minimum (ID and sequence) as
                        # many formats can't store more than that.
                        self.assertEqual(len(r1), len(r2))
                        # Check the sequence
                        try:
                            bytes(r1.seq)
                        except UndefinedSequenceError:
                            self.assertRaises(UndefinedSequenceError, bytes, r2.seq)
                        else:
                            if fmt in ["gb", "genbank", "embl", "imgt"]:
                                # The GenBank/EMBL parsers will convert to upper case.
                                self.assertEqual(r1.seq.upper(), r2.seq)
                            elif fmt == "qual":
                                self.assertRaises(UndefinedSequenceError, bytes, r2.seq)
                            else:
                                self.assertEqual(r1.seq, r2.seq)
                        # Beware of different quirks and limitations in the
                        # valid character sets and the identifier lengths!
                        if fmt in ["phylip", "phylip-sequential"]:
                            self.assertEqual(
                                PhylipIO.sanitize_name(r1.id, 10),
                                r2.id,
                                f"'{r1.id}' vs '{r2.id}'",
                            )
                        elif fmt == "phylip-relaxed":
                            self.assertEqual(
                                PhylipIO.sanitize_name(r1.id),
                                r2.id,
                                f"'{r1.id}' vs '{r2.id}'",
                            )
                        elif fmt == "clustal":
                            self.assertEqual(
                                r1.id.replace(" ", "_")[:30],
                                r2.id,
                                f"'{r1.id}' vs '{r2.id}'",
                            )
                        elif fmt == "stockholm":
                            r1_id = r1.id.replace(" ", "_")
                            if "start" in r1.annotations and "end" in r1.annotations:
                                suffix = "/%d-%d" % (
                                    r1.annotations["start"],
                                    r1.annotations["end"],
                                )
                                if not r1_id.endswith(suffix):
                                    r1_id += suffix

                            self.assertEqual(r1_id, r2.id, f"'{r1.id}' vs '{r2.id}'")
                        elif fmt == "maf":
                            self.assertEqual(
                                r1.id.replace(" ", "_"),
                                r2.id,
                                f"'{r1.id}' vs '{r2.id}'",
                            )
                        elif fmt in ["fasta", "fasta-2line"]:
                            self.assertEqual(r1.id.split()[0], r2.id)
                        elif fmt == "nib":
                            self.assertEqual(r2.id, "<unknown id>")
                        else:
                            self.assertEqual(r1.id, r2.id, f"'{r1.id}' vs '{r2.id}'")

                    if len(records1) > 1:
                        # Try writing just one record (passing a SeqRecord, not a list)
                        if mode == "t":
                            handle = StringIO()
                        elif mode == "b":
                            handle = BytesIO()
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", BiopythonWarning)
                            SeqIO.write(records1[0], handle, fmt)
                            if mode == "t":
                                self.assertEqual(
                                    handle.getvalue(), records1[0].format(fmt)
                                )

        if debug:
            self.fail(
                f"Update {t_format} test to use this dict:\nmessages = {messages!r}"
            )

    def perform_test(
        self,
        t_format,
        t_alignment,
        t_filename,
        t_count,
        expected_ids,
        expected_names,
        expected_sequences,
        expected_lengths,
        expected_alignment,
        expected_messages,
        molecule_types=None,
    ):
        t_filename = support.DATA / t_filename
        mode = "r" + self.get_mode(t_format)
        with warnings.catch_warnings():
            # e.g. BiopythonParserWarning: Dropping bond qualifier in feature
            # location
            # e.g. First line is not a 'HEADER'; can't determine PDB ID
            warnings.simplefilter("ignore", BiopythonParserWarning)

            # e.g. WARNING: Chain C is discontinuous at line 2645
            warnings.simplefilter("ignore", PDBConstructionWarning)

            # Try as an iterator using handle
            with open(t_filename, mode) as h:
                records = list(SeqIO.parse(handle=h, format=t_format))
            self.assertEqual(
                len(records),
                t_count,
                "Found %i records but expected %i" % (len(records), t_count),
            )

            # Try using the iterator with a for loop, and a filename not handle
            records2 = []
            for record in SeqIO.parse(t_filename, format=t_format):
                records2.append(record)
            self.assertEqual(len(records2), t_count)

            # Try using the iterator with the next() method
            records3 = []
            with open(t_filename, mode) as h:
                seq_iterator = SeqIO.parse(handle=h, format=t_format)
                while True:
                    try:
                        record = next(seq_iterator)
                    except StopIteration:
                        break
                    self.assertIsNotNone(
                        record, "Should raise StopIteration, not return None"
                    )
                    records3.append(record)
            self.assertEqual(len(records3), t_count)

            # Try a mixture of next() and list (a torture test!)
            with open(t_filename, mode) as h:
                seq_iterator = SeqIO.parse(handle=h, format=t_format)
                try:
                    record = next(seq_iterator)
                except StopIteration:
                    record = None
                if record is not None:
                    records4 = [record]
                    records4.extend(list(seq_iterator))
                else:
                    records4 = []
            self.assertEqual(len(records4), t_count)

            # Try a mixture of next() and for loop (a torture test!)
            # with a forward-only-handle
            with open(t_filename, mode) as h:
                if t_format == "abi":
                    # Temporary hack
                    fh = h
                else:
                    fh = ForwardOnlyHandle(h)
                seq_iterator = SeqIO.parse(fh, format=t_format)
                try:
                    record = next(seq_iterator)
                except StopIteration:
                    record = None
                if record is not None:
                    records5 = [record]
                    for record in seq_iterator:
                        records5.append(record)
                else:
                    records5 = []
            self.assertEqual(len(records5), t_count)

            for i in range(t_count):
                record = records[i]

                # Check returned expected object type
                self.assertIsInstance(record, SeqRecord)
                if t_format in possible_unknown_seq_formats:
                    if not isinstance(record.seq, Seq):
                        self.failureException("Expected a Seq object")
                else:
                    self.assertIsInstance(record.seq, Seq)
                self.assertIsInstance(record.id, str)
                self.assertIsInstance(record.name, str)
                self.assertIsInstance(record.description, str)
                self.assertTrue(record.id)

                if "accessions" in record.annotations:
                    accs = record.annotations["accessions"]
                    # Check for blanks, or entries with leading/trailing spaces
                    for acc in accs:
                        self.assertTrue(acc, f"Bad accession in annotations: {acc!r}")
                        self.assertEqual(
                            acc, acc.strip(), f"Bad accession in annotations: {acc!r}"
                        )
                    self.assertEqual(
                        len(set(accs)),
                        len(accs),
                        f"Repeated accession in annotations: {accs!r}",
                    )
                for ref in record.dbxrefs:
                    self.assertTrue(ref, f"Bad cross reference in dbxrefs: {ref!r}")
                    self.assertEqual(
                        ref, ref.strip(), f"Bad cross reference in dbxrefs: {ref!r}"
                    )
                self.assertEqual(
                    len(set(record.dbxrefs)),
                    len(record.dbxrefs),
                    f"Repeated cross reference in dbxrefs: {record.dbxrefs!r}",
                )

                # Check the lists obtained by the different methods agree
                self.assertEqual(record, records2[i])
                self.assertEqual(record, records3[i])
                self.assertEqual(record, records4[i])
                self.assertEqual(record, records5[i])

                if i == t_count - 1:
                    i = -1
                if i < 3:
                    self.assertEqual(record.id, expected_ids[i])
                    self.assertEqual(record.name, expected_names[i])
                    seq = record.seq
                    length = len(seq)
                    if expected_sequences[i] is None:
                        self.assertRaises(UndefinedSequenceError, bytes, seq)
                    else:
                        if length > 50:
                            seq = str(seq[:40]) + "..." + str(seq[-7:])
                        self.assertEqual(seq, expected_sequences[i])
                    self.assertEqual(length, expected_lengths[i])

            # Check Bio.SeqIO.read(...)
            if t_count == 1:
                record = SeqIO.read(t_filename, format=t_format)
                self.assertIsInstance(record, SeqRecord)
            else:
                self.assertRaises(ValueError, SeqIO.read, t_filename, t_format)

            if t_alignment:
                alignment = MultipleSeqAlignment(
                    SeqIO.parse(handle=t_filename, format=t_format)
                )
                self.assertEqual(len(alignment), t_count)
                alignment_len = alignment.get_alignment_length()

                # Check the record order agrees, and double check the
                # sequence lengths all agree too.
                for i in range(t_count):
                    self.assertEqual(records[i], alignment[i])
                    self.assertEqual(len(records[i].seq), alignment_len)

                self.assertEqual(str(alignment_summary(alignment)), expected_alignment)

        # Some alignment file formats have magic characters which mean
        # use the letter in this position in the first sequence.
        # They should all have been converted by the parser, but if
        # not reversing the record order might expose an error.  Maybe.
        records.reverse()
        if molecule_types is None:
            molecule_types = {}
        self.check_simple_write_read(
            records, t_format, t_count, expected_messages, molecule_types
        )

    # fmt: off
    FORMAT_CASES = (
        ('test_sff1', 'sff', False, 'Roche/E3MFGYR02_random_10_reads.sff', 10, ['E3MFGYR02JWQ7T', 'E3MFGYR02JA6IL', 'E3MFGYR02JHD4H', 'E3MFGYR02F7Z7G'], 'ID', ['tcagGGTCTACATGTTGGTTAACCCGTACTGATTTGAATT...GGGCTTa', 'tcagTTTTTTTTGGAAAGGAAAACGGACGTACTCATAGAT...AAATGcc', 'tcagAAAGACAAGTGGTATCAACGCAGAGTGGCCATTACG...gagaacg', 'tcagAATCATCCACTTTTTAACGTTTTGTTTTGTTCATCT...nnnnnnn'], [265, 271, 310, 219], None, None, False, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, None),
        ('test_clustal1', 'clustal', True, 'Clustalw/clustalw.aln', 2, ['gi|4959044|gb|AAD34209.1|AF069', 'gi|671626|emb|CAA85685.1|'], 'UNK', ['MENSDSNDKGSDQSAAQRRSQMDRLDREEAFYQFVNNLSE...GNRESVV', '---------MSPQTETKASVGFKAGVKEYKLTYYTPEYET...PAMD---'], 601, ' M- alignment column 0\n E- alignment column 1\n N- alignment column 2\n S- alignment column 3\n D- alignment column 4\n || ...\n V- alignment column 600', 'gi|671626|emb|CAA85685.1|', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_clustal2', 'clustal', True, 'Clustalw/opuntia.aln', 7, ['gi|6273285|gb|AF191659.1|AF191', 'gi|6273284|gb|AF191658.1|AF191', 'gi|6273287|gb|AF191661.1|AF191', 'gi|6273291|gb|AF191665.1|AF191'], 'UNK', ['TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCG...TACCAGA', 'TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCG...TACCAGA', 'TATACATTAAAGAAGGGGGATGCGGATAAATGGAAAGGCG...TACCAGA', 'TATACATTAAAGGAGGGGGATGCGGATAAATGGAAAGGCG...TACCAGA'], 156, ' TTTTTTT alignment column 0\n AAAAAAA alignment column 1\n TTTTTTT alignment column 2\n AAAAAAA alignment column 3\n CCCCCCC alignment column 4\n ||||||| ...\n AAAAAAA alignment column 155', 'gi|6273291|gb|AF191665.1|AF191', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_clustal3', 'clustal', True, 'Clustalw/hedgehog.aln', 5, ['gi|167877390|gb|EDS40773.1|', 'gi|167234445|ref|NP_001107837.', 'gi|74100009|gb|AAZ99217.1|', 'gi|56122354|gb|AAV74328.1|'], 'UNK', ['MFNLVSGTGGSSCCHRRNCFANRKKFFTMLLIFLLYMVSQ...-------', '---------------------MRSASAAALLLAALLVVQA...-------', '-------------MPQR----SLRHQLGMILVFFLLVTSH...D------', '----------------------LAADDQGRLLYSDFLTFL...GMAVKSS'], 447, ' M---- alignment column 0\n F---- alignment column 1\n N---- alignment column 2\n L---- alignment column 3\n V---- alignment column 4\n ||||| ...\n ---SS alignment column 446', 'gi|56122354|gb|AAV74328.1|', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_clustal4', 'clustal', True, 'Clustalw/odd_consensus.aln', 2, ['AT3G20900.1-CDS', 'AT3G20900.1-SEQ'], 'UNK', ['----------------------------------------...AGAGTAG', 'ATGAACAAAGTAGCGAGGAAGAACAAAACATCAGGTGAAC...AGAGTAG'], 687, ' -A alignment column 0\n -T alignment column 1\n -G alignment column 2\n -A alignment column 3\n -A alignment column 4\n || ...\n GG alignment column 686', 'AT3G20900.1-SEQ', True, {'phylip': "Repeated name 'AT3G20900.' (originally 'AT3G20900.1-CDS'), possibly due to truncation", 'nib': 'More than one sequence found', 'xdna': 'More than one sequence found', 'phylip-sequential': "Repeated name 'AT3G20900.' (originally 'AT3G20900.1-CDS'), possibly due to truncation"}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta1', 'fasta', False, 'Fasta/lupine.nu', 1, ['gi|5049839|gb|AI730987.1|AI730987'], 'ID', ['GAAAATTCATTTTCTTTGGACTTTCTCTGAAATCCGAGTC...GGTTTTT'], [655], None, 'gi|5049839|gb|AI730987.1|AI730987', True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta2', 'fasta', False, 'Fasta/elderberry.nu', 1, ['gi|4218935|gb|AF074388.1|AF074388'], 'ID', ['ATGAAGTTAAGCACTCTTCTCATCTTATCTTTTCCTTTCC...GTCGTTT'], [2050], None, 'gi|4218935|gb|AF074388.1|AF074388', True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta3', 'fasta', False, 'Fasta/phlox.nu', 1, ['gi|5052071|gb|AF067555.1|AF067555'], 'ID', ['TCGAAACCTGCCTAGCAGAACGACCCGCGAACTTGTATTC...CACGACC'], [623], None, 'gi|5052071|gb|AF067555.1|AF067555', True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta4', 'fasta', False, 'Fasta/centaurea.nu', 1, ['gi|4104054|gb|AH007193.1|SEG_CVIGS'], 'ID', ['CCTGTCACTTAACTTTTTGTTCATAAGGTATATATGGGGG...GTTAGAG'], [1002], None, 'gi|4104054|gb|AH007193.1|SEG_CVIGS', True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta5', 'fasta', False, 'Fasta/wisteria.nu', 1, ['gi|5817701|gb|AF142731.1|AF142731'], 'ID', ['GCTCCATTTTTTACACATTTCTATGAACTAATTGGTTCAT...ATGATGA'], [2551], None, 'gi|5817701|gb|AF142731.1|AF142731', True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta6', 'fasta', False, 'Fasta/sweetpea.nu', 1, ['gi|3176602|gb|U78617.1|LOU78617'], 'ID', ['CAGGCTGCGCGGTTTCTATTTATGAAGAACAAGGTCCGTA...GTTTGTT'], [309], None, 'gi|3176602|gb|U78617.1|LOU78617', True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta7', 'fasta', False, 'Fasta/lavender.nu', 1, ['gi|5690369|gb|AF158246.1|AF158246'], 'ID', ['GGCTCTTAAGTCATGTCTAGGCAGGTGTGCACAAGTTTAG...GTAGGTG'], [550], None, 'gi|5690369|gb|AF158246.1|AF158246', True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta8', 'fasta', False, 'Fasta/aster.pro', 1, ['gi|3298468|dbj|BAA31520.1|'], 'ID', ['GGHVNPAVTFGAFVGGNITLLRGIVYIIAQLLGSTVACLL...FIVGANI'], [107], None, 'gi|3298468|dbj|BAA31520.1|', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_fasta9', 'fasta', False, 'Fasta/aster_no_wrap.pro', 1, ['gi|3298468|dbj|BAA31520.1|'], 'ID', ['GGHVNPAVTFGAFVGGNITLLRGIVYIIAQLLGSTVACLL...FIVGANI'], [107], None, 'gi|3298468|dbj|BAA31520.1|', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_fasta_2line1', 'fasta-2line', False, 'Fasta/aster_no_wrap.pro', 1, ['gi|3298468|dbj|BAA31520.1|'], 'ID', ['GGHVNPAVTFGAFVGGNITLLRGIVYIIAQLLGSTVACLL...FIVGANI'], [107], None, 'gi|3298468|dbj|BAA31520.1|', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_fasta10', 'fasta', False, 'Fasta/loveliesbleeding.pro', 1, ['gi|2781234|pdb|1JLY|B'], 'ID', ['XAGLPVIMCLKSNNHQKYLRYQSDNIQQYGLLQFSADKIL...IELGQNN'], [304], None, 'gi|2781234|pdb|1JLY|B', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_fasta11', 'fasta', False, 'Fasta/rose.pro', 1, ['gi|4959044|gb|AAD34209.1|AF069992_1'], 'ID', ['MENSDSNDKGSDQSAAQRRSQMDRLDREEAFYQFVNNLSE...GNRESVV'], [600], None, 'gi|4959044|gb|AAD34209.1|AF069992_1', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_fasta12', 'fasta', False, 'Fasta/rosemary.pro', 1, ['gi|671626|emb|CAA85685.1|'], 'ID', ['MSPQTETKASVGFKAGVKEYKLTYYTPEYETKDTDILAAF...FEFPAMD'], [473], None, 'gi|671626|emb|CAA85685.1|', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_fasta13', 'fasta', False, 'Fasta/f001', 1, ['gi|3318709|pdb|1A91|'], 'ID', ['MENLNMDLLYMAAAVMMGLAAIGAAIGIGILGGKFLEGAA...YVMFAVA'], [79], None, 'gi|3318709|pdb|1A91|', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_fasta14', 'fasta', False, 'Fasta/f002', 3, ['gi|1348912|gb|G26680|G26680', 'gi|1348917|gb|G26685|G26685', 'gi|1592936|gb|G29385|G29385'], 'ID', ['CGGACCAGACGGACACAGGGAGAAGCTAGTTTCTTTCATG...GGTTTNA', 'CGGAGCCAGCGAGCATATGCTGCATGAGGACCTTTCTATC...NNNGAAA', 'GATCAAATCTGCACTGTGTCTACATATAGGAAAGGTCCTG...NTTTTTT'], [633, 413, 471], None, 'gi|1592936|gb|G29385|G29385', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta15', 'fasta', False, 'Fasta/fa01', 2, ['AK1H_ECOLI/1-378', 'AKH_HAEIN/1-382'], 'ID', ['CPDSINAALICRGEKMSIAIMAGVLEARGH-N--VTVIDP...INIVAIA', '-----------------VEDAVKATIDCRGEKLSIAMMKA...SALAQAN'], [378, 382], None, 'AKH_HAEIN/1-382', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein'}),
        ('test_fasta16', 'fasta', False, 'GenBank/NC_005816.fna', 1, ['gi|45478711|ref|NC_005816.1|'], 'ID', ['TGTAACGAACGGTGCAATAGTGATCCACACCCAACGCCTG...ACCCCTG'], [9609], None, 'gi|45478711|ref|NC_005816.1|', True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta17', 'fasta', False, 'GenBank/NC_005816.ffn', 10, ['ref|NC_005816.1|:87-1109', 'ref|NC_005816.1|:1106-1888', 'ref|NC_005816.1|:2925-3119', 'ref|NC_005816.1|:c8360-8088'], 'ID', ['ATGGTCACTTTTGAGACAGTTATGGAAATTAAAATCCTGC...GGCGTGA', 'GTGATGATGGAACTGCAACATCAACGACTGATGGCGCTCG...TGAGTAA', 'GTGAACAAACAACAACAAACTGCGCTGAATATGGCGCGAT...AACATAA', 'TTGGCTGATTTGAAAAAGCTACAGGTTTACGGACCTGAGT...CAAGTAA'], [1023, 783, 195, 273], None, 'ref|NC_005816.1|:c8360-8088', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta18', 'fasta', False, 'GenBank/NC_005816.faa', 10, ['gi|45478712|ref|NP_995567.1|', 'gi|45478713|ref|NP_995568.1|', 'gi|45478714|ref|NP_995569.1|', 'gi|45478721|ref|NP_995576.1|'], 'ID', ['MVTFETVMEIKILHKQGMSSRAIARELGISRNTVKRYLQA...SFCRGVA', 'MMMELQHQRLMALAGQLQLESLISAAPALSQQAVDQEWSY...IAEANPE', 'MNKQQQTALNMARFIRSQSLILLEKLDALDADEQAAMCER...AESETGT', 'MADLKKLQVYGPELPRPYADTVKGSRYKNMKELRVQFSGR...LNTLESK'], [340, 260, 64, 90], None, 'gi|45478721|ref|NP_995576.1|', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_fasta19', 'fasta', False, 'GenBank/NC_000932.faa', 85, ['gi|7525080|ref|NP_051037.1|', 'gi|7525013|ref|NP_051039.1|', 'gi|126022795|ref|NP_051040.2|', 'gi|7525099|ref|NP_051123.1|'], 'ID', ['MPTIKQLIRNTRQPIRNVTKSPALRGCPQRRGTCTRVYTI...YGVKKPK', 'MTAILERRESESLWGRFCNWITSTENRLYIGWFGVLMIPT...EAPSTNG', 'MDKFQGYLEFDGARQQSFLYPLFFREYIYVLAYDHGLNRL...NDLVNHE', 'MAIHLYKTSTPSTRNGAVDSQVKSNPRNNLICGQHHCGKG...ILRRRSK'], [123, 353, 504, 274], None, 'gi|7525099|ref|NP_051123.1|', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_tab1', 'tab', False, 'GenBank/NC_005816.tsv', 10, ['gi|45478712|ref|NP_995567.1|', 'gi|45478713|ref|NP_995568.1|', 'gi|45478714|ref|NP_995569.1|', 'gi|45478721|ref|NP_995576.1|'], 'ID', ['MVTFETVMEIKILHKQGMSSRAIARELGISRNTVKRYLQA...SFCRGVA', 'MMMELQHQRLMALAGQLQLESLISAAPALSQQAVDQEWSY...IAEANPE', 'MNKQQQTALNMARFIRSQSLILLEKLDALDADEQAAMCER...AESETGT', 'MADLKKLQVYGPELPRPYADTVKGSRYKNMKELRVQFSGR...LNTLESK'], [340, 260, 64, 90], None, 'gi|45478721|ref|NP_995576.1|', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_fasta20', 'fasta', False, 'GFF/NC_001802.fna', 1, ['gi|9629357|ref|NC_001802.1|'], 'ID', ['GGTCTCTCTGGTTAGACCAGATCTGAGCCTGGGAGCTCTC...GTGCTTC'], [9181], None, 'gi|9629357|ref|NC_001802.1|', True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta21', 'fasta', False, 'GFF/NC_001802lc.fna', 1, ['gi|9629357|ref|nc_001802.1|'], 'ID', ['ggtctctctggttagaccagatctgagcctgggagctctc...gtgcttc'], [9181], None, 'gi|9629357|ref|nc_001802.1|', True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta22', 'fasta', True, 'GFF/multi.fna', 3, ['test1', 'test2', 'test3'], 'ID', ['ACGTCGCG', 'GGGGCCCC', 'AAACACAC'], 8, ' AGA alignment column 0\n CGA alignment column 1\n GGA alignment column 2\n TGC alignment column 3\n CCA alignment column 4\n ||| ...\n GCC alignment column 7', 'test3', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fasta23', 'fasta', False, 'Registry/seqs.fasta', 2, ['gi|1348916|gb|G26684|G26684', 'gi|129628|sp|P07175|PARA_AGRTU'], 'ID', ['GATCCCTACCCTTNCCGTTGGTCTCTNTCGCTGACTCGAG...TTATTTC', 'MPVVVVASSKGGAGKSTTAVVLGTELAHKGVPVTMLDCDP...KLTEALR'], [285, 222], None, 'gi|129628|sp|P07175|PARA_AGRTU', True, {'embl': 'missing molecule_type in annotations', 'genbank': 'missing molecule_type in annotations', 'imgt': 'missing molecule_type in annotations', 'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'seqxml': 'molecule_type is not defined', 'xdna': 'More than one sequence found'}, None),
        ('test_gfa1', 'gfa1', False, 'GFA/seq.gfa', 8, ['MTh0', 'MTh4001', 'MTo3426', 'MTh4502', 'MTo8961', 'MTh9505', 'MTh13014', 'MTh13516'], 'ID', ['GATCACAGGTCTATCACCCTATTAACCACTCACGGGAGCT...ACATTAT', 'TATAATAAACACCCTCACCACTACAATCTTCCTAGGAACA...CTACTCT', 'GGGGTAAATGATGGGTTGGGCCAAGGGGTTAATTAGTACG...TATTAAG', 'ACCATCTTTGCAGGCACACTCATCACAGCGCTAAGCTCGC...TCTGAGC', 'ATTCTACCACTCCAGCCTAGCCCCCACCCCTCAACTTGGA...TATAAAC', 'CTTTTACCACTCCAGCCTAGCCCCTACCCCCCAATTAGGA...AGCCCAA', 'TTAGGTCTCCACCCCTGACTCCCCTCAGCCATAGAAGGCC...AAAGACC', 'ACATCATCGAAACCGCAAACATATCATACACAAACGCCTG...CACGATG'], [4001, 501, 501, 5003, 502, 3509, 502, 3053], None, 'MTh13516', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_nexus1', 'nexus', True, 'Nexus/test_Nexus_input.nex', 9, ['t1', 't2 the name', "isn'that [a] strange name?", 't9'], 'ID', ['A-C-G-Tc-gtgtgtgctct-t-t------ac-gtgtgtgctct-t-t', 'A-C-GcTc-gtg-----tct-t-t----acac-gtg-----tct-t-t', 'A-CcGcTc-gtgtgtgct--------acacac-gtgtgtgct------', 'cccccccc-cccccccccccNc-ccccccccc-cccccccccccNc-c'], 48, ' AAAAAAAAc alignment column 0\n -----c?tc alignment column 1\n CCCCCCCCc alignment column 2\n --c-?a-tc alignment column 3\n GGGGGGGGc alignment column 4\n ||||||||| ...\n tt--?ag?c alignment column 47', 't9', True, {'phylip-relaxed': 'Whitespace not allowed in identifier: one should be punished, for (that)!', 'embl': "Cannot have spaces in EMBL accession, 'one should be punished, for (that)!'", 'genbank': "Invalid whitespace in 'one should be punished, for (that)!' for LOCUS line", 'imgt': "Cannot have spaces in EMBL accession, 'one should be punished, for (that)!'", 'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, None),
        ('test_swiss1', 'swiss', False, 'SwissProt/Q13454.txt', 1, ['Q13454'], ['TUSC3_HUMAN'], ['MGARGAPSRRRQAGRRLRYLPTGSFPFLLLLLLLCIQLGG...YSDLDFE'], [348], None, 'Q13454', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss2', 'swiss', False, 'SwissProt/P60904.txt', 1, ['P60904'], ['DNJC5_MOUSE'], ['MADQRQRSLSTSGESLYHVLGLDKNATSDDIKKSYRKLAL...YHTDGFN'], [198], None, 'P60904', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss3', 'swiss', False, 'SwissProt/P62258.txt', 1, ['P62258'], ['1433E_HUMAN'], ['MDDREDLVYQAKLAEQAERYDEMVESMKKVAGMDVELTVE...DVEDENQ'], [255], None, 'P62258', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss4', 'swiss', False, 'SwissProt/P0A186.txt', 1, ['P0A186'], ['NDOA_PSEU8'], ['MTVKWIEAVALSDILEGDVLGVTVEGKELALYEVEGEIYA...RVMIDLS'], [104], None, 'P0A186', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss5', 'swiss', False, 'SwissProt/P68308.txt', 1, ['P68308'], ['NU3M_BALPH'], ['MNLLLTLLTNTTLALLLVFIAFWLPQLNVYAEKTSPYECG...EGLEWAE'], [115], None, 'P68308', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss6', 'swiss', False, 'SwissProt/P39896.txt', 1, ['P39896'], ['TCMO_STRGA'], ['MTPHTHVRGPGDILQLTMAFYGSRALISAVELDLFTLLAG...AIGRKPR'], [339], None, 'P39896', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss7', 'swiss', False, 'SwissProt/O95832.txt', 1, ['O95832'], ['CLD1_HUMAN'], ['MANAGLQLLGFILAFLGWIGAIVSTALPQWRIYSYAGDNI...SSGKDYV'], [211], None, 'O95832', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss8', 'swiss', False, 'SwissProt/P04439.txt', 1, ['P04439'], ['HLAA_HUMAN'], ['MAVMAPRTLLLLLSGALALTQTWAGSHSMRYFFTSVSRPG...SLTACKV'], [365], None, 'P04439', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss9', 'swiss', False, 'SwissProt/O23729.txt', 1, ['O23729'], ['CHS3_BROFI'], ['MAPAMEEIRQAQRAEGPAAVLAIGTSTPPNALYQADYPDY...VPIAGAE'], [394], None, 'O23729', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss11', 'swiss', False, 'SwissProt/P16235.txt', 1, ['P16235'], ['LSHR_RAT'], ['MGRRVPALRQLLVLAVLLLKPSQLQSRELSGSRCPEPCDC...PPRALTH'], [700], None, 'P16235', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss12', 'swiss', False, 'SwissProt/sp012', 1, ['Q9Y736'], 'ID', ['MQIFVKTLTGKTITLEVESSDTIDNVKTKIQDKEGIPPDQ...LRLRGGN'], [153], None, 'Q9Y736', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'seqxml': "Multiple entries for record.annotations['ncbi_taxid'], ['82077', '82078']"}, None),
        ('test_swiss13', 'swiss', False, 'SwissProt/sp013', 1, ['P82909'], 'ID', ['MGSKMASASRVVQVVKPHTPLIRFPDRRDNPKPNVSEALR...IQRGGPE'], [102], None, 'P82909', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss14', 'swiss', False, 'SwissProt/P60137.txt', 1, ['P60137'], ['PSBL_ORYSJ'], ['MTQSNPNEQNVELNRTSLYWGLLLIFVLAVLFSNYFFN'], [38], None, 'P60137', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss15', 'swiss', False, 'SwissProt/sp015', 1, ['IPI00383150'], ['IPI00383150.2'], ['MSFQAPRRLLELAGQSLLRDQALAISVLDELPRELFPRLF...FIGPTPC'], [457], None, 'IPI00383150', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss16', 'swiss', False, 'SwissProt/sp016', 1, ['P01100'], ['FOS_HUMAN'], ['MMFSGFNADYEASSSRCSSASPAGDSLSYYHSPADSFSSM...SPTLLAL'], [380], None, 'P01100', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss17', 'swiss', False, 'Registry/EDD_RAT.dat', 1, ['Q62671'], ['UBR5_RAT'], ['MNKQAVKRLHMLREVSEKLNKYNLNSHPPLNVLEQATIKQ...TKNFGFV'], [2788], None, 'Q62671', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_uniprot_xml1', 'uniprot-xml', False, 'SwissProt/uni001', 1, ['Q91G55'], ['043L_IIV6'], ['MDLINNKLNIEIQKFCLDLEKKYNINYNNLIDLWFNKEST...CLNDIPI'], [116], None, 'Q91G55', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_uniprot_xml2', 'uniprot-xml', False, 'SwissProt/uni002', 3, ['Q91G55', 'O55717', 'P0C9J6'], ['043L_IIV6', '094L_IIV6', '11011_ASFP4'], ['MDLINNKLNIEIQKFCLDLEKKYNINYNNLIDLWFNKEST...CLNDIPI', 'MSGGSLINSIAINTRIKKIKKSLLQNYTKEKTDMIKILYL...SSEHMTV', 'MYFYKKYLHFFFVVSKFKFFLKMQVPFGCNMKGLGVLLGL...SLPTYYG'], [116, 118, 302], None, 'P0C9J6', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, None),
        ('test_uniprot_xml3', 'uniprot-xml', False, 'SwissProt/Q13639.xml', 1, ['Q13639'], ['5HT4R_HUMAN'], ['MDKLDANVSSEEGFGSVEKVVLLTFLSTVILMAILGNLLV...AAQPSDT'], [388], None, 'Q13639', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss18', 'swiss', False, 'SwissProt/Q13639.txt', 1, ['Q13639'], ['5HT4R_HUMAN'], ['MDKLDANVSSEEGFGSVEKVVLLTFLSTVILMAILGNLLV...AAQPSDT'], [388], None, 'Q13639', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_uniprot_xml4', 'uniprot-xml', False, 'SwissProt/H2CNN8.xml', 1, ['H2CNN8'], ['H2CNN8_9ARCH'], ['FIVVVAVNSTLLTINAGDYIFYTDWAWTSFVVFSISQSTM...LNTWTYR'], [196], None, 'H2CNN8', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss19', 'swiss', False, 'SwissProt/H2CNN8.txt', 1, ['H2CNN8'], ['H2CNN8_9ARCH'], ['FIVVVAVNSTLLTINAGDYIFYTDWAWTSFVVFSISQSTM...LNTWTYR'], [196], None, 'H2CNN8', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_uniprot_xml5', 'uniprot-xml', False, 'SwissProt/F2CXE6.xml', 1, ['F2CXE6'], ['F2CXE6_HORVD'], ['MTMAAAQGKLSPDAIDNEVISNGSAKDYLDPPPAPLVDAG...SNYDAAV'], [291], None, 'F2CXE6', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_swiss20', 'swiss', False, 'SwissProt/F2CXE6.txt', 1, ['F2CXE6'], ['F2CXE6_HORVD'], ['MTMAAAQGKLSPDAIDNEVISNGSAKDYLDPPPAPLVDAG...SNYDAAV'], [291], None, 'F2CXE6', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_genbank1', 'genbank', False, 'GenBank/noref.gb', 1, ['NM_006141.1'], ['NM_006141'], ['GGCAAGATGGCGCCGGTGGGGGTGGAGAAGAAGCTGCTGC...AAAAAAA'], [1622], None, 'NM_006141.1', True, {'nexus': 'NM_006141.1 contains T, but RNA alignment'}, None),
        ('test_genbank2', 'genbank', False, 'GenBank/cor6_6.gb', 6, ['X55053.1', 'X62281.1', 'M81224.1', 'AF297471.1'], ['ATCOR66M', 'ATKIN2', 'BNAKINI', 'AF297471'], ['AACAAAACACACATCAAAAACGATTTTACAAGAAAAAAAT...AAAAAAA', 'ATTTGGCCTATAAATATAAACCCTTAAGCCCACATATCTT...AATTATA', 'AAAAAAACACAACAAAACTCAATAAATAAACAAATGGCAG...AAGCTTC', 'ATGGCAGACAACAAGCAGAGCTTCCAAGCCGGTCAAGCCG...CAAGTAG'], [513, 880, 441, 497], None, 'AF297471.1', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, None),
        ('test_genbank3', 'genbank', False, 'GenBank/iro.gb', 1, ['AL109817.1'], ['IRO125195'], ['CACAGGCCCAGAGCCACTCCTGCCTACAGGTTCTGAGGGC...AAAAAAA'], [1326], None, 'AL109817.1', True, {'nexus': 'AL109817.1 contains T, but RNA alignment'}, None),
        ('test_genbank4', 'genbank', False, 'GenBank/pri1.gb', 1, ['U05344.1'], ['HUGLUT1'], ['GATCATGCATGCACTCCAGCCTGGGACAAGAGCGAAACTC...GTTTGCA'], [741], None, 'U05344.1', True, {}, None),
        ('test_genbank5', 'genbank', False, 'GenBank/arab1.gb', 1, ['AC007323.5'], ['AC007323'], ['AAGCTTTGCTACGATCTACATTTGGGAATGTGAGTCTCTT...GAAGCTT'], [86436], None, 'AC007323.5', True, {}, None),
        ('test_genbank6', 'genbank', False, 'GenBank/protein_refseq.gb', 1, ['NP_034640.1'], ['NP_034640'], ['MNNRWILHAAFLLCFSTTALSINYKQLQLQERTNIRKCQE...LTRNFQN'], [182], None, 'NP_034640.1', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_genbank7', 'genbank', False, 'GenBank/protein_refseq2.gb', 1, ['NP_034640.1'], ['NP_034640'], ['MNNRWILHAAFLLCFSTTALSINYKQLQLQERTNIRKCQE...LTRNFQN'], [182], None, 'NP_034640.1', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_genbank8', 'genbank', False, 'GenBank/extra_keywords.gb', 1, ['AL138972.1'], ['DMBR25B3'], ['TCCAGGGGATTCACGCGCAATATGTTTCCCTCGCTCGTCT...TCGATTG'], [154329], None, 'AL138972.1', True, {}, None),
        ('test_genbank9', 'genbank', False, 'GenBank/one_of.gb', 1, ['U18266.1'], ['HSTMPO1'], ['GAATTCAGATAGAATGTAGACAAGAGGGATGGTGAGGAAA...CAAAGGC'], [2509], None, 'U18266.1', True, {}, None),
        ('test_genbank10', 'genbank', False, 'GenBank/NT_019265.gb', 1, ['NT_019265.6'], ['NT_019265'], [None], [1250660], None, None, False, {'qual': 'No suitable quality scores found in letter_annotations of SeqRecord (id=NT_019265.6).'}, None),
        ('test_genbank11', 'genbank', False, 'GenBank/origin_line.gb', 1, ['NC_002678.1'], ['NC_002678'], ['TTAATTAACTGTCTTCGATTGCGTTTAATTGACGGTTTTC...TCAGCGC'], [180], None, 'NC_002678.1', True, {}, None),
        ('test_genbank12', 'genbank', False, 'GenBank/blank_seq.gb', 1, ['NP_001832.1'], ['NP_001832'], ['MEECWVTEIANGSKDGLDSNPMKDYMILSGPQKTAVAVLC...DLDLSDC'], [360], None, 'NP_001832.1', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_genbank13', 'genbank', False, 'GenBank/dbsource_wrap.gb', 1, ['P01485'], ['SCX3_BUTOC'], ['VKDGYIVDDRNCTYFCGRNAYCNEECTKLKGESGYCQWAS...KGPGRCN'], [64], None, 'P01485', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_genbank14', 'genbank', False, 'GenBank/NC_005816.gb', 1, ['NC_005816.1'], ['NC_005816'], ['TGTAACGAACGGTGCAATAGTGATCCACACCCAACGCCTG...ACCCCTG'], [9609], None, 'NC_005816.1', True, {}, None),
        ('test_genbank15', 'genbank', False, 'GenBank/NC_000932.gb', 1, ['NC_000932.1'], ['NC_000932'], ['ATGGGCGAACGACGGGAATTGAACCCGCGATGGTGAATTC...GGGCATC'], [154478], None, 'NC_000932.1', True, {}, None),
        ('test_genbank16', 'genbank', False, 'GenBank/pBAD30.gb', 1, ['pBAD30'], 'ID', ['GCTAGCGGAGTGTATACTGGCTTACTATGTTGGCACTGAT...GCCCATG'], [4923], None, 'pBAD30', True, {}, None),
        ('test_genbank17', 'genbank', False, 'GenBank/gbvrl1_start.seq', 3, ['AB000048.1', 'AB000049.1', 'AB000050.1'], ['AB000048', 'AB000049', 'AB000050'], ['ATGTCTGGCAACCAGTATACTGAGGAAGTTATGGAGGGAG...GGATTAA', 'ATGTCTGGCAACCAGTATACTGAGGAAGTTATGGAGGGAG...GGATTAA', 'ATGAGTGATGGAGCAGTTCAACCAGACGGTGGTCAACCTG...ATATTAA'], [2007, 2007, 1755], None, 'AB000050.1', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, None),
        ('test_genbank18', 'genbank', False, 'GFF/NC_001422.gbk', 1, ['NC_001422.1'], ['NC_001422'], ['GAGTTTTATCGCTTCCATGACGCAGAAGTTAACACTTTCG...ACCTGCA'], [5386], None, 'NC_001422.1', True, {}, None),
        ('test_genbank19', 'genbank', False, 'GenBank/NP_416719.gbwithparts', 1, ['NP_416719.1'], ['NP_416719'], ['MKVKVLSLLVPALLVAGAANAAEVYNKDGNKLDLYGKVDG...LGLVYQF'], [367], None, 'NP_416719.1', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_genbank20', 'genbank', False, 'GenBank/1MRR_A.gp', 1, ['1MRR_A'], 'ID', ['AYTTFSATKNDQLKEPMFFGQPVQVARYDQQKYDIFEKLI...DLSNFQL'], [375], None, '1MRR_A', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_genbank21', 'genbank', False, 'GenBank/DS830848.gb', 1, ['DS830848.1'], ['DS830848'], [None], [1311], None, None, False, {'qual': 'No suitable quality scores found in letter_annotations of SeqRecord (id=DS830848.1).'}, None),
        ('test_embl1', 'embl', False, 'EMBL/DS830848.embl', 1, ['DS830848.1'], ['DS830848'], [None], [1311], None, None, False, {'qual': 'No suitable quality scores found in letter_annotations of SeqRecord (id=DS830848.1).'}, None),
        ('test_embl2', 'embl', False, 'EMBL/epo_prt_selection.embl', 9, ['A00022.1', 'A00028.1', 'A00031.1', 'CQ797900.1'], ['A00022', 'A00028', 'A00031', 'CQ797900'], ['CLARIIRYFYNAKA', 'CIARIIRYFYNAKA', 'RPDFCLEPPYTGPCKARIIRYFYNAKAGLCQTFVYGGCRA...ERTCGGA', 'MAIGTLEATTLIRGRAMTTVLPSPELIASFVDIVGPGNAL...LREDRGE'], [14, 14, 58, 496], None, 'CQ797900.1', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, None),
        ('test_embl3', 'embl', False, 'EMBL/patents.embl', 4, ['NRP00000001', 'NRP00000002', 'NRP00210944', 'NRP00210945'], 'ID', [None, None, None, None], [358, 65, 25, 25], None, None, True, {'fasta': 'Sequence content is undefined', 'fasta-2line': 'Sequence content is undefined', 'fastq': 'Sequence content is undefined', 'fastq-illumina': 'Sequence content is undefined', 'fastq-solexa': 'Sequence content is undefined', 'nib': 'Sequence content is undefined', 'phd': 'No suitable quality scores found in letter_annotations of SeqRecord (id=NRP00210945).', 'pir': 'Sequence content is undefined', 'qual': 'No suitable quality scores found in letter_annotations of SeqRecord (id=NRP00210945).', 'seqxml': 'Sequence content is undefined', 'tab': 'Sequence content is undefined', 'xdna': 'More than one sequence found'}, None),
        ('test_embl4', 'embl', False, 'EMBL/TRBG361.embl', 1, ['X56734.1'], ['X56734'], ['AAACAAACCAAATATGGATTTTATTGTAGCCATATTTGCT...AAAAAAA'], [1859], None, 'X56734.1', True, {'nexus': 'X56734.1 contains T, but RNA alignment'}, None),
        ('test_embl5', 'embl', False, 'EMBL/DD231055_edited.embl', 1, ['DD231055.1'], ['DD231055'], ['GCCGAGCTGACCCAGTCTCCATCCTCCCTGTCTGCATCTG...TATGAGA'], [315], None, 'DD231055.1', True, {}, None),
        ('test_embl6', 'embl', False, 'EMBL/DD231055_edited2.embl', 1, ['DD231055.1'], ['DD231055'], ['GCCGAGCTGACCCAGTCTCCATCCTCCCTGTCTGCATCTG...TATGAGA'], [315], None, 'DD231055.1', True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_embl7', 'embl', False, 'EMBL/SC10H5.embl', 1, ['AL031232'], ['SC10H5'], ['GATCAGTAGACCCAGCGACAGCAGGGCGGGGCCCAGCAGG...CGAGCAT'], [4870], None, 'AL031232', True, {}, None),
        ('test_embl8', 'embl', False, 'EMBL/U87107.embl', 1, ['U87107.1'], ['U87107'], ['CAATTACTGCAATGCCCTCGTAATTAAGTGAATTTACAAT...CATCACC'], [8840], None, 'U87107.1', True, {}, None),
        ('test_embl9', 'embl', False, 'EMBL/AAA03323.embl', 1, ['AAA03323.1'], ['AAA03323'], ['ATGAAGCTTTTAGTGCGCCTAGCACCGATCCTGCTGCTAG...GGTGTGA'], [1545], None, 'AAA03323.1', True, {}, None),
        ('test_embl10', 'embl', False, 'EMBL/AE017046.embl', 1, ['AE017046.1'], ['AE017046'], ['TGTAACGAACGGTGCAATAGTGATCCACACCCAACGCCTG...ACCCCTG'], [9609], None, 'AE017046.1', True, {}, None),
        ('test_embl11', 'embl', False, 'EMBL/Human_contigs.embl', 2, ['AJ229040.1', 'AL954800.2'], ['AJ229040', 'AL954800'], [None, None], [958952, 87191216], None, None, False, {'qual': 'No suitable quality scores found in letter_annotations of SeqRecord (id=AL954800.2).'}, None),
        ('test_embl12', 'embl', False, 'EMBL/kipo_prt_sample.embl', 20, ['DI500001', 'DI500002', 'DI500003', 'DI500020'], 'ID', ['DVVMTQTPLSLPVSLGDQASISCRSSQSLVHRNGNTYLHW...AGTKLEI', 'GSSSSSSSSSSSSSSSSXYSCFWKTCT', 'GSSNRAT', 'MKRSKRFAVLAQRPVNQDGLIGEWPEEGLIAMDSPFDPVS...HIDLVRE'], [111, 27, 7, 754], None, 'DI500020', True, {'embl': 'missing molecule_type in annotations', 'genbank': 'missing molecule_type in annotations', 'imgt': 'missing molecule_type in annotations', 'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'seqxml': 'molecule_type is not defined', 'xdna': 'More than one sequence found'}, None),
        ('test_embl13', 'embl', False, 'EMBL/location_wrap.embl', 1, ['Test'], ['Tester'], ['CGACTTTCCACTGCCCTCTACGCCCGCGCAATGGGTCGTA...CTACGTT'], [120], None, 'Test', True, {'embl': "failed to understand molecule_type 'unspecified'", 'imgt': "failed to understand molecule_type 'unspecified'", 'seqxml': "unknown molecule_type 'unspecified'", 'nexus': 'Need the molecule type to be defined'}, None),
        ('test_embl14', 'embl', False, 'EMBL/A04195.imgt', 1, ['A04195'], 'ID', ['GATTGATCAATGCAGGCTGTTATGACTCAGGAATCTGCAC...CACATCA'], [51], None, 'A04195', True, {'nexus': 'A04195 contains T, but RNA alignment'}, None),
        ('test_imgt1', 'imgt', False, 'EMBL/A04195.imgt', 1, ['A04195'], 'ID', ['GATTGATCAATGCAGGCTGTTATGACTCAGGAATCTGCAC...CACATCA'], [51], None, 'A04195', True, {'nexus': 'A04195 contains T, but RNA alignment'}, None),
        ('test_imgt2', 'imgt', False, 'EMBL/hla_3260_sample.imgt', 8, ['HLA00001.1', 'HLA02169.1', 'HLA14798.1', 'HLA03131.1'], ['HLA00001', 'HLA02169', 'HLA14798', 'HLA03131'], ['CAGGAGCAGAGGGGTCAGGGCGAAGTCCCAGGGCCCCAGG...ATTAAAA', 'GATTGGGGAGTCCCAGCCTTGGGGATTCCCCAACTCCGCA...TGACCCT', 'ATGGCCGTCATGGCGCCCCGAACCCTCCTCCTGCTACTCT...AGTGTGA', 'GCTCCCACTCCATGAGGTATTTCTTCACATCCGTGTCCCG...AGATGGG'], [3503, 3291, 2903, 822], None, 'HLA03131.1', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, None),
        ('test_stockholm1', 'stockholm', True, 'Stockholm/simple.sth', 2, ['AP001509.1', 'AE007476.1'], 'ID', ['UUAAUCGAGCUCAACACUCUUCGUAUAUCCUC-UCAAUAU...UUAAUGU', 'AAAAUUGAAUAUCGUUUUACUUGUUUAU-GUCGUGAAU-U...GUGAGAU'], 104, ' UA alignment column 0\n UA alignment column 1\n AA alignment column 2\n AA alignment column 3\n UU alignment column 4\n || ...\n UU alignment column 103', 'AE007476.1', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'RNA', 'genbank': 'RNA', 'imgt': 'RNA', 'seqxml': 'RNA', 'nexus': 'RNA'}),
        ('test_stockholm2', 'stockholm', True, 'Stockholm/funny.sth', 6, ['O83071/192-246', 'O83071/259-312', 'O31698/18-71', '363253|refseq_protein.50.proto_past_mitoc_micro_vira|gi|94986659|ref|YP_594592.1|awsonia_intraceuaris_PHE/MN1-00'], ['O83071', 'O83071', 'O31698', '363253|refseq_protein.50.proto_past_mitoc_micro_vira|gi|94986659|ref|YP_594592.1|awsonia_intraceuaris_PHE/MN1-00'], ['MTCRAQLIAVPRASSLAE--AIACAQKM----RVSRVPVYERS', 'MQHVSAPVFVFECTRLAY--VQHKLRAH----SRAVAIVLDEY', 'MIEADKVAHVQVGNNLEH--ALLVLTKT----GYTAIPVLDPS', 'EVMLTDIPRLHINDPIMK--GFGMVINN------GFVCVENDE'], 43, ' MMMEEE alignment column 0\n TQIVVV alignment column 1\n CHEMMM alignment column 2\n RVALLL alignment column 3\n ASDTTT alignment column 4\n |||||| ...\n SYSEEE alignment column 42', '363253|refseq_protein.50.proto_past_mitoc_micro_vira|gi|94986659|ref|YP_594592.1|awsonia_intraceuaris_PHE/MN1-00', True, {'embl': 'missing molecule_type in annotations', 'genbank': 'missing molecule_type in annotations', 'imgt': 'missing molecule_type in annotations', 'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_phylip1', 'phylip', True, 'Phylip/reference_dna.phy', 6, ['Archaeopt', 'Hesperorni', 'Baluchithe', 'B.subtilis'], 'ID', ['CGATGCTTACCGC', 'CGTTACTCGTTGT', 'TAATGTTAATTGT', 'GGCAGCCAATCAC'], 13, ' CCTTCG alignment column 0\n GGAAAG alignment column 1\n ATAAAC alignment column 2\n TTTTAA alignment column 3\n GAGGAG alignment column 4\n |||||| ...\n CTTTTC alignment column 12', 'B.subtilis', True, {'embl': "Cannot have spaces in EMBL accession, 'B. virgini'", 'genbank': "Invalid whitespace in 'B. virgini' for LOCUS line", 'imgt': "Cannot have spaces in EMBL accession, 'B. virgini'", 'phylip-relaxed': 'Whitespace not allowed in identifier: B. virgini', 'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_phylip2', 'phylip', True, 'Phylip/reference_dna2.phy', 6, ['Archaeopt', 'Hesperorni', 'Baluchithe', 'B.subtilis'], 'ID', ['CGATGCTTACCGCCGATGCTTACCGCCGATGCTTACCGC', 'CGTTACTCGTTGTCGTTACTCGTTGTCGTTACTCGTTGT', 'TAATGTTAATTGTTAATGTTAATTGTTAATGTTAATTGT', 'GGCAGCCAATCACGGCAGCCAATCACGGCAGCCAATCAC'], 39, ' CCTTCG alignment column 0\n GGAAAG alignment column 1\n ATAAAC alignment column 2\n TTTTAA alignment column 3\n GAGGAG alignment column 4\n |||||| ...\n CTTTTC alignment column 38', 'B.subtilis', True, {'embl': "Cannot have spaces in EMBL accession, 'B. virgini'", 'genbank': "Invalid whitespace in 'B. virgini' for LOCUS line", 'imgt': "Cannot have spaces in EMBL accession, 'B. virgini'", 'phylip-relaxed': 'Whitespace not allowed in identifier: B. virgini', 'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_phylip3', 'phylip', True, 'Phylip/hennigian.phy', 10, ['A', 'B', 'C', 'J'], 'ID', ['CACACACAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAA', 'CACACAACAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAA', 'CACAACAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAA', 'ACAAAAAAAAACAAAAACACAAAAAAAAAAAAAAAAAAAA'], 40, ' CCCCCAAAAA alignment column 0\n AAAAACCCCC alignment column 1\n CCCAAAAAAA alignment column 2\n AAACCAAAAA alignment column 3\n CCAAAAAAAA alignment column 4\n |||||||||| ...\n AAAAAAAAAA alignment column 39', 'J', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_phylip4', 'phylip', True, 'Phylip/horses.phy', 10, ['Mesohippus', 'Hypohippus', 'Archaeohip', 'Pliohippus'], 'ID', ['AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA', 'AAACCCCCCCAAAAAAAAACAAAAAAAAAAAAAAAAAAAA', 'CAAAAAAAAAAAAAAAACACAAAAAAAAAAAAAAAAAAAA', 'CCCACCCCCCCCCACACCCCAAAAAAAAAAAAAAAAAAAA'], 40, ' AACCCCCCCC alignment column 0\n AAAACCCCCC alignment column 1\n AAAAAAAAAC alignment column 2\n ACAAAAAAAA alignment column 3\n ACACCCCCCC alignment column 4\n |||||||||| ...\n AAAAAAAAAA alignment column 39', 'Pliohippus', True, {'embl': "Cannot have spaces in EMBL accession, 'M. secundu'", 'genbank': "Invalid whitespace in 'M. secundu' for LOCUS line", 'imgt': "Cannot have spaces in EMBL accession, 'M. secundu'", 'phylip-relaxed': 'Whitespace not allowed in identifier: M. secundu', 'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_phylip5', 'phylip', True, 'Phylip/random.phy', 10, ['A', 'B', 'C', 'J'], 'ID', ['CACACAACCAAACAAACCACAAAAAAAAAAAAAAAAAAAA', 'AAACCACACACACAAACCCAAAAAAAAAAAAAAAAAAAAA', 'ACAAAACCAAACCACCCACAAAAAAAAAAAAAAAAAAAAA', 'CCAAAAACACCCAACCCAACAAAAAAAAAAAAAAAAAAAA'], 40, ' CAAAACAAAC alignment column 0\n AACAACCACC alignment column 1\n CAAAACAAAA alignment column 2\n ACAACACACA alignment column 3\n CCAAAACCAA alignment column 4\n |||||||||| ...\n AAAAAAAAAA alignment column 39', 'J', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_phylip6', 'phylip', True, 'Phylip/interlaced.phy', 3, ['CYS1_DICDI', 'ALEU_HORVU', 'CATH_HUMAN'], 'ID', ['-----MKVILLFVLAVFTVFVSS---------------RG...STSII--', 'MAHARVLLLALAVLATAAVAVASSSSFADSNPIRPVTDRA...SYPVVAA', '------MWATLPLLCAGAWLLGV--------PVCGAAELS...SYPIPLV'], 384, ' -M- alignment column 0\n -A- alignment column 1\n -H- alignment column 2\n -A- alignment column 3\n -R- alignment column 4\n ||| ...\n -AV alignment column 383', 'CATH_HUMAN', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_phylip7', 'phylip', True, 'Phylip/interlaced2.phy', 4, ['IXI_234', 'IXI_235', 'IXI_236', 'IXI_237'], 'ID', ['TSPASIRPPAGPSSRPAMVSSRRTRPSPPGPRRPTGRPCC...AGDRSHE', 'TSPASIRPPAGPSSR---------RPSPPGPRRPTGRPCC...AGDRSHE', 'TSPASIRPPAGPSSRPAMVSSR--RPSPPPPRRPPGRPCC...AGDRSHE', 'TSPASLRPPAGPSSRPAMVSSRR-RPSPPGPRRPT----C...AGDRSHE'], 131, ' TTTT alignment column 0\n SSSS alignment column 1\n PPPP alignment column 2\n AAAA alignment column 3\n SSSS alignment column 4\n |||| ...\n EEEE alignment column 130', 'IXI_237', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_emboss1', 'emboss', True, 'Emboss/alignret.txt', 4, ['IXI_234', 'IXI_235', 'IXI_236', 'IXI_237'], 'UNK', ['TSPASIRPPAGPSSRPAMVSSRRTRPSPPGPRRPTGRPCC...AGDRSHE', 'TSPASIRPPAGPSSR---------RPSPPGPRRPTGRPCC...AGDRSHE', 'TSPASIRPPAGPSSRPAMVSSR--RPSPPPPRRPPGRPCC...AGDRSHE', 'TSPASLRPPAGPSSRPAMVSSRR-RPSPPGPRRPT----C...AGDRSHE'], 131, ' TTTT alignment column 0\n SSSS alignment column 1\n PPPP alignment column 2\n AAAA alignment column 3\n SSSS alignment column 4\n |||| ...\n EEEE alignment column 130', 'IXI_237', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_emboss2', 'emboss', False, 'Emboss/needle.txt', 10, ['ref_rec', 'gi|94968718|receiver', 'ref_rec', 'gi|94970041|receiver'], 'UNK', ['KILIVDD----QYGIRILLNEVFNKEGYQTFQAANGLQAL...-------', '-VLLADDHALVRRGFRLMLED--DPEIEIVAEAGDGAQAV...RVANGET', 'KILIVDDQYGIRILLNEVFNKEGYQTFQAANGLQALDIVT...-------', 'TVLLVEDEEGVRKLVRGILSRQGYHVLEATSGEEALEIVR...AVLQKRQ'], [124, 124, 119, 125], None, 'gi|94970041|receiver', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein'}),
        ('test_emboss3', 'emboss', True, 'Emboss/water.txt', 2, ['IXI_234', 'IXI_235'], 'UNK', ['TSPASIRPPAGPSSRPAMVSSRRTRPSPPGPRRPTGRPCC...AGDRSHE', 'TSPASIRPPAGPSSR---------RPSPPGPRRPTGRPCC...AGDRSHE'], 131, ' TT alignment column 0\n SS alignment column 1\n PP alignment column 2\n AA alignment column 3\n SS alignment column 4\n || ...\n EE alignment column 130', 'IXI_235', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_phd1', 'phd', False, 'Phd/phd1', 3, ['34_222_(80-A03-19).b.ab1', '425_103_(81-A03-19).g.ab1', '425_7_(71-A03-19).b.ab1'], 'ID', ['ctccgtcggaacatcatcggatcctatcacagagtttttg...aagcgtg', 'cgggatcccacctgatccgaggtcaacctgaaaaaatatg...agccaag', 'acataaatcaaattactnaccaacacacaaaccngtctcg...tgctttn'], [876, 862, 1280], None, None, True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, None),
        ('test_phd2', 'phd', False, 'Phd/phd2', 1, ['ML4924R'], 'ID', ['actttggtcgcctgcaggtaccggtccgngattcccgggt...ggtgaga'], [180], None, None, True, {}, None),
        ('test_phd3', 'phd', False, 'Phd/phd_solexa', 2, ['HWI-EAS94_4_1_1_537_446', 'HWI-EAS94_4_1_1_602_99'], 'ID', ['gccaatcaggtttctctgcaagcccctttagcagctgagc', 'gccatggcacatatatgaaggtcagaggacaacttgctgt'], 40, None, None, True, {'phylip': "Repeated name 'HWI-EAS94_' (originally 'HWI-EAS94_4_1_1_537_446'), possibly due to truncation", 'nib': 'More than one sequence found', 'xdna': 'More than one sequence found', 'phylip-sequential': "Repeated name 'HWI-EAS94_' (originally 'HWI-EAS94_4_1_1_537_446'), possibly due to truncation"}, None),
        ('test_phd4', 'phd', False, 'Phd/phd_454', 1, ['EBE03TV04IHLTF.77-243'], 'ID', ['ggggatgaaagggatctcggtggtaggtga'], [30], None, None, True, {}, None),
        ('test_ace1', 'ace', False, 'Ace/contig1.ace', 2, ['Contig1', 'Contig2'], 'ID', ['aatacgGGATTGCCCTAGTAACGGCGAGTGAAGCGGCAAC...CTAGtac', 'cacggatgatagcttcgcgacactagcttttcagctaacc...cttgtag'], [856, 3296], None, None, True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA'}),
        ('test_ace2', 'ace', False, 'Ace/consed_sample.ace', 1, ['Contig1'], 'ID', ['agccccgggccgtggggttccttgagcactcccaaagttc...gggtttg'], [1475], None, None, True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'nexus': 'DNA', 'seqxml': 'DNA'}),
        ('test_ace3', 'ace', False, 'Ace/seq.cap.ace', 1, ['Contig1'], 'ID', ['AGTTTTAGTTTTCCTCTGAAGCAAGCACACCTTCCCTTTC...TCACATT'], [1222], None, None, True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'nexus': 'DNA', 'seqxml': 'DNA'}),
        ('test_ig1', 'ig', False, 'IntelliGenetics/TAT_mase_nuc.txt', 17, ['A_U455', 'B_HXB2R', 'C_UG268A', 'SYK_SYK'], 'ID', ['ATGGAGCCAGTAGATCCTAACCTAGAGCCCTGGAAACACC...ATTCGCT', 'ATGGAGCCAGTAGATCCTAGACTAGAGCCCTGGAAGCATC...CGATTAG', '%CAGGAAGTCAGCCTAAAACTCCTTGTACTAAGTGTTTTG...AGATTAA', 'ATGTCCTCAACGGACCAGATATGCCAGACACAGAGGGTAC...GAATCTT'], [303, 306, 267, 330], None, 'SYK_SYK', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA'}),
        ('test_ig2', 'ig', True, 'IntelliGenetics/VIF_mase-pro.txt', 16, ['most-likely', 'U455', 'HXB2R', 'SYK'], 'ID', ['MEN--RW-QVMIVWQVDRMRIRTWKSLVKHHMYRSKKA-K...-----GH', 'MEN--RW-QVMIVWQVDRMKIRTWNSLVKHHMYVSKKA-Q...-----RH', 'MEN--RW-QVMIVWQVDRMRIRTWKSLVKHHMYVSGKA-R...-----GH', 'MEK--EW-IVVPTWRMTPRQIDRLQHIIKTHKYKSKELEK...-------'], 298, ' MMMMMMMMMMMMMMMM alignment column 0\n EEEEEEETEEEENEEE alignment column 1\n NNNNNNNAEEEEQRKK alignment column 2\n --------DEEEEE-- alignment column 3\n --------KKKKKK-- alignment column 4\n |||||||||||||||| ...\n HHHHHHH-AAAAL-R- alignment column 297', 'SYK', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'mRNA', 'genbank': 'mRNA', 'imgt': 'mRNA', 'seqxml': 'protein', 'nexus': 'protein'}),
        ('test_ig3', 'ig', False, 'IntelliGenetics/vpu_nucaligned.txt', 9, ['VPU_CONSENSUS', 'A_U455', 'B_SF2', 'CPZANT'], 'ID', ['ATGc?tcattt?ga??t?ttagcaaTaa?agcattaatag...?gA?ctg', 'ATGACACCTTTGGAAATCTGGGCAATAACAGGGCTGATAG...-AATTTG', 'ATGCAATCTTTACAAATATTAGCAATAGTATCATTAGTAG...-GATCTG', 'ATGACTAATATATTTGAGTATGCTTTT-------------...-GACGAA'], 294, None, 'CPZANT', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA'}),
        ('test_pir1', 'pir', False, 'NBRF/B_nuc.pir', 444, ['HLA:HLA00132', 'HLA:HLA00133', 'HLA:HLA00134', 'HLA:HLA01135'], 'ID', ['ATGCTGGTCATGGCGCCCCGAACCGTCCTCCTGCTGCTCT...AGCTTGA', 'ATGCTGGTCATGGCGCCCCGAACCGTCCTCCTGCTGCTCT...AAGAGTT', 'GCTCCCACTCCATGAGGTATTTCTACACCTCCGTGTCCCG...CGCGCTG', 'ATGCGGGTCACGGCGCCCCGAACCCTCCTCCTGCTGCTCT...CGCGCGG'], [1089, 1009, 546, 619], None, 'HLA:HLA01135', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, None),
        ('test_pir2', 'pir', False, 'NBRF/Cw_prot.pir', 111, ['HLA:HLA00401', 'HLA:HLA00402', 'HLA:HLA01075', 'HLA:HLA00484'], 'ID', ['MRVMAPRTLILLLSGALALTETWACSHSMKYFFTSVSRPG...SLIACKA', 'MRVMAPRTLILLLSGALALTETWACSHSMKYFFTSVSRPG...SLIACKA', 'MRVMAPRTLILLLSGALALTETWACSHSMKYFFTSVSRPG...SLIACKA', 'MRVMAPRALLLLLSGGLALTETWACSHSMRYFDTAVSRPG...SLIACKA'], 366, None, 'HLA:HLA00484', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, None),
        ('test_pir3', 'pir', False, 'NBRF/DMA_nuc.pir', 4, ['HLA:HLA00485', 'HLA:HLA00486', 'HLA:HLA00487', 'HLA:HLA00488'], 'ID', ['ATGGGTCATGAACAGAACCAAGGAGCTGCGCTGCTACAGA...TGACTGA', 'CTCCTACTCCAATGTGGCCAGATGACCTGCAAAACCACAC...TATTGGG', 'GGGTTTCCTATCGCTGAAGTGTTCACGCTGAAGCCCCTGG...CTATTGG', 'GGGTTTCCTATCGCTGAAGTGTTCACGCTGAAGCCCCTGG...CTATTGG'], [786, 564, 279, 279], None, 'HLA:HLA00488', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, None),
        ('test_pir4', 'pir', False, 'NBRF/DMB_prot.pir', 6, ['HLA:HLA00489', 'HLA:HLA00490', 'HLA:HLA00491', 'HLA:HLA01083'], 'ID', ['MITFLPLLLGLSLGCTGAGGFVAHVESTCLLDDAGTPKDF...SEGWHIS', 'PPSVQVAKTTPFNTREPVMLACYVWGFYPAEVTITWRKNG...EPILRDW', 'PPSVQVAKTTPFNTREPVMLACYVWGFYPAEVTITWRKNG...EPILRDW', 'GFVAHVESTCLLDDAGTPKDFTYCIFFNKDLLTCWDPEEN...EPILRDW'], [263, 94, 94, 188], None, 'HLA:HLA01083', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, None),
        ('test_pir5', 'pir', True, 'NBRF/clustalw.pir', 2, ['804Angiostrongylus_cantonensis', '815Parelaphostrongylus_odocoil'], 'ID', ['----------------------------------------...-------', '----------------------------------------...-------'], 2527, ' -- alignment column 0\n -- alignment column 1\n -- alignment column 2\n -- alignment column 3\n -- alignment column 4\n || ...\n -- alignment column 2526', '815Parelaphostrongylus_odocoil', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, None),
        ('test_fasta24', 'fasta', True, 'Quality/example.fasta', 3, ['EAS54_6_R1_2_1_413_324', 'EAS54_6_R1_2_1_540_792', 'EAS54_6_R1_2_1_443_348'], 'ID', ['CCCTTCTTGTCTTCAGCGTTTCTCC', 'TTGGCAGGCCAAGGCCGATGGATCA', 'GTTGCTTCTGGCGTGGGTGGGGGGG'], 25, ' CTG alignment column 0\n CTT alignment column 1\n CGT alignment column 2\n TGG alignment column 3\n TCC alignment column 4\n ||| ...\n CAG alignment column 24', 'EAS54_6_R1_2_1_443_348', True, {'phylip': "Repeated name 'EAS54_6_R1' (originally 'EAS54_6_R1_2_1_540_792'), possibly due to truncation", 'nib': 'More than one sequence found', 'xdna': 'More than one sequence found', 'phylip-sequential': "Repeated name 'EAS54_6_R1' (originally 'EAS54_6_R1_2_1_540_792'), possibly due to truncation"}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_qual1', 'qual', False, 'Quality/example.qual', 3, ['EAS54_6_R1_2_1_413_324', 'EAS54_6_R1_2_1_540_792', 'EAS54_6_R1_2_1_443_348'], 'ID', [None, None, None], 25, None, None, True, {'fasta': 'Sequence content is undefined', 'fasta-2line': 'Sequence content is undefined', 'fastq': 'Sequence content is undefined', 'fastq-illumina': 'Sequence content is undefined', 'fastq-solexa': 'Sequence content is undefined', 'clustal': 'Sequence content is undefined', 'phylip': 'Sequence content is undefined', 'phylip-relaxed': 'Sequence content is undefined', 'phylip-sequential': "Repeated name 'EAS54_6_R1' (originally 'EAS54_6_R1_2_1_540_792'), possibly due to truncation", 'stockholm': 'Sequence content is undefined', 'embl': 'missing molecule_type in annotations', 'genbank': 'missing molecule_type in annotations', 'imgt': 'missing molecule_type in annotations', 'maf': 'Sequence content is undefined', 'mauve': 'Sequence content is undefined', 'nib': 'Sequence content is undefined', 'phd': 'Sequence content is undefined', 'pir': 'Sequence content is undefined', 'seqxml': 'Sequence content is undefined', 'tab': 'Sequence content is undefined', 'xdna': 'More than one sequence found', 'nexus': 'Need the molecule type to be defined'}, None),
        ('test_fastq1', 'fastq', True, 'Quality/example.fastq', 3, ['EAS54_6_R1_2_1_413_324', 'EAS54_6_R1_2_1_540_792', 'EAS54_6_R1_2_1_443_348'], 'ID', ['CCCTTCTTGTCTTCAGCGTTTCTCC', 'TTGGCAGGCCAAGGCCGATGGATCA', 'GTTGCTTCTGGCGTGGGTGGGGGGG'], 25, ' CTG alignment column 0\n CTT alignment column 1\n CGT alignment column 2\n TGG alignment column 3\n TCC alignment column 4\n ||| ...\n CAG alignment column 24', None, True, {'phylip': "Repeated name 'EAS54_6_R1' (originally 'EAS54_6_R1_2_1_540_792'), possibly due to truncation", 'nib': 'More than one sequence found', 'xdna': 'More than one sequence found', 'phylip-sequential': "Repeated name 'EAS54_6_R1' (originally 'EAS54_6_R1_2_1_540_792'), possibly due to truncation"}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fastq2', 'fastq', True, 'Quality/example_dos.fastq', 3, ['EAS54_6_R1_2_1_413_324', 'EAS54_6_R1_2_1_540_792', 'EAS54_6_R1_2_1_443_348'], 'ID', ['CCCTTCTTGTCTTCAGCGTTTCTCC', 'TTGGCAGGCCAAGGCCGATGGATCA', 'GTTGCTTCTGGCGTGGGTGGGGGGG'], 25, ' CTG alignment column 0\n CTT alignment column 1\n CGT alignment column 2\n TGG alignment column 3\n TCC alignment column 4\n ||| ...\n CAG alignment column 24', None, True, {'phylip': "Repeated name 'EAS54_6_R1' (originally 'EAS54_6_R1_2_1_540_792'), possibly due to truncation", 'nib': 'More than one sequence found', 'xdna': 'More than one sequence found', 'phylip-sequential': "Repeated name 'EAS54_6_R1' (originally 'EAS54_6_R1_2_1_540_792'), possibly due to truncation"}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fastq3', 'fastq', True, 'Quality/tricky.fastq', 4, ['071113_EAS56_0053:1:1:998:236', '071113_EAS56_0053:1:1:182:712', '071113_EAS56_0053:1:1:153:10', '071113_EAS56_0053:1:3:990:501'], 'ID', ['TTTCTTGCCCCCATAGACTGAGACCTTCCCTAAATA', 'ACCCAGCTAATTTTTGTATTTTTGTTAGAGACAGTG', 'TGTTCTGAAGGAAGGTGTGCGTGCGTGTGTGTGTGT', 'TGGGAGGTTTTATGTGGAAAGCAGCAATGTACAAGA'], 36, ' TATT alignment column 0\n TCGG alignment column 1\n TCTG alignment column 2\n CCTG alignment column 3\n TACA alignment column 4\n |||| ...\n AGTA alignment column 35', None, True, {'phylip': "Repeated name '071113_EAS' (originally '071113_EAS56_0053:1:1:153:10'), possibly due to truncation", 'nib': 'More than one sequence found', 'xdna': 'More than one sequence found', 'phylip-sequential': "Repeated name '071113_EAS' (originally '071113_EAS56_0053:1:1:153:10'), possibly due to truncation"}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fastq4', 'fastq', False, 'Quality/sanger_faked.fastq', 1, ['Test'], 'ID', ['ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTN'], [41], None, None, True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fastq5', 'fastq', False, 'Quality/sanger_93.fastq', 1, ['Test'], 'ID', ['ACTGACTGACTGACTGACTGACTGACTGACTGACTGACTG...GACTGAN'], [94], None, None, True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fastq_illumina1', 'fastq-illumina', False, 'Quality/illumina_faked.fastq', 1, ['Test'], 'ID', ['ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTN'], [41], None, None, True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fastq_solexa1', 'fastq-solexa', False, 'Quality/solexa_faked.fastq', 1, ['slxa_0001_1_0001_01'], 'ID', ['ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTNNNNNN'], [46], None, None, True, {}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_fastq_solexa2', 'fastq-solexa', True, 'Quality/solexa_example.fastq', 5, ['SLXA-B3_649_FC8437_R1_1_1_610_79', 'SLXA-B3_649_FC8437_R1_1_1_397_389', 'SLXA-B3_649_FC8437_R1_1_1_850_123', 'SLXA-B3_649_FC8437_R1_1_1_183_714'], 'ID', ['GATGTGCAATACCTTTGTAGAGGAA', 'GGTTTGAGAAAGAGAAATGAGATAA', 'GAGGGTGTTGATCATGATGATGGCG', 'GTATTATTTAATGGCATACACTCAA'], 25, ' GGGGG alignment column 0\n AGAGT alignment column 1\n TTGAA alignment column 2\n GTGAT alignment column 3\n TTGAT alignment column 4\n ||||| ...\n AAGGA alignment column 24', None, True, {'phylip': "Repeated name 'SLXA-B3_64' (originally 'SLXA-B3_649_FC8437_R1_1_1_362_549'), possibly due to truncation", 'nib': 'More than one sequence found', 'xdna': 'More than one sequence found', 'phylip-sequential': "Repeated name 'SLXA-B3_64' (originally 'SLXA-B3_649_FC8437_R1_1_1_362_549'), possibly due to truncation"}, {'embl': 'DNA', 'genbank': 'DNA', 'imgt': 'DNA', 'seqxml': 'DNA', 'nexus': 'DNA'}),
        ('test_seqxml1', 'seqxml', False, 'SeqXML/dna_example.xml', 4, ['ENSMUSG00000076441', 'fake1', 'fake2', 'minimal'], 'UNK', ['CTTTGATTCACCATTTACTGGGAGCCCACGGCGATCTGGG...TCCCTGA', 'ACGTMRWSYKVHDBXN.-', 'AAGGCGTTAAACCC', 'G'], [2460, 18, 14, 1], None, 'minimal', True, {'nib': 'More than one sequence found', 'xdna': 'More than one sequence found'}, None),
        ('test_seqxml2', 'seqxml', False, 'SeqXML/rna_example.xml', 5, ['gga-let-7a-1', 'fake1', 'fake2', 'empty description'], 'UNK', ['UGCACUGUGGGAUGAGGUAGUAGGUUGUAUAGUUUUAGGG...CCUAAAG', 'ACGUMRWSYKVHDBXN.-', 'GGAGAU', 'UGUGGGAUGAGGUAGUAGGUUGUAUAGUUUUAGGGUCAUACCCGCAAC'], [90, 18, 6, 48], None, 'empty description', True, {'embl': "Cannot have spaces in EMBL accession, 'empty description'", 'genbank': "Invalid whitespace in 'empty description' for LOCUS line", 'imgt': "Cannot have spaces in EMBL accession, 'empty description'", 'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, None),
        ('test_seqxml3', 'seqxml', False, 'SeqXML/protein_example.xml', 5, ['ENSMUSP00000099904', 'fake1', 'fake2', 'UniprotProtein'], 'UNK', ['MSSKGSVVLAYSGGLDTSCILVWLKEQGYDVIAYLANIGQ...QSKVTAK', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ.-*', 'GAKKVFIEDVSKEFVEEFIWPAVQSSALYE', 'PPPWAKKVFIEDVIIAGSKEFVEEFIWPAVQSE'], [412, 29, 30, 33], None, 'UniprotProtein', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, None),
        ('test_abi1', 'abi', False, 'Abi/310.ab1', 1, ['D11F'], ['310'], ['TGATNTTNACNNTTTTGAANCANTGAGTTAATAGCAATNC...NNNNNNG'], [868], None, None, True, {}, None),
        ('test_abi2', 'abi', False, 'Abi/3100.ab1', 1, ['16S_S2_1387R'], ['3100'], ['CAAGATTGCATTCATGATCTACGATTACTAGCGATTCCAG...CCTTTTA'], [795], None, None, True, {}, None),
        ('test_abi3', 'abi', False, 'Abi/3730.ab1', 1, ['226032_C-ME-18_pCAGseqF'], ['3730'], ['GGGCGAGCKYYAYATTTTGGCAAGAATTGAGCTCTATGGC...ACCTTTC'], [1165], None, None, True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_pdb_atom1', 'pdb-atom', False, 'PDB/1A8O.pdb', 1, ['1A8O:A'], 'UNK', ['MDIRQGPKEPFRDYVDRFYKTLRAEQASQEVKNWMTETLL...MMTACQG'], [70], None, '1A8O:A', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'seqxml': 'source should be of type string'}, None),
        ('test_pdb_atom2', 'pdb-atom', False, 'PDB/2BEG.pdb', 5, ['2BEG:A', '2BEG:B', '2BEG:C', '2BEG:E'], 'UNK', ['LVFFAEDVGSNKGAIIGLMVGGVVIA', 'LVFFAEDVGSNKGAIIGLMVGGVVIA', 'LVFFAEDVGSNKGAIIGLMVGGVVIA', 'LVFFAEDVGSNKGAIIGLMVGGVVIA'], 26, None, '2BEG:E', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'seqxml': 'source should be of type string', 'xdna': 'More than one sequence found'}, None),
        ('test_pdb_atom3', 'pdb-atom', False, 'PDB/1LCD.pdb', 3, ['????:A', '????:B', '????:C'], 'UNK', ['MKPVTLYDVAEYAGVSYQTVSRVVNQASHVSAKTREKVEA...LNYIPNR', 'AATTGTGAGCG', 'CGCTCACAATT'], [51, 11, 11], None, '????:C', True, {'nib': 'More than one sequence found', 'seqxml': 'source should be of type string', 'xdna': 'More than one sequence found'}, None),
        ('test_pdb_seqres1', 'pdb-seqres', False, 'PDB/1A8O.pdb', 1, ['1A8O:A'], 'ID', ['MDIRQGPKEPFRDYVDRFYKTLRAEQASQEVKNWMTETLL...MMTACQG'], [70], None, '1A8O:A', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_pdb_seqres2', 'pdb-seqres', False, 'PDB/2BEG.pdb', 5, ['2BEG:A', '2BEG:B', '2BEG:C', '2BEG:E'], 'ID', ['DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA', 'DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA', 'DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA', 'DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA'], 42, None, '2BEG:E', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, None),
        ('test_pdb_seqres3', 'pdb-seqres', False, 'PDB/7DDO.pdb', 2, ['7DDO:A', '7DDO:C'], 'ID', ['STIEEQAKTFLDKFNHEAEDLFYQSSLASWNYNTNITEEN...DWSPYAD', 'RVQPTESIVRFPNITNLCPFGEVFNATTFASVYAWNRKRI...PATVCGP'], [597, 209], None, '7DDO:C', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, None),
        ('test_cif_atom1', 'cif-atom', False, 'PDB/1A8O.cif', 1, ['1A8O:A'], 'UNK', ['MDIRQGPKEPFRDYVDRFYKTLRAEQASQEVKNWMTETLL...MMTACQG'], [70], None, '1A8O:A', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_cif_atom2', 'cif-atom', False, 'PDB/2BEG.cif', 5, ['2BEG:A', '2BEG:B', '2BEG:C', '2BEG:E'], 'UNK', ['LVFFAEDVGSNKGAIIGLMVGGVVIA', 'LVFFAEDVGSNKGAIIGLMVGGVVIA', 'LVFFAEDVGSNKGAIIGLMVGGVVIA', 'LVFFAEDVGSNKGAIIGLMVGGVVIA'], 26, None, '2BEG:E', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, None),
        ('test_cif_seqres1', 'cif-seqres', False, 'PDB/1A8O.cif', 1, ['1A8O:A'], 'ID', ['MDIRQGPKEPFRDYVDRFYKTLRAEQASQEVKNWMTETLL...MMTACQG'], [70], None, '1A8O:A', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only'}, None),
        ('test_cif_seqres2', 'cif-seqres', False, 'PDB/2BEG.cif', 5, ['2BEG:A', '2BEG:B', '2BEG:C', '2BEG:E'], 'ID', ['DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA', 'DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA', 'DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA', 'DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA'], 42, None, '2BEG:E', True, {'nib': 'Sequence should contain A,C,G,T,N,a,c,g,t,n only', 'xdna': 'More than one sequence found'}, None),
        ('test_xdna1', 'xdna', False, 'Xdna/sample-a.xdna', 1, ['Sample'], 'ID', ['acttgctataccccgctaccttaaccctggccgtcgcaag...agcagat'], [1000], None, 'Sample', True, {}, None),
        ('test_snapgene1', 'snapgene', False, 'SnapGene/sample-d.dna', 1, ['Sample'], 'ID', ['gcacactaagccttccatctattcggcttcttgctctgca...atcgtag'], [1000], None, 'Sample', True, {}, None),
    )
    # fmt: on

    def test_format_cases(self):
        """Test SeqIO parsing, iteration, reading, and writing across all format fixtures."""
        no_qual_fmts = ("fastq", "fastq-illumina", "fastq-solexa", "phd", "qual")
        for (
            case_name,
            t_format,
            t_alignment,
            t_filename,
            t_count,
            ids,
            c_names,
            sequences,
            c_lengths,
            alignment,
            no_qual_id,
            no_sff,
            extra_msgs,
            mol_types,
        ) in self.FORMAT_CASES:
            with self.subTest(case=case_name):
                if c_names == "ID":
                    names = list(ids)
                elif c_names == "UNK":
                    names = ["<unknown name>"] * len(ids)
                else:
                    names = list(c_names)
                lengths = (
                    [c_lengths] * len(ids)
                    if isinstance(c_lengths, int)
                    else list(c_lengths)
                )
                messages = dict(extra_msgs)
                if no_qual_id is not None:
                    msg = (
                        "No suitable quality scores found in letter_annotations "
                        f"of SeqRecord (id={no_qual_id})."
                    )
                    for fmt in no_qual_fmts:
                        messages[fmt] = msg
                if no_sff:
                    messages["sff"] = "Missing SFF flow information"
                self.perform_test(
                    t_format,
                    t_alignment,
                    t_filename,
                    t_count,
                    ids,
                    names,
                    sequences,
                    lengths,
                    alignment,
                    messages,
                    mol_types,
                )

    def test_uniprot_xml_namespace(self):
        # A non-uniprot file (related uniref format):
        uniref_file_name = support.DATA / "SwissProt" / "UniRef90_P99999.xml"
        with self.assertRaises(ValueError) as context:
            records = []
            for record in SeqIO.parse(uniref_file_name, format="uniprot-xml"):
                records.append(record)
        self.assertRegex(
            str(context.exception),
            "http://uniprot.org/uniprot",
            "Correct namespace in error",
        )
        self.assertRegex(
            str(context.exception),
            "http://uniprot.org/uniref",
            "Unexpected namespace in error",
        )

    def test_genbank22(self):
        """Test that genbank format write doesn't destroy db_source in annotations."""
        record = SeqIO.read(support.DATA / "GenBank" / "protein_refseq.gb", "genbank")
        db_source = record.annotations.get("db_source")
        handle = StringIO()
        SeqIO.write(record, handle, "genbank")
        handle.seek(0)
        read_record = SeqIO.read(handle, "genbank")
        read_db_source = read_record.annotations.get("db_source")

        self.assertEqual(db_source, read_db_source)

    def test_genbank23(self):
        """Test that peptide genbank files can be written with long names."""
        record = SeqRecord(
            Seq("MAGICCATS"), id="REALLYREALLYREALLYREALLYLONGID", description=""
        )
        record.annotations["molecule_type"] = "protein"
        record.annotations["topology"] = "linear"

        handle = StringIO()
        with warnings.catch_warnings():
            # ignore the warning about line length
            warnings.simplefilter("ignore", BiopythonWarning)
            SeqIO.write(record, handle, "genbank")

        handle.seek(0)
        read_record = SeqIO.read(handle, "genbank")
        self.assertEqual(str(read_record.seq), str(record.seq))
        self.assertEqual(read_record.id, record.id)
        self.assertEqual(read_record.description, record.description)

    def test_embl_date(self):
        """Test parsing DT lines in EMBL records."""
        text = """ID   TEST; SV 1; linear; DNA; STD; PLN; 4 BP.
XX
AC   TEST;
XX
DE   Test sequence
XX
DT   15-MAY-1995 (Rel. 44, Created)
DT   20-APR-1999 (Rel. 59, Last updated, Version 2)
XX
FH   Key             Location/Qualifiers
FH
XX
SQ   Sequence 4 BP; 1 A; 1 C; 1 G; 1 T; 0 other;
     acgt        4
//
"""

        record = SeqIO.read(StringIO(text), "embl")
        self.assertEqual(record.annotations["date"], "20-APR-1999")

    def test_embl_empty_date(self):
        """Test an EMBL DT line with no date warns and is skipped."""
        # See biopython/biopython#5318; an empty DT line was once ignored.
        text = """ID   TEST; SV 1; linear; DNA; STD; PLN; 4 BP.
XX
AC   TEST;
XX
DT   15-MAY-1995 (Rel. 44, Created)
DT
XX
SQ   Sequence 4 BP; 1 A; 1 C; 1 G; 1 T; 0 other;
     acgt        4
//
"""
        with self.assertWarnsRegex(BiopythonParserWarning, "Malformed DT line"):
            record = SeqIO.read(StringIO(text), "embl")
        self.assertEqual(record.annotations["date"], "15-MAY-1995")

    def test_empty_file(self):
        """Check parsers can cope with an empty file."""
        for t_format in SeqIO._FormatToIterator:
            mode = self.get_mode(t_format)
            if mode == "t":
                handle = StringIO()
                if t_format in (
                    "uniprot-xml",
                    "pdb-seqres",
                    "pdb-atom",
                    "cif-atom",
                    "cif-seqres",
                ):
                    with self.assertRaisesRegex(ValueError, "Empty file."):
                        list(SeqIO.parse(handle, t_format))
                else:
                    records = list(SeqIO.parse(handle, t_format))
                    self.assertEqual(len(records), 0)
            elif mode == "b":
                handle = BytesIO()
                with self.assertRaisesRegex(ValueError, "Empty file."):
                    list(SeqIO.parse(handle, t_format))

    def test_fasta_to_seqxml_without_mol_type(self):
        """Convert FASTA to SeqXML without molecule type."""
        handle = BytesIO()
        self.assertRaises(
            ValueError,
            SeqIO.convert,
            support.DATA / "Fasta" / "rosemary.pro",
            "fasta",
            handle,
            "seqxml",
        )

    def test_fasta_to_seqxml_with_mol_type(self):
        """Convert FASTA to SeqXML with molecule type."""
        handle = BytesIO()
        self.assertEqual(
            1,
            SeqIO.convert(
                support.DATA / "Fasta" / "rosemary.pro",
                "fasta",
                handle,
                "seqxml",
                "protein",
            ),
        )
        self.assertIn(
            b'<property name="molecule_type" value="protein">', handle.getvalue()
        )

    def test_clustal_to_nexus_without_mol_type(self):
        """Convert Clustal to NEXUS without molecule type."""
        handle = StringIO()
        self.assertRaises(
            ValueError,
            SeqIO.convert,
            support.DATA / "Clustalw" / "protein.aln",
            "clustal",
            handle,
            "nexus",
        )

    def test_clustal_to_nexus_with_mol_type(self):
        """Convert Clustal to NEXUS with molecule type."""
        handle = StringIO()
        self.assertEqual(
            20,
            SeqIO.convert(
                support.DATA / "Clustalw" / "protein.aln",
                "clustal",
                handle,
                "nexus",
                "protein",
            ),
        )
        self.assertIn(" datatype=protein ", handle.getvalue())


class BadArguments(unittest.TestCase):
    """Check the argument checking the public Bio.SeqIO functions document.

    Every one of these functions promises a "lower case string describing the
    file format"; these tests cover what happens when it does not get one, and
    the related checks on handles and filenames.
    """

    def setUp(self):
        # None of these tests should get as far as writing an index, but give
        # them somewhere harmless to do it if one ever does.
        self.temp_dir = mkdtemp(prefix="biopython-test")
        self.index_filename = os.path.join(self.temp_dir, "dummy.idx")

    def tearDown(self):
        rmtree(self.temp_dir)

    def test_parse_bad_format(self):
        """Bio.SeqIO.parse insists on a lower case format string."""
        handle = StringIO(">Alpha\nACGT\n")
        with self.assertRaises(TypeError) as cm:
            SeqIO.parse(handle, 42)
        self.assertIn("Need a string for the file format", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            SeqIO.parse(handle, "")
        self.assertIn("Format required", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            SeqIO.parse(handle, "FASTA")
        self.assertIn("should be lower case", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            SeqIO.parse(handle, "nonsense")
        self.assertIn("Unknown format 'nonsense'", str(cm.exception))

    def test_parse_alphabet_removed(self):
        """The alphabet argument was removed and is now an error."""
        handle = StringIO(">Alpha\nACGT\n")
        with self.assertRaises(ValueError) as cm:
            SeqIO.parse(handle, "fasta", alphabet="generic_dna")
        self.assertIn("alphabet argument is no longer supported", str(cm.exception))

    def test_write_bad_format(self):
        """Bio.SeqIO.write insists on a lower case format string."""
        records = [SeqRecord(Seq("ACGT"), id="Alpha")]
        with self.assertRaises(TypeError) as cm:
            SeqIO.write(records, StringIO(), 42)
        self.assertIn("Need a string for the file format", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            SeqIO.write(records, StringIO(), "")
        self.assertIn("Format required", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            SeqIO.write(records, StringIO(), "FASTA")
        self.assertIn("should be lower case", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            SeqIO.write(records, StringIO(), "nonsense")
        self.assertIn("Unknown format 'nonsense'", str(cm.exception))

    def test_write_read_only_format(self):
        """Formats we can read but not write say so explicitly."""
        records = [SeqRecord(Seq("ACGT"), id="Alpha")]
        # "swiss" has a parser but no writer; keep this in step with
        # Bio.SeqIO._FormatToIterator and _FormatToWriter.
        self.assertIn("swiss", SeqIO._FormatToIterator)
        self.assertNotIn("swiss", SeqIO._FormatToWriter)
        with self.assertRaises(ValueError) as cm:
            SeqIO.write(records, StringIO(), "swiss")
        self.assertIn(
            "Reading format 'swiss' is supported, but not writing", str(cm.exception)
        )

    def test_index_bad_format(self):
        """Bio.SeqIO.index insists on a lower case format string."""
        with self.assertRaises(TypeError) as cm:
            SeqIO.index(support.DATA / "Fasta" / "f002", 42)
        self.assertIn("Need a string for the file format", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            SeqIO.index(support.DATA / "Fasta" / "f002", "")
        self.assertIn("Format required", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            SeqIO.index(support.DATA / "Fasta" / "f002", "FASTA")
        self.assertIn("should be lower case", str(cm.exception))

    def test_index_unsupported_format(self):
        """Not every readable format supports random access."""
        # "clustal" is an alignment format Bio.SeqIO can read but not index.
        self.assertIn("clustal", SeqIO._FormatToIterator)
        with self.assertRaises(ValueError) as cm:
            SeqIO.index(support.DATA / "Clustalw" / "protein.aln", "clustal")
        self.assertIn("Unsupported format 'clustal'", str(cm.exception))

    def test_index_needs_a_filename(self):
        """Bio.SeqIO.index cannot work from an already open handle."""
        with open(support.DATA / "Fasta" / "f002") as handle:
            with self.assertRaises(TypeError) as cm:
                SeqIO.index(handle, "fasta")
        self.assertIn("not a handle", str(cm.exception))

    def test_index_db_needs_a_filename(self):
        """The index filename must be a path, not a handle."""
        with self.assertRaises(TypeError) as cm:
            SeqIO.index_db(StringIO(), "Fasta/f002", "fasta")
        self.assertIn("not a handle", str(cm.exception))

    def test_index_db_bad_filenames(self):
        """Files to index are given as one path or a list of paths."""
        with self.assertRaises(TypeError) as cm:
            SeqIO.index_db(self.index_filename, ("Fasta/f001", "Fasta/f002"), "fasta")
        self.assertIn("Need a list of filenames", str(cm.exception))

    def test_index_db_bad_format(self):
        """Bio.SeqIO.index_db insists on a lower case format string."""
        with self.assertRaises(TypeError):
            SeqIO.index_db(self.index_filename, "Fasta/f002", 42)
        with self.assertRaises(ValueError) as cm:
            SeqIO.index_db(self.index_filename, "Fasta/f002", "FASTA")
        self.assertIn("should be lower case", str(cm.exception))

    def test_writer_must_return_a_record_count(self):
        """Bio.SeqIO.write checks the contract it has with each writer.

        A writer's write_file must return the number of records written; if a
        third party writer returns something else the mistake is reported
        rather than passed on to the caller as a bogus count.
        """

        class BrokenWriter(SequenceWriter):
            modes = "t"

            def write_file(self, records):
                return "lots"

        SeqIO._FormatToWriter["broken-test-format"] = BrokenWriter
        self.addCleanup(SeqIO._FormatToWriter.pop, "broken-test-format")
        records = [SeqRecord(Seq("ACGT"), id="Alpha")]
        with self.assertRaises(RuntimeError) as cm:
            SeqIO.write(records, StringIO(), "broken-test-format")
        self.assertIn("should have returned the record count", str(cm.exception))

    def test_alignment_writer_must_write_one_alignment(self):
        """The alignment based writers wrap a writer that writes one alignment."""

        class BrokenAlignmentWriter:
            def __init__(self, handle):
                self.handle = handle

            def write_file(self, alignments):
                return 2

        class Writer(SeqIO.AlignmentSequenceWriter):
            _alignment_writer_class = BrokenAlignmentWriter

        records = [SeqRecord(Seq("ACGT"), id="Alpha")]
        with self.assertRaises(RuntimeError) as cm:
            Writer(StringIO()).write_records(records)
        self.assertIn("should have returned 1", str(cm.exception))

    def test_convert_bad_molecule_type(self):
        """The molecule type must be a string naming DNA, RNA or protein."""
        with self.assertRaises(TypeError) as cm:
            SeqIO.convert(
                support.DATA / "Fasta" / "f002", "fasta", StringIO(), "fasta", 42
            )
        self.assertIn("Molecule type should be a string", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            SeqIO.convert(
                support.DATA / "Fasta" / "f002",
                "fasta",
                StringIO(),
                "fasta",
                "nonsense",
            )
        self.assertIn("Unexpected molecule type", str(cm.exception))

    def test_parse_bad_header_closes_file(self):
        """A file opened from a path is closed if the parser rejects it."""
        path = os.path.join(self.temp_dir, "bad.dat")
        with open(path, "w") as handle:
            handle.write("not a valid file at all\n")
        opened = []

        def spy_open(*args, **kwargs):
            stream = open(*args, **kwargs)
            opened.append(stream)
            return stream

        for fmt in ("fasta", "twobit", "sff"):
            with self.subTest(fmt=fmt):
                opened.clear()
                with mock.patch("Bio.SeqIO.Interfaces.open", spy_open, create=True):
                    with self.assertRaises(ValueError):
                        with SeqIO.parse(path, fmt) as records:
                            list(records)
                self.assertEqual(len(opened), 1)
                self.assertTrue(opened[0].closed)
        # A handle the caller opened is the caller's to close.
        with open(path) as handle:
            with self.assertRaises(ValueError):
                SeqIO.parse(handle, "fasta")
            self.assertFalse(handle.closed)

    def test_parse_bad_header_closes_file_despite_exit_override(self):
        """The stream is closed even if a subclass __exit__ needs parser state."""
        path = os.path.join(self.temp_dir, "bad.dat")
        with open(path, "w") as handle:
            handle.write("not a valid file at all\n")
        streams = []

        class Parser(SequenceIterator):
            modes = "t"

            def __init__(self, source):
                super().__init__(source)
                streams.append(self.stream)
                raise ValueError("bad header")  # before self.state is set

            def __exit__(self, *args):
                del self.state
                return super().__exit__(*args)

            def __next__(self):
                raise StopIteration

        with self.assertRaisesRegex(ValueError, "^bad header$"):
            Parser(path)
        self.assertEqual(len(streams), 1)
        self.assertTrue(streams[0].closed)

    def test_parse_error_before_source_is_set(self):
        """A subclass that never sets self.source still raises its own error."""
        path = os.path.join(self.temp_dir, "bad.dat")
        with open(path, "w") as handle:
            handle.write("not a valid file at all\n")

        class Parser(SequenceIterator):
            modes = "t"

            def __init__(self, source):
                self.stream = open(source)  # without super().__init__
                self.stream.close()
                raise ValueError("bad header")

            def __next__(self):
                raise StopIteration

        with self.assertRaisesRegex(ValueError, "^bad header$"):
            Parser(path)


class LazyFormatRegistries(unittest.TestCase):
    """The format registries import their modules on first use only."""

    def test_import_seqio_is_lazy(self):
        """Importing Bio.SeqIO must not drag in NumPy, urllib or xml.sax.

        Run in a subprocess because sys.modules in this process is already
        polluted by the imports of the test suite itself.  Parsing a FASTA
        file must not import them either; this is what lets Bio.SeqIO read
        sequences on a machine where NumPy is not installed.
        """
        # An absolute path, so the subprocess can keep the caller's working
        # directory (and with it any relative PYTHONPATH that finds Bio).
        fasta = os.fspath(support.DATA / "Fasta" / "f002")
        code = (
            "import sys\n"
            "import Bio.SeqIO\n"
            "heavy = ['numpy', 'Bio.Align', 'Bio.AlignIO',"
            " 'urllib.request', 'xml.sax']\n"
            "loaded = [name for name in heavy if name in sys.modules]\n"
            "assert not loaded, 'import Bio.SeqIO pulled in %s' % loaded\n"
            f"records = list(Bio.SeqIO.parse({fasta!r}, 'fasta'))\n"
            "assert len(records) == 3, len(records)\n"
            "loaded = [name for name in heavy if name in sys.modules]\n"
            "assert not loaded, 'parsing FASTA pulled in %s' % loaded\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_every_registered_format_resolves(self):
        """Every lazy registry entry names something that really exists."""
        for fmt in SeqIO._FormatToIterator:
            self.assertTrue(callable(SeqIO._FormatToIterator[fmt]), fmt)
        for fmt in SeqIO._FormatToWriter:
            self.assertTrue(callable(SeqIO._FormatToWriter[fmt]), fmt)
        for conversion in SeqIO._converter:
            self.assertTrue(callable(SeqIO._converter[conversion]), conversion)

    def test_alignio_formats_stay_in_sync(self):
        """Every Bio.AlignIO format is registered in Bio.SeqIO.

        Bio.SeqIO lists the delegated alignment formats by name rather than
        importing Bio.AlignIO; this is the check that keeps the two lists
        from drifting apart.
        """
        for fmt in AlignIO._FormatToIterator:
            cls = SeqIO._FormatToIterator[fmt]
            self.assertTrue(issubclass(cls, SeqIO.AlignmentSequenceIterator), fmt)
        for fmt in AlignIO._FormatToWriter:
            cls = SeqIO._FormatToWriter[fmt]
            self.assertTrue(issubclass(cls, SeqIO.AlignmentSequenceWriter), fmt)

    def test_submodules_accessible_as_attributes(self):
        """Bio.SeqIO.FastaIO and friends work without an explicit import."""
        import Bio.SeqIO

        self.assertIs(Bio.SeqIO.FastaIO.FastaIterator, SeqIO._FormatToIterator["fasta"])
        with self.assertRaises(AttributeError):
            Bio.SeqIO.ThereIsNoSuchModule

    def test_concurrent_first_access_agrees_on_one_value(self):
        """Concurrent first accesses must all see the same resolved class.

        The factory may run more than once when threads race, but exactly
        one result is stored and every caller gets that one, so class
        identity is stable however the race falls out.
        """
        import threading
        import time

        factory_calls = []

        def factory(fmt):
            factory_calls.append(fmt)
            time.sleep(0.01)  # widen the race window
            return type("Wrapper", (), {"fmt": fmt})

        registry = SeqIO._FormatRegistry({"clustal": None}, factory)
        nthreads = 4
        barrier = threading.Barrier(nthreads)
        results = []

        def worker():
            barrier.wait()
            results.append(registry["clustal"])

        threads = [threading.Thread(target=worker) for _ in range(nthreads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(results), nthreads)
        for result in results[1:]:
            self.assertIs(result, results[0])
        self.assertIs(registry["clustal"], results[0])
        self.assertGreaterEqual(len(factory_calls), 1)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
