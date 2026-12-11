# Copyright 2007-2017 by Peter Cock.  All rights reserved.
# Revisions copyright 2010 by Uri Laserson.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Internal code for parsing GenBank and EMBL files (PRIVATE).

This code is NOT intended for direct use.  It provides a basic scanner
(for use with a event consumer such as Bio.GenBank._FeatureConsumer)
to parse a GenBank or EMBL file (with their shared INSDC feature table).

It is used by Bio.GenBank to parse GenBank files
It is also used by Bio.SeqIO to parse GenBank and EMBL files

Feature Table Documentation:

- http://www.insdc.org/files/feature_table.html
- http://www.ncbi.nlm.nih.gov/projects/collab/FT/index.html
- ftp://ftp.ncbi.nih.gov/genbank/docs/
"""

# 17-MAR-2009: added wgs, wgs_scafld for GenBank whole genome shotgun master records.
# These are GenBank files that summarize the content of a project, and provide lists of
# scaffold and contig files in the project. These will be in annotations['wgs'] and
# annotations['wgs_scafld']. These GenBank files do not have sequences. See
# http://groups.google.com/group/bionet.molbio.genbank/browse_thread/thread/51fb88bf39e7dc36
# http://is.gd/nNgk
# for more details of this format, and an example.
# Added by Ying Huang & Iddo Friedberg

import re
import sys
import warnings
from collections import defaultdict

from Bio import BiopythonParserWarning
from Bio.File import as_handle
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

# Qualifiers whose wrapped values are joined with no space. The NCBI
# stated in 2019 that a wrapped /anticodon may be broken at any point and
# that a parser must append the next line with no space (upstream issue
# #2112); /transl_except has the same layout. The GenBank and EMBL writers
# break these values after a comma, as the NCBI does.
_NO_SPACE_QUALIFIERS = ("anticodon", "transl_except")


class InsdcScanner:
    """Basic functions for breaking up a GenBank/EMBL file into sub sections.

    The International Nucleotide Sequence Database Collaboration (INSDC)
    between the DDBJ, EMBL, and GenBank.  These organisations all use the
    same "Feature Table" layout in their plain text flat file formats.

    However, the header and sequence sections of an EMBL file are very
    different in layout to those produced by GenBank/DDBJ.
    """

    # These constants get redefined with sensible values in the sub classes:
    RECORD_START = "XXX"  # "LOCUS       " or "ID   "
    HEADER_WIDTH = 3  # 12 or 5
    FEATURE_START_MARKERS = ["XXX***FEATURES***XXX"]
    FEATURE_END_MARKERS = ["XXX***END FEATURES***XXX"]
    FEATURE_QUALIFIER_INDENT = 0
    FEATURE_QUALIFIER_SPACER = ""
    SEQUENCE_HEADERS = ["XXX"]  # with right hand side spaces removed

    def __init__(self, debug=0):
        """Initialize the class."""
        assert len(self.RECORD_START) == self.HEADER_WIDTH  # noqa: S101
        for marker in self.SEQUENCE_HEADERS:
            assert marker == marker.rstrip()  # noqa: S101
        assert (  # noqa: S101
            len(self.FEATURE_QUALIFIER_SPACER) == self.FEATURE_QUALIFIER_INDENT
        )
        self.debug = debug
        self.handle = None
        self.line = None

    def set_handle(self, handle):
        """Set the handle attribute."""
        self.handle = handle
        self.line = ""

    def find_start(self):
        """Read in lines until find the ID/LOCUS line, which is returned.

        Any preamble (such as the header used by the NCBI on ``*.seq.gz`` archives)
        will we ignored.
        """
        while True:
            if self.line:
                line = self.line
                self.line = ""
            else:
                line = self.handle.readline()
            if not line:
                if self.debug:
                    print("End of file")
                return None
            if isinstance(line[0], int):
                # Same exception as for FASTQ files
                raise ValueError("Is this handle in binary mode not text mode?")
            if line[: self.HEADER_WIDTH] == self.RECORD_START:
                if self.debug > 1:
                    print("Found the start of a record:\n" + line)
                break
            line = line.rstrip()
            if line == "//":
                if self.debug > 1:
                    print("Skipping // marking end of last record")
            elif line == "":
                if self.debug > 1:
                    print("Skipping blank line before record")
            else:
                # Ignore any header before the first ID/LOCUS line.
                if self.debug > 1:
                    print("Skipping header line before record:\n" + line)
        self.line = line
        return line

    def parse_header(self):
        """Return list of strings making up the header.

        New line characters are removed.

        Assumes you have just read in the ID/LOCUS line.
        """
        if self.line[: self.HEADER_WIDTH] != self.RECORD_START:
            raise ValueError("Not at start of record")

        header_lines = []
        while True:
            line = self.handle.readline()
            if not line:
                raise ValueError("Premature end of line during sequence data")
            line = line.rstrip()
            if line in self.FEATURE_START_MARKERS:
                if self.debug:
                    print("Found feature table")
                break
            # if line[:self.HEADER_WIDTH]==self.FEATURE_START_MARKER[:self.HEADER_WIDTH]:
            #    if self.debug : print("Found header table (?)")
            #    break
            if line[: self.HEADER_WIDTH].rstrip() in self.SEQUENCE_HEADERS:
                if self.debug:
                    print("Found start of sequence")
                break
            if line == "//":
                raise ValueError("Premature end of sequence data marker '//' found")
            header_lines.append(line)
        self.line = line
        return header_lines

    def parse_features(self, skip=False):
        """Return list of tuples for the features (if present).

        Each feature is returned as a tuple (key, location, qualifiers)
        where key and location are strings (e.g. "CDS" and
        "complement(join(490883..490885,1..879))") while qualifiers
        is a list of two string tuples (feature qualifier keys and values).

        Assumes you have already read to the start of the features table.
        """
        if self.line.rstrip() not in self.FEATURE_START_MARKERS:
            if self.debug:
                print("Didn't find any feature table")
            return []

        readline = self.handle.readline
        start_markers = set(self.FEATURE_START_MARKERS)
        while self.line.rstrip() in start_markers:
            self.line = readline()

        features = []
        features_append = features.append
        header_width = self.HEADER_WIDTH
        seq_headers = set(self.SEQUENCE_HEADERS)
        end_markers = set(self.FEATURE_END_MARKERS)
        indent = self.FEATURE_QUALIFIER_INDENT
        spacer = self.FEATURE_QUALIFIER_SPACER
        parse_feature = self.parse_feature

        line = self.line
        while True:
            if not line:
                raise ValueError("Premature end of line during features table")
            if line[:header_width].rstrip() in seq_headers:
                if self.debug:
                    print("Found start of sequence")
                break
            line = line.rstrip()
            if line == "//":
                raise ValueError("Premature end of features table, marker '//' found")
            if line in end_markers:
                if self.debug:
                    print("Found end of features")
                line = readline()
                break
            if line[2:indent].strip() == "":
                # This is an empty feature line between qualifiers. Empty
                # feature lines within qualifiers are handled below (ignored).
                line = readline()
                continue
            if len(line) < indent:
                warnings.warn(
                    f"line too short to contain a feature: {line!r}",
                    BiopythonParserWarning,
                )
                line = readline()
                continue

            if skip:
                line = readline()
                while line.startswith(spacer):
                    line = readline()
            else:
                # Build up a list of the lines making up this feature:
                rest = line[indent:]
                if rest[0] != " " and " " in rest:
                    # The feature table design enforces a length limit on the feature keys.
                    # Some third party files (e.g. IGMT's EMBL like files) solve this by
                    # over indenting the location and qualifiers.
                    feature_key, line = line[2:].strip().split(None, 1)
                    feature_lines = [line]
                    warnings.warn(
                        f"Over indented {feature_key} feature?",
                        BiopythonParserWarning,
                    )
                else:
                    feature_key = line[2:indent].strip()
                    feature_lines = [rest]
                feature_lines_append = feature_lines.append
                line = readline()
                while line.startswith(spacer) or (
                    line != "" and line.rstrip() == ""
                ):  # cope with blank lines in the midst of a feature
                    # Use strip to remove any harmless trailing white space AND and leading
                    # white space (e.g. out of spec files with too much indentation)
                    feature_lines_append(line[indent:].strip())
                    line = readline()
                features_append(parse_feature(feature_key, feature_lines))
        self.line = line
        return features

    def _parse_feature_location(self, iterator):
        """Parse the feature location lines from iterator (PRIVATE)."""
        line = next(iterator).strip()
        # Collect the location's lines and join them once at the end,
        # keeping the last character seen and the number of unclosed
        # parentheses as each line is added. Recounting the whole
        # location, or adding each line to a string (on PyPy), took
        # quadratic time.
        last = line[-1:]
        if last == ",":
            location_lines = [line]
            while last == ",":
                # Multiline location, still more to come!
                line = next(iterator).strip()
                location_lines.append(line)
                last = line[-1:] or last
            feature_location = "".join(location_lines)
        else:
            location_lines = None
            feature_location = line
        depth = (
            feature_location.count("(") - feature_location.count(")")
            if "(" in feature_location
            else 0
        )
        if depth > 0:
            # Including the prev line in warning would be more explicit,
            # but this way get one-and-only-one warning shown by default:
            warnings.warn(
                "Non-standard feature line wrapping (didn't break on comma)?",
                BiopythonParserWarning,
            )
            if location_lines is None:
                location_lines = [feature_location]
            while last == "," or depth > 0:
                line = next(iterator).strip()
                location_lines.append(line)
                last = line[-1:] or last
                depth += line.count("(") - line.count(")")
            feature_location = "".join(location_lines)
        return feature_location

    def _parse_qualifier_line(self, line, iterator):
        """Parse a single '/key=value' qualifier (consuming quoted continuations) (PRIVATE)."""
        i = line.find("=")
        if i == -1:
            # Qualifier with no key, e.g. /pseudo
            return line[1:], None
        # line[0] is "/", so i > 0 here.
        key = line[1:i]
        value = line[i + 1 :]
        if value.startswith(" ") and value.lstrip().startswith('"'):
            warnings.warn(
                "White space after equals in qualifier",
                BiopythonParserWarning,
            )
            value = value.lstrip()
        # An empty value (ApE can output /note=), a single quote, and
        # unquoted and one-line quoted values are kept as they are.
        if value[:1] == '"' and value[-1] != '"':
            # Quoted value continuing on the following lines
            value_list = [value]
            while value_list[-1][-1] != '"':
                value_list.append(next(iterator))
            value = "\n".join(value_list)
        elif value == '"' and self.debug:
            print(f"Single quote {key}:{value}")
        return key, value

    def parse_feature(self, feature_key, lines):
        r"""Parse a feature given as a list of strings into a tuple.

        Expects a feature as a list of strings, returns a tuple (key, location,
        qualifiers)

        For example given this GenBank feature::

             CDS             complement(join(490883..490885,1..879))
                             /locus_tag="NEQ001"
                             /note="conserved hypothetical [Methanococcus jannaschii];
                             COG1583:Uncharacterized ACR; IPR001472:Bipartite nuclear
                             localization signal; IPR002743: Protein of unknown
                             function DUF57"
                             /codon_start=1
                             /transl_table=11
                             /product="hypothetical protein"
                             /protein_id="NP_963295.1"
                             /db_xref="GI:41614797"
                             /db_xref="GeneID:2732620"
                             /translation="MRLLLELKALNSIDKKQLSNYLIQGFIYNILKNTEYSWLHNWKK
                             EKYFNFTLIPKKDIIENKRYYLIISSPDKRFIEVLHNKIKDLDIITIGLAQFQLRKTK
                             KFDPKLRFPWVTITPIVLREGKIVILKGDKYYKVFVKRLEELKKYNLIKKKEPILEEP
                             IEISLNQIKDGWKIIDVKDRYYDFRNKSFSAFSNWLRDLKEQSLRKYNNFCGKNFYFE
                             EAIFEGFTFYKTVSIRIRINRGEAVYIGTLWKELNVYRKLDKEEREFYKFLYDCGLGS
                             LNSMGFGFVNTKKNSAR"

        Then should give input key="CDS" and the rest of the data as a list of strings
        lines=["complement(join(490883..490885,1..879))", ..., "LNSMGFGFVNTKKNSAR"]
        where the leading spaces and trailing newlines have been removed.

        Returns tuple containing: (key as string, location string, qualifiers as list)
        as follows for this example:

        key = "CDS", string
        location = "complement(join(490883..490885,1..879))", string
        qualifiers = list of string tuples:

        [('locus_tag', '"NEQ001"'),
         ('note', '"conserved hypothetical [Methanococcus jannaschii];\nCOG1583:..."'),
         ('codon_start', '1'),
         ('transl_table', '11'),
         ('product', '"hypothetical protein"'),
         ('protein_id', '"NP_963295.1"'),
         ('db_xref', '"GI:41614797"'),
         ('db_xref', '"GeneID:2732620"'),
         ('translation', '"MRLLLELKALNSIDKKQLSNYLIQGFIYNILKNTEYSWLHNWKK\nEKYFNFT..."')]

        In the above example, the "note" and "translation" were edited for compactness,
        and they would contain multiple new line characters (displayed above as \n)

        If a qualifier is quoted (in this case, everything except codon_start and
        transl_table) then the quotes are NOT removed.

        Note that no whitespace is removed.
        """
        # Skip any blank lines
        iterator = iter(filter(None, lines))
        try:
            feature_location = self._parse_feature_location(iterator)
            qualifiers = []
            qualifiers_append = qualifiers.append
            # Continuation lines of an unquoted value, joined onto
            # qualifiers[-1] once. Adding each line to the value string
            # took quadratic time.
            extra = []
            first_line = True

            for line in iterator:
                if line[0] == "/":
                    first_line = False
                    if extra:
                        k, v = qualifiers[-1]
                        qualifiers[-1] = (k, "\n".join([v, *extra]))
                        extra = []
                    qualifiers_append(self._parse_qualifier_line(line, iterator))
                # check for extra wrapping of the location closing parentheses
                elif first_line and line[0] == ")":
                    first_line = False
                    feature_location += line.strip()
                else:
                    first_line = False
                    # Unquoted continuation
                    if not qualifiers:
                        raise ValueError(
                            f"Expected a qualifier starting with '/' in the "
                            f"'{feature_key}' feature, found {line!r}"
                        )
                    if qualifiers[-1][1] is None:
                        raise StopIteration
                    extra.append(line)
            if extra:
                k, v = qualifiers[-1]
                qualifiers[-1] = (k, "\n".join([v, *extra]))
            return feature_key, feature_location, qualifiers
        except StopIteration:
            # Bummer
            raise ValueError(
                "Problem with '%s' feature:\n%s" % (feature_key, "\n".join(lines))
            ) from None

    def parse_footer(self):
        """Return a tuple containing a list of any misc strings, and the sequence."""
        # This is a basic bit of code to scan and discard the sequence,
        # which was useful when developing the sub classes.
        if self.line in self.FEATURE_END_MARKERS:
            while self.line[: self.HEADER_WIDTH].rstrip() not in self.SEQUENCE_HEADERS:
                self.line = self.handle.readline()
                if not self.line:
                    raise ValueError("Premature end of file")
                self.line = self.line.rstrip()

        if self.line[: self.HEADER_WIDTH].rstrip() not in self.SEQUENCE_HEADERS:
            raise ValueError("Not at start of sequence")
        while True:
            line = self.handle.readline()
            if not line:
                raise ValueError("Premature end of line during sequence data")
            line = line.rstrip()
            if line == "//":
                break
        self.line = line
        return [], ""  # Dummy values!

    def _feed_first_line(self, consumer, line):
        """Handle the LOCUS/ID line, passing data to the consumer (PRIVATE).

        This should be implemented by the EMBL / GenBank specific subclass

        Used by the parse_records() and parse() methods.
        """

    def _feed_header_lines(self, consumer, lines):
        """Handle the header lines (list of strings), passing data to the consumer (PRIVATE).

        This should be implemented by the EMBL / GenBank specific subclass

        Used by the parse_records() and parse() methods.
        """

    @staticmethod
    def _feed_feature_table(consumer, feature_tuples):
        """Handle the feature table (list of tuples), passing data to the consumer (PRIVATE).

        Used by the parse_records() and parse() methods.
        """
        consumer.start_feature_table()
        for feature_key, location_string, qualifiers in feature_tuples:
            consumer.feature_key(feature_key)
            consumer.location(location_string)
            for q_key, q_value in qualifiers:
                if q_value is not None and "\n" in q_value:
                    join = "" if q_key in _NO_SPACE_QUALIFIERS else " "
                    q_value = q_value.replace("\n", join)
                consumer.feature_qualifier(q_key, q_value)

    def _feed_misc_lines(self, consumer, lines):
        """Handle any lines between features and sequence (list of strings), passing data to the consumer (PRIVATE).

        This should be implemented by the EMBL / GenBank specific subclass

        Used by the parse_records() and parse() methods.
        """

    def feed(self, handle, consumer, do_features=True):
        """Feed a set of data into the consumer.

        This method is intended for use with the "old" code in Bio.GenBank

        Arguments:
         - handle - A handle with the information to parse.
         - consumer - The consumer that should be informed of events.
         - do_features - Boolean, should the features be parsed?
           Skipping the features can be much faster.

        Return values:
         - true  - Passed a record
         - false - Did not find a record

        """
        # Should work with both EMBL and GenBank files provided the
        # equivalent Bio.GenBank._FeatureConsumer methods are called...
        self.set_handle(handle)
        if not self.find_start():
            # Could not find (another) record
            consumer.data = None
            return False

        # We use the above class methods to parse the file into a simplified format.
        # The first line, header lines and any misc lines after the features will be
        # dealt with by GenBank / EMBL specific derived classes.

        # First line and header:
        self._feed_first_line(consumer, self.line)
        self._feed_header_lines(consumer, self.parse_header())

        # Features (common to both EMBL and GenBank):
        if do_features:
            self._feed_feature_table(consumer, self.parse_features(skip=False))
        else:
            self.parse_features(skip=True)  # ignore the data

        # Footer and sequence
        misc_lines, sequence_string = self.parse_footer()
        self._feed_misc_lines(consumer, misc_lines)

        consumer.sequence(sequence_string)
        # Calls to consumer.base_number() do nothing anyway
        consumer.record_end("//")

        if self.line != "//":
            raise ValueError(
                f"Expected '//' at the end of the record, not {self.line!r}"
            )

        # And we are done
        return True

    def parse(self, handle, do_features=True):
        """Return a SeqRecord (with SeqFeatures if do_features=True).

        See also the method parse_records() for use on multi-record files.
        """
        from Bio.GenBank import _FeatureConsumer
        from Bio.GenBank.utils import FeatureValueCleaner

        consumer = _FeatureConsumer(
            use_fuzziness=1, feature_cleaner=FeatureValueCleaner()
        )

        if self.feed(handle, consumer, do_features):
            return consumer.data
        else:
            return None

    def parse_records(self, handle, do_features=True):
        """Parse records, return a SeqRecord object iterator.

        Each record (from the ID/LOCUS line to the // line) becomes a SeqRecord

        The SeqRecord objects include SeqFeatures if do_features=True

        This method is intended for use in Bio.SeqIO
        """
        # This is a generator function
        with as_handle(handle) as handle:
            while True:
                record = self.parse(handle, do_features)
                if record is None:
                    break
                if record.id is None:
                    raise ValueError(
                        "Failed to parse the record's ID. Invalid ID line?"
                    )
                if record.name == "<unknown name>":
                    raise ValueError(
                        "Failed to parse the record's name. Invalid ID line?"
                    )
                yield record

    def _build_cds_record(self, location_string, qualifiers, tags2id):
        """Build a SeqRecord from a single CDS feature's qualifiers (PRIVATE)."""
        record = SeqRecord(seq=None)
        annotations = record.annotations
        annotations["molecule_type"] = "protein"
        annotations["raw_location"] = location_string.replace(" ", "")

        for qualifier_name, qualifier_data in qualifiers:
            if (
                qualifier_data is not None
                and qualifier_data[0] == '"'
                and qualifier_data[-1] == '"'
            ):
                qualifier_data = qualifier_data[1:-1]
            if qualifier_name == "translation":
                if record.seq is not None:
                    raise ValueError(
                        f"Multiple translations in CDS feature at {location_string}"
                    )
                record.seq = Seq(qualifier_data.replace("\n", ""))
            elif qualifier_name == "db_xref":
                record.dbxrefs.append(qualifier_data)
            else:
                if qualifier_data is not None:
                    join = "" if qualifier_name in _NO_SPACE_QUALIFIERS else " "
                    qualifier_data = qualifier_data.replace("\n", join).replace(
                        "  ", " "
                    )
                if qualifier_name in annotations:
                    annotations[qualifier_name] += " " + qualifier_data
                else:
                    annotations[qualifier_name] = qualifier_data

        for attr, tag in zip(("id", "name", "description"), tags2id):
            if tag in annotations:
                setattr(record, attr, annotations[tag])
        return record

    def parse_cds_features(
        self, handle, alphabet=None, tags2id=("protein_id", "locus_tag", "product")
    ):
        """Parse CDS features, return SeqRecord object iterator.

        Each CDS feature becomes a SeqRecord.

        Arguments:
         - alphabet - Obsolete, should be left as None.
         - tags2id  - Tuple of three strings, the feature keys to use
           for the record id, name and description,

        This method is intended for use in Bio.SeqIO

        """
        if alphabet is not None:
            raise ValueError("The alphabet argument is no longer supported")
        with as_handle(handle) as handle:
            self.set_handle(handle)
            while self.find_start():
                # Got an EMBL or GenBank record...
                self.parse_header()  # ignore header lines!
                feature_tuples = self.parse_features()
                # Skip footer lines until '//' or EOF
                while True:
                    line = self.handle.readline()
                    if not line or line[:2] == "//":
                        break
                self.line = line.rstrip()

                for key, location_string, qualifiers in feature_tuples:
                    if key == "CDS":
                        yield self._build_cds_record(
                            location_string, qualifiers, tags2id
                        )


_EMBL_CONSUMER_DICT = {
    "AC": "accession",
    "SV": "version",  # SV line removed in June 2006, now part of ID line
    "DE": "definition",
    "RG": "consrtm",  # optional consortium
    "RL": "journal",
    "OS": "organism",
    "OC": "taxonomy",
}


def _feed_embl_rn(consumer, data):
    # Reformat reference numbers for the GenBank based consumer: '[1]' -> '1'
    if data[0] == "[" and data[-1] == "]":
        data = data[1:-1]
    consumer.reference_num(data)


def _feed_embl_rp(consumer, data):
    if data.strip() == "[-]":
        # Patent EMBL files from KIPO just use: RP  [-]
        return
    # Reformat '1-4639675' -> '(bases 1 to 4639675)'
    parts = [
        bases.replace("-", " to ").strip() for bases in data.split(",") if bases.strip()
    ]
    consumer.reference_bases(f"(bases {'; '.join(parts)})")


def _feed_embl_rt(consumer, data):
    # Remove enclosing quotes and trailing semicolon; title can span lines.
    consumer.title(data.removeprefix('"').removesuffix('";'))


def _feed_embl_rx(consumer, data):
    # RX  resource_identifier; identifier. (PUBMED, DOI, AGRICOLA)
    key, value = data.split(";", 1)
    value = value.removesuffix(".").strip()
    if key == "PUBMED":
        consumer.pubmed_id(value)


def _feed_embl_dr(consumer, data):
    # DR   database_identifier; primary_identifier; secondary_identifier.
    parts = data.rstrip(".").split(";")
    if len(parts) == 1:
        warnings.warn("Malformed DR line in EMBL file.", BiopythonParserWarning)
    else:
        consumer.dblink(f"{parts[0].strip()}:{parts[1].strip()}")


def _feed_embl_dt(consumer, data):
    # Keep only the date; a later DT line replaces an earlier one.
    if data:
        consumer.date(data.split()[0])
    else:
        warnings.warn("Malformed DT line in EMBL file.", BiopythonParserWarning)


_EMBL_SPECIAL_HANDLERS = {
    "XX": lambda c, d: None,
    "RN": _feed_embl_rn,
    "RP": _feed_embl_rp,
    "RT": _feed_embl_rt,
    "RX": _feed_embl_rx,
    "CC": lambda c, d: c.comment([d]),
    "DR": _feed_embl_dr,
    "RA": lambda c, d: c.authors(d.rstrip(";")),
    "PR": lambda c, d: c.project(d.rstrip(";")) if d.startswith("Project:") else None,
    "KW": lambda c, d: c.keywords(d.rstrip(";")),
    "DT": _feed_embl_dt,
}


class EmblScanner(InsdcScanner):
    """For extracting chunks of information in EMBL files."""

    RECORD_START = "ID   "
    HEADER_WIDTH = 5
    FEATURE_START_MARKERS = ["FH   Key             Location/Qualifiers", "FH"]
    FEATURE_END_MARKERS = ["XX"]  # XX can also mark the end of many things!
    FEATURE_QUALIFIER_INDENT = 21
    FEATURE_QUALIFIER_SPACER = "FT" + " " * (FEATURE_QUALIFIER_INDENT - 2)
    SEQUENCE_HEADERS = ["SQ", "CO"]  # Remove trailing spaces

    EMBL_INDENT = HEADER_WIDTH
    EMBL_SPACER = " " * EMBL_INDENT

    def parse_footer(self):
        """Return a tuple containing a list of any misc strings, and the sequence."""
        if self.line[: self.HEADER_WIDTH].rstrip() not in self.SEQUENCE_HEADERS:
            raise ValueError(f"Footer format unexpected: '{self.line}'")

        # Note that the SQ line can be split into several lines...
        misc_lines = []
        while self.line[: self.HEADER_WIDTH].rstrip() in self.SEQUENCE_HEADERS:
            misc_lines.append(self.line)
            self.line = self.handle.readline()
            if not self.line:
                raise ValueError("Premature end of file")
            self.line = self.line.rstrip()

        if not (
            self.line[: self.HEADER_WIDTH] == " " * self.HEADER_WIDTH
            or self.line.strip() == "//"
        ):
            raise ValueError(f"Unexpected content after SQ or CO line: {self.line!r}")

        seq_lines = []
        line = self.line
        while True:
            if not line:
                raise ValueError("Premature end of file in sequence data")
            line = line.strip()
            if not line:
                raise ValueError("Blank line in sequence data")
            if line == "//":
                break
            if self.line[: self.HEADER_WIDTH] != (" " * self.HEADER_WIDTH):
                raise ValueError(
                    "Problem with characters in header line, "
                    " or incorrect header width: " + self.line
                )
            # Remove tailing number now, remove spaces later
            linersplit = line.rsplit(None, 1)
            if len(linersplit) == 2 and linersplit[1].isdigit():
                seq_lines.append(linersplit[0])
            elif line.isdigit():
                # Special case of final blank line with no bases
                # just the sequence coordinate
                pass
            else:
                warnings.warn(
                    "EMBL sequence line missing coordinates", BiopythonParserWarning
                )
                seq_lines.append(line)
            line = self.handle.readline()
        self.line = line
        return misc_lines, "".join(seq_lines).replace(" ", "")

    def _feed_first_line(self, consumer, line):
        assert line[: self.HEADER_WIDTH].rstrip() == "ID"  # noqa: S101
        if line[self.HEADER_WIDTH :].count(";") == 6:
            # Looks like the semi colon separated style introduced in 2006
            self._feed_first_line_new(consumer, line)
        elif line[self.HEADER_WIDTH :].count(";") == 3:
            if line.rstrip().endswith(" SQ"):
                # EMBL-bank patent data
                self._feed_first_line_patents(consumer, line)
            else:
                # Looks like the pre 2006 style
                self._feed_first_line_old(consumer, line)
        elif line[self.HEADER_WIDTH :].count(";") == 2:
            # Looks like KIKO patent data
            self._feed_first_line_patents_kipo(consumer, line)
        else:
            raise ValueError("Did not recognise the ID line layout:\n" + line)

    def _feed_first_line_patents(self, consumer, line):
        # Old style EMBL patent records where ID line ended SQ
        # Not 100% sure that PRT here is really molecule type and
        # not the data file division...
        #
        # Either Non-Redundant Level 1 database records,
        # ID <accession>; <molecule type>; <non-redundant level 1>; <cluster size L1>
        # e.g. ID   NRP_AX000635; PRT; NR1; 15 SQ
        #
        # Or, Non-Redundant Level 2 database records:
        # ID <L2-accession>; <molecule type>; <non-redundant level 2>; <cluster size L2>
        # e.g. ID   NRP0000016E; PRT; NR2; 5 SQ
        # e.g. ID   NRP_AX000635; PRT; NR1; 15 SQ
        fields = [
            data.strip() for data in line[self.HEADER_WIDTH :].strip()[:-3].split(";")
        ]
        assert len(fields) == 4  # noqa: S101
        consumer.locus(fields[0])
        consumer.residue_type(fields[1])  # semi-redundant
        consumer.data_file_division(fields[2])
        # TODO - Record cluster size?

    def _feed_first_line_patents_kipo(self, consumer, line):
        # EMBL format patent sequence from KIPO, e.g.
        # ftp://ftp.ebi.ac.uk/pub/databases/patentdata/kipo_prt.dat.gz
        #
        # e.g. ID   DI500001       STANDARD;      PRT;   111 AA.
        #
        # This follows the style of _feed_first_line_old
        assert line[: self.HEADER_WIDTH].rstrip() == "ID"  # noqa: S101
        fields = [line[self.HEADER_WIDTH :].split(None, 1)[0]]
        fields.extend(line[self.HEADER_WIDTH :].split(None, 1)[1].split(";"))
        fields = [entry.strip() for entry in fields]
        """
        The tokens represent:

           0. Primary accession number
           (space sep)
           1. ??? (e.g. standard)
           (semi-colon)
           2. Molecule type (protein)? Division? Always 'PRT'
           3. Sequence length (e.g. '111 AA.')
        """
        consumer.locus(fields[0])  # Should we also call the accession consumer?
        # consumer.molecule_type(fields[2])
        self._feed_seq_length(consumer, fields[3])

    def _feed_first_line_old(self, consumer, line):
        # Expects an ID line in the style before 2006, e.g.
        # ID   SC10H5 standard; DNA; PRO; 4870 BP.
        # ID   BSUB9999   standard; circular DNA; PRO; 4214630 BP.
        assert line[: self.HEADER_WIDTH].rstrip() == "ID"  # noqa: S101
        fields = [line[self.HEADER_WIDTH :].split(None, 1)[0]]
        fields.extend(line[self.HEADER_WIDTH :].split(None, 1)[1].split(";"))
        fields = [entry.strip() for entry in fields]
        """
        The tokens represent:

           0. Primary accession number
           (space sep)
           1. ??? (e.g. standard)
           (semi-colon)
           2. Topology and/or Molecule type (e.g. 'circular DNA' or 'DNA')
           3. Taxonomic division (e.g. 'PRO')
           4. Sequence length (e.g. '4639675 BP.')

        """
        consumer.locus(fields[0])  # Should we also call the accession consumer?
        consumer.residue_type(fields[2])
        if "circular" in fields[2]:
            consumer.topology("circular")
            consumer.molecule_type(fields[2].replace("circular", "").strip())
        elif "linear" in fields[2]:
            consumer.topology("linear")
            consumer.molecule_type(fields[2].replace("linear", "").strip())
        else:
            consumer.molecule_type(fields[2].strip())
        consumer.data_file_division(fields[3])
        self._feed_seq_length(consumer, fields[4])

    def _feed_first_line_new(self, consumer, line):
        # Expects an ID line in the style introduced in 2006, e.g.
        # ID   X56734; SV 1; linear; mRNA; STD; PLN; 1859 BP.
        # ID   CD789012; SV 4; linear; genomic DNA; HTG; MAM; 500 BP.
        assert line[: self.HEADER_WIDTH].rstrip() == "ID"  # noqa: S101
        fields = [data.strip() for data in line[self.HEADER_WIDTH :].strip().split(";")]
        assert len(fields) == 7  # noqa: S101
        """
        The tokens represent:

           0. Primary accession number
           1. Sequence version number
           2. Topology: 'circular' or 'linear'
           3. Molecule type (e.g. 'genomic DNA')
           4. Data class (e.g. 'STD')
           5. Taxonomic division (e.g. 'PRO')
           6. Sequence length (e.g. '4639675 BP.')

        """

        consumer.locus(fields[0])

        # Call the accession consumer now, to make sure we record
        # something as the record.id, in case there is no AC line
        consumer.accession(fields[0])

        # TODO - How to deal with the version field?  At the moment the consumer
        # will try and use this for the ID which isn't ideal for EMBL files.
        version_parts = fields[1].split()
        if (
            len(version_parts) == 2
            and version_parts[0] == "SV"
            and version_parts[1].isdigit()
        ):
            consumer.version_suffix(version_parts[1])

        # Based on how the old GenBank parser worked, merge these two:
        consumer.residue_type(" ".join(fields[2:4]))  # Semi-obsolete

        consumer.topology(fields[2])
        consumer.molecule_type(fields[3])

        # consumer.xxx(fields[4]) # TODO - What should we do with the data class?

        consumer.data_file_division(fields[5])

        self._feed_seq_length(consumer, fields[6])

    @staticmethod
    def _feed_seq_length(consumer, text):
        length_parts = text.split()
        if len(length_parts) != 2:
            raise ValueError(f"Invalid sequence length string {text!r}")
        if length_parts[1].upper() not in ["BP", "BP.", "AA", "AA."]:
            raise ValueError(
                f"Expected sequence length in BP or AA, not {length_parts[1]!r}"
            )
        consumer.size(length_parts[0])

    def _feed_header_lines(self, consumer, lines):
        consumer_dict = _EMBL_CONSUMER_DICT
        special_handlers = _EMBL_SPECIAL_HANDLERS
        indent = self.EMBL_INDENT
        for line in lines:
            line_type = line[:indent].strip()
            data = line[indent:].strip()
            handler = special_handlers.get(line_type)
            if handler is not None:
                handler(consumer, data)
            elif line_type in consumer_dict:
                getattr(consumer, consumer_dict[line_type])(data)
            elif self.debug:
                print(f"Ignoring EMBL header line:\n{line}")

    def _feed_misc_lines(self, consumer, lines):
        # TODO - Should we do something with the information on the SQ line(s)?
        lines.append("")
        line_iter = iter(lines)
        try:
            for line in line_iter:
                if line.startswith("CO   "):
                    line = line[5:].strip()
                    # Join the lines once: adding each line to a string
                    # takes quadratic time on PyPy.
                    contig_parts = [line]
                    while True:
                        line = next(line_iter)
                        if not line:
                            break
                        elif line.startswith("CO   "):
                            # Don't need to preserve the whitespace here.
                            contig_parts.append(line[5:].strip())
                        else:
                            raise ValueError(
                                "Expected CO (contig) continuation line, got:\n" + line
                            )
                    consumer.contig_location("".join(contig_parts))
                if line.startswith("SQ   Sequence "):
                    # e.g.
                    # SQ   Sequence 219 BP; 82 A; 48 C; 33 G; 45 T; 11 other;
                    #
                    # Or, EMBL-bank patent, e.g.
                    # SQ   Sequence 465 AA; 3963407aa91d3a0d622fec679a4524e0; MD5;
                    self._feed_seq_length(
                        consumer, line[14:].rstrip().rstrip(";").split(";", 1)[0]
                    )
                    # TODO - Record the checksum etc?
            return
        except StopIteration:
            raise ValueError("Problem in misc lines before sequence") from None


class _ImgtScanner(EmblScanner):
    """For extracting chunks of information in IMGT (EMBL like) files (PRIVATE).

    IMGT files are like EMBL files but in order to allow longer feature types
    the features should be indented by 25 characters not 21 characters. In
    practice the IMGT flat files tend to use either 21 or 25 characters, so we
    must cope with both.

    This is private to encourage use of Bio.SeqIO rather than Bio.GenBank.
    """

    FEATURE_START_MARKERS = [
        "FH   Key             Location/Qualifiers",
        "FH   Key             Location/Qualifiers (from EMBL)",
        "FH   Key                 Location/Qualifiers",
        "FH",
    ]

    def _feed_first_line(self, consumer, line):
        assert line[: self.HEADER_WIDTH].rstrip() == "ID"  # noqa: S101
        if line[self.HEADER_WIDTH :].count(";") != 5:
            # Assume its an older EMBL-like line,
            return EmblScanner._feed_first_line(self, consumer, line)
        # Otherwise assume its the new (circa 2016) IMGT style
        # as used in the IPD-IMGT/HLA Database
        #
        # https://github.com/ANHIG/IMGTHLA/
        #
        # The key changes post 3.16 are the addition of an SV value
        # to the ID line, these additions should make the format more
        # similar to the ENA style.
        #
        # ID   HLA00001   standard; DNA; HUM; 3503 BP.
        #
        # becomes
        #
        # ID   HLA00001; SV 1; standard; DNA; HUM; 3503 BP.
        fields = [data.strip() for data in line[self.HEADER_WIDTH :].strip().split(";")]
        assert len(fields) == 6  # noqa: S101
        """
        The tokens represent:

           0. Primary accession number (eg 'HLA00001')
           1. Sequence version number (eg 'SV 1')
           2. ??? eg 'standard'
           3. Molecule type (e.g. 'DNA')
           4. Taxonomic division (e.g. 'HUM')
           5. Sequence length (e.g. '3503 BP.')
        """
        consumer.locus(fields[0])

        # See TODO on the EMBL _feed_first_line_new about version field
        version_parts = fields[1].split()
        if (
            len(version_parts) == 2
            and version_parts[0] == "SV"
            and version_parts[1].isdigit()
        ):
            consumer.version_suffix(version_parts[1])

        consumer.residue_type(fields[3])
        if "circular" in fields[3]:
            consumer.topology("circular")
            consumer.molecule_type(fields[3].replace("circular", "").strip())
        elif "linear" in fields[3]:
            consumer.topology("linear")
            consumer.molecule_type(fields[3].replace("linear", "").strip())
        else:
            consumer.molecule_type(fields[3].strip())
        consumer.data_file_division(fields[4])
        self._feed_seq_length(consumer, fields[5])

    # The lookbehind starts a match only at the first digit of a run, so a
    # long run of digits without ">" after it costs linear, not quadratic, time.
    _BAD_POSITION_RE = re.compile(r"(?<![0-9])([0-9]+)>")

    def _read_imgt_feature(self, line):
        """Read one IMGT feature starting at line; return (feature_tuple, next_line)."""
        if line[:2] != "FT":
            raise ValueError(f"Expected an FT line in the feature table, not {line!r}")
        try:
            feature_key, location_start = line[2:].strip().split()
        except ValueError:
            # e.g. "FT   TRANSMEMBRANE-REGION2163..2240\n"
            # Assume indent of 25 as per IMGT spec, with location starting at col 26.
            feature_key = line[2:25].strip()
            location_start = line[25:].strip()
        feature_lines = [location_start]
        indent = self.FEATURE_QUALIFIER_INDENT
        spacer = self.FEATURE_QUALIFIER_SPACER
        line = self.handle.readline()
        while line[:indent] == spacer or line.rstrip() == "":
            # cope with blank lines in the midst of a feature
            if not line:
                raise ValueError(
                    f"Premature end of file in the '{feature_key}' feature"
                )
            if line[:2] != "FT":
                raise ValueError(
                    f"Expected an FT line in the '{feature_key}' feature, "
                    f"not {line!r}"
                )
            feature_lines.append(line[indent:].strip())
            line = self.handle.readline()
        feature_key, location, qualifiers = self.parse_feature(
            feature_key, feature_lines
        )
        if ">" in location:
            # Common IMGT bug: "123>" instead of ">123" in a location string.
            location = self._BAD_POSITION_RE.sub(r">\1", location)
        return (feature_key, location, qualifiers), line

    def parse_features(self, skip=False):
        """Return list of tuples for the features (if present).

        Each feature is returned as a tuple (key, location, qualifiers)
        where key and location are strings (e.g. "CDS" and
        "complement(join(490883..490885,1..879))") while qualifiers
        is a list of two string tuples (feature qualifier keys and values).

        Assumes you have already read to the start of the features table.
        """
        if self.line.rstrip() not in self.FEATURE_START_MARKERS:
            if self.debug:
                print("Didn't find any feature table")
            return []

        while self.line.rstrip() in self.FEATURE_START_MARKERS:
            self.line = self.handle.readline()

        features = []
        line = self.line
        while True:
            if not line:
                raise ValueError("Premature end of line during features table")
            if line[: self.HEADER_WIDTH].rstrip() in self.SEQUENCE_HEADERS:
                if self.debug:
                    print("Found start of sequence")
                break
            line = line.rstrip()
            if line == "//":
                raise ValueError("Premature end of features table, marker '//' found")
            if line in self.FEATURE_END_MARKERS:
                if self.debug:
                    print("Found end of features")
                line = self.handle.readline()
                break
            if line[2 : self.FEATURE_QUALIFIER_INDENT].strip() == "":
                line = self.handle.readline()
                continue

            if skip:
                line = self.handle.readline()
                while (
                    line[: self.FEATURE_QUALIFIER_INDENT]
                    == self.FEATURE_QUALIFIER_SPACER
                ):
                    line = self.handle.readline()
            else:
                feature, line = self._read_imgt_feature(line)
                features.append(feature)
        self.line = line
        return features


class GenBankScanner(InsdcScanner):
    """For extracting chunks of information in GenBank files."""

    RECORD_START = "LOCUS       "
    HEADER_WIDTH = 12
    FEATURE_START_MARKERS = ["FEATURES             Location/Qualifiers", "FEATURES"]
    FEATURE_END_MARKERS: list[str] = []
    FEATURE_QUALIFIER_INDENT = 21
    FEATURE_QUALIFIER_SPACER = " " * FEATURE_QUALIFIER_INDENT
    SEQUENCE_HEADERS = [
        "CONTIG",
        "ORIGIN",
        "BASE COUNT",
        "WGS",
        "TSA",
        "TLS",
    ]  # trailing spaces removed

    GENBANK_INDENT = HEADER_WIDTH
    GENBANK_SPACER = " " * GENBANK_INDENT

    STRUCTURED_COMMENT_START = "-START##"
    STRUCTURED_COMMENT_END = "-END##"
    STRUCTURED_COMMENT_DELIM = " :: "

    def parse_footer(self):
        """Return a tuple containing a list of any misc strings, and the sequence."""
        if self.line[: self.HEADER_WIDTH].rstrip() not in self.SEQUENCE_HEADERS:
            raise ValueError(f"Footer format unexpected:  '{self.line}'")

        misc_lines = []
        while (
            self.line[: self.HEADER_WIDTH].rstrip() in self.SEQUENCE_HEADERS
            or self.line[: self.HEADER_WIDTH] == " " * self.HEADER_WIDTH
            or "WGS" == self.line[:3]
        ):
            misc_lines.append(self.line.rstrip())
            self.line = self.handle.readline()
            if not self.line:
                raise ValueError("Premature end of file")

        if self.line[: self.HEADER_WIDTH].rstrip() in self.SEQUENCE_HEADERS:
            raise ValueError(f"Eh? '{self.line}'")

        # Now just consume the sequence lines until reach the // marker
        # or a CONTIG line
        seq_lines = []
        append = seq_lines.append
        readline = self.handle.readline
        line = self.line
        while True:
            if not line:
                warnings.warn(
                    "Premature end of file in sequence data", BiopythonParserWarning
                )
                line = "//"
                break
            # Fast path for the standard ORIGIN layout: a right-aligned base
            # number in columns 0-8, a space in column 9, sequence after it.
            # Any other line falls through to the validating code below.
            if (
                len(line) > 10
                and line[9] == " "
                and (line[0] == " " or line[0].isdigit())
                and line[8].isdigit()
            ):
                if line[-1] == "\n" and line[-2].isalpha():
                    # Nothing to strip but the newline, so skip rstrip().
                    append(line[10:-1])
                else:
                    append(line[10:].rstrip())
                line = readline()
                continue
            line = line.rstrip()
            if not line:
                warnings.warn("Blank line in sequence data", BiopythonParserWarning)
                line = readline()
                continue
            if line == "//":
                break
            if line.startswith("CONTIG"):
                break
            if len(line) > 9 and line[9] != " ":
                # Some broken programs indent the sequence by one space too many
                # so try to get rid of that and test again.
                warnings.warn(
                    "Invalid indentation for sequence line", BiopythonParserWarning
                )
                line = line[1:]
                if len(line) > 9 and line[9] != " ":
                    raise ValueError(f"Sequence line mal-formed, '{line}'")
            append(line[10:])  # remove spaces later
            line = readline()

        self.line = line
        return misc_lines, "".join(seq_lines).replace(" ", "")

    def _check_locus_date(self, line, start, end, dash1, dash2):
        """Return True if a valid dd-MMM-yyyy date is present at line[start:end]."""
        if not line[start:end].strip():
            return False
        parse_date = True
        for pos in (dash1, dash2):
            if line[pos : pos + 1] != "-":
                parse_date = False
                warnings.warn(
                    f"LOCUS line does not contain - at position {pos + 1} in date:\n"
                    + line,
                    BiopythonParserWarning,
                )
        return parse_date

    def _split_locus_name_and_length(self, line, end_col):
        """Split the locus name and sequence length from line[GENBANK_INDENT:end_col]."""
        name_and_length = line[self.GENBANK_INDENT : end_col].split()
        if len(name_and_length) > 2:
            raise ValueError(
                "Cannot parse the name and length in the LOCUS line:\n" + line
            )
        if len(name_and_length) <= 1:
            raise ValueError("Name and length collide in the LOCUS line:\n" + line)
        return name_and_length[0], name_and_length[1]

    def _feed_first_line_old(self, consumer, line):
        """Parse old column-based GenBank LOCUS line (PRIVATE)."""
        if line[41:42] != " ":
            raise ValueError(
                "LOCUS line does not contain space at position 42:\n" + line
            )
        if line[42:51].strip() not in ("", "linear", "circular"):
            raise ValueError(
                "LOCUS line does not contain valid entry "
                "(linear, circular, ...):\n" + line
            )
        if line[51:52] != " ":
            raise ValueError(
                "LOCUS line does not contain space at position 52:\n" + line
            )
        parse_date = self._check_locus_date(line, 62, 73, 64, 68)
        name, length = self._split_locus_name_and_length(line, 29)
        if len(name) > 16:
            warnings.warn(
                "GenBank LOCUS line identifier over 16 characters",
                BiopythonParserWarning,
            )
        consumer.locus(name)
        consumer.size(length)
        if line[33:51].strip() == "" and line[29:33] == " aa ":
            consumer.residue_type("PROTEIN")
        else:
            consumer.residue_type(line[33:51].strip())
        consumer.molecule_type(line[33:41].strip())
        consumer.topology(line[42:51].strip())
        consumer.data_file_division(line[52:55])
        if parse_date:
            consumer.date(line[62:73])

    def _feed_first_line_new(self, consumer, line):
        """Parse newer 79-column GenBank LOCUS line (PRIVATE)."""
        if len(line) < 79:
            # JBEI genbank files seem to miss a division code and date (issue #1656)
            warnings.warn(
                f"Truncated LOCUS line found - is this correct?\n:{line!r}",
                BiopythonParserWarning,
            )
            line += " " * (79 - len(line))

        if line[44:47] not in ("   ", "ss-", "ds-", "ms-"):
            parts = line[self.GENBANK_INDENT :].split()
            if len(parts) >= 2:
                warnings.warn(
                    "LOCUS line does not have valid strand type "
                    "(Single stranded, ...) - falling back to minimal "
                    "parsing of name and size only:\n" + line,
                    BiopythonParserWarning,
                )
                consumer.locus(parts[0])
                consumer.size(parts[1])
                return
            raise ValueError(
                "LOCUS line does not have valid strand type "
                "and minimal fallback parsing failed:\n" + line
            )

        mol_upper = line[47:54].strip().upper()
        if not (
            mol_upper == ""
            or "DNA" in mol_upper
            or "RNA" in mol_upper
            or mol_upper == "NA"
        ):
            raise ValueError(
                "LOCUS line does not contain valid "
                "sequence type (DNA, RNA, ...):\n" + line
            )
        for pos in (54, 63, 67):
            if line[pos : pos + 1] != " ":
                raise ValueError(
                    f"LOCUS line does not contain space at position {pos + 1}:\n" + line
                )
        if line[55:63].strip() not in ("", "linear", "circular"):
            raise ValueError(
                "LOCUS line does not contain valid "
                "entry (linear, circular, ...):\n" + line
            )
        parse_date = self._check_locus_date(line, 68, 79, 70, 74)
        name, length = self._split_locus_name_and_length(line, 40)
        consumer.locus(name)
        consumer.size(length)

        if line[44:54].strip() == "" and line[40:44] == " aa ":
            consumer.residue_type(("PROTEIN " + line[54:63]).strip())
        else:
            consumer.residue_type(line[44:63].strip())

        consumer.molecule_type(line[44:54].strip())
        consumer.topology(line[55:63].strip())
        if line[64:76].strip():
            consumer.data_file_division(line[64:67])
        if parse_date:
            consumer.date(line[68:79])

    def _feed_first_line_space_separated(self, consumer, line):
        """Parse non-columnar / space-separated GenBank LOCUS lines (PRIVATE)."""
        splitline = line.split()
        if (
            len(splitline) == 8
            and splitline[3] in ("aa", "bp")
            and splitline[5] in ("linear", "circular")
        ):
            # Invalidly spaced GenBank LOCUS lines or extra-long accessions/lengths
            consumer.locus(splitline[1])
            if int(splitline[2]) > sys.maxsize:
                raise ValueError(
                    "Tried to load a sequence with a length %s, "
                    "your installation of python can only load "
                    "sesquences of length %s" % (splitline[2], sys.maxsize)
                )
            consumer.size(splitline[2])
            consumer.residue_type(splitline[4])
            consumer.topology(splitline[5])
            consumer.data_file_division(splitline[6])
            consumer.date(splitline[7])
            if len(line) < 80:
                warnings.warn(
                    "Attempting to parse malformed locus line:\n%r\n"
                    "Found locus %r size %r residue_type %r\n"
                    "Some fields may be wrong."
                    % (line, splitline[1], splitline[2], splitline[4]),
                    BiopythonParserWarning,
                )
        elif len(splitline) == 7 and splitline[3] in ("aa", "bp"):
            # EnsEMBL space-separated GenBank LOCUS lines
            consumer.locus(splitline[1])
            consumer.size(splitline[2])
            consumer.residue_type(splitline[4])
            consumer.data_file_division(splitline[5])
            consumer.date(splitline[6])
        elif len(splitline) >= 4 and splitline[3] in ("aa", "bp"):
            # EMBOSS seqret output where locus id overflows other fields
            warnings.warn(
                f"Malformed LOCUS line found - is this correct?\n:{line!r}",
                BiopythonParserWarning,
            )
            consumer.locus(splitline[1])
            consumer.size(splitline[2])
        elif len(splitline) >= 4 and splitline[-1] in ("aa", "bp"):
            # Pseudo-GenBank files like "LOCUS       RNA5 complete       1718 bp"
            warnings.warn(
                f"Malformed LOCUS line found - is this correct?\n:{line!r}",
                BiopythonParserWarning,
            )
            consumer.locus(line[5:].rsplit(None, 2)[0].strip())
            consumer.size(splitline[-2])
        else:
            raise ValueError("Did not recognise the LOCUS line layout:\n" + line)

    def _feed_first_line(self, consumer, line):
        """Scan over and parse GenBank LOCUS line (PRIVATE).

        This must cope with several variants, primarily the old and new column
        based standards from GenBank. Additionally EnsEMBL produces GenBank
        files where the LOCUS line is space separated rather that following
        the column based layout.

        We also try to cope with GenBank like files with partial LOCUS lines.

        As of release 229.0, the columns are no longer strictly in a given
        position. See GenBank format release notes:

            "Historically, the LOCUS line has had a fixed length and its
            elements have been presented at specific column positions...
            But with the anticipated increases in the lengths of accession
            numbers, and the advent of sequences that are gigabases long,
            maintaining the column positions will not always be possible and
            the overall length of the LOCUS line could exceed 79 characters."

        """
        if line[0 : self.GENBANK_INDENT] != "LOCUS       ":
            raise ValueError("LOCUS line does not start correctly:\n" + line)

        if line[29:33] in (" bp ", " aa ", " rc ") and line[55:62] == "       ":
            self._feed_first_line_old(consumer, line)
        elif line[40:44] in (" bp ", " aa ", " rc ") and line[54:64].strip() in (
            "",
            "linear",
            "circular",
        ):
            self._feed_first_line_new(consumer, line)
        elif line[self.GENBANK_INDENT :].strip().count(" ") == 0:
            # Truncated LOCUS line, e.g. EMBOSS "LOCUS       U00096" (bug 1762)
            locus_text = line[self.GENBANK_INDENT :].strip()
            if locus_text:
                consumer.locus(locus_text)
            else:
                warnings.warn(
                    f"Minimal LOCUS line found - is this correct?\n:{line!r}",
                    BiopythonParserWarning,
                )
        else:
            self._feed_first_line_space_separated(consumer, line)

    def _structured_comment_key(self, data):
        """Return the name on a structured comment START line, or None (PRIVATE).

        For example "##Assembly-Data-START##" gives "Assembly-Data", the text
        between the last "#" and the "-START##" ending the line. This gives
        the same result as re.search(r"([^#]+)-START##$", data).group(1), but
        in linear rather than quadratic time. Header lines have no trailing
        whitespace or newline, as parse_header strips them.
        """
        start = self.STRUCTURED_COMMENT_START
        if not data.endswith(start):
            return None
        return data[: -len(start)].rpartition("#")[2] or None

    def _split_structured_comment(self, data):
        r"""Split a structured comment line into its key and value (PRIVATE).

        For example "Assembly Method       :: SPAdes v. 3.1" gives
        ("Assembly Method", "SPAdes v. 3.1"). This gives the same result as
        re.search(r"(.+?)\s*::\s*(.*)", data).groups(), but in linear rather
        than quadratic time: the key is the text before the first "::" that
        follows the first character, less trailing whitespace but at least
        one character long, and the value is the text after it, less leading
        whitespace.
        """
        delim = self.STRUCTURED_COMMENT_DELIM.strip()
        index = data.find(delim, 1)
        if index == -1:
            raise ValueError(
                f"Malformed structured comment line, no key before {delim!r}: {data!r}"
            )
        key = data[:index].rstrip() or data[:1]
        return key, data[index + len(delim) :].lstrip()

    _HEADER_CONSUMER_DICT = {
        "DEFINITION": "definition",
        "ACCESSION": "accession",
        "NID": "nid",
        "PID": "pid",
        "DBSOURCE": "db_source",
        "KEYWORDS": "keywords",
        "SEGMENT": "segment",
        "SOURCE": "source",
        "AUTHORS": "authors",
        "CONSRTM": "consrtm",
        "PROJECT": "project",
        "TITLE": "title",
        "JOURNAL": "journal",
        "MEDLINE": "medline_id",
        "PUBMED": "pubmed_id",
        "REMARK": "remark",
    }

    _LINEAGE_ROOTS = (
        "Bacteria.",
        "Archaea.",
        "Eukaryota.",
        "Unclassified.",
        "Viruses.",
        "cellular organisms.",
        "other sequences.",
        "unclassified sequences.",
    )

    _MISC_PREFIXES = (
        ("TLS ", 3, "tls"),
        ("TSA ", 3, "tsa"),
        ("WGS ", 3, "wgs"),
        ("WGS_SCAFLD", 10, "add_wgs_scafld"),
    )

    def _feed_version(self, consumer, data, line_iter):
        """Parse VERSION line (version and optional GI) and return next line."""
        while "  " in data:
            data = data.replace("  ", " ")
        if " GI:" not in data:
            consumer.version(data)
        else:
            # No maxsplit: a second " GI:" must not end up in gi.
            ver, gi = data.split(" GI:")[:2]
            if self.debug:
                print("Version [" + ver + "], gi [" + gi + "]")
            consumer.version(ver)
            consumer.gi(gi)
        return next(line_iter)

    def _feed_dblink(self, consumer, data, line_iter):
        """Parse DBLINK section and return the next non-continuation line."""
        spacer = self.GENBANK_SPACER
        entry = data.strip()
        while True:
            next_line = next(line_iter)
            if next_line.startswith(spacer):
                if ":" not in next_line:
                    entry += " " + next_line.strip()
                else:
                    consumer.dblink(entry.strip())
                    entry = next_line
            else:
                consumer.dblink(entry.strip())
                return next_line

    def _feed_reference(self, consumer, data, line_iter):
        """Parse REFERENCE section (possibly multiline) and return next line."""
        indent = self.GENBANK_INDENT
        spacer = self.GENBANK_SPACER
        if self.debug > 1:
            print("Found reference [" + data + "]")
        data = data.strip()
        while True:
            line = next(line_iter)
            if line.startswith(spacer):
                data += " " + line[indent:]
                if self.debug > 1:
                    print("Extended reference text [" + data + "]")
            else:
                break
        while "  " in data:
            data = data.replace("  ", " ")
        space_idx = data.find(" ")
        if space_idx == -1:
            if self.debug > 2:
                print('Reference number "' + data + '"')
            consumer.reference_num(data)
        else:
            ref_num, ref_bases = data[:space_idx], data[space_idx + 1 :]
            if self.debug > 2:
                print(f'Reference number "{ref_num}", "{ref_bases}"')
            consumer.reference_num(ref_num)
            consumer.reference_bases(ref_bases)
        return line

    def _feed_organism(self, consumer, data, line_iter):
        """Parse ORGANISM and taxonomy lineage lines and return next line."""
        indent = self.GENBANK_INDENT
        spacer = self.GENBANK_SPACER
        organism_data = data
        lineage_data = ""
        while True:
            line = next(line_iter)
            if not line.startswith(spacer):
                break
            content = line[indent:]
            if lineage_data or ";" in line or content.strip() in self._LINEAGE_ROOTS:
                lineage_data += " " + content
            elif content.strip() != ".":
                organism_data += " " + content.strip()
        consumer.organism(organism_data)
        lineage_data = lineage_data.strip()
        if lineage_data == "" and self.debug > 1:
            print("Taxonomy line(s) missing or blank")
        consumer.taxonomy(lineage_data)
        return line

    def _feed_comment(self, consumer, first_line, line_iter):
        """Parse plain and/or structured COMMENT block and return next line."""
        indent = self.GENBANK_INDENT
        spacer = self.GENBANK_SPACER
        data = first_line[indent:]
        if self.debug > 1:
            print("Found comment")
        comment_list = []
        structured_comment_dict = defaultdict(dict)
        structured_comment_key = self._structured_comment_key(data)
        field = None
        if structured_comment_key is not None:
            if self.debug > 1:
                print("Found Structured Comment")
        else:
            comment_list.append(data)

        while True:
            line = next(line_iter)
            if not line.startswith(spacer):
                break
            data = line[indent:]
            if self.STRUCTURED_COMMENT_START in data:
                structured_comment_key = self._structured_comment_key(data)
                field = None
                if structured_comment_key is None:
                    comment_list.append(data)
            elif (
                structured_comment_key is not None
                and self.STRUCTURED_COMMENT_DELIM.strip() in data
            ):
                field, value = self._split_structured_comment(data)
                structured_comment_dict[structured_comment_key][field] = [value]
                if self.debug > 2:
                    print("Structured Comment continuation [" + data + "]")
            elif (
                structured_comment_key is not None
                and self.STRUCTURED_COMMENT_END not in data
            ):
                if field is None:
                    warnings.warn(
                        f"Structured comment not parsed on malformed header line: {line}",
                        BiopythonParserWarning,
                    )
                    continue
                structured_comment_dict[structured_comment_key][field].append(
                    line.strip()
                )
            elif self.STRUCTURED_COMMENT_END in data:
                structured_comment_key = None
            else:
                comment_list.append(data)
                if self.debug > 2:
                    print("Comment continuation [" + data + "]")

        if comment_list:
            consumer.comment(comment_list)
        if structured_comment_dict:
            for fields in structured_comment_dict.values():
                for key, value in fields.items():
                    fields[key] = " ".join(value)
            consumer.structured_comment(structured_comment_dict)
        return line

    def _feed_header_entry(self, consumer, line_type, data, line_iter):
        """Parse a standard multi-line header entry in _HEADER_CONSUMER_DICT."""
        indent = self.GENBANK_INDENT
        spacer = self.GENBANK_SPACER
        parts = None
        while True:
            line = next(line_iter)
            if line.startswith(spacer):
                if parts is None:
                    parts = [data, line[indent:]]
                else:
                    parts.append(line[indent:])
            else:
                if parts is not None:
                    data = " ".join(parts)
                # Strip syntax trailing period on DEFINITION (PR #616)
                if line_type == "DEFINITION" and data.endswith("."):
                    data = data[:-1]
                getattr(consumer, self._HEADER_CONSUMER_DICT[line_type])(data)
                return line

    def _feed_header_lines(self, consumer, lines):
        consumer_dict = self._HEADER_CONSUMER_DICT
        indent = self.GENBANK_INDENT
        lines = [_f for _f in lines if _f]
        lines.append("")  # helps avoid getting StopIteration all the time
        line_iter = iter(lines)
        try:
            line = next(line_iter)
            while line:
                line_type = line[:indent].strip()
                data = line[indent:].strip()
                if line_type == "VERSION":
                    line = self._feed_version(consumer, data, line_iter)
                elif line_type == "DBLINK":
                    line = self._feed_dblink(consumer, data, line_iter)
                elif line_type == "REFERENCE":
                    line = self._feed_reference(consumer, data, line_iter)
                elif line_type == "ORGANISM":
                    line = self._feed_organism(consumer, data, line_iter)
                elif line_type == "COMMENT":
                    line = self._feed_comment(consumer, line, line_iter)
                elif line_type in consumer_dict:
                    line = self._feed_header_entry(consumer, line_type, data, line_iter)
                else:
                    if self.debug:
                        print(f"Ignoring GenBank header line:\n{line}")
                    line = next(line_iter)
        except StopIteration:
            raise ValueError("Problem in header") from None

    def _feed_contig(self, consumer, line, line_iter):
        """Parse a multi-line CONTIG entry in misc lines (PRIVATE)."""
        contig_parts = [line[6:].strip()]
        while True:
            line = next(line_iter)
            if not line:
                break
            if line[: self.GENBANK_INDENT] == self.GENBANK_SPACER:
                contig_parts.append(line[self.GENBANK_INDENT :].rstrip())
            elif line.startswith("ORIGIN"):
                # Strange, seen this in GenPept files via Entrez gbwithparts
                origin = line[6:].strip()
                if origin:
                    consumer.origin_name(origin)
                break
            else:
                raise ValueError("Expected CONTIG continuation line, got:\n" + line)
        consumer.contig_location("".join(contig_parts))

    def _feed_misc_lines(self, consumer, lines):
        # Deals with a few misc lines between the features and the sequence
        lines.append("")
        line_iter = iter(lines)
        try:
            for line in line_iter:
                if line.startswith("BASE COUNT"):
                    data = line[10:].strip()
                    if data:
                        if self.debug:
                            print("base_count = " + data)
                        consumer.base_count(data)
                elif line.startswith("ORIGIN"):
                    data = line[6:].strip()
                    if data:
                        if self.debug:
                            print("origin_name = " + data)
                        consumer.origin_name(data)
                elif line.startswith("CONTIG"):
                    self._feed_contig(consumer, line, line_iter)
                else:
                    for prefix, offset, method in self._MISC_PREFIXES:
                        if line.startswith(prefix):
                            getattr(consumer, method)(line[offset:].strip())
                            break
        except StopIteration:
            raise ValueError("Problem in misc lines before sequence") from None
