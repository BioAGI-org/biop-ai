# Copyright 1999 by Jeffrey Chang.  All rights reserved.
# Copyright 2000 by Bertrand Frottier.  All rights reserved.
# Revisions 2005-2006 copyright Michiel de Hoon
# Revisions 2006-2009 copyright Peter Cock
# Revisions 2023 by Michiel de Hoon.  All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Code to parse BLAST XML output, and to parse the BLAST DTD file defining the XML.

The BLAST XML DTD file is available on the NCBI site at:
https://www.ncbi.nlm.nih.gov/dtd/NCBI_BlastOutput.dtd
"""

import html
import os.path
from collections import deque
from xml.parsers import expat

import numpy as np

from Bio import Entrez
from Bio.Align import Alignment
from Bio.Blast import Hit
from Bio.Blast import HSP
from Bio.Blast import Record
from Bio.Seq import Seq
from Bio.SeqFeature import SeqFeature
from Bio.SeqFeature import SimpleLocation
from Bio.SeqRecord import SeqRecord

_DTD_PREFIXES = (
    "BlastOutput_",
    "Iteration_",
    "Parameters_",
    "Statistics_",
    "Hit_",
    "Hsp_",
)
_DTD_KEEP_PREFIX = frozenset(
    ("BlastOutput_query-ID", "BlastOutput_query-def", "BlastOutput_query-len")
)
_SCHEMA_IGNORED_TAGS = frozenset(
    ("error", "Err", "code", "message", "subjects", "bl2seq")
)
_SCHEMA_TAG_ALIASES = {
    "params": "param",
    "search": "iterations",
    "Search": "Iteration",
    "query-title": "query-def",
    "title": "def",
}
_NOOP_START_TAGS = frozenset(
    ("hitdescr", "report", "search_target", "target", "results")
)
_NOOP_END_TAGS = frozenset(("report", "search_target", "target", "results"))
_EMPTY_END_TAGS = frozenset(
    ("param", "parameters", "iterations", "hits", "hsps", "statistics")
)

_VALID_QUERY_FRAMES = {
    "blastn": (1,),
    "megablast": (1,),
    "blastx": (-3, -2, -1, 1, 2, 3),
    "tblastx": (-3, -2, -1, 1, 2, 3),
    "blastp": (0,),
    "tblastn": (0,),
    "rpsblast": (0,),
    "psiblast": (0,),
}
_VALID_HIT_FRAMES = {
    "blastn": (-1, 1),
    "megablast": (-1, 1),
    "blastp": (0,),
    "blastx": (0,),
    "rpsblast": (0,),
    "psiblast": (0,),
    "tblastn": (-3, -2, -1, 1, 2, 3),
    "tblastx": (-3, -2, -1, 1, 2, 3),
}


def _make_param_end(key, converter):
    def _handler(self, name):
        self._records.param[key] = converter(self._characters)
        self._characters = ""

    return _handler


def _make_stat_end(key, converter):
    def _handler(self, name):
        self._stat[key] = converter(self._characters)
        self._characters = ""

    return _handler


def _make_hsp_end(attr, converter):
    def _handler(self, name):
        setattr(self._hsp, attr, converter(self._characters))
        self._characters = ""

    return _handler


def _check_residue_span(role, seq_tag, coord_from, coord_to, span, seq_data, line):
    if span != len(seq_data):
        raise ValueError(
            f"{role}-from {coord_from} and {role}-to {coord_to} "
            f"span {span} residues, expected "
            f"{len(seq_data)} to match {seq_tag}: line {line}"
        )


def _build_translated_feature(
    role,
    seq_tag,
    seq_id,
    coord_from,
    coord_to,
    frame,
    seq_len,
    data_len,
    loc_len,
    line,
):
    start = coord_from - 1
    end = coord_to
    if end - start != 3 * data_len:
        raise ValueError(
            f"{role}-from {coord_from} and {role}-to {coord_to} "
            f"span {end - start} nucleotides, expected "
            f"{3 * data_len} to code for the "
            f"{data_len} residues in {seq_tag}: line {line}"
        )
    coded_by = f"{seq_id}:{coord_from}..{coord_to}"
    if frame > 0 or (role == "hit" and frame == 0):
        if start % 3 != frame - 1:
            raise ValueError(
                f"{role}-from {coord_from} implies {role}-frame "
                f"{start % 3 + 1}, found {frame}: line {line}"
            )
    elif frame < 0:
        if (seq_len - end) % 3 != -frame - 1:
            raise ValueError(
                f"{role}-to {coord_to} on a {role} of length "
                f"{seq_len} implies {role}-frame "
                f"{-((seq_len - end) % 3 + 1)}, "
                f"found {frame}: line {line}"
            )
        coded_by = f"complement({coded_by})"
    return SeqFeature(
        SimpleLocation(0, loc_len), type="CDS", qualifiers={"coded_by": coded_by}
    )


class DTDHandler:
    """Parser for the BLAST XML DTD file."""

    def __init__(self):
        """Initialize the parser and parse the BLAST XML DTD file."""
        parser = expat.ParserCreate()
        parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_ALWAYS)
        parser.ExternalEntityRefHandler = self._externalEntityRefHandler
        self.parser = parser
        self.start_methods = {}
        self.end_methods = {}
        XMLHandler._dtd_methods = self.start_methods, self.end_methods

    def _elementDeclHandler(self, name, model):
        method_name = name
        if name not in _DTD_KEEP_PREFIX:
            # Note that NCBI_BlastOutput.dtd defines both BlastOutput_query-ID
            # and Iteration_query-ID, while NCBI_BlastOutput2.xsd defines
            # query-id only, which corresponds to Iteration_query-ID.
            # Same for BlastOutput_query-def and BlastOutput_query-len.
            for prefix in _DTD_PREFIXES:
                method_name = method_name.replace(prefix, "")
        method_name = method_name.lower().replace("-", "_")
        start_fn, end_fn = XMLHandler._get_element_handlers(method_name)
        self.start_methods[name] = start_fn
        self.end_methods[name] = end_fn

    def _externalEntityRefHandler(self, context, base, systemId, publicId):
        assert context is None  # noqa: S101
        assert base is None  # noqa: S101
        self.parseFile(systemId)
        return 1

    def parseFile(self, filename):
        """Parse a DTD file."""
        directory = Entrez.__path__[0]
        path = os.path.join(directory, "DTDs", filename)
        parser = self.parser.ExternalEntityParserCreate(None)
        parser.ElementDeclHandler = self._elementDeclHandler
        with open(path, "rb") as stream:
            parser.ParseFile(stream)


class SchemaHandler:
    """XML Schema parser used to parse NCBI_BlastOutput2.xsd.

    The XML Schema for Blast XML2 is available from
    https://www.ncbi.nlm.nih.gov/data_specs/schema_alt/NCBI_BlastOutput2.xsd
    """

    def __init__(self, parser):
        """Initialize the XML Schema parser."""
        self.parser = parser
        self.start_methods = {}
        self.end_methods = {}
        XMLHandler._schema_methods = self.start_methods, self.end_methods

    def _startElementHandler(self, name, attributes):
        """Found XML start tag.

        Arguments:
         - name       -- name of the tag
         - attributes -- tag attributes

        """
        if name == "http://www.w3.org/2001/XMLSchema include":
            filename = attributes["schemaLocation"]
            path = os.path.join(Entrez.__path__[0], "XSDs", filename)
            parser = expat.ParserCreate(namespace_separator=" ")
            parser.StartElementHandler = self._startElementHandler
            with open(path, "rb") as stream:
                parser.ParseFile(stream)
            return
        if name != "http://www.w3.org/2001/XMLSchema element":
            return
        tag = attributes.get("name")
        if tag is None or tag in _SCHEMA_IGNORED_TAGS:
            return
        key = f"http://www.ncbi.nlm.nih.gov {tag}"
        if tag == "BlastOutput2":
            self.start_methods[key] = XMLHandler._start_text
            self.end_methods[key] = XMLHandler._end_blastoutput_xml2
            return
        tag = _SCHEMA_TAG_ALIASES.get(tag, tag)
        method_name = tag.lower().replace("-", "_")
        start_fn, end_fn = XMLHandler._get_element_handlers(
            method_name, xml2=(tag == "eff-space")
        )
        self.start_methods[key] = start_fn
        self.end_methods[key] = end_fn


class _HSP_cache:
    __slots__ = (
        "num",
        "bit_score",
        "score",
        "evalue",
        "identity",
        "positive",
        "query_from",
        "query_to",
        "query_frame",
        "query_strand",
        "hit_from",
        "hit_to",
        "hit_frame",
        "hit_strand",
        "qseq",
        "hseq",
        "gaps",
        "align_len",
        "density",
        "midline",
    )


class XMLHandler:
    """Handler for BLAST XML data."""

    schema_namespace = "http://www.w3.org/2001/XMLSchema-instance"
    _schema_methods = None
    _dtd_methods = None

    _END_DISPATCH = {
        # Parameters
        **{
            name: _make_param_end(key, conv)
            for name, key, conv in (
                ("matrix", "matrix", str),
                ("expect", "expect", float),
                ("sc_match", "sc-match", int),
                ("sc_mismatch", "sc-mismatch", int),
                ("include", "include", float),
                ("gap_open", "gap-open", int),
                ("gap_extend", "gap-extend", int),
                ("filter", "filter", str),
                ("cbs", "cbs", int),
                ("db_gencode", "db-gencode", int),
                ("bl2seq_mode", "bl2seq-mode", int),
                ("query_gencode", "query-gencode", int),
                ("pattern", "pattern", str),
                ("entrez_query", "entrez-query", str),
            )
        },
        # Statistics
        **{
            name: _make_stat_end(key, conv)
            for name, key, conv in (
                ("db_num", "db-num", int),
                ("db_len", "db-len", int),
                ("hsp_len", "hsp-len", int),
                ("eff_space_xml2", "eff-space", int),
                ("kappa", "kappa", float),
                ("lambda", "lambda", float),
                ("entropy", "entropy", float),
            )
        },
        # HSP scalar fields
        **{
            attr: _make_hsp_end(attr, conv)
            for attr, conv in (
                ("bit_score", float),
                ("score", float),
                ("evalue", float),
                ("query_from", int),
                ("query_to", int),
                ("hit_from", int),
                ("hit_to", int),
                ("pattern_from", int),
                ("pattern_to", int),
                ("identity", int),
                ("positive", int),
                ("gaps", int),
                ("align_len", int),
                ("density", int),
                ("qseq", str),
                ("hseq", str),
                ("midline", str),
            )
        },
    }

    @classmethod
    def _get_element_handlers(cls, method_name, xml2=False):
        if method_name in _NOOP_START_TAGS:
            start_fn = cls._start_noop
        else:
            start_fn = getattr(cls, f"_start_{method_name}", cls._start_text)
        end_key = f"{method_name}_xml2" if xml2 else method_name
        if end_key in _NOOP_END_TAGS:
            end_fn = cls._end_noop
        elif end_key in _EMPTY_END_TAGS:
            end_fn = cls._end_empty
        elif end_key in cls._END_DISPATCH:
            end_fn = cls._END_DISPATCH[end_key]
        else:
            end_fn = getattr(cls, f"_end_{end_key}")
        return start_fn, end_fn

    def __init__(self, parser):
        """Initialize the expat parser."""
        parser.XmlDeclHandler = self._xmlDeclHandler
        parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_ALWAYS)
        self._parser = parser

    def _startNamespaceDeclHandler(self, prefix, uri):
        parser = self._parser
        if uri == XMLHandler.schema_namespace:
            # This is an xml schema
            parser.StartElementHandler = self._start_blastxml2

    def _endNamespaceDeclHandler(self, prefix):
        return

    def _start_blastxml2(self, name, attributes):
        """Process the XML schema (before processing the element)."""
        uri, localname = name.split(" ")
        if uri != "http://www.ncbi.nlm.nih.gov" or localname not in (
            "BlastXML2",
            "BlastOutput2",
        ):
            raise ValueError(
                "expected root element BlastXML2 or BlastOutput2 in namespace "
                "'http://www.ncbi.nlm.nih.gov', "
                f"found {localname!r} in namespace {uri!r}"
            )
        key = "%s schemaLocation" % XMLHandler.schema_namespace
        domain, url = attributes[key].split()
        if domain != "http://www.ncbi.nlm.nih.gov":
            raise ValueError(
                "expected schemaLocation for namespace "
                f"'http://www.ncbi.nlm.nih.gov', found {domain!r}"
            )
        if XMLHandler._schema_methods is None:
            filename = os.path.basename(url)
            path = os.path.join(Entrez.__path__[0], "XSDs", filename)
            parser = expat.ParserCreate(namespace_separator=" ")
            handler = SchemaHandler(parser)
            parser.StartElementHandler = handler._startElementHandler
            with open(path, "rb") as stream:
                parser.ParseFile(stream)
        self._start_methods, self._end_methods = XMLHandler._schema_methods
        parser = self._parser
        parser.StartElementHandler = self._startElementHandler
        parser.EndElementHandler = self._endElementHandler
        parser.CharacterDataHandler = self._characterDataHandler
        self._characters = ""

    # --- Generic start/end element handlers ---

    def _start_text(self, name, attributes):
        self._check_no_text(name)
        self._characters = ""

    def _start_noop(self, name, attributes):
        return

    def _end_empty(self, name):
        self._check_no_text(name, end=True)
        self._characters = ""

    def _end_noop(self, name):
        return

    # --- Specialized start handlers ---

    def _start_parameters(self, name, attributes):
        self._check_no_text(name)
        self._characters = ""
        self._records.param = {}

    def _start_iterations(self, name, attributes):
        self._records._cache = deque()
        self._check_no_text(name)
        self._characters = ""

    def _start_iteration(self, name, attributes):
        if self._program == "psiblast" and name == "http://www.ncbi.nlm.nih.gov Search":
            # PSIBLAST XML2 uses both <Iteration> and <Search>; ignore one
            return
        self._record = Record()

    def _start_hit(self, name, attributes):
        self._check_no_text(name)
        self._characters = ""
        self._alignments = Hit()

    def _start_description(self, name, attributes):
        self._alignments.targets = []

    def _start_hsp(self, name, attributes):
        self._check_no_text(name)
        self._characters = ""
        self._hsp = _HSP_cache()

    def _start_statistics(self, name, attributes):
        self._check_no_text(name)
        self._characters = ""
        self._stat = {}

    # --- Specialized end handlers ---

    def _end_blastoutput(self, name):
        self._check_no_text(name, end=True)
        parser = self._parser
        parser.StartElementHandler = None
        parser.EndElementHandler = None
        parser.CharacterDataHandler = None
        del self._characters
        del self._records
        del self._parser

    def _end_blastoutput_xml2(self, name):
        self._check_no_text(name, end=True)

    def _end_blastxml2(self, name):
        self._end_blastoutput(name)

    def _end_program(self, name):
        self._program = self._records.program = self._characters
        self._characters = ""

    def _end_version(self, name):
        self._records.version = self._characters
        self._characters = ""

    def _end_reference(self, name):
        self._records.reference = html.unescape(self._characters)
        self._characters = ""

    def _end_db(self, name):
        self._records.db = self._characters
        self._characters = ""

    def _end_blastoutput_query_id(self, name):
        self._records.query = SeqRecord(None, self._characters)
        self._characters = ""

    def _end_blastoutput_query_def(self, name):
        self._records.query.description = self._characters
        self._characters = ""

    def _end_blastoutput_query_len(self, name):
        self._records.query.seq = Seq(None, length=int(self._characters))
        self._characters = ""

    def _end_query_seq(self, name):
        seq = Seq(self._characters)
        self._characters = ""
        length = len(self._records.query.seq)
        if len(seq) != length:
            raise ValueError(
                f"expected a query sequence of length {length} (the query length), "
                f"found {len(seq)}: line {self._parser.CurrentLineNumber}"
            )
        self._records.query.seq = seq

    def _end_mbstat(self, name):
        self._check_no_text(name, end=True)
        self._characters = ""
        self._records.mbstat = self._stat
        del self._stat

    def _end_query_masking(self, name):
        self._check_no_text(name, end=True)
        self._characters = ""
        location = self._location
        del self._location
        self._record.query.features.append(SeqFeature(location, type="masking"))

    def _end_range(self, name):
        start = self._from - 1
        del self._from
        end = self._to
        del self._to
        self._location = SimpleLocation(start, end)

    def _end_from(self, name):
        self._from = int(self._characters)
        self._characters = ""

    def _end_to(self, name):
        self._to = int(self._characters)
        self._characters = ""

    def _end_iteration(self, name):
        self._check_no_text(name, end=True)
        self._characters = ""
        if self._program == "psiblast" and name == "http://www.ncbi.nlm.nih.gov Search":
            # PSIBLAST XML2 uses both <Iteration> and <Search>; ignore one
            return
        self._records._cache.append(self._record)
        del self._record

    def _end_iter_num(self, name):
        self._record.num = int(self._characters)
        self._characters = ""

    def _end_query_id(self, name):
        self._record.query = SeqRecord(None, self._characters)
        self._characters = ""

    def _end_query_def(self, name):
        self._record.query.description = self._characters
        self._characters = ""

    def _end_query_len(self, name):
        self._record.query.seq = Seq(None, length=int(self._characters))
        self._characters = ""

    def _end_hit(self, name):
        self._check_no_text(name, end=True)
        self._characters = ""
        hit = self._alignments
        del self._alignments
        self._record.append(hit)

    def _end_description(self, name):
        self._alignments.target = self._alignments.targets[0]

    def _end_hitdescr(self, name):
        self._alignments.targets.append(self._alignments.target)

    def _end_id(self, name):
        self._alignments.target = SeqRecord(None, self._characters)
        self._characters = ""

    def _end_def(self, name):
        self._alignments.target.description = self._characters
        self._characters = ""

    def _end_taxid(self, name):
        self._alignments.target.annotations["taxid"] = int(self._characters)
        self._characters = ""

    def _end_sciname(self, name):
        self._alignments.target.annotations["sciname"] = self._characters
        self._characters = ""

    def _end_accession(self, name):
        self._alignments.target.name = self._characters
        self._characters = ""

    def _end_len(self, name):
        seq = Seq(None, length=int(self._characters))
        alignments = self._alignments
        try:
            targets = alignments.targets
        except AttributeError:
            # XML
            alignments.target.seq = seq
        else:
            # XML2
            for target in targets:
                target.seq = seq
        self._characters = ""

    def _end_num(self, name):
        try:
            element = self._hsp
        except AttributeError:
            element = self._alignments
        element.num = int(self._characters)
        self._characters = ""

    def _end_query_strand(self, name):
        query_strand = self._characters
        if query_strand != "Plus":
            raise ValueError(
                f"unexpected value {query_strand!r} in tag <query-strand> "
                "(expected 'Plus')"
            )
        self._hsp.query_strand = query_strand
        self._characters = ""

    def _end_hit_strand(self, name):
        hit_strand = self._characters
        if hit_strand not in ("Plus", "Minus"):
            raise ValueError(
                f"unexpected value {hit_strand!r} in tag <hit-strand> "
                "(expected 'Plus' or 'Minus')"
            )
        self._hsp.hit_strand = hit_strand
        self._characters = ""

    def _validate_frame(self, valid_by_program, tag):
        frame = int(self._characters)
        program = self._program
        if frame not in valid_by_program.get(program, ()):
            raise ValueError(
                f"unexpected value {frame} in tag <{tag}> for program {program}"
            )
        self._characters = ""
        return frame

    def _end_query_frame(self, name):
        self._hsp.query_frame = self._validate_frame(
            _VALID_QUERY_FRAMES, "Hsp_query-frame"
        )

    def _end_hit_frame(self, name):
        self._hsp.hit_frame = self._validate_frame(_VALID_HIT_FRAMES, "Hsp_hit-frame")

    def _populate_hsp_query(
        self, hsp, query, query_length, query_seq_data, coordinates, line
    ):
        program = self._program
        query_start = hsp.query_from - 1
        query_end = hsp.query_to
        if program in ("blastx", "tblastx"):
            feature = _build_translated_feature(
                "query",
                "qseq",
                query.id,
                hsp.query_from,
                hsp.query_to,
                hsp.query_frame,
                query_length,
                len(query_seq_data),
                len(query_seq_data),
                line,
            )
            query.features.append(feature)
            return query_seq_data
        coordinates[1, :] += query_start
        _check_residue_span(
            "query",
            "qseq",
            hsp.query_from,
            hsp.query_to,
            query_end - query_start,
            query_seq_data,
            line,
        )
        if program == "blastn":
            try:
                query_strand = hsp.query_strand
            except AttributeError:
                pass  # v1 XML
            else:
                assert query_strand == "Plus"  # noqa: S101
        return {query_start: query_seq_data}

    def _populate_hsp_target(
        self, hsp, target, target_length, target_seq_data, coordinates, line
    ):
        program = self._program
        if program in ("blastn", "megablast"):
            try:
                target_strand = hsp.hit_strand
            except AttributeError:
                target_strand = "Plus" if hsp.hit_frame == +1 else "Minus"
            if target_strand == "Plus":
                target_start, target_end = hsp.hit_from - 1, hsp.hit_to
                coordinates[0, :] += target_start
                _check_residue_span(
                    "hit",
                    "hseq",
                    hsp.hit_from,
                    hsp.hit_to,
                    target_end - target_start,
                    target_seq_data,
                    line,
                )
                target.seq = Seq({target_start: target_seq_data}, target_length)
            elif target_strand == "Minus":
                target_start, target_end = hsp.hit_to - 1, hsp.hit_from
                coordinates[0, :] = target_end - coordinates[0, :]
                _check_residue_span(
                    "hit",
                    "hseq",
                    hsp.hit_from,
                    hsp.hit_to,
                    target_end - target_start,
                    target_seq_data,
                    line,
                )
                seq = Seq({target_length - target_end: target_seq_data}, target_length)
                target.seq = seq.reverse_complement()
        elif program in ("blastp", "blastx", "rpsblast", "psiblast"):
            target_start, target_end = hsp.hit_from - 1, hsp.hit_to
            coordinates[0, :] += target_start
            _check_residue_span(
                "hit",
                "hseq",
                hsp.hit_from,
                hsp.hit_to,
                target_end - target_start,
                target_seq_data,
                line,
            )
            target.seq = Seq({target_start: target_seq_data}, target_length)
        elif program in ("tblastn", "tblastx"):
            feature = _build_translated_feature(
                "hit",
                "hseq",
                target.id,
                hsp.hit_from,
                hsp.hit_to,
                hsp.hit_frame,
                target_length,
                len(target_seq_data),
                target_length,
                line,
            )
            target.features.append(feature)
            target.seq = Seq(target_seq_data, target_length)
        else:
            raise RuntimeError("Unexpected program name '%s'" % program)

    def _end_hsp(self, name):
        self._check_no_text(name, end=True)
        self._characters = ""
        line = self._parser.CurrentLineNumber  # of </Hsp>, for error messages
        hsp = self._hsp
        del self._hsp
        src_query = self._record.query
        if src_query is None:
            src_query = self._records.query
        query_length = len(src_query.seq)
        query = SeqRecord(None, src_query.id, description=src_query.description)
        src_target = self._alignments.target
        target_length = len(src_target.seq)
        target = SeqRecord(
            None, src_target.id, src_target.name, description=src_target.description
        )
        query_seq_aligned = hsp.qseq.encode()
        target_seq_aligned = hsp.hseq.encode()
        try:
            align_len = hsp.align_len
        except AttributeError:  # PSIBLAST XML2
            if query_seq_aligned or target_seq_aligned:
                raise ValueError(
                    "expected empty qseq and hseq in an HSP without align-len, "
                    f"found lengths {len(query_seq_aligned)} and "
                    f"{len(target_seq_aligned)}: line {line}"
                )
            query_seq_data = None
            target.seq = Seq(None, target_length)
            coordinates = np.empty((2, 0), dtype=int)
        else:
            if (
                len(query_seq_aligned) != align_len
                or len(target_seq_aligned) != align_len
            ):
                raise ValueError(
                    f"expected qseq and hseq of length {align_len} (the align-len), "
                    f"found lengths {len(query_seq_aligned)} and "
                    f"{len(target_seq_aligned)}: line {line}"
                )
            (
                (target_seq_data, query_seq_data),
                coordinates,
            ) = Alignment.parse_printed_alignment(
                [target_seq_aligned, query_seq_aligned]
            )
            query_seq_data = self._populate_hsp_query(
                hsp, query, query_length, query_seq_data, coordinates, line
            )
            self._populate_hsp_target(
                hsp, target, target_length, target_seq_data, coordinates, line
            )
        query.seq = Seq(query_seq_data, query_length)
        alignment = HSP([target, query], coordinates)
        alignment.num = hsp.num
        alignment.score = hsp.score
        annotations = {
            "bit score": hsp.bit_score,
            "evalue": hsp.evalue,
            "identity": hsp.identity,
        }
        for attr in ("positive", "gaps", "midline"):
            try:
                annotations[attr] = getattr(hsp, attr)
            except AttributeError:
                pass
        alignment.annotations = annotations
        self._alignments.append(alignment)

    def _end_stat(self, name):
        self._check_no_text(name, end=True)
        self._characters = ""
        self._record.stat = self._stat
        del self._stat

    def _end_message(self, name):
        self._record.message = self._characters
        self._characters = ""

    def _end_eff_space(self, name):
        characters = self._characters
        self._stat["eff-space"] = (
            int(characters) if characters.isdigit() else float(characters)
        )
        self._characters = ""

    def _xmlDeclHandler(self, version, encoding, standalone):
        parser = self._parser
        parser.ExternalEntityRefHandler = self._externalEntityRefHandler
        parser.StartNamespaceDeclHandler = self._startNamespaceDeclHandler
        parser.EndNamespaceDeclHandler = self._endNamespaceDeclHandler
        parser.StartElementHandler = self._startElementHandler
        parser.EndElementHandler = self._endElementHandler
        parser.CharacterDataHandler = self._characterDataHandler
        self._characters = ""
        parser.XmlDeclHandler = None

    def _externalEntityRefHandler(self, context, base, systemId, publicId):
        """Handle the DTD declaration."""
        if context is not None:
            # a general entity reference, not the DTD named in the DOCTYPE
            raise ValueError(
                f"unexpected reference to external entity {systemId!r} outside "
                f"the DOCTYPE declaration: line {self._parser.CurrentLineNumber}"
            )
        assert base is None  # noqa: S101
        if systemId not in (
            "NCBI_BlastOutput.dtd",
            "http://www.ncbi.nlm.nih.gov/dtd/NCBI_BlastOutput.dtd",
            "https://www.ncbi.nlm.nih.gov/dtd/NCBI_BlastOutput.dtd",
        ):
            raise ValueError("output from legacy BLAST program")
        if publicId != "-//NCBI//NCBI BlastOutput/EN":
            raise ValueError(
                "expected public identifier '-//NCBI//NCBI BlastOutput/EN' "
                f"for the BLAST DTD, found {publicId!r}"
            )
        if XMLHandler._dtd_methods is None:
            handler = DTDHandler()
            handler.parseFile("NCBI_BlastOutput.dtd")
            self._parser.ExternalEntityRefHandler = None
        self._start_methods, self._end_methods = XMLHandler._dtd_methods
        return 1

    def _startElementHandler(self, name, attributes):
        """Found XML start tag.

        Arguments:
         - name       -- name of the tag
         - attributes -- tag attributes

        """
        method = self._start_methods.get(name)
        if method is None:
            raise ValueError(
                f"Failed to find method for {name} ({self._start_methods.keys()})"
            )
        method(self, name, attributes)

    def _endElementHandler(self, name):
        """Found XML end tag.

        Arguments:
         - name -- tag name

        """
        method = self._end_methods.get(name)
        if method is None:
            raise ValueError("Failed to find method for %s" % name)
        method(self, name)

    def _characterDataHandler(self, characters):
        """Found some text.

        Arguments:
         - characters -- characters read

        """
        self._characters += characters

    def _check_no_text(self, name, end=False):
        """Raise ValueError if non-whitespace text precedes this tag (PRIVATE).

        Pass end=True from an end-element handler, so that the message
        names the closing tag.
        """
        text = self._characters.strip()
        if text:
            tag = name.split(" ")[-1]  # drop the XML2 namespace
            slash = "/" if end else ""
            parser = self._parser
            raise ValueError(
                f"unexpected text {text!r} before tag <{slash}{tag}>: "
                f"line {parser.CurrentLineNumber}, column {parser.CurrentColumnNumber}"
            )

    def __iter__(self):
        return self

    def __repr__(self):
        stream = getattr(self, "_stream", None)
        parser = getattr(self, "_parser", None)
        address = hex(id(self))
        if stream is None and parser is None:
            return f"<Bio.Blast._parser.XMLHandler object at {address} with no stream or parser>"
        if stream is None:
            return f"<Bio.Blast._parser.XMLHandler object at {address} with parser {parser} and no stream>"
        if parser is None:
            return f"<Bio.Blast._parser.XMLHandler object at {address} with stream {stream} and no parser>"
        return f"<Bio.Blast._parser.XMLHandler object at {address} with stream {stream} and parser {parser}>"
