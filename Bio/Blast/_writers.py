import html
from abc import ABC
from abc import abstractmethod
from html.entities import codepoint2name

from Bio.Seq import UndefinedSequenceError


def _xml_text(value):
    """Encode XML character data, keeping ordinary greater-than signs intact."""
    # Literal '>' is common between hit descriptions. Only ']]>' is reserved.
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace("]]>", "]]&gt;")
        .replace("\r", "&#13;")
        .encode()
    )


# BLAST citations use HTML names inside XML (e.g. Sch&amp;auml;ffer).
# Leave characters without an HTML name in UTF-8.
_REFERENCE_ENTITIES = {
    code: f"&amp;{name};" for code, name in codepoint2name.items() if code >= 128
}


def _parse_coded_by(seq_record, length):
    """Extract 1-based (start, end) coordinates and frame from a coded_by feature."""
    coded_by = seq_record.features[0].qualifiers["coded_by"]
    if coded_by.startswith("complement("):
        if not coded_by.endswith(")"):
            raise ValueError(
                f"expected coded_by qualifier {coded_by!r} to end with ')'"
            )
        coded_by = coded_by[11:-1]
        strand = -1
    else:
        strand = +1
    _, from_to = coded_by.split(":")
    coord_from, coord_to = (int(x) for x in from_to.split(".."))
    if strand == +1:
        frame = (coord_from - 1) % 3 + 1
    else:
        frame = (coord_to - length) % -3 - 1
    return coord_from, coord_to, frame


def _resolve_hsp_coords(seq_record, coord_from, coord_to, length, mode):
    """Resolve 1-based (from, to, frame) for one side of an HSP."""
    if mode == "nucl":
        if coord_from <= coord_to:
            return coord_from + 1, coord_to, 1
        return coord_from, coord_to + 1, -1
    if mode == "prot":
        return coord_from + 1, coord_to, 0
    return _parse_coded_by(seq_record, length)


_PARAM_FIELDS = (
    ("matrix", "param_matrix", True),
    ("expect", "param_expect", False),
    ("include", "param_include", False),
    ("sc-match", "param_sc_match", False),
    ("sc-mismatch", "param_sc_mismatch", False),
    ("gap-open", "param_gap_open", False),
    ("gap-extend", "param_gap_extend", False),
    ("filter", "param_filter", True),
    ("pattern", "param_pattern", True),
    ("entrez-query", "param_entrez_query", True),
    ("cbs", "param_cbs", False),
    ("query-gencode", "param_query_gencode", False),
    ("db-gencode", "param_db_gencode", False),
    ("bl2seq-mode", "param_bl2seq_mode", True),
)

_STAT_FIELDS = (
    ("db-num", "stat_db_num", False),
    ("db-len", "stat_db_len", False),
    ("hsp-len", "stat_hsp_len", False),
    ("eff-space", "stat_eff_space", True),
    ("kappa", "stat_kappa", False),
    ("lambda", "stat_lambda", False),
    ("entropy", "stat_entropy", False),
)

_PROGRAM_MODES = {
    "blastn": ("nucl", "nucl"),
    "megablast": ("nucl", "nucl"),
    "blastp": ("prot", "prot"),
    "rpsblast": ("prot", "prot"),
    "psiblast": ("prot", "prot"),
    "blastx": ("prot", "trans"),
    "tblastn": ("trans", "prot"),
    "tblastx": ("trans", "trans"),
}


class BaseXMLWriter(ABC):
    """XML Writer, abstract base class."""

    _TAGS = {}  # type: dict[str, bytes]

    def __init__(self, stream):
        """Init the stuff."""
        self.stream = stream

    def _emit(self, key, *args):
        template = self._TAGS.get(key)
        if template is None:
            return
        self.stream.write(template % args if args else template)

    def write(self, records):
        """Write the records."""
        program = records.program
        self._program = program
        self.stream.write(b'<?xml version="1.0"?>\n')
        self._emit("definition")
        self._emit("start_blastoutput")
        self._emit("program", _xml_text(program))
        self._emit("version", _xml_text(records.version))
        # The reader also applies html.unescape after parsing the XML.
        reference = html.escape(records.reference.replace("&", "&amp;"))
        reference = reference.translate(_REFERENCE_ENTITIES).encode()
        self._emit("reference", reference)
        self._emit("db", _xml_text(records.db))
        self._write_query(records)
        self._write_params(records.param)
        count = self._write_records(records)
        try:
            mbstat = records.mbstat
        except AttributeError:
            pass
        else:
            self._emit("start_mbstat")
            self._write_statistics(mbstat)
            self._emit("end_mbstat")
        self._emit("end_blastoutput")
        return count

    def _write_query(self, records):
        try:
            query = records.query
        except AttributeError:  # XML2
            return
        self._emit("query_id", _xml_text(query.id))
        self._emit("query_def", _xml_text(query.description))
        self._emit("query_len", len(query))
        try:
            query_seq = str(query.seq)
        except UndefinedSequenceError:
            pass
        else:
            self._emit("query_seq", _xml_text(query_seq))

    def _write_params(self, param):
        self._emit("start_param")
        for key, tag, is_text in _PARAM_FIELDS:
            value = param["expect"] if key == "expect" else param.get(key)
            if value is not None:
                self._emit(tag, _xml_text(str(value)) if is_text else value)
        self._emit("end_param")

    def _write_records(self, records):
        count = 0
        self._emit("start_iterations")
        for record in records:
            self._write_record(record)
            count += 1
        self._emit("end_iterations")
        return count

    def _write_record(self, record):
        self._start_iteration(record)
        query = record.query
        if query is None:
            query_length = None
        else:
            query_length = len(query.seq)
            self._emit("iteration_query_id", _xml_text(query.id))
            if query.description != "<unknown description>":
                self._emit("iteration_query_def", _xml_text(query.description))
            self._emit("iteration_query_len", query_length)
            for feature in query.features:
                if feature.type == "masking":
                    loc = feature.location
                    self._emit("iteration_query_masking", loc.start + 1, loc.end)
        self._emit("start_iteration_hits")
        for hit in record:
            self._write_hit(hit, query_length)
        self._emit("end_iteration_hits")
        try:
            stat = record.stat
        except AttributeError:
            pass
        else:
            self._emit("start_iteration_stat")
            self._write_statistics(stat)
            self._emit("end_iteration_stat")
        self._end_iteration()

    def _write_hit(self, hit, query_length):
        target = hit.target
        target_length = len(target.seq)
        self._emit("start_iteration_hit")
        self._emit("hit_num", hit.num)
        try:
            targets = hit.targets
        except AttributeError:  # XML
            self._emit("hit_id", _xml_text(target.id))
            self._emit("hit_def", _xml_text(target.description))
            self._emit("hit_accession", _xml_text(target.name))
        else:  # XML2
            self._emit("start_hit_targets")
            for target in targets:
                self._emit("start_hitdescr")
                self._emit("hit_id", _xml_text(target.id))
                self._emit("hit_accession", _xml_text(target.name))
                self._emit("hit_def", _xml_text(target.description))
                taxid = target.annotations.get("taxid")
                if taxid is not None:
                    self._emit("hit_taxid", taxid)
                sciname = target.annotations.get("sciname")
                if sciname is not None:
                    self._emit("hit_sciname", _xml_text(sciname))
                self._emit("end_hitdescr")
            self._emit("end_hit_targets")
        self._emit("hit_len", target_length)
        self._emit("start_hit_hsps")
        for hsp in hit:
            self._write_hsp(hsp, query_length, target_length)
        self._emit("end_hit_hsps")
        self._emit("end_iteration_hit")

    def _write_hsp(self, hsp, query_length, target_length):
        coordinates = hsp.coordinates
        if coordinates.shape[1] > 0:
            hit_from, query_from = coordinates[:, 0]
            hit_to, query_to = coordinates[:, -1]
            hit_mode, query_mode = _PROGRAM_MODES[self._program]
            hit_from, hit_to, hit_frame = _resolve_hsp_coords(
                hsp.target, hit_from, hit_to, target_length, hit_mode
            )
            query_from, query_to, query_frame = _resolve_hsp_coords(
                hsp.query, query_from, query_to, query_length, query_mode
            )
            hseq, qseq = hsp[0], hsp[1]
            align_len = len(hseq)
        else:
            # PSIBLAST XML2
            query_from = query_to = hit_from = hit_to = 0
            hseq = qseq = ""
            query_frame = hit_frame = align_len = None
        annotations = hsp.annotations
        self._emit("start_hsp")
        self._emit("hsp_num", hsp.num)
        self._emit("hsp_bit_score", str(annotations["bit score"]).encode())
        self._emit("hsp_score", hsp.score)
        self._emit("hsp_evalue", str(annotations["evalue"]).encode())
        self._emit("hsp_query_from", query_from)
        self._emit("hsp_query_to", query_to)
        self._emit("hsp_hit_from", hit_from)
        self._emit("hsp_hit_to", hit_to)
        if query_frame is not None:
            self._emit("hsp_query_frame", query_frame)
        if hit_frame is not None:
            self._emit("hsp_hit_frame", hit_frame)
        self._emit("hsp_identity", annotations["identity"])
        for key, tag in (
            ("positive", "hsp_positive"),
            ("gaps", "hsp_gaps"),
        ):
            value = annotations.get(key)
            if value is not None:
                self._emit(tag, value)
        if align_len is not None:
            self._emit("hsp_align_len", align_len)
        self._emit("hsp_qseq", _xml_text(qseq))
        self._emit("hsp_hseq", _xml_text(hseq))
        midline = annotations.get("midline")
        if midline is not None:
            self._emit("hsp_midline", _xml_text(midline))
        self._emit("end_hsp")

    def _write_statistics(self, stat):
        self.stream.write(b"    <Statistics>\n")
        for key, tag, as_str_bytes in _STAT_FIELDS:
            value = stat[key]
            self._emit(tag, str(value).encode() if as_str_bytes else value)
        self.stream.write(b"    </Statistics>\n")

    @abstractmethod
    def _start_iteration(self, record):
        return

    @abstractmethod
    def _end_iteration(self):
        return


class XMLWriter(BaseXMLWriter):
    """XML Writer."""

    _TAGS = {
        "definition": (
            b'<!DOCTYPE BlastOutput PUBLIC "-//NCBI//NCBI BlastOutput/EN" '
            b'"https://www.ncbi.nlm.nih.gov/dtd/NCBI_BlastOutput.dtd">\n'
        ),
        "start_blastoutput": b"<BlastOutput>\n",
        "end_blastoutput": b"</BlastOutput>\n",
        "program": b"<BlastOutput_program>%b</BlastOutput_program>\n",
        "version": b"<BlastOutput_version>%b</BlastOutput_version>\n",
        "reference": b"<BlastOutput_reference>%b</BlastOutput_reference>\n",
        "db": b"<BlastOutput_db>%b</BlastOutput_db>\n",
        "query_id": b"<BlastOutput_query-ID>%b</BlastOutput_query-ID>\n",
        "query_def": b"<BlastOutput_query-def>%b</BlastOutput_query-def>\n",
        "query_len": b"<BlastOutput_query-len>%d</BlastOutput_query-len>\n",
        "query_seq": b"<BlastOutput_query-seq>%b</BlastOutput_query-seq>\n",
        "start_param": b"  <BlastOutput_param>\n    <Parameters>\n",
        "end_param": b"    </Parameters>\n  </BlastOutput_param>\n",
        "start_iterations": b"<BlastOutput_iterations>\n",
        "end_iterations": b"</BlastOutput_iterations>\n",
        "start_mbstat": b"  <BlastOutput_mbstat>\n",
        "end_mbstat": b"  </BlastOutput_mbstat>\n",
        "iteration_num": b"  <Iteration_iter-num>%d</Iteration_iter-num>\n",
        "iteration_query_id": b"<Iteration_query-ID>%b</Iteration_query-ID>\n",
        "iteration_query_def": b"<Iteration_query-def>%b</Iteration_query-def>\n",
        "iteration_query_len": b"<Iteration_query-len>%d</Iteration_query-len>\n",
        "start_iteration_hits": b"<Iteration_hits>\n",
        "end_iteration_hits": b"</Iteration_hits>\n",
        "start_iteration_stat": b"  <Iteration_stat>\n",
        "end_iteration_stat": b"  </Iteration_stat>\n",
        "param_matrix": b"      <Parameters_matrix>%b</Parameters_matrix>\n",
        "param_expect": b"      <Parameters_expect>%g</Parameters_expect>\n",
        "param_include": b"      <Parameters_include>%g</Parameters_include>\n",
        "param_sc_match": b"      <Parameters_sc-match>%d</Parameters_sc-match>\n",
        "param_sc_mismatch": (
            b"      <Parameters_sc-mismatch>%d</Parameters_sc-mismatch>\n"
        ),
        "param_gap_open": b"      <Parameters_gap-open>%d</Parameters_gap-open>\n",
        "param_gap_extend": (
            b"      <Parameters_gap-extend>%d</Parameters_gap-extend>\n"
        ),
        "param_filter": b"      <Parameters_filter>%b</Parameters_filter>\n",
        "param_pattern": b"      <Parameters_pattern>%b</Parameters_pattern>\n",
        "param_entrez_query": (
            b"      <Parameters_entrez-query>%b</Parameters_entrez-query>\n"
        ),
        "stat_db_num": b"      <Statistics_db-num>%d</Statistics_db-num>\n",
        "stat_db_len": b"      <Statistics_db-len>%d</Statistics_db-len>\n",
        "stat_hsp_len": b"      <Statistics_hsp-len>%d</Statistics_hsp-len>\n",
        "stat_eff_space": b"      <Statistics_eff-space>%s</Statistics_eff-space>\n",
        "stat_kappa": b"      <Statistics_kappa>%r</Statistics_kappa>\n",
        "stat_lambda": b"      <Statistics_lambda>%r</Statistics_lambda>\n",
        "stat_entropy": b"      <Statistics_entropy>%r</Statistics_entropy>\n",
        "start_iteration_hit": b"<Hit>\n",
        "end_iteration_hit": b"</Hit>\n",
        "hit_num": b"  <Hit_num>%d</Hit_num>\n",
        "hit_id": b"  <Hit_id>%b</Hit_id>\n",
        "hit_def": b"  <Hit_def>%b</Hit_def>\n",
        "hit_accession": b"  <Hit_accession>%b</Hit_accession>\n",
        "hit_len": b"  <Hit_len>%d</Hit_len>\n",
        "start_hit_hsps": b"  <Hit_hsps>\n",
        "end_hit_hsps": b"  </Hit_hsps>\n",
        "start_hsp": b"    <Hsp>\n",
        "end_hsp": b"    </Hsp>\n",
        "hsp_num": b"    <Hsp_num>%d</Hsp_num>\n",
        "hsp_bit_score": b"    <Hsp_bit-score>%b</Hsp_bit-score>\n",
        "hsp_score": b"    <Hsp_score>%d</Hsp_score>\n",
        "hsp_evalue": b"    <Hsp_evalue>%b</Hsp_evalue>\n",
        "hsp_query_from": b"     <Hsp_query-from>%d</Hsp_query-from>\n",
        "hsp_query_to": b"     <Hsp_query-to>%d</Hsp_query-to>\n",
        "hsp_hit_from": b"     <Hsp_hit-from>%d</Hsp_hit-from>\n",
        "hsp_hit_to": b"     <Hsp_hit-to>%d</Hsp_hit-to>\n",
        "hsp_query_frame": b"     <Hsp_query-frame>%d</Hsp_query-frame>\n",
        "hsp_hit_frame": b"     <Hsp_hit-frame>%d</Hsp_hit-frame>\n",
        "hsp_identity": b"     <Hsp_identity>%d</Hsp_identity>\n",
        "hsp_positive": b"     <Hsp_positive>%d</Hsp_positive>\n",
        "hsp_gaps": b"     <Hsp_gaps>%d</Hsp_gaps>\n",
        "hsp_align_len": b"     <Hsp_align-len>%d</Hsp_align-len>\n",
        "hsp_qseq": b"      <Hsp_qseq>%b</Hsp_qseq>\n",
        "hsp_hseq": b"      <Hsp_hseq>%b</Hsp_hseq>\n",
        "hsp_midline": b"      <Hsp_midline>%b</Hsp_midline>\n",
    }

    def _start_iteration(self, record):
        self.stream.write(b"<Iteration>\n")
        self._emit("iteration_num", record.num)

    def _end_iteration(self):
        self.stream.write(b"</Iteration>\n")


class XML2Writer(BaseXMLWriter):
    """XML2 Writer."""

    _TAGS = {
        "start_blastoutput": (
            b"<BlastXML2\n"
            b'    xmlns="http://www.ncbi.nlm.nih.gov"\n'
            b'    xmlns:xs="http://www.w3.org/2001/XMLSchema-instance"\n'
            b'    xs:schemaLocation="http://www.ncbi.nlm.nih.gov '
            b'http://www.ncbi.nlm.nih.gov/data_specs/schema_alt/NCBI_BlastOutput2.xsd"\n'
            b">\n"
            b"<BlastOutput2>\n"
            b"  <report>\n"
            b"    <Report>\n"
        ),
        "end_blastoutput": (
            b"    </Report>\n  </report>\n</BlastOutput2>\n</BlastXML2>\n"
        ),
        "program": b"      <program>%b</program>\n",
        "version": b"      <version>%b</version>\n",
        "reference": b"      <reference>%b</reference>\n",
        "db": (
            b"      <search-target>\n"
            b"        <Target>\n"
            b"          <db>%b</db>\n"
            b"        </Target>\n"
            b"      </search-target>\n"
        ),
        "start_param": b"      <params>\n        <Parameters>\n",
        "end_param": b"        </Parameters>\n      </params>\n",
        "start_iterations": b"      <results>\n        <Results>\n",
        "end_iterations": b"        </Results>\n      </results>\n",
        "iteration_num": b"              <iter-num>%d</iter-num>\n",
        "iteration_query_id": b"              <query-id>%b</query-id>\n",
        "iteration_query_def": b"              <query-title>%b</query-title>\n",
        "iteration_query_len": b"              <query-len>%d</query-len>\n",
        "iteration_query_masking": (
            b"              <query-masking>\n"
            b"                <Range>\n"
            b"                  <from>%d</from>\n"
            b"                  <to>%d</to>\n"
            b"                </Range>\n"
            b"              </query-masking>\n"
        ),
        "start_iteration_hits": b"              <hits>\n",
        "end_iteration_hits": b"              </hits>\n",
        "start_iteration_stat": b"              <stat>\n",
        "end_iteration_stat": b"              </stat>\n",
        "param_matrix": b"          <matrix>%b</matrix>\n",
        "param_expect": b"          <expect>%g</expect>\n",
        "param_include": b"          <include>%g</include>\n",
        "param_sc_match": b"          <sc-match>%d</sc-match>\n",
        "param_sc_mismatch": b"          <sc-mismatch>%d</sc-mismatch>\n",
        "param_gap_open": b"          <gap-open>%d</gap-open>\n",
        "param_gap_extend": b"          <gap-extend>%d</gap-extend>\n",
        "param_filter": b"          <filter>%b</filter>\n",
        "param_pattern": b"          <pattern>%b</pattern>\n",
        "param_entrez_query": b"          <entrez-query>%b</entrez-query>\n",
        "param_cbs": b"          <cbs>%d</cbs>\n",
        "param_query_gencode": b"          <query-gencode>%d</query-gencode>\n",
        "param_db_gencode": b"          <db-gencode>%d</db-gencode>\n",
        "param_bl2seq_mode": b"          <bl2seq-mode>%b</bl2seq-mode>\n",
        "stat_db_num": b"                  <db-num>%d</db-num>\n",
        "stat_db_len": b"                  <db-len>%d</db-len>\n",
        "stat_hsp_len": b"                  <hsp-len>%d</hsp-len>\n",
        "stat_eff_space": b"                  <eff-space>%s</eff-space>\n",
        "stat_kappa": b"                  <kappa>%r</kappa>\n",
        "stat_lambda": b"                  <lambda>%r</lambda>\n",
        "stat_entropy": b"                  <entropy>%r</entropy>\n",
        "start_iteration_hit": b"                <Hit>\n",
        "end_iteration_hit": b"                </Hit>\n",
        "hit_num": b"                  <num>%d</num>\n",
        "start_hit_targets": b"                  <description>\n",
        "end_hit_targets": b"                  </description>\n",
        "start_hitdescr": b"                    <HitDescr>\n",
        "end_hitdescr": b"                    </HitDescr>\n",
        "hit_id": b"                      <id>%b</id>\n",
        "hit_def": b"                      <title>%b</title>\n",
        "hit_accession": b"                      <accession>%b</accession>\n",
        "hit_len": b"                  <len>%d</len>\n",
        "hit_taxid": b"                      <taxid>%d</taxid>\n",
        "hit_sciname": b"                      <sciname>%b</sciname>\n",
        "start_hit_hsps": b"                  <hsps>\n",
        "end_hit_hsps": b"                  </hsps>\n",
        "start_hsp": b"                    <Hsp>\n",
        "end_hsp": b"                    </Hsp>\n",
        "hsp_num": b"                      <num>%d</num>\n",
        "hsp_bit_score": b"                      <bit-score>%b</bit-score>\n",
        "hsp_score": b"                      <score>%d</score>\n",
        "hsp_evalue": b"                      <evalue>%b</evalue>\n",
        "hsp_query_from": b"                      <query-from>%d</query-from>\n",
        "hsp_query_to": b"                      <query-to>%d</query-to>\n",
        "hsp_hit_from": b"                      <hit-from>%d</hit-from>\n",
        "hsp_hit_to": b"                      <hit-to>%d</hit-to>\n",
        "hsp_query_frame": b"                      <query-frame>%d</query-frame>\n",
        "hsp_hit_frame": b"                      <hit-frame>%d</hit-frame>\n",
        "hsp_identity": b"                      <identity>%d</identity>\n",
        "hsp_positive": b"                      <positive>%d</positive>\n",
        "hsp_gaps": b"                      <gaps>%d</gaps>\n",
        "hsp_align_len": b"                      <align-len>%d</align-len>\n",
        "hsp_qseq": b"                      <qseq>%b</qseq>\n",
        "hsp_hseq": b"                      <hseq>%b</hseq>\n",
        "hsp_midline": b"                      <midline>%b</midline>\n",
    }

    def _start_iteration(self, record):
        try:
            num = record.num
        except AttributeError:
            pass
        else:  # PSIBLAST
            self.stream.write(b"            <Iteration>\n")
            self._emit("iteration_num", num)
        self.stream.write(b"      <search>\n        <Search>\n")

    def _end_iteration(self):
        self.stream.write(b"        </Search>\n      </search>\n")
        if self._program == "psiblast":
            self.stream.write(b"            </Iteration>\n")
