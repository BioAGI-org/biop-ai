# Copyright 2007 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Code to work with the sprotXX.dat file from SwissProt.

https://web.expasy.org/docs/userman.html

Classes:
 - Record             Holds SwissProt data.
 - Reference          Holds reference data from a SwissProt record.

Functions:
 - read               Read one SwissProt record
 - parse              Read multiple SwissProt records

"""

__all__ = [
    "FeatureTable",
    "Record",
    "Reference",
    "SwissProtParserError",
    "parse",
    "read",
]

import io
import re

from Bio.SeqFeature import Position
from Bio.SeqFeature import SeqFeature
from Bio.SeqFeature import SimpleLocation


class SwissProtParserError(ValueError):
    """An error occurred while parsing a SwissProt file."""

    def __init__(self, *args, line=None):
        """Create a SwissProtParserError object with the offending line."""
        super().__init__(*args)
        self.line = line


class Record:
    """Holds information from a SwissProt record.

    Attributes:
     - entry_name        Name of this entry, e.g. RL1_ECOLI.
     - data_class        Either 'STANDARD' or 'PRELIMINARY'.
     - molecule_type     Type of molecule, 'PRT',
     - sequence_length   Number of residues.
     - accessions        List of the accession numbers, e.g. ['P00321']
     - created           A tuple of (date, release).
     - sequence_update   A tuple of (date, release).
     - annotation_update A tuple of (date, release).
     - description       Free-format description.
     - gene_name         A list of dictionaries with keys 'Name', 'Synonyms',
                         'OrderedLocusNames' and 'ORFNames'.
     - organism          The source of the sequence.
     - organelle         The origin of the sequence.
     - organism_classification  The taxonomy classification.  List of strings.
       (http://www.ncbi.nlm.nih.gov/Taxonomy/)
     - taxonomy_id       A list of NCBI taxonomy id's.
     - host_organism     A list of names of the hosts of a virus, if any.
     - host_taxonomy_id  A list of NCBI taxonomy id's of the hosts, if any.
     - references        List of Reference objects.
     - comments          List of strings.
     - cross_references  List of tuples (db, id1[, id2][, id3]).  See the docs.
     - keywords          List of the keywords.
     - features          List of tuples (key name, from, to, description).
       from and to can be either integers for the residue
       numbers, '<', '>', or '?'
     - protein_existence Numerical value describing the evidence for the existence of the protein.
     - seqinfo           tuple of (length, molecular weight, CRC32 value)
     - sequence          The sequence.

    Examples
    --------
    >>> from Bio import SwissProt
    >>> example_filename = "SwissProt/P68308.txt"
    >>> with open(example_filename) as handle:
    ...     records = SwissProt.parse(handle)
    ...     for record in records:
    ...         print(record.entry_name)
    ...         print(record.accessions)
    ...         print(record.keywords)
    ...         print(record.organism)
    ...         print(record.sequence[:20] + "...")
    ...
    NU3M_BALPH
    ['P68308', 'P24973']
    ['Electron transport', 'Membrane', 'Mitochondrion', 'Mitochondrion inner membrane', 'NAD', 'Respiratory chain', 'Translocase', 'Transmembrane', 'Transmembrane helix', 'Transport', 'Ubiquinone']
    Balaenoptera physalus (Fin whale) (Balaena physalus).
    MNLLLTLLTNTTLALLLVFI...

    """

    def __init__(self):
        """Initialize the class."""
        self.entry_name = None
        self.data_class = None
        self.molecule_type = None
        self.sequence_length = None

        self.accessions = []
        self.created = None
        self.sequence_update = None
        self.annotation_update = None

        self.description = []
        self.gene_name = []
        self.organism = []
        self.organelle = ""
        self.organism_classification = []
        self.taxonomy_id = []
        self.host_organism = []
        self.host_taxonomy_id = []
        self.references = []
        self.comments = []
        self.cross_references = []
        self.keywords = []
        self.features = []
        self.protein_existence = ""

        self.seqinfo = None
        self.sequence = ""


class Reference:
    """Holds information from one reference in a SwissProt entry.

    Attributes:
     - number      Number of reference in an entry.
     - evidence    Evidence code.  List of strings.
     - positions   Describes extent of work.  List of strings.
     - comments    Comments.  List of (token, text).
     - references  References.  List of (dbname, identifier).
     - authors     The authors of the work.
     - title       Title of the work.
     - location    A citation for the work.

    """

    def __init__(self):
        """Initialize the class."""
        self.number = None
        self.positions = []
        self.comments = []
        self.references = []
        self.authors = []
        self.title = []
        self.location = []


class FeatureTable(SeqFeature):
    """Stores feature annotations for specific regions of the sequence.

    This is a subclass of SeqFeature, defined in Bio.SeqFeature, where the
    attributes are used as follows:

     - ``location``: location of the feature on the canonical or isoform
       sequence; the location is stored as an instance of SimpleLocation,
       defined in Bio.SeqFeature, with the ref attribute set to the isoform
       ID referring to the canonical or isoform sequence on which the feature
       is defined
     - ``id``: unique and stable identifier (FTId), only provided for features
       belonging to the types CARBOHYD, CHAIN, PEPTIDE, PROPEP, VARIANT, or
       VAR_SEQ
     - ``type``: indicates the type of feature, as defined by the UniProt
       Knowledgebase documentation:

        - ACT_SITE: amino acid(s) involved in the activity of an enzyme
        - BINDING:  binding site for any chemical group
        - CARBOHYD: glycosylation site; an FTId identifier to the GlyConnect
          database is provided if annotated there
        - CA_BIND:  calcium-binding region
        - CHAIN:    polypeptide chain in the mature protein
        - COILED:   coiled-coil region
        - COMPBIAS: compositionally biased region
        - CONFLICT: different sources report differing sequences
        - CROSSLNK: posttransationally formed amino acid bond
        - DISULFID: disulfide bond
        - DNA_BIND: DNA-binding region
        - DOMAIN:   domain, defined as a specific combination of secondary
          structures organized into a characteristic three-dimensional
          structure or fold
        - INIT_MET: initiator methionine
        - INTRAMEM: region located in a membrane without crossing it
        - HELIX:    alpha-, 3(10)-, or pi-helix secondary structure
        - LIPID:    covalent binding of a lipid moiety
        - METAL:    binding site for a metal ion
        - MOD_RES:  posttranslational modification (PTM) of a residue,
          annotated by the controlled vocabulary defined by the ptmlist.txt
          document on the UniProt website
        - MOTIF:    short sequence motif of biological interest
        - MUTAGEN:  site experimentally altered by mutagenesis
        - NON_CONS: non-consecutive residues
        - NON_STD:  non-standard amino acid
        - NON_TER:  the residue at an extremity of the sequence is not the
          terminal residue
        - NP_BIND:  nucleotide phosphate-binding region
        - PEPTIDE:  released active mature polypeptide
        - PROPEP:   any processed propeptide
        - REGION:   region of interest in the sequence
        - REPEAT:   internal sequence repetition
        - SIGNAL:   signal sequence (prepeptide)
        - SITE:     amino-acid site of interest not represented by another
          feature key
        - STRAND:   beta-strand secondary structure; either a hydrogen-bonded
          extended beta strand or a residue in an isolated beta-bridge
        - TOPO_DOM: topological domain
        - TRANSIT:  transit peptide (mitochondrion, chloroplast, thylakoid,
          cyanelle, peroxisome, etc.)
        - TRANSMEM: transmembrane region
        - TURN:     H-bonded turn (3-, 4-, or 5-turn)
        - UNSURE:   uncertainties in the sequence
        - VARIANT:  sequence variant; an FTId is provided for protein sequence
          variants of Hominidae (great apes and humans)
        - VAR_SEQ:  sequence variant produced by alternative splicing,
          alternative promoter usage, alternative initiation, or ribosomal
          frameshifting
        - ZN_FING:  zinc finger region

     - ``qualifiers``: a dictionary of additional information, which may include
       the feature evidence and free-text notes. While SwissProt includes the
       feature identifier code (FTId) as a qualifier, it is stored as the
       attribute ID of the FeatureTable object.

    """


def parse(source):
    """Read multiple SwissProt records from file.

    Argument source is a file-like object or a path to a file.

    Returns a generator object which yields Bio.SwissProt.Record() objects.
    """
    handle = _open(source)
    try:
        while True:
            record = _read(handle)
            if not record:
                return
            yield record
    finally:
        if handle is not source:
            handle.close()


def read(source):
    """Read one SwissProt record from file.

    Argument source is a file-like object or a path to a file.

    Returns a Record() object.
    """
    handle = _open(source)
    try:
        record = _read(handle)
        if not record:
            raise ValueError("No SwissProt record found")
        # We should have reached the end of the record by now.
        # Try to read one more line to be sure. Use readline, not next, as
        # some file-like objects such as tempfile.NamedTemporaryFile are not
        # iterators (issue #4926).
        if handle.readline():
            raise ValueError("More than one SwissProt record found")
        return record
    finally:
        if handle is not source:
            handle.close()


# Everything below is considered private


def _open(source):
    try:
        handle = open(source)
        return handle
    except TypeError:
        handle = source
        if handle.read(0) == "":
            # handle is text; assume the encoding is compatible with ASCII
            return handle
        # handle is binary; SwissProt encoding is always ASCII
        return io.TextIOWrapper(handle, encoding="ASCII")


_REF_KEYS = frozenset(("RP", "RC", "RX", "RL", "RA", "RG", "RT"))


def _finalize_record(record, sequence_lines):
    _read_gn(record)
    # Join multiline data into one string
    record.description = " ".join(record.description)
    record.organism = " ".join(record.organism)
    record.organelle = record.organelle.rstrip()
    for reference in record.references:
        reference.authors = " ".join(reference.authors).rstrip(";")
        if reference.title:
            title = reference.title[0]
            for fragment in reference.title[1:]:
                if not title.endswith("-"):
                    title += " "
                title += fragment
            title = title.rstrip(";")
            if title.startswith('"') and title.endswith('"'):
                title = title[1:-1]  # remove quotes
        else:
            title = ""
        reference.title = title
        reference.location = " ".join(reference.location)
    record.sequence = "".join(sequence_lines)
    return record


def _read_ac(record, line, value):
    record.accessions.extend(value.rstrip(";").split("; "))


def _read_de(record, line, value):
    record.description.append(value.strip())


def _read_gn_line(record, line, value):
    if value == "and":
        record.gene_name.append("")
    else:
        if not record.gene_name:
            record.gene_name.append("")
        record.gene_name[-1] += value + " "


def _read_os(record, line, value):
    record.organism.append(value)


def _read_og(record, line, value):
    record.organelle += line[5:]


def _read_oc(record, line, value):
    record.organism_classification.extend(value.rstrip(";.").split("; "))


def _read_rn_line(record, line, value):
    reference = Reference()
    _read_rn(reference, value)
    record.references.append(reference)


def _read_sq(record, line, value):
    cols = value.split()
    if len(cols) != 7:
        raise SwissProtParserError(
            f"Expected 7 fields in SQ line, found {len(cols)}: {line.rstrip()!r}",
            line=line,
        )
    record.seqinfo = int(cols[1]), int(cols[3]), cols[5]


def _read(handle):
    unread = ""
    line = handle.readline()
    if not line:
        return None
    key, value = line[:2], line[5:].rstrip()
    if key != "ID":
        raise SwissProtParserError("Failed to find ID in first line", line=line)
    record = Record()
    _read_id(record, line)
    sequence_lines = []
    for line in handle:
        key, value = line[:2], line[5:].rstrip()
        if unread:
            value = unread + " " + value
            unread = ""
        if key in _REF_KEYS and not record.references:
            raise SwissProtParserError(f"{key} line before any RN line", line=line)
        if key == "  ":
            sequence_lines.append(value.replace(" ", "").rstrip())
        elif key == "//":
            return _finalize_record(record, sequence_lines)
        elif key == "RC":
            unread = _read_rc(record.references[-1], value)
        elif key == "**":
            # Bug 2353: unofficial automated annotations from EBI
            pass
        elif key in _LINE_HANDLERS:
            _LINE_HANDLERS[key](record, line, value)
        else:
            raise SwissProtParserError(f"Unknown keyword {key!r} found", line=line)
    raise ValueError("Unexpected end of stream.")


def _read_gn(record):
    for i, text in enumerate(record.gene_name):
        tokens = text.rstrip("; ").split("; ")
        gene_name = {}
        for token in tokens:
            # value may include an equals sign, e.g.
            # GN   Name=Lacc1=POX4 {ECO:0000313|EMBL:KDQ27217.1};
            key, value = token.strip().split("=", 1)
            if key == "Name":
                gene_name["Name"] = value
            else:
                if key not in ("Synonyms", "OrderedLocusNames", "ORFNames"):
                    raise SwissProtParserError(
                        "Expected Name, Synonyms, OrderedLocusNames or ORFNames"
                        f" in GN line, found {key!r}",
                        line=text,
                    )
                gene_name[key] = value.split(", ")
        record.gene_name[i] = gene_name


def _read_id(record, line):
    cols = line[5:].split()
    # Prior to release 51, included with MoleculeType:
    # ID   EntryName DataClass; MoleculeType; SequenceLength AA.
    #
    # Newer files lack the MoleculeType:
    # ID   EntryName DataClass; SequenceLength AA.
    if len(cols) == 5:
        record.entry_name = cols[0]
        record.data_class = cols[1].rstrip(";")
        record.molecule_type = cols[2].rstrip(";")
        record.sequence_length = int(cols[3])
    elif len(cols) == 4:
        record.entry_name = cols[0]
        record.data_class = cols[1].rstrip(";")
        record.molecule_type = None
        record.sequence_length = int(cols[2])
    else:
        raise SwissProtParserError("ID line has unrecognised format", line=line)
    # check if the data class is one of the allowed values
    allowed = ("STANDARD", "PRELIMINARY", "IPI", "Reviewed", "Unreviewed")
    if record.data_class not in allowed:
        message = f"Unrecognized data class {record.data_class!r}"
        raise SwissProtParserError(message, line=line)

    # molecule_type should be 'PRT' for PRoTein
    # Note that has been removed in recent releases (set to None)
    if record.molecule_type not in (None, "PRT"):
        message = f"Unrecognized molecule type {record.molecule_type!r}"
        raise SwissProtParserError(message, line=line)


_OLD_DT_ATTRS = (
    ("CREATED", "created"),
    ("LAST SEQUENCE UPDATE", "sequence_update"),
    ("LAST ANNOTATION UPDATE", "annotation_update"),
)
_NEW_DT_ATTRS = (
    ("INTEGRATED INTO", "created"),
    ("SEQUENCE VERSION", "sequence_update"),
    ("ENTRY VERSION", "annotation_update"),
)


def _match_dt_attr(uprline, mapping):
    for marker, attr in mapping:
        if marker in uprline:
            return attr
    return None


def _read_dt_old(record, line, uprline, cols, attr):
    # Old style DT line, e.g.:
    # DT   01-FEB-1995 (Rel. 31, Created)
    # DT   08-JAN-2002 (IPI Human rel. 2.3, Created)
    uprcols = uprline.split()
    rel_index = -1
    for index, token in enumerate(uprcols):
        if "REL." in token:
            rel_index = index
    if rel_index < 0:
        raise SwissProtParserError(
            f"Could not find Rel. in DT line {line.rstrip()!r}", line=line
        )
    str_version = cols[rel_index + 1].rstrip(",")
    if str_version == "":
        version = 0
    elif "." in str_version:
        version = str_version
    else:
        version = int(str_version)
    setattr(record, attr, (cols[0], version))


def _read_dt_new(record, line, cols, attr):
    # New style DT line (UniProtKB release 7.0+), e.g.:
    # DT   01-JAN-1998, integrated into UniProtKB/Swiss-Prot.
    # DT   15-OCT-2001, sequence version 3.
    # DT   01-APR-2004, entry version 14.
    version = 0
    for s in cols[-1].split("."):
        if s.isdigit():
            version = int(s)
    setattr(record, attr, (cols[0].rstrip(","), version))


def _read_dt(record, line):
    value = line[5:]
    uprline = value.upper()
    cols = value.rstrip().split()
    attr = _match_dt_attr(uprline, _OLD_DT_ATTRS)
    if attr is not None:
        _read_dt_old(record, line, uprline, cols, attr)
        return
    attr = _match_dt_attr(uprline, _NEW_DT_ATTRS)
    if attr is not None:
        _read_dt_new(record, line, cols, attr)
        return
    raise SwissProtParserError("Failed to parse DT (DaTe) line", line=line)


def _read_ox(record, line):
    # The OX line used to be in the simple format:
    # OX   DESCRIPTION=ID[, ID]...;
    # If there are too many id's to fit onto a line, then the ID's
    # continue directly onto the next line, e.g.
    # OX   DESCRIPTION=ID[, ID]...
    # OX   ID[, ID]...;
    # Currently, the description is always "NCBI_TaxID".
    # To parse this, I need to check to see whether I'm at the
    # first line.  If I am, grab the description and make sure
    # it's an NCBI ID.  Then, grab all the id's.
    #
    # As of the 2014-10-01 release, there may be an evidence code, e.g.
    # OX   NCBI_TaxID=418404 {ECO:0000313|EMBL:AEX14553.1};
    # In the short term, we will ignore any evidence codes:
    line = line.split("{")[0]
    if record.taxonomy_id:
        ids = line[5:].rstrip().rstrip(";")
    else:
        descr, ids = line[5:].rstrip().rstrip(";").split("=")
        if descr != "NCBI_TaxID":
            raise SwissProtParserError(
                f"Expected NCBI_TaxID in OX line, found {descr!r}", line=line
            )
    record.taxonomy_id.extend(ids.split(", "))


def _read_oh(record, line):
    # Line type OH (Organism Host) for viral hosts
    if not line[5:].startswith("NCBI_TaxID="):
        raise SwissProtParserError(
            f"Expected NCBI_TaxID= in OH line, found {line.rstrip()!r}", line=line
        )
    text = line[16:].rstrip()
    if not (text.endswith(".") and text.count(";") == 1):
        raise SwissProtParserError(
            f"Expected 'NCBI_TaxID=<id>; <organism>.' in OH line, found {line.rstrip()!r}",
            line=line,
        )
    taxid, name = text[:-1].split(";")
    record.host_taxonomy_id.append(taxid.strip())
    record.host_organism.append(name.strip())


def _read_rn(reference, rn):
    # This used to be a very simple line with a reference number, e.g.
    # RN   [1]
    # As of the 2014-10-01 release, there may be an evidence code, e.g.
    # RN   [1] {ECO:0000313|EMBL:AEX14553.1}
    words = rn.split(None, 1)
    number = words[0]
    if not (number.startswith("[") and number.endswith("]")):
        raise SwissProtParserError(
            f"Expected reference number in brackets in RN line, found {number!r}"
        )
    reference.number = int(number[1:-1])
    if len(words) > 1:
        evidence = words[1]
        if not (evidence.startswith("{") and evidence.endswith("}")):
            raise SwissProtParserError(
                f"Expected evidence in braces in RN line, found {evidence!r}"
            )
        reference.evidence = evidence[1:-1].split("|")


def _read_rc(reference, value):
    cols = value.split(";")
    if value[-1] == ";":
        unread = ""
    else:
        cols, unread = cols[:-1], cols[-1]
    for col in cols:
        if not col:  # last column will be the empty string
            return
        # The token is everything before the first '=' character.
        i = col.find("=")
        if i >= 0:
            token, text = col[:i], col[i + 1 :]
            comment = token.lstrip(), text
            reference.comments.append(comment)
        else:
            comment = reference.comments[-1]
            comment = f"{comment} {col}"
            reference.comments[-1] = comment
    return unread


def _read_rx(reference, value):
    # The basic (older?) RX line is of the form:
    # RX   MEDLINE; 85132727.
    # but there are variants of this that need to be dealt with (see below)

    # CLD1_HUMAN in Release 39 and DADR_DIDMA in Release 33
    # have extraneous information in the RX line.  Check for
    # this and chop it out of the line.
    # (noticed by katel@worldpath.net)
    value = value.replace(" [NCBI, ExPASy, Israel, Japan]", "")

    # RX lines can also be used of the form
    # RX   PubMed=9603189;
    # reported by edvard@farmasi.uit.no
    # and these can be more complicated like:
    # RX   MEDLINE=95385798; PubMed=7656980;
    # RX   PubMed=15060122; DOI=10.1136/jmg 2003.012781;
    # We look for these cases first and deal with them
    warn = False
    if "=" in value:
        cols = value.split("; ")
        cols = [x.strip() for x in cols]
        cols = [x for x in cols if x]
        for col in cols:
            x = col.split("=")
            if len(x) != 2 or x == ("DOI", "DOI"):
                warn = True
                break
            reference.references.append((x[0], x[1].rstrip(";")))
    # otherwise we assume we have the type 'RX   MEDLINE; 85132727.'
    else:
        cols = value.split("; ")
        # normally we split into the three parts
        if len(cols) != 2:
            warn = True
        else:
            reference.references.append((cols[0].rstrip(";"), cols[1].rstrip(".")))
    if warn:
        import warnings

        from Bio import BiopythonParserWarning

        warnings.warn(f"Possibly corrupt RX line {value!r}", BiopythonParserWarning)


def _read_cc(record, line):
    key, value = line[5:8], line[9:].rstrip()
    if key == "-!-":  # Make a new comment
        record.comments.append(value)
    elif key == "   ":  # add to the previous comment
        if not record.comments:
            # TCMO_STRGA in Release 37 has comment with no topic
            record.comments.append(value)
        else:
            comment = record.comments[-1]
            words = value.split(maxsplit=1)
            if (
                comment.endswith("-")
                and not comment.endswith(" -")
                and words
                and words[0] not in ("and", "or", "to")
            ):
                # UniProt wrapped a hyphenated word or ID after its hyphen,
                # e.g. "GPI-anchor", "HAMAP-Rule:MF_01317" or the indented
                # sub-line in "RHEA-COMP:9566", so rejoin it without a space.
                # A suspended hyphen, as in "N- and C-terminal", keeps it.
                record.comments[-1] += value.lstrip()
            else:
                record.comments[-1] += " " + value


def _read_dr(record, value):
    cols = value.rstrip(".").split("; ")
    record.cross_references.append(tuple(cols))


def _read_pe(record, value):
    pe = value.split(":")
    record.protein_existence = int(pe[0])


def _read_kw(record, value):
    # Old style - semi-colon separated, multi-line. e.g. Q13639.txt
    # KW   Alternative splicing; Cell membrane; Complete proteome;
    # KW   Disulfide bond; Endosome; G-protein coupled receptor; Glycoprotein;
    # KW   Lipoprotein; Membrane; Palmitate; Polymorphism; Receptor; Transducer;
    # KW   Transmembrane.
    #
    # New style as of 2014-10-01 release with evidence codes, e.g. H2CNN8.txt
    # KW   Monooxygenase {ECO:0000313|EMBL:AEX14553.1};
    # KW   Oxidoreductase {ECO:0000313|EMBL:AEX14553.1}.
    # For now to match the XML parser, drop the evidence codes.
    for val in value.rstrip(";.").split("; "):
        if val.endswith("}"):
            # Discard the evidence code
            val = val.rsplit("{", 1)[0]
        record.keywords.append(val.strip())


def _clean_varseq_description(description):
    """Remove unwanted line-wrap spaces in VARSPLIC/VAR_SEQ descriptions."""
    try:
        first_seq, second_seq = description.split(" -> ")
    except ValueError:
        return description
    extra_info = ""
    extra_info_pos = second_seq.find(" (")
    if extra_info_pos != -1:
        extra_info = second_seq[extra_info_pos:]
        second_seq = second_seq[:extra_info_pos]
    return f"{first_seq.replace(' ', '')} -> {second_seq.replace(' ', '')}{extra_info}"


def _read_ft_start(record, line, name):
    if line[13:21] == "        ":  # new-style FT line
        location = line[21:80].rstrip()
        isoform_id, _, location = location.rpartition(":")
        isoform_id = isoform_id or None
        from_res, _, to_res = location.partition("..")
        qualifiers = {}
    else:  # old-style FT line
        from_res = line[14:20].lstrip()
        to_res = line[21:27].lstrip()
        isoform_id = None
        qualifiers = {"description": line[34:75].rstrip()}
    from_pos = Position.fromstring(from_res, -1)
    to_pos = from_pos + 1 if to_res == "" else Position.fromstring(to_res)
    location = SimpleLocation(from_pos, to_pos, ref=isoform_id)
    record.features.append(
        FeatureTable(location=location, type=name, id=None, qualifiers=qualifiers)
    )


def _read_ft_old_continuation(feature, line):
    description = line[34:75].rstrip()
    if description.startswith("/FTId="):
        feature.id = description[6:].rstrip(".")
        return
    old_description = feature.qualifiers["description"]
    sep = "" if old_description.endswith("-") else " "
    description = f"{old_description}{sep}{description}"
    if feature.type in ("VARSPLIC", "VAR_SEQ"):
        description = _clean_varseq_description(description)
    feature.qualifiers["description"] = description


def _read_ft_new_continuation(feature, line):
    value = line[21:].rstrip()
    match = re.match(r"^/([a-z_]+)=", value)
    if match:
        qualifier_type = match.group(1)
        value = value[len(match.group(0)) :]
        if not value.startswith('"'):
            raise ValueError("Missing starting quote in feature")
        if qualifier_type == "id":
            if not value.endswith('"'):
                raise ValueError("Missing closing quote for id")
            feature.id = value[1:-1]
            return
        value = value[1:-1] if value.endswith('"') else value[1:]
        if qualifier_type in feature.qualifiers:
            raise ValueError(
                f"Feature qualifier {qualifier_type!r} already exists for feature"
            )
        feature.qualifiers[qualifier_type] = value
        return
    key = next(reversed(feature.qualifiers))
    description = value.rstrip('"')
    old_description = feature.qualifiers[key]
    sep = "" if (key == "evidence" or old_description.endswith("-")) else " "
    description = f"{old_description}{sep}{description}"
    if feature.type == "VAR_SEQ":
        description = _clean_varseq_description(description)
    feature.qualifiers[key] = description


def _read_ft(record, line):
    name = line[5:13].rstrip()
    if name:
        _read_ft_start(record, line, name)
        return
    feature = record.features[-1]
    if line[5:34] == "                             ":  # old-style FT line
        _read_ft_old_continuation(feature, line)
    else:  # new-style FT line
        _read_ft_new_continuation(feature, line)


_LINE_HANDLERS = {
    "AC": _read_ac,
    "DT": lambda record, line, value: _read_dt(record, line),
    "DE": _read_de,
    "GN": _read_gn_line,
    "OS": _read_os,
    "OG": _read_og,
    "OC": _read_oc,
    "OX": lambda record, line, value: _read_ox(record, line),
    "OH": lambda record, line, value: _read_oh(record, line),
    "RN": _read_rn_line,
    "RP": lambda record, line, value: record.references[-1].positions.append(value),
    "RX": lambda record, line, value: _read_rx(record.references[-1], value),
    "RL": lambda record, line, value: record.references[-1].location.append(value),
    "RA": lambda record, line, value: record.references[-1].authors.append(value),
    "RG": lambda record, line, value: record.references[-1].authors.append(value),
    "RT": lambda record, line, value: record.references[-1].title.append(value),
    "CC": lambda record, line, value: _read_cc(record, line),
    "DR": lambda record, line, value: _read_dr(record, value),
    "PE": lambda record, line, value: _read_pe(record, value),
    "KW": lambda record, line, value: _read_kw(record, value),
    "FT": lambda record, line, value: _read_ft(record, line),
    "SQ": _read_sq,
}


if __name__ == "__main__":
    from Bio._utils import run_doctest

    run_doctest(verbose=0)
