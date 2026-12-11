# Copyright 1999 by Jeffrey Chang.  All rights reserved.
# Copyright 2000 by Jeffrey Chang.  All rights reserved.
# Revisions Copyright 2007 by Peter Cock.  All rights reserved.
# Revisions Copyright 2009 by Michiel de Hoon.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Parser for the prosite dat file from Prosite at ExPASy.

See https://www.expasy.org/prosite/

Tested with:
 - Release 20.43, 10-Feb-2009
 - Release 2017_03 of 15-Mar-2017.

Functions:
 - read                  Reads a Prosite file containing one Prosite record
 - parse                 Iterates over records in a Prosite file.

Classes:
 - Record                Holds Prosite data.

"""

import re


def parse(handle):
    """Parse Prosite records.

    This function is for parsing Prosite files containing multiple
    records.

    Arguments:
     - handle   - handle to the file.

    """
    while True:
        record = __read(handle)
        if not record:
            break
        yield record


def read(handle):
    """Read one Prosite record.

    This function is for parsing Prosite files containing
    exactly one record.

    Arguments:
     - handle   - handle to the file.

    """
    record = __read(handle)
    # We should have reached the end of the record by now
    remainder = handle.read()
    if remainder:
        raise ValueError("More than one Prosite record found")
    return record


class Record:
    """Holds information from a Prosite record.

    Main attributes:
     - name           ID of the record.  e.g. ADH_ZINC
     - type           Type of entry.  e.g. PATTERN, MATRIX, or RULE
     - accession      e.g. PS00387
     - created        Date the entry was created.  (MMM-YYYY for releases
       before January 2017, DD-MMM-YYYY since January 2017)
     - data_update    Date the 'primary' data was last updated.
     - info_update    Date data other than 'primary' data was last updated.
     - pdoc           ID of the PROSITE DOCumentation.
     - description    Free-format description.
     - pattern        The PROSITE pattern.  See docs.
     - matrix         List of strings that describes a matrix entry.
     - rules          List of rule definitions (from RU lines).  (strings)
     - prorules       List of prorules (from PR lines). (strings)

    NUMERICAL RESULTS:
     - nr_sp_release  SwissProt release.
     - nr_sp_seqs     Number of seqs in that release of Swiss-Prot. (int)
     - nr_total       Number of hits in Swiss-Prot.  tuple of (hits, seqs)
     - nr_positive    True positives.  tuple of (hits, seqs)
     - nr_unknown     Could be positives.  tuple of (hits, seqs)
     - nr_false_pos   False positives.  tuple of (hits, seqs)
     - nr_false_neg   False negatives.  (int)
     - nr_partial     False negatives, because they are fragments. (int)

    COMMENTS:
     - cc_taxo_range  Taxonomic range.  See docs for format
     - cc_max_repeat  Maximum number of repetitions in a protein
     - cc_site        Interesting site.  list of tuples (pattern pos, desc.)
     - cc_skip_flag   Can this entry be ignored?
     - cc_matrix_type
     - cc_scaling_db
     - cc_author
     - cc_ft_key
     - cc_ft_desc
     - cc_version     version number (introduced in release 19.0)

    The following are all lists if tuples (swiss-prot accession, swiss-prot name).

    DATA BANK REFERENCES:
     - dr_positive
     - dr_false_neg
     - dr_false_pos
     - dr_potential   Potential hits, but fingerprint region not yet available.
     - dr_unknown     Could possibly belong
     - pdb_structs    List of PDB entries.

    """

    def __init__(self):
        """Initialize the class."""
        self.name = ""
        self.type = ""
        self.accession = ""
        self.created = ""
        self.data_update = ""
        self.info_update = ""
        self.pdoc = ""

        self.description = ""
        self.pattern = ""
        self.matrix = []
        self.rules = []
        self.prorules = []
        self.postprocessing = []

        self.nr_sp_release = ""
        self.nr_sp_seqs = ""
        self.nr_total = (None, None)
        self.nr_positive = (None, None)
        self.nr_unknown = (None, None)
        self.nr_false_pos = (None, None)
        self.nr_false_neg = None
        self.nr_partial = None

        self.cc_taxo_range = ""
        self.cc_max_repeat = ""
        self.cc_site = []
        self.cc_skip_flag = ""

        self.dr_positive = []
        self.dr_false_neg = []
        self.dr_false_pos = []
        self.dr_potential = []
        self.dr_unknown = []

        self.pdb_structs = []


# Everything below are private functions

_DT_FIELDS = (
    ("created", "CREATED", 1),
    ("data_update", "DATA UPDATE", 2),
    ("info_update", "INFO UPDATE", 2),
)

_NR_HITS_RE = re.compile(r"(\d+)\((\d+)\)")
_NR_INT_ATTRS = {
    "/FALSE_NEG": "nr_false_neg",
    "/PARTIAL": "nr_partial",
}
_NR_TUPLE_ATTRS = {
    "/TOTAL": "nr_total",
    "/POSITIVE": "nr_positive",
    "/UNKNOWN": "nr_unknown",
    "/FALSE_POS": "nr_false_pos",
}

_CC_ATTRS = {
    "/TAXO-RANGE": "cc_taxo_range",
    "/MAX-REPEAT": "cc_max_repeat",
    "/SKIP-FLAG": "cc_skip_flag",
    "/MATRIX_TYPE": "cc_matrix_type",
    "/SCALING_DB": "cc_scaling_db",
    "/AUTHOR": "cc_author",
    "/FT_KEY": "cc_ft_key",
    "/FT_DESC": "cc_ft_desc",
    "/VERSION": "cc_version",
}

_DR_ATTRS = {
    "T": "dr_positive",
    "F": "dr_false_pos",
    "N": "dr_false_neg",
    "P": "dr_potential",
    "?": "dr_unknown",
}


def _parse_id(value, line):
    record = Record()
    cols = value.split("; ")
    if len(cols) != 2:
        raise ValueError(f"I don't understand identification line\n{line}")
    record.name = cols[0]
    record.type = cols[1].rstrip(".")  # don't want '.'
    return record


def _parse_dt(record, value, line):
    # e.g. from January 2017,
    # DT   01-APR-1990 CREATED; 01-APR-1990 DATA UPDATE; 01-APR-1990 INFO UPDATE.
    # Older files had brackets round the date descriptions and used MMM-YYYY
    dates = value.rstrip(".").split("; ")
    for idx, (attr, label, drop) in enumerate(_DT_FIELDS):
        if dates[idx].endswith((f" ({label})", f" {label}")):
            setattr(record, attr, dates[idx].rsplit(" ", drop)[0])
        else:
            raise ValueError(f"I don't understand date line\n{line}")


def _parse_nr(record, value, line):
    for col in value.split(";"):
        if not col:
            continue
        qual, data = (word.lstrip() for word in col.split("="))
        if qual == "/RELEASE":
            release, seqs = data.split(",")
            record.nr_sp_release = release
            record.nr_sp_seqs = int(seqs)
        elif qual in _NR_INT_ATTRS:
            setattr(record, _NR_INT_ATTRS[qual], int(data))
        elif qual in _NR_TUPLE_ATTRS:
            m = _NR_HITS_RE.match(data)
            if not m:
                raise ValueError(f"Broken data {data} in comment line\n{line!r}")
            setattr(record, _NR_TUPLE_ATTRS[qual], tuple(map(int, m.groups())))
        else:
            raise ValueError(f"Unknown qual {qual} in comment line\n{line!r}")


def _parse_cc(record, value, line):
    # Expect CC lines like this:
    # CC   /TAXO-RANGE=??EPV; /MAX-REPEAT=2;
    # Can (normally) split on ";" and then on "="
    for col in value.split(";"):
        if not col or col[:17] == "Automatic scaling":
            # DNAJ_2 in Release 15 has a non-standard comment line:
            # CC   Automatic scaling using reversed database
            # Throw it away.  (Should I keep it?)
            continue
        if "=" not in col:
            # Missing qualifier!  Can we recover gracefully?
            # For example, from Bug 2403, in PS50293 have:
            # CC /AUTHOR=K_Hofmann; N_Hulo
            continue
        qual, data = (word.lstrip() for word in col.split("="))
        if qual == "/SITE":
            pos, desc = data.split(",")
            record.cc_site.append((int(pos), desc))
        elif qual in _CC_ATTRS:
            setattr(record, _CC_ATTRS[qual], data)
        else:
            raise ValueError(f"Unknown qual {qual} in comment line\n{line!r}")


def _parse_dr(record, value, line):
    for ref in value.split(";"):
        if not ref:
            continue
        acc, name, ref_type = (word.strip() for word in ref.split(","))
        attr = _DR_ATTRS.get(ref_type)
        if attr is None:
            raise ValueError(f"I don't understand type flag {ref_type}")
        getattr(record, attr).append((acc, name))


_LINE_PARSERS = {
    "AC": lambda r, v, _: setattr(r, "accession", v.rstrip(";")),
    "DT": _parse_dt,
    "DE": lambda r, v, _: setattr(r, "description", v),
    "PA": lambda r, v, _: setattr(r, "pattern", r.pattern + v),
    "MA": lambda r, v, _: r.matrix.append(v),
    "PP": lambda r, v, _: r.postprocessing.extend(v.split(";")),
    "RU": lambda r, v, _: r.rules.append(v),
    "NR": _parse_nr,
    "CC": _parse_cc,
    "DR": _parse_dr,
    "3D": lambda r, v, _: r.pdb_structs.extend(id_.rstrip(";") for id_ in v.split()),
    "PR": lambda r, v, _: r.prorules.extend(v.split(";")),
    "DO": lambda r, v, _: setattr(r, "pdoc", v.rstrip(";")),
}


def __read(handle):
    record = None
    for line in handle:
        keyword, value = line[:2], line[5:].rstrip()
        if keyword == "ID":
            record = _parse_id(value, line)
        elif keyword == "//":
            if not record:
                # Then this was the copyright statement
                continue
            break
        elif keyword in _LINE_PARSERS:
            _LINE_PARSERS[keyword](record, value, line)
        else:
            raise ValueError(f"Unknown keyword {keyword} found")
    else:
        return
    if not record:
        raise ValueError("Unexpected end of stream.")
    return record
