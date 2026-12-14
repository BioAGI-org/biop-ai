# Copyright 2005-2008 by Frank Kauff & Cymon J. Cox. All rights reserved.
# Revisions copyright 2014-2015 by Joe Cora (standard data)
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Nexus class. Parse the contents of a NEXUS file.

Based upon 'NEXUS: An extensible file format for systematic information'
Maddison, Swofford, Maddison. 1997. Syst. Biol. 46(4):590-621
"""

import bisect
import copy
import math
import random
import re
import warnings
from functools import reduce
from operator import add

from Bio import BiopythonWarning
from Bio import File
from Bio.Data import IUPACData
from Bio.Nexus.StandardData import NexusError
from Bio.Nexus.StandardData import StandardData
from Bio.Nexus.Trees import Tree
from Bio.Seq import Seq

INTERLEAVE = 70
SPECIAL_COMMANDS = [
    "charstatelabels",
    "charlabels",
    "taxlabels",
    "taxset",
    "charset",
    "charpartition",
    "taxpartition",
    "matrix",
    "tree",
    "utree",
    "translate",
    "codonposset",
    "title",
]
KNOWN_NEXUS_BLOCKS = ["trees", "data", "characters", "taxa", "sets", "codons"]
PUNCTUATION = "()[]{}\\,;:=*\\'\"`+-<>"
MRBAYESSAFE = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890_"
WHITESPACE = " \t\n"
# SPECIALCOMMENTS = ['!','&','%','/','\\','@'] # original list of special comments
SPECIALCOMMENTS = [
    "&"
]  # supported special comment ('tree' command), all others are ignored
# One token of a command's options: an equals sign, or a run of characters
# up to whitespace or an equals sign, except that a token starting with a
# single or double quote runs at least to its closing quote (a doubled quote
# stands for the quote itself). Quotes are kept, so SYMBOLS="0 1 2" gives the
# value '"0 1 2"'.
_OPTION_TOKEN = re.compile(r"""(?:'(?:[^']|'')*'|"(?:[^"]|"")*")[^\s=]*|=|[^\s=]+""")
# \S matches exactly the characters that str.strip() keeps
_NON_WHITESPACE = re.compile(r"\S")
CHARSET = "chars"
TAXSET = "taxa"
CODONPOSITIONS = "codonpositions"
DEFAULTNEXUS = (
    "#NEXUS\nbegin data; dimensions ntax=0 nchar=0; format datatype=dna; end; "
)


class CharBuffer:
    """Helps reading NEXUS-words and characters from a buffer (semi-PRIVATE).

    This class is not intended for public use (any more).
    """

    def __init__(self, string):
        """Initialize the class."""
        # Reading moves a position along the text, instead of removing
        # characters from the front of a list, so that reading a whole
        # command takes time linear in its length, not quadratic.
        self._text = string if string else ""
        self._pos = 0

    @property
    def buffer(self):
        """Return the characters not read yet, as a string (read-only)."""
        return self._text[self._pos :]

    def peek(self):
        """Return the first character from the buffer."""
        return self._text[self._pos] if self._pos < len(self._text) else None

    def peek_nonwhitespace(self):
        """Return the first character from the buffer, do not include spaces."""
        # skips any whitespace that str.strip() removes, not only WHITESPACE
        match = _NON_WHITESPACE.search(self._text, self._pos)
        return match.group() if match else None

    def __next__(self):
        """Iterate over NEXUS characters in the file."""
        if self._pos >= len(self._text):
            return None
        c = self._text[self._pos]
        self._pos += 1
        return c

    def next_nonwhitespace(self):
        """Check for next non whitespace character in NEXUS file."""
        # skips the same whitespace as peek_nonwhitespace, so the two agree
        match = _NON_WHITESPACE.search(self._text, self._pos)
        if match:
            self._pos = match.end()
            return match.group()
        self._pos = len(self._text)
        return None

    def skip_whitespace(self):
        """Skip whitespace characters in NEXUS file."""
        while self._text[self._pos] in WHITESPACE:
            self._pos += 1

    def next_until(self, target):
        """Iterate over the NEXUS file until a target character is reached."""
        for t in target:
            pos = self._text.find(t, self._pos)
            if pos != -1:
                found = self._text[self._pos : pos]
                self._pos = pos
                return found
        return None

    def peek_word(self, word):
        """Return a word stored in the buffer."""
        return self._text.startswith(word, self._pos)

    def next_word(self, extra_chars=""):
        """Return the next NEXUS word from a string.

        This deals with single and double quotes, whitespace and punctuation.

        ``extra_chars`` is an optional string of punctuation characters that
        should be treated as ordinary word constituents instead of terminating
        the word.  This is used to read unquoted taxon labels that legitimately
        contain a hyphen (biopython/biopython#1022), without changing the
        meaning of the hyphen elsewhere (e.g. ranges such as ``4-8`` parsed by
        ``_parse_list``).
        """
        first = self.next_nonwhitespace()
        if not first:
            return None
        word = [first]
        if first in ("'", '"'):
            quoted = first
        elif first in PUNCTUATION and first not in extra_chars:
            return first
        else:
            quoted = ""
        while True:
            c = self.peek()
            if quoted:
                if c is None:
                    raise NexusError(f"Missing closing quote in: {''.join(word)[:50]}")
                word.append(next(self))
                if c == quoted:
                    if self.peek() == quoted:  # doubled quote
                        next(self)
                    else:
                        break
            elif (
                not c or c in WHITESPACE or (c in PUNCTUATION and c not in extra_chars)
            ):
                break
            else:
                word.append(next(self))
        return "".join(word)

    def rest(self):
        """Return the rest of the string without parsing."""
        return self._text[self._pos :]


class StepMatrix:
    """Calculate a stepmatrix for weighted parsimony.

    See :
    COMBINATORIAL WEIGHTS IN PHYLOGENETIC ANALYSIS - A STATISTICAL PARSIMONY PROCEDURE
    Wheeler (1990), Cladistics 6:269-275.
    """

    def __init__(self, symbols, gap):
        """Initialize the class."""
        self.data = {}
        self.symbols = sorted(symbols)
        if gap:
            self.symbols.append(gap)
        for x in self.symbols:
            for y in [s for s in self.symbols if s != x]:
                self.set(x, y, 0)

    def set(self, x, y, value):
        """Set a given value in the matrix's position."""
        if x > y:
            x, y = y, x
        self.data[x + y] = value

    def add(self, x, y, value):
        """Add the given value to existing, in matrix's position."""
        if x > y:
            x, y = y, x
        self.data[x + y] += value

    def sum(self):
        """Calculate the associations, makes matrix of associations."""
        return reduce(add, self.data.values())

    def transformation(self):
        """Calculate the transformation matrix.

        Normalizes the columns of the matrix of associations.
        """
        total = self.sum()
        if total != 0:
            for k in self.data:
                self.data[k] /= total
        return self

    def weighting(self):
        """Calculate the Phylogenetic weight matrix.

        Constructed from the logarithmic transformation of the
        transformation matrix.
        """
        for k in self.data:
            if self.data[k] != 0:
                self.data[k] = -math.log(self.data[k])
        return self

    def smprint(self, name="your_name_here"):
        """Print a stepmatrix."""
        matrix = "usertype %s stepmatrix=%d\n" % (name, len(self.symbols))
        matrix += f"        {'        '.join(self.symbols)}\n"
        for x in self.symbols:
            matrix += "[%s]".ljust(8) % x
            for y in self.symbols:
                if x == y:
                    matrix += " .       "
                else:
                    if x > y:
                        x1, y1 = y, x
                    else:
                        x1, y1 = x, y
                    if self.data[x1 + y1] == 0:
                        matrix += "inf.     "
                    else:
                        matrix += "%2.2f".ljust(10) % (self.data[x1 + y1])
            matrix += "\n"
        matrix += ";\n"
        return matrix


def safename(name, mrbayes=False):
    """Return a taxon identifier according to NEXUS standard.

    Wrap quotes around names with punctuation or whitespace, and double
    single quotes.

    mrbayes=True: write names without quotes, whitespace or punctuation
    for the mrbayes software package.
    """
    if mrbayes:
        safe = name.replace(" ", "_")
        safe = "".join(c for c in safe if c in MRBAYESSAFE)
    else:
        safe = name.replace("'", "''")
        if set(safe).intersection(set(WHITESPACE + PUNCTUATION)):
            safe = "'" + safe + "'"
    return safe


def quotestrip(word):
    """Remove quotes and/or double quotes around identifiers."""
    if not word:
        return None
    while (word.startswith("'") and word.endswith("'")) or (
        word.startswith('"') and word.endswith('"')
    ):
        word = word[1:-1]
    return word


def get_start_end(sequence, skiplist=("-", "?")):
    """Return position of first and last character which is not in skiplist.

    Skiplist defaults to ['-','?'].
    """
    length = len(sequence)
    if length == 0:
        return None, None
    end = length - 1
    while end >= 0 and (sequence[end] in skiplist):
        end -= 1
    start = 0
    while start < length and (sequence[start] in skiplist):
        start += 1
    if start == length and end == -1:  # empty sequence
        return -1, -1
    else:
        return start, end


def _sort_keys_by_values(p):
    """Return a sorted list of keys of p sorted by values of p (PRIVATE)."""
    return sorted((pn for pn in p if p[pn]), key=lambda pn: p[pn])


def _make_unique(values):
    """Check all values in list are unique and return a pruned and sorted list (PRIVATE)."""
    return sorted(set(values))


def _next_label(label):
    """Return the name that follows label in its chain of copies (PRIVATE)."""
    label_split = label.split(".")
    last = label_split[-1]
    number = last[4:]
    if last == "copy":
        copy_num = 1
    elif last.startswith("copy") and number.isascii() and number.isdigit():
        copy_num = int(number) + 1
    else:
        return label + ".copy"
    return f"{'.'.join(label_split[:-1])}.copy{copy_num}"


def _unique_label(previous_labels, label, skip):
    """Return a unique name if label is already in previous_labels (PRIVATE).

    The name is the first of label, _next_label(label), its next label and
    so on, that is not in previous_labels. When previous_labels only grows
    between calls, pass the same dict as skip to each: it records, for each
    label passed over, the name found after it, so that a later call
    meeting that label, from whatever label it started, carries on from
    there instead of walking the same chain again.
    """
    passed = []
    while label in previous_labels:
        passed.append(label)
        if label in skip:
            label = skip[label]
        else:
            label = _next_label(label)
    for name in passed:
        skip[name] = label
    return label


def _seqmatrix2strmatrix(matrix):
    """Convert a Seq-object matrix to a plain sequence-string matrix (PRIVATE)."""
    return {t: str(matrix[t]) for t in matrix}


def _row_as_seq(taxon, row):
    """Return a row of the matrix as a Seq with one letter per character (PRIVATE).

    Used by Bio.AlignIO, Bio.SeqIO and Bio.Align, which hold one letter per
    alignment column. Rows of a datatype=standard matrix are StandardData
    objects. A polymorphic (1) or uncertain {1} coding of one state is that
    state; one of several states, such as (01) or {01}, cannot be one
    letter, so it raises ValueError naming the taxon and character rather
    than drop or replace states. Rows of other datatypes are already Seq
    objects and are returned unchanged.
    """
    if not isinstance(row, StandardData):
        return row
    letters = []
    # raw() rather than iterating, which would move the StandardData's cursor
    for position, coding in enumerate(row.raw(), 1):
        states = "".join(coding["d"])
        if len(states) == 1:
            letters.append(states)
            continue
        if coding["t"] == "multi":
            kind, pair = "polymorphic", f"({states})"
        else:
            kind, pair = "uncertain", f"{{{states}}}"
        raise ValueError(
            f"Taxon {taxon}: character {position} has the {kind} coding {pair}, "
            "which an alignment cannot hold as one letter; "
            "use Bio.Nexus to read this matrix"
        )
    return Seq("".join(letters))


def _compact4nexus(orig_list):
    r"""Compact lists for Nexus output (PRIVATE).

    Example
    -------
    >>> _compact4nexus([1, 2, 3, 5, 6, 7, 8, 12, 15, 18, 20])
    '2-4 6-9 13-19\\3 21'

    Transform [1 2 3 5 6 7 8 12 15 18 20] (baseindex 0, used in the Nexus class)
    into '2-4 6-9 13-19\\3 21' (baseindex 1, used in programs like Paup or MrBayes.).

    """
    if not orig_list:
        return ""
    orig_list = sorted(set(orig_list))
    shortlist = []
    clist = orig_list[:]
    clist.append(clist[-1] + 0.5)  # dummy value makes it easier
    while len(clist) > 1:
        step = 1
        for i, x in enumerate(clist):
            if x == clist[0] + i * step:  # are we still in the right step?
                continue
            elif i == 1 and len(clist) > 3 and clist[i + 1] - x == x - clist[0]:
                # second element, and possibly at least 3 elements to link,
                # and the next one is in the right step
                step = x - clist[0]
            else:  # pattern broke, add all values before current position to new list
                sub = clist[:i]
                if len(sub) == 1:
                    shortlist.append(str(sub[0] + 1))
                else:
                    if step == 1:
                        shortlist.append("%d-%d" % (sub[0] + 1, sub[-1] + 1))
                    else:
                        shortlist.append("%d-%d\\%d" % (sub[0] + 1, sub[-1] + 1, step))
                clist = clist[i:]
                break
    return " ".join(shortlist)


def _merge_matrix_into(combined, name, m):
    """Merge a single Nexus matrix ``m`` (labeled ``name``) into ``combined``."""
    both = set(combined.taxlabels).intersection(m.taxlabels)
    combined_only = [t for t in combined.taxlabels if t not in both]
    m_only = [t for t in m.taxlabels if t not in both]

    def _remap(seq):
        return Seq(
            str(seq).replace(m.gap, combined.gap).replace(m.missing, combined.missing)
        )

    for t in both:
        combined.matrix[t] += _remap(m.matrix[t])
    for t in combined_only:
        combined.matrix[t] += Seq(combined.missing * m.nchar)
    for t in m_only:
        combined.matrix[t] = Seq(combined.missing * combined.nchar) + _remap(
            m.matrix[t]
        )

    combined.taxlabels.extend(m_only)
    for cn, cs in m.charsets.items():
        combined.charsets[f"{name}.{cn}"] = [x + combined.nchar for x in cs]
    if m.taxsets:
        if not combined.taxsets:
            combined.taxsets = {}
        combined.taxsets.update({f"{name}.{tn}": ts for tn, ts in m.taxsets.items()})
    combined.charpartitions["combined"][name] = list(
        range(combined.nchar, combined.nchar + m.nchar)
    )
    if m.charlabels:
        if not combined.charlabels:
            combined.charlabels = {}
        combined.charlabels.update(
            {combined.nchar + i: label for i, label in m.charlabels.items()}
        )
    combined.nchar += m.nchar
    combined.ntax += len(m_only)


def combine(matrices):
    """Combine matrices in [(name,nexus-instance),...] and return new nexus instance.

    combined_matrix=combine([(name1,nexus_instance1),(name2,nexus_instance2),...]
    Character sets, character partitions and taxon sets are prefixed, readjusted
    and present in the combined matrix.
    """
    if not matrices:
        return None
    name = matrices[0][0]
    combined = copy.deepcopy(matrices[0][1])  # initiate with copy of first matrix
    if len({n[1].datatype for n in matrices}) > 1:
        # dealing with mixed matrices is application specific.
        combined.datatype = "None"
    combined.charlabels = None
    combined.statelabels = None
    combined.interleave = False
    combined.translate = None

    # rename taxon sets and character sets with prefix
    combined.charsets = {f"{name}.{cn}": cs for cn, cs in combined.charsets.items()}
    combined.taxsets = {f"{name}.{tn}": ts for tn, ts in combined.taxsets.items()}
    # previous partitions usually don't make much sense in combined matrix
    combined.charpartitions = {"combined": {name: list(range(combined.nchar))}}
    for n, m in matrices[1:]:
        _merge_matrix_into(combined, n, m)

    # make separate charset for each initial dataset
    for c, sites in combined.charpartitions["combined"].items():
        combined.charsets[c] = sites

    return combined


def _advance_comment_state(t, t2, quotelevel, speciallevel, commlevel):
    """Update quote/comment nesting state; return (quotelevel, speciallevel, commlevel, skip)."""
    if not (commlevel or speciallevel):
        if t == quotelevel:
            return "", speciallevel, commlevel, False
        if not quotelevel and t in ("'", '"'):
            return t, speciallevel, commlevel, False
    if not quotelevel:
        if t == "[":
            if t2 in SPECIALCOMMENTS and commlevel == 0 and not speciallevel:
                return quotelevel, True, commlevel, False
            return quotelevel, speciallevel, commlevel + 1, False
        if t == "]":
            if speciallevel:
                return quotelevel, False, commlevel, False
            commlevel -= 1
            if commlevel < 0:
                raise NexusError("Nexus formatting error: unmatched ]")
            return quotelevel, speciallevel, commlevel, True
    return quotelevel, speciallevel, commlevel, False


def _kill_comments_and_break_lines(text):
    r"""Delete []-delimited comments out of a file and break into lines separated by ';' (PRIVATE).

    stripped_text=_kill_comments_and_break_lines(text):
    Nested and multiline comments are allowed. [ and ] symbols within single
    or double quotes are ignored, newline ends a quote, all symbols with quotes are
    treated the same (thus not quoting inside comments like [this character ']' ends a comment])
    Special [&...] and [\...] comments remain untouched, if not inside standard comment.
    Quotes inside special [& and [\ are treated as normal characters,
    but no nesting inside these special comments allowed (like [&   [\   ]]).
    ';' is deleted from end of line.

    NOTE: this function is very slow for large files, and obsolete when using C extension cnexus
    """
    if not text:
        return ""
    contents = iter(text)
    newtext = []
    newline = []
    quotelevel = ""
    speciallevel = False
    commlevel = 0
    # Parse with one character look ahead (for special comments)
    t2 = next(contents)
    while t2 is not None:
        t = t2
        t2 = next(contents, None)
        quotelevel, speciallevel, commlevel, skip = _advance_comment_state(
            t, t2, quotelevel, speciallevel, commlevel
        )
        if skip or commlevel != 0:
            continue
        if t == ";" and not quotelevel:
            newtext.append("".join(newline))
            newline = []
        else:
            newline.append(t)
    if newline:
        newtext.append("\n".join(newline))
    if commlevel > 0:
        raise NexusError("Nexus formatting error: unmatched [")
    return newtext


def _adjust_lines(lines):
    """Adjust linebreaks to match ';', strip leading/trailing whitespace (PRIVATE).

    list_of_commandlines=_adjust_lines(input_text)
    Lines are adjusted so that no linebreaks occur within a commandline
    (except matrix command line)
    """
    formatted_lines = []
    for line in lines:
        # Convert line endings
        line = line.replace("\r\n", "\n").replace("\r", "\n").strip()
        if line.lower().startswith("matrix"):
            formatted_lines.append(line)
        else:
            line = line.replace("\n", " ")
            if line:
                formatted_lines.append(line)
    return formatted_lines


def _replace_parenthesized_ambigs(seq, rev_ambig_values):
    """Replace ambigs in xxx(ACG)xxx format by IUPAC ambiguity code (PRIVATE)."""
    opening = seq.find("(")
    while opening > -1:
        closing = seq.find(")")
        if closing < 0:
            raise NexusError("Missing closing parenthesis in: " + seq)
        elif closing < opening:
            raise NexusError("Missing opening parenthesis in: " + seq)
        ambig = "".join(sorted(seq[opening + 1 : closing]))
        ambig_code = rev_ambig_values[ambig.upper()]
        if ambig != ambig.upper():
            ambig_code = ambig_code.lower()
        seq = seq[:opening] + ambig_code + seq[closing + 1 :]
        opening = seq.find("(")
    return seq


def _split_tree_command(options):
    """Split the options of a TREE command into its parts (PRIVATE).

    Returns the tree name, weight, rooted flag and the Newick tree text. The
    weight and rooted flag come from [&W ...], [&R] and [&U] comments before
    the tree text; other [&...] comments there are ignored.
    """
    opts = CharBuffer(options)
    if opts.peek_nonwhitespace() == "*":
        # a star can be used to make it the default tree in some software packages
        dummy = opts.next_nonwhitespace()
    name = opts.next_word()
    if opts.next_nonwhitespace() != "=":
        raise NexusError(f"Syntax error in tree description: {options[:50]}")
    rooted = False
    weight = 1.0
    while opts.peek_nonwhitespace() == "[":
        opts.next_nonwhitespace()  # discard opening bracket
        symbol = next(opts)
        if symbol != "&":
            raise NexusError(
                "Illegal special comment [%s...] in tree description: %s"
                % (symbol, options[:50])
            )
        special = next(opts)
        value = opts.next_until("]")
        next(opts)  # discard closing bracket
        if special == "R":
            rooted = True
        elif special == "U":
            rooted = False
        elif special == "W":
            weight = float(value)
    return name, weight, rooted, opts.rest().strip()


class Commandline:
    """Represent a commandline as command and options."""

    def __init__(self, line, title):
        """Initialize the class."""
        self.options = {}
        try:
            # Assume matrix (all other command lines have been stripped of \n)
            self.command, options = line.strip().split("\n", 1)
        except ValueError:  # Not matrix
            parts = line.split()
            self.command = parts[0]
            options = " ".join(parts[1:])
        self.command = self.command.strip().lower()
        if self.command in SPECIAL_COMMANDS:
            # special commands need newlines and order of options preserved
            self.options = options.strip()
        elif options:
            try:
                tokens = _OPTION_TOKEN.findall(options)
                valued = [n for n in range(1, len(tokens)) if tokens[n] == "="]
                used = {idx for n in valued for idx in (n - 1, n, n + 1)}
                for n in valued:
                    self.options[tokens[n - 1].lower()] = tokens[n + 1]
                for n, token in enumerate(tokens):
                    if n not in used:
                        self.options[token.lower()] = None
            except ValueError:
                raise NexusError(f"Incorrect formatting in line: {line}") from None


class Block:
    """Represent a NEXUS block with block name and list of commandlines."""

    def __init__(self, title=None):
        """Initialize the class."""
        self.title = title
        self.commandlines = []


class Nexus:
    """Create the Nexus class, main class for the management of Nexus files."""

    def __init__(self, input=None):
        """Initialize the class."""
        self.ntax = 0  # number of taxa
        self.nchar = 0  # number of characters
        self.unaltered_taxlabels = []  # as in input file (incl. duplicates, etc.)
        self.taxlabels = []  # labels for taxa, ordered by their id
        self.charlabels = None  # ... and for characters
        self.statelabels = None  # ... and for states
        self.datatype = "dna"  # (standard), dna, rna, nucleotide, protein
        self.respectcase = False  # case sensitivity
        self.missing = "?"  # symbol for missing characters
        self.gap = "-"  # symbol for gap
        self.symbols = None  # set of symbols
        self.equate = None  # set of symbol synonyms
        self.matchchar = None  # matching char for matrix representation
        self.labels = None  # left, right, no
        self.transpose = False  # whether matrix is transposed
        self.interleave = False  # whether matrix is interleaved
        self.tokens = False  # unsupported
        self.eliminate = None  # unsupported
        self.matrix = None  # ...
        self.unknown_blocks = []  # blocks we don't care about
        self.taxsets = {}
        self.charsets = {}
        self.charpartitions = {}
        self.taxpartitions = {}
        self.trees = []  # list of Trees (instances of Tree class)
        self.translate = None  # Dict to translate taxon <-> taxon numbers
        self.structured = []  # structured input representation
        self.set = {}  # dict of the set command to set various options
        self.options = {}  # dict of the options command in the data block
        self.codonposset = (
            None  # name of the charpartition that defines codon positions
        )

        # some defaults
        self.options["gapmode"] = "missing"

        if input:
            self.read(input)
        else:
            self.read(DEFAULTNEXUS)

    def read(self, input):
        """Read and parse NEXUS input (a filename, file-handle, or string)."""
        # 1. Assume we have the name of a file in the execution dir or a
        # file-like object.
        # Note we need to add parsing of the path to dir/filename
        try:
            with File.as_handle(input) as fp:
                file_contents = fp.read()
                self.filename = getattr(fp, "name", "Unknown_nexus_file")
        except (TypeError, OSError, AttributeError):
            # 2. Assume we have a string from a fh.read()
            if isinstance(input, str):
                file_contents = input
                self.filename = "input_string"
            else:
                raise NexusError(f"Unrecognized input: {input[:100]} ...") from None
        # a matrix needs at least one character of input per column, so
        # _dimensions rejects an nchar larger than this
        self._input_length = len(file_contents)
        # charsets, taxsets and partitions are stored as expanded lists, so
        # _parse_list stops once all of them together hold more than about
        # 100 entries per character of input
        self._set_budget = 100 * max(self._input_length, 10000)
        file_contents = file_contents.strip().removeprefix("#NEXUS")
        commandlines = _get_command_lines(file_contents)
        # get rid of extra '#NEXUS' tokens (e.g. in merged treefiles)
        commandlines = [
            cl[6:].strip() if cl[:6].upper() == "#NEXUS" else cl for cl in commandlines
        ]
        # loop through blocks (parsing only known blocks, ignoring non-block commands)
        for title, contents in self._get_nexus_block(commandlines):
            if title in KNOWN_NEXUS_BLOCKS:
                self._parse_nexus_block(title, contents)
            else:
                self._unknown_nexus_block(title, contents)

    def _get_nexus_block(self, file_contents):
        """Return a generator for looping through Nexus blocks (PRIVATE)."""
        inblock = False
        blocklines = []
        for cl in file_contents:
            if cl.lower().startswith("begin"):
                if not inblock:
                    inblock = True
                    title = cl.split()[1].lower()
                else:
                    raise NexusError(f"Illegal block nesting in block {title}")
            elif cl.lower().startswith("end"):
                if inblock:
                    inblock = False
                    yield title, blocklines
                    blocklines = []
                else:
                    raise NexusError("Unmatched 'end'.")
            elif inblock:
                blocklines.append(cl)

    def _unknown_nexus_block(self, title, contents):
        block = Block()
        block.commandlines.append(contents)
        block.title = title
        self.unknown_blocks.append(block)

    def _parse_nexus_block(self, title, contents):
        """Parse a known Nexus Block (PRIVATE)."""
        # attached the structured block representation
        self._apply_block_structure(title, contents)
        # now check for taxa,characters,data blocks. If this stuff is defined more than once
        # the later occurrences will override the previous ones.
        block = self.structured[-1]
        for line in block.commandlines:
            # look the handler up first, so that an AttributeError raised
            # inside a known handler is not reported as an unknown command
            handler = getattr(self, "_" + line.command, None)
            if handler is None:
                raise NexusError(f"Unknown command: {line.command} ")
            handler(line.options)

    def _title(self, options):
        pass

    def _link(self, options):
        pass

    def _dimensions(self, options):
        if "ntax" in options:
            self.ntax = int(options["ntax"], 10)
        if "nchar" in options:
            nchar = int(options["nchar"], 10)
            # character sets are checked against nchar alone and expanded in
            # full, so an nchar that no matrix could fill would let a tiny
            # file use gigabytes
            if nchar > self._input_length:
                raise NexusError(
                    f"Dimensions nchar={nchar} is larger than the whole input "
                    f"({self._input_length} characters)."
                )
            self.nchar = nchar

    def _configure_datatype(self, datatype):
        """Initialize ambiguous/unambiguous character tables for ``datatype`` (PRIVATE)."""
        self.datatype = datatype.lower()
        if self.datatype in ("dna", "nucleotide"):
            self.ambiguous_values = IUPACData.ambiguous_dna_values.copy()
            self.unambiguous_letters = IUPACData.unambiguous_dna_letters
        elif self.datatype == "rna":
            self.ambiguous_values = IUPACData.ambiguous_rna_values.copy()
            self.unambiguous_letters = IUPACData.unambiguous_rna_letters
        elif self.datatype == "protein":
            self.ambiguous_values = {
                "B": "DN",
                "Z": "EQ",
                "X": IUPACData.protein_letters,
            }
            # that's how PAUP handles it (* = stop-codon)
            self.unambiguous_letters = IUPACData.protein_letters + "*"
        elif self.datatype == "standard":
            self.ambiguous_values = {}
            if not self.symbols:
                raise NexusError(
                    "Symbols must be defined when using standard datatype."
                )
            self.unambiguous_letters = "".join(self.symbols)
            if not self.respectcase:
                self.unambiguous_letters += self.unambiguous_letters.lower()
        else:
            raise NexusError("Unsupported datatype: " + self.datatype)
        self.valid_characters = (
            "".join(self.ambiguous_values) + self.unambiguous_letters
        )
        if not self.respectcase:
            self.valid_characters = (
                self.valid_characters.lower() + self.valid_characters.upper()
            )
        # Sort reverse ambig coding keys so 'ACGT':'N', not 'GTCA':'N'
        self.rev_ambiguous_values = {
            "".join(sorted(v)): k for k, v in self.ambiguous_values.items() if k != "X"
        }

    def _parse_symbols(self, raw_symbols):
        """Normalize the ``symbols=...`` value from a format command (PRIVATE)."""
        symbols = "".join(raw_symbols.split())
        if (symbols.startswith('"') and symbols.endswith('"')) or (
            symbols.startswith("'") and symbols.endswith("'")
        ):
            symbols = symbols[1:-1]
        return symbols if self.respectcase else list(symbols.upper())

    def _format(self, options):
        # Order matters: respectcase -> symbols -> datatype -> remaining options
        for key in ("symbols", "datatype"):
            if key in options and options[key] is None:
                raise NexusError(f"No value given for {key} in format command.")
        if "respectcase" in options:
            self.respectcase = True
        if "symbols" in options:
            self.symbols = self._parse_symbols(options["symbols"])
        if "datatype" in options:
            self._configure_datatype(options["datatype"])
        if not hasattr(self, "rev_ambiguous_values"):
            raise NexusError("The first format command must give the datatype.")
        # Overwrite symbols for nucleic acid datatypes
        if self.datatype in ("dna", "nucleotide", "rna"):
            self.symbols = (
                IUPACData.ambiguous_rna_letters
                if self.datatype == "rna"
                else IUPACData.ambiguous_dna_letters
            )
            self.ambiguous_values.setdefault(
                self.missing, self.unambiguous_letters + self.gap
            )
            self.ambiguous_values[self.gap] = self.gap
        for attr in ("missing", "gap", "matchchar"):
            if attr in options:
                setattr(self, attr, options[attr][0])
        for attr in ("equate", "labels"):
            if attr in options:
                setattr(self, attr, options[attr])
        if "interleave" in options and (
            options["interleave"] is None or options["interleave"].lower() == "yes"
        ):
            self.interleave = True
        if "tokens" in options:
            self.tokens = True
        if "notokens" in options:
            self.tokens = False

    def _set(self, options):
        self.set = options

    def _options(self, options):
        self.options = options

    def _eliminate(self, options):
        self.eliminate = options

    def _taxlabels(self, options):
        """Get taxon labels (PRIVATE).

        As the taxon names are already in the matrix, this is superfluous
        except for transpose matrices, which are currently unsupported anyway.
        Thus, we ignore the taxlabels command to make handling of duplicate
        taxon names easier.
        """

    def _check_taxlabels(self, taxon):
        """Check for presence of taxon in self.taxlabels (PRIVATE)."""
        # According to NEXUS standard, underscores shall be treated as spaces...,
        # so checking for identity is more difficult
        nextaxa = {t.replace(" ", "_"): t for t in self.taxlabels}
        nexid = taxon.replace(" ", "_")
        return nextaxa.get(nexid)

    def _charlabels(self, options):
        """Get labels for characters (PRIVATE)."""
        self.charlabels = {}
        opts = CharBuffer(options)
        while True:
            # get id and state
            w = opts.next_word()
            if (
                w is None
            ):  # McClade saves and reads charlabel-lists with terminal comma?!
                break
            identifier = self._resolve(w, set_type=CHARSET)
            state = quotestrip(opts.next_word())
            self.charlabels[identifier] = state
            # check for comma or end of command
            c = opts.next_nonwhitespace()
            if c is None:
                break
            elif c != ",":
                raise NexusError(f"Missing ',' in line {options}.")

    def _charstatelabels(self, options):
        self.charlabels = {}
        self.statelabels = {}
        opts = CharBuffer(options)

        # Make sure symbols are defined
        if not self.symbols:
            raise NexusError("Symbols must be defined when using character states")

        while True:
            # get id and character name
            w = opts.next_word()

            # McClade saves and reads charlabel-lists with terminal comma?!
            if w is None:
                break

            identifier = self._resolve(w, set_type=CHARSET)
            character = quotestrip(opts.next_word())

            self.charlabels[identifier] = character
            self.statelabels[identifier] = []

            # check for comma, slash or end of command
            c = opts.next_nonwhitespace()

            if c is None:
                break
            elif c != ",":
                # Check if states are defined, otherwise report error
                if c != "/":
                    raise NexusError(f"Missing ',' in line {options}.")

                # Get the first state
                state = quotestrip(opts.next_word())

                if state is None:
                    raise NexusError(f"Missing character state in line {options}.")

                while True:
                    # Make sure current state does not exceed number of
                    # available symbols
                    if len(self.statelabels[identifier]) > len(self.symbols):
                        raise NexusError(
                            "Character states exceed number of available symbols in line %s."
                            % options
                        )

                    # Add the character state to the statelabels
                    self.statelabels[identifier].append(state)

                    # Check for another state or comma to end states (last
                    # character should not have comma at end of states - but
                    # we'll ignore)
                    state = quotestrip(opts.next_word())

                    if state is None:
                        return
                    elif state == ",":
                        break

    def _statelabels(self, options):
        pass

    def _read_matrix_chars(self, line, lineiter):
        """Read character data for one taxon row (or interleaved chunk) (PRIVATE)."""
        if self.interleave:
            return "".join((line or next(lineiter)).split())
        chars = "".join(line.split())
        while len(chars) < self.nchar:
            chars += "".join(next(lineiter).split())
        return chars

    def _validate_sequence_chars(self, taxon_id, seq, chars_iter):
        """Verify every character in ``chars_iter`` is legal for this matrix (PRIVATE)."""
        for c in chars_iter:
            if c not in self.valid_characters and c != self.gap and c != self.missing:
                raise NexusError(
                    "Taxon %s: Illegal character %s in sequence %s "
                    "(check dimensions/interleaving)" % (taxon_id, c, seq)
                )

    def _parse_matrix_sequence(self, taxon_id, chars, ref, refseq):
        """Convert raw matrix characters into a validated Seq or StandardData (PRIVATE)."""
        if self.datatype == "standard":
            iupac_seq = StandardData(chars)
            self._validate_sequence_chars(
                taxon_id,
                iupac_seq,
                (coding for c in iupac_seq for coding in c["d"]),
            )
            return iupac_seq
        iupac_seq = Seq(_replace_parenthesized_ambigs(chars, self.rev_ambiguous_values))
        if ref is not None and self.matchchar:
            # Replace each matchchar by the reference character in one pass,
            # as the reference char may itself be matchchar.
            seq = str(iupac_seq)
            if self.matchchar in seq[len(ref) :]:
                raise NexusError(
                    "Taxon %s: matchchar %s past the end of the first "
                    "taxon's sequence %s (check dimensions/interleaving)"
                    % (taxon_id, self.matchchar, refseq)
                )
            iupac_seq = Seq(
                "".join(r if c == self.matchchar else c for c, r in zip(seq, ref))
                + seq[len(ref) :]
            )
        self._validate_sequence_chars(taxon_id, iupac_seq, iupac_seq)
        return iupac_seq

    def _validate_matrix(self):
        """Verify matrix sequence lengths and consistency with taxlabels (PRIVATE)."""
        for taxon, seq in self.matrix.items():
            if len(seq) != self.nchar:
                raise NexusError(
                    "Matrix Nchar %d does not match data length (%d) for taxon %s"
                    % (self.nchar, len(seq), taxon)
                )
        if sorted(self.matrix) != sorted(self.taxlabels):
            raise ValueError(
                "ERROR: TAXLABELS must be identical with MATRIX. "
                "Please Report this as a bug, and send in data file."
            )

    def _matrix(self, options):
        """Create a matrix for NEXUS object (PRIVATE)."""
        if not self.ntax or not self.nchar:
            raise NexusError("Dimensions must be specified before matrix!")
        if not hasattr(self, "rev_ambiguous_values"):
            raise NexusError(
                "A format command giving the datatype must come before matrix."
            )
        self.matrix = {}
        self._drop_add_skip()
        taxcount = 0
        first_matrix_block = True
        taken = self.matrix
        skip = {}
        present = {}
        refseq = None
        ref = None

        lines = [line.strip() for line in options.split("\n") if line.strip()]
        lineiter = iter(lines)
        for line in lineiter:
            taxcount += 1
            if taxcount > self.ntax:
                if not self.interleave:
                    raise NexusError(
                        "Too many taxa in matrix - should matrix be interleaved?"
                    )
                taxcount = 1
                first_matrix_block = False
                taken = set()
                skip = {}
                present = {t.replace(" ", "_"): t for t in self.taxlabels}
            linechars = CharBuffer(line)
            taxon_id = quotestrip(linechars.next_word())
            chars = self._read_matrix_chars(linechars.rest().strip(), lineiter)
            iupac_seq = self._parse_matrix_sequence(
                taxon_id,
                chars,
                None if taxcount == 1 else ref,
                refseq,
            )
            if taxcount == 1 and self.datatype != "standard":
                refseq = iupac_seq
                ref = str(refseq)

            unique_id = _unique_label(taken, taxon_id, skip)
            if first_matrix_block:
                self.unaltered_taxlabels.append(taxon_id)
                self.matrix[unique_id] = iupac_seq
                self.taxlabels.append(unique_id)
            else:
                if taxcount <= len(self.taxlabels):
                    taken.add(self.taxlabels[taxcount - 1])
                taxon_present = present.get(unique_id.replace(" ", "_"))
                if not taxon_present:
                    raise NexusError(
                        "Taxon %s not in first block of interleaved "
                        "matrix. Check matrix dimensions and interleave." % unique_id
                    )
                self.matrix[taxon_present] += iupac_seq
        if taxcount < self.ntax:
            raise NexusError("Not enough taxa in matrix.")
        if taxcount > self.ntax:
            raise NexusError("Too many taxa in matrix.")
        self._validate_matrix()

    def _translate(self, options):
        """Translate a Nexus file (PRIVATE)."""
        self.translate = {}
        opts = CharBuffer(options)
        while True:
            # get id and state
            word = opts.next_word()
            try:
                identifier = int(word)
            except (ValueError, TypeError) as e:
                # int() of a non-number, or of None when the number is missing
                raise NexusError(f"Format error in line {options}.") from e
            # hyphen allowed in unquoted labels (biopython/biopython#1022)
            label = opts.next_word("-")
            if label is None:
                raise NexusError(f"Missing label for {identifier} in line {options}.")
            self.translate[identifier] = quotestrip(label)
            # check for comma or end of command
            c = opts.next_nonwhitespace()
            if c is None:
                break
            elif c != ",":
                raise NexusError(f"Missing ',' in line {options}.")

    def _utree(self, options):
        """Use 'utree' to denote an unrooted tree (ex: clustalx) (PRIVATE)."""
        self._tree(options)

    def _tree(self, options):
        name, weight, rooted, newick = _split_tree_command(options)
        tree = Tree(name=name, weight=weight, rooted=rooted, tree=newick)
        # if there's an active translation table, translate
        if self.translate:
            for n in tree.get_terminals():
                try:
                    tree.node(n).data.taxon = safename(
                        self.translate[int(tree.node(n).data.taxon)]
                    )
                except (ValueError, KeyError):
                    raise NexusError(
                        "Unable to substitute %s using 'translate' data."
                        % tree.node(n).data.taxon
                    ) from None
        self.trees.append(tree)

    def _apply_block_structure(self, title, lines):
        """Apply Block structure to the NEXUS file (PRIVATE)."""
        block = Block("")
        block.title = title
        for line in lines:
            block.commandlines.append(Commandline(line, title))
        self.structured.append(block)

    def _taxset(self, options):
        """Create unique taxset (PRIVATE)."""
        name, taxa = self._get_indices(options, set_type=TAXSET)
        self.taxsets[name] = sorted(taxa)

    def _charset(self, options):
        """Create unique character set (PRIVATE)."""
        name, sites = self._get_indices(options, set_type=CHARSET)
        self.charsets[name] = sorted(sites)

    def _parse_partition(self, options, set_type, kind):
        """Parse a taxpartition or charpartition command (PRIVATE)."""
        partition = {}
        quotelevel = ""
        opts = CharBuffer(options)
        name = self._name_n_vector(opts)
        if not name:
            raise NexusError(f"Formatting error in {kind}: {options} ")
        # Subpartitions are separated by unquoted commas
        sub = []
        while True:
            w = next(opts)
            if w is None or (w == "," and not quotelevel):
                subname, subindices = self._get_indices(
                    "".join(sub), set_type=set_type, separator=":"
                )
                partition[subname] = sorted(subindices)
                sub = []
                if w is None:
                    break
            else:
                if w == quotelevel:
                    quotelevel = ""
                elif not quotelevel and w in "'\"":
                    quotelevel = w
                sub.append(w)
        return name, partition

    def _taxpartition(self, options):
        """Collect taxpartition from a NEXUS file (PRIVATE)."""
        name, partition = self._parse_partition(options, TAXSET, "taxpartition")
        self.taxpartitions[name] = partition

    def _codonposset(self, options):
        """Read codon positions from a codons block as written from McClade (PRIVATE).

        Here codonposset is just a fancy name for a character partition with
        the name CodonPositions and the partitions N,1,2,3
        """
        prev_partitions = set(self.charpartitions)
        self._charpartition(options)
        codonname = [n for n in self.charpartitions if n not in prev_partitions]
        if len(codonname) != 1:
            raise NexusError(f"Formatting Error in codonposset: {options} ")
        self.codonposset = codonname[0]

    def _codeset(self, options):
        pass

    def _charpartition(self, options):
        """Collect character partition from NEXUS file (PRIVATE)."""
        name, partition = self._parse_partition(options, CHARSET, "charpartition")
        self.charpartitions[name] = partition

    def _get_indices(self, options, set_type=CHARSET, separator="="):
        r"""Parse the taxset/charset specification (PRIVATE).

        e.g. '1 2   3 - 5 dog cat   10 - 20 \\ 3'
        --> {0,1,2,3,4,'dog','cat',9,12,15,18}
        """
        opts = CharBuffer(options)
        name = self._name_n_vector(opts, separator=separator)
        indices = self._parse_list(opts, set_type=set_type)
        if indices is None:
            raise NexusError(f"Formatting error in line: {options} ")
        return name, indices

    def _name_n_vector(self, opts, separator="="):
        """Extract name and check that it's not in vector format (PRIVATE)."""
        rest = opts.rest()
        name = opts.next_word()
        # we ignore * before names
        if name == "*":
            name = opts.next_word()
        if not name:
            raise NexusError(f"Formatting error in line: {rest} ")
        name = quotestrip(name)
        if opts.peek_nonwhitespace() == "(":
            opts.next_nonwhitespace()  # the "("
            qualifier = (opts.next_word() or "").lower()
            if opts.next_nonwhitespace() != ")":
                raise NexusError(f"Formatting error in line: {rest} ")
            if qualifier == "vector":
                raise NexusError(f"Unsupported VECTOR format in line: {rest} ")
            elif qualifier != "standard":
                raise NexusError(f"Unknown qualifier in line: {rest} ")
        if opts.next_nonwhitespace() != separator:
            raise NexusError(f"Formatting error in line: {rest} ")
        return name

    def _parse_list_range(self, options_buffer, start, identifier, set_type):
        r"""Parse the ``- end [\ step]`` tail of a range in a NEXUS list (PRIVATE)."""
        options_buffer.next_nonwhitespace()  # consume '-'
        end = self._resolve(options_buffer.next_word(), set_type=set_type)
        if set_type == CHARSET:
            step = 1
            if options_buffer.peek_nonwhitespace() == "\\":
                options_buffer.next_nonwhitespace()  # consume '\'
                step = int(options_buffer.next_word())
            return range(start, end + 1, step)
        if isinstance(start, list) or isinstance(end, list):
            raise NexusError(
                "Name if character sets not allowed in range definition: %s"
                % identifier
            )
        return self.taxlabels[
            self.taxlabels.index(start) : self.taxlabels.index(end) + 1
        ]

    def _parse_list(self, options_buffer, set_type):
        r"""Parse a NEXUS list (PRIVATE).

        e.g. [1, 2, 4-8\\2, dog, cat] --> {1,2,4,6,8,17,21},
        (assuming dog is taxon no. 17 and cat is taxon no. 21).

        The result is a set, so that a range or a set name repeated in the
        list is not stored again for each repeat.
        """
        items = set()
        if not options_buffer.peek_nonwhitespace():
            return items
        try:
            # A badly formed list (e.g. "1-", "1-5\\0" or a set name in a
            # range) raises ValueError or TypeError: report it as a
            # formatting error.  Anything else, such as MemoryError, is
            # not about the format, so let it propagate.
            while identifier := options_buffer.next_word():
                start = self._resolve(identifier, set_type=set_type)
                if options_buffer.peek_nonwhitespace() == "-":
                    new = self._parse_list_range(
                        options_buffer, start, identifier, set_type
                    )
                elif isinstance(start, list):
                    new = start
                else:
                    new = (start,)
                self._set_budget -= len(new)
                if self._set_budget < 0:
                    raise NexusError(
                        "Character sets, taxon sets and partitions are too "
                        "large for the size of the input."
                    )
                items.update(new)
        except NexusError:
            raise
        except (ValueError, TypeError):
            return None
        return items

    def _resolve_charset(self, identifier):
        try:
            n = int(identifier)
        except ValueError:
            if self.charlabels:
                for k, label in self.charlabels.items():
                    if label == identifier:
                        return k
            if self.charsets and identifier in self.charsets:
                return self.charsets[identifier]
            raise NexusError(f"Unknown character identifier: {identifier}") from None
        if 1 <= n <= self.nchar:
            return n - 1
        raise NexusError(
            f"Illegal character identifier: {n}, "
            f"not between 1 and nchar (={self.nchar})."
        )

    def _resolve_taxset(self, identifier):
        try:
            n = int(identifier)
        except ValueError:
            if taxlabels_id := self._check_taxlabels(identifier):
                return taxlabels_id
            if self.taxsets and identifier in self.taxsets:
                return self.taxsets[identifier]
            raise NexusError(f"Unknown taxon identifier: {identifier}") from None
        if 1 <= n <= self.ntax:
            # taxlabels can be shorter than ntax, e.g. with no matrix.
            if n > len(self.taxlabels):
                raise NexusError(f"Unknown taxon identifier: {identifier}")
            return self.taxlabels[n - 1]
        raise NexusError(
            f"Illegal taxon identifier: {n}, not between 1 and ntax (={self.ntax})."
        )

    def _resolve(self, identifier, set_type=None):
        """Translate identifier in list into character/taxon index (PRIVATE).

        Characters (which are referred to by their index in Nexus.py):
            Plain numbers are returned minus 1 (Nexus indices to python indices)
            Text identifiers are translated into their indices (if plain character identifiers),
            the first hit in charlabels is returned (charlabels don't need to be unique)
            or the range of indices is returned (if names of character sets).
        Taxa (which are referred to by their unique name in Nexus.py):
            Plain numbers are translated in their taxon name, underscores and spaces are considered equal.
            Names are returned unchanged (if plain taxon identifiers), or the names in
            the corresponding taxon set is returned.

        """
        identifier = quotestrip(identifier)
        if not set_type:
            raise NexusError("INTERNAL ERROR: Need type to resolve identifier.")
        if set_type == CHARSET:
            return self._resolve_charset(identifier)
        if set_type == TAXSET:
            return self._resolve_taxset(identifier)
        raise NexusError(f"Unknown set specification: {set_type}.")

    def _stateset(self, options):
        # Not implemented
        pass

    def _changeset(self, options):
        # Not implemented
        pass

    def _treeset(self, options):
        # Not implemented
        pass

    def _treepartition(self, options):
        # Not implemented
        pass

    def write_nexus_data_partitions(
        self,
        matrix=None,
        filename=None,
        blocksize=None,
        interleave=False,
        exclude=(),
        delete=(),
        charpartition=None,
        comment="",
        mrbayes=False,
    ):
        """Write a nexus file for each partition in charpartition.

        Only non-excluded characters and non-deleted taxa are included,
        just the data block is written.
        """
        if not matrix:
            matrix = self.matrix
        if not matrix:
            return
        if not filename:
            filename = self.filename
        if charpartition:
            pfilenames = {}
            for p in charpartition:
                total_exclude = list(exclude)
                total_exclude.extend(
                    c for c in range(self.nchar) if c not in charpartition[p]
                )
                total_exclude = _make_unique(total_exclude)
                pcomment = comment + "\nPartition: " + p + "\n"
                dot = filename.rfind(".")
                if dot > 0:
                    pfilename = filename[:dot] + "_" + p + ".data"
                else:
                    pfilename = filename + "_" + p
                pfilenames[p] = pfilename
                self.write_nexus_data(
                    filename=pfilename,
                    matrix=matrix,
                    blocksize=blocksize,
                    interleave=interleave,
                    exclude=total_exclude,
                    delete=delete,
                    comment=pcomment,
                    append_sets=False,
                    mrbayes=mrbayes,
                )
            return pfilenames
        else:
            fn = self.filename + ".data"
            self.write_nexus_data(
                filename=fn,
                matrix=matrix,
                blocksize=blocksize,
                interleave=interleave,
                exclude=exclude,
                delete=delete,
                comment=comment,
                append_sets=False,
                mrbayes=mrbayes,
            )
            return fn

    def _validate_delete_taxa(self, delete):
        """Raise NexusError if any taxon in ``delete`` is unknown (PRIVATE)."""
        if any(not self._check_taxlabels(t) for t in delete):
            raise NexusError(
                f"Unknown taxa: {', '.join(set(delete).difference(self.taxlabels))}"
            )

    def _write_data_header(
        self,
        fh,
        ntax_adjusted,
        nchar_adjusted,
        interleave_flag,
        exclude,
        comment,
        omit_NEXUS,
    ):
        """Write the #NEXUS header, dimensions, format and charlabels (PRIVATE)."""
        if not omit_NEXUS:
            fh.write("#NEXUS\n")
        if comment:
            fh.write(f"[{comment}]\n")
        fh.write("begin data;\n")
        fh.write(f"dimensions ntax={ntax_adjusted} nchar={nchar_adjusted};\n")
        fh.write(f"format datatype={self.datatype}")
        if self.respectcase:
            fh.write(" respectcase")
        for attr in ("missing", "gap", "matchchar", "labels", "equate"):
            if val := getattr(self, attr):
                fh.write(f" {attr}={val}")
        if interleave_flag:
            fh.write(" interleave")
        fh.write(";\n")
        if self.charlabels:
            newcharlabels = self._adjust_charlabels(exclude=exclude)
            clkeys = sorted(newcharlabels)
            fh.write(
                "charlabels "
                + ", ".join(f"{k + 1} {safename(newcharlabels[k])}" for k in clkeys)
                + ";\n"
            )

    def _write_matrix_body(
        self,
        fh,
        undelete,
        cropped_matrix,
        nchar_adjusted,
        blocksize,
        interleave,
        interleave_by_partition,
        partition_names,
        newpartition,
        mrbayes,
    ):
        """Write the matrix body in partitioned, interleaved, or sequential layout (PRIVATE)."""
        safe_names = {t: safename(t, mrbayes=mrbayes) for t in undelete}
        namelength = max(len(name) for name in safe_names.values())
        if interleave_by_partition:
            seek = 0
            for p in partition_names:
                fh.write(f"[{interleave_by_partition}: {p}]\n")
                plen = len(newpartition[p])
                if plen > 0:
                    for taxon in undelete:
                        fh.write(safe_names[taxon].ljust(namelength + 1))
                        fh.write(cropped_matrix[taxon][seek : seek + plen] + "\n")
                    fh.write("\n")
                else:
                    fh.write("[empty]\n\n")
                seek += plen
        elif interleave:
            for seek in range(0, nchar_adjusted, blocksize):
                for taxon in undelete:
                    fh.write(safe_names[taxon].ljust(namelength + 1))
                    fh.write(cropped_matrix[taxon][seek : seek + blocksize] + "\n")
                fh.write("\n")
        else:
            for taxon in undelete:
                if blocksize < nchar_adjusted:
                    fh.write(safe_names[taxon] + "\n")
                else:
                    fh.write(safe_names[taxon].ljust(namelength + 1))
                taxon_seq = cropped_matrix[taxon]
                for seek in range(0, nchar_adjusted, blocksize):
                    fh.write(taxon_seq[seek : seek + blocksize] + "\n")

    def write_nexus_data(
        self,
        filename=None,
        matrix=None,
        exclude=(),
        delete=(),
        blocksize=None,
        interleave=False,
        interleave_by_partition=False,
        comment=None,
        omit_NEXUS=False,
        append_sets=True,
        mrbayes=False,
        codons_block=True,
    ):
        """Write a nexus file with data and sets block to a file or handle.

        Character sets and partitions are appended by default, and are
        adjusted according to excluded characters (i.e. character sets
        still point to the same sites (not necessarily same positions),
        without including the deleted characters.

        - filename - Either a filename as a string (which will be opened,
          written to and closed), or a handle object (which will
          be written to but NOT closed).
        - interleave_by_partition - Optional name of partition (string)
        - omit_NEXUS - Boolean.  If true, the '#NEXUS' line normally at the
          start of the file is omitted.

        Returns the filename/handle used to write the data.
        """
        matrix = matrix or self.matrix
        if not matrix:
            return
        filename = filename or self.filename
        self._validate_delete_taxa(delete)
        partition_names = ()
        newpartition = {}
        if interleave_by_partition:
            if interleave_by_partition not in self.charpartitions:
                raise NexusError(f"Unknown partition: {interleave_by_partition!r}")
            partition = self.charpartitions[interleave_by_partition]
            partition_names = _sort_keys_by_values(partition)
            newpartition = {
                p: [c for c in sites if c not in exclude]
                for p, sites in partition.items()
            }
        undelete = [
            taxon for taxon in self.taxlabels if taxon in matrix and taxon not in delete
        ]
        cropped_matrix = _seqmatrix2strmatrix(
            self.crop_matrix(matrix, exclude=exclude, delete=delete)
        )
        if not undelete or undelete[0] == "":
            return
        ntax_adjusted = len(undelete)
        nchar_adjusted = len(cropped_matrix[undelete[0]])
        if not blocksize:
            blocksize = 70 if interleave else self.nchar

        with File.as_handle(filename, mode="w") as fh:
            self._write_data_header(
                fh,
                ntax_adjusted,
                nchar_adjusted,
                bool(interleave or interleave_by_partition),
                exclude,
                comment,
                omit_NEXUS,
            )
            fh.write("matrix\n")
            self._write_matrix_body(
                fh,
                undelete,
                cropped_matrix,
                nchar_adjusted,
                blocksize,
                interleave,
                interleave_by_partition,
                partition_names,
                newpartition,
                mrbayes,
            )
            fh.write(";\nend;\n")
            if append_sets:
                if codons_block:
                    fh.write(
                        self.append_sets(
                            exclude=exclude,
                            delete=delete,
                            mrbayes=mrbayes,
                            include_codons=False,
                        )
                    )
                    fh.write(
                        self.append_sets(
                            exclude=exclude,
                            delete=delete,
                            mrbayes=mrbayes,
                            codons_only=True,
                        )
                    )
                else:
                    fh.write(
                        self.append_sets(
                            exclude=exclude, delete=delete, mrbayes=mrbayes
                        )
                    )
        return filename

    def _compute_exclude_offsets(self, exclude):
        """Map each original character index to its post-exclusion index (PRIVATE)."""
        offset = 0
        offlist = []
        for c in range(self.nchar):
            if c in exclude:
                offset += 1
                offlist.append(-1)
            else:
                offlist.append(c - offset)
        return offlist

    @staticmethod
    def _format_partition_cmd(command, name, partition, filter_fn, format_fn):
        """Format a charpartition/codonposset/taxpartition command string (PRIVATE)."""
        names = _sort_keys_by_values(partition)
        entries = []
        for sn in names:
            filtered = filter_fn(partition[sn])
            if filtered:
                entries.append(f"{safename(sn)}: {format_fn(filtered)}")
        if not entries:
            return None
        return f"{command} {safename(name)} = {', '.join(entries)}"

    def _append_basic_sets(self, setsb, offlist, exclude, delete, mrbayes):
        """Append charset and taxset definitions to ``setsb`` (PRIVATE)."""
        for n, ns in self.charsets.items():
            cset = [offlist[c] for c in ns if c not in exclude]
            if cset:
                setsb.append(f"charset {safename(n)} = {_compact4nexus(cset)}")
        for n, s in self.taxsets.items():
            tset = [safename(t, mrbayes=mrbayes) for t in s if t not in delete]
            if tset:
                setsb.append(f"taxset {safename(n)} = {' '.join(tset)}")

    def append_sets(
        self,
        exclude=(),
        delete=(),
        mrbayes=False,
        include_codons=True,
        codons_only=False,
    ):
        """Return a sets block."""
        if not self.charsets and not self.taxsets and not self.charpartitions:
            return ""
        setsb = ["\nbegin codons" if codons_only else "\nbegin sets"]
        offlist = self._compute_exclude_offsets(exclude)
        if not codons_only:
            self._append_basic_sets(setsb, offlist, exclude, delete, mrbayes)
        for n, p in self.charpartitions.items():
            if (not include_codons and n == CODONPOSITIONS) or (
                codons_only and n != CODONPOSITIONS
            ):
                continue
            command = (
                "codonposset"
                if include_codons and n == CODONPOSITIONS
                else "charpartition"
            )
            cmd = self._format_partition_cmd(
                command,
                n,
                p,
                lambda sites: [offlist[c] for c in sites if c not in exclude],
                _compact4nexus,
            )
            if cmd:
                setsb.append(cmd)
        for n, p in self.taxpartitions.items():
            cmd = self._format_partition_cmd(
                "taxpartition",
                n,
                p,
                lambda taxa: [t for t in taxa if t not in delete],
                lambda taxa: " ".join(safename(x) for x in taxa),
            )
            if cmd:
                setsb.append(cmd)
        setsb.append("end;\n")
        return "" if len(setsb) == 2 else ";\n".join(setsb)

    def _default_export_filename(self, extension):
        """Build default export filename replacing known Nexus extensions (PRIVATE)."""
        if "." in self.filename and self.filename.rsplit(".", 1)[-1].lower() in (
            "paup",
            "nexus",
            "nex",
            "dat",
        ):
            return self.filename.rsplit(".", 1)[0] + extension
        return self.filename + extension

    def export_fasta(self, filename=None, width=70):
        """Write matrix into a fasta file."""
        filename = filename or self._default_export_filename(".fas")
        with open(filename, "w") as fh:
            for taxon in self.taxlabels:
                fh.write(">" + safename(taxon) + "\n")
                seq_str = str(self.matrix[taxon])
                fh.writelines(
                    seq_str[i : i + width] + "\n" for i in range(0, len(seq_str), width)
                )
        return filename

    def export_phylip(self, filename=None):
        """Write matrix into a PHYLIP file.

        Note that this writes a relaxed PHYLIP format file, where the names
        are not truncated, nor checked for invalid characters.
        """
        filename = filename or self._default_export_filename(".phy")
        with open(filename, "w") as fh:
            fh.write("%d %d\n" % (self.ntax, self.nchar))
            fh.writelines(
                f"{safename(taxon)} {self.matrix[taxon]!s}\n"
                for taxon in self.taxlabels
            )
        return filename

    def _update_constant_site(self, site, seqsite, gap_as_missing):
        """Return updated (pos, states) tuple if site remains constant, else None (PRIVATE)."""
        pos, prev = site
        if (
            seqsite == self.missing
            or (gap_as_missing and seqsite == self.gap)
            or seqsite == prev
        ):
            return site
        if (
            seqsite in prev
            or prev == self.missing
            or (gap_as_missing and prev == self.gap)
        ):
            return (pos, self.ambiguous_values.get(seqsite, seqsite))
        if seqsite in self.ambiguous_values:
            intersect = set(self.ambiguous_values[seqsite]).intersection(prev)
            if intersect:
                return (pos, "".join(intersect))
        return None

    def constant(self, matrix=None, delete=(), exclude=()):
        """Return a list with all constant characters."""
        matrix = matrix or self.matrix
        undelete = [t for t in self.taxlabels if t in matrix and t not in delete]
        if not undelete:
            return None
        if len(undelete) == 1:
            return [x for x in range(len(matrix[undelete[0]])) if x not in exclude]
        # Expand all ambiguous values for the first sequence
        constant = [
            (x, self.ambiguous_values.get(n.upper(), n.upper()))
            for x, n in enumerate(str(matrix[undelete[0]]))
            if x not in exclude
        ]
        gap_as_missing = self.options["gapmode"].lower() == "missing"
        for taxon in undelete[1:]:
            row = matrix[taxon]
            newconstant = []
            for site in constant:
                updated = self._update_constant_site(
                    site, row[site[0]].upper(), gap_as_missing
                )
                if updated is not None:
                    newconstant.append(updated)
            constant = newconstant
        return [s[0] for s in constant]

    def cstatus(self, site, delete=(), narrow=True):
        """Summarize character.

        narrow=True:  paup-mode (a c ? --> ac; ? ? ? --> ?)
        narrow=false:           (a c ? --> a c g t -; ? ? ? --> a c g t -)
        """
        undelete = [t for t in self.taxlabels if t not in delete]
        if not undelete:
            return None
        gap_as_missing = self.options.get("gapmode") == "missing"
        states = set()
        for t in undelete:
            c = self.matrix[t][site].upper()
            if gap_as_missing and c == self.gap:
                c = self.missing
            if narrow and c == self.missing:
                states.add(c)
            else:
                states.update(self.ambiguous_values[c])
        if narrow and len(states) > 1:
            states.discard(self.missing)
        return sorted(states)

    def weighted_stepmatrix(self, name="your_name_here", exclude=(), delete=()):
        """Calculate a stepmatrix for weighted parsimony.

        See Wheeler (1990), Cladistics 6:269-275 and
        Felsenstein (1981), Biol. J. Linn. Soc. 16:183-196
        """
        m = StepMatrix(self.unambiguous_letters, self.gap)
        for site in [s for s in range(self.nchar) if s not in exclude]:
            cstatus = self.cstatus(site, delete)
            for i, b1 in enumerate(cstatus[:-1]):
                for b2 in cstatus[i + 1 :]:
                    m.add(b1.upper(), b2.upper(), 1)
        return m.transformation().weighting().smprint(name=name)

    def crop_matrix(self, matrix=None, delete=(), exclude=()):
        """Return a matrix without deleted taxa and excluded characters."""
        matrix = matrix or self.matrix
        self._validate_delete_taxa(delete)
        undelete = [t for t in self.taxlabels if t in matrix and t not in delete]
        if exclude == []:
            return {t: matrix[t] for t in undelete}
        if not undelete:
            return {}
        m = [str(matrix[k]) for k in undelete]
        sitesm = [s for i, s in enumerate(zip(*m)) if i not in exclude]
        if not sitesm:
            return {t: Seq("") for t in undelete}
        seqs = [Seq("".join(x)) for x in zip(*sitesm)]
        return dict(zip(undelete, seqs))

    def bootstrap(self, matrix=None, delete=(), exclude=()):
        """Return a bootstrapped matrix."""
        matrix = matrix or self.matrix
        seqobjects = isinstance(next(iter(matrix.values())), Seq)
        cm = self.crop_matrix(delete=delete, exclude=exclude)
        if not cm or not next(iter(cm.values())):
            return cm
        undelete = [t for t in self.taxlabels if t in cm]
        sitesm = list(zip(*(str(cm[t]) if seqobjects else cm[t] for t in undelete)))
        bootstrapsitesm = [
            sitesm[random.randint(0, len(sitesm) - 1)] for _ in range(len(sitesm))
        ]
        bootstrapseqs = ["".join(x) for x in zip(*bootstrapsitesm)]
        if seqobjects:
            bootstrapseqs = [Seq(s) for s in bootstrapseqs]
        return dict(zip(undelete, bootstrapseqs))

    def add_sequence(self, name, sequence):
        """Add a sequence (string) to the matrix."""
        if not name:
            raise NexusError("New sequence must have a name")

        diff = self.nchar - len(sequence)
        if diff < 0:
            self.insert_gap(self.nchar, -diff)
        elif diff > 0:
            sequence += self.missing * diff

        if self.matrix is None:
            # A new Nexus() has no matrix until insert_gap makes one, which
            # it does not do for an empty first sequence.
            self.matrix = {}
        # The matrix has the same names as taxlabels, as a dict, so looking
        # one up does not scan the list. The skip dict lets repeats of a name
        # carry on from the last copy found, but only while names are just
        # added: if the matrix has been replaced, changed size, or its last
        # name is not the one this method added, since the last call (or this
        # object has no skip dict yet, as when unpickled from an older
        # version), a name may have been removed, so start afresh.
        state = (len(self.matrix), next(reversed(self.matrix), None))
        if (
            getattr(self, "_add_skip_matrix", None) is not self.matrix
            or getattr(self, "_add_skip_state", None) != state
        ):
            self._add_skip = {}
        unique_name = _unique_label(self.matrix, name, self._add_skip)

        self.matrix[unique_name] = Seq(sequence)
        self._add_skip_matrix = self.matrix
        self._add_skip_state = (len(self.matrix), unique_name)
        self.ntax += 1
        self.taxlabels.append(unique_name)
        self.unaltered_taxlabels.append(name)

    def _drop_add_skip(self):
        """Forget add_sequence's cache of names, and the matrix it holds (PRIVATE)."""
        for name in ("_add_skip", "_add_skip_matrix", "_add_skip_state"):
            self.__dict__.pop(name, None)

    def insert_gap(self, pos, n=1, leftgreedy=False):
        """Add a gap into the matrix and adjust charsets and partitions.

        pos=0: first position
        pos=nchar: last position
        """

        def _adjust(set, x, d, leftgreedy=False):
            """Adjust character sets if gaps are inserted (PRIVATE).

            Takes care of new gaps within a coherent character set.
            """
            # if 3 gaps are inserted at pos. 9 in a set that looks like 1 2 3  8 9 10 11 13 14 15
            # then the adjusted set will be 1 2 3  8 9 10 11 12 13 14 15 16 17 18
            # but inserting into position 8 it will stay like 1 2 3 11 12 13 14 15 16 17 18
            set.sort()
            addpos = 0
            for i, c in enumerate(set):
                if c >= x:
                    set[i] = c + d
                # if we add gaps within a group of characters, we want the gap position included in this group
                if c == x and (leftgreedy or (i > 0 and set[i - 1] == c - 1)):
                    addpos = i
            if addpos > 0:
                set[addpos:addpos] = list(range(x, x + d))
            return set

        if pos < 0 or pos > self.nchar:
            raise NexusError("Illegal gap position: %d" % pos)
        if n == 0:
            return
        sitesm = list(zip(*(str(self.matrix[t]) for t in self.taxlabels)))
        sitesm[pos:pos] = [["-"] * len(self.taxlabels)] * n
        mapped = ["".join(x) for x in zip(*sitesm)]
        listed = [(taxon, Seq(mapped[i])) for i, taxon in enumerate(self.taxlabels)]
        self.matrix = dict(listed)
        self._drop_add_skip()
        self.nchar += n
        # now adjust character sets
        for i, s in self.charsets.items():
            self.charsets[i] = _adjust(s, pos, n, leftgreedy=leftgreedy)
        for p in self.charpartitions:
            for sp, s in self.charpartitions[p].items():
                self.charpartitions[p][sp] = _adjust(s, pos, n, leftgreedy=leftgreedy)
        # now adjust character state labels
        self.charlabels = self._adjust_charlabels(insert=[pos] * n)
        return self.charlabels

    def _adjust_charlabels(self, exclude=None, insert=None):
        """Return adjusted indices of self.charlabels if characters are excluded or inserted (PRIVATE)."""
        if exclude and insert:
            raise NexusError("Can't exclude and insert at the same time")
        if not self.charlabels:
            return None
        if exclude:
            sorted_exclude = sorted(exclude)
            excluded_set = set(sorted_exclude)
            return {
                c - bisect.bisect_left(sorted_exclude, c): label
                for c, label in sorted(self.charlabels.items())
                if c not in excluded_set
            }
        if insert:
            sorted_insert = sorted(insert)
            return {
                c + bisect.bisect_right(sorted_insert, c): label
                for c, label in sorted(self.charlabels.items())
            }
        return self.charlabels

    def invert(self, charlist):
        """Return all character indices that are not in charlist."""
        return [c for c in range(self.nchar) if c not in charlist]

    def gaponly(self, include_missing=False):
        """Return gap-only sites."""
        gap = set(self.gap)
        if include_missing:
            gap.add(self.missing)
        sitesm = zip(*(str(self.matrix[t]) for t in self.taxlabels))
        return [i for i, site in enumerate(sitesm) if set(site).issubset(gap)]

    def terminal_gap_to_missing(self, missing=None, skip_n=True):
        """Replace all terminal gaps with missing character.

        Mixtures like ???------??------- are properly resolved.
        """
        if not missing:
            missing = self.missing
        replace = [self.missing, self.gap]
        if not skip_n:
            replace.extend(["n", "N"])
        for taxon in self.taxlabels:
            sequence = str(self.matrix[taxon])
            length = len(sequence)
            start, end = get_start_end(sequence, skiplist=replace)
            if start == -1 and end == -1:
                sequence = missing * length
            else:
                sequence = sequence[: end + 1] + missing * (length - end - 1)
                sequence = start * missing + sequence[start:]
            if length != len(sequence):
                raise RuntimeError(
                    "Illegal sequence manipulation in "
                    "Nexus.terminal_gap_to_missing in taxon %s" % taxon
                )
            self.matrix[taxon] = Seq(sequence)


try:
    from . import cnexus
except ImportError as ex:
    warnings.warn(
        f"Import of C module failed ({ex}). Falling back to slow Python implementation",
        BiopythonWarning,
    )

    def _get_command_lines(file_contents):
        lines = _kill_comments_and_break_lines(file_contents)
        commandlines = _adjust_lines(lines)
        return commandlines

else:

    def _get_command_lines(file_contents):
        decommented = cnexus.scanfile(file_contents)
        # check for unmatched parentheses
        if decommented == "[" or decommented == "]":
            raise NexusError(f"Unmatched {decommented}")
        # cnexus can't return lists, so in analogy we separate
        # commandlines with chr(7) (a character that shouldn't be part of a
        # nexus file under normal circumstances)
        commandlines = _adjust_lines(decommented.split(chr(7)))
        return commandlines


if __name__ == "__main__":
    from Bio._utils import run_doctest

    run_doctest()
