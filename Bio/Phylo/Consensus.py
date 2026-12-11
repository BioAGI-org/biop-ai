# Copyright (C) 2013 by Yanbo Ye (yeyanbo289@gmail.com)
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Classes and methods for finding consensus trees.

This module contains a ``_BitString`` class to assist the consensus tree
searching and some common consensus algorithms such as strict, majority rule and
adam consensus.
"""

import itertools
import random

import numpy as np

from Bio.Align import MultipleSeqAlignment
from Bio.Phylo import BaseTree
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


class _BitString(str):
    """Helper class for binary string data (PRIVATE).

    Assistant class of binary string data used for storing and
    counting compatible clades in consensus tree searching. It includes
    some binary manipulation(&|^~) methods.

    _BitString is a sub-class of ``str`` object that only accepts two
    characters('0' and '1'), with additional functions for binary-like
    manipulation(&|^~). It is used to count and store the clades in
    multiple trees in consensus tree searching. During counting, the
    clades will be considered the same if their terminals(in terms of
    ``name`` attribute) are the same.

    For example, let's say two trees are provided as below to search
    their strict consensus tree::

        tree1: (((A, B), C),(D, E))
        tree2: ((A, (B, C)),(D, E))

    For both trees, a _BitString object '11111' will represent their
    root clade. Each '1' stands for the terminal clade in the list
    [A, B, C, D, E], the terminal names in sorted order, not the order
    a tree happens to list them in. For the clade ((A, B), C) in tree1
    and (A, (B, C)) in tree2, they both can be represented by '11100'.
    Similarly, '11000' represents clade
    (A, B) in tree1, '01100' represents clade (B, C) in tree2, and '00011'
    represents clade (D, E) in both trees.

    So, with the ``_count_clades`` function in this module, finally we
    can get the clade counts and their _BitString representation as follows
    (the root and terminals are omitted)::

        clade   _BitString   count
        ABC     '11100'     2
        DE      '00011'     2
        AB      '11000'     1
        BC      '01100'     1

    To get the _BitString representation of a clade, we can use the following
    code snippet::

        # suppose we are provided with a tree list, the first thing to do is
        # to get all the terminal names in the first tree, sorted (an
        # unnamed terminal, None, first)
        term_names = [term.name for term in _sorted_terminals(trees[0])]
        # for a specific clade in any of the tree, also get its terminal names
        clade_term_names = [term.name for term in clade.get_terminals()]
        # then create a boolean list
        boolvals = [name in clade_term_names for name in term_names]
        # create the string version and pass it to _BitString
        bitstr = _BitString(''.join(map(str, map(int, boolvals))))
        # or, equivalently:
        bitstr = _BitString.from_bool(boolvals)

    To convert back::

        # get all the terminal clades of the first tree, in the same order
        terms = _sorted_terminals(trees[0])
        # get the index of terminal clades in bitstr
        index_list = bitstr.index_one()
        # get all terminal clades by index
        clade_terms = [terms[i] for i in index_list]
        # create a new calde and append all the terminal clades
        new_clade = BaseTree.Clade()
        new_clade.clades.extend(clade_terms)

    Examples
    --------
    >>> from Bio.Phylo.Consensus import _BitString
    >>> bitstr1 = _BitString('11111')
    >>> bitstr2 = _BitString('11100')
    >>> bitstr3 = _BitString('01101')
    >>> bitstr1
    _BitString('11111')
    >>> bitstr2 & bitstr3
    _BitString('01100')
    >>> bitstr2 | bitstr3
    _BitString('11101')
    >>> bitstr2 ^ bitstr3
    _BitString('10001')
    >>> bitstr2.index_one()
    [0, 1, 2]
    >>> bitstr3.index_one()
    [1, 2, 4]
    >>> bitstr3.index_zero()
    [0, 3]
    >>> bitstr1.contains(bitstr2)
    True
    >>> bitstr2.contains(bitstr3)
    False
    >>> bitstr2.independent(bitstr3)
    False
    >>> bitstr1.iscompatible(bitstr2)
    True
    >>> bitstr2.iscompatible(bitstr3)
    False

    """

    def __new__(cls, strdata):
        """Init from a binary string data."""
        if isinstance(strdata, str) and len(strdata) == strdata.count(
            "0"
        ) + strdata.count("1"):
            return str.__new__(cls, strdata)
        else:
            raise TypeError(
                "The input should be a binary string composed of '0' and '1'"
            )

    def __and__(self, other):
        selfint = int(self, 2)
        otherint = int(other, 2)
        resultint = selfint & otherint
        return _BitString(f"{resultint:0{len(self)}b}")

    def __or__(self, other):
        selfint = int(self, 2)
        otherint = int(other, 2)
        resultint = selfint | otherint
        return _BitString(f"{resultint:0{len(self)}b}")

    def __xor__(self, other):
        selfint = int(self, 2)
        otherint = int(other, 2)
        resultint = selfint ^ otherint
        return _BitString(f"{resultint:0{len(self)}b}")

    def __rand__(self, other):
        selfint = int(self, 2)
        otherint = int(other, 2)
        resultint = otherint & selfint
        return _BitString(f"{resultint:0{len(self)}b}")

    def __ror__(self, other):
        selfint = int(self, 2)
        otherint = int(other, 2)
        resultint = otherint | selfint
        return _BitString(f"{resultint:0{len(self)}b}")

    def __rxor__(self, other):
        selfint = int(self, 2)
        otherint = int(other, 2)
        resultint = otherint ^ selfint
        return _BitString(f"{resultint:0{len(self)}b}")

    def __repr__(self):
        return "_BitString(" + str.__repr__(self) + ")"

    def index_one(self):
        """Return a list of positions where the element is '1'."""
        return [i for i, n in enumerate(self) if n == "1"]

    def index_zero(self):
        """Return a list of positions where the element is '0'."""
        return [i for i, n in enumerate(self) if n == "0"]

    def contains(self, other):
        """Check if current bitstr1 contains another one bitstr2.

        That is to say, the bitstr2.index_one() is a subset of
        bitstr1.index_one().

        Examples:
            "011011" contains "011000", "011001", "000011"

        Be careful, "011011" also contains "000000". Actually, all _BitString
        objects contain all-zero _BitString of the same length.

        """
        a = int(self, 2)
        b = int(other, 2)
        return (a & b) == b

    def independent(self, other):
        """Check if current bitstr1 is independent of another one bitstr2.

        That is to say the bitstr1.index_one() and bitstr2.index_one() have
        no intersection.

        Be careful, all _BitString objects are independent of all-zero _BitString
        of the same length.
        """
        return (int(self, 2) & int(other, 2)) == 0

    def iscompatible(self, other):
        """Check if current bitstr1 is compatible with another bitstr2.

        Two conditions are considered as compatible:
         1. bitstr1.contain(bitstr2) or vice versa;
         2. bitstr1.independent(bitstr2).

        """
        a = int(self, 2)
        b = int(other, 2)
        ab = a & b
        return ab == b or ab == a or ab == 0

    @classmethod
    def from_bool(cls, bools):
        return cls("".join("1" if b else "0" for b in bools))


def strict_consensus(trees):
    """Search strict consensus tree from multiple trees.

    :Parameters:
        trees : iterable
            iterable of trees to produce consensus tree.

    """
    trees_iter = iter(trees)
    first_tree = next(trees_iter)

    # _count_clades indexes every bitstring by the terminals in this order
    terms = _sorted_terminals(first_tree)
    bitstr_counts, tree_count = _count_clades(itertools.chain([first_tree], trees_iter))

    # Store integer bitmasks for strict clades
    n_terms = len(terms)
    strict_masks = [
        int(bitstr, 2) for bitstr, t in bitstr_counts.items() if t[0] == tree_count
    ]
    strict_masks.sort(key=int.bit_count, reverse=True)
    # Create root
    root = BaseTree.Clade()
    if strict_masks[0].bit_count() == n_terms:
        root.clades.extend(terms)
    else:
        raise ValueError("Taxons in provided trees should be consistent")
    # make a bitmask to clades dict and store root clade
    bitmask_clades = {strict_masks[0]: root}
    # create inner clades
    for mask in strict_masks[1:]:
        clade_terms = [terms[i] for i in _mask_indices(mask, n_terms)]
        clade_terms_set = set(clade_terms)
        clade = BaseTree.Clade()
        clade.clades.extend(clade_terms)
        for bs, c in bitmask_clades.items():
            # check if it should be the parent of current clade
            if (bs & mask) == mask:
                # remove old bitmask
                del bitmask_clades[bs]
                # update clade children
                c.clades = [child for child in c.clades if child not in clade_terms_set]
                # set current clade as child of c
                c.clades.append(clade)
                # update bitmask and clade
                bitmask_clades[bs ^ mask] = c
                break
        # put new clade
        bitmask_clades[mask] = clade
    return BaseTree.Tree(root=root)


def majority_consensus(trees, cutoff=0):
    """Search majority rule consensus tree from multiple trees.

    This is an extend majority rule method, which means the you can set any
    cutoff between 0 ~ 1 instead of 0.5. The default value of cutoff is 0 to
    create a relaxed binary consensus tree in any condition (as long as one of
    the provided trees is a binary tree). The branch length of each consensus
    clade in the result consensus tree is the average length of all counts for
    that clade.

    :Parameters:
        trees : iterable
            iterable of trees to produce consensus tree.

    """
    tree_iter = iter(trees)
    first_tree = next(tree_iter)

    # _count_clades indexes every bitstring by the terminals in this order
    terms = _sorted_terminals(first_tree)
    # Unrooted trees, such as those from nj, are drawn with three clades at
    # the root. Note how many each tree has, for when to stop (see below).
    root_sizes = set()

    def noting_root_sizes(trees):
        for tree in trees:
            root_sizes.add(len(tree.root.clades))
            yield tree

    bitstr_counts, tree_count = _count_clades(
        noting_root_sizes(itertools.chain([first_tree], tree_iter))
    )
    three_way_roots = root_sizes == {3}

    # Sort bitmasks by descending #occurrences, then #tips, then tip names
    n_terms = len(terms)
    mask_items = [
        (int(bitstr, 2), count, bl_sum)
        for bitstr, (count, bl_sum) in bitstr_counts.items()
    ]
    mask_items.sort(
        key=lambda item: (item[1], item[0].bit_count(), item[0]), reverse=True
    )
    root = BaseTree.Clade()
    root_mask = mask_items[0][0]
    if root_mask.bit_count() == n_terms:
        root.clades.extend(terms)
    else:
        raise ValueError("Taxons in provided trees should be consistent")
    # Make a bitmask-to-clades dict and store root clade
    bitmask_clades = {root_mask: root}
    # create inner clades
    for mask, count_in_trees, branch_length_sum in mask_items[1:]:
        # apply majority rule
        confidence = 100.0 * count_in_trees / tree_count
        if confidence < cutoff * 100.0:
            break
        bsckeys = sorted(bitmask_clades, key=int.bit_count, reverse=True)

        # check if current clade is compatible with previous clades and
        # record its possible parent and child clades.
        compatible = True
        parent_mask = None
        child_masks = []  # multiple independent children
        for bs in bsckeys:
            ab = bs & mask
            if ab != mask and ab != bs and ab != 0:
                compatible = False
                break
            # assign the closest ancestor as its parent
            # as bsckeys is sorted, it should be the last one
            if ab == mask:
                parent_mask = bs
            # assign the closest descendant as its child
            # the largest and independent clades
            if ab == bs and bs != mask and all((c & bs) == 0 for c in child_masks):
                child_masks.append(bs)
        if not compatible:
            continue

        clade_terms = [terms[i] for i in _mask_indices(mask, n_terms)]
        clade_terms_set = set(clade_terms)
        clade = BaseTree.Clade()
        clade.clades.extend(clade_terms)
        clade.confidence = confidence
        clade.branch_length = branch_length_sum / count_in_trees

        if parent_mask is not None:
            # insert current clade; remove old bitmask
            parent_clade = bitmask_clades.pop(parent_mask)
            # update parent clade children
            parent_clade.clades = [
                c for c in parent_clade.clades if c not in clade_terms_set
            ]
            # set current clade as child of parent_clade
            parent_clade.clades.append(clade)
            # update clade
            bitmask_clades[parent_mask] = parent_clade

        if child_masks:
            remove_terms = set()
            for c in child_masks:
                for idx in _mask_indices(c, n_terms):
                    remove_terms.add(terms[idx])
                child_clade = bitmask_clades[c]
                parent_clade.clades.remove(child_clade)
                clade.clades.append(child_clade)
            clade.clades = [c for c in clade.clades if c not in remove_terms]
        # put new clade
        bitmask_clades[mask] = clade
        # A fully resolved tree of n tips has n - 1 clades. A tree with n - 2
        # and three clades at the root is fully resolved as an unrooted tree.
        # Stop there only if every tree was drawn with three clades at the
        # root: a clade joining two of the root's clades would then add no
        # split, only a root, with support counting just the trees drawn
        # with those tips as a clade. Rooted trees go on, as every tree may
        # have that clade.
        if len(bitmask_clades) == n_terms - 1 or (
            three_way_roots
            and len(bitmask_clades) == n_terms - 2
            and len(root.clades) == 3
        ):
            break
    return BaseTree.Tree(root=root)


def adam_consensus(trees):
    """Search Adam Consensus tree from multiple trees.

    :Parameters:
        trees : list
            list of trees to produce consensus tree.

    """
    clades = [tree.root for tree in trees]
    return BaseTree.Tree(root=_part(clades), rooted=True)


def _part(clades):
    """Recursive function for Adam Consensus algorithm (PRIVATE)."""
    new_clade = None
    terms = clades[0].get_terminals()
    term_names = [term.name for term in terms]
    if len(terms) == 1 or len(terms) == 2:
        new_clade = clades[0]
    else:
        bitstrs = {_BitString("1" * len(terms))}
        for clade in clades:
            for child in clade.clades:
                bitstr = _clade_to_bitstr(child, term_names)
                to_remove = set()
                to_add = set()
                for bs in bitstrs:
                    if bs == bitstr:
                        continue
                    elif bs.contains(bitstr):
                        to_add.add(bitstr)
                        to_add.add(bs ^ bitstr)
                        to_remove.add(bs)
                    elif bitstr.contains(bs):
                        to_add.add(bs ^ bitstr)
                    elif not bs.independent(bitstr):
                        to_add.add(bs & bitstr)
                        to_add.add(bs & bitstr ^ bitstr)
                        to_add.add(bs & bitstr ^ bs)
                        to_remove.add(bs)
                # bitstrs = bitstrs | to_add
                bitstrs ^= to_remove
                if to_add:
                    for ta in sorted(to_add, key=lambda bs: bs.count("1")):
                        independent = True
                        for bs in bitstrs:
                            if not ta.independent(bs):
                                independent = False
                                break
                        if independent:
                            bitstrs.add(ta)
        new_clade = BaseTree.Clade()
        for bitstr in sorted(bitstrs):
            indices = bitstr.index_one()
            if len(indices) == 1:
                new_clade.clades.append(terms[indices[0]])
            elif len(indices) == 2:
                bifur_clade = BaseTree.Clade()
                bifur_clade.clades.append(terms[indices[0]])
                bifur_clade.clades.append(terms[indices[1]])
                new_clade.clades.append(bifur_clade)
            elif len(indices) > 2:
                part_names = [term_names[i] for i in indices]
                next_clades = []
                for clade in clades:
                    next_clades.append(_sub_clade(clade, part_names))
                # next_clades = [clade.common_ancestor([clade.find_any(name=name) for name in part_names]) for clade in clades]
                new_clade.clades.append(_part(next_clades))
    return new_clade


def _sub_clade(clade, term_names):
    """Extract a compatible subclade that only contains the given terminal names (PRIVATE)."""
    term_clades = [clade.find_any(name) for name in term_names]
    sub_clade = clade.common_ancestor(term_clades)
    if len(term_names) != sub_clade.count_terminals():
        temp_clade = BaseTree.Clade()
        temp_clade.clades.extend(term_clades)
        for c in sub_clade.find_clades(terminal=False, order="preorder"):
            if c == sub_clade.root:
                continue
            children = set(c.find_clades(terminal=True)) & set(term_clades)
            if children:
                for tc in temp_clade.find_clades(terminal=False, order="preorder"):
                    tc_children = set(tc.clades)
                    tc_new_clades = tc_children - children
                    if children.issubset(tc_children) and tc_new_clades:
                        tc.clades = list(tc_new_clades)
                        child_clade = BaseTree.Clade()
                        child_clade.clades.extend(list(children))
                        tc.clades.append(child_clade)
        sub_clade = temp_clade
    return sub_clade


def _count_clades(trees):
    """Count distinct clades (different sets of terminal names) in the trees (PRIVATE).

    Return a tuple first a dict of bitstring (representing clade) and a tuple of its count of
    occurrences and sum of branch length for that clade, second the number of trees processed.

    Every bitstring is indexed by the terminal names in sorted order (see
    ``_sorted_terminals``), so a clade has the same bitstring in every tree
    however the trees list their tips. Raise ValueError unless all the trees
    have the same terminal names.

    :Parameters:
        trees : iterable
            An iterable that returns the trees to count

    """
    mask_counts = {}
    tree_count = 0
    term_names = None
    name_to_mask = None
    for tree in trees:
        tree_count += 1
        names = [term.name for term in _sorted_terminals(tree)]
        if term_names is None:
            term_names = names
            name_to_mask = _term_name_masks(term_names)
        elif names != term_names:
            raise ValueError("Taxons in provided trees should be consistent")
        for clade, mask in _tree_to_bitmasks(tree, name_to_mask).items():
            if mask in mask_counts:
                count, sum_bl = mask_counts[mask]
                mask_counts[mask] = (count + 1, sum_bl + (clade.branch_length or 0))
            else:
                mask_counts[mask] = (1, clade.branch_length or 0)
    if term_names is None:
        return {}, tree_count
    n_terms = len(term_names)
    bitstrs = {
        _BitString(f"{mask:0{n_terms}b}"): val for mask, val in mask_counts.items()
    }
    return bitstrs, tree_count


def get_support(target_tree, trees, len_trees=None):
    """Calculate branch support for a target tree given bootstrap replicate trees.

    :Parameters:
        target_tree : Tree
            tree to calculate branch support for.
        trees : iterable
            iterable of trees used to calculate branch support.
        len_trees : int
            optional count of replicates in trees. len_trees must be provided
            when len(trees) is not a valid operation.

    """
    term_names = sorted(term.name for term in target_tree.find_clades(terminal=True))
    name_to_mask = _term_name_masks(term_names)
    bitmasks = {}

    size = len_trees
    if size is None:
        try:
            size = len(trees)
        except TypeError:
            raise TypeError(
                "Trees does not support len(trees), "
                "you must provide the number of replicates in trees "
                "as the optional parameter len_trees."
            ) from None

    target_masks = _tree_to_bitmasks(target_tree, name_to_mask)
    for clade in target_tree.find_clades(terminal=False):
        bitmasks[target_masks[clade]] = [clade, 0]
    for tree in trees:
        for mask in _tree_to_bitmasks(tree, name_to_mask).values():
            entry = bitmasks.get(mask)
            if entry is not None:
                entry[1] += 1
                entry[0].confidence = entry[1] * 100.0 / size
    return target_tree


def bootstrap(msa, times):
    """Generate bootstrap replicates from a multiple sequence alignment (OBSOLETE).

    :Parameters:
        msa : MultipleSeqAlignment
            multiple sequence alignment to generate replicates.
        times : int
            number of bootstrap times.

    """
    length = len(msa[0])
    i = 0
    while i < times:
        i += 1
        yield _bootstrap_replicate(msa, length)


def _bootstrap_replicate(msa, length):
    """Return one bootstrap replicate of an alignment of the given length (PRIVATE).

    The replicate adds up ``msa[:, col : col + 1]`` for ``length`` columns
    drawn at random with replacement. A plain MultipleSeqAlignment is
    resampled in one go instead, giving the same alignment.
    """
    if length and _is_plain_msa(msa, length):
        cols = [random.randint(0, length - 1) for j in range(length)]
        return _resample_plain_msa(msa, cols)
    item = None
    for j in range(length):
        col = random.randint(0, length - 1)
        if item is None:
            item = msa[:, col : col + 1]
        else:
            item += msa[:, col : col + 1]
    return item


def _is_plain_msa(msa, length):
    """Check if _resample_plain_msa gives the same replicate as slicing (PRIVATE).

    That is a MultipleSeqAlignment without column annotations, whose rows
    are plain SeqRecord objects with a fully defined Seq of the given length,
    no features or per-letter annotations, and no molecule type or a str one
    (adding the one-column slices together copies most other values,
    while this would always share them with the original record).
    Anything else goes through slicing and adding the columns, which handles
    all of that.
    """
    return (
        isinstance(msa, MultipleSeqAlignment)
        and not msa.column_annotations
        and all(
            type(rec) is SeqRecord
            and type(rec.seq) is Seq
            and rec.seq.defined
            and len(rec.seq) == length
            and not rec.features
            and not rec.letter_annotations
            and type(rec.annotations.get("molecule_type", "")) is str
            for rec in msa
        )
    )


def _resample_plain_msa(msa, cols):
    """Build the alignment of the given columns of a plain MSA (PRIVATE).

    This gives the same result as adding up ``msa[:, col : col + 1]`` for
    each column, without building one alignment per column. Slicing a
    SeqRecord keeps only its id, name, description and molecule type, and
    adding the slices keeps those, so the rows here keep the same. The
    alignment annotations are not kept by slicing either.
    """
    cols = np.array(cols)
    records = []
    for rec in msa:
        letters = np.frombuffer(bytes(rec.seq), dtype=np.uint8)[cols]
        new = SeqRecord(
            Seq(letters.tobytes()),
            id=rec.id,
            name=rec.name,
            description=rec.description,
        )
        if "molecule_type" in rec.annotations:
            new.annotations["molecule_type"] = rec.annotations["molecule_type"]
        records.append(new)
    return MultipleSeqAlignment(records)


def bootstrap_trees(alignment, times, tree_constructor):
    """Generate bootstrap replicate trees from a multiple sequence alignment.

    :Parameters:
        alignment : Alignment or MultipleSeqAlignment object
            multiple sequence alignment to generate replicates.
        times : int
            number of bootstrap times.
        tree_constructor : TreeConstructor
            tree constructor to be used to build trees.

    """
    if isinstance(alignment, MultipleSeqAlignment):
        length = len(alignment[0])
        for i in range(times):
            bootstrapped_alignment = _bootstrap_replicate(alignment, length)
            tree = tree_constructor.build_tree(bootstrapped_alignment)
            yield tree
    else:
        n, m = alignment.shape
        for i in range(times):
            cols = [random.randint(0, m - 1) for j in range(m)]
            tree = tree_constructor.build_tree(alignment[:, cols])
            yield tree


def bootstrap_consensus(alignment, times, tree_constructor, consensus):
    """Consensus tree of a series of bootstrap trees for a multiple sequence alignment.

    :Parameters:
        alignment : Alignment or MultipleSeqAlignment object
            Multiple sequence alignment to generate replicates.
        times : int
            Number of bootstrap times.
        tree_constructor : TreeConstructor
            Tree constructor to be used to build trees.
        consensus : function
            Consensus method in this module: ``strict_consensus``,
            ``majority_consensus``, ``adam_consensus``.

    """
    trees = bootstrap_trees(alignment, times, tree_constructor)
    tree = consensus(trees)
    return tree


def _sorted_terminals(tree):
    """Return a tree's terminals sorted by name, the order BitStrings use (PRIVATE).

    An unnamed terminal (None) sorts first, so it never ties with a tip named
    "None" and the order does not depend on how the tree lists its tips.
    """
    terms = []
    stack = [tree.root]
    while stack:
        clade = stack.pop()
        if clade.clades:
            stack.extend(reversed(clade.clades))
        else:
            terms.append(clade)
    terms.sort(key=lambda term: (term.name is not None, str(term.name)))
    return terms


def _term_name_masks(term_names):
    """Map each terminal name to its integer bitmask (PRIVATE)."""
    n = len(term_names)
    name_to_mask = {}
    for i, name in enumerate(term_names):
        bit = 1 << (n - 1 - i)
        if name in name_to_mask:
            name_to_mask[name] |= bit
        else:
            name_to_mask[name] = bit
    return name_to_mask


def _mask_indices(mask, n_terms):
    """Return sorted 0-based positions of set bits in ``mask`` (PRIVATE)."""
    indices = []
    m = mask
    while m:
        lsb = m & -m
        indices.append(n_terms - lsb.bit_length())
        m ^= lsb
    indices.reverse()
    return indices


def _tree_to_bitmasks(tree, name_to_mask):
    """Map each non-terminal clade to its integer bitmask (PRIVATE).

    The masks are worked out bottom up in one pass, but the dict lists the
    clades in preorder, the order of ``tree.find_clades(terminal=False)``.
    Callers rely on that order, for example to add up branch lengths in the
    same order or to keep the last of several clades with the same mask.
    """
    clade_masks = {}
    preorder = []
    stack = [(tree.root, False)]
    while stack:
        clade, visited = stack.pop()
        if visited:
            mask = 0
            for child in clade.clades:
                mask |= clade_masks[child]
            clade_masks[clade] = mask
        elif clade.clades:
            preorder.append(clade)
            stack.append((clade, True))
            for child in reversed(clade.clades):
                stack.append((child, False))
        else:
            clade_masks[clade] = name_to_mask.get(clade.name, 0)
    return {clade: clade_masks[clade] for clade in preorder}


def _clade_to_bitstr(clade, tree_term_names):
    """Create a BitString representing a clade, given ordered tree taxon names (PRIVATE)."""
    clade_term_names = {term.name for term in clade.find_clades(terminal=True)}
    return _BitString.from_bool((name in clade_term_names) for name in tree_term_names)


def _tree_to_bitstrs(tree, term_names):
    """Create a dict of a tree's clades to corresponding BitStrings (PRIVATE).

    The BitStrings are indexed by ``term_names``. Trees whose BitStrings are
    to be compared must share one list of names, not each use the order of
    its own terminals, or one clade gets different BitStrings in different
    trees and different clades get the same one.
    """
    n_terms = len(term_names)
    name_to_mask = _term_name_masks(term_names)
    return {
        clade: _BitString(f"{mask:0{n_terms}b}")
        for clade, mask in _tree_to_bitmasks(tree, name_to_mask).items()
    }


def _bitstring_topology(tree, term_names):
    """Generate a branch length dict for a tree, keyed by BitStrings (PRIVATE).

    Create a dict of all clades' BitStrings, indexed by ``term_names``, to
    the corresponding branch lengths (rounded to 5 decimal places).
    """
    bitstrs = {}
    for clade, bitstr in _tree_to_bitstrs(tree, term_names).items():
        bitstrs[bitstr] = round(clade.branch_length or 0.0, 5)
    return bitstrs


def _equal_topology(tree1, tree2):
    """Are two trees are equal in terms of topology and branch lengths (PRIVATE).

    (Branch lengths checked to 5 decimal places.)
    """
    term_names1 = {term.name for term in tree1.find_clades(terminal=True)}
    term_names2 = {term.name for term in tree2.find_clades(terminal=True)}
    term_names = [term.name for term in _sorted_terminals(tree1)]
    return (term_names1 == term_names2) and (
        _bitstring_topology(tree1, term_names) == _bitstring_topology(tree2, term_names)
    )
