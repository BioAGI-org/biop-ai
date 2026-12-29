# Copyright (C) 2002, 2004 Thomas Hamelryck (thamelry@binf.ku.dk)
# All rights reserved.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Fast atom neighbor lookup using a KD tree (implemented in C)."""

import numpy as np

from Bio.PDB.Entity import Entity
from Bio.PDB.PDBExceptions import PDBException
from Bio.PDB.Selection import entity_levels
from Bio.PDB.Selection import unfold_entities
from Bio.PDB.Selection import uniqueify
from Bio.PDB.Structure import Structure


def _get_structure(entity):
    """Return the Structure holding the entity, or None (PRIVATE)."""
    while isinstance(entity, Entity) and entity.parent is not None:
        entity = entity.parent
    return entity if isinstance(entity, Structure) else None


def _number_structures(entities):
    """Number the separate Structure objects holding the entities (PRIVATE).

    Returns a dictionary from id(structure) to its number, in order of first
    appearance, or an empty dictionary if there are fewer than two structures.
    """
    numbers: dict = {}
    for entity in entities:
        structure = _get_structure(entity)
        if structure is not None:
            numbers.setdefault(id(structure), len(numbers))
    return numbers if len(numbers) > 1 else {}


class NeighborSearch:
    """Class for neighbor searching.

    This class can be used for two related purposes:

     1. To find all atoms/residues/chains/models/structures within radius
        of a given query position.
     2. To find all atoms/residues/chains/models/structures that are within
        a fixed radius of each other.

    NeighborSearch makes use of the KDTree class implemented in C for speed.
    """

    def __init__(self, atom_list, bucket_size=10):
        """Create the object.

        Arguments:
         - atom_list - list of atoms. This list is used in the queries.
           It can contain atoms from different structures.
         - bucket_size - bucket size of KD tree. You can play around
           with this to optimize speed if you feel like it.

        """
        from Bio.PDB.kdtrees import KDTree

        self.atom_list = atom_list
        # get the coordinates
        coord_list = [a.get_coord() for a in atom_list]
        # to Nx3 array of type float
        self.coords = np.array(coord_list, dtype="d")
        if not bucket_size > 1:
            raise ValueError(f"bucket_size must be greater than 1, not {bucket_size}")
        if self.coords.shape[1] != 3:
            raise ValueError(
                f"Expected 3D atom coordinates, found {self.coords.shape[1]}D"
            )
        self.kdt = KDTree(self.coords, bucket_size)

    # Private

    def _get_unique_residue_pairs(self, neighbors):
        """Translate atom pairs to pairs of their parents (PRIVATE).

        Pairs are unique by object identity, keep the order in which they are
        first seen, and leave out pairs of atoms with the same parent. Also
        returns the list of all the parents.
        """
        # Atom indexes as pairs (N,2) for vectorised mapping
        pairs = np.fromiter(
            (i for n in neighbors for i in (n.index1, n.index2)),
            dtype=np.int64,
            count=2 * len(neighbors),
        ).reshape(-1, 2)
        # Map each atom to its parent once per atom instead of once per pair
        parents: list = []
        seen: dict = {}
        parent_idx = np.empty(len(self.atom_list), dtype=np.int64)
        for k, atom in enumerate(self.atom_list):
            parent = atom.get_parent()
            key = id(parent)
            if key not in seen:
                seen[key] = len(parents)
                parents.append(parent)
            parent_idx[k] = seen[key]
        p = parent_idx[pairs]
        p = p[p[:, 0] != p[:, 1]]
        # One integer per pair is much faster to deduplicate than a row
        _, first = np.unique(p[:, 0] * len(parents) + p[:, 1], return_index=True)
        first.sort()
        return [(parents[i], parents[j]) for i, j in p[first].tolist()], parents

    def _get_unique_pairs(self, pair_list, numbers):
        """Order the entities in each pair and remove duplicates (PRIVATE).

        Entities are compared by their ids, not by identity, so the residues
        of a point mutation count as one. That comparison ignores which
        structure an entity is in, so entities from separate structures are
        told apart by the numbers given by _number_structures.
        """
        if not numbers:
            return uniqueify(
                (p1, p2) if p1 < p2 else (p2, p1) for p1, p2 in pair_list if p1 != p2
            )
        unique_pairs: dict = {}
        for p1, p2 in pair_list:
            s1 = numbers.get(id(_get_structure(p1)))
            s2 = numbers.get(id(_get_structure(p2)))
            separate = s1 is not None and s2 is not None and s1 != s2
            if p1 == p2 and not separate:
                continue
            try:
                swap = s1 > s2 if p1 == p2 else not p1 < p2
            except TypeError:
                # Ids of different types, such as None and a string
                if not separate:
                    raise
                swap = s1 > s2
            if swap:
                p1, p2, s1, s2 = p2, p1, s2, s1
            unique_pairs.setdefault((p1, p2, s1, s2), (p1, p2))
        return list(unique_pairs.values())

    # Public

    def search(self, center, radius, level="A"):
        """Neighbor search.

        Return all atoms/residues/chains/models/structures
        that have at least one atom within radius of center.
        What entity level is returned (e.g. atoms or residues)
        is determined by level (A=atoms, R=residues, C=chains,
        M=models, S=structures).

        Arguments:
         - center - NumPy array
         - radius - float
         - level - char (A, R, C, M, S)

        """
        if level not in entity_levels:
            raise PDBException(f"{level}: Unknown level")
        center = np.require(center, dtype="d", requirements="C")
        if center.shape != (3,):
            raise ValueError("Expected a 3-dimensional NumPy array")
        points = self.kdt.search(center, radius)
        atom_list = [self.atom_list[point.index] for point in points]
        if level == "A":
            return atom_list
        else:
            return unfold_entities(atom_list, level)

    def search_all(self, radius, level="A"):
        """All neighbor search.

        Search all entities that have atoms pairs within
        radius.

        Arguments:
         - radius - float
         - level - char (A, R, C, M, S)

        Above atom level, each pair is given once, with the smaller entity
        first. Chains are ordered by chain id alone, so if chains in
        different models have the same id, neither is smaller, and the one
        from the model with the greater id comes first.

        Entities are the same if their ids, and those of the model and chain
        holding them, are equal. Such pairs are left out. This includes the
        residues of a point mutation, which are alternatives to each other.
        Entities from separate Structure objects are always told apart,
        whatever their ids; if these are equal or cannot be ordered, the
        structure first in the atom list comes first.

        """
        if level not in entity_levels:
            raise PDBException(f"{level}: Unknown level")
        neighbors = self.kdt.neighbor_search(radius)
        if not neighbors:
            return []
        atom_list = self.atom_list

        if level == "A":
            # return atoms
            return [(atom_list[n.index1], atom_list[n.index2]) for n in neighbors]

        pair_list, residues = self._get_unique_residue_pairs(neighbors)
        numbers = _number_structures(residues)
        pair_list = self._get_unique_pairs(pair_list, numbers)
        for _ in range(entity_levels.index("R"), entity_levels.index(level)):
            pair_list = self._get_unique_pairs(
                [(p1.get_parent(), p2.get_parent()) for p1, p2 in pair_list], numbers
            )
        return pair_list
