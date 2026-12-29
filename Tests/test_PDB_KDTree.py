# Copyright 2009-2010 by Eric Talevich.  All rights reserved.
# Revisions copyright 2010 by Peter Cock.  All rights reserved.
#
# Converted by Eric Talevich from an older unit test copyright 2002
# by Thomas Hamelryck.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Unit tests for those parts of the Bio.PDB module using Bio.PDB.kdtrees."""

import inspect
import platform
import sys
import threading
import unittest

import support

try:
    from numpy import argsort
    from numpy import array
    from numpy import dot
    from numpy import sqrt
    from numpy.random import random
except ImportError:
    from Bio import MissingExternalDependencyError

    raise MissingExternalDependencyError(
        "Install NumPy if you want to use Bio.PDB."
    ) from None

try:
    from Bio.PDB import kdtrees
except ImportError:
    from Bio import MissingExternalDependencyError

    raise MissingExternalDependencyError(
        "C module Bio.PDB.kdtrees not compiled"
    ) from None

from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.NeighborSearch import NeighborSearch
from Bio.PDB.PDBParser import PDBParser

PDB_DIR = support.DATA / "PDB"


class NeighborTest(unittest.TestCase):
    def test_neighbor_search(self):
        """NeighborSearch: Find nearby randomly generated coordinates.

        Based on the self test in Bio.PDB.NeighborSearch.
        """

        class RandomAtom:
            def __init__(self):
                self.coord = 100 * random(3)

            def get_coord(self):
                return self.coord

        for i in range(20):
            atoms = [RandomAtom() for j in range(100)]
            ns = NeighborSearch(atoms)
            hits = ns.search_all(5.0)
            self.assertIsInstance(hits, list)
            self.assertGreaterEqual(len(hits), 0)
        x = array([250, 250, 250])  # Far away from our random atoms
        self.assertEqual([], ns.search(x, 5.0, "A"))
        self.assertEqual([], ns.search(x, 5.0, "R"))
        self.assertEqual([], ns.search(x, 5.0, "C"))
        self.assertEqual([], ns.search(x, 5.0, "M"))
        self.assertEqual([], ns.search(x, 5.0, "S"))

    def test_search_center_not_3d(self):
        """NeighborSearch: A center that is not a 3D point raises ValueError."""

        class FixedAtom:
            def get_coord(self):
                return array([0.0, 0.0, 0.0])

        ns = NeighborSearch([FixedAtom(), FixedAtom()])
        with self.assertRaisesRegex(ValueError, "Expected a 3-dimensional NumPy array"):
            ns.search(array([0.0, 0.0]), 5.0)

    def test_invalid_arguments(self):
        """Bad bucket size or coordinates raise ValueError, not assert."""

        class FlatAtom:
            def get_coord(self):
                return array([1.0, 2.0])

        for bad in (1, float("nan")):
            with self.subTest(bucket_size=bad):
                with self.assertRaisesRegex(
                    ValueError, "bucket_size must be greater than 1"
                ):
                    NeighborSearch([FlatAtom()], bucket_size=bad)
        with self.assertRaisesRegex(ValueError, "Expected 3D atom coordinates"):
            NeighborSearch([FlatAtom(), FlatAtom()])

    def test_neighbor_search_all(self):
        """NeighborSearch: search_all at A, R and C level matches brute force."""

        from Bio.PDB.StructureBuilder import StructureBuilder

        builder = StructureBuilder()
        builder.init_structure("X")
        builder.init_model(0)
        serial = 0
        for chain_id in "ABC":
            builder.init_chain(chain_id)
            builder.init_seg(" ")
            for rseq in range(1, 21):
                builder.init_residue("ALA", " ", rseq, " ")
                center = 20 * random(3)
                for k in range(rseq):
                    coord = center + random(3)
                    builder.init_atom(f"X{k}", coord, 0, 1, " ", f"X{k}", serial, "C")
                    serial += 1
        atoms = list(builder.get_structure().get_atoms())
        ns = NeighborSearch(atoms)
        radius = 5
        coords = array([a.coord for a in atoms])
        for level in "ARC":
            depth = "ARCMS".index(level)
            expected = set()
            for i in range(len(atoms)):
                for j in range(len(atoms)):
                    if sum((coords[i] - coords[j]) ** 2) <= radius**2:
                        p1, p2 = atoms[i], atoms[j]
                        for _ in range(depth):
                            p1, p2 = p1.get_parent(), p2.get_parent()

                        if p1 is not p2:
                            expected.add(frozenset((id(p1), id(p2))))
            hits = ns.search_all(radius, level)
            self.assertEqual(len(hits), len(expected))
            self.assertEqual({frozenset((id(a), id(b))) for a, b in hits}, expected)

    def assertPairsOrdered(self, pairs):
        self.assertTrue(pairs)
        for first, second in pairs:
            self.assertLess(first, second)

    def test_search_all_smaller_entity_first(self):
        """search_all puts the smaller entity first, whatever the atom order."""
        structure = PDBParser(QUIET=True).get_structure("X", PDB_DIR / "1A8O.pdb")
        atoms = list(structure.get_atoms())
        expected = NeighborSearch(atoms).search_all(4.0, "R")
        self.assertPairsOrdered(expected)
        reversed_pairs = NeighborSearch(atoms[::-1]).search_all(4.0, "R")
        self.assertPairsOrdered(reversed_pairs)
        self.assertEqual(set(reversed_pairs), set(expected))

    def test_search_all_order(self):
        """search_all gives the pairs in the same order as a simple search."""
        # Three overlapping models, each with chains A, B and C
        structure = PDBParser(QUIET=True).get_structure("X", PDB_DIR / "1LCD.pdb")
        atoms = list(structure.get_atoms())
        ns = NeighborSearch(atoms)
        expected = [
            (atoms[n.index1], atoms[n.index2]) for n in ns.kdt.neighbor_search(4.0)
        ]
        for level in "RCM":
            parents = [(a1.get_parent(), a2.get_parent()) for a1, a2 in expected]
            # The order of a set depends on the order of insertion
            expected = list(
                {(p1, p2) if p1 < p2 else (p2, p1) for p1, p2 in parents if p1 != p2}
            )
            with self.subTest(level=level):
                self.assertTrue(expected)
                self.assertEqual(ns.search_all(4.0, level), expected)

    def test_search_all_no_neighbors(self):
        """search_all without neighbors does not need the atoms' parents."""

        class FixedAtom:
            def __init__(self, x):
                self.x = x

            def get_coord(self):
                return array([self.x, 0.0, 0.0])

        ns = NeighborSearch([FixedAtom(0.0), FixedAtom(50.0)])
        for level in "ARCMS":
            with self.subTest(level=level):
                self.assertEqual(ns.search_all(1.0, level), [])

    def test_search_all_without_parents(self):
        """search_all accepts atoms and residues that have no parent."""
        structure = PDBParser(QUIET=True).get_structure("X", PDB_DIR / "1A8O.pdb")
        atoms = list(structure.get_atoms())
        expected = len(NeighborSearch(atoms).search_all(4.0, "R"))
        for residue in list(structure.get_residues()):
            residue.detach_parent()
        ns = NeighborSearch(atoms)
        self.assertEqual(len(ns.search_all(4.0, "R")), expected)
        for level in "CMS":
            with self.subTest(level=level):
                self.assertEqual(ns.search_all(4.0, level), [])
        for atom in atoms:
            atom.detach_parent()
        for level in "RCMS":
            with self.subTest(level=level, parent="none"):
                self.assertEqual(ns.search_all(4.0, level), [])

    def test_search_all_point_mutation(self):
        """search_all counts the residues of a point mutation as one."""
        structure = MMCIFParser(QUIET=True).get_structure("X", PDB_DIR / "3JQH.cif")
        residues = structure[0]["A"].get_unpacked_list()
        self.assertEqual([r.resname for r in residues if r.id[1] == 1], ["PRO", "SER"])
        atoms = [atom for r in residues for atom in r.get_unpacked_list()]
        ids = [
            (first.id, second.id)
            for first, second in NeighborSearch(atoms).search_all(5.0, "R")
        ]
        self.assertIn(1, {residue_id[1] for pair in ids for residue_id in pair})
        self.assertEqual([pair for pair in ids if pair[0] == pair[1]], [])
        self.assertEqual(len(ids), len(set(ids)))

    def check_search_all_two_structures(self, first_id, second_id):
        parser = PDBParser(QUIET=True)
        one = parser.get_structure(first_id, PDB_DIR / "1A8O.pdb")
        two = parser.get_structure(second_id, PDB_DIR / "1A8O.pdb")
        within = len(NeighborSearch(list(one.get_atoms())).search_all(4.0, "R"))
        for atom in two.get_atoms():
            atom.coord = atom.coord + 1
        ns = NeighborSearch(list(one.get_atoms()) + list(two.get_atoms()))
        pairs = ns.search_all(4.0, "R")
        self.assertEqual(len(pairs), 2069)
        self.assertEqual(len(pairs), len({(id(p1), id(p2)) for p1, p2 in pairs}))
        owner = {id(r): s for s in (one, two) for r in s.get_residues()}
        counts = {(a, b): 0 for a in (0, 1) for b in (0, 1)}
        for p1, p2 in pairs:
            counts[owner[id(p1)] is two, owner[id(p2)] is two] += 1
        self.assertEqual(counts[0, 0], within)
        self.assertEqual(counts[1, 1], within)
        # Every residue is within 4 A of its own shifted copy
        copies = [(p1, p2) for p1, p2 in pairs if p1 == p2]
        self.assertEqual(len(copies), len(list(one.get_residues())))
        for p1, p2 in copies:
            self.assertIs(owner[id(p1)], one)
            self.assertIs(owner[id(p2)], two)
        for level, expected in (
            ("C", (one[0]["A"], two[0]["A"])),
            ("M", (one[0], two[0])),
            ("S", (one, two)),
        ):
            with self.subTest(level=level):
                ((p1, p2),) = ns.search_all(4.0, level)
                self.assertIs(p1, expected[0])
                self.assertIs(p2, expected[1])

    def test_search_all_structures_with_same_id(self):
        """search_all tells apart separate structures with the same id."""
        self.check_search_all_two_structures("X", "X")

    def test_search_all_structures_with_different_ids(self):
        """search_all keeps pairs with equal ids from different structures."""
        self.check_search_all_two_structures("X", "Y")

    def test_search_all_structures_with_unorderable_ids(self):
        """search_all orders structures by appearance if their ids cannot be."""
        self.check_search_all_two_structures(None, "second")
        self.check_search_all_two_structures("first", None)


class KDTreeTest(unittest.TestCase):
    nr_points = 5000  # number of points used in test
    bucket_size = 5  # number of points per tree node
    radius = 0.05  # radius of search (typically 0.05 or so)

    def test_KDTree_exceptions(self):
        bucket_size = self.bucket_size
        nr_points = self.nr_points
        radius = self.radius
        coords = random((nr_points, 3)) * 100000000000000
        with self.assertRaises(Exception) as context:
            kdt = kdtrees.KDTree(coords, bucket_size)
        self.assertIn(
            "coordinate values should lie between -1e6 and 1e6", str(context.exception)
        )
        with self.assertRaises(Exception) as context:
            kdt = kdtrees.KDTree(random((nr_points, 3 - 2)), bucket_size)
        self.assertIn("expected a Nx3 numpy array", str(context.exception))

    def test_KDTree_keyword_arguments(self):
        """Keyword arguments are parsed like positional ones (issue #415)."""
        coords = random((10, 3)) * 10
        for bad in (0, -5):
            with self.subTest(bucket_size=bad):
                with self.assertRaisesRegex(ValueError, "bucket size should be"):
                    kdtrees.KDTree(coords, bucket_size=bad)
        with self.assertRaises(TypeError):
            kdtrees.KDTree(coords, bucket_size="x")
        with self.assertRaises(TypeError):
            kdtrees.KDTree(coords, nonsense=1)
        kdt = kdtrees.KDTree(coordinates=coords, bucket_size=2)
        self.assertEqual(len(kdt.search(coords[0], 1e-6)), 1)

    @unittest.skipIf(
        platform.python_implementation() == "PyPy",
        "PyPy gives C extension methods no __text_signature__",
    )
    def test_KDTree_method_signatures(self):
        """The search methods report their positional-only signatures."""
        kdt = kdtrees.KDTree(random((10, 3)) * 10)
        for method, expected in (
            (kdt.search, "(center, radius, /)"),
            (kdt.neighbor_search, "(radius, /)"),
            (kdt.neighbor_simple_search, "(radius, /)"),
        ):
            with self.subTest(method=method.__name__):
                self.assertEqual(str(inspect.signature(method)), expected)

    def test_KDTree_point_search(self):
        """Test searching all points within a certain radius of center.

        Using the kdtrees C module, search all point pairs that are
        within radius, and compare the results to a manual search.
        """
        bucket_size = self.bucket_size
        nr_points = self.nr_points
        for radius in (self.radius, 100 * self.radius):
            for i in range(10):
                # kd tree search
                coords = random((nr_points, 3))
                center = random(3)
                kdt = kdtrees.KDTree(coords, bucket_size)
                points1 = kdt.search(center, radius)
                points1.sort(key=lambda point: point.index)  # noqa: E731
                # manual search
                points2 = []
                for i in range(nr_points):
                    p = coords[i]
                    v = p - center
                    r = sqrt(dot(v, v))
                    if r <= radius:
                        point2 = kdtrees.Point(i, r)
                        points2.append(point2)
                # compare results
                self.assertEqual(len(points1), len(points2))
                for point1, point2 in zip(points1, points2):
                    self.assertEqual(point1.index, point2.index)
                    self.assertAlmostEqual(point1.radius, point2.radius)

    def test_KDTree_repr(self):
        """Test repr() of Point and Neighbor objects, including search results."""
        self.assertEqual(repr(kdtrees.Point(3, 1.5)), "3: 1.5")
        self.assertEqual(repr(kdtrees.Neighbor(1, 2, 0.25)), "(1, 2): 0.25")
        kdt = kdtrees.KDTree(array([[0.0, 0, 0], [1.0, 0, 0]]), self.bucket_size)
        points = sorted(kdt.search(array([0.0, 0, 0]), 2.0), key=lambda p: p.index)
        self.assertEqual([repr(p) for p in points], ["0: 0.0", "1: 1.0"])
        neighbors = kdt.neighbor_search(2.0)
        self.assertEqual([repr(n) for n in neighbors], ["(0, 1): 1.0"])

    def test_KDTree_large_index(self):
        """Point and Neighbor accept any Py_ssize_t index, not just a C int."""
        big = sys.maxsize
        point = kdtrees.Point(big, 1.0)
        self.assertEqual(point.index, big)
        self.assertEqual(repr(point), f"{big}: 1.0")
        neighbor = kdtrees.Neighbor(big - 1, big, 1.0)
        self.assertEqual((neighbor.index1, neighbor.index2), (big - 1, big))
        self.assertEqual(repr(neighbor), f"({big - 1}, {big}): 1.0")

    def test_KDTree_neighbor_search_simple(self):
        """Test all fixed radius neighbor search.

        Test all fixed radius neighbor search using the KD tree C
        module, and compare the results to those of a simple but
        slow algorithm.
        """
        bucket_size = self.bucket_size
        nr_points = self.nr_points
        radius = self.radius
        for i in range(10):
            # KD tree search
            coords = random((nr_points, 3))
            kdt = kdtrees.KDTree(coords, bucket_size)
            neighbors1 = kdt.neighbor_search(radius)
            # same search, using a simple but slow algorithm
            neighbors2 = kdt.neighbor_simple_search(radius)
            # compare results
            self.assertEqual(len(neighbors1), len(neighbors2))
            key = lambda neighbor: (neighbor.index1, neighbor.index2)  # noqa: E731
            neighbors1.sort(key=key)
            neighbors2.sort(key=key)
            for neighbor1, neighbor2 in zip(neighbors1, neighbors2):
                self.assertEqual(neighbor1.index1, neighbor2.index1)
                self.assertEqual(neighbor1.index2, neighbor2.index2)
                self.assertAlmostEqual(neighbor1.radius, neighbor2.radius)

    def test_KDTree_neighbor_search_manual(self):
        """Test all fixed radius neighbor search.

        Test all fixed radius neighbor search using the KD tree C
        module, and compare the results to those of a manual search.
        """
        bucket_size = self.bucket_size
        nr_points = self.nr_points // 10  # fewer points to speed up the test
        for radius in (self.radius, 3 * self.radius):
            for i in range(5):
                # KD tree search
                coords = random((nr_points, 3))
                kdt = kdtrees.KDTree(coords, bucket_size)
                neighbors1 = kdt.neighbor_search(radius)
                # manual search
                neighbors2 = []
                indices = argsort(coords[:, 0])
                for j1 in range(nr_points):
                    index1 = indices[j1]
                    p1 = coords[index1]
                    for j2 in range(j1 + 1, nr_points):
                        index2 = indices[j2]
                        p2 = coords[index2]
                        if p2[0] - p1[0] > radius:
                            break
                        v = p1 - p2
                        r = sqrt(dot(v, v))
                        if r <= radius:
                            if index1 < index2:
                                i1, i2 = index1, index2
                            else:
                                i1, i2 = index2, index1
                            neighbor = kdtrees.Neighbor(i1, i2, r)
                            neighbors2.append(neighbor)
                self.assertEqual(len(neighbors1), len(neighbors2))
                key = lambda neighbor: (neighbor.index1, neighbor.index2)  # noqa: E731
                neighbors1.sort(key=key)
                neighbors2.sort(key=key)
                for neighbor1, neighbor2 in zip(neighbors1, neighbors2):
                    self.assertEqual(neighbor1.index1, neighbor2.index1)
                    self.assertEqual(neighbor1.index2, neighbor2.index2)
                    self.assertAlmostEqual(neighbor1.radius, neighbor2.radius)


class KDTreeThreadTest(unittest.TestCase):
    """Concurrent KDTree builds and searches give the same results as serial ones.

    The tree build sorts with per-dimension comparators (it used to go
    through a file-scope sort dimension) and the build/search kernels
    release the GIL, so builds and searches in different threads really
    do interleave; these tests check they do not interfere.
    """

    nr_points = 2000
    bucket_size = 5
    radius = 0.05
    iterations = 20

    @staticmethod
    def _point_set(points):
        return {(point.index, round(point.radius, 9)) for point in points}

    @staticmethod
    def _neighbor_set(neighbors):
        return {
            (neighbor.index1, neighbor.index2, round(neighbor.radius, 9))
            for neighbor in neighbors
        }

    def _run_in_threads(self, worker, n_threads):
        barrier = threading.Barrier(n_threads)
        errors = []

        def run(thread_index):
            try:
                barrier.wait()
                worker(thread_index)
            except Exception as exception:  # noqa: BLE001
                errors.append(exception)

        threads = [
            threading.Thread(target=run, args=(thread_index,))
            for thread_index in range(n_threads)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]

    def test_concurrent_build_and_search(self):
        """Two threads building and searching distinct trees agree with serial runs."""
        n_threads = 2
        datasets = [random((self.nr_points, 3)) for i in range(n_threads)]
        centers = [random(3) for i in range(n_threads)]

        # Serial reference results.
        expected = []
        for coords, center in zip(datasets, centers):
            kdt = kdtrees.KDTree(coords, self.bucket_size)
            expected.append(
                (
                    self._point_set(kdt.search(center, 10 * self.radius)),
                    self._neighbor_set(kdt.neighbor_search(self.radius)),
                )
            )

        def worker(thread_index):
            coords = datasets[thread_index]
            center = centers[thread_index]
            expected_points, expected_neighbors = expected[thread_index]
            for i in range(self.iterations):
                kdt = kdtrees.KDTree(coords, self.bucket_size)
                points = self._point_set(kdt.search(center, 10 * self.radius))
                neighbors = self._neighbor_set(kdt.neighbor_search(self.radius))
                self.assertEqual(points, expected_points)
                self.assertEqual(neighbors, expected_neighbors)

        self._run_in_threads(worker, n_threads)

    def test_concurrent_search_same_tree(self):
        """Two threads searching one shared tree agree with a serial run."""
        n_threads = 2
        coords = random((self.nr_points, 3))
        center = random(3)
        kdt = kdtrees.KDTree(coords, self.bucket_size)
        expected_points = self._point_set(kdt.search(center, 10 * self.radius))
        expected_neighbors = self._neighbor_set(kdt.neighbor_search(self.radius))

        def worker(thread_index):
            for i in range(self.iterations):
                points = self._point_set(kdt.search(center, 10 * self.radius))
                neighbors = self._neighbor_set(kdt.neighbor_search(self.radius))
                self.assertEqual(points, expected_points)
                self.assertEqual(neighbors, expected_neighbors)

        self._run_in_threads(worker, n_threads)

    def test_concurrent_mixed_search_same_tree(self):
        """Tree searches and the simple search interleave safely on one tree.

        neighbor_simple_search sorts a private copy of the point list; if
        it sorted the shared list in place, the tree searches running in
        the other thread would read a scrambled list and return wrong
        results (as would any later search on this tree).
        """
        coords = random((self.nr_points, 3))
        center = random(3)
        kdt = kdtrees.KDTree(coords, self.bucket_size)
        expected_points = self._point_set(kdt.search(center, 10 * self.radius))
        expected_neighbors = self._neighbor_set(kdt.neighbor_search(self.radius))

        def worker(thread_index):
            for i in range(self.iterations):
                if thread_index == 0:
                    points = self._point_set(kdt.search(center, 10 * self.radius))
                    neighbors = self._neighbor_set(kdt.neighbor_search(self.radius))
                else:
                    points = expected_points
                    neighbors = self._neighbor_set(
                        kdt.neighbor_simple_search(self.radius)
                    )
                self.assertEqual(points, expected_points)
                self.assertEqual(neighbors, expected_neighbors)

        self._run_in_threads(worker, 2)
        # The simple search must not have perturbed the tree.
        self.assertEqual(
            self._point_set(kdt.search(center, 10 * self.radius)), expected_points
        )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
