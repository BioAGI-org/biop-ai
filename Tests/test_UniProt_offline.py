# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Offline tests for Bio.UniProt search results.

The REST responses are faked, so these tests run without the network. The
tests that query UniProt itself live in ``test_UniProt.py``.
"""

import io
import json
import unittest
from itertools import product
from unittest import mock

from Bio import UniProt


class FakeResponse(io.BytesIO):
    """A UniProt search response holding one batch and no next link."""

    def __init__(self, results, total):
        """Hold the JSON for results, and a header giving the total."""
        super().__init__(json.dumps({"results": results}).encode())
        self.headers = {"x-total-results": str(total)}


def fake_search(results, total):
    """Return search results built from one faked response."""
    response = FakeResponse(results, total)
    with mock.patch.object(UniProt, "urlopen", return_value=response):
        return UniProt._UniProtSearchResults("https://rest.uniprot.org/fake")


class SearchResultsTests(unittest.TestCase):
    def test_fewer_results_than_reported(self):
        """Running out of batches early raises ValueError, not assert."""
        results = fake_search([{"id": 1}, {"id": 2}], total=3)
        iterator = iter(results)
        self.assertEqual(next(iterator), {"id": 1})
        self.assertEqual(next(iterator), {"id": 2})
        with self.assertRaisesRegex(ValueError, "reported 3 results, but gave no"):
            next(iterator)

    def test_slices(self):
        """Valid slices work like list slices."""
        batch = [{"id": 1}, {"id": 2}, {"id": 3}]
        results = fake_search(batch, total=3)
        for index in (
            slice(None),
            slice(None, None, -1),
            slice(1, None, -1),
            slice(5, 9),
            slice(-10, 10),
        ):
            with self.subTest(index=index):
                self.assertEqual(results[index], batch[index])
        empty = fake_search([], total=0)
        self.assertEqual(empty[:], [])
        self.assertEqual(empty[::-1], [])

    def test_reverse_slice_to_index_zero_fetches(self):
        """A reverse slice ending at index 0 fetches it if not cached yet."""
        for index in (slice(None, None, -1), slice(0, None, -1)):
            with self.subTest(index=index):
                first = FakeResponse([], total=1)
                first.headers["Link"] = '<https://rest.uniprot.org/next>; rel="next"'
                second = FakeResponse([{"id": 1}], total=1)
                with mock.patch.object(UniProt, "urlopen", side_effect=[first, second]):
                    results = UniProt._UniProtSearchResults(
                        "https://rest.uniprot.org/fake"
                    )
                    self.assertEqual(results[index], [{"id": 1}])

    def test_empty_forward_slice_fetches_nothing(self):
        """An empty forward slice does not download further batches."""
        for index in (slice(1, 1), slice(3, 3), slice(10, 20)):
            with self.subTest(index=index):
                pages = [FakeResponse([{"id": i}], total=3) for i in range(3)]
                for page in pages[:-1]:
                    page.headers["Link"] = '<https://rest.uniprot.org/next>; rel="next"'
                with mock.patch.object(
                    UniProt, "urlopen", side_effect=pages
                ) as urlopen:
                    results = UniProt._UniProtSearchResults(
                        "https://rest.uniprot.org/fake"
                    )
                    self.assertEqual(results[index], [])
                    self.assertEqual(urlopen.call_count, 1)


def mock_pages(records, batch_size):
    """Return a patch for a paginated UniProt search response."""
    pages = [
        records[start : start + batch_size]
        for start in range(0, len(records), batch_size)
    ] or [[]]
    responses = []
    for page_number, page in enumerate(pages, start=1):
        response = io.BytesIO(json.dumps({"results": page}).encode())
        response.headers = {"x-total-results": str(len(records))}
        if page_number < len(pages):
            response.headers["Link"] = (
                f"<https://rest.uniprot.org/uniprotkb/search?cursor={page_number}>; "
                'rel="next"'
            )
        responses.append(response)
    return mock.patch.object(UniProt, "urlopen", side_effect=responses)


class SearchResultsPagesTests(unittest.TestCase):
    def test_slices_match_list(self):
        bounds = (None, -10, -3, -1, 0, 1, 3, 7, 10)
        steps = (None, -3, -1, 1, 2)
        for size in (0, 1, 7):
            records = [{"primaryAccession": str(i)} for i in range(size)]
            for start, stop, step in product(bounds, bounds, steps):
                index = slice(start, stop, step)
                with self.subTest(size=size, index=index), mock_pages(records, 2):
                    results = UniProt.search("test", batch_size=2)
                    self.assertEqual(results[index], records[index])

    def test_integer_indices_match_list(self):
        for size in (0, 1, 7):
            records = [{"primaryAccession": str(i)} for i in range(size)]
            for index in range(-size - 1, size + 1):
                with self.subTest(size=size, index=index), mock_pages(records, 2):
                    results = UniProt.search("test", batch_size=2)
                    if -size <= index < size:
                        self.assertEqual(results[index], records[index])
                    else:
                        with self.assertRaises(IndexError):
                            results[index]

    def test_index_protocol(self):
        class Index:
            def __index__(self):
                return -4

        records = [{"primaryAccession": str(i)} for i in range(7)]
        with mock_pages(records, 2):
            results = UniProt.search("test", batch_size=2)
            self.assertEqual(results[Index()], records[-4])
            with self.assertRaises(TypeError):
                results[1.0]

    def test_invalid_slice_step(self):
        with mock_pages([], 2):
            results = UniProt.search("test", batch_size=2)
            with self.assertRaises(ValueError):
                results[::0]

    def test_slicing_fetches_only_required_pages(self):
        records = [{"primaryAccession": str(i)} for i in range(7)]
        with mock_pages(records, 2) as request:
            results = UniProt.search("test", batch_size=2)
            self.assertEqual(results[4:4], [])
            self.assertEqual(results[0:7:7], records[:1])
            self.assertEqual(results[0::-1], records[:1])
            self.assertEqual(request.call_count, 1)
            self.assertEqual(results[-4], records[-4])
            self.assertEqual(request.call_count, 2)
            self.assertEqual(results[5:2:-2], records[5:2:-2])
            self.assertEqual(request.call_count, 3)

    def test_indexing_preserves_iteration_position(self):
        records = [{"primaryAccession": str(i)} for i in range(7)]
        with mock_pages(records, 2):
            results = UniProt.search("test", batch_size=2)
            self.assertEqual(next(results), records[0])
            self.assertEqual(results[-4], records[-4])
            self.assertEqual(results[::-1], records[::-1])
            self.assertEqual(list(results), records[1:])


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
