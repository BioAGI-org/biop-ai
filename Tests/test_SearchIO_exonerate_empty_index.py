# Copyright 2026 by the biop-ai contributors.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for indexing empty Exonerate files."""

import os
import tempfile
import unittest

from Bio import SearchIO

HEADER_ONLY = (
    "Command line: [exonerate -m est2genome query.fa target.fa]\n"
    "Hostname: [host]\n"
    "\n"
    "-- completed exonerate analysis\n"
)


class ExonerateEmptyIndexTests(unittest.TestCase):
    """Indexing an empty or header-only Exonerate file yields no queries."""

    def check_empty(self, content):
        for fmt in ("exonerate-text", "exonerate-vulgar", "exonerate-cigar"):
            with (
                self.subTest(fmt=fmt, content=content),
                tempfile.TemporaryDirectory() as tmp,
            ):
                path = os.path.join(tmp, "empty.exn")
                with open(path, "w") as handle:
                    handle.write(content)
                self.assertEqual(list(SearchIO.parse(path, fmt)), [])
                indexed = SearchIO.index(path, fmt)
                try:
                    self.assertEqual(len(indexed), 0)
                finally:
                    indexed.close()

    def test_empty_file(self):
        """Indexing a zero-byte Exonerate file yields no queries."""
        self.check_empty("")

    def test_header_only_file(self):
        """Indexing a header-only Exonerate file yields no queries."""
        self.check_empty(HEADER_ONLY)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
