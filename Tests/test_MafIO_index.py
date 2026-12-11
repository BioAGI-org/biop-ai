# Copyright 2012 by Andrew Sczesnak.  All rights reserved.
# Revisions Copyright 2017 by Blaise Li.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Unit tests for Bio.AlignIO.MafIO.MafIndex()."""

try:
    import sqlite3
except ImportError:
    # skip most tests if sqlite is not available
    sqlite3 = None

import gc
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import support
from seq_tests_common import SeqRecordTestBaseClass

import Bio
from Bio import SeqIO
from Bio.AlignIO.MafIO import MafIndex
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

MAF_DIR = support.DATA / "MAF"


def _make_record(seq, rec_id, start, src_size, strand, size):
    return SeqRecord(
        Seq(seq),
        id=rec_id,
        name=rec_id,
        description="",
        annotations={
            "start": start,
            "srcSize": src_size,
            "strand": strand,
            "size": size,
        },
    )


class StaticMethodTest(unittest.TestCase):
    """Test static UCSC binning-related functions."""

    def test_binning(self):
        cases = [
            (25079603, 25079787, 776, {0, 1, 11, 96, 776}),
            (25128173, 25128248, 776, {0, 1, 11, 96, 776}),
            (50312474, 50312703, 968, {0, 1, 968, 14, 120}),
            (41905591, 41906101, 904, {0, 1, 904, 13, 112}),
            (16670899, 16673060, 712, {0, 1, 10, 712, 88}),
            (75495356, 75495494, 1160, {0, 1, 2, 1160, 144, 17}),
            (92259501, 92261053, 1288, {0, 1, 2, 1288, 160, 19}),
            (83834063, 83838132, 1224, {0, 1, 2, 1224, 18, 152}),
            (7309597, 7310411, 640, {0, 1, 640, 79, 9}),
            (6190410, 6190999, 632, {0, 1, 632, 78, 9}),
        ]
        for start, end, expected_bin, expected_region in cases:
            self.assertEqual(MafIndex._ucscbin(start, end), expected_bin)
            self.assertEqual(MafIndex._region2bin(start, end), expected_region)
            self.assertRaises(TypeError, MafIndex._ucscbin, str(start), str(end))
            self.assertRaises(TypeError, MafIndex._region2bin, str(start), str(end))


if sqlite3:

    class PreBuiltIndexTest(unittest.TestCase):
        """Test loading of prebuilt indices."""

        def test_old(self):
            idx = MafIndex(
                MAF_DIR / "ucsc_mm9_chr10.mafindex",
                MAF_DIR / "ucsc_mm9_chr10.maf",
                "mm9.chr10",
            )
            self.assertEqual(len(idx), 48)
            idx.close()

        def test_invalid_prebuilt_indices(self):
            cases = [
                (
                    "ucsc_mm9_chr10.mafindex",
                    "ucsc_mm9_chr10.maf",
                    "mm9.chr11",
                    ValueError,
                ),
                ("ucsc_mm9_chr10.mafindex", "humor.maf", "mm9.chr10", ValueError),
                (
                    "ucsc_mm9_chr11.mafindex",
                    "ucsc_mm9_chr11.maf",
                    "mm9.chr11",
                    FileNotFoundError,
                ),
                ("wrong_version.idx", "ucsc_mm9_chr10.maf", "mm9.chr10", ValueError),
                ("unfinished.idx", "ucsc_mm9_chr10.maf", "mm9.chr10", ValueError),
                ("corrupt.idx", "ucsc_mm9_chr10.maf", "mm9.chr10", ValueError),
                ("invalid.idx", "ucsc_mm9_chr10.maf", "mm9.chr10", ValueError),
            ]
            for idx_name, maf_name, target, exc in cases:
                with self.subTest(idx=idx_name, maf=maf_name, target=target):
                    self.assertRaises(
                        exc, MafIndex, MAF_DIR / idx_name, MAF_DIR / maf_name, target
                    )

    class NewIndexTest(unittest.TestCase):
        """Test creation of new indices."""

        def setUp(self):
            self.tmpdir = tempfile.mkdtemp()
            self.tmpfile = os.path.join(self.tmpdir, "database.sqlite3")

        def tearDown(self):
            if os.path.isdir(self.tmpdir):
                shutil.rmtree(self.tmpdir)

        def test_good_indices(self):
            for maf_name, expected_len in (
                ("ucsc_mm9_chr10.maf", 48),
                ("ucsc_mm9_chr10_big.maf", 983),
            ):
                with self.subTest(maf=maf_name):
                    db = os.path.join(self.tmpdir, maf_name + ".sqlite3")
                    idx = MafIndex(db, MAF_DIR / maf_name, "mm9.chr10")
                    self.assertEqual(len(idx), expected_len)
                    idx.close()

        def test_close_releases_maf_handle(self):
            """close() must close the MAF file, not just the SQLite index."""
            idx = MafIndex(self.tmpfile, MAF_DIR / "ucsc_mm9_chr10.maf", "mm9.chr10")
            idx.close()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                del idx
                gc.collect()
            leaks = [
                w
                for w in caught
                if issubclass(w.category, ResourceWarning)
                and "ucsc_mm9_chr10.maf" in str(w.message)
            ]
            self.assertEqual(leaks, [])

        def test_bad_maf_files(self):
            for maf_name in ("bundle_without_target.maf", "length_coords_mismatch.maf"):
                with self.subTest(maf=maf_name):
                    db = os.path.join(self.tmpdir, maf_name + ".sqlite3")
                    self.assertRaises(
                        ValueError, MafIndex, db, MAF_DIR / maf_name, "mm9.chr10"
                    )

    class TestGetRecord(SeqRecordTestBaseClass):
        """Make sure we can seek and fetch records properly."""

        def setUp(self):
            self.idx = MafIndex(
                MAF_DIR / "ucsc_mm9_chr10.mafindex",
                MAF_DIR / "ucsc_mm9_chr10.maf",
                "mm9.chr10",
            )
            self.assertEqual(len(self.idx), 48)

        def tearDown(self):
            self.idx.close()

        def test_records_begin_and_end(self):
            begin_recs = [
                _make_record(
                    "TCATAGGTATTTATTTTTAAATATGGTTTGCTTTATGGCTAGAACACACCGATTACTTAAAATAGGATTAACC--CCCATACACTTTA"
                    "AAAATGATTAAACAACATTTCTGCTGCTCGCTCACATTCTTCATAGAAGATGACATAATGTATTTTCCTTTTGGTT",
                    "mm9.chr10",
                    3009319,
                    129993255,
                    1,
                    162,
                ),
                _make_record(
                    "TCACAGATATTTACTATTAAATATGGTTTGTTATATGGTTACGGTTCATAGGTTACTTGGAATTGGATTAACCTTCTTATTCATTGCA"
                    "GAATTGGTTACACTGTGTTCTTGACCTTTGCTTGTTTTCTCCATGGAAACTGATGTCAAATACTTTCCCTTTGGTT",
                    "oryCun1.scaffold_133159",
                    11087,
                    13221,
                    1,
                    164,
                ),
            ]
            self.compare_records(begin_recs, self.idx._get_record(34))

            end_recs = [
                _make_record(
                    "TGTTTAGTACC----ATGCTTAGGAATGATAAACTCACTTAGTGtt",
                    "mm9.chr10",
                    3021494,
                    129993255,
                    1,
                    42,
                ),
                _make_record(
                    "TGTTGCATGTCCTTTATTCTTTGGCGTGATAGGCTCACCCAATCTT",
                    "ponAbe2.chr6",
                    16173516,
                    174210431,
                    -1,
                    46,
                ),
                _make_record(
                    "TGTTGCATATCCTTTATTCTTTGGCGTGATAGGCTCACCCAATCTT",
                    "panTro2.chr6",
                    16393864,
                    173908612,
                    -1,
                    46,
                ),
                _make_record(
                    "TGTTGCATGTCGTTTATTCTTTGGCGTGATAGGCTCACCCAATCTT",
                    "hg18.chr6",
                    15875298,
                    170899992,
                    -1,
                    46,
                ),
                _make_record(
                    "TGTTAAGTCTCACTTGCTGTTCAAAGTGATAGCTTCACTCCATCAT",
                    "canFam2.chr1",
                    78072287,
                    125616256,
                    -1,
                    46,
                ),
                _make_record(
                    "TGTTTAAAATG----ATTGCTAGAACTTCTA--CTCACTGGA----",
                    "ornAna1.chr2",
                    14757144,
                    54797317,
                    -1,
                    36,
                ),
            ]
            self.compare_records(end_recs, self.idx._get_record(99228))

    class TestSearchGoodMAF(unittest.TestCase):
        """Test index searching on a properly-formatted MAF."""

        def setUp(self):
            self.idx = MafIndex(
                MAF_DIR / "ucsc_mm9_chr10.mafindex",
                MAF_DIR / "ucsc_mm9_chr10.maf",
                "mm9.chr10",
            )
            self.assertEqual(len(self.idx), 48)

        def tearDown(self):
            self.idx.close()

        def test_invalid_search_args(self):
            cases = [
                ((500, 1000), ("string", 1500), TypeError),
                ((500, 1000), (750, 1500.25), TypeError),
                ((0, 1000, 2000), (500, 1500), ValueError),
                ((0, 1000, 2000), (250, 500, 2500), ValueError),
            ]
            for starts, ends, exc in cases:
                with self.subTest(starts=starts, ends=ends):
                    self.assertRaises(exc, next, self.idx.search(starts, ends))

        def test_int_subclass_str_not_in_sql(self):
            """An int subclass's __str__ must not become part of the query."""

            class Odd(int):
                def __str__(self):
                    return "0 AND 0) OR (1"

            self.assertEqual(list(self.idx.search([1], [2])), [])
            self.assertEqual(list(self.idx.search([Odd(1)], [2])), [])

            def starts_of(starts, ends):
                return [
                    [r.annotations["start"] for r in a]
                    for a in self.idx.search(starts, ends)
                ]

            expected = starts_of([3014689], [3014690])
            self.assertEqual(len(expected), 1)
            self.assertEqual(starts_of([Odd(3014689)], [3014690]), expected)
            self.assertEqual(starts_of([Odd(3014689)], [Odd(3014690)]), expected)

        def test_coordinates_beyond_sqlite_integer_range(self):
            """Coordinates past 2**63 - 1 find no blocks instead of raising."""
            self.assertEqual(list(self.idx.search([2**63], [2**63 + 1])), [])
            self.assertEqual(list(self.idx.search([2**63 - 1], [2**63 + 1])), [])

        def test_wide_coordinates_beyond_sqlite_integer_range(self):
            """Wide queries, also those past 2**63 - 1, do not list their bins."""
            if sys.platform == "win32":
                self.skipTest("the bundled index assumes Unix newlines")
            region2bin = MafIndex._region2bin
            listed = []

            def counting_region2bin(start, end):
                listed.append(end - start)
                if end - start > 2**30:
                    raise AssertionError(f"listed the bins of {end - start} bases")
                return region2bin(start, end)

            def starts_of(starts, ends):
                return [
                    [r.annotations["start"] for r in a]
                    for a in self.idx.search(starts, ends)
                ]

            with mock.patch.object(
                MafIndex, "_region2bin", staticmethod(counting_region2bin)
            ):
                every = starts_of([0], [10**8])
                self.assertEqual(len(every), 48)
                for start, end, expected in (
                    (2**63, 2**63 + 2**60, []),
                    (-(2**63) - 2**60, -(2**63), []),
                    (0, 2**63 + 2**60, every),
                    (-(2**63) - 2**60, 10**8, every),
                    (-(2**63) - 2**60, 2**63 + 2**60, every),
                    (0, 2**63, every),
                    (-(2**63), 10**8, every),
                    (0, sys.maxsize, every),
                ):
                    with self.subTest(start=start, end=end):
                        self.assertEqual(starts_of([start], [end]), expected)
            self.assertEqual(listed, [10**8])

        def test_correct_retrievals(self):
            # fmt: off
            cases = [
                (
                    (3014742, 3018161), (3015028, 3018644), 8, {1, 3, 4, 5, 9, 10},
                    {
                        3014742, 6283, 184202, 1257, 3014778, 3014795, 184257, 6365,
                        15871286, 16389854, 16169492, 171521, 7816, 1309, 3014842,
                        1371, 7842, 171548, 16169512, 16389874, 15871306, 6404,
                        184317, 14750994, 3018161, 16390178, 15871611, 16169818,
                        3018230, 15871676, 16390243, 3018359, 16390338, 15871771,
                        184712, 16169976, 3018482,
                    },
                ),
                (
                    (3009319, 3021421), (3012566, 3021536), 6, {2, 4, 5, 14, 7, 6},
                    {
                        3009319, 11087, 3012076, 16160203, 16379004, 15860456,
                        3012441, 15860899, 16379447, 16160646, 180525, 3021421,
                        9910, 996, 16173434, 16393782, 15875216, 11047, 175213,
                        3552, 677, 78072203, 3590, 95587, 14757054, 3021465, 9957,
                        16173483, 16393831, 15875265, 78072243, 14757099, 3021494,
                        16173516, 16393864, 15875298, 78072287, 14757144,
                    },
                ),
                (
                    (3012076, 3012376), (3012176, 3012476), 2, {4, 5},
                    {
                        3012076, 16160203, 16379004, 15860456,
                        3012441, 15860899, 16379447, 16160646, 180525,
                    },
                ),
            ]
            # fmt: on
            for starts, ends, count, lengths, expected_starts in cases:
                with self.subTest(starts=starts, ends=ends):
                    results = list(self.idx.search(starts, ends))
                    self.assertEqual(len(results), count)
                    self.assertEqual({len(x) for x in results}, lengths)
                    self.assertEqual(
                        {x.annotations["start"] for y in results for x in y},
                        expected_starts,
                    )

        def test_correct_block_boundary_and_splicing(self):
            """Issues 504 and 1086: block boundaries and spliced lengths/sequences."""
            for start, end, expected in (
                (3014687, 3014689, 1),
                (3014688, 3014689, 1),
                (3014689, 3014690, 1),
                (3014689, 3014691, 1),
                (3014688, 3014690, 2),
                (3014687, 3014690, 2),
                (3014687, 3014691, 2),
            ):
                self.assertEqual(len(list(self.idx.search([start], [end]))), expected)

            ali1 = self.idx.get_spliced([3014689], [3014689 + 53])
            seq_dict1 = {r.id: str(r.seq).replace("-", "") for r in ali1}
            self.assertEqual(
                seq_dict1,
                {
                    "mm9.chr10": "GGGAGCATAAAACTCTAAATCTGCTAAATGTCTTGTCCCTTTGGAAAGAGTTG",
                    "hg18.chr6": "GGGATCATAAACCATTTAATCTGTGAAATATCTAATCTTTTGGGAAATAGTGG",
                    "panTro2.chr6": "GGGATCATAAACCATTTAATCTGTGAAATATCTAATCTTTTGGGAAATAGTGG",
                    "calJac1.Contig6394": "GGGATCATAAGCCATTTAATCTGTGAAATGTGAAATCTTTTGGGAAACAGTGG",
                    "otoGar1.scaffold_334.1-359464": "GGAAGCATAAACTTTTAATCTATGAAATATCAAATCACTTGGGCAATAGCTG",
                    "loxAfr1.scaffold_75566": "GGGAGTATAAACCATTTAGTCTGCGAAATGCCAAATCTTCAGGGGAAAAAGCTG",
                },
            )

            ali2 = self.idx.get_spliced(
                [3014644, 3014689], [3014644 + 45, 3014689 + 53]
            )
            seq_dict2 = {r.id: str(r.seq).replace("-", "") for r in ali2}
            self.assertEqual(
                seq_dict2,
                {
                    "mm9.chr10": "CCTGTACCCTTTGGTGAGAATTTTTGTTTCAGTGTTAAAAGTTTGGGGAGCATAAAACTCTAAATCTGCTAAATGTCTTGTCCCTTTGGAAAGAGTTG",
                    "hg18.chr6": "CCTATACCTTTCTTTTATGAGAATTTTGTTTTAATCCTAAACTTTTGGGATCATAAACCATTTAATCTGTGAAATATCTAATCTTTTGGGAAATAGTGG",
                    "panTro2.chr6": "CCTATACCTTTCTTTTATGAGAATTTTGTTTTAATCCTAAACTTTTGGGATCATAAACCATTTAATCTGTGAAATATCTAATCTTTTGGGAAATAGTGG",
                    "calJac1.Contig6394": "CCTATACCTTTCTTTCATGAGAATTTTGTTTGAATCCTAAACTTTTGGGATCATAAGCCATTTAATCTGTGAAATGTGAAATCTTTTGGGAAACAGTGG",
                    "otoGar1.scaffold_334.1-359464": "GGAAGCATAAACTTTTAATCTATGAAATATCAAATCACTTGGGCAATAGCTG",
                    "loxAfr1.scaffold_75566": "TTTGGTTAGAATTATGCTTTAATTCAAAACTTCCGGGAGTATAAACCATTTAGTCTGCGAAATGCCAAATCTTCAGGGGAAAAAGCTG",
                },
            )

    class TestSearchBadMAF(unittest.TestCase):
        """Test index searching on an incorrectly-formatted MAF."""

        def setUp(self):
            self.idx = MafIndex(
                MAF_DIR / "ucsc_mm9_chr10_bad.mafindex",
                MAF_DIR / "ucsc_mm9_chr10_bad.maf",
                "mm9.chr10",
            )
            self.assertEqual(len(self.idx), 48)

        def tearDown(self):
            self.idx.close()

        def test_incorrect_bundle_coords(self):
            self.assertRaises(ValueError, next, self.idx.search((3013219,), (3013319,)))

    class TestSearchIndexAgreesWithWrongSize(unittest.TestCase):
        """Test an existing index that agrees with a wrong 's' line size."""

        def setUp(self):
            self.tmpdir = tempfile.mkdtemp()
            maf = os.path.join(self.tmpdir, "ucsc_mm9_chr10.maf")
            index = os.path.join(self.tmpdir, "ucsc_mm9_chr10.mafindex")
            shutil.copy(MAF_DIR / "ucsc_mm9_chr10.maf", maf)
            MafIndex(index, maf, "mm9.chr10").close()
            with open(maf, "rb") as handle:
                data = handle.read()
            old = b"mm9.chr10               3009319 162 +"
            new = b"mm9.chr10            3009319 100000 +"
            self.assertEqual(len(new), len(old))
            self.assertEqual(data.count(old), 1)
            with open(maf, "wb") as handle:
                handle.write(data.replace(old, new))
            con = sqlite3.connect(index)
            con.execute(
                "UPDATE offset_data SET bin = ?, end = ? WHERE start = 3009319;",
                (MafIndex._ucscbin(3009319, 3109319), 3109318),
            )
            con.commit()
            con.close()
            self.idx = MafIndex(index, maf, "mm9.chr10")

        def tearDown(self):
            self.idx.close()
            shutil.rmtree(self.tmpdir)

        def test_search_and_get_spliced(self):
            with self.assertRaisesRegex(ValueError, r"expected 100000, found 162"):
                next(self.idx.search((3009319,), (3009320,)))
            with self.assertRaisesRegex(ValueError, r"expected 100000, found 162"):
                self.idx.get_spliced((3009319,), (3009320,))

    class TestSpliceGoodMAF(unittest.TestCase):
        """Test in silico splicing on a correctly-formatted MAF."""

        def setUp(self):
            self.idx = MafIndex(
                MAF_DIR / "ucsc_mm9_chr10_big.mafindex",
                MAF_DIR / "ucsc_mm9_chr10_big.maf",
                "mm9.chr10",
            )
            self.assertEqual(len(self.idx), 983)

        def tearDown(self):
            self.idx.close()

        def test_invalid_strand(self):
            self.assertRaises(
                ValueError, self.idx.get_spliced, (0, 1000), (500, 1500), "."
            )

        def test_no_alignment(self):
            result = self.idx.get_spliced((0, 1000), (500, 1500), 1)
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].seq, "N" * 1000)

        def test_correct_retrieval_1(self):
            """Correct retrieval of Cnksr3 in mouse."""
            if sys.platform == "win32":
                return
            starts = (
                3134303,
                3185733,
                3192055,
                3193589,
                3203538,
                3206102,
                3208126,
                3211424,
                3211872,
                3217393,
                3219697,
                3220356,
                3225954,
            )
            ends = (
                3134909,
                3185897,
                3192258,
                3193677,
                3203580,
                3206222,
                3208186,
                3211493,
                3212019,
                3217518,
                3219906,
                3220446,
                3227479,
            )
            result = self.idx.get_spliced(starts, ends, 1)
            cnksr3 = SeqIO.read(MAF_DIR / "cnksr3.fa", "fasta").seq.upper()
            mm9_seq = "".join(
                str(x.seq) for x in result if x.id.startswith("mm9")
            ).replace("-", "")
            self.assertEqual(mm9_seq, cnksr3)

    class TestSpliceLongReferenceGap(unittest.TestCase):
        """Test in silico splicing across a long gap run in the reference."""

        def setUp(self):
            self.tmpdir = tempfile.mkdtemp()

        def tearDown(self):
            shutil.rmtree(self.tmpdir)

        def test_get_spliced_long_reference_gap(self):
            gap = 10_000_000
            maf = os.path.join(self.tmpdir, "gap.maf")
            with open(maf, "w") as handle:
                handle.write("##maf version=1\n\na score=0\n")
                handle.write(f"s ref.chr1 0 2 + 100 A{'-' * gap}C\n")
                handle.write(f"s sp1.chr1 0 {gap + 2} + {gap + 2} A{'G' * gap}C\n\n")
            code = (
                "import sys\n"
                "from Bio.AlignIO.MafIO import MafIndex\n"
                "maf = sys.argv[1]\n"
                'idx = MafIndex(maf + ".idx", maf, "ref.chr1")\n'
                "for record in idx.get_spliced([0], [2], strand=1):\n"
                '    print(record.id, len(record), record.seq.count("-"), record.seq.count("G"))\n'
                "idx.close()\n"
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(
                filter(
                    None,
                    [
                        os.path.dirname(os.path.dirname(Bio.__file__)),
                        env.get("PYTHONPATH"),
                    ],
                )
            )
            try:
                result = subprocess.run(
                    [sys.executable, "-c", code, maf],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=60,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                self.fail("get_spliced across a long reference gap took over 60 s")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                sorted(result.stdout.splitlines()),
                [f"ref.chr1 {gap + 2} {gap} 0", f"sp1.chr1 {gap + 2} 0 {gap}"],
                result.stderr,
            )

    class TestSpliceEmptyReferenceRow(unittest.TestCase):
        """Test in silico splicing past a block whose reference row is empty."""

        def setUp(self):
            self.tmpdir = tempfile.mkdtemp()
            maf = os.path.join(self.tmpdir, "empty.maf")
            with open(maf, "w") as handle:
                handle.write(
                    "##maf version=1\n\n"
                    "a score=1\n"
                    "s ref.chr1 0 4 + 100 ACGT\n"
                    "s oth.chr1 0 4 + 100 ACGT\n\n"
                    "a score=2\n"
                    "s ref.chr1 5 0 + 100 ---\n"
                    "s oth.chr1 10 3 + 100 GGG\n\n"
                )
            self.idx = MafIndex(maf + ".idx", maf, "ref.chr1")

        def tearDown(self):
            self.idx.close()
            shutil.rmtree(self.tmpdir)

        def test_get_spliced(self):
            result = self.idx.get_spliced([0], [10])
            self.assertEqual(
                {record.id: str(record.seq) for record in result},
                {"ref.chr1": "ACGTNNNNNN", "oth.chr1": "ACGT------"},
            )

    class TestSpliceBadMAF(unittest.TestCase):
        """Test in silico splicing on an incorrectly-formatted MAF."""

        def setUp(self):
            self.idx = MafIndex(
                MAF_DIR / "ucsc_mm9_chr10_bad.mafindex",
                MAF_DIR / "ucsc_mm9_chr10_bad.maf",
                "mm9.chr10",
            )
            self.assertEqual(len(self.idx), 48)

        def tearDown(self):
            self.idx.close()

        def test_inconsistent_strand(self):
            self.assertRaises(
                ValueError, self.idx.get_spliced, (0, 3021421), (1000, 3022000), 1
            )

        def test_bundle_without_target(self):
            self.assertRaises(
                ValueError, self.idx.get_spliced, (3009319,), (3009900,), 1
            )


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
