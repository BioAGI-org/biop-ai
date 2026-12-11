# Copyright 2012 by Wibowo Arindrarto.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for SearchIO objects (QueryResult, Hit, HSP, HSPFragment)."""

import pickle
import unittest
from copy import deepcopy
from io import BytesIO

from search_tests_common import SearchTestBaseClass

from Bio import BiopythonDeprecationWarning
from Bio.Align import MultipleSeqAlignment
from Bio.SearchIO._model import Hit
from Bio.SearchIO._model import HSP
from Bio.SearchIO._model import HSPFragment
from Bio.SearchIO._model import QueryResult
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

frag111 = HSPFragment("hit1", "query1", hit="ATGCGCAT", query="ATGCGCAT")
frag112 = HSPFragment("hit1", "query1", hit="ATG", query="GAT")
frag113 = HSPFragment("hit1", "query1", hit="ATTCG", query="AT-CG")
frag113b = HSPFragment("hit1", "query1", hit="ATTCG", query="AT-CG")
frag114 = HSPFragment("hit1", "query1", hit="AT", query="AT")
frag114b = HSPFragment("hit1", "query1", hit="ATCG", query="ATGG")
frag211 = HSPFragment("hit2", "query1", hit="GGGCCC", query="GGGCC-")
frag311 = HSPFragment("hit3", "query1", hit="GATG", query="GTTG")
frag312 = HSPFragment("hit3", "query1", hit="ATATAT", query="ATATAT")
frag411 = HSPFragment("hit4", "query1", hit="CC-ATG", query="CCCATG")
frag121 = HSPFragment("hit1", "query2", hit="GCGAG", query="GCGAC")

hsp111 = HSP([frag111])
hsp112 = HSP([frag112])
hsp113 = HSP([frag113, frag113b])
hsp114 = HSP([frag114, frag114b])
hsp211 = HSP([frag211])
hsp311 = HSP([frag311])
hsp312 = HSP([frag312])
hsp411 = HSP([frag411])
hsp121 = HSP([frag121])

hit11 = Hit([hsp111, hsp112, hsp113, hsp114])
hit21 = Hit([hsp211])
hit31 = Hit([hsp311, hsp312])
hit41 = Hit([hsp411])
hit12 = Hit([hsp121])


class QueryResultCases(SearchTestBaseClass):
    def setUp(self):
        self.qresult = QueryResult([hit11, hit21, hit31], "query1")
        self.qresult.seq_len = 1102
        self.qresult.target = "refseq_rna"

    def _roundtrip_pickle(self, obj):
        buf = BytesIO()
        pickle.dump(obj, buf)
        self.compare_search_obj(obj, pickle.loads(buf.getvalue()))

    def test_init_and_basic_access(self):
        """Test QueryResult init variants, repr, iter, len, bool, contains, and views."""
        self._roundtrip_pickle(self.qresult)
        self.assertEqual((None, None), (QueryResult().id, QueryResult().description))
        self.assertEqual(
            ("query1", None),
            (QueryResult(id="query1").id, QueryResult(id="query1").description),
        )
        qr = QueryResult([hit11, hit21, hit31])
        self.assertEqual(("query1", "<unknown description>"), (qr.id, qr.description))

        self.assertEqual("QueryResult(id='query1', 3 hits)", repr(self.qresult))
        self.assertEqual(3, len(self.qresult))
        self.assertTrue(self.qresult)
        self.assertFalse(QueryResult())
        self.assertEqual([hit11, hit21, hit31], list(self.qresult))
        self.assertEqual([hit11, hit21, hit31], list(self.qresult.hits))
        self.assertEqual(["hit1", "hit2", "hit3"], list(self.qresult.hit_keys))
        self.assertEqual(
            [("hit1", hit11), ("hit2", hit21), ("hit3", hit31)],
            list(self.qresult.items),
        )
        with self.assertWarns(BiopythonDeprecationWarning):
            self.assertEqual(
                [("hit1", hit11), ("hit2", hit21), ("hit3", hit31)],
                list(self.qresult.iteritems()),
            )
        self.assertEqual(
            [hsp111, hsp112, hsp113, hsp114, hsp211, hsp311, hsp312], self.qresult.hsps
        )
        self.assertEqual(
            [
                frag111,
                frag112,
                frag113,
                frag113b,
                frag114,
                frag114b,
                frag211,
                frag311,
                frag312,
            ],
            self.qresult.fragments,
        )
        self.assertIn("hit1", self.qresult)
        self.assertIn(hit21, self.qresult)
        self.assertNotIn("hit5", self.qresult)
        self.assertNotIn(hit41, self.qresult)

    def test_getitem_setitem_delitem_and_alt_ids(self):
        """Test QueryResult indexing, slicing, assignment, deletion, and alt hit IDs."""
        # getitem by key, int, slice
        self.assertEqual((hit21, hit11), (self.qresult["hit2"], self.qresult["hit1"]))
        self.assertEqual((hit21, hit31), (self.qresult[1], self.qresult[-1]))
        sliced = self.qresult[1:]
        self.assertEqual(
            ([hit21, hit31], 1102, "refseq_rna"),
            (list(sliced.hits), sliced.seq_len, sliced.target),
        )

        # setitem valid & invalid
        self.qresult["hit4"] = hit41
        self.assertEqual([hit11, hit21, hit31, hit41], list(self.qresult.hits))
        self.qresult["hit4"] = hit11
        self.assertEqual([hit11, hit21, hit31, hit11], list(self.qresult.hits))
        self.assertRaises(TypeError, self.qresult.__setitem__, 0, hit41)
        self.assertRaises(
            TypeError, self.qresult.__setitem__, slice(0, 2), [hit41, hit31]
        )
        self.assertRaises(TypeError, self.qresult.__setitem__, "hit4", hsp111)
        self.assertRaises(TypeError, self.qresult.__setitem__, "hit5", "hit5")
        self.assertRaises(ValueError, self.qresult.__setitem__, "hit4", hit12)

        # delitem by key, int, slice, and order preservation
        qr = QueryResult([hit11, hit21, hit31], "query1")
        del qr["hit2"]
        self.assertEqual([hit11, hit31], list(qr.hits))
        del qr[-1]
        self.assertEqual([hit11], list(qr.hits))
        qr = QueryResult([hit11, hit21, hit31], "query1")
        del qr[:-1]
        self.assertEqual([hit31], list(qr.hits))

        # append from empty container initializes id/description and keeps them after pop
        empty = QueryResult()
        empty.append(hit11)
        self.assertEqual(
            ("query1", "<unknown description>"), (empty.id, empty.description)
        )
        empty.pop()
        self.assertEqual(
            ("query1", "<unknown description>"), (empty.id, empty.description)
        )

        # alt IDs: contains, getitem, setitem, overwrite, promote, slice, delitem, pop, index
        h1, h2, h3, h4 = (
            deepcopy(hit11),
            deepcopy(hit21),
            deepcopy(hit31),
            deepcopy(hit41),
        )
        h1._id_alt = ["alt1", "alt11"]
        h2._id_alt = ["alt2"]
        h3._id_alt = ["alt3"]
        h4._id_alt = ["alt4"]
        q = QueryResult()
        q["hit1"] = h1
        self.assertIn("alt1", q)
        self.assertEqual((h1, h1, h1), (q["hit1"], q["alt1"], q["alt11"]))
        q["hit1"] = h2
        self.assertEqual((h2, h2), (q["hit1"], q["alt2"]))
        self.assertRaises(KeyError, q.__getitem__, "alt1")

        # promote alt ID to primary
        q = QueryResult([h1, h4])
        self.assertIn("alt1", q._QueryResult__alt_hit_ids)
        q["alt1"] = h3
        self.assertEqual((h3, h4), (q["alt1"], q["alt4"]))
        self.assertIn("alt1", q._items)
        self.assertNotIn("alt1", q._QueryResult__alt_hit_ids)

        # slice, delitem, index, pop with alt IDs
        q = QueryResult([h3, h1])
        self.assertEqual(1, q.index("alt1"))
        q_slice = q[:1]
        self.assertEqual(h3, q_slice["alt3"])
        self.assertRaises(KeyError, q_slice.__getitem__, "alt1")
        del q["alt3"]
        self.assertRaises(KeyError, q.__getitem__, "alt3")
        self.assertEqual(h1, q.pop("alt1"))
        self.assertNotIn("hit1", q)

    def test_id_and_description_setters(self):
        """Test QueryResult.id and description setters propagate to Hits, HSPs, and SeqRecords."""
        qresult = deepcopy(self.qresult)
        qresult.description = "unicorn hox homolog"
        qresult.id = "new_id"
        self.assertEqual("new_id", qresult.id)
        for hit in qresult:
            self.assertEqual(
                ("new_id", "unicorn hox homolog"), (hit.query_id, hit.query_description)
            )
            for hsp in hit:
                self.assertEqual(
                    ("new_id", "unicorn hox homolog"),
                    (hsp.query_id, hsp.query_description),
                )
                for frag in hsp:
                    self.assertEqual(
                        ("new_id", "unicorn hox homolog"),
                        (frag.query_id, frag.query_description),
                    )
                    self.assertEqual(
                        ("new_id", "unicorn hox homolog"),
                        (frag.query.id, frag.query.description),
                    )

        # without SeqRecords
        h1 = Hit(
            [HSP([HSPFragment("hit1", "query")]), HSP([HSPFragment("hit1", "query")])]
        )
        h2 = Hit([HSP([HSPFragment("hit2", "query")])])
        qr_noseq = QueryResult([h1, h2])
        qr_noseq.description = "unicorn hox homolog"
        for hit in qr_noseq:
            for hsp in hit.hsps:
                self.assertIsNone(hsp.query)

    def test_absorb_and_append(self):
        """Test QueryResult.absorb and append (including custom key function and duplicate errors)."""
        qr = QueryResult([hit11, hit21, deepcopy(hit31)], "query1")
        qr.absorb(hit41)
        self.assertEqual(["hit1", "hit2", "hit3", "hit4"], list(qr.hit_keys))
        qr.absorb(Hit([HSP([HSPFragment("hit3", "query1")])]))
        self.assertEqual(3, len(qr["hit3"]))

        self.qresult.append(hit41)
        self.assertEqual(["hit1", "hit2", "hit3", "hit4"], list(self.qresult.hit_keys))
        self.assertRaises(ValueError, self.qresult.append, hit11)

        qr_custom = QueryResult([hit11, hit21, hit31], "query1")
        qr_custom._hit_key_function = lambda hit: hit.id + "_custom"
        qr_custom.append(hit41)
        self.assertEqual(
            ["hit1", "hit2", "hit3", "hit4_custom"], list(qr_custom.hit_keys)
        )

        h1, h2 = deepcopy(hit11), deepcopy(hit21)
        h1._id_alt, h2._id_alt = ["alt"], ["alt"]
        self.assertRaises(ValueError, QueryResult([h1]).append, h2)
        h2._id_alt = ["hit1"]
        self.assertRaises(ValueError, QueryResult([h1]).append, h2)

    def test_filter_and_map(self):
        """Test QueryResult hit_filter, hit_map, hsp_filter, and hsp_map."""
        # hit_filter
        filtered = self.qresult.hit_filter(lambda hit: len(hit) >= 2)
        self.assertEqual(
            ([hit11, hit31], 1102, "refseq_rna"),
            (list(filtered.hits), filtered.seq_len, filtered.target),
        )
        copied = self.qresult.hit_filter()
        self.compare_search_obj(copied, self.qresult)
        self.assertNotEqual(id(copied), id(self.qresult))
        empty = self.qresult.hit_filter(lambda hit: len(hit) > 50)
        self.assertEqual(
            (0, 1102, "refseq_rna"), (len(empty), empty.seq_len, empty.target)
        )

        # hit_map
        qr = deepcopy(self.qresult)

        def upper_hit(hit):
            hit.id = hit.id.upper()
            return hit

        mapped = qr.hit_map(upper_hit)
        self.assertEqual(["HIT1", "HIT2", "HIT3"], [h.id for h in mapped])
        self.assertEqual((1102, "refseq_rna"), (mapped.seq_len, mapped.target))
        copied = self.qresult.hit_map()
        self.compare_search_obj(copied, self.qresult)
        self.assertNotEqual(id(copied), id(self.qresult))

        # hsp_filter
        hfiltered = self.qresult.hsp_filter(
            lambda hsp: "-" not in hsp.fragments[0].query
        )
        self.assertEqual(["hit1", "hit3"], list(hfiltered.hit_keys))
        self.assertEqual([hsp111, hsp112, hsp114], hfiltered["hit1"].hsps)
        self.assertEqual([hsp311, hsp312], hfiltered["hit3"].hsps)
        copied = self.qresult.hsp_filter()
        self.compare_search_obj(copied, self.qresult)
        self.assertEqual(0, len(self.qresult.hsp_filter(lambda hsp: len(hsp) > 50)))

        # hsp_map
        qr = deepcopy(self.qresult)
        for hsp in qr.hsps:
            hsp.mock = 13
        hmapped = qr.hsp_map(lambda hsp: HSP([x[1:] for x in hsp]))
        for hsp in hmapped.hsps:
            self.assertFalse(hasattr(hsp, "mock"))
        self.assertEqual(
            ("TGCGCAT", "TGCGCAT"),
            (hmapped["hit1"][0][0].hit.seq, hmapped["hit1"][0][0].query.seq),
        )
        self.assertEqual(
            ("T-CG", "TGG"),
            (hmapped["hit1"][2][1].query.seq, hmapped["hit1"][3][1].query.seq),
        )
        self.assertEqual(
            ("GGCCC", "TATAT"),
            (hmapped["hit2"][0][0].hit.seq, hmapped["hit3"][1][0].hit.seq),
        )
        self.assertEqual((1102, "refseq_rna"), (hmapped.seq_len, hmapped.target))
        self.compare_search_obj(self.qresult.hsp_map(), self.qresult)

    def test_pop_index_and_sort(self):
        """Test QueryResult pop, index, and sort variants."""
        self.assertEqual("fallback", self.qresult.pop("nonexistent", "fallback"))
        self.assertRaises(KeyError, self.qresult.pop, "nonexistent")
        self.assertEqual(hit31, self.qresult.pop())
        self.assertEqual(hit21, self.qresult.pop(1))
        qr = QueryResult([hit11, hit21, hit31], "query1")
        self.assertEqual(hit21, qr.pop("hit2"))
        self.assertEqual([hit11, hit31], list(qr.hits))

        qr = QueryResult([hit11, hit21, hit31], "query1")
        self.assertEqual((2, 2), (qr.index("hit3"), qr.index(hit31)))
        self.assertRaises(ValueError, qr.index, "hit4")
        self.assertRaises(ValueError, qr.index, hit41)

        # sort: default, reverse, custom key, both in_place=True and False
        self.assertEqual([hit11, hit21, hit31], list(qr.sort(in_place=False).hits))
        self.assertEqual(
            [hit31, hit21, hit11], list(qr.sort(reverse=True, in_place=False).hits)
        )
        self.assertEqual(
            [hit21, hit31, hit11], list(qr.sort(key=len, in_place=False).hits)
        )
        self.assertEqual([hit11, hit21, hit31], list(qr.hits))
        qr.sort()
        self.assertEqual([hit11, hit21, hit31], list(qr.hits))
        qr.sort(reverse=True)
        self.assertEqual([hit31, hit21, hit11], list(qr.hits))
        qr.sort(key=len)
        self.assertEqual([hit21, hit31, hit11], list(qr.hits))


class HitCases(SearchTestBaseClass):
    def setUp(self):
        self.hit = Hit([hsp111, hsp112, hsp113])
        self.hit.evalue = 5e-10
        self.hit.name = "test"

    def test_init_access_and_pickle(self):
        """Test Hit init variants, pickle, repr, views, indexing, slicing, and validation."""
        buf = BytesIO()
        pickle.dump(self.hit, buf)
        self.compare_search_obj(self.hit, pickle.loads(buf.getvalue()))

        h0 = Hit()
        self.assertEqual(
            (None, None, None, None),
            (h0.id, h0.description, h0.query_id, h0.query_description),
        )
        h_id = Hit(id="hit1")
        self.assertEqual(
            ("hit1", None, None, None),
            (h_id.id, h_id.description, h_id.query_id, h_id.query_description),
        )
        self.assertEqual(
            ("hit1", "<unknown description>", "query1", "<unknown description>"),
            (
                self.hit.id,
                self.hit.description,
                self.hit.query_id,
                self.hit.query_description,
            ),
        )
        self.assertEqual("Hit(id='hit1', query_id='query1', 3 hsps)", repr(self.hit))
        self.assertEqual(
            ([hsp111, hsp112, hsp113], 3, True),
            (self.hit.hsps, len(self.hit), bool(self.hit)),
        )
        self.assertEqual([frag111, frag112, frag113, frag113b], self.hit.fragments)
        self.assertEqual([hsp111, hsp112, hsp113], list(self.hit))
        self.assertIn(hsp111, self.hit)
        self.assertNotIn(hsp114, self.hit)

        # getitem / slice / setitem / delitem
        self.assertEqual((hsp111, hsp113), (self.hit[0], self.hit[-1]))
        sliced = self.hit[:2]
        self.assertEqual(
            ([hsp111, hsp112], "hit1", "query1", 5e-10, "test"),
            (sliced.hsps, sliced.id, sliced.query_id, sliced.evalue, sliced.name),
        )
        self.hit[1] = hsp114
        self.assertEqual([hsp111, hsp114, hsp113], self.hit.hsps)
        self.hit[:] = [hsp113, hsp112, hsp111]
        self.assertEqual([hsp113, hsp112, hsp111], self.hit.hsps)
        del self.hit[0]
        self.assertEqual([hsp112, hsp111], self.hit.hsps)

        # validation
        self.assertIsNone(self.hit._validate_hsp(hsp114))
        self.assertRaises(TypeError, self.hit._validate_hsp, 1)
        self.assertRaises(TypeError, self.hit._validate_hsp, Seq(""))
        self.assertRaises(ValueError, self.hit._validate_hsp, hsp211)
        self.assertRaises(ValueError, self.hit._validate_hsp, hsp121)

    def test_setters_and_methods(self):
        """Test Hit id/description setters, append, filter, map, index, pop, and sort."""
        hit = deepcopy(self.hit)
        hit.id = "new_id"
        hit.description = "unicorn hox homolog"
        self.assertEqual(("new_id", "unicorn hox homolog"), (hit.id, hit.description))
        for hsp in hit:
            self.assertEqual(
                ("new_id", "unicorn hox homolog"), (hsp.hit_id, hsp.hit_description)
            )
            for frag in hsp:
                self.assertEqual(
                    ("new_id", "unicorn hox homolog"),
                    (frag.hit_id, frag.hit_description),
                )
                self.assertEqual(
                    ("new_id", "unicorn hox homolog"),
                    (frag.hit.id, frag.hit.description),
                )

        # description setter without SeqRecords
        noseq = Hit(
            [HSP([HSPFragment("hit1", "query")]), HSP([HSPFragment("hit1", "query")])]
        )
        noseq.description = "unicorn hox homolog"
        self.assertEqual("unicorn hox homolog", noseq.description)
        self.assertTrue(all(h.hit_description == "unicorn hox homolog" for h in noseq))

        # append, index, pop
        self.hit.append(hsp114)
        self.assertEqual(
            (4, hsp114, 1), (len(self.hit), self.hit[-1], self.hit.index(hsp112))
        )
        self.assertEqual(hsp114, self.hit.pop())
        self.assertRaises(ValueError, self.hit.index, hsp114)
        self.assertEqual((hsp113, hsp111), (self.hit.pop(), self.hit.pop(0)))

        # filter, map, sort
        h = Hit([hsp111, hsp112, hsp113])
        h.evalue, h.name = 5e-10, "test"
        filtered = h.filter(lambda x: len(x[0]) >= 4)
        self.assertEqual(
            ([hsp111, hsp113], 5e-10, "test"),
            (filtered.hsps, filtered.evalue, filtered.name),
        )
        self.compare_search_obj(h.filter(), h)
        self.assertIsNone(h.filter(lambda x: len(x[0]) > 50))

        hc = deepcopy(h)
        for x in hc:
            x.mock = 13
        mapped = hc.map(lambda x: HSP([f[1:] for f in x]))
        self.assertTrue(all(not hasattr(x, "mock") for x in mapped))
        self.assertEqual(
            ("TGCGCAT", "AT", "T-CG"),
            (mapped[0][0].hit.seq, mapped[1][0].query.seq, mapped[2][1].query.seq),
        )
        self.assertEqual((5e-10, "test"), (mapped.evalue, mapped.name))
        self.compare_search_obj(h.map(), h)

        sorted_copy = h.sort(key=lambda x: len(x[0]), in_place=False)
        self.assertEqual(
            ([hsp112, hsp113, hsp111], 5e-10, "test"),
            (sorted_copy.hsps, sorted_copy.evalue, sorted_copy.name),
        )
        self.assertEqual([hsp111, hsp112, hsp113], h.hsps)
        h.sort(key=lambda x: len(x[0]))
        self.assertEqual([hsp112, hsp113, hsp111], h.hsps)


class HSPCases(SearchTestBaseClass):
    def _make_frag(self, hseq, qseq, qs, qe, hs, he):
        frag = HSPFragment("hit_id", "query_id", hseq, qseq)
        frag.query_start, frag.query_end, frag.hit_start, frag.hit_end = qs, qe, hs, he
        return frag

    def test_single_fragment_hsp(self):
        """Test single-fragment HSP properties and read-only setters."""
        self.assertRaises(ValueError, HSP, [])
        frag = self._make_frag("ATCAGT", "AT-ACT", 0, 6, 15, 20)
        hsp = HSP([frag])
        self.assertEqual(
            (1, False, 6, 5, 6),
            (len(hsp), hsp.is_fragmented, hsp.aln_span, hsp.hit_span, hsp.query_span),
        )
        self.assertIs(frag, hsp.fragment)
        self.assertEqual(("ATCAGT", "AT-ACT"), (hsp.hit.seq, hsp.query.seq))
        self.assertEqual(((15, 20), (0, 6)), (hsp.hit_range, hsp.query_range))
        self.assertIsInstance(hsp.aln, MultipleSeqAlignment)
        self.assertEqual(
            (2, "AT-ACT", "ATCAGT"), (len(hsp.aln), hsp.aln[0].seq, hsp.aln[1].seq)
        )
        for st in ("query", "hit"):
            self.assertRaises(AttributeError, setattr, hsp, st, "A")
            for attr in ("range", "span", "strand", "frame", "start", "end"):
                self.assertRaises(AttributeError, setattr, hsp, f"{st}_{attr}", 5)
        self.assertRaises(AttributeError, setattr, hsp, "aln", None)

    def test_multi_fragment_hsp(self):
        """Test multi-fragment HSP container ops, pickle, setters, coords, and read-only props."""
        frag1 = self._make_frag("ATCAGT", "AT-ACT", 0, 6, 15, 20)
        frag2 = self._make_frag("GGG", "CCC", 10, 13, 158, 161)
        hsp = HSP([frag1, frag2])
        buf = BytesIO()
        pickle.dump(hsp, buf)
        self.compare_search_obj(hsp, pickle.loads(buf.getvalue()))

        self.assertEqual(
            (2, True, [frag1, frag2]), (len(hsp), hsp.is_fragmented, hsp.fragments)
        )
        self.assertIs(frag1, hsp[0])
        self.assertIs(frag2, hsp[1])
        self.assertIn(frag1, hsp)
        self.assertNotIn(HSPFragment("hit_id", "query_id", "AAA", "AAT"), hsp)
        self.assertEqual(
            (["ATCAGT", "GGG"], ["AT-ACT", "CCC"]),
            ([x.seq for x in hsp.hit_all], [x.seq for x in hsp.query_all]),
        )
        self.assertEqual(
            ((15, 161), (0, 13), 146, 13),
            (hsp.hit_range, hsp.query_range, hsp.hit_span, hsp.query_span),
        )
        self.assertEqual(
            ([(15, 20), (158, 161)], [(0, 6), (10, 13)]),
            (hsp.hit_range_all, hsp.query_range_all),
        )

        # setitem & delitem (before mutating hsp.hit_id / hsp.query_id)
        frag3 = HSPFragment("hit_id", "query_id", "AAA", "AAT")
        frag4 = HSPFragment("hit_id", "query_id", "GGG", "GAG")
        hsp[1] = frag3
        self.assertIs(frag3, hsp[1])
        hsp[:2] = [frag3, frag4]
        self.assertEqual([frag3, frag4], hsp.fragments)
        del hsp[0]
        self.assertEqual([frag4], hsp.fragments)

        # id, description, molecule_type setters propagate to fragments
        for st in ("query", "hit"):
            for attr in ("id", "description"):
                name = f"{st}_{attr}"
                new_val = "new_" + getattr(hsp, name)
                setattr(hsp, name, new_val)
                self.assertEqual(new_val, getattr(hsp, name))
                self.assertTrue(all(getattr(f, name) == new_val for f in hsp))
        self.assertIsNone(hsp.molecule_type)
        hsp.molecule_type = "DNA"
        self.assertEqual("DNA", hsp.molecule_type)
        self.assertTrue(all(f.molecule_type == "DNA" for f in hsp.fragments))

        # read-only multi-fragment properties
        for st in ("query", "hit"):
            for attr in ("range_all", "strand_all", "frame_all"):
                self.assertRaises(AttributeError, setattr, hsp, f"{st}_{attr}", 5)
        for attr in ("aln_all", "hit_all", "query_all"):
            self.assertRaises(AttributeError, setattr, hsp, attr, None)


class HSPFragmentCases(SearchTestBaseClass):
    def test_fragment_without_seq(self):
        """Test HSPFragment without sequences: defaults, len, repr, slicing, partial seqs."""
        frag = HSPFragment("hit_id", "query_id")
        self.assertEqual(
            (None, None, None, None, {}),
            (frag.query, frag.hit, frag.aln, frag.molecule_type, frag.aln_annotation),
        )
        for st in ("query", "hit"):
            for attr in ("strand", "frame", "start", "end"):
                self.assertIsNone(getattr(frag, f"{st}_{attr}"))
        self.assertEqual(
            "HSPFragment(hit_id='hit_id', query_id='query_id')", repr(frag)
        )
        self.assertRaises(AttributeError, len, frag)
        self.assertRaises(TypeError, next, iter(frag))
        self.assertRaises(TypeError, frag.__getitem__, 0)
        self.assertRaises(TypeError, frag.__getitem__, slice(0, 2))
        frag.aln_span = 5
        self.assertEqual(
            (5, "HSPFragment(hit_id='hit_id', query_id='query_id', 5 columns)"),
            (len(frag), repr(frag)),
        )

        fq = HSPFragment("hit_id", "query_id")
        fq.query = "AATCG"
        self.assertEqual("ATCG", fq[1:].query.seq)
        fh = HSPFragment("hit_id", "query_id")
        fh.hit = "CATGC"
        self.assertEqual("ATGC", fh[1:].hit.seq)

        # default attrs when constructed with no args
        blank = HSPFragment()
        self.assertEqual(
            (
                "<unknown id>",
                "<unknown id>",
                "<unknown description>",
                "<unknown description>",
                [],
                [],
            ),
            (
                blank.hit_id,
                blank.query_id,
                blank.hit_description,
                blank.query_description,
                blank.hit_features,
                blank.query_features,
            ),
        )

    def test_fragment_with_seq_and_slicing(self):
        """Test HSPFragment with sequences, SeqRecord init, pickle, molecule_type, and slicing."""
        frag = HSPFragment("hit_id", "query_id", "ATGCTAGCTACA", "ATG--AGCTAGG")
        buf = BytesIO()
        pickle.dump(frag, buf)
        self.compare_search_obj(frag, pickle.loads(buf.getvalue()))

        sr_frag = HSPFragment(
            "hit_id",
            "query_id",
            SeqRecord(Seq("ATGCTAGCTACA")),
            SeqRecord(Seq("ATG--AGCTAGG")),
        )
        self.assertIsInstance(sr_frag.aln, MultipleSeqAlignment)
        self.assertRaises(
            TypeError, HSPFragment, "hit_id", "query_id", Seq("ATGC"), Seq("ATGC")
        )

        self.assertEqual(
            (12, "HSPFragment(hit_id='hit_id', query_id='query_id', 12 columns)"),
            (len(frag), repr(frag)),
        )
        self.assertEqual(
            ("aligned hit sequence", "aligned query sequence"),
            (frag.hit.name, frag.query.name),
        )
        self.assertIsNone(frag.hit.annotations["molecule_type"])
        with self.assertRaises(AttributeError):
            _ = frag.aln.molecule_type

        # molecule_type with and without seqs
        frag.molecule_type = "DNA"
        self.assertEqual(
            ("DNA", "DNA", "DNA"),
            (
                frag.molecule_type,
                frag.hit.annotations["molecule_type"],
                frag.query.annotations["molecule_type"],
            ),
        )
        noseq = HSPFragment("hit_id", "query_id")
        noseq.molecule_type = "DNA"
        self.assertEqual("DNA", noseq.molecule_type)

        # unequal hit/query length raises ValueError
        for st, opp in (("hit", "query"), ("query", "hit")):
            f = HSPFragment("hit_id", "query_id")
            setattr(f, st, "ATGCACAACAGGA")
            self.assertRaises(ValueError, setattr, f, opp, "ATGCGA")

        # slicing preserves alignment/annotation attrs and drops arbitrary custom attrs
        frag.attr_original = 1000
        frag.hit_description = "yeah"
        frag.hit_strand = 1
        frag.query_frame = None
        frag.aln_annotation = {"test": "182718738172"}
        sliced = frag[:5]
        self.assertEqual(
            (5, "ATGCT", "ATG--", "18271"),
            (
                len(sliced),
                sliced.hit.seq,
                sliced.query.seq,
                sliced.aln_annotation["test"],
            ),
        )
        self.assertFalse(hasattr(sliced, "attr_original"))
        self.assertEqual(
            (1000, "yeah", 1, None),
            (
                frag.attr_original,
                frag.hit_description,
                frag.hit_strand,
                frag.query_frame,
            ),
        )

    def test_setters_frames_strands_and_coords(self):
        """Test HSPFragment id/desc, frame, strand (incl. derivation from frame), and coords."""
        frag = HSPFragment("hit_id", "query_id", "ATGCTAGCTACA", "ATG--AGCTAGG")
        for st in ("query", "hit"):
            for attr in ("id", "description"):
                name = f"{st}_{attr}"
                old = getattr(frag, name)
                setattr(frag, name, "new_" + old)
                self.assertEqual("new_" + old, getattr(frag, name))

            for val in (-3, -2, -1, 0, 1, 2, 3, None):
                setattr(frag, f"{st}_frame", val)
                self.assertEqual(val, getattr(frag, f"{st}_frame"))
            for bad in ("3", "+3", "-2", "plus"):
                self.assertRaises(ValueError, getattr(frag, f"_{st}_frame_set"), bad)

            for val in (-1, 0, 1, None):
                setattr(frag, f"{st}_strand", val)
                self.assertEqual(val, getattr(frag, f"{st}_strand"))
            for bad in (3, "plus", "minus", "-", "+"):
                self.assertRaises(ValueError, getattr(frag, f"_{st}_strand_set"), bad)

            for frame_val, expected_strand in ((3, 1), (-2, -1), (0, 0)):
                f = HSPFragment("hit_id", "query_id", "ATGCTAGCTACA", "ATG--AGCTAGG")
                self.assertIsNone(getattr(f, f"{st}_strand"))
                setattr(f, f"{st}_frame", frame_val)
                self.assertEqual(expected_strand, getattr(f, f"{st}_strand"))

            setattr(frag, f"{st}_start", 9)
            setattr(frag, f"{st}_end", 99)
            self.assertEqual(
                (90, (9, 99)),
                (getattr(frag, f"{st}_span"), getattr(frag, f"{st}_range")),
            )
            for ro in ("range", "span"):
                self.assertRaises(AttributeError, setattr, frag, f"{st}_{ro}", 5)


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
