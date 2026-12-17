# Copyright 2012 by Wibowo Arindrarto.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for SearchIO ExonerateIO parsers."""

import unittest

import support

from Bio.SearchIO import parse
from Bio.SearchIO import read

TEST_DIR = support.DATA / "Exonerate"


def get_file(filename):
    """Return the path of a test file."""
    return TEST_DIR / filename


class _ExonerateCheckMixin:
    def _check_ids(self, qresult):
        self.assertEqual("exonerate", qresult.program)
        for hit in qresult:
            self.assertEqual(qresult.id, hit.query_id)
            for hsp in hit:
                self.assertEqual((hit.id, qresult.id), (hsp.hit_id, hsp.query_id))


class ExonerateSpcCases(unittest.TestCase):
    """Cross-check coordinate parsing between exonerate-vulgar and exonerate-text."""

    def test_vulgar_text_coordinate_equivalence(self):
        """Compare vulgar and text coordinate parsing for g2g, c2c, and p2d models."""
        pairs = (
            ("exn_22_o_vulgar.exn", "exn_22_m_genome2genome.exn"),
            ("exn_22_o_vulgar_fshifts.exn", "exn_22_m_coding2coding_fshifts.exn"),
            ("exn_22_o_vulgar_fshifts2.exn", "exn_22_m_protein2dna_fshifts.exn"),
        )
        for vulgar, text in pairs:
            with self.subTest(vulgar=vulgar, text=text):
                vqres = read(get_file(vulgar), "exonerate-vulgar")
                tqres = read(get_file(text), "exonerate-text")
                for vhit, thit in zip(vqres, tqres):
                    for vhsp, thsp in zip(vhit.hsps, thit.hsps):
                        for attr in (
                            "query_start",
                            "hit_start",
                            "query_end",
                            "hit_end",
                            "query_inter_ranges",
                            "hit_inter_ranges",
                            "query_split_codons",
                            "hit_split_codons",
                            "query_frame_all",
                            "hit_frame_all",
                        ):
                            self.assertEqual(
                                getattr(vhsp, attr), getattr(thsp, attr), attr
                            )


class ExonerateTextCases(_ExonerateCheckMixin, unittest.TestCase):
    """Tests for the exonerate-text parser across all alignment models."""

    fmt = "exonerate-text"

    def test_single_query_models(self):
        """Test parsing exonerate-text output across 15 alignment models."""
        # (filename, q_id, model, n_hits, hit_i, hit_id, n_hsps, hsp_i,
        #  score, (q_strand, h_strand), q_range, h_range, n_frags)
        cases = [
            (
                "exn_22_m_affine_local.exn",
                "gi|296143771|ref|NM_001180731.1|",
                "affine:local:dna2dna",
                3,
                0,
                "gi|330443520|ref|NC_001136.10|",
                1,
                0,
                6150,
                (1, -1),
                (0, 1230),
                (1318045, 1319275),
                1,
            ),
            (
                "exn_22_m_cdna2genome.exn",
                "gi|296143771|ref|NM_001180731.1|",
                "cdna2genome",
                2,
                0,
                "gi|330443520|ref|NC_001136.10|",
                2,
                0,
                6146,
                (1, -1),
                (0, 1230),
                (1318045, 1319275),
                1,
            ),
            (
                "exn_22_m_coding2coding.exn",
                "gi|296143771|ref|NM_001180731.1|",
                "coding2coding",
                2,
                0,
                "gi|330443520|ref|NC_001136.10|",
                2,
                0,
                2151,
                (-1, 1),
                (1, 1228),
                (1318047, 1319274),
                1,
            ),
            (
                "exn_22_m_coding2genome.exn",
                "gi|296143771|ref|NM_001180731.1|",
                "coding2genome",
                2,
                0,
                "gi|330443520|ref|NC_001136.10|",
                2,
                0,
                2151,
                (-1, 1),
                (1, 1228),
                (1318047, 1319274),
                1,
            ),
            (
                "exn_22_m_dna2protein.exn",
                "dna",
                "ungapped:dna2protein",
                1,
                0,
                "protein",
                1,
                0,
                105,
                (1, 0),
                (0, 93),
                (313, 344),
                1,
            ),
            (
                "exn_22_m_est2genome.exn",
                "gi|296143771|ref|NM_001180731.1|",
                "est2genome",
                2,
                0,
                "gi|330443520|ref|NC_001136.10|",
                1,
                0,
                6150,
                (1, -1),
                (0, 1230),
                (1318045, 1319275),
                1,
            ),
            (
                "exn_22_m_genome2genome.exn",
                "sacCer3_dna",
                "genome2genome",
                3,
                1,
                "gi|330443489|ref|NC_001135.5|",
                1,
                0,
                267,
                (-1, 1),
                (162, 491),
                (23668, 115569),
                5,
            ),
            (
                "exn_22_m_ungapped.exn",
                "gi|296143771|ref|NM_001180731.1|",
                "ungapped:dna2dna",
                2,
                0,
                "gi|330443520|ref|NC_001136.10|",
                1,
                0,
                6150,
                (1, -1),
                (0, 1230),
                (1318045, 1319275),
                1,
            ),
            (
                "exn_22_m_ungapped_trans.exn",
                "gi|296143771|ref|NM_001180731.1|",
                "ungapped:codon",
                1,
                0,
                "gi|330443520|ref|NC_001136.10|",
                3,
                0,
                2151,
                (-1, 1),
                (1, 1228),
                (1318047, 1319274),
                1,
            ),
            (
                "exn_22_m_ner.exn",
                "gi|296143771|ref|NM_001180731.1|",
                "NER:affine:local:dna2dna",
                2,
                1,
                "gi|330443681|ref|NC_001144.5|",
                1,
                0,
                502,
                (1, 1),
                (110, 1230),
                (297910, 318994),
                33,
            ),
            (
                "exn_22_m_coding2coding_fshifts.exn",
                "gi|296143771|ref|NM_001180731.1|",
                "coding2coding",
                1,
                0,
                "gi|296143771|ref|NM_001180731.1|",
                2,
                0,
                213,
                (1, 1),
                (0, 160),
                (465, 630),
                4,
            ),
            (
                "exn_22_m_protein2dna_fshifts.exn",
                "sp|P24813|YAP2_YEAST",
                "protein2dna:local",
                1,
                0,
                "gi|296143771|ref|NM_001180731.1|",
                2,
                0,
                367,
                (0, 1),
                (330, 409),
                (216, 455),
                2,
            ),
            (
                "exn_22_m_protein2genome.exn",
                "sp|P24813|YAP2_YEAST",
                "protein2genome:local",
                3,
                1,
                "gi|330443688|ref|NC_001145.3|",
                1,
                0,
                205,
                (0, 1),
                (28, 120),
                (253991, 254270),
                1,
            ),
            (
                "exn_24_m_protein2genome_revcomp_fshifts.exn",
                "Morus-gene026",
                "protein2genome:local",
                1,
                0,
                "NODE_2_length_1708_cov_48.590765",
                1,
                0,
                1308,
                (0, -1),
                (69, 441),
                (331, 1416),
                2,
            ),
            (
                "exn_24_m_protein2genome_met_intron.exn",
                "Morus-gene001",
                "protein2genome:local",
                1,
                0,
                "NODE_1_length_2817_cov_100.387732",
                1,
                0,
                1978,
                (0, -1),
                (48, 482),
                (388, 2392),
                6,
            ),
        ]
        for (
            filename,
            q_id,
            model,
            n_hits,
            hit_i,
            hit_id,
            n_hsps,
            hsp_i,
            score,
            strands,
            q_range,
            h_range,
            n_frags,
        ) in cases:
            with self.subTest(filename=filename):
                qr = read(get_file(filename), self.fmt)
                self._check_ids(qr)
                self.assertEqual((q_id, model, n_hits), (qr.id, qr.model, len(qr)))
                hit = qr[hit_i]
                self.assertEqual((hit_id, n_hsps), (hit.id, len(hit.hsps)))
                hsp = hit.hsps[hsp_i]
                self.assertEqual(
                    (score, strands, q_range, h_range, n_frags),
                    (
                        hsp.score,
                        (hsp[0].query_strand, hsp[0].hit_strand),
                        hsp.query_range,
                        hsp.hit_range,
                        len(hsp),
                    ),
                )

    def test_detailed_annotations_introns_and_frameshifts(self):
        """Test sequences, annotations, frames, inter_ranges, and split codons."""
        # DNA alignment (affine:local)
        qr = read(get_file("exn_22_m_affine_local.exn"), self.fmt)
        f0 = qr[0][0][0]
        self.assertEqual("ATGGGCAATATCCTTCGGAAAGGTCAGCAAATATATTTAG", f0.query.seq[:40])
        self.assertEqual("ATGGGCAATATCCTTCGGAAAGGTCAGCAAATATATTTAG", f0.hit.seq[:40])
        self.assertEqual(
            "||||||||||||||||||||||||||||||||||||||||",
            f0.aln_annotation["similarity"][:40],
        )

        # Multi-fragment translated alignment with split codons (genome2genome)
        g2g = read(get_file("exn_22_m_genome2genome.exn"), self.fmt)[1][0]
        self.assertEqual([-1, -3, -1, -3, -1], g2g.query_frame_all)
        self.assertEqual([2, 2, 3, 3, 1], g2g.hit_frame_all)
        self.assertEqual([(378, 379), (376, 378)], g2g.query_split_codons)
        self.assertEqual([(42324, 42325), (97748, 97750)], g2g.hit_split_codons)
        self.assertEqual("CCCTTTAAATGGAGATTACA", g2g[0].query.seq[:20])

        # Frameshift inter_ranges and frames (coding2coding_fshifts)
        fs = read(get_file("exn_22_m_coding2coding_fshifts.exn"), self.fmt)[0][0]
        self.assertEqual([(93, 94), (127, 127), (139, 139)], fs.query_inter_ranges)
        self.assertEqual([(558, 558), (591, 593), (605, 609)], fs.hit_inter_ranges)
        self.assertEqual(
            ([1, 2, 2, 2], [1, 1, 3, 1]), (fs.query_frame_all, fs.hit_frame_all)
        )

        # Protein-to-genome with Met intron and split codons (exn_24)
        met = read(get_file("exn_24_m_protein2genome_met_intron.exn"), self.fmt)[0][0]
        self.assertEqual([(672, 673), (673, 675)], met.query_split_codons)
        self.assertEqual([(1420, 1421), (1196, 1198)], met.hit_split_codons)
        self.assertEqual(
            ([0, 0, 0, 0, 0, 0], [-2, -3, -2, -2, -3, -2]),
            (met.query_frame_all, met.hit_frame_all),
        )
        self.assertEqual(
            ("|||", "|||"),
            (
                met[0].aln_annotation["similarity"][0],
                met[0].aln_annotation["similarity"][-1],
            ),
        )
        self.assertEqual(
            ("ATG", "ATG"),
            (
                met[0].aln_annotation["hit_annotation"][0],
                met[0].aln_annotation["hit_annotation"][-1],
            ),
        )

    def test_multiple_and_empty_queries(self):
        """Test parsing multi-query and empty exonerate-text outputs."""
        qresults = list(parse(get_file("exn_22_q_multiple.exn"), self.fmt))
        self.assertEqual(
            [(q.id, q.model, len(q)) for q in qresults],
            [
                ("gi|296142823|ref|NM_001178508.1|", "est2genome", 3),
                ("gi|296143771|ref|NM_001180731.1|", "est2genome", 2),
            ],
        )
        for qr in qresults:
            self._check_ids(qr)
        self.assertEqual([], list(parse(get_file("exn_22_q_none.exn"), self.fmt)))


class ExonerateVulgarCases(_ExonerateCheckMixin, unittest.TestCase):
    """Tests for the exonerate-vulgar parser."""

    fmt = "exonerate-vulgar"

    def test_vulgar_cases(self):
        """Test parsing exonerate-vulgar outputs (standard and frameshifts)."""
        qr = read(get_file("exn_22_o_vulgar.exn"), self.fmt)
        self._check_ids(qr)
        self.assertEqual(
            ("sacCer3_dna", "<unknown description>", 3),
            (qr.id, qr.description, len(qr)),
        )
        # (hit_i, hit_id, n_hsps, hsp_i, score, strands, q_range, h_range, q_sc, h_sc, comp_prefix)
        checks = [
            (
                0,
                "gi|330443520|ref|NC_001136.10|",
                2,
                0,
                2641,
                (-1, -1),
                (0, 529),
                (1319468, 1319997),
                [],
                [],
                " M 26 26 C 3 3 M 500 500",
            ),
            (
                0,
                "gi|330443520|ref|NC_001136.10|",
                2,
                1,
                2641,
                (1, 1),
                (0, 529),
                (1319468, 1319997),
                [],
                [],
                " M 90 90 C 3 3 M 436 436",
            ),
            (
                1,
                "gi|330443489|ref|NC_001135.5|",
                1,
                0,
                267,
                (-1, 1),
                (162, 491),
                (23668, 115569),
                [(378, 379), (376, 378)],
                [(42324, 42325), (97748, 97750)],
                " M 29 29 5 0 2 I 0 8979",
            ),
            (
                2,
                "gi|330443667|ref|NC_001143.9|",
                1,
                0,
                267,
                (-1, -1),
                (78, 529),
                (71883, 641760),
                [(198, 200), (197, 198)],
                [(386123, 386125), (208676, 208677)],
                " M 31 31 G 3 0 M 4 4",
            ),
        ]
        for (
            hit_i,
            hit_id,
            n_hsps,
            hsp_i,
            score,
            strands,
            q_range,
            h_range,
            q_sc,
            h_sc,
            comp_prefix,
        ) in checks:
            hit = qr[hit_i]
            self.assertEqual((hit_id, n_hsps), (hit.id, len(hit.hsps)))
            hsp = hit.hsps[hsp_i]
            self.assertEqual(
                (score, strands, q_range, h_range, q_sc, h_sc),
                (
                    hsp.score,
                    (hsp[0].query_strand, hsp[0].hit_strand),
                    hsp.query_range,
                    hsp.hit_range,
                    hsp.query_split_codons,
                    hsp.hit_split_codons,
                ),
            )
            self.assertTrue(hsp.vulgar_comp.startswith(comp_prefix))

        fs = read(get_file("exn_22_o_vulgar_fshifts.exn"), self.fmt)
        self._check_ids(fs)
        self.assertEqual(
            ("gi|296143771|ref|NM_001180731.1|", 1, 2), (fs.id, len(fs), len(fs[0]))
        )
        self.assertEqual(
            (
                213,
                (1, 1),
                [(0, 93), (94, 127), (127, 139), (139, 160)],
                [(465, 558), (558, 591), (593, 605), (609, 630)],
                " C 93 93 F 1 0 C 33 33 F 0 2 C 12 12 F 0 4 C 21 21",
            ),
            (
                fs[0][0].score,
                (fs[0][0][0].query_strand, fs[0][0][0].hit_strand),
                fs[0][0].query_range_all,
                fs[0][0].hit_range_all,
                fs[0][0].vulgar_comp,
            ),
        )
        self.assertEqual(
            (
                201,
                (-1, -1),
                [(95, 158), (1, 94)],
                [(559, 628), (466, 559)],
                " C 24 24 G 0 6 C 39 39 F 1 0 C 93 93",
            ),
            (
                fs[0][1].score,
                (fs[0][1][0].query_strand, fs[0][1][0].hit_strand),
                fs[0][1].query_range_all,
                fs[0][1].hit_range_all,
                fs[0][1].vulgar_comp,
            ),
        )


class ExonerateCigarCases(_ExonerateCheckMixin, unittest.TestCase):
    """Tests for the exonerate-cigar parser."""

    fmt = "exonerate-cigar"

    def test_exn_22_o_vulgar_cigar(self):
        """Test parsing exonerate-cigar output (exn_22_o_vulgar_cigar.exn)."""
        qr = read(get_file("exn_22_o_vulgar_cigar.exn"), self.fmt)
        self._check_ids(qr)
        self.assertEqual(
            ("sacCer3_dna", "<unknown description>", 3),
            (qr.id, qr.description, len(qr)),
        )
        checks = [
            (
                0,
                "gi|330443520|ref|NC_001136.10|",
                2,
                0,
                2641,
                (-1, -1),
                (0, 529),
                (1319468, 1319997),
                "  M 26 M 3 M 500",
            ),
            (
                0,
                "gi|330443520|ref|NC_001136.10|",
                2,
                1,
                2641,
                (1, 1),
                (0, 529),
                (1319468, 1319997),
                "  M 90 M 3 M 436",
            ),
            (
                1,
                "gi|330443489|ref|NC_001135.5|",
                1,
                0,
                267,
                (-1, 1),
                (162, 491),
                (23668, 115569),
                "  M 29 D 8983 M 32 D 2",
            ),
            (
                2,
                "gi|330443667|ref|NC_001143.9|",
                1,
                0,
                267,
                (-1, -1),
                (78, 529),
                (71883, 641760),
                "  M 31 I 3 M 4 I 2",
            ),
        ]
        for (
            hit_i,
            hit_id,
            n_hsps,
            hsp_i,
            score,
            strands,
            q_range,
            h_range,
            comp_prefix,
        ) in checks:
            hit = qr[hit_i]
            self.assertEqual((hit_id, n_hsps), (hit.id, len(hit.hsps)))
            hsp = hit.hsps[hsp_i]
            self.assertEqual(
                (score, strands, q_range, h_range),
                (
                    hsp.score,
                    (hsp[0].query_strand, hsp[0].hit_strand),
                    hsp.query_range,
                    hsp.hit_range,
                ),
            )
            self.assertTrue(hsp.cigar_comp.startswith(comp_prefix))


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
