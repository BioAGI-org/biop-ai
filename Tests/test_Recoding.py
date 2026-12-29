# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
"""Tests for Bio.Recoding."""

import itertools
import random
import unittest
import warnings

import support

from Bio import BiopythonExperimentalWarning
from Bio import BiopythonWarning
from Bio import SeqIO
from Bio.Align import PairwiseAligner
from Bio.Align.substitution_matrices import Array
from Bio.Data import CodonTable
from Bio.Seq import Seq
from Bio.SeqFeature import CompoundLocation
from Bio.SeqFeature import SimpleLocation

with warnings.catch_warnings():
    warnings.simplefilter("ignore", BiopythonExperimentalWarning)
    from Bio.Recoding import Codon
    from Bio.Recoding import GeneticCode
    from Bio.Recoding import Jump
    from Bio.Recoding import Recode
    from Bio.Recoding import to_product
    from Bio.Recoding import to_source


class RealGenes(unittest.TestCase):
    """Genes which need recoding, checked against the published proteins."""

    @classmethod
    def setUpClass(cls):
        path = support.DATA / "GenBank" / "recoded_genes.gb"
        cls.genes = {}
        for record in SeqIO.parse(path, "genbank"):
            (cds,) = record.features
            cls.genes[cds.qualifiers["gene"][0]] = (
                record.seq,
                cds.qualifiers["translation"][0],
            )

    def test_jumps(self):
        for gene, table, jump in (
            ("OAZ1", 1, Jump(204, 205)),  # human antizyme, +1 frameshift
            ("prfB", 11, Jump(75, 76)),  # E. coli release factor 2, +1
            ("dnaX", 11, Jump(1284, 1283)),  # E. coli DNA polymerase III, -1
            ("60", 11, Jump(138, 188)),  # phage T4 topoisomerase, skips 50 bases
        ):
            with self.subTest(gene=gene):
                sequence, protein = self.genes[gene]
                code = GeneticCode(table)
                self.assertEqual(
                    code.decode(sequence, [jump], to_stop=True).protein, protein
                )
                with warnings.catch_warnings():
                    # In dnaX the normal frame has no stop codon in this record
                    warnings.simplefilter("ignore", BiopythonWarning)
                    plain = code.decode(sequence, to_stop=True).protein
                self.assertNotEqual(plain, protein)

    def test_frameshift_found_as_a_four_base_codon(self):
        """Of five places where TCCT could be read, only the real one fits."""
        sequence, protein = self.genes["OAZ1"]
        self.assertEqual(sequence.count("TCCT"), 5)
        code = GeneticCode(1, extra={"TCCT": "S"})
        (reading,) = code.find_readings(sequence)
        self.assertEqual(reading.protein, protein + "*")
        self.assertIn(Codon(201, 205, "S"), reading.codons)


class DecodeTests(unittest.TestCase):
    def test_same_as_translate(self):
        """With no extra codons or events this is the usual translation."""
        rng = random.Random(0)
        for table in CodonTable.unambiguous_dna_by_id:
            code = GeneticCode(table)
            for letters in ("ACGT", "ACGU", "acgt", "ACGTN", "ACGTRYSWKMBDHVN"):
                with self.subTest(table=table, letters=letters):
                    sequence = Seq("".join(rng.choices(letters, k=600)))
                    with warnings.catch_warnings():
                        # Tables where a codon is both a stop and an amino acid
                        warnings.simplefilter("ignore", BiopythonWarning)
                        expected = sequence.translate(table=table)
                        actual = code.decode(sequence).protein
                    self.assertEqual(actual, expected)

    def test_extra_codons(self):
        for extra, sequence, protein in (
            ({"AGGA": "S"}, "ATGAGGAAAATAA", "MSK*"),
            ({"AGGA": "S"}, "ATGAGGCAATAA", "MRQ*"),  # AGG but not AGGA
            ({"AGGA": "S"}, "ATGAGG", "MR"),  # too few letters are left
            ({"CT": "T"}, "ATGCTAAATAA", "MTK*"),  # wins over CTA in the table
            ({"CT": "T", "CTAA": "P"}, "ATGCTAAATCTTAA", "MPIL"),
            ({"TGA": "W"}, "ATGTGATAA", "MW*"),
            ({"AAAA": "*"}, "ATGAAAA", "M*"),
            ({"agga": "S"}, "augAGGAuaa", "MS*"),
            ({"AGGU": "S"}, "ATGAGGTTAA", "MS*"),
        ):
            with self.subTest(extra=extra, sequence=sequence):
                if protein == "MPIL":
                    with self.assertWarnsRegex(BiopythonWarning, "last 1 letters"):
                        reading = GeneticCode(1, extra).decode(sequence)
                else:
                    reading = GeneticCode(1, extra).decode(sequence)
                self.assertEqual(reading.protein, protein)

    def test_ambiguous_letter_in_an_extra_codon(self):
        """The length of the codon is not known, so nor is the frame after it."""
        code = GeneticCode(1, extra={"AGGA": "S"})
        with self.assertRaisesRegex(CodonTable.TranslationError, "Cannot tell"):
            code.decode("ATGAGGNAATAA")
        self.assertEqual(code.decode("ATGAGGYAATAA").protein, "MRX*")

    def test_events(self):
        code = GeneticCode(1, extra={"AGGA": "S"})
        for events, sequence, protein in (
            ([Recode(3, 6, "U")], "ATGTGATGA", "MU*"),  # only the first TGA
            ([Recode(3, 6, "R")], "ATGAGGAAATAA", "MRK*"),  # not AGGA
            ([Recode(6, 7, "*")], "ATGAAAT", "MK*"),  # completed by poly(A)
            ([Jump(3, 4)], "ATGCAAATAA", "MK*"),
            ([Jump(6, 5)], "ATGAAATGA", "MKM"),
            ([Jump(0, 2)], "CCATGTAA", "M*"),
            ([Jump(3, 0)], "ATGTAA", "MM*"),  # happens once
            ([Jump(3, 4), Recode(4, 7, "U")], "ATGCTGATAA", "MU*"),
        ):
            with self.subTest(events=events), warnings.catch_warnings():
                warnings.simplefilter("ignore", BiopythonWarning)
                self.assertEqual(code.decode(sequence, events).protein, protein)

    def test_bad_events(self):
        code = GeneticCode(1)
        for events, message in (
            ([Recode(4, 7, "U")], "was not used"),  # in another frame
            ([Jump(4, 5)], "was not used"),
            ([Recode(3, 3, "U")], "does not fit"),
            ([Recode(9, 12, "U")], "does not fit"),
            ([Jump(-1, 3)], "does not fit"),
            ([Jump(3, 10)], "does not fit"),
            ([Jump(3, 4), Jump(3, 5)], "same place"),
            ([Recode(3, 6, "Sec")], "not one letter"),
            ([Recode(3, 6, "\u00e9")], "not one letter"),
            ([Jump(3, 4)] * 2, "same place"),
            ([Recode(3, 6, "U")] * 2, "same place"),
        ):
            with self.subTest(events=events):
                with self.assertRaisesRegex(ValueError, message):
                    code.decode("ATGTGATAA", events)
        with self.assertRaisesRegex(TypeError, "Expected a Recode or Jump"):
            code.decode("ATGTGATAA", [Codon(3, 6, "U")])
        with self.assertRaisesRegex(ValueError, "was not used"):
            code.decode("ATGTAATGA", [Recode(6, 9, "U")], to_stop=True)

    def test_bad_input(self):
        for extra in (
            {"": "S"},
            {"AGN": "S"},
            {"AGGA": "Ser"},
            {"AGGA": ""},
            {"TGA": "U", "UGA": "W"},
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                GeneticCode(1, extra)
        with self.assertRaisesRegex(CodonTable.TranslationError, "invalid"):
            GeneticCode(1).decode("ATGA?ATAA")

    def test_codons_cover_the_sequence(self):
        code = GeneticCode(1, extra={"AGGA": "S"})
        self.assertEqual(
            code.decode("ATGAGGATAA").codons,
            (Codon(0, 3, "M"), Codon(3, 7, "S"), Codon(7, 10, "*")),
        )

    def test_extra_is_read_only(self):
        code = GeneticCode(1, extra={"AGGA": "S"})
        with self.assertRaises(TypeError):
            code.extra["TGA"] = "W"
        with self.assertRaises(AttributeError):
            code.extra = {"TGA": "W"}

    def test_codon_that_can_be_a_stop_or_an_amino_acid(self):
        """In table 27 this is TGA, which can be tryptophan."""
        code = GeneticCode(27)
        with self.assertWarnsRegex(BiopythonWarning, "'TGA' at position 3"):
            self.assertEqual(code.decode("ATGTGA").protein, "MW")
        with self.assertRaisesRegex(CodonTable.TranslationError, "stop codon or an"):
            code.decode("ATGTGA", to_stop=True)
        with self.assertRaisesRegex(CodonTable.TranslationError, "'TGR'"):
            code.decode("ATGTGR", to_stop=True)
        self.assertEqual(code.decode("ATGNNN", to_stop=True).protein, "MX")
        events = [Recode(3, 6, "*")]
        self.assertEqual(code.decode("ATGTGA", events, to_stop=True).protein, "M")
        (reading,) = code.find_readings("ATGTGATGA")
        self.assertEqual(reading.protein, "MW*")
        self.assertEqual(code.count_readings("ATGTGATGA"), 1)

    def test_to_stop(self):
        code = GeneticCode(1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(code.decode("ATGTAACC", to_stop=True).protein, "M")


class FindReadingsTests(unittest.TestCase):
    def brute_force(self, code, sequence):
        """Read a sequence with every combination of choices."""
        found = []

        def extend(position, codons):
            if position == len(sequence):
                protein = "".join(codon.residue for codon in codons)
                if protein.find("*") == len(protein) - 1:
                    found.append(tuple(codons))
                return
            choices = {
                (len(codon), residue)
                for codon, residue in code.extra.items()
                if sequence.startswith(codon, position)
            }
            triplet = sequence[position : position + 3]
            if len(triplet) == 3:
                choices.add((3, str(Seq(triplet).translate())))
            for length, residue in choices:
                end = position + length
                extend(end, [*codons, Codon(position, end, residue)])

        extend(0, [])
        return found

    def is_extra(self, letters, codon):
        """Check if the standard codon table does not give this residue."""
        return len(letters) != 3 or Seq(letters).translate() != codon.residue

    def test_extra_meaning_for_a_codon_in_the_table(self):
        """Both meanings are tried, wherever the codon is."""
        code = GeneticCode(1, extra={"TGA": "U"})
        (reading,) = code.find_readings("ATGTGATGA")
        self.assertEqual(reading.protein, "MU*")
        code = GeneticCode(1, extra={"AGG": "S"})
        proteins = [str(r.protein) for r in code.find_readings("ATGAGGTAA")]
        self.assertEqual(proteins, ["MR*", "MS*"])
        self.assertEqual(code.count_readings("ATGAGGTAA"), 2)
        # If they are the same there is only one reading
        code = GeneticCode(1, extra={"AGG": "R"})
        self.assertEqual(code.count_readings("ATGAGGTAA"), 1)
        # and it does not count as using an extra codon
        code = GeneticCode(1, extra={"AAA": "K", "ACA": "T", "AAAACA": "Q"})
        proteins = [str(r.protein) for r in code.find_readings("AAAACATAA")]
        self.assertEqual(proteins, ["KT*", "Q*"])

    def test_against_brute_force(self):
        rng = random.Random(1)
        several = 0
        for extra in (
            {"AGGA": "S"},
            {"CT": "T"},
            {"AGGA": "S", "CT": "T", "TAA": "Q", "ACCCA": "*"},
        ):
            code = GeneticCode(1, extra)
            for _ in range(200):
                parts = ["AGGA", "CT", "GCA", "ACC", "TGA", "TAA", "G", "C"]
                sequence = "".join(rng.choices(parts, k=9)) + "TGA"
                expected = self.brute_force(code, sequence)
                readings = [r.codons for r in code.find_readings(sequence)]
                self.assertEqual(len(readings), len(set(readings)))
                self.assertEqual(set(readings), set(expected))
                self.assertEqual(code.count_readings(sequence), len(expected))
                used = [
                    sum(self.is_extra(sequence[c.start : c.end], c) for c in codons)
                    for codons in readings
                ]
                self.assertEqual(used, sorted(used))
                several += len(expected) > 1
        self.assertGreater(several, 20)

    def test_no_reading(self):
        code = GeneticCode(1, extra={"AGGA": "S"})
        for sequence in ("", "ATG", "ATGTAATAA", "ATGCTAA"):
            with self.subTest(sequence=sequence):
                self.assertEqual(list(code.find_readings(sequence)), [])
                self.assertEqual(code.count_readings(sequence), 0)

    def test_ambiguous_letters(self):
        code = GeneticCode(1, extra={"TAA": "Q", "TAG": "Q"})
        for sequence in ("ATGTAR", "ATGTANTGA"):
            with self.subTest(sequence=sequence):
                with self.assertRaisesRegex(CodonTable.TranslationError, "search"):
                    list(code.find_readings(sequence))
                with self.assertRaisesRegex(CodonTable.TranslationError, "search"):
                    code.count_readings(sequence)

    def test_many_readings(self):
        """The first few come quickly, however many there are."""
        code = GeneticCode(1, extra={"AGGAGG": "S"})
        sequence = "ATG" + "AGGAGGCCC" * 300 + "TAA"
        self.assertEqual(code.count_readings(sequence), 2**300)
        first, second = itertools.islice(code.find_readings(sequence), 2)
        self.assertEqual(first.protein, "M" + "RRP" * 300 + "*")
        self.assertEqual(second.protein.count("S"), 1)


class TraceTests(unittest.TestCase):
    """Molecules made from pieces, and where each letter came from."""

    # UniProt Q01148, NU1M_WHEAT
    wheat_protein = (
        "MYIAVPAEILCLILPLLLGVAFLVLAERKVMAFVQRRKGPDVVGSFGLLQPLADGLKLILKEPISP"
        "SSANFFLFRMAPVATFMLSLVAWAVVPFDYGMVLSDLNIGLLYLFAISSLGVYGIIIAGWSSNSKY"
        "AFLGALRSAAQMVSYEVSIGLILITVLICVGSCNLSEIVMAQKQIWFGIPLFPVLVMFFISCLAET"
        "NRAPFDLPEAEAELVAGYNVEYSSMGFALFFLGEYANMILMSGLCTLLFLGGWLPILDLPISKKIP"
        "CSIWFSIKVLLFLFLYIWVRAAFPRYRYDQLMGLGRKVFLPLSLARVVPVSGVSVTFRWLP"
    )

    def test_wheat_nad1(self):
        """One protein from four records and 17 letters changed by RNA editing."""
        path = support.DATA / "GenBank" / "wheat_nad1.gb"
        records = {record.id: record for record in SeqIO.parse(path, "genbank")}
        first = records["X57968.1"]
        (cds,) = (f for f in first.features if f.type == "CDS")
        recipe = CompoundLocation(
            [
                SimpleLocation(p.start, p.end, p.strand, ref=p.ref or first.id)
                for p in cds.location.parts
            ]
        )
        self.assertEqual({part.ref for part in recipe.parts}, set(records))
        letters = list(recipe.extract("", references=records).seq)
        self.assertNotEqual(Seq("".join(letters)).translate(), self.wheat_protein)
        sites = []
        for name, record in records.items():
            for feature in record.features:
                if "RNA editing" in feature.qualifiers.get("note", [""])[0]:
                    (part,) = feature.location.parts
                    sites += to_product(
                        SimpleLocation(part.start, part.end, 1, ref=name), recipe
                    )
        self.assertEqual(len(sites), 17)
        for site in sites:
            self.assertEqual((len(site), letters[site.start]), (1, "C"))
            letters[site.start] = "T"
        protein = Seq("".join(letters)).translate(to_stop=True)
        # Editing makes the start codon, ATG from ACG
        self.assertEqual(protein, self.wheat_protein)
        # This codon is split between two records
        codon = to_source(SimpleLocation(384, 387, 1), recipe)
        self.assertEqual([part.ref for part in codon.parts], ["X57968.1", "X57967.1"])
        self.assertEqual([len(part) for part in codon.parts], [2, 1])

    def test_scrambled_gene(self):
        """The pieces of this ciliate gene are out of order, and one is flipped."""
        path = support.DATA / "GenBank" / "oxytricha_actin.gb"
        record = SeqIO.read(path, "genbank")
        rna = next(f for f in record.features if f.type == "misc_RNA").location
        cds = next(f for f in record.features if f.type == "CDS")
        self.assertEqual({part.strand for part in rna.parts}, {1, -1})
        product = rna.extract(record.seq)
        (place,) = to_product(cds.location, rna)
        protein = place.extract(product).translate(cds.qualifiers["transl_table"][0])
        self.assertEqual(protein.rstrip("*"), cds.qualifiers["translation"][0])
        self.assertEqual(to_source(place, rna), cds.location)

    def test_random_recipes(self):
        """Compare with a note of where each letter came from."""
        rng = random.Random(8)
        reused = 0
        for _ in range(300):
            sources = {n: Seq("".join(rng.choices("ACGT", k=30))) for n in "AB"}
            sources["new"] = Seq("TT")  # letters to insert

            def pick(names, count, sources=sources):
                parts = []
                for _ in range(count):
                    name = rng.choice(names)
                    size = len(sources[name])
                    start = rng.randrange(size)
                    end = min(size, start + rng.randint(1, 9))
                    strand = rng.choice((1, -1, None))
                    ref = None if name == "product" else name
                    parts.append(SimpleLocation(start, end, strand, ref=ref))
                return parts[0] if count == 1 else CompoundLocation(parts)

            one = pick(["A", "B", "new"], 4)
            sources["product"] = first = one.extract("", references=sources)
            two = pick(["product", "product", "new"], 3)
            second = two.extract(first, references=sources)
            both = to_source(two, one)
            self.assertEqual(both.extract("", references=sources), second)
            sources["product"] = second
            place = pick(["product"], rng.randint(1, 2))
            self.assertEqual(
                to_source(place, both).extract("", references=sources),
                place.extract(second),
            )

            # And back: letter n of the query is at k in the product, on a strand
            def list_letters(location):
                return [(p.ref, i, p.strand or 1) for p in location.parts for i in p]

            query = pick(["A", "B"], rng.randint(1, 2))
            found = {
                (n, k): strand * other
                for n, (ref, i, strand) in enumerate(list_letters(query))
                for k, (name, j, other) in enumerate(list_letters(both))
                if (ref, i) == (name, j)
            }
            # Follow each run of letters to its end
            runs = []
            for (n, k), strand in sorted(found.items()):
                if found.get((n - 1, k - strand)) != strand:
                    run = []
                    while found.get((n + len(run), k + strand * len(run))) == strand:
                        run.append(k + strand * len(run))
                    runs.append((n, run))
            spots = to_product(query, both)
            self.assertCountEqual([list(spot) for spot in spots], [r for _, r in runs])
            letters = str(query.extract("", references=sources))
            for (n, _), spot in zip(runs, spots):
                self.assertIn((n, list(spot)), runs)
                self.assertEqual(spot.extract(second), letters[n : n + len(spot)])
            reused += len({n for n, _ in found}) < len(found)
        self.assertGreater(reused, 10)

    def test_copies_side_by_side(self):
        """Two copies of a piece are two places, though they touch."""
        piece = SimpleLocation(2, 6, 1, ref="A")
        recipe = CompoundLocation([piece, piece])
        places = to_product(piece, recipe)
        self.assertEqual([(p.start, p.end) for p in places], [(0, 4), (4, 8)])

    def test_references(self):
        """The database is kept, and an empty name is the product itself."""
        recipe = CompoundLocation(
            [SimpleLocation(0, 3, 1, "A", "one"), SimpleLocation(3, 6, 1, "A", "two")]
        )
        place = to_source(SimpleLocation(0, 6, 1, ref=""), recipe)
        self.assertEqual(place, recipe)
        self.assertEqual([part.ref_db for part in place.parts], ["one", "two"])

    def test_order_of_places(self):
        """Places are in the order of the location, not of the product."""
        recipe = CompoundLocation([SimpleLocation(4, 6, 1), SimpleLocation(1, 3, 1)])
        for strand, expected in (
            (1, ["[2:4](+)", "[0:2](+)"]),
            (-1, ["[0:2](-)", "[2:4](-)"]),
        ):
            with self.subTest(strand=strand):
                places = to_product(SimpleLocation(0, 6, strand), recipe)
                self.assertEqual([str(place) for place in places], expected)

    def test_not_in_the_product(self):
        recipe = SimpleLocation(5, 10, 1, ref="A")
        for start, end in ((0, 6), (5, 8), (2, 2)):
            with self.subTest(start=start, end=end):
                with self.assertRaisesRegex(ValueError, "not in the product"):
                    to_source(SimpleLocation(start, end, 1), recipe)
        self.assertEqual(to_product(SimpleLocation(5, 10, 1), recipe), [])


class RankReadingsTests(unittest.TestCase):
    # UniProt P54361, OAZ_DROME
    fly_antizyme = (
        "MPSNMNNKLDPVFSSGFVRREFNDSGIADGKLRTISTSSCATTMSSESYRISLGVGPLWWSDVPVH"
        "HRTDHDRASLLTGYSRKSSVDSAGGSLYEASSRASSLSSSQSDCSDLESQPDIHSLCSDDDCQEVL"
        "RQILQHDQPVQITIKLHVTEDQYTNWNTILNPVNNLLYVALPKDLPPAGSKQTFISLLEFAEEKLE"
        "VDGIVMVMPKDQPDRARLIEAFLFMGFEPLSRKAPQAPPAAINDNENYYFLYSIEE"
    )

    @classmethod
    def setUpClass(cls):
        cls.aligner = PairwiseAligner(scoring="blastp")
        path = support.DATA / "GenBank" / "recoded_genes.gb"
        record = next(SeqIO.parse(path, "genbank"))
        cls.antizyme = record.seq
        cls.published = record.features[0].qualifiers["translation"][0]

    def brute_force(self, code, sequence, jumps):
        """Return the number of jumps in every reading."""
        found = {}

        def extend(position, codons, count):
            if codons and codons[-1].residue == "*":
                if position == len(sequence):
                    found[tuple(codons)] = count
                return
            for length in (0, *(jumps if codons else ())):
                start = position + length
                if not 0 <= start < len(sequence):
                    continue
                choices = {
                    (len(codon), residue)
                    for codon, residue in code.extra.items()
                    if sequence.startswith(codon, start)
                }
                triplet = sequence[start : start + 3]
                if len(triplet) == 3:
                    choices.add((3, str(Seq(triplet).translate())))
                for size, residue in choices:
                    end = start + size
                    if end <= position:
                        continue
                    if residue == "*" and end != len(sequence):
                        continue
                    codon = Codon(start, end, residue)
                    extend(end, [*codons, codon], count + (length != 0))

        extend(0, [], 0)
        return found

    def check(self, code, sequence, protein, jumps):
        expected = {
            codons: -5 * count
            - 3
            * sum(
                code.extra.get(sequence[c.start : c.end]) == c.residue for c in codons
            )
            + self.aligner.score("".join(c.residue for c in codons[:-1]), protein)
            for codons, count in self.brute_force(code, sequence, jumps).items()
            if len(codons) > 1
        }
        ranked = list(
            code.rank_readings(sequence, protein, jumps, jump_score=-5, extra_score=-3)
        )
        scores = [score for score, _ in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual({r.codons: score for score, r in ranked}, expected)
        self.assertEqual(len(ranked), len(expected))
        return len(expected)

    def test_against_brute_force(self):
        """Every reading is found, in order, with the score of PairwiseAligner."""
        rng = random.Random(3)
        parts = ["AGGA", "CT", "GCA", "ACC", "TGG", "GAT", "G", "C"]
        for extra in ({"AGGA": "S"}, {"CT": "T"}, {"AGGA": "S", "TGG": "Q"}):
            code = GeneticCode(1, extra)
            for jumps, length in (
                ((), 10),
                ((1, -1), 3),
                ((5, -2), 3),
            ):
                count = 0
                for _ in range(30):
                    sequence = "".join(rng.choices(parts, k=length)) + "TGA"
                    protein = "".join(rng.choices("SRTLAPWDQGJXU", k=rng.randint(1, 9)))
                    count += self.check(code, sequence, protein, jumps)
                self.assertGreater(count, 10)

    def test_find_real_frameshift(self):
        """The fly protein, 29% identical, shows where the human ribosome slips."""
        ranked = GeneticCode(1).rank_readings(
            self.antizyme, self.fly_antizyme, jumps=(1, -1)
        )
        first, second = itertools.islice(ranked, 2)
        self.assertEqual(first.reading.jumps, (Jump(204, 205),))
        self.assertEqual(first.reading.protein, self.published + "*")
        self.assertGreaterEqual(first.score - second.score, 5)
        self.assertEqual(
            GeneticCode(1).decode(self.antizyme, first.reading.jumps), first.reading
        )

    def test_no_reading(self):
        """Without a jump there is a stop codon in the way."""
        ranked = GeneticCode(1).rank_readings(self.antizyme, self.fly_antizyme)
        self.assertEqual(list(ranked), [])
        self.assertEqual(list(GeneticCode(1).rank_readings("", "MK")), [])

    def test_extra_score(self):
        """The extra codon is only used if it helps by more than it costs."""
        code = GeneticCode(1, extra={"AGG": "S"})
        for score, protein in ((0, "MSK"), (-4, "MSK"), (-6, "MRK")):
            with self.subTest(score=score):
                ranked = code.rank_readings("ATGAGGAAATAA", "MSK", extra_score=score)
                self.assertEqual(next(ranked).reading.protein, protein + "*")

    def test_shuffled_scores(self):
        """Fly antizyme scores far better than its shuffled copies."""
        code = GeneticCode(1)
        args = (self.antizyme, self.fly_antizyme)
        first = next(code.rank_readings(*args, jumps=(1, -1)))
        chance = code.shuffled_scores(*args, count=20, seed=1, jumps=(1, -1))
        self.assertEqual(len(chance), 20)
        self.assertGreater(first.score, max(chance) + 50)
        again = code.shuffled_scores(*args, count=20, seed=1, jumps=iter((1, -1)))
        self.assertEqual(again, chance)
        self.assertEqual(code.shuffled_scores(*args, count=5), [])  # no reading

    def test_selenocysteine_is_scored_as_cysteine(self):
        code = GeneticCode(1, extra={"TGA": "U"})
        for protein in ("MCK", "MUK", "muk*"):
            with self.subTest(protein=protein):
                (ranked,) = code.rank_readings("ATGTGAAAATAA", protein)
                self.assertEqual(ranked.score, 5 + 9 + 5)
                self.assertEqual(ranked.reading.protein, "MUK*")

    def test_unused_short_codon(self):
        """It does not stop a jump back before a longer codon."""
        code = GeneticCode(1, extra={"C": "A"})
        first = next(code.rank_readings("ATGTTTAA", "MF", jumps=(-1,)))
        self.assertEqual(first.reading.protein, "MF*")
        self.assertEqual(first.reading.jumps, (Jump(6, 5),))

    def test_substitution_matrix(self):
        """This matrix has no J or U, which only matters if they are used."""
        # Neither of these is in a complete reading
        code = GeneticCode(1, extra={"GTA": "U", "TG": "U"})
        (ranked,) = code.rank_readings("ATGTAA", "M", substitution_matrix="DAYHOFF")
        self.assertAlmostEqual(ranked.score, 0.6)
        matrix = Array(("AA", "M", "C"), dims=2)
        matrix["M", "M"] = 7
        (ranked,) = code.rank_readings("ATGTAA", "M", substitution_matrix=matrix)
        self.assertEqual(ranked.score, 7)

    def test_bad_arguments(self):
        code = GeneticCode(1)
        for protein, jumps in (
            ("", ()),
            ("M*K", ()),
            ("M-K", ()),
            ("M**", ()),
            ("M\u00df", ()),  # this is SS in upper case
            (">id\nMK", ()),
            ("MK", (0,)),
        ):
            with self.subTest(protein=protein, jumps=jumps):
                with self.assertRaises(ValueError):
                    next(code.rank_readings("ATGCTAAATAA", protein, jumps))
                with self.assertRaises(ValueError):
                    code.shuffled_scores("ATGCTAAATAA", protein, jumps=jumps)
        with self.assertRaisesRegex(ValueError, "finite"):
            inf = float("inf")
            next(code.rank_readings("ATGTAA", "M", extend_gap_score=-inf))


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
