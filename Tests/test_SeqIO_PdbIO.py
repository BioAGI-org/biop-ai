# Copyright 2012 by Eric Talevich.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.
"""Tests for SeqIO PdbIO module."""

import io
import unittest
import warnings
from io import StringIO

try:
    import numpy as np
    from numpy import dot  # Missing on PyPy's micronumpy

    del dot
    # We don't need this (?) but Bio.PDB imports it automatically :(
    from numpy.linalg import det  # Missing in PyPy 2.0 numpypy
    from numpy.linalg import svd  # Missing in PyPy 2.0 numpypy
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install NumPy if you want to use PDB formats with SeqIO."
    ) from None

import support

from Bio import BiopythonDeprecationWarning
from Bio import BiopythonParserWarning
from Bio import SeqIO
from Bio.PDB.PDBExceptions import PDBConstructionWarning
from Bio.SeqIO.PdbIO import CifSeqresIterator

DNA_RESIDUES = (
    "DC",
    "DG",
    "DC",
    "DG",
    "DA",
    "DA",
    "DT",
    "DT",
    "DC",
    "DG",
    "DC",
    "DG",
)
DNA_SEQUENCE = "CGCGAATTCGCG"
RNA_RESIDUES = ("A", "C", "G", "U")
STANDARD_RESIDUE_NAMES = {
    "DA",
    "DC",
    "DG",
    "DT",
    "A",
    "C",
    "G",
    "U",
    "ALA",
    "GLY",
}
# CBR is in Bio.Data.PDBData, as a modified C. XNA is not, so is unrecognised.
MODIFIED_NUCLEOTIDES = {"CBR", "XNA"}


def _atom_rows(residues, missing, ligands):
    """Yield the minimal atoms of a chain, then of its free ligands.

    The atoms of a chain are 1 Angstrom apart along x, so if a residue has O3'
    then it is bonded to the P of the next. Each ligand is far from the rest.
    """
    serial = 0
    chain = [(pos, name, 0.0) for pos, name in enumerate(residues, 1)]
    free = [(100 + i, name, 50.0 * i) for i, name in enumerate(ligands, 1)]
    for position, residue, y in chain + free:
        if position in missing:
            continue
        atoms = (("P", "P"),)
        if y or residue in MODIFIED_NUCLEOTIDES:
            atoms = (("P", "P"), ("C1'", "C"), ("O3'", "O"))
        record_type = "HETATM"
        if not y and residue in STANDARD_RESIDUE_NAMES:
            record_type = "ATOM"
        for atom_name, element in atoms:
            serial += 1
            yield record_type, serial, element, atom_name, residue, position, y


def _pdb_text(residues, missing=(), ligands=()):
    """Build a minimal PDB entry."""
    lines = ["HEADER    NUCLEIC ACID".ljust(62) + "6BNA\n"]
    lines.append(f"SEQRES   1 A {len(residues):4d}  {' '.join(residues)}\n")
    for row in _atom_rows(residues, missing, ligands):
        record_type, serial, element, atom_name, residue, position, y = row
        lines.append(
            f"{record_type:<6}{serial:5d} {atom_name:<4} {residue:>3} "
            f"A{position:4d}    {serial:8.3f}{y:8.3f}{0.0:8.3f}"
            f"{1.0:6.2f}{20.0:6.2f}          {element:>2}\n"
        )
    return "".join(lines)


def _cif_text(residues, missing=(), ligands=()):
    """Build a minimal mmCIF entry containing sequence and atom records."""
    lines = [
        "data_6BNA\n",
        "_entry.id 6BNA\n",
        "_exptl.entry_id 6BNA\n",
        "loop_\n",
        "_pdbx_poly_seq_scheme.asym_id\n",
        "_pdbx_poly_seq_scheme.mon_id\n",
    ]
    lines.extend(f"A {residue}\n" for residue in residues)
    lines.extend(
        [
            "#\n",
            "loop_\n",
            "_atom_site.group_PDB\n",
            "_atom_site.id\n",
            "_atom_site.type_symbol\n",
            "_atom_site.label_atom_id\n",
            "_atom_site.label_alt_id\n",
            "_atom_site.label_comp_id\n",
            "_atom_site.label_asym_id\n",
            "_atom_site.label_entity_id\n",
            "_atom_site.label_seq_id\n",
            "_atom_site.pdbx_PDB_ins_code\n",
            "_atom_site.Cartn_x\n",
            "_atom_site.Cartn_y\n",
            "_atom_site.Cartn_z\n",
            "_atom_site.occupancy\n",
            "_atom_site.B_iso_or_equiv\n",
            "_atom_site.auth_seq_id\n",
            "_atom_site.auth_asym_id\n",
            "_atom_site.auth_comp_id\n",
            "_atom_site.auth_atom_id\n",
            "_atom_site.pdbx_PDB_model_num\n",
        ]
    )
    for row in _atom_rows(residues, missing, ligands):
        record_type, serial, element, atom_name, residue, position, y = row
        lines.append(
            f"{record_type} {serial} {element} {atom_name} . {residue} "
            f"A 1 {position} ? {serial}.0 {y} 0.0 1.0 20.0 "
            f"{position} A {residue} {atom_name} 1\n"
        )
    lines.append("#\n")
    return "".join(lines)


def SeqresTestGenerator(extension, parser):
    """Test factory for tests reading SEQRES (or similar) records.

    This is a factory returning a parameterised superclass for tests reading
    sequences from the sequence records of structure files.

    Arguments:
        extension:
            The extension of the files to read from the ``PDB`` directory (e.g.
            ``pdb`` or ``cif``).
        parser:
            The name of the SeqIO parser to use (e.g. ``pdb-atom``).

    """

    class SeqresTests(unittest.TestCase):
        """Use "parser" to parse sequence records from a structure file.

        Args:
            parser (str): Name of the parser used by SeqIO.
            extension (str): Extension of the files to parse.

        """

        def test_seqres_parse(self):
            """Parse a multi-chain PDB by SEQRES entries.

            Reference:
            http://www.rcsb.org/pdb/files/fasta.txt?structureIdList=2BEG
            """
            chains = list(
                SeqIO.parse(support.DATA / "PDB" / f"2BEG.{extension}", parser)
            )
            self.assertEqual(len(chains), 5)
            actual_seq = "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA"
            for chain, chn_id in zip(chains, "ABCDE"):
                self.assertEqual(chain.id, "2BEG:" + chn_id)
                self.assertEqual(chain.annotations["chain"], chn_id)
                self.assertEqual(chain.annotations["molecule_type"], "protein")
                self.assertEqual(chain.seq, actual_seq)

        def test_seqres_read(self):
            """Read a single-chain structure by sequence entries.

            Reference:
            http://www.rcsb.org/pdb/files/fasta.txt?structureIdList=1A8O
            """
            chain = SeqIO.read(support.DATA / "PDB" / f"1A8O.{extension}", parser)
            self.assertEqual(chain.id, "1A8O:A")
            self.assertEqual(chain.annotations["chain"], "A")
            self.assertEqual(chain.annotations["molecule_type"], "protein")
            self.assertEqual(
                chain.seq,
                "MDIRQGPKEPFRDYVDRFYKTLRAEQASQEVKNWMTETLLVQNANPD"
                "CKTILKALGPGATLEEMMTACQG",
            )

        def test_seqres_missing(self):
            """Parse a PDB with no SEQRES entries."""
            chains = list(
                SeqIO.parse(support.DATA / "PDB" / f"a_structure.{extension}", parser)
            )
            self.assertEqual(len(chains), 0)

    return SeqresTests


class TestPdbSeqres(SeqresTestGenerator("pdb", "pdb-seqres")):
    """Test pdb-seqres SeqIO driver."""


class TestCifSeqres(SeqresTestGenerator("cif", "cif-seqres")):
    """Test cif-seqres SeqIO driver."""


class TestCifSeqresChainIds(unittest.TestCase):
    """Test the choice between label and author chain ids in cif-seqres."""

    def chains(self, records):
        return [record.annotations["chain"] for record in records]

    def test_default_warns_when_ids_differ(self):
        """Keep the label ids by default, but warn if they are not author ids."""
        # 4ZHL: label chain A is author chain U, label chain B is author chain P
        with self.assertWarns(BiopythonDeprecationWarning):
            records = list(SeqIO.parse(support.DATA / "PDB" / "4ZHL.cif", "cif-seqres"))
        self.assertEqual(self.chains(records), ["A", "B"])

    def test_warning_names_caller(self):
        """Report the warning at the caller's line, however it was called."""
        path = support.DATA / "PDB" / "1A7G.cif"
        with self.assertWarns(BiopythonDeprecationWarning) as direct:
            CifSeqresIterator(path)
        with self.assertWarns(BiopythonDeprecationWarning) as parsed:
            SeqIO.parse(path, "cif-seqres")
        with self.assertWarns(BiopythonDeprecationWarning) as read:
            SeqIO.read(path, "cif-seqres")
        for context in (direct, parsed, read):
            self.assertEqual(context.filename, __file__)

    def test_default_silent_when_ids_agree(self):
        """Do not warn if the label and author ids are the same."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", BiopythonDeprecationWarning)
            records = list(SeqIO.parse(support.DATA / "PDB" / "2BEG.cif", "cif-seqres"))
        self.assertEqual(self.chains(records), ["A", "B", "C", "D", "E"])

    def test_auth_chains(self):
        """Name chains by author id with auth_chains=True, like cif-atom."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", BiopythonDeprecationWarning)
            records = list(
                CifSeqresIterator(support.DATA / "PDB" / "4ZHL.cif", auth_chains=True)
            )
        self.assertEqual([r.id for r in records], ["4ZHL:P", "4ZHL:U"])
        self.assertEqual(self.chains(records), ["P", "U"])
        self.assertEqual(records[0].seq, "CPAYSRYIGC")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PDBConstructionWarning)
            atom_records = list(
                SeqIO.parse(support.DATA / "PDB" / "4ZHL.cif", "cif-atom")
            )
        self.assertEqual(self.chains(atom_records), ["P", "U"])

    def test_label_chains(self):
        """Name chains by label id without a warning with auth_chains=False."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", BiopythonDeprecationWarning)
            records = list(
                CifSeqresIterator(support.DATA / "PDB" / "4ZHL.cif", auth_chains=False)
            )
        self.assertEqual([r.id for r in records], ["4ZHL:A", "4ZHL:B"])
        self.assertEqual(self.chains(records), ["A", "B"])
        self.assertEqual(records[1].seq, "CPAYSRYIGC")

    def test_dbxrefs_follow_chain(self):
        """Attach each cross-reference to the chain it belongs to."""
        # 1LCD: the LacI protein is author chain A but label chain C, and its
        # _struct_ref_seq entry names it by the author id.
        laci = ["UNP:P03023", "UNP:LACI_ECOLI"]
        records = list(
            CifSeqresIterator(support.DATA / "PDB" / "1LCD.cif", auth_chains=False)
        )
        self.assertEqual([r.dbxrefs == laci for r in records], [False, False, True])
        self.assertTrue(records[2].seq.startswith("MKPVTLYDVAEY"))
        records = list(
            CifSeqresIterator(support.DATA / "PDB" / "1LCD.cif", auth_chains=True)
        )
        self.assertEqual([r.dbxrefs == laci for r in records], [True, False, False])
        # With author ids, the records match those read from the PDB file
        pdb_records = list(SeqIO.parse(support.DATA / "PDB" / "1LCD.pdb", "pdb-seqres"))
        for record, pdb_record in zip(records, pdb_records, strict=True):
            self.assertEqual(record.id, pdb_record.id)
            self.assertEqual(record.annotations, pdb_record.annotations)
            self.assertEqual(record.seq, pdb_record.seq)
            self.assertEqual(record.dbxrefs, pdb_record.dbxrefs)

    def test_no_author_ids(self):
        """Fall back to the label ids where the file has no author ids."""
        no_column = (
            "data_TEST\n"
            "loop_\n"
            "_pdbx_poly_seq_scheme.asym_id\n"
            "_pdbx_poly_seq_scheme.mon_id\n"
            "A MET\n"
            "A ALA\n"
            "B GLY\n"
        )
        null_values = (
            "data_TEST\n"
            "loop_\n"
            "_pdbx_poly_seq_scheme.asym_id\n"
            "_pdbx_poly_seq_scheme.mon_id\n"
            "_pdbx_poly_seq_scheme.pdb_strand_id\n"
            "A MET ?\n"
            "A ALA ?\n"
            "B GLY .\n"
        )
        for data in (no_column, null_values):
            for auth_chains in (None, True, False):
                with warnings.catch_warnings():
                    warnings.simplefilter("error", BiopythonDeprecationWarning)
                    records = list(CifSeqresIterator(StringIO(data), auth_chains))
                self.assertEqual(self.chains(records), ["A", "B"])
                self.assertEqual([r.seq for r in records], ["MA", "G"])


def AtomTestGenerator(extension, parser):
    """Test factory for tests reading ATOM (or similar) records.

    See SeqresTestGenerator for more information.
    """

    class AtomTests(unittest.TestCase):
        def test_atom_parse(self):
            """Parse a multi-chain structure by ATOM entries.

            Reference:
            http://www.rcsb.org/pdb/files/fasta.txt?structureIdList=2BEG
            """
            chains = list(
                SeqIO.parse(support.DATA / "PDB" / f"2BEG.{extension}", parser)
            )
            self.assertEqual(len(chains), 5)
            actual_seq = "LVFFAEDVGSNKGAIIGLMVGGVVIA"
            for chain, chn_id in zip(chains, "ABCDE"):
                self.assertEqual(chain.id, "2BEG:" + chn_id)
                self.assertEqual(chain.annotations["chain"], chn_id)
                self.assertEqual(chain.annotations["model"], 0)
                self.assertEqual(chain.annotations["molecule_type"], "protein")
                self.assertEqual(chain.seq, actual_seq)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", PDBConstructionWarning)
                chains = list(
                    SeqIO.parse(support.DATA / "PDB" / f"2XHE.{extension}", parser)
                )
            actual_seq = (
                "DRLSRLRQMAAENQXXXXXXXXXXXXXXXXXXXXXXXPEPFMADFFNRVK"
                "RIRDNIEDIEQAIEQVAQLHTESLVAVSKEDRDRLNEKLQDTMARISALG"
                "NKIRADLKQIEKENKRAQQEGTFEDGTVSTDLRIRQSQHSSLSRKFVKVM"
                "TRYNDVQAENKRRYGENVARQCRVVEPSLSDDAIQKVIEHGXXXXXXXXX"
                "XXXXXXXXNEIRDRHKDIQQLERSLLELHEMFTDMSTLVASQGEMIDRIE"
                "FSVEQSHNYV"
            )
            self.assertEqual(chains[1].seq, actual_seq)

        def test_atom_read(self):
            """Read a single-chain structure by ATOM entries.

            Reference:
            http://www.rcsb.org/pdb/files/fasta.txt?structureIdList=1A8O
            """
            chain = SeqIO.read(support.DATA / "PDB" / f"1A8O.{extension}", parser)
            self.assertEqual(chain.id, "1A8O:A")
            self.assertEqual(chain.annotations["chain"], "A")
            self.assertEqual(chain.annotations["model"], 0)
            self.assertEqual(chain.annotations["molecule_type"], "protein")
            self.assertEqual(
                chain.seq,
                "MDIRQGPKEPFRDYVDRFYKTLRAEQASQEVKNWMTETLLVQNANPDCKTIL"
                "KALGPGATLEEMMTACQG",
            )

    return AtomTests


class TestPdbAtom(AtomTestGenerator("pdb", "pdb-atom")):
    """Test pdb-atom SeqIO driver."""

    def test_atom_noheader(self):
        """Parse a PDB with no HEADER line."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PDBConstructionWarning)
            warnings.simplefilter("ignore", BiopythonParserWarning)
            chains = list(SeqIO.parse(support.DATA / "PDB" / "1LCD.pdb", "pdb-atom"))

        self.assertEqual(len(chains), 3)
        self.assertEqual(
            chains[0].seq, "MKPVTLYDVAEYAGVSYQTVSRVVNQASHVSAKTREKVEAAMAELNYIPNR"
        )
        self.assertEqual(chains[0].annotations["molecule_type"], "protein")
        self.assertEqual(chains[1].seq, "AATTGTGAGCG")
        self.assertEqual(chains[1].annotations["molecule_type"], "DNA")
        self.assertEqual(chains[2].seq, "CGCTCACAATT")
        self.assertEqual(chains[2].annotations["molecule_type"], "DNA")

    def test_atom_read_noheader(self):
        """Read a single-chain PDB without a header by ATOM entries."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PDBConstructionWarning)
            warnings.simplefilter("ignore", BiopythonParserWarning)
            chain = SeqIO.read(support.DATA / "PDB" / "a_structure.pdb", "pdb-atom")
        self.assertEqual(chain.id, "????:A")
        self.assertEqual(chain.annotations["chain"], "A")
        self.assertEqual(chain.seq, "Q")

    def test_atom_with_insertion(self):
        """Read a PDB with residue insertion code."""
        chain = SeqIO.read(support.DATA / "PDB" / "2n0n_M1.pdb", "pdb-atom")
        self.assertEqual(chain.seq, "HAEGKFTSEF")


class TestCifAtom(AtomTestGenerator("cif", "cif-atom")):
    """Test cif-atom SeqIO driver."""

    def test_atom_read_noheader(self):
        """Read a single-chain CIF without a header by ATOM entries."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PDBConstructionWarning)
            warnings.simplefilter("ignore", BiopythonParserWarning)
            chain = SeqIO.read(support.DATA / "PDB" / "a_structure.cif", "cif-atom")
        self.assertEqual(chain.id, "????:A")
        self.assertEqual(chain.annotations["chain"], "A")
        self.assertEqual(
            chain.seq,
            "MDIRQGPKEPFRDYVDRFYKTLRAEQASQEVKNWMTETLLVQNANPDCKTILKALGPGATLEEMMTACQG",
        )

    @staticmethod
    def parse_ca_atoms(*resseqs):
        """Parse one alanine CA atom per residue number, all in chain A."""
        lines = [
            "data_GAP",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.pdbx_PDB_model_num",
        ]
        for serial, resseq in enumerate(resseqs, 1):
            lines.append(f"ATOM {serial} C CA . ALA A A {resseq} ? 0 0 0 1 0 1")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", BiopythonParserWarning)
            return list(SeqIO.parse(StringIO("\n".join(lines) + "\n"), "cif-atom"))

    def test_atom_gap_padding_limit(self):
        """Reject residue numbering that would pad a chain with over 100,000 X."""
        for resseqs in (
            # One gap of 100,001 missing residues, 2 to 100,002.
            (1, 100_003),
            # Two gaps of 59,999, each under the limit, 119,998 in all.
            (1, 60_001, 120_001),
            # Too big to repeat "X" at all: OverflowError before the fix.
            (1, 10**20),
        ):
            with self.subTest(resseqs=resseqs):
                with self.assertRaisesRegex(
                    ValueError,
                    rf"chain 'A' jump from {resseqs[-2]} to {resseqs[-1]}.*"
                    r"more than the 100000 ",
                ):
                    self.parse_ca_atoms(*resseqs)

    def test_atom_gap_padding_at_limit(self):
        """Pad a chain with up to 100,000 X, in one gap or in several."""
        (record,) = self.parse_ca_atoms(1, 100_002)
        self.assertEqual(record.seq, "A" + "X" * 100_000 + "A")
        (record,) = self.parse_ca_atoms(1, 50_002, 100_003)
        self.assertEqual(record.seq, "A" + "X" * 50_000 + "A" + "X" * 50_000 + "A")


class TestNucleotideRecords(unittest.TestCase):
    """Test DNA and RNA handling across PDB and mmCIF iterators."""

    def test_dna_seqres_and_atom(self):
        entries = (
            ("pdb", _pdb_text(DNA_RESIDUES)),
            ("cif", _cif_text(DNA_RESIDUES)),
        )
        for extension, text in entries:
            for parser in (extension + "-seqres", extension + "-atom"):
                with self.subTest(format=parser):
                    records = list(SeqIO.parse(io.StringIO(text), parser))
                    self.assertEqual(len(records), 1)
                    self.assertEqual(str(records[0].seq), DNA_SEQUENCE)
                    self.assertEqual(records[0].annotations["molecule_type"], "DNA")

    def test_rna_seqres_and_atom(self):
        entries = (
            ("pdb", _pdb_text(RNA_RESIDUES)),
            ("cif", _cif_text(RNA_RESIDUES)),
        )
        for extension, text in entries:
            for parser in (extension + "-seqres", extension + "-atom"):
                with self.subTest(format=parser):
                    records = list(SeqIO.parse(io.StringIO(text), parser))
                    self.assertEqual(len(records), 1)
                    self.assertEqual(str(records[0].seq), "ACGU")
                    self.assertEqual(records[0].annotations["molecule_type"], "RNA")

    def test_unknown_seqres_residue(self):
        for parser, text in (
            ("pdb-seqres", _pdb_text(("ALA", "UNK"))),
            ("cif-seqres", _cif_text(("ALA", "UNK"))),
        ):
            with self.subTest(format=parser):
                record = SeqIO.read(io.StringIO(text), parser)
                self.assertEqual(str(record.seq), "AX")
                self.assertEqual(record.annotations["molecule_type"], "protein")

    def check(
        self, sequence, molecule_type, residues, suffixes=("seqres", "atom"), **k
    ):
        """Check the one record read from residues, in PDB and mmCIF format."""
        for extension, text_factory in (("pdb", _pdb_text), ("cif", _cif_text)):
            for suffix in suffixes:
                with self.subTest(format=f"{extension}-{suffix}"):
                    record = SeqIO.read(
                        io.StringIO(text_factory(residues, **k)),
                        f"{extension}-{suffix}",
                    )
                    self.assertEqual(record.seq, sequence)
                    self.assertEqual(record.annotations["molecule_type"], molecule_type)
                    self.assertEqual(record.annotations["chain"], "A")

    def test_modified_atom_residue_and_missing_position(self):
        self.check("ACC", "DNA", ("DA", "CBR", "DC"))
        self.check("ANC", "DNA", ("DA", "XNA", "DC"))
        self.check("ANG", "DNA", ("DA", "DC", "DG"), ("atom",), missing=(2,))
        self.check("ANNU", "RNA", ("A", "C", "G", "U"), ("atom",), missing=(2, 3))
        self.check("AXG", "protein", ("ALA", "GLY", "GLY"), ("atom",), missing=(2,))

    def test_modified_residue_at_chain_end(self):
        """The bond may be to either neighbour."""
        self.check("CAC", "DNA", ("CBR", "DA", "DC"))
        self.check("CC", "DNA", ("CBR", "CBR"))

    def test_unknown_nucleotide(self):
        self.check("NN", "DNA", ("DN", "DN"), ("seqres",))
        self.check("NN", "RNA", ("N", "N"), ("seqres",))

    def test_ligands(self):
        """A free ligand is not in a nucleic acid, nor changes a chain's type."""
        # As in 3DIL (free lysine) and 3NPQ, with nucleotides as well. FMN has
        # the backbone atom names of a nucleotide.
        ligands = ("LYS", "FMN", "ADP", "CBR")
        self.check("ACGU", "RNA", RNA_RESIDUES, ligands=ligands)
        self.check("CGCGAATTCGCG", "DNA", DNA_RESIDUES, ligands=ligands)
        self.check("AG", "protein", ("ALA", "GLY"), ligands=ligands[1:])
        self.check("A", "protein", ("ALA",), ligands=ligands[1:])
        # More free amino acids than nucleotides
        self.check("AC", "RNA", ("A", "C"), ligands=("LYS",) * 5)

    def test_phosphate_at_chain_end(self):
        """A phosphate bonded to the last nucleotide is not one itself."""
        text = _pdb_text(("DA", "CBR", "CBR"))
        text += (
            "HETATM   99 P    PO4 A 101       8.000   0.000   0.000"
            "  1.00 20.00           P\n"
        )
        record = SeqIO.read(io.StringIO(text), "pdb-atom")
        self.assertEqual(record.seq, "ACC")

    def test_unrecognised_nucleotides_in_the_majority(self):
        """Nucleotides that are bonded count, even if they are read as N."""
        self.check("NN", "DNA", ("XNA", "XNA"), ("atom",))
        self.check("ANN", "DNA", ("DA", "XNA", "XNA", "ALA", "GLY"), ("atom",))

    def test_unrecognised_residue_not_in_protein(self):
        self.check("AXG", "protein", ("ALA", "XXX", "GLY"))
        self.check("AG", "protein", ("ALA", "GLY", "XXX"), ("atom",))
        self.check("AGX", "protein", ("ALA", "GLY", "XXX"), ("seqres",))

    def test_mixed_protein_and_nucleic_acid(self):
        """The more common kind of residue wins, and protein wins a tie."""
        self.check("XA", "protein", ("DA", "ALA"), ("seqres",))
        self.check("A", "protein", ("DA", "ALA"), ("atom",))
        self.check("ANC", "DNA", ("DA", "ALA", "DC"))

    def test_dna_rna_hybrid(self):
        """The more common sugar wins, and DNA wins a tie, as for 100D."""
        self.check("AA", "DNA", ("DA", "A"))
        self.check("CCGG", "DNA", ("C", "DC", "DG", "DG"))
        self.check("CTGU", "RNA", ("C", "DT", "G", "U"))

    def test_old_nucleotide_names(self):
        """Before PDB format version 3 only thymidine's name shows it is DNA."""
        self.check("CGAT", "DNA", ("C", "G", "A", "T"), ("seqres",))
        self.check("TUUU", "RNA", ("T", "U", "U", "U"), ("seqres",))
        self.check("GCUU", "RNA", ("OMG", "OMC", "PSU", "5MU"), ("seqres",))


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
