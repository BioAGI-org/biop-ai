# Copyright (C) 2002, Thomas Hamelryck (thamelry@binf.ku.dk)
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Parser for PDB files."""

import warnings
from threading import RLock

import numpy as np

from Bio.File import as_handle
from Bio.PDB.parse_pdb_header import _parse_pdb_header_list
from Bio.PDB.PDBExceptions import PDBConstructionException
from Bio.PDB.PDBExceptions import PDBConstructionWarning
from Bio.PDB.StructureBuilder import StructureBuilder

# If PDB spec says "COLUMNS 18-20" this means line[17:20]


class PDBParser:
    """Parse a PDB file and return a Structure object.

    Concurrent calls to get_structure on one parser are serialized because
    they share a structure builder. Use a separate parser and builder per
    thread to parse files in parallel. The header and trailer getters refer
    to the most recent parse. Use the returned structure's header to get
    metadata for a specific file.
    """

    # Used by subclasses which do not call PDBParser.__init__
    _lock = RLock()

    def __init__(
        self,
        PERMISSIVE=True,
        get_header=False,
        structure_builder=None,
        QUIET=False,
        is_pqr=False,
    ):
        """Create a PDBParser object.

        The PDB parser call a number of standard methods in an aggregated
        StructureBuilder object. Normally this object is instantiated by the
        PDBParser object itself, but if the user provides his/her own
        StructureBuilder object, the latter is used instead.

        Arguments:
         - PERMISSIVE - Evaluated as a Boolean. If false, exceptions in
           constructing the SMCRA data structure are fatal. If true (DEFAULT),
           the exceptions are caught, but some residues or atoms will be missing.
           THESE EXCEPTIONS ARE DUE TO PROBLEMS IN THE PDB FILE!.
         - get_header - unused argument kept for historical compatibility.
         - structure_builder - an optional user implemented StructureBuilder class.
         - QUIET - Evaluated as a Boolean. If true, warnings issued in constructing
           the SMCRA data will be suppressed. If false (DEFAULT), they will be shown.
           These warnings might be indicative of problems in the PDB file!
         - is_pqr - Evaluated as a Boolean. Specifies the type of file to be parsed.
           If false (DEFAULT) a .pdb file format is assumed. Set it to true if you
           want to parse a .pqr file instead.

        """
        # get_header is not used but is left in for API compatibility
        if structure_builder is not None:
            self.structure_builder = structure_builder
        else:
            self.structure_builder = StructureBuilder()
        self.header = None
        self.trailer = None
        self.line_counter = 0
        self.PERMISSIVE = bool(PERMISSIVE)
        self.QUIET = bool(QUIET)
        self.is_pqr = bool(is_pqr)
        self._lock = RLock()

    def __getstate__(self):
        """Exclude the unpicklable lock from the parser state."""
        state = self.__dict__.copy()
        state.pop("_lock", None)
        return state

    def __setstate__(self, state):
        """Restore the parser with a new lock."""
        self.__dict__.update(state)
        self._lock = RLock()

    # Public methods

    def get_structure(self, id, file):
        """Return the structure.

        Arguments:
         - id - string, the id that will be used for the structure
         - file - name of the PDB file OR an open filehandle

        """
        with self._lock, warnings.catch_warnings():
            if self.QUIET:
                warnings.filterwarnings("ignore", category=PDBConstructionWarning)

            self.header = None
            self.trailer = None
            # Make a StructureBuilder instance (pass id of structure as parameter)
            self.structure_builder.init_structure(id)

            with as_handle(file) as handle:
                lines = handle.readlines()
                if not lines:
                    raise ValueError("Empty file.")
                self._parse(lines)

            self.structure_builder.set_header(self.header)
            # Return the Structure instance
            structure = self.structure_builder.get_structure()

        return structure

    def get_header(self):
        """Return the header."""
        with self._lock:
            return self.header

    def get_trailer(self):
        """Return the trailer."""
        with self._lock:
            return self.trailer

    # Private methods

    def _parse(self, header_coords_trailer):
        """Parse the PDB file (PRIVATE)."""
        # Extract the header; return the rest of the file
        self.header, coords_trailer = self._get_header(header_coords_trailer)
        # Parse the atomic data; return the PDB file trailer
        self.trailer = self._parse_coordinates(coords_trailer)

    def _get_header(self, header_coords_trailer):
        """Get the header of the PDB file, return the rest (PRIVATE)."""
        structure_builder = self.structure_builder
        i = 0
        for i in range(len(header_coords_trailer)):
            structure_builder.set_line_counter(i + 1)
            line = header_coords_trailer[i]
            record_type = line[0:6]
            if record_type in ("ATOM  ", "HETATM", "MODEL "):
                break
        header = header_coords_trailer[0:i]
        # Return the rest of the coords+trailer for further processing
        self.line_counter = i
        coords_trailer = header_coords_trailer[i:]
        header_dict = _parse_pdb_header_list(header, permissive=self.PERMISSIVE)
        return header_dict, coords_trailer

    _ALLOWED_RECORDS = frozenset(
        {
            "ATOM  ",
            "HETATM",
            "MODEL ",
            "ENDMDL",
            "TER   ",
            "ANISOU",
            # These are older 2.3 format specs:
            "SIGATM",
            "SIGUIJ",
            # bookkeeping records after coordinates:
            "MASTER",
        }
    )

    def _parse_float_field(self, field, error_msg, line_counter, default):
        """Parse a float field, handling errors via _handle_PDB_exception (PRIVATE)."""
        try:
            return float(field)
        except (ValueError, TypeError):
            self._handle_PDB_exception(error_msg, line_counter)
            return default

    def _parse_resseq(self, line, line_counter):
        """Parse residue sequence number field from an ATOM/HETATM line (PRIVATE)."""
        resseq_field = line[22:26]
        if not resseq_field.strip():
            # AutoDock writes ligands with a blank residue number.
            # When permissive it becomes 0. Only a blank is defaulted;
            # any other unreadable number is an error, as guessing
            # could merge distinct residues.
            self._handle_PDB_exception("Blank residue sequence number", line_counter)
            return 0
        try:
            return int(resseq_field.split()[0])
        except ValueError:
            raise PDBConstructionException(
                "Invalid residue sequence number %r at line %i."
                % (resseq_field, line_counter)
            ) from None

    def _parse_occ_bfactor(self, line, line_counter):
        """Parse occupancy/B-factor (PDB) or charge/radius (PQR) fields (PRIVATE)."""
        if not self.is_pqr:
            occupancy = self._parse_float_field(
                line[54:60], "Invalid or missing occupancy", line_counter, None
            )
            if occupancy is not None and occupancy < 0:
                # This uses fixed text so the warning occurs once only:
                warnings.warn(
                    "Negative occupancy in one or more atoms",
                    PDBConstructionWarning,
                )
            bfactor = self._parse_float_field(
                line[60:66], "Invalid or missing B factor", line_counter, 0.0
            )
            return bfactor, occupancy

        pqr_charge = self._parse_float_field(
            line[54:62], "Invalid or missing charge", line_counter, None
        )
        radius = self._parse_float_field(
            line[62:70], "Invalid or missing radius", line_counter, None
        )
        if radius is not None and radius < 0:
            self._handle_PDB_exception("Negative atom radius", line_counter)
            radius = None
        return pqr_charge, radius

    def _parse_atom_record(self, line, record_type, line_counter):
        """Parse fields from an ATOM or HETATM record line (PRIVATE)."""
        fullname = line[12:16]
        split_list = fullname.split()
        # Keep internal spaces (e.g. " N B "), strip single-token names (e.g. " CA ")
        name = split_list[0] if len(split_list) == 1 else fullname
        altloc = line[16]
        resname = line[17:20].strip()
        chainid = line[21]
        try:
            serial_number = int(line[6:11])
        except (ValueError, TypeError):
            serial_number = 0
        resseq = self._parse_resseq(line, line_counter)
        icode = line[26]
        if record_type == "HETATM":
            hetero_flag = "W" if resname in ("HOH", "WAT") else "H"
        else:
            hetero_flag = " "
        residue_id = (hetero_flag, resseq, icode)

        try:
            coord = np.array(
                (float(line[30:38]), float(line[38:46]), float(line[46:54])), "f"
            )
        except (ValueError, TypeError):
            raise PDBConstructionException(
                "Invalid or missing coordinate(s) at line %i." % line_counter
            ) from None

        val1, val2 = self._parse_occ_bfactor(line, line_counter)
        segid = line[72:76]
        element = line[76:78].strip().upper()
        return (
            name,
            fullname,
            altloc,
            resname,
            chainid,
            serial_number,
            resseq,
            icode,
            hetero_flag,
            residue_id,
            coord,
            val1,
            val2,
            segid,
            element,
        )

    @staticmethod
    def _parse_float_fields(line, slices, scale=None):
        """Parse fixed-width float slices into a float32 numpy array (PRIVATE)."""
        arr = np.array([float(line[a:b]) for a, b in slices], "f")
        if scale is not None:
            arr = (arr / scale).astype("f")
        return arr

    def _parse_coordinates(self, coords_trailer):
        """Parse the atomic data in the PDB file (PRIVATE)."""
        local_line_counter = 0
        structure_builder = self.structure_builder
        current_model_id = 0
        model_open = 0
        current_chain_id = None
        current_segid = None
        current_residue_id = None
        current_resname = None

        for raw_line in coords_trailer:
            line = raw_line.rstrip("\n")
            record_type = line[0:6]
            global_line_counter = self.line_counter + local_line_counter + 1
            structure_builder.set_line_counter(global_line_counter)
            if not line.strip():
                continue  # skip empty lines
            if record_type in ("ATOM  ", "HETATM"):
                if not model_open:
                    structure_builder.init_model(current_model_id)
                    current_model_id += 1
                    model_open = 1
                (
                    name,
                    fullname,
                    altloc,
                    resname,
                    chainid,
                    serial_number,
                    resseq,
                    icode,
                    hetero_flag,
                    residue_id,
                    coord,
                    val1,
                    val2,
                    segid,
                    element,
                ) = self._parse_atom_record(line, record_type, global_line_counter)

                if current_segid != segid:
                    current_segid = segid
                    structure_builder.init_seg(current_segid)
                new_chain = current_chain_id != chainid
                if new_chain:
                    current_chain_id = chainid
                    structure_builder.init_chain(current_chain_id)
                if (
                    new_chain
                    or current_residue_id != residue_id
                    or current_resname != resname
                ):
                    current_residue_id = residue_id
                    current_resname = resname
                    try:
                        structure_builder.init_residue(
                            resname, hetero_flag, resseq, icode
                        )
                    except PDBConstructionException as message:
                        self._handle_PDB_exception(message, global_line_counter)

                atom_args = [
                    name,
                    coord,
                    val1,
                    val2,
                    altloc,
                    fullname,
                    serial_number,
                    element,
                ]
                if self.is_pqr:
                    atom_args.extend((val1, val2, self.is_pqr))
                try:
                    structure_builder.init_atom(*atom_args)
                except PDBConstructionException as message:
                    self._handle_PDB_exception(message, global_line_counter)
            elif record_type == "ANISOU":
                # U's are scaled by 10^4
                structure_builder.set_anisou(
                    self._parse_float_fields(
                        line,
                        ((28, 35), (35, 42), (43, 49), (49, 56), (56, 63), (63, 70)),
                        10000.0,
                    )
                )
            elif record_type == "MODEL ":
                try:
                    serial_num = int(line[10:14])
                except (ValueError, TypeError):
                    self._handle_PDB_exception(
                        "Invalid or missing model serial number", global_line_counter
                    )
                    serial_num = 0
                structure_builder.init_model(current_model_id, serial_num)
                current_model_id += 1
                model_open = 1
                current_chain_id = None
                current_residue_id = None
            elif record_type in ("END   ", "CONECT"):
                # End of atomic data, return the trailer
                self.line_counter += local_line_counter
                return coords_trailer[local_line_counter:]
            elif record_type == "ENDMDL":
                model_open = 0
                current_chain_id = None
                current_residue_id = None
            elif record_type == "SIGUIJ":
                # standard deviation of anisotropic B factor, scaled by 10^4
                structure_builder.set_siguij(
                    self._parse_float_fields(
                        line,
                        ((28, 35), (35, 42), (42, 49), (49, 56), (56, 63), (63, 70)),
                        10000.0,
                    )
                )
            elif record_type == "SIGATM":
                # standard deviation of atomic positions
                structure_builder.set_sigatm(
                    self._parse_float_fields(
                        line, ((30, 38), (38, 46), (46, 54), (54, 60), (60, 66))
                    )
                )
            elif record_type not in self._ALLOWED_RECORDS:
                warnings.warn(
                    f"Ignoring unrecognized record '{record_type}' at line {global_line_counter}",
                    PDBConstructionWarning,
                )
            local_line_counter += 1
        # EOF (does not end in END or CONECT)
        self.line_counter += local_line_counter
        return []

    def _handle_PDB_exception(self, message, line_counter):
        """Handle exception (PRIVATE).

        This method catches an exception that occurs in the StructureBuilder
        object (if PERMISSIVE), or raises it again, this time adding the
        PDB line number to the error message.
        """
        message = "%s at line %i." % (message, line_counter)
        if self.PERMISSIVE:
            # just print a warning - some residues/atoms may be missing
            warnings.warn(
                "PDBConstructionException: %s\n"
                "Exception ignored.\n"
                "Some atoms or residues may be missing in the data structure."
                % message,
                PDBConstructionWarning,
            )
        else:
            # exceptions are fatal - raise again with new message (including line nr)
            raise PDBConstructionException(message) from None
