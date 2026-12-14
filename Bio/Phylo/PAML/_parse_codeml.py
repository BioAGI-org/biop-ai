# Copyright (C) 2011, 2016 by Brandon Invergo (b.invergo@gmail.com)
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Methods for parsing codeml results files."""

import re
from collections import deque

line_floats_re = re.compile(r"-?(?<!\d)\d+\.\d+")
# A line of numbers only, such as the SEs, which can include nan or inf
_number = r"[-+]?(?:\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|\.\d+|nan|inf(?:inity)?)"
numbers_row_re = re.compile(rf"\s*{_number}(?:\s+{_number})*\s*$", re.IGNORECASE)

_VERSION_RE = re.compile(r".+ \(in paml version (\d+\.\d+[a-z]*).*")
_MODEL_DESC_RE = re.compile(r"Model:\s+(.+)")
_NUM_GENES_RE = re.compile(r"\(([0-9]+) genes: separate data\)")
# codeml 4.1 uses "Codon frequencies:", codeml 4.3+ uses "Codon frequency model:"
_CODON_FREQ_RE = re.compile(r"Codon frequenc[a-z\s]{3,7}:\s+(.+)")
_SITECLASS_RE = re.compile(r"Site-class models:\s*([^\s]*)")

_MODEL_HEADER_RE = re.compile(r"Model (\d+):\s+(.+)")
_GENE_HEADER_RE = re.compile(r"Gene\s+([0-9]+)\s+.+")
_SITECLASS_MODELS = {
    "one-ratio": 0,
    "NearlyNeutral": 1,
    "PositiveSelection": 2,
    "discrete": 3,
    "beta": 7,
    "beta&w>1": 8,
    "M2a_rel": 22,
}

_LNL_NP_RE = re.compile(r"lnL\(ntime:\s*\d+\s+np:\s*(\d+)\)")
_TREE_RE = re.compile(r"^\([\w #:',.()]*\);\s*$")
_BRANCH_RE = re.compile(r"\s+(\d+\.\.\d+)[\s+\d+\.\d+]+")
_BRANCH_LABELS_RE = re.compile(r"\s*\d+\.\.\d+(?:\s+\d+\.\.\d+)*\s*$")
_MODEL_PARAMS_RE = re.compile(r"(?<!\S)([a-z]\d?)\s*=\s+(\d+\.\d+)")
_GENE_NUM_RE = re.compile(r"gene # (\d+)")
_BRANCH_TYPE_RE = re.compile(r"branch type (\d)")
_OMEGA_COL_RE = re.compile(r"\d{1,3}\.\d{5}")
_PAIR_RE = re.compile(r"\d+ \((.+)\) ... \d+ \((.+)\)")
_MATRIX_ROW_RE = re.compile(r"(.+)\s{5,15}")

_TREE_HEADERS = (
    ("dS tree:", "dS tree"),
    ("dN tree:", "dN tree"),
    ("w ratios as labels for TreeView:", "omega tree"),
)
_SCALAR_PARAMS = (
    ("kappa (ts/tv)", "kappa"),
    ("omega (dN/dS)", "omega"),
    ("tree length for dN", "dN"),
    ("tree length for dS", "dS"),
)
_BRANCH_COLS = ("t", "N", "S", "omega", "dN", "dS", "N*dN", "S*dS")
_PAIRWISE_COLS = ("t", "S", "N", "omega", "dN", "dS")


def _extract_floats(line):
    return [float(val) for val in line_floats_re.findall(line)]


def _iter_blocks(lines, header_re):
    """Yield ``(match, block_lines)`` for each section headed by ``header_re``."""
    current_match = None
    block_start = 0
    for line_num, line in enumerate(lines):
        match = header_re.match(line)
        if match:
            if current_match is not None:
                yield current_match, lines[block_start:line_num]
            current_match = match
            block_start = line_num
    if current_match is not None:
        yield current_match, lines[block_start:]


def parse_basics(lines, results):
    """Parse the basic information that should be present in most codeml output files."""
    multi_models = False
    num_genes = None
    for line in lines:
        if version_res := _VERSION_RE.match(line):
            results["version"] = version_res.group(1)
            continue
        if model_res := _MODEL_DESC_RE.match(line):
            results["model"] = model_res.group(1)
        if num_genes_res := _NUM_GENES_RE.search(line):
            # Do not make a placeholder per gene: the count comes from the
            # file. parse_nssites appends one dict per Gene block it reads.
            results["genes"] = []
            num_genes = int(num_genes_res.group(1))
            continue
        if codon_freq_res := _CODON_FREQ_RE.match(line):
            results["codon model"] = codon_freq_res.group(1)
            continue
        if siteclass_res := _SITECLASS_RE.match(line):
            siteclass_model = siteclass_res.group(1)
            if siteclass_model:
                results["site-class model"] = siteclass_model
                multi_models = False
            else:
                multi_models = True
        if "ln Lmax" in line and (line_floats := _extract_floats(line)):
            results["lnL max"] = line_floats[0]
    return (results, multi_models, num_genes)


def parse_nssites(lines, results, multi_models, num_genes):
    """Determine which NSsites models are present and parse them."""
    ns_sites = {}
    if not multi_models:
        siteclass_model = results.get("site-class model") or "one-ratio"
        current_model = _SITECLASS_MODELS[siteclass_model]
        if num_genes is not None:
            genes = results["genes"]
            for gene_res, block_lines in _iter_blocks(lines, _GENE_HEADER_RE):
                current_gene = int(gene_res.group(1))
                if current_gene != len(genes) + 1:
                    raise ValueError(
                        "Invalid results file: "
                        f"expected Gene {len(genes) + 1}, found Gene {current_gene}"
                    )
                genes.append(parse_model(block_lines, {"description": siteclass_model}))
            if len(genes) != num_genes:
                raise ValueError(
                    "Invalid results file: "
                    f"expected {num_genes} Gene blocks, found {len(genes)}"
                )
        else:
            ns_sites[current_model] = parse_model(
                lines, {"description": siteclass_model}
            )
    else:
        for model_res, block_lines in _iter_blocks(lines, _MODEL_HEADER_RE):
            model_num = int(model_res.group(1))
            ns_sites[model_num] = parse_model(
                block_lines, {"description": model_res.group(2)}
            )
        if not ns_sites:
            raise ValueError("Invalid results file: expected Model blocks")
    # Only add the ns_sites dict to the results if we really have results.
    # Model M0 is added by default in some cases, so if it exists, make sure
    # it's not empty.
    if len(ns_sites) > 1 or (
        len(ns_sites) == 1 and (not ns_sites.get(0) or len(ns_sites[0]) > 1)
    ):
        results["NSsites"] = ns_sites
    return results


def _parse_site_class_line(line, line_floats, parameters):
    """Parse site-class proportion/omega/branch-type lines; return True if matched."""
    if line.startswith(("p:", "proportion")):
        parameters["site classes"] = parse_siteclass_proportions(line_floats)
        return True
    if line.startswith("w:"):
        parameters["site classes"] = parse_siteclass_omegas(
            line, parameters.get("site classes")
        )
        return True
    if "branch type " in line:
        branch_type = _BRANCH_TYPE_RE.match(line)
        if branch_type:
            parameters["site classes"] = parse_clademodelc(
                int(branch_type.group(1)), line_floats, parameters.get("site classes")
            )
        return True
    if line.startswith(("foreground w", "background w")):
        parameters["site classes"] = parse_branch_site_a(
            line.startswith("foreground w"),
            line_floats,
            parameters.get("site classes"),
        )
        return True
    return False


def _parse_parameter_line(line, line_floats, parameters):
    """Parse a single non-header/non-tree parameter line inside a model block."""
    if line_floats:
        if "rates for" in line:
            parameters["rates"] = [1.0, *line_floats]
            return
        for marker, key in _SCALAR_PARAMS:
            if marker in line:
                parameters[key] = line_floats[0]
                return
        if "w (dN/dS)" in line:
            parameters["omega"] = line_floats
            return
    if "gene # " in line:
        gene_match = _GENE_NUM_RE.match(line)
        if gene_match is not None:
            gene_num = int(gene_match.group(1))
            parameters.setdefault("genes", {})[gene_num] = {
                "kappa": line_floats[0],
                "omega": line_floats[1],
            }
        return
    if _parse_site_class_line(line, line_floats, parameters):
        return
    if line_floats and (branch_res := _BRANCH_RE.match(line)):
        params = line.split()[1:]
        parameters.setdefault("branches", {})[branch_res.group(1)] = dict(
            zip(_BRANCH_COLS, map(float, params), strict=True)
        )
        return
    if model_params := _MODEL_PARAMS_RE.findall(line):
        parameters.update((name, float(val)) for name, val in model_params)


def _match_tree_header(line):
    for marker, key in _TREE_HEADERS:
        if marker in line:
            return key
    return None


def parse_model(lines, results):
    """Parse an individual NSsites model's results."""
    parameters = {}
    param_list_flag = False
    SEs_flag = False
    tree_labels = deque()
    num_params = None
    for line in lines:
        line_floats = _extract_floats(line)
        stripped = line.strip()
        # The parameter list is the first line after the lnL line other than
        # the branch labels ("6..7     7..8 ..."). Only that line is a
        # candidate, even if it does not have num_params numbers.
        param_list_row = False
        if param_list_flag and stripped and not _BRANCH_LABELS_RE.match(line):
            param_list_flag = False
            param_list_row = len(line_floats) == num_params
        # The SEs are the first non-blank line after "SEs for parameters:",
        # if it is a row of numbers (nan/inf are not counted in line_floats).
        SEs_row = False
        if SEs_flag and stripped:
            SEs_flag = False
            SEs_row = numbers_row_re.match(line) is not None

        if "lnL(ntime:" in line and line_floats:
            results["lnL"] = line_floats[0]
            if np_res := _LNL_NP_RE.match(line):
                num_params = int(np_res.group(1))
                param_list_flag = num_params > 0
        elif param_list_row:
            parameters["parameter list"] = stripped
        elif "SEs for parameters:" in line:
            SEs_flag = True
        elif SEs_row:
            parameters["SEs"] = stripped
        elif "tree length =" in line and line_floats:
            results["tree length"] = line_floats[0]
        elif _TREE_RE.match(line) is not None:
            if ":" in line or "#" in line:
                key = tree_labels.popleft() if tree_labels else "tree"
                results[key] = stripped
        elif (tree_key := _match_tree_header(line)) is not None:
            tree_labels.append(tree_key)
        else:
            _parse_parameter_line(line, line_floats, parameters)
    if parameters:
        results["parameters"] = parameters
    return results


def parse_siteclass_proportions(line_floats):
    """Find proportion of alignment assigned to each class.

    For models which have multiple site classes, find the proportion of the
    alignment assigned to each class.
    """
    return {n: {"proportion": val} for n, val in enumerate(line_floats)}


def parse_siteclass_omegas(line, site_classes):
    """Find omega estimate for each class.

    For models which have multiple site classes, find the omega estimated
    for each class.
    """
    # The omega results are tabular with strictly 9 characters per column
    # (1 to 3 digits before the decimal point and 5 after). Numbers can run
    # into each other, e.g. "w:   0.00012  1.00000109.87121".
    line_floats = [float(val) for val in _OMEGA_COL_RE.findall(line)]
    if not site_classes or not line_floats:
        return
    for n, val in enumerate(line_floats):
        site_classes[n]["omega"] = val
    return site_classes


def _update_branch_types(key, line_floats, site_classes):
    if not site_classes or not line_floats:
        return
    for n, val in enumerate(line_floats):
        site_classes[n].setdefault("branch types", {})[key] = val
    return site_classes


def parse_clademodelc(branch_type_no, line_floats, site_classes):
    """Parse results specific to the clade model C."""
    return _update_branch_types(branch_type_no, line_floats, site_classes)


def parse_branch_site_a(foreground, line_floats, site_classes):
    """Parse results specific to the branch site A model."""
    return _update_branch_types(
        "foreground" if foreground else "background", line_floats, site_classes
    )


def parse_pairwise(lines, results):
    """Parse results from pairwise comparisons."""
    pairwise = {}
    seq1 = None
    seq2 = None
    for line in lines:
        line_floats = _extract_floats(line)
        if pair_res := _PAIR_RE.match(line):
            seq1, seq2 = pair_res.group(1), pair_res.group(2)
            pairwise.setdefault(seq1, {})
            pairwise.setdefault(seq2, {})
        if seq1 is not None and seq2 is not None:
            if len(line_floats) == 1:
                pairwise[seq1][seq2] = pairwise[seq2][seq1] = {"lnL": line_floats[0]}
            elif len(line_floats) == 6:
                pairwise[seq1][seq2].update(zip(_PAIRWISE_COLS, line_floats))
                pairwise[seq2][seq1] = pairwise[seq1][seq2]
    if pairwise:
        results["pairwise"] = pairwise
    return results


def parse_distances(lines, results):
    """Parse amino acid sequence distance results."""
    distances = {}
    sequences = []
    mode = None
    for line in lines:
        if "AA distances" in line:
            mode = "raw"
        elif "ML distances of aa seqs." in line:
            mode = "ml"
        if mode and (matrix_row_res := _MATRIX_ROW_RE.match(line)):
            seq_name = matrix_row_res.group(1).strip()
            if seq_name not in sequences:
                sequences.append(seq_name)
            table = distances.setdefault(mode, {})
            table[seq_name] = {}
            for i, val in enumerate(_extract_floats(line)):
                table[seq_name][sequences[i]] = val
                table[sequences[i]][seq_name] = val
    if distances:
        results["distances"] = distances
    return results
