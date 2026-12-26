# Copyright (C) 2009 by Eric Talevich (eric.talevich@gmail.com)
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.

"""Utilities for handling, displaying and exporting Phylo trees.

Third-party libraries are loaded when the corresponding function is called.
"""

import math
import sys

from Bio import MissingPythonDependencyError


def _nx_add_edge_v1(graph, n1, n2):
    graph.add_edge(n1, n2, weight=n2.branch_length or 1.0)
    # Copy (or cascade from parent) branch color as hex and width as float
    if getattr(n2, "color", None) is not None:
        graph[n1][n2]["color"] = n2.color.to_hex()
    elif getattr(n1, "color", None) is not None:
        graph[n1][n2]["color"] = n1.color.to_hex()
        n2.color = n1.color
    if getattr(n2, "width", None) is not None:
        graph[n1][n2]["width"] = n2.width
    elif getattr(n1, "width", None) is not None:
        graph[n1][n2]["width"] = n1.width
        n2.width = n1.width


def to_networkx(tree):
    """Convert a Tree object to a networkx graph.

    The result is useful for graph-oriented analysis, and also interactive
    plotting with pylab, matplotlib or pygraphviz, though the resulting diagram
    is usually not ideal for displaying a phylogeny.

    Requires NetworkX version 0.99 or later.
    """
    try:
        import networkx
    except ImportError:
        raise MissingPythonDependencyError(
            "Install NetworkX if you want to use to_networkx."
        ) from None

    # NB (1/2010): the networkx API stabilized at v.1.0
    # 1.0+: edges accept arbitrary data as kwargs, weights are floats
    # 0.99: edges accept weight as a string, nothing else
    # pre-0.99: edges accept no additional data
    if networkx.__version__ >= "1.0":
        add_edge = _nx_add_edge_v1
    elif networkx.__version__ >= "0.99":

        def add_edge(graph, n1, n2):
            graph.add_edge(n1, n2, (n2.branch_length or 1.0))

    else:

        def add_edge(graph, n1, n2):
            graph.add_edge(n1, n2)

    def build_subgraph(graph, top):
        """Walk down the Tree, building graphs, edges and nodes."""
        for clade in top:
            graph.add_node(clade.root)
            add_edge(graph, top.root, clade.root)
            build_subgraph(graph, clade)

    G = networkx.DiGraph() if tree.rooted else networkx.Graph()
    G.add_node(tree.root)
    build_subgraph(G, tree.root)
    return G


def _igraph_add_subtree(
    node, n_node, counter, edges, edge_attrs, vertex_attrs, n_nodes
):
    """Add edges and attributes from this subtree, breadth-first."""
    for attrname, values in vertex_attrs.items():
        if hasattr(node, attrname):
            if not values:
                values[:] = [None] * n_nodes
            values[n_node] = getattr(node, attrname)

    old_counter = counter
    for i, child in enumerate(node):
        n_child = old_counter + 1 + i
        edges.append((n_node, n_child))
        # The root cannot have an edge attribute, only children can.
        for attrname, values in edge_attrs.items():
            if hasattr(child, attrname):
                values.append(getattr(child, attrname))

    counter = old_counter + len(node)
    for i, child in enumerate(node):
        counter = _igraph_add_subtree(
            child,
            old_counter + 1 + i,
            counter,
            edges,
            edge_attrs,
            vertex_attrs,
            n_nodes,
        )
    return counter


def to_igraph(tree, vertex_attributes=None, edge_attributes=("color", "width")):
    """Convert a Tree object to an igraph Graph.

    The result is useful for graph-oriented analysis and interactive plotting
    with matplotlib, Cairo, and plotly.

    Requires python-igraph version 0.10.0 or later.

    :Parameters:
        vertex_attributes : sequence of strings
            A sequence of strings containing the Clade properties that are to
            be stored as vertex attributes, e.g. "name".
        edge_attributes : sequence of strings
            A sequence of strings containing the Clade properties that are to
            be stored as edge attributes, e.g. "color" and "width".

    In both cases, if a property is not found it will be ignored.
    """
    try:
        import igraph as ig
    except ImportError:
        raise MissingPythonDependencyError(
            "Install igraph if you want to use to_igraph."
        ) from None

    if ig.__version__ < "0.10":
        raise MissingPythonDependencyError(
            "Update igraph to 0.10 or later if you want to use to_igraph."
        )

    n_nodes = sum(1 for _ in tree.find_clades())
    if n_nodes == 0:
        return ig.Graph()

    edges = []
    vertex_attrs = {attrname: [] for attrname in (vertex_attributes or ())}
    edge_attrs = {attrname: [] for attrname in edge_attributes}
    _igraph_add_subtree(tree.root, 0, 0, edges, edge_attrs, vertex_attrs, n_nodes)

    return ig.Graph(
        edges=edges,
        vertex_attrs={k: v for k, v in vertex_attrs.items() if v},
        edge_attrs={k: v for k, v in edge_attrs.items() if v},
        directed=bool(tree.rooted),
    )


def _get_x_positions(tree):
    """Create a mapping of each clade to its horizontal position."""
    depths = tree.depths()
    # If there are no branch lengths, assume unit branch lengths
    if not max(depths.values()):
        depths = tree.depths(unit_branch_lengths=True)
    return depths


def _fill_internal_positions(clade, positions, midpoint):
    """Populate vertical positions of internal clades at the midpoint of their children."""
    for subclade in clade:
        if subclade not in positions:
            _fill_internal_positions(subclade, positions, midpoint)
    positions[clade] = midpoint(positions[clade.clades[0]], positions[clade.clades[-1]])


def _draw_ascii_clade(clade, startcol, col_positions, row_positions, char_matrix):
    thiscol = col_positions[clade]
    thisrow = row_positions[clade]
    for col in range(startcol, thiscol):
        char_matrix[thisrow][col] = "_"
    if clade.clades:
        toprow = row_positions[clade.clades[0]]
        botrow = row_positions[clade.clades[-1]]
        for row in range(toprow + 1, botrow + 1):
            char_matrix[row][thiscol] = "|"
        # NB: Short terminal branches need something to stop rstrip()
        if (col_positions[clade.clades[0]] - thiscol) < 2:
            char_matrix[toprow][thiscol] = ","
        for child in clade:
            _draw_ascii_clade(
                child, thiscol + 1, col_positions, row_positions, char_matrix
            )


def draw_ascii(tree, file=None, column_width=80):
    """Draw an ascii-art phylogram of the given tree.

    The printed result looks like::

                                        _________ Orange
                         ______________|
                        |              |______________ Tangerine
          ______________|
         |              |          _________________________ Grapefruit
        _|              |_________|
         |                        |______________ Pummelo
         |
         |__________________________________ Apple


    :Parameters:
        file : file-like object
            File handle opened for writing the output drawing. (Default:
            standard output)
        column_width : int
            Total number of text columns used by the drawing.

    """
    if file is None:
        file = sys.stdout

    taxa = tree.get_terminals()
    max_label_width = max(len(str(taxon)) for taxon in taxa)
    drawing_width = column_width - max_label_width - 1
    drawing_height = 2 * len(taxa) - 1

    depths = _get_x_positions(tree)
    # Potential drawing overflow due to rounding -- 1 char per tree layer
    fudge_margin = math.ceil(math.log2(len(taxa)))
    cols_per_branch_unit = (drawing_width - fudge_margin) / max(depths.values())
    col_positions = {
        clade: int(blen * cols_per_branch_unit + 1.0) for clade, blen in depths.items()
    }

    row_positions = {taxon: 2 * idx for idx, taxon in enumerate(taxa)}
    if tree.root.clades:
        _fill_internal_positions(tree.root, row_positions, lambda a, b: (a + b) // 2)

    char_matrix = [[" "] * drawing_width for _ in range(drawing_height)]
    _draw_ascii_clade(tree.root, 0, col_positions, row_positions, char_matrix)

    for idx, row in enumerate(char_matrix):
        line = "".join(row).rstrip()
        if idx % 2 == 0:
            line += " " + str(taxa[idx // 2])
        file.write(line + "\n")
    file.write("\n")


def _conf2str(conf):
    return str(int(conf)) if int(conf) == conf else str(conf)


def _default_branch_label(clade):
    try:
        confidences = clade.confidences  # phyloXML supports multiple confidences
    except AttributeError:
        if clade.confidence is not None:
            return _conf2str(clade.confidence)
        return None
    return "/".join(_conf2str(cnf.value) for cnf in confidences)


def _make_branch_label_func(branch_labels, show_confidence):
    if not branch_labels:
        return _default_branch_label if show_confidence else (lambda clade: None)
    if isinstance(branch_labels, dict):
        return branch_labels.get
    if not callable(branch_labels):
        raise TypeError("branch_labels must be either a dict or a callable (function)")
    return branch_labels


def _make_label_color_func(label_colors):
    if not label_colors:
        return lambda label: "black"
    if callable(label_colors):
        return label_colors
    return lambda label: label_colors.get(label, "black")


def _apply_pyplot_options(plt, kwargs):
    for key, value in kwargs.items():
        try:
            # Check that the pyplot option input is iterable, as required
            list(value)
        except TypeError:
            raise ValueError(
                'Keyword argument "%s=%s" is not in the format '
                "pyplot_option_name=(tuple), pyplot_option_name=(tuple, dict),"
                " or pyplot_option_name=(dict) " % (key, value)
            ) from None
        func = getattr(plt, str(key))
        if isinstance(value, dict):
            func(**dict(value))
        elif isinstance(value[0], tuple):
            func(*value[0], **dict(value[1]))
        else:
            func(*value)


def _make_line_collection(mpcollections, p1, p2, color, lw):
    return mpcollections.LineCollection(
        [[p1, p2]],
        color=color,
        lw=lw,
        linestyle="solid",
        capstyle="round",
        joinstyle="round",
    )


def _import_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        try:
            import pylab as plt
        except ImportError:
            raise MissingPythonDependencyError(
                "Install matplotlib or pylab if you want to use draw."
            ) from None
    import matplotlib.collections as mpcollections

    return plt, mpcollections


def _draw_clade(clade, x_start, color, lw, ctx):
    """Recursively draw a tree, down from the given clade."""
    x_here = ctx["x_posns"][clade]
    y_here = ctx["y_posns"][clade]
    if getattr(clade, "color", None) is not None:
        color = clade.color.to_hex()
    if getattr(clade, "width", None) is not None:
        lw = clade.width * ctx["base_lw"]

    ctx["h_lines"].append(
        _make_line_collection(
            ctx["mpcollections"], (x_start, y_here), (x_here, y_here), color, lw
        )
    )
    label = ctx["label_func"](clade)
    if label not in (None, clade.__class__.__name__):
        ctx["axes"].text(
            x_here,
            y_here,
            f" {label}",
            verticalalignment="center",
            color=ctx["get_label_color"](label),
        )
    conf_label = ctx["format_branch_label"](clade)
    if conf_label:
        ctx["axes"].text(
            0.5 * (x_start + x_here),
            y_here,
            conf_label,
            fontsize="small",
            horizontalalignment="center",
        )
    if clade.clades:
        y_top = ctx["y_posns"][clade.clades[0]]
        y_bot = ctx["y_posns"][clade.clades[-1]]
        ctx["v_lines"].append(
            _make_line_collection(
                ctx["mpcollections"], (x_here, y_bot), (x_here, y_top), color, lw
            )
        )
        for child in clade:
            _draw_clade(child, x_here, color, lw, ctx)


def draw(
    tree,
    label_func=str,
    do_show=True,
    show_confidence=True,
    # For power users
    axes=None,
    branch_labels=None,
    label_colors=None,
    *args,
    **kwargs,
):
    """Plot the given tree using matplotlib (or pylab).

    The graphic is a rooted tree, drawn with roughly the same algorithm as
    draw_ascii.

    Additional keyword arguments passed into this function are used as pyplot
    options. The input format should be in the form of:
    pyplot_option_name=(tuple), pyplot_option_name=(tuple, dict), or
    pyplot_option_name=(dict).

    Example using the pyplot options 'axhspan' and 'axvline'::

        from Bio import Phylo, AlignIO
        from Bio.Phylo.TreeConstruction import DistanceCalculator, DistanceTreeConstructor
        constructor = DistanceTreeConstructor()
        aln = AlignIO.read(open('TreeConstruction/msa.phy'), 'phylip')
        calculator = DistanceCalculator('identity')
        dm = calculator.get_distance(aln)
        tree = constructor.upgma(dm)
        Phylo.draw(tree, axhspan=((0.25, 7.75), {'facecolor':'0.5'}),
        ... axvline={'x':0, 'ymin':0, 'ymax':1})

    Visual aspects of the plot can also be modified using pyplot's own functions
    and objects (via pylab or matplotlib). In particular, the pyplot.rcParams
    object can be used to scale the font size (rcParams["font.size"]) and line
    width (rcParams["lines.linewidth"]).

    :Parameters:
        label_func : callable
            A function to extract a label from a node. By default this is str(),
            but you can use a different function to select another string
            associated with each node. If this function returns None for a node,
            no label will be shown for that node.
        do_show : bool
            Whether to show() the plot automatically.
        show_confidence : bool
            Whether to display confidence values, if present on the tree.
        axes : matplotlib/pylab axes
            If a valid matplotlib.axes.Axes instance, the phylogram is plotted
            in that Axes. By default (None), a new figure is created.
        branch_labels : dict or callable
            A mapping of each clade to the label that will be shown along the
            branch leading to it. By default this is the confidence value(s) of
            the clade, taken from the ``confidence`` attribute, and can be
            easily toggled off with this function's ``show_confidence`` option.
            But if you would like to alter the formatting of confidence values,
            or label the branches with something other than confidence, then use
            this option.
        label_colors : dict or callable
            A function or a dictionary specifying the color of the tip label.
            If the tip label can't be found in the dict or label_colors is
            None, the label will be shown in black.

    """
    plt, mpcollections = _import_pyplot()
    format_branch_label = _make_branch_label_func(branch_labels, show_confidence)
    get_label_color = _make_label_color_func(label_colors)

    x_posns = _get_x_positions(tree)
    maxheight = tree.count_terminals()
    y_posns = {
        tip: maxheight - i for i, tip in enumerate(reversed(tree.get_terminals()))
    }
    if tree.root.clades:
        _fill_internal_positions(tree.root, y_posns, lambda a, b: (a + b) / 2.0)

    if axes is None:
        fig = plt.figure()
        axes = fig.add_subplot(1, 1, 1)
    elif not isinstance(axes, plt.matplotlib.axes.Axes):
        raise ValueError(f"Invalid argument for axes: {axes}")

    ctx = {
        "x_posns": x_posns,
        "y_posns": y_posns,
        "axes": axes,
        "base_lw": plt.rcParams["lines.linewidth"],
        "mpcollections": mpcollections,
        "label_func": label_func,
        "get_label_color": get_label_color,
        "format_branch_label": format_branch_label,
        "h_lines": [],
        "v_lines": [],
    }
    _draw_clade(tree.root, 0, "k", ctx["base_lw"], ctx)

    for collection in (*ctx["h_lines"], *ctx["v_lines"]):
        axes.add_collection(collection)

    if getattr(tree, "name", None):
        axes.set_title(tree.name)
    axes.set_xlabel("branch length")
    axes.set_ylabel("taxa")
    xmax = max(x_posns.values())
    axes.set_xlim(-0.05 * xmax, 1.25 * xmax)
    axes.set_ylim(max(y_posns.values()) + 0.8, 0.2)

    _apply_pyplot_options(plt, kwargs)

    if do_show:
        plt.show()
