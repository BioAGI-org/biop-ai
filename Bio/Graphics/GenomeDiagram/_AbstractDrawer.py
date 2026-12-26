# Copyright 2003-2008 by Leighton Pritchard.  All rights reserved.
# Revisions copyright 2008-2017 by Peter Cock.
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.
#
# Contact:       Leighton Pritchard, The James Hutton Institute,
#                Invergowrie, Dundee, Scotland, DD2 5DA, UK
#                Leighton.Pritchard@hutton.ac.uk
################################################################################

"""AbstractDrawer module (considered to be a private module, the API may change!).

Provides:
 - AbstractDrawer - Superclass for methods common to the Drawer objects
 - page_sizes - Method that returns a ReportLab pagesize when passed
   a valid ISO size
 - draw_box - Method that returns a closed path object when passed
   the proper coordinates.  For HORIZONTAL boxes only.
 - angle2trig - Method that returns a tuple of values that are the
   vector for rotating a point through a passed angle,
   about an origin
 - intermediate_points - Method that returns a list of values intermediate
   between the points in a passed dataset

For drawing capabilities, this module uses reportlab to draw and write
the diagram: http://www.reportlab.com

For dealing with biological information, the package expects Biopython objects
like SeqFeatures.
"""

import warnings
from itertools import islice
from math import ceil
from math import cos
from math import floor
from math import pi
from math import sin

from reportlab.graphics.shapes import Drawing
from reportlab.graphics.shapes import Group
from reportlab.graphics.shapes import Polygon
from reportlab.graphics.shapes import String
from reportlab.lib import colors
from reportlab.lib import pagesizes

from Bio import BiopythonWarning

from ._Colors import _warn_colour_alias
from ._FeatureSet import FeatureSet
from ._GraphSet import GraphSet

################################################################################
# METHODS
################################################################################


# Utility method to translate strings to ISO page sizes
def page_sizes(size):
    """Convert size string into a Reportlab pagesize.

    Arguments:
     - size - A string representing a standard page size, eg 'A4' or 'LETTER'

    """
    sizes = {  # ReportLab pagesizes, keyed by ISO string
        "A0": pagesizes.A0,
        "A1": pagesizes.A1,
        "A2": pagesizes.A2,
        "A3": pagesizes.A3,
        "A4": pagesizes.A4,
        "A5": pagesizes.A5,
        "A6": pagesizes.A6,
        "B0": pagesizes.B0,
        "B1": pagesizes.B1,
        "B2": pagesizes.B2,
        "B3": pagesizes.B3,
        "B4": pagesizes.B4,
        "B5": pagesizes.B5,
        "B6": pagesizes.B6,
        "ELEVENSEVENTEEN": pagesizes.ELEVENSEVENTEEN,
        "LEGAL": pagesizes.LEGAL,
        "LETTER": pagesizes.LETTER,
    }
    try:
        return sizes[size]
    except KeyError:
        raise ValueError(f"{size} not in list of page sizes") from None


def _stroke_and_fill_colors(color, border):
    """Deal with  border and fill colors (PRIVATE)."""
    if not isinstance(color, colors.Color):
        raise ValueError(f"Invalid color {color!r}")

    if color == colors.white and border is None:
        # Force black border on white boxes with undefined border
        strokecolor = colors.black
    elif border is None:
        strokecolor = color  # use fill color
    elif border:
        if not isinstance(border, colors.Color):
            raise ValueError(f"Invalid border color {border!r}")
        strokecolor = border
    else:
        # e.g. False
        strokecolor = None

    return strokecolor, color


def _strand_bounds(bottom, center, top, strand):
    """Return (low, high) vertical or radial bounds for a strand (PRIVATE)."""
    if strand == 1:
        return center, top
    if strand == -1:
        return bottom, center
    return bottom, top


def _format_tick_label(tickpos, scale_format):
    """Format a scale tick position as a label string (PRIVATE)."""
    if scale_format == "SInt":
        if tickpos >= 1000000:
            return f"{tickpos // 1000000} Mbp"
        if tickpos >= 1000:
            return f"{tickpos // 1000} Kbp"
    return str(tickpos)


def _make_label_group(
    text, font_name, font_size, fill_color, transform, text_anchor=None
):
    """Create a positioned/rotated Group containing a single String label (PRIVATE)."""
    label = String(
        0,
        0,
        text,
        fontName=font_name,
        fontSize=font_size,
        fillColor=fill_color,
    )
    if text_anchor is not None:
        label.textAnchor = text_anchor
    labelgroup = Group(label)
    labelgroup.transform = transform
    return labelgroup


def _prepare_sigil_kwargs(feature, kwargs):
    """Populate common sigil keyword arguments from a Feature (PRIVATE)."""
    kwargs["head_length_ratio"] = feature.arrowhead_length
    kwargs["shaft_height_ratio"] = feature.arrowshaft_height
    # Support for clickable links... needs ReportLab 2.4 or later
    # which added support for links in SVG output.
    if hasattr(feature, "url"):
        kwargs["hrefURL"] = feature.url
        kwargs["hrefTitle"] = feature.name
    return kwargs


def _graph_axis_labels(graph_set, include_default_mid=False):
    """Return (min, mid, max) semicolon-joined label strings for a GraphSet (PRIVATE)."""
    min_labels, mid_labels, max_labels = [], [], []
    for graph in graph_set.get_graphs():
        quartiles = graph.quartiles()
        minval, maxval = quartiles[0], quartiles[4]
        if graph.center is None:
            min_labels.append(f"{minval:.3f}")
            max_labels.append(f"{maxval:.3f}")
            if include_default_mid:
                mid_labels.append(f"{(maxval + minval) / 2.0:.3f}")
        else:
            diff = max(graph.center - minval, maxval - graph.center)
            min_labels.append(f"{graph.center - diff:.3f}")
            max_labels.append(f"{graph.center + diff:.3f}")
            mid_labels.append(f"{graph.center:.3f}")
    return ";".join(min_labels), ";".join(mid_labels), ";".join(max_labels)


def _graph_scale_params(graph, btm, top, default_zero_resolution=False):
    """Return (midval, trackheight, resolution) for plotting a graph (PRIVATE)."""
    quartiles = graph.quartiles()
    minval, maxval = quartiles[0], quartiles[4]
    trackheight = 0.5 * (top - btm)
    midval = (maxval + minval) / 2.0 if graph.center is None else graph.center
    resolution = max(midval - minval, maxval - midval)
    if default_zero_resolution and resolution == 0:
        resolution = trackheight
    return midval, trackheight, resolution


def draw_box(
    point1, point2, color=colors.lightgreen, border=None, colour=None, **kwargs
):
    """Draw a box.

    Arguments:
     - point1, point2 - coordinates for opposite corners of the box
       (x,y tuples)
     - color /colour - The color for the box (colour, a deprecated alias
       with UK spelling, takes priority over color)
     - border - Border color for the box

    Returns a closed path object, beginning at (x1,y1) going round
    the four points in order, and filling with the passed color.
    """
    x1, y1 = point1
    x2, y2 = point2

    # Let the UK spelling (colour) override the USA spelling (color)
    if colour is not None:
        _warn_colour_alias("colour", "color")
        color = colour
        del colour

    strokecolor, color = _stroke_and_fill_colors(color, border)

    x1, y1, x2, y2 = min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
    return Polygon(
        [x1, y1, x2, y1, x2, y2, x1, y2],
        strokeColor=strokecolor,
        fillColor=color,
        strokewidth=0,
        **kwargs,
    )


def draw_cut_corner_box(
    point1, point2, corner=0.5, color=colors.lightgreen, border=None, **kwargs
):
    """Draw a box with the corners cut off."""
    x1, y1 = point1
    x2, y2 = point2

    if not corner:
        return draw_box(point1, point2, color, border)
    elif corner < 0:
        raise ValueError("Arrow head length ratio should be positive")

    strokecolor, color = _stroke_and_fill_colors(color, border)

    boxheight = y2 - y1
    boxwidth = x2 - x1
    x_corner = min(boxheight * 0.5 * corner, boxwidth * 0.5)
    y_corner = min(boxheight * 0.5 * corner, boxheight * 0.5)

    points = [
        x1,
        y1 + y_corner,
        x1,
        y2 - y_corner,
        x1 + x_corner,
        y2,
        x2 - x_corner,
        y2,
        x2,
        y2 - y_corner,
        x2,
        y1 + y_corner,
        x2 - x_corner,
        y1,
        x1 + x_corner,
        y1,
    ]
    return Polygon(
        deduplicate(points),
        strokeColor=strokecolor,
        strokeWidth=1,
        strokeLineJoin=1,  # 1=round
        fillColor=color,
        **kwargs,
    )


def draw_polygon(
    list_of_points, color=colors.lightgreen, border=None, colour=None, **kwargs
):
    """Draw polygon.

    Arguments:
     - list_of_point - list of (x,y) tuples for the corner coordinates
     - color / colour - The color for the box (colour is a deprecated
       alias with UK spelling)

    Returns a closed path object, beginning at (x1,y1) going round
    the four points in order, and filling with the passed colour.

    """
    # Let the UK spelling (colour) override the USA spelling (color)
    if colour is not None:
        _warn_colour_alias("colour", "color")
        color = colour
        del colour

    strokecolor, color = _stroke_and_fill_colors(color, border)

    xy_list = []
    for x, y in list_of_points:
        xy_list.append(x)
        xy_list.append(y)

    return Polygon(
        deduplicate(xy_list),
        strokeColor=strokecolor,
        fillColor=color,
        strokewidth=0,
        **kwargs,
    )


def draw_arrow(
    point1,
    point2,
    color=colors.lightgreen,
    border=None,
    shaft_height_ratio=0.4,
    head_length_ratio=0.5,
    orientation="right",
    colour=None,
    **kwargs,
):
    """Draw an arrow.

    Returns a closed path object representing an arrow enclosed by the
    box with corners at {point1=(x1,y1), point2=(x2,y2)}, a shaft height
    given by shaft_height_ratio (relative to box height), a head length
    given by head_length_ratio (also relative to box height), and
    an orientation that may be 'left' or 'right'.
    """
    x1, y1 = point1
    x2, y2 = point2

    if shaft_height_ratio < 0 or 1 < shaft_height_ratio:
        raise ValueError("Arrow shaft height ratio should be in range 0 to 1")
    if head_length_ratio < 0:
        raise ValueError("Arrow head length ratio should be positive")

    # Let the UK spelling (colour) override the USA spelling (color)
    if colour is not None:
        _warn_colour_alias("colour", "color")
        color = colour
        del colour

    strokecolor, color = _stroke_and_fill_colors(color, border)

    # Depending on the orientation, we define the bottom left (x1, y1) and
    # top right (x2, y2) coordinates differently, but still draw the box
    # using the same relative coordinates:
    xmin, ymin = min(x1, x2), min(y1, y2)
    xmax, ymax = max(x1, x2), max(y1, y2)
    if orientation == "right":
        x1, x2, y1, y2 = xmin, xmax, ymin, ymax
    elif orientation == "left":
        x1, x2, y1, y2 = xmax, xmin, ymin, ymax
    else:
        raise ValueError(
            f"Invalid orientation {orientation!r}, should be 'left' or 'right'"
        )

    # We define boxheight and boxwidth accordingly, and calculate the shaft
    # height from these.  We also ensure that the maximum head length is
    # the width of the box enclosure
    boxheight = y2 - y1
    boxwidth = x2 - x1
    shaftheight = boxheight * shaft_height_ratio
    headlength = min(abs(boxheight) * head_length_ratio, abs(boxwidth))
    if boxwidth < 0:
        headlength *= -1  # reverse it

    shafttop = 0.5 * (boxheight + shaftheight)
    shaftbase = boxheight - shafttop
    headbase = boxwidth - headlength
    midheight = 0.5 * boxheight

    points = [
        x1,
        y1 + shafttop,
        x1 + headbase,
        y1 + shafttop,
        x1 + headbase,
        y2,
        x2,
        y1 + midheight,
        x1 + headbase,
        y1,
        x1 + headbase,
        y1 + shaftbase,
        x1,
        y1 + shaftbase,
    ]

    return Polygon(
        deduplicate(points),
        strokeColor=strokecolor,
        # strokeWidth=max(1, int(boxheight/40.)),
        strokeWidth=1,
        # default is mitre/miter which can stick out too much:
        strokeLineJoin=1,  # 1=round
        fillColor=color,
        **kwargs,
    )


def deduplicate(points):
    """Remove adjacent duplicate points.

    This is important for use with the Polygon class since reportlab has a
    bug with duplicate points.

    Arguments:
     - points - list of points [x1, y1, x2, y2,...]

    Returns a list in the same format with consecutive duplicates removed
    """
    assert len(points) % 2 == 0
    if len(points) < 2:
        return points
    newpoints = points[0:2]
    for x, y in zip(islice(points, 2, None, 2), islice(points, 3, None, 2)):
        if x != newpoints[-2] or y != newpoints[-1]:
            newpoints.append(x)
            newpoints.append(y)
    return newpoints


def angle2trig(theta):
    """Convert angle to a reportlab ready tuple.

    Arguments:
     - theta -  Angle in degrees, counter clockwise from horizontal

    Returns a representation of the passed angle in a format suitable
    for ReportLab rotations (i.e. cos(theta), sin(theta), -sin(theta),
    cos(theta) tuple)
    """
    c = cos(theta * pi / 180)
    s = sin(theta * pi / 180)
    return (c, s, -s, c)  # Vector for rotating point around an origin


def intermediate_points(start, end, graph_data):
    """Generate intermediate points describing provided graph data..

    Returns a list of (start, end, value) tuples describing the passed
    graph data as 'bins' between position midpoints.
    """
    newdata = []  # data in form (X0, X1, val)
    # add first block
    newdata.append(
        (
            start,
            graph_data[0][0] + (graph_data[1][0] - graph_data[0][0]) / 2.0,
            graph_data[0][1],
        )
    )
    # add middle set
    for index in range(1, len(graph_data) - 1):
        lastxval, lastyval = graph_data[index - 1]
        xval, yval = graph_data[index]
        nextxval, nextyval = graph_data[index + 1]
        newdata.append(
            (lastxval + (xval - lastxval) / 2.0, xval + (nextxval - xval) / 2.0, yval)
        )
    # add last block
    newdata.append((xval + (nextxval - xval) / 2.0, end, graph_data[-1][1]))
    return newdata


################################################################################
# CLASSES
################################################################################


class AbstractDrawer:
    """Abstract Drawer.

    Attributes:
     - tracklines    Boolean for whether to draw lines delineating tracks
     - pagesize      Tuple describing the size of the page in pixels
     - x0            Float X co-ord for leftmost point of drawable area
     - xlim          Float X co-ord for rightmost point of drawable area
     - y0            Float Y co-ord for lowest point of drawable area
     - ylim          Float Y co-ord for topmost point of drawable area
     - pagewidth     Float pixel width of drawable area
     - pageheight    Float pixel height of drawable area
     - xcenter       Float X co-ord of center of drawable area
     - ycenter       Float Y co-ord of center of drawable area
     - start         Int, base to start drawing from
     - end           Int, base to stop drawing at
     - length        Size of sequence to be drawn
     - cross_track_links List of tuples each with four entries (track A,
       feature A, track B, feature B) to be linked.

    """

    def __init__(
        self,
        parent,
        pagesize="A3",
        orientation="landscape",
        x=0.05,
        y=0.05,
        xl=None,
        xr=None,
        yt=None,
        yb=None,
        start=None,
        end=None,
        tracklines=0,
        cross_track_links=None,
    ):
        """Create the object.

        Arguments:
         - parent    Diagram object containing the data that the drawer draws
         - pagesize  String describing the ISO size of the image, or a tuple
           of pixels
         - orientation   String describing the required orientation of the
           final drawing ('landscape' or 'portrait')
         - x         Float (0->1) describing the relative size of the X
           margins to the page
         - y         Float (0->1) describing the relative size of the Y
           margins to the page
         - xl        Float (0->1) describing the relative size of the left X
           margin to the page (overrides x)
         - xr        Float (0->1) describing the relative size of the right X
           margin to the page (overrides x)
         - yt        Float (0->1) describing the relative size of the top Y
           margin to the page (overrides y)
         - yb        Float (0->1) describing the relative size of the lower Y
           margin to the page (overrides y)
         - start     Int, the position to begin drawing the diagram at
         - end       Int, the position to stop drawing the diagram at
         - tracklines    Boolean flag to show (or not) lines delineating tracks
           on the diagram
         - cross_track_links List of tuples each with four entries (track A,
           feature A, track B, feature B) to be linked.

        """
        self._parent = parent  # The calling Diagram object

        # Perform 'administrative' tasks of setting up the page
        self.set_page_size(pagesize, orientation)  # Set drawing size
        self.set_margins(x, y, xl, xr, yt, yb)  # Set page margins
        self.set_bounds(start, end)  # Set limits on what will be drawn
        self.tracklines = tracklines  # Set flags
        if cross_track_links is None:
            cross_track_links = []
        else:
            self.cross_track_links = cross_track_links

    def set_page_size(self, pagesize, orientation):
        """Set page size of the drawing..

        Arguments:
         - pagesize      Size of the output image, a tuple of pixels (width,
           height, or a string in the reportlab.lib.pagesizes
           set of ISO sizes.
         - orientation   String: 'landscape' or 'portrait'

        """
        if isinstance(pagesize, str):  # A string, so translate
            pagesize = page_sizes(pagesize)
        elif isinstance(pagesize, tuple):  # A tuple, so don't translate
            pass
        else:
            raise ValueError(f"Page size {pagesize} not recognised")
        shortside, longside = min(pagesize), max(pagesize)

        orientation = orientation.lower()
        if orientation not in ("landscape", "portrait"):
            raise ValueError(f"Orientation {orientation} not recognised")
        if orientation == "landscape":
            self.pagesize = (longside, shortside)
        else:
            self.pagesize = (shortside, longside)

    def set_margins(self, x, y, xl, xr, yt, yb):
        """Set page margins.

        Arguments:
         - x         Float(0->1), Absolute X margin as % of page
         - y         Float(0->1), Absolute Y margin as % of page
         - xl        Float(0->1), Left X margin as % of page
         - xr        Float(0->1), Right X margin as % of page
         - yt        Float(0->1), Top Y margin as % of page
         - yb        Float(0->1), Bottom Y margin as % of page

        Set the page margins as proportions of the page 0->1, and also
        set the page limits x0, y0 and xlim, ylim, and page center
        xorigin, yorigin, as well as overall page width and height
        """
        # Set left, right, top and bottom margins
        xmargin_l = xl or x
        xmargin_r = xr or x
        ymargin_top = yt or y
        ymargin_btm = yb or y

        # Set page limits, center and height/width
        self.x0, self.y0 = self.pagesize[0] * xmargin_l, self.pagesize[1] * ymargin_btm
        self.xlim, self.ylim = (
            self.pagesize[0] * (1 - xmargin_r),
            self.pagesize[1] * (1 - ymargin_top),
        )
        self.pagewidth = self.xlim - self.x0
        self.pageheight = self.ylim - self.y0
        self.xcenter, self.ycenter = (
            self.x0 + self.pagewidth / 2.0,
            self.y0 + self.pageheight / 2.0,
        )

    def set_bounds(self, start, end):
        """Set start and end points for the drawing as a whole.

        Arguments:
         - start - The first base (or feature mark) to draw from
         - end - The last base (or feature mark) to draw to

        """
        low, high = self._parent.range()  # Extent of tracks

        if start is not None and end is not None and start > end:
            start, end = end, start

        if start is None or start < 0:  # Check validity of passed args and
            start = 0  # default to 0
        if end is None or end < 0:
            end = high + 1  # default to track range top limit

        self.start, self.end = int(start), int(end)
        self.length = self.end - self.start + 1

    def is_in_bounds(self, value):
        """Check if given value is within the region selected for drawing.

        Arguments:
         - value - A base position

        """
        if value >= self.start and value <= self.end:
            return 1
        return 0

    def __len__(self):
        """Return the length of the region to be drawn."""
        return self.length

    def _current_track_start_end(self):
        track = self._parent[self.current_track_level]
        if track.start is None:
            start = self.start
        else:
            start = max(self.start, track.start)
        if track.end is None:
            end = self.end
        else:
            end = min(self.end, track.end)
        return start, end

    def _scale_tick_positions(self, interval_name, points_per_base):
        """Return the positions of one class of scale ticks on this track (PRIVATE).

        Arguments:
         - interval_name - "scale_largetick_interval" or
           "scale_smalltick_interval", the track attribute giving the
           number of bases between the ticks
         - points_per_base - the distance on the page, in points, between
           two adjacent bases where the ticks are drawn

        Ticks sit on the multiples of the interval, so they are placed the
        same way whatever part of the sequence is shown. Only those strictly
        inside the current track's start and end are returned, so a track
        limited to a small window of a long diagram costs only its own ticks.

        If two or more ticks would be drawn less than one point apart, none
        are returned and a BiopythonWarning names the interval to raise.
        Ticks are lines one point wide, so ticks that close only merge into
        a solid band, and how many there are is set by the sequence
        coordinates rather than by the page: a single feature ending at 1e11
        in a small file would ask for ten million of them. Zero or one tick
        crowds nothing, so those are returned with no warning, however small
        the spacing.
        """
        track = self._parent[self.current_track_level]
        interval = int(getattr(track, interval_name))
        start, end = self._current_track_start_end()
        # The first multiple of the interval after start. As before, an
        # interval of 0 raises ZeroDivisionError and a negative one draws
        # no ticks.
        first = (floor(start) // interval + 1) * interval
        if interval < 0:
            return range(0)
        ticks = range(first, ceil(end), interval)
        spacing = interval * points_per_base
        # Compare the second tick with the end rather than take len(ticks),
        # which raises OverflowError for a range of over sys.maxsize ticks.
        if spacing < 1 and first + interval < ceil(end):
            warnings.warn(
                f"Not drawing the scale ticks every {interval} bases: they would "
                f"be {spacing:.2g} points apart, too close to draw. Raise "
                f"{interval_name} to draw them.",
                BiopythonWarning,
            )
            return range(0)
        return ticks

    def _init_layout(self):
        """Initialize layout measurements before drawing tracks (PRIVATE)."""
        self.set_track_heights()

    def draw(self):
        """Draw a diagram of the data in the parent Diagram object."""
        self.drawing = Drawing(self.pagesize[0], self.pagesize[1])

        feature_elements = []
        feature_labels = []
        greytrack_bgs = []
        greytrack_labels = []
        scale_axes = []
        scale_labels = []

        self.drawn_tracks = self._parent.get_drawn_levels()
        self._init_layout()

        for track_level in self.drawn_tracks:
            self.current_track_level = track_level
            track = self._parent[track_level]
            gbgs, glabels = self.draw_greytrack(track)
            greytrack_bgs.append(gbgs)
            greytrack_labels.append(glabels)
            features, flabels = self.draw_track(track)
            feature_elements.append(features)
            feature_labels.append(flabels)
            if track.scale:
                axes, slabels = self.draw_scale(track)
                scale_axes.append(axes)
                scale_labels.append(slabels)

        feature_cross_links = []
        for cross_link_obj in self.cross_track_links:
            cross_link_elements = self.draw_cross_link(cross_link_obj)
            if cross_link_elements:
                feature_cross_links.append(cross_link_elements)

        # Groups listed in order of addition to page (from back to front)
        element_groups = [
            greytrack_bgs,
            feature_cross_links,
            feature_elements,
            scale_axes,
            scale_labels,
            feature_labels,
            greytrack_labels,
        ]
        for element_group in element_groups:
            for element_list in element_group:
                for element in element_list:
                    self.drawing.add(element)

        if self.tracklines:
            self.draw_test_tracks()

    def _compute_track_units(self):
        """Return (trackunits, trackunit_sum) for all drawn track levels (PRIVATE)."""
        bot_track = min(min(self.drawn_tracks), 1)
        top_track = max(self.drawn_tracks)

        trackunit_sum = 0
        trackunits = {}
        heightholder = 0
        for track in range(bot_track, top_track + 1):
            try:
                trackheight = self._parent[track].height
            except (KeyError, AttributeError):
                trackheight = 1
            trackunit_sum += trackheight
            trackunits[track] = (heightholder, heightholder + trackheight)
            heightholder += trackheight
        return trackunits, trackunit_sum

    def draw_track(self, track):
        """Return a tuple (list of elements in the track, list of labels in the track)."""
        track_elements = []
        track_labels = []
        set_methods = {FeatureSet: self.draw_feature_set, GraphSet: self.draw_graph_set}
        for data_set in track.get_sets():
            elements, labels = set_methods[data_set.__class__](data_set)
            track_elements += elements
            track_labels += labels
        return track_elements, track_labels

    def draw_feature_set(self, set):
        """Return a tuple (list of feature elements, list of feature labels)."""
        feature_elements = []
        label_elements = []
        for feature in set.get_features():
            if self.is_in_bounds(feature.start) or self.is_in_bounds(feature.end):
                features, labels = self.draw_feature(feature)
                feature_elements += features
                label_elements += labels
        return feature_elements, label_elements

    def draw_graph_set(self, set):
        """Return tuple (list of graph elements, list of graph labels)."""
        elements = []
        style_methods = {
            "line": self.draw_line_graph,
            "heat": self.draw_heat_graph,
            "bar": self.draw_bar_graph,
        }
        for graph in set.get_graphs():
            elements += style_methods[graph.style](graph)
        return elements, []

    def _iter_feature_locations(self, feature):
        """Yield clamped (locstart, locend) spans for a visible feature (PRIVATE)."""
        if feature.hide:
            return
        start, end = self._current_track_start_end()
        for locstart, locend in feature.locations:
            if locend < start:
                continue
            locstart = max(locstart, start)
            if end < locstart:
                continue
            yield locstart, min(locend, end)

    def _draw_scale_ticks(self, track, ctr, trackheight, points_per_base):
        """Draw large and small scale ticks and return (elements, labels) (PRIVATE)."""
        tick_elements = []
        tick_labels = []
        tick_specs = (
            (
                "scale_largetick_interval",
                track.scale_largeticks * trackheight,
                track.scale_largetick_labels,
            ),
            (
                "scale_smalltick_interval",
                track.scale_smallticks * trackheight,
                track.scale_smalltick_labels,
            ),
        )
        for interval_name, ticklen, draw_label in tick_specs:
            for tickpos in self._scale_tick_positions(interval_name, points_per_base):
                tick, label = self.draw_tick(tickpos, ctr, ticklen, track, draw_label)
                tick_elements.append(tick)
                if label is not None:
                    tick_labels.append(label)
        return tick_elements, tick_labels

    def _clamp_cross_link_end(self, start, end, trackobj):
        """Clamp cross-link coordinates to a track's bounds, or return None (PRIVATE)."""
        if trackobj.start is not None:
            if end < trackobj.start:
                return None
            start = max(start, trackobj.start)
        if trackobj.end is not None:
            if trackobj.end < start:
                return None
            end = min(end, trackobj.end)
        return start, end

    def _resolve_cross_link(self, cross_link):
        """Validate and clamp a CrossLink to diagram and track bounds (PRIVATE).

        Returns (trackA, startA, endA, trackB, startB, endB), or None if out of bounds.
        """
        startA, endA = cross_link.startA, cross_link.endA
        startB, endB = cross_link.startB, cross_link.endB

        if not self.is_in_bounds(startA) and not self.is_in_bounds(endA):
            return None
        if not self.is_in_bounds(startB) and not self.is_in_bounds(endB):
            return None

        startA, endA = max(startA, self.start), min(endA, self.end)
        startB, endB = max(startB, self.start), min(endB, self.end)

        tracks = list(self._parent.tracks.values())
        trackobjA = cross_link._trackA(tracks)
        trackobjB = cross_link._trackB(tracks)
        if trackobjA is None:
            raise ValueError("Cross-link feature A is not in any track of this diagram")
        if trackobjB is None:
            raise ValueError("Cross-link feature B is not in any track of this diagram")
        if trackobjA == trackobjB:
            raise NotImplementedError

        clampedA = self._clamp_cross_link_end(startA, endA, trackobjA)
        clampedB = self._clamp_cross_link_end(startB, endB, trackobjB)
        if clampedA is None or clampedB is None:
            return None
        startA, endA = clampedA
        startB, endB = clampedB

        for track_level in self._parent.get_drawn_levels():
            track = self._parent[track_level]
            if track == trackobjA:
                trackA = track_level
            if track == trackobjB:
                trackB = track_level
        if trackA == trackB:
            raise NotImplementedError

        return trackA, startA, endA, trackB, startB, endB
