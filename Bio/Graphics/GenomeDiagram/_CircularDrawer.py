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

"""CircularDrawer module for GenomeDiagram."""

from math import cos
from math import pi
from math import sin

from reportlab.graphics.shapes import ArcPath
from reportlab.graphics.shapes import Circle
from reportlab.graphics.shapes import Line
from reportlab.graphics.shapes import Polygon
from reportlab.lib import colors

from ._AbstractDrawer import _format_tick_label
from ._AbstractDrawer import _graph_axis_labels
from ._AbstractDrawer import _graph_scale_params
from ._AbstractDrawer import _make_label_group
from ._AbstractDrawer import _prepare_sigil_kwargs
from ._AbstractDrawer import _strand_bounds
from ._AbstractDrawer import _stroke_and_fill_colors
from ._AbstractDrawer import AbstractDrawer
from ._AbstractDrawer import draw_polygon
from ._AbstractDrawer import intermediate_points
from ._Colors import _warn_colour_alias
from ._GraphSet import GraphSet


def _rad_to_rl_deg(angle):
    """Convert clockwise-from-vertical radians to ReportLab degrees (PRIVATE)."""
    return 90 - (angle * 180 / pi)


class CircularDrawer(AbstractDrawer):
    """Object for drawing circular diagrams.

    Attributes:
     - tracklines    Boolean for whether to draw lines dilineating tracks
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
     - track_size    Float (0->1) the proportion of the track height to draw in
     - drawing       Drawing canvas
     - drawn_tracks  List of ints denoting which tracks are to be drawn
     - current_track_level   Int denoting which track is currently being drawn
     - track_offsets     Dictionary of number of pixels that each track top,
       center and bottom is offset from the base of a fragment, keyed by track
     - sweep     Float (0->1) the proportion of the circle circumference to
       use for the diagram
     - cross_track_links List of tuples each with four entries (track A,
       feature A, track B, feature B) to be linked.

    """

    def __init__(
        self,
        parent=None,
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
        track_size=0.75,
        circular=1,
        circle_core=0.0,
        cross_track_links=None,
    ):
        """Create CircularDrawer object.

        Arguments:
         - parent    Diagram object containing the data that the drawer
           draws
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
         - track_size    The proportion of the available track height that
           should be taken up in drawing
         - circular      Boolean flaw to show whether the passed sequence is
           circular or not
         - circle_core   The proportion of the available radius to leave
           empty at the center of a circular diagram (0 to 1).
         - cross_track_links List of tuples each with four entries (track A,
           feature A, track B, feature B) to be linked.

        """
        AbstractDrawer.__init__(
            self,
            parent,
            pagesize,
            orientation,
            x,
            y,
            xl,
            xr,
            yt,
            yb,
            start,
            end,
            tracklines,
            cross_track_links,
        )

        self.track_size = track_size
        self.circle_core = circle_core
        self.sweep = 1.0 if circular else 0.9

    def _polar_sc(self, radius, sinval, cosval):
        """Convert (radius, sin, cos) to canvas (x, y) coordinates (PRIVATE)."""
        return self.xcenter + radius * sinval, self.ycenter + radius * cosval

    def set_track_heights(self):
        """Initialize track heights.

        Since tracks may not be of identical heights, the bottom and top
        radius for each track is stored in a dictionary - self.track_radii,
        keyed by track number
        """
        trackunits, trackunit_sum = self._compute_track_units()
        max_radius = 0.5 * min(self.pagewidth, self.pageheight)
        trackunit_height = max_radius * (1 - self.circle_core) / trackunit_sum
        track_core = max_radius * self.circle_core
        track_crop = trackunit_height * (1 - self.track_size) / 2.0

        self.track_radii = {}
        for track, (unit_btm, unit_top) in trackunits.items():
            top = unit_top * trackunit_height - track_crop + track_core
            btm = unit_btm * trackunit_height + track_crop + track_core
            ctr = btm + (top - btm) / 2.0
            self.track_radii[track] = (btm, ctr, top)

    def draw_feature(self, feature):
        """Return list of feature elements and list of labels for them."""
        feature_elements = []
        label_elements = []
        for locstart, locend in self._iter_feature_locations(feature):
            feature_sigil, label = self.get_feature_sigil(feature, locstart, locend)
            feature_elements.append(feature_sigil)
            if label is not None:
                label_elements.append(label)
        return feature_elements, label_elements

    def _feature_label(self, feature, locstart, locend, btm, top):
        """Build a radial label Group for a circular feature, or None (PRIVATE)."""
        if not feature.label:
            return None

        start_info = self.canvas_angle(locstart)
        end_info = self.canvas_angle(locend)
        mid_info = self.canvas_angle((locend + locstart) / 2)
        startangle = start_info[0]
        strand = feature.label_strand or feature.location.strand

        if feature.label_position in ("start", "5'", "left"):
            base_angle, cosval, sinval = start_info if strand != -1 else end_info
        elif feature.label_position in ("middle", "center", "centre"):
            base_angle, cosval, sinval = mid_info
        elif feature.label_position in ("end", "3'", "right"):
            base_angle, cosval, sinval = end_info if strand != -1 else start_info
        elif startangle < pi:
            base_angle, cosval, sinval = end_info
        else:
            base_angle, cosval, sinval = start_info

        label_angle = base_angle + 0.5 * pi  # Make text radial
        radius = top if strand != -1 else btm
        text_anchor = None
        if startangle < pi:
            label_angle -= pi
            if strand == -1:
                text_anchor = "end"
        elif strand != -1:
            text_anchor = "end"

        x_pos, y_pos = self._polar_sc(radius, sinval, cosval)
        coslabel, sinlabel = cos(label_angle), sin(label_angle)
        # The spaces are a hack to force a little space between the label
        # and the edge of the feature
        return _make_label_group(
            f" {feature.name.strip()} ",
            feature.label_font,
            feature.label_size,
            feature.label_color,
            (coslabel, -sinlabel, sinlabel, coslabel, x_pos, y_pos),
            text_anchor=text_anchor,
        )

    def get_feature_sigil(self, feature, locstart, locend, **kwargs):
        """Return graphics for feature, and any required label for it.

        Arguments:
         - feature       Feature object
         - locstart      The start position of the feature
         - locend        The end position of the feature

        """
        btm, ctr, top = self.track_radii[self.current_track_level]
        startangle = self.canvas_angle(locstart)[0]
        endangle = self.canvas_angle(locend)[0]

        draw_methods = {
            "BOX": self._draw_sigil_box,
            "OCTO": self._draw_sigil_cut_corner_box,
            "JAGGY": self._draw_sigil_jaggy,
            "ARROW": self._draw_sigil_arrow,
            "BIGARROW": self._draw_sigil_big_arrow,
        }
        method = draw_methods[feature.sigil]
        _prepare_sigil_kwargs(feature, kwargs)

        sigil = method(
            btm,
            ctr,
            top,
            startangle,
            endangle,
            feature.location.strand,
            color=feature.color,
            border=feature.border,
            **kwargs,
        )
        return sigil, self._feature_label(feature, locstart, locend, btm, top)

    def draw_cross_link(self, cross_link):
        """Draw a cross-link between features."""
        resolved = self._resolve_cross_link(cross_link)
        if resolved is None:
            return None
        trackA, startA, endA, trackB, startB, endB = resolved

        startangleA = self.canvas_angle(startA)[0]
        startangleB = self.canvas_angle(startB)[0]
        endangleA = self.canvas_angle(endA)[0]
        endangleB = self.canvas_angle(endB)[0]

        btmA, ctrA, topA = self.track_radii[trackA]
        btmB, ctrB, topB = self.track_radii[trackB]
        radiusA, radiusB = (topA, btmB) if ctrA < ctrB else (btmA, topB)

        return [
            self._draw_arc_poly(
                radiusA,
                radiusB,
                startangleA,
                endangleA,
                startangleB,
                endangleB,
                cross_link.color,
                cross_link.border,
                cross_link.flip,
            )
        ]

    def draw_line_graph(self, graph):
        """Return line graph as list of drawable elements.

        Arguments:
         - graph     GraphData object

        """
        line_elements = []
        btm, ctr, top = self.track_radii[self.current_track_level]
        midval, trackheight, resolution = _graph_scale_params(graph, btm, top)

        start, end = self._current_track_start_end()
        data = graph[start:end]
        if not data:
            return []

        pos, val = data[0]
        _, lastcos, lastsin = self.canvas_angle(pos)
        posheight = trackheight * (val - midval) / resolution + ctr
        lastx, lasty = self._polar_sc(posheight, lastsin, lastcos)

        for pos, val in data:
            _, poscos, possin = self.canvas_angle(pos)
            posheight = trackheight * (val - midval) / resolution + ctr
            x, y = self._polar_sc(posheight, possin, poscos)
            line_elements.append(
                Line(
                    lastx,
                    lasty,
                    x,
                    y,
                    strokeColor=graph.poscolor,
                    strokeWidth=graph.linewidth,
                )
            )
            lastx, lasty = x, y
        return line_elements

    def draw_bar_graph(self, graph):
        """Return list of drawable elements for a bar graph.

        Arguments:
         - graph     Graph object

        """
        bar_elements = []
        btm, ctr, top = self.track_radii[self.current_track_level]
        midval, trackheight, resolution = _graph_scale_params(
            graph, btm, top, default_zero_resolution=True
        )

        start, end = self._current_track_start_end()
        data = intermediate_points(start, end, graph[start:end])
        if not data:
            return []

        for pos0, pos1, val in data:
            pos0angle = self.canvas_angle(pos0)[0]
            pos1angle = self.canvas_angle(pos1)[0]
            barval = trackheight * (val - midval) / resolution
            barcolor = graph.poscolor if barval >= 0 else graph.negcolor
            bar_elements.append(
                self._draw_arc(ctr, ctr + barval, pos0angle, pos1angle, barcolor)
            )
        return bar_elements

    def draw_heat_graph(self, graph):
        """Return list of drawable elements for the heat graph.

        Arguments:
         - graph     Graph object

        """
        heat_elements = []
        data_quartiles = graph.quartiles()
        minval, maxval = data_quartiles[0], data_quartiles[4]
        btm, _ctr, top = self.track_radii[self.current_track_level]

        start, end = self._current_track_start_end()
        data = intermediate_points(start, end, graph[start:end])

        for pos0, pos1, val in data:
            pos0angle = self.canvas_angle(pos0)[0]
            pos1angle = self.canvas_angle(pos1)[0]
            heat = colors.linearlyInterpolatedColor(
                graph.poscolor, graph.negcolor, maxval, minval, val
            )
            heat_elements.append(
                self._draw_arc(btm, top, pos0angle, pos1angle, heat, border=heat)
            )
        return heat_elements

    def _draw_scale_axis(self, track, btm, ctr, top, start, end):
        """Draw circular scale axis arc/circle and end markers (PRIVATE)."""
        if track.start is not None or track.end is not None:
            startangle, startcos, startsin = self.canvas_angle(start)
            endangle, endcos, endsin = self.canvas_angle(end)
            arc_start = _rad_to_rl_deg(endangle)
            arc_end = _rad_to_rl_deg(startangle)
        elif self.sweep < 1:
            startcos, startsin = 1.0, 0.0
            alpha = 2 * pi * self.sweep
            endcos, endsin = cos(alpha), sin(alpha)
            arc_start = 90 - 360 * self.sweep
            arc_end = 90
        else:
            return [
                Circle(
                    self.xcenter,
                    self.ycenter,
                    ctr,
                    strokeColor=track.scale_color,
                    fillColor=None,
                )
            ]

        p = ArcPath(strokeColor=track.scale_color, fillColor=None)
        p.addArc(self.xcenter, self.ycenter, ctr, arc_start, arc_end)
        s0 = self._polar_sc(btm, startsin, startcos)
        s1 = self._polar_sc(top, startsin, startcos)
        e0 = self._polar_sc(btm, endsin, endcos)
        e1 = self._polar_sc(top, endsin, endcos)
        return [
            p,
            Line(*s0, *s1, strokeColor=track.scale_color),
            Line(*e0, *e1, strokeColor=track.scale_color),
        ]

    def _draw_scale_axis_labels(self, track, btm, top, start, end):
        """Draw radial Y-axis lines and min/mid/max labels for GraphSets (PRIVATE)."""
        elements = []
        labels = []
        startangle = self.canvas_angle(start)[0]
        endangle = self.canvas_angle(end)[0]
        for data_set in track.get_sets():
            if data_set.__class__ is not GraphSet:
                continue
            min_str, mid_str, max_str = _graph_axis_labels(
                data_set, include_default_mid=True
            )
            for n in range(7):
                angle = n * 1.0471975511965976
                if angle < startangle or endangle < angle:
                    continue
                ticksin, tickcos = sin(angle), cos(angle)
                x0, y0 = self._polar_sc(btm, ticksin, tickcos)
                x1, y1 = self._polar_sc(top, ticksin, tickcos)
                elements.append(Line(x0, y0, x1, y1, strokeColor=track.scale_color))
                xmid, ymid = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                for text, x, y in (
                    (min_str, x0, y0),
                    (max_str, x1, y1),
                    (mid_str, xmid, ymid),
                ):
                    labels.append(
                        _make_label_group(
                            text,
                            track.scale_font,
                            track.scale_fontsize,
                            track.scale_color,
                            (tickcos, -ticksin, ticksin, tickcos, x, y),
                            text_anchor="middle",
                        )
                    )
        return elements, labels

    def draw_scale(self, track):
        """Return list of elements in the scale and list of their labels.

        Arguments:
         - track     Track object

        """
        if not track.scale:
            return [], []

        btm, ctr, top = self.track_radii[self.current_track_level]
        trackheight = top - ctr
        start, end = self._current_track_start_end()

        scale_elements = self._draw_scale_axis(track, btm, ctr, top, start, end)
        scale_labels = []

        if track.scale_ticks:
            # Ticks start on the scale circle, radius ctr, where canvas_angle
            # puts self.length bases round self.sweep of the circumference
            points_per_base = 2 * pi * ctr * self.sweep / self.length
            tick_elems, tick_labels = self._draw_scale_ticks(
                track, ctr, trackheight, points_per_base
            )
            scale_elements += tick_elems
            scale_labels += tick_labels

        if track.axis_labels:
            axis_elems, axis_labels = self._draw_scale_axis_labels(
                track, btm, top, start, end
            )
            scale_elements += axis_elems
            scale_labels += axis_labels

        return scale_elements, scale_labels

    def draw_tick(self, tickpos, ctr, ticklen, track, draw_label):
        """Return drawing element for a tick on the scale.

        Arguments:
         - tickpos   Int, position of the tick on the sequence
         - ctr       Float, Y co-ord of the center of the track
         - ticklen   How long to draw the tick
         - track     Track, the track the tick is drawn on
         - draw_label    Boolean, write the tick label?

        """
        tickangle, tickcos, ticksin = self.canvas_angle(tickpos)
        x0, y0 = self._polar_sc(ctr, ticksin, tickcos)
        x1, y1 = self._polar_sc(ctr + ticklen, ticksin, tickcos)
        tick = Line(x0, y0, x1, y1, strokeColor=track.scale_color)
        if not draw_label:
            return tick, None
        labelgroup = _make_label_group(
            _format_tick_label(tickpos, track.scale_format),
            track.scale_font,
            track.scale_fontsize,
            track.scale_color,
            (1, 0, 0, 1, x1, y1),
            text_anchor="end" if tickangle > pi else None,
        )
        return tick, labelgroup

    def draw_test_tracks(self):
        """Draw blue test tracks with grene line down their center."""
        for track in self.drawn_tracks:
            btm, ctr, top = self.track_radii[track]
            for radius, color in (
                (top, colors.blue),
                (ctr, colors.green),
                (btm, colors.blue),
            ):
                self.drawing.add(
                    Circle(
                        self.xcenter,
                        self.ycenter,
                        radius,
                        strokeColor=color,
                        fillColor=None,
                    )
                )

    def draw_greytrack(self, track):
        """Drawing element for grey background to passed Track object."""
        if not track.greytrack:
            return [], []

        greytrack_bgs = []
        greytrack_labels = []
        btm, ctr, top = self.track_radii[self.current_track_level]

        start, end = self._current_track_start_end()
        startangle = self.canvas_angle(start)[0]
        endangle = self.canvas_angle(end)[0]
        bg_color = colors.Color(0.96, 0.96, 0.96)

        if track.start is not None or track.end is not None:
            greytrack_bgs.append(
                self._draw_arc(btm, top, startangle, endangle, bg_color)
            )
        elif self.sweep < 1:
            greytrack_bgs.append(
                self._draw_arc(btm, top, 0, 2 * pi * self.sweep, bg_color)
            )
        else:
            greytrack_bgs.append(
                Circle(
                    self.xcenter,
                    self.ycenter,
                    ctr,
                    strokeColor=bg_color,
                    fillColor=None,
                    strokeWidth=top - btm,
                )
            )

        if track.greytrack_labels:
            labelstep = self.length // track.greytrack_labels
            for pos in range(self.start, self.end, labelstep):
                theta, costheta, sintheta = self.canvas_angle(pos)
                if theta < startangle or endangle < theta:
                    continue
                x, y = self._polar_sc(btm, sintheta, costheta)
                if self.length - x <= labelstep:
                    continue
                labelangle = theta - pi / 2
                text_anchor = None
                if theta > pi:
                    text_anchor = "end"
                    labelangle += pi
                cosA, sinA = cos(labelangle), sin(labelangle)
                greytrack_labels.append(
                    _make_label_group(
                        track.name,
                        track.greytrack_font,
                        track.greytrack_fontsize,
                        track.greytrack_fontcolor,
                        (cosA, -sinA, sinA, cosA, x, y),
                        text_anchor=text_anchor,
                    )
                )

        return greytrack_bgs, greytrack_labels

    def canvas_angle(self, base):
        """Given base-pair position, return (angle, cosine, sin) (PRIVATE)."""
        angle = self.sweep * 2 * pi * (base - self.start) / self.length
        return (angle, cos(angle), sin(angle))

    def _draw_sigil_box(
        self, bottom, center, top, startangle, endangle, strand, **kwargs
    ):
        """Draw BOX sigil (PRIVATE)."""
        inner_radius, outer_radius = _strand_bounds(bottom, center, top, strand)
        return self._draw_arc(
            inner_radius, outer_radius, startangle, endangle, **kwargs
        )

    def _draw_arc(
        self,
        inner_radius,
        outer_radius,
        startangle,
        endangle,
        color,
        border=None,
        colour=None,
        **kwargs,
    ):
        """Return closed path describing an arc box (PRIVATE).

        Arguments:
         - inner_radius  Float distance of inside of arc from drawing center
         - outer_radius  Float distance of outside of arc from drawing center
         - startangle    Float angle subtended by start of arc at drawing center
           (in radians)
         - endangle      Float angle subtended by end of arc at drawing center
           (in radians)
         - color        colors.Color object for arc (overridden by deprecated
           argument with UK spelling, colour).

        Returns a closed path object describing an arced box corresponding to
        the passed values.  For very small angles, a simple four sided
        polygon is used.
        """
        if colour is not None:
            _warn_colour_alias("colour", "color")
            color = colour

        strokecolor, color = _stroke_and_fill_colors(color, border)

        if abs(endangle - startangle) > 0.01:
            p = ArcPath(strokeColor=strokecolor, fillColor=color, strokewidth=0)
            arc_start, arc_end = _rad_to_rl_deg(endangle), _rad_to_rl_deg(startangle)
            p.addArc(
                self.xcenter,
                self.ycenter,
                inner_radius,
                arc_start,
                arc_end,
                moveTo=True,
            )
            p.addArc(
                self.xcenter,
                self.ycenter,
                outer_radius,
                arc_start,
                arc_end,
                reverse=True,
            )
            p.closePath()
            return p

        # Cheat and just use a four sided polygon.
        startcos, startsin = cos(startangle), sin(startangle)
        endcos, endsin = cos(endangle), sin(endangle)
        points = [
            self._polar_sc(inner_radius, startsin, startcos),
            self._polar_sc(inner_radius, endsin, endcos),
            self._polar_sc(outer_radius, endsin, endcos),
            self._polar_sc(outer_radius, startsin, startcos),
        ]
        return draw_polygon(points, color, border)

    def _draw_arc_line(
        self, path, start_radius, end_radius, start_angle, end_angle, move=False
    ):
        """Add a list of points to a path object (PRIVATE).

        Assumes angles given are in degrees!

        Represents what would be a straight line on a linear diagram.
        """
        x0, y0 = self.xcenter, self.ycenter
        radius_diff = end_radius - start_radius
        angle_diff = end_angle - start_angle
        dx = 0.01  # heuristic
        a = start_angle * pi / 180
        start_pt = (x0 + start_radius * cos(a), y0 + start_radius * sin(a))
        if move:
            path.moveTo(*start_pt)
        else:
            path.lineTo(*start_pt)
        x = dx
        while x < 1:
            r = start_radius + x * radius_diff
            a = (start_angle + x * angle_diff) * pi / 180
            path.lineTo(x0 + r * cos(a), y0 + r * sin(a))
            x += dx
        a = end_angle * pi / 180
        path.lineTo(x0 + end_radius * cos(a), y0 + end_radius * sin(a))

    def _draw_arc_poly(
        self,
        inner_radius,
        outer_radius,
        inner_startangle,
        inner_endangle,
        outer_startangle,
        outer_endangle,
        color,
        border=None,
        flip=False,
        **kwargs,
    ):
        """Return polygon path describing an arc."""
        strokecolor, color = _stroke_and_fill_colors(color, border)

        if (
            abs(inner_endangle - outer_startangle) > 0.01
            or abs(outer_endangle - inner_startangle) > 0.01
            or abs(inner_startangle - outer_startangle) > 0.01
        ):
            p = ArcPath(
                strokeColor=strokecolor,
                fillColor=color,
                strokeLineJoin=1,  # 1=round
                strokewidth=0,
            )
            i_start = _rad_to_rl_deg(inner_startangle)
            i_end = _rad_to_rl_deg(inner_endangle)
            o_start = _rad_to_rl_deg(outer_startangle)
            o_end = _rad_to_rl_deg(outer_endangle)
            p.addArc(
                self.xcenter,
                self.ycenter,
                inner_radius,
                i_end,
                i_start,
                moveTo=True,
                reverse=True,
            )
            if flip:
                self._draw_arc_line(p, inner_radius, outer_radius, i_end, o_start)
                p.addArc(
                    self.xcenter,
                    self.ycenter,
                    outer_radius,
                    o_end,
                    o_start,
                    reverse=True,
                )
                self._draw_arc_line(p, outer_radius, inner_radius, o_end, i_start)
            else:
                self._draw_arc_line(p, inner_radius, outer_radius, i_end, o_end)
                p.addArc(
                    self.xcenter,
                    self.ycenter,
                    outer_radius,
                    o_end,
                    o_start,
                    reverse=False,
                )
                self._draw_arc_line(p, outer_radius, inner_radius, o_start, i_start)
            p.closePath()
            return p

        # Cheat and just use a four sided polygon.
        points = [
            self._polar_sc(inner_radius, sin(inner_startangle), cos(inner_startangle)),
            self._polar_sc(inner_radius, sin(inner_endangle), cos(inner_endangle)),
            self._polar_sc(outer_radius, sin(outer_endangle), cos(outer_endangle)),
            self._polar_sc(outer_radius, sin(outer_startangle), cos(outer_startangle)),
        ]
        return draw_polygon(points, color, border, strokeLineJoin=1)

    def _draw_sigil_cut_corner_box(
        self,
        bottom,
        center,
        top,
        startangle,
        endangle,
        strand,
        color,
        border=None,
        corner=0.5,
        **kwargs,
    ):
        """Draw OCTO sigil, box with corners cut off (PRIVATE)."""
        inner_radius, outer_radius = _strand_bounds(bottom, center, top, strand)
        strokecolor, color = _stroke_and_fill_colors(color, border)

        startangle, endangle = min(startangle, endangle), max(startangle, endangle)
        angle = endangle - startangle
        middle_radius = 0.5 * (inner_radius + outer_radius)
        boxheight = outer_radius - inner_radius

        corner_len = min(0.5 * boxheight, 0.5 * boxheight * corner)
        shaft_inner_radius = inner_radius + corner_len
        shaft_outer_radius = outer_radius - corner_len
        cornerangle_delta = max(
            0.0, min(abs(boxheight) * 0.5 * corner / middle_radius, abs(angle * 0.5))
        )

        startcos, startsin = cos(startangle), sin(startangle)
        endcos, endsin = cos(endangle), sin(endangle)
        arc_start = _rad_to_rl_deg(endangle - cornerangle_delta)
        arc_end = _rad_to_rl_deg(startangle + cornerangle_delta)

        p = ArcPath(
            strokeColor=strokecolor,
            fillColor=color,
            strokeLineJoin=1,  # 1=round
            strokewidth=0,
            **kwargs,
        )
        p.addArc(
            self.xcenter, self.ycenter, inner_radius, arc_start, arc_end, moveTo=True
        )
        # Corner edge - straight lines assumes small angle!
        p.lineTo(*self._polar_sc(shaft_inner_radius, startsin, startcos))
        p.lineTo(*self._polar_sc(shaft_outer_radius, startsin, startcos))
        p.addArc(
            self.xcenter, self.ycenter, outer_radius, arc_start, arc_end, reverse=True
        )
        p.lineTo(*self._polar_sc(shaft_outer_radius, endsin, endcos))
        p.lineTo(*self._polar_sc(shaft_inner_radius, endsin, endcos))
        p.closePath()
        return p

    def _draw_sigil_arrow(
        self, bottom, center, top, startangle, endangle, strand, **kwargs
    ):
        """Draw ARROW sigil (PRIVATE)."""
        inner_radius, outer_radius = _strand_bounds(bottom, center, top, strand)
        orientation = "left" if strand == -1 else "right"
        return self._draw_arc_arrow(
            inner_radius,
            outer_radius,
            startangle,
            endangle,
            orientation=orientation,
            **kwargs,
        )

    def _draw_sigil_big_arrow(
        self, bottom, center, top, startangle, endangle, strand, **kwargs
    ):
        """Draw BIGARROW sigil, like ARROW but straddles the axis (PRIVATE)."""
        orientation = "left" if strand == -1 else "right"
        return self._draw_arc_arrow(
            bottom, top, startangle, endangle, orientation=orientation, **kwargs
        )

    def _draw_arc_arrow(
        self,
        inner_radius,
        outer_radius,
        startangle,
        endangle,
        color,
        border=None,
        shaft_height_ratio=0.4,
        head_length_ratio=0.5,
        orientation="right",
        colour=None,
        **kwargs,
    ):
        """Draw an arrow along an arc (PRIVATE)."""
        if colour is not None:
            _warn_colour_alias("colour", "color")
            color = colour

        strokecolor, color = _stroke_and_fill_colors(color, border)

        startangle, endangle = min(startangle, endangle), max(startangle, endangle)
        if orientation not in ("left", "right"):
            raise ValueError(
                f"Invalid orientation {orientation!r}, should be 'left' or 'right'"
            )

        angle = endangle - startangle
        middle_radius = 0.5 * (inner_radius + outer_radius)
        boxheight = outer_radius - inner_radius
        shaft_height = boxheight * shaft_height_ratio
        shaft_inner_radius = middle_radius - 0.5 * shaft_height
        shaft_outer_radius = middle_radius + 0.5 * shaft_height
        headangle_delta = max(
            0.0, min(abs(boxheight) * head_length_ratio / middle_radius, abs(angle))
        )
        headangle = (
            endangle - headangle_delta
            if orientation == "right"
            else startangle + headangle_delta
        )
        headangle = max(min(headangle, endangle), startangle)

        startcos, startsin = cos(startangle), sin(startangle)
        headcos, headsin = cos(headangle), sin(headangle)
        endcos, endsin = cos(endangle), sin(endangle)

        if 0.5 >= abs(angle) and abs(headangle_delta) >= abs(angle):
            # Small angle and all head: cheat and use a triangle.
            if orientation == "right":
                base_sin, base_cos, tip_sin, tip_cos = (
                    startsin,
                    startcos,
                    endsin,
                    endcos,
                )
            else:
                base_sin, base_cos, tip_sin, tip_cos = (
                    endsin,
                    endcos,
                    startsin,
                    startcos,
                )
            x1, y1 = self._polar_sc(inner_radius, base_sin, base_cos)
            x2, y2 = self._polar_sc(outer_radius, base_sin, base_cos)
            x3, y3 = self._polar_sc(middle_radius, tip_sin, tip_cos)
            return Polygon(
                [x1, y1, x2, y2, x3, y3],
                strokeColor=border or color,
                fillColor=color,
                strokeLineJoin=1,  # 1=round, not mitre!
                strokewidth=0,
            )

        if orientation == "right":
            arc_start, arc_end = _rad_to_rl_deg(headangle), _rad_to_rl_deg(startangle)
            inner_rev, outer_rev = False, True
            tip_angle, tip_sin, tip_cos = endangle, endsin, endcos
        else:
            arc_start, arc_end = _rad_to_rl_deg(endangle), _rad_to_rl_deg(headangle)
            inner_rev, outer_rev = True, False
            tip_angle, tip_sin, tip_cos = startangle, startsin, startcos

        p = ArcPath(
            strokeColor=strokecolor,
            fillColor=color,
            strokeLineJoin=1,  # 1=round
            strokewidth=0,
            **kwargs,
        )
        p.addArc(
            self.xcenter,
            self.ycenter,
            shaft_inner_radius,
            arc_start,
            arc_end,
            moveTo=True,
            reverse=inner_rev,
        )
        p.addArc(
            self.xcenter,
            self.ycenter,
            shaft_outer_radius,
            arc_start,
            arc_end,
            reverse=outer_rev,
        )
        if abs(angle) < 0.5:
            p.lineTo(*self._polar_sc(outer_radius, headsin, headcos))
            p.lineTo(*self._polar_sc(middle_radius, tip_sin, tip_cos))
            p.lineTo(*self._polar_sc(inner_radius, headsin, headcos))
        else:
            head_deg, tip_deg = _rad_to_rl_deg(headangle), _rad_to_rl_deg(tip_angle)
            self._draw_arc_line(p, outer_radius, middle_radius, head_deg, tip_deg)
            self._draw_arc_line(p, middle_radius, inner_radius, tip_deg, head_deg)
        p.closePath()
        return p

    def _draw_sigil_jaggy(
        self,
        bottom,
        center,
        top,
        startangle,
        endangle,
        strand,
        color,
        border=None,
        **kwargs,
    ):
        """Draw JAGGY sigil (PRIVATE).

        Although we may in future expose the head/tail jaggy lengths, for now
        both the left and right edges are drawn jagged.
        """
        inner_radius, outer_radius = _strand_bounds(bottom, center, top, strand)
        teeth = 2 if strand in (1, -1) else 4
        strokecolor, color = _stroke_and_fill_colors(color, border)

        startangle, endangle = min(startangle, endangle), max(startangle, endangle)
        angle = endangle - startangle
        height = outer_radius - inner_radius
        tooth_angle = min(height / (center * teeth), angle * 0.5)
        headangle = max(endangle - tooth_angle, startangle)
        tailangle = min(min(startangle + tooth_angle, endangle), headangle)

        start_deg = _rad_to_rl_deg(startangle)
        tail_deg = _rad_to_rl_deg(tailangle)
        head_deg = _rad_to_rl_deg(headangle)
        end_deg = _rad_to_rl_deg(endangle)

        p = ArcPath(
            strokeColor=strokecolor,
            fillColor=color,
            strokeLineJoin=1,  # 1=round
            strokewidth=0,
            **kwargs,
        )
        p.addArc(
            self.xcenter, self.ycenter, inner_radius, head_deg, tail_deg, moveTo=True
        )
        for i in range(teeth):
            r0 = inner_radius + i * height / teeth
            r1 = inner_radius + (i + 1) * height / teeth
            p.addArc(self.xcenter, self.ycenter, r0, tail_deg, start_deg)
            self._draw_arc_line(p, r0, r1, start_deg, tail_deg)
        p.addArc(
            self.xcenter, self.ycenter, outer_radius, head_deg, tail_deg, reverse=True
        )
        for i in range(teeth):
            r0 = outer_radius - i * height / teeth
            r1 = outer_radius - (i + 1) * height / teeth
            p.addArc(self.xcenter, self.ycenter, r0, end_deg, head_deg, reverse=True)
            self._draw_arc_line(p, r0, r1, end_deg, head_deg)
        p.closePath()
        return p
