# Copyright 2003-2008 by Leighton Pritchard.  All rights reserved.
# Revisions copyright 2008-2009 by Peter Cock.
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

"""Linear Drawer module.

Provides:
 - LinearDrawer -  Drawing object for linear diagrams

For drawing capabilities, this module uses reportlab to draw and write
the diagram: http://www.reportlab.com
"""

from math import ceil

from reportlab.graphics.shapes import Group
from reportlab.graphics.shapes import Line
from reportlab.graphics.shapes import Polygon
from reportlab.graphics.shapes import String
from reportlab.lib import colors

from ._AbstractDrawer import _format_tick_label
from ._AbstractDrawer import _graph_axis_labels
from ._AbstractDrawer import _graph_scale_params
from ._AbstractDrawer import _make_label_group
from ._AbstractDrawer import _prepare_sigil_kwargs
from ._AbstractDrawer import _strand_bounds
from ._AbstractDrawer import _stroke_and_fill_colors
from ._AbstractDrawer import AbstractDrawer
from ._AbstractDrawer import angle2trig
from ._AbstractDrawer import deduplicate
from ._AbstractDrawer import draw_arrow
from ._AbstractDrawer import draw_box
from ._AbstractDrawer import draw_cut_corner_box
from ._AbstractDrawer import intermediate_points
from ._GraphSet import GraphSet


class LinearDrawer(AbstractDrawer):
    """Linear Drawer.

    Inherits from:
     - AbstractDrawer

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
     - length        Int, size of sequence to be drawn
     - fragments     Int, number of fragments into which to divide the
       drawn sequence
     - fragment_size Float (0->1) the proportion of the fragment height to
       draw in
     - track_size    Float (0->1) the proportion of the track height to
       draw in
     - drawing       Drawing canvas
     - drawn_tracks  List of ints denoting which tracks are to be drawn
     - current_track_level   Int denoting which track is currently being
       drawn
     - fragment_height   Float total fragment height in pixels
     - fragment_bases    Int total fragment length in bases
     - fragment_lines    Dictionary of top and bottom y-coords of fragment,
       keyed by fragment number
     - fragment_limits   Dictionary of start and end bases of each fragment,
       keyed by fragment number
     - track_offsets     Dictionary of number of pixels that each track top,
       center and bottom is offset from the base of a fragment, keyed by track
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
        fragments=10,
        fragment_size=None,
        track_size=0.75,
        cross_track_links=None,
    ):
        """Initialize.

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
         - fragments Int, the number of equal fragments into which the
           sequence should be divided for drawing
         - fragment_size Float(0->1) The proportion of the available height
           for the fragment that should be taken up in drawing
         - track_size    The proportion of the available track height that
           should be taken up in drawing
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

        # Useful measurements on the page
        self.fragments = fragments
        if fragment_size is not None:
            self.fragment_size = fragment_size
        elif self.fragments == 1:
            # For single fragments, default to full height
            self.fragment_size = 1
        else:
            # Otherwise keep a 10% gap between fragments
            self.fragment_size = 0.9
        self.track_size = track_size

    def _init_layout(self):
        """Initialize fragments and track heights before drawing (PRIVATE)."""
        self.init_fragments()
        self.set_track_heights()

    def init_fragments(self):
        """Initialize useful values for positioning diagram elements."""
        self.fragment_height = self.pageheight / self.fragments
        self.fragment_bases = ceil(self.length / self.fragments)

        # Holds bottom and top line locations of fragments, keyed by fragment number
        self.fragment_lines = {}
        fragment_crop = (1 - self.fragment_size) / 2
        fragy = self.ylim
        for fragment in range(self.fragments):
            fragtop = fragy - fragment_crop * self.fragment_height
            fragbtm = fragy - (1 - fragment_crop) * self.fragment_height
            self.fragment_lines[fragment] = (fragbtm, fragtop)
            fragy -= self.fragment_height

        # Holds first and last base positions in a fragment, keyed by fragment number
        self.fragment_limits = {}
        fragment_step = int(self.fragment_bases)
        for fragment_count, marker in enumerate(
            range(int(self.start), int(self.end), fragment_step)
        ):
            self.fragment_limits[fragment_count] = (marker, marker + fragment_step)

    def set_track_heights(self):
        """Set track heights.

        Since tracks may not be of identical heights, the bottom and top
        offsets of each track relative to the fragment top and bottom is
        stored in a dictionary - self.track_offsets, keyed by track number.
        """
        trackunits, trackunit_sum = self._compute_track_units()
        trackunit_height = self.fragment_height * self.fragment_size / trackunit_sum
        track_crop = trackunit_height * (1 - self.track_size) / 2.0
        if not track_crop >= 0:
            raise ValueError(
                "Cannot lay out the tracks: expected track_size and fragment_size "
                "between 0 and 1, fragments at least 1 and positive track heights; "
                f"got track_size={self.track_size!r}, "
                f"fragment_size={self.fragment_size!r}, fragments={self.fragments!r}"
            )

        self.track_offsets = {}
        for track, (unit_btm, unit_top) in trackunits.items():
            top = unit_top * trackunit_height - track_crop
            btm = unit_btm * trackunit_height + track_crop
            ctr = btm + (top - btm) / 2.0
            self.track_offsets[track] = (btm, ctr, top)

    def draw_test_tracks(self):
        """Draw test tracks.

        Draw red lines indicating the top and bottom of each fragment,
        and blue ones indicating tracks to be drawn.
        """
        for fbtm, ftop in self.fragment_lines.values():
            self.drawing.add(
                Line(self.x0, ftop, self.xlim, ftop, strokeColor=colors.red)
            )
            self.drawing.add(
                Line(self.x0, fbtm, self.xlim, fbtm, strokeColor=colors.red)
            )
            for track in self.drawn_tracks:
                btm, ctr, top = self.track_offsets[track]
                for offset, color in (
                    (top, colors.blue),
                    (ctr, colors.green),
                    (btm, colors.blue),
                ):
                    y = fbtm + offset
                    self.drawing.add(Line(self.x0, y, self.xlim, y, strokeColor=color))

    def draw_tick(self, tickpos, ctr, ticklen, track, draw_label):
        """Draw tick.

        Arguments:
         - tickpos   Int, position of the tick on the sequence
         - ctr       Float, Y co-ord of the center of the track
         - ticklen   How long to draw the tick
         - track     Track, the track the tick is drawn on
         - draw_label    Boolean, write the tick label?

        Returns a drawing element that is the tick on the scale
        """
        if self.start >= tickpos >= self.end:
            raise RuntimeError(
                "Tick at %i, but showing %i to %i" % (tickpos, self.start, self.end)
            )
        if not (
            (track.start is None or track.start <= tickpos)
            and (track.end is None or tickpos <= track.end)
        ):
            raise RuntimeError(
                "Tick at %i, but showing %r to %r for track"
                % (tickpos, track.start, track.end)
            )
        fragment, tickx = self.canvas_location(tickpos)
        assert fragment >= 0, "Fragment %i, tickpos %i" % (fragment, tickpos)
        tctr = ctr + self.fragment_lines[fragment][0]
        tickx += self.x0
        ticktop = tctr + ticklen
        tick = Line(tickx, tctr, tickx, ticktop, strokeColor=track.scale_color)
        if not draw_label:
            return tick, None
        rotation = angle2trig(track.scale_fontangle)
        labelgroup = _make_label_group(
            _format_tick_label(tickpos, track.scale_format),
            track.scale_font,
            track.scale_fontsize,
            track.scale_color,
            (*rotation, tickx, ticktop),
        )
        return tick, labelgroup

    def _draw_scale_axes(self, track, btm, ctr, top, start_f, start_x, end_f, end_x):
        """Draw linear scale X/Y axis lines across fragments (PRIVATE)."""
        axes = []
        for fragment in range(start_f, end_f + 1):
            fbase = self.fragment_lines[fragment][0]
            tbtm, tctr, ttop = btm + fbase, ctr + fbase, top + fbase
            x_left = start_x if fragment == start_f else 0
            if fragment == end_f:
                x_right = end_x
                axes.append(
                    Line(
                        self.x0 + x_right,
                        tbtm,
                        self.x0 + x_right,
                        ttop,
                        strokeColor=track.scale_color,
                    )
                )
            else:
                x_right = self.xlim - self.x0
            axes.append(
                Line(
                    self.x0 + x_left,
                    tctr,
                    self.x0 + x_right,
                    tctr,
                    strokeColor=track.scale_color,
                )
            )
            axes.append(
                Line(
                    self.x0 + x_left,
                    tbtm,
                    self.x0 + x_left,
                    ttop,
                    strokeColor=track.scale_color,
                )
            )
        return axes

    def _draw_scale_axis_labels(self, track, btm, ctr, top, start_f, start_x, end_f):
        """Draw Y-axis min/mid/max labels for any GraphSet in the track (PRIVATE)."""
        labels = []
        rotation = angle2trig(track.scale_fontangle)
        for data_set in track.get_sets():
            if data_set.__class__ is not GraphSet:
                continue
            min_str, mid_str, max_str = _graph_axis_labels(
                data_set, include_default_mid=False
            )
            for fragment in range(start_f, end_f + 1):
                fbase = self.fragment_lines[fragment][0]
                x_left = start_x if fragment == start_f else 0
                for val, pos in (
                    (min_str, btm + fbase),
                    (max_str, top + fbase),
                    (mid_str, ctr + fbase),
                ):
                    labels.append(
                        _make_label_group(
                            val,
                            track.scale_font,
                            track.scale_fontsize,
                            track.scale_color,
                            (*rotation, self.x0 + x_left, pos),
                        )
                    )
        return labels

    def draw_scale(self, track):
        """Draw scale.

        Argument:
         - track     Track object

        Returns a tuple of (list of elements in the scale, list of labels
        in the scale).
        """
        if not track.scale:
            return [], []

        btm, ctr, top = self.track_offsets[self.current_track_level]
        trackheight = top - ctr

        start, end = self._current_track_start_end()
        start_f, start_x = self.canvas_location(start)
        end_f, end_x = self.canvas_location(end)

        scale_elements = self._draw_scale_axes(
            track, btm, ctr, top, start_f, start_x, end_f, end_x
        )
        scale_labels = []

        if track.scale_ticks:
            # canvas_location puts fragment_bases bases across pagewidth
            points_per_base = self.pagewidth / self.fragment_bases
            tick_elems, tick_labels = self._draw_scale_ticks(
                track, ctr, trackheight, points_per_base
            )
            scale_elements += tick_elems
            scale_labels += tick_labels

        if track.axis_labels:
            scale_labels += self._draw_scale_axis_labels(
                track, btm, ctr, top, start_f, start_x, end_f
            )

        return scale_elements, scale_labels

    def draw_greytrack(self, track):
        """Draw greytrack.

        Arguments:
         - track     Track object

        Put in a grey background to the current track in all fragments,
        if track specifies that we should.
        """
        if not track.greytrack:
            return [], []

        greytrack_bgs = []
        greytrack_labels = []
        btm, _ctr, top = self.track_offsets[self.current_track_level]

        start, end = self._current_track_start_end()
        start_fragment, start_offset = self.canvas_location(start)
        end_fragment, end_offset = self.canvas_location(end)

        bg_color = colors.Color(0.96, 0.96, 0.96)
        rotation = (
            angle2trig(track.greytrack_font_rotation)
            if track.greytrack_labels
            else None
        )

        for fragment in range(start_fragment, end_fragment + 1):
            fbase = self.fragment_lines[fragment][0]
            tbtm, ttop = btm + fbase, top + fbase
            x1 = self.x0 + start_offset if fragment == start_fragment else self.x0
            x2 = self.x0 + end_offset if fragment == end_fragment else self.xlim
            greytrack_bgs.append(draw_box((x1, tbtm), (x2, ttop), bg_color))

            if track.greytrack_labels:
                labelstep = self.pagewidth / track.greytrack_labels
                label = String(
                    0,
                    0,
                    track.name,
                    fontName=track.greytrack_font,
                    fontSize=track.greytrack_fontsize,
                    fillColor=track.greytrack_fontcolor,
                )
                label_width = label.getBounds()[2]
                for x in range(int(self.x0), int(self.xlim), int(labelstep)):
                    if fragment == start_fragment and x < start_offset:
                        continue
                    if fragment == end_fragment and end_offset < x + label_width:
                        continue
                    if self.xlim - x <= labelstep:
                        continue
                    labelgroup = Group(label)
                    labelgroup.transform = (*rotation, x, tbtm)
                    greytrack_labels.append(labelgroup)

        return greytrack_bgs, greytrack_labels

    def draw_feature(self, feature):
        """Draw feature.

        Arguments:
         - feature           Feature containing location info

        Returns tuple of (list of elements describing single feature, list
        of labels for those elements).
        """
        feature_elements = []
        label_elements = []
        for locstart, locend in self._iter_feature_locations(feature):
            for box, label in self.draw_feature_location(feature, locstart, locend):
                feature_elements.append(box)
                if label is not None:
                    label_elements.append(label)
        return feature_elements, label_elements

    def draw_feature_location(self, feature, locstart, locend):
        """Draw feature location."""
        feature_boxes = []
        start_fragment, start_offset = self.canvas_location(locstart)
        end_fragment, end_offset = self.canvas_location(locend)

        if (
            start_fragment not in self.fragment_limits
            or end_fragment not in self.fragment_limits
        ):
            return feature_boxes

        if start_fragment == end_fragment:
            feature_boxes.append(
                self.get_feature_sigil(
                    feature, start_offset, end_offset, start_fragment
                )
            )
            return feature_boxes

        fragment = start_fragment
        start = start_offset
        while self.fragment_limits[fragment][1] < locend:
            feature_boxes.append(
                self.get_feature_sigil(feature, start, self.pagewidth, fragment)
            )
            fragment += 1
            start = 0
        feature_boxes.append(self.get_feature_sigil(feature, 0, end_offset, fragment))
        return feature_boxes

    def _fragment_x_bounds(
        self, fragment, start_fragment, start_offset, end, end_offset
    ):
        """Return (xs, xe, crop_left, crop_right) for a span on one fragment (PRIVATE)."""
        if self.fragment_limits[fragment][1] < end:
            xe = self.x0 + self.pagewidth
            crop_right = True
        else:
            xe = self.x0 + end_offset
            crop_right = False

        if fragment < start_fragment:
            xs = xe = self.x0 + self.pagewidth
            crop_left = False
        elif fragment == start_fragment:
            xs = self.x0 + start_offset
            crop_left = False
        else:
            xs = self.x0
            crop_left = True
        return xs, xe, crop_left, crop_right

    def _cross_link_edge_points(self, xs, xe, y_near, y_far, to_right, flip):
        """Return polygon points for a cross-link end reaching a fragment margin (PRIVATE)."""
        x_edge = self.x0 + self.pagewidth if to_right else self.x0
        if flip:
            extra = [x_edge, 0.5 * (y_near + y_far)]
        elif to_right:
            extra = [
                x_edge,
                0.7 * y_near + 0.3 * y_far,
                x_edge,
                0.3 * y_near + 0.7 * y_far,
            ]
        else:
            extra = [
                x_edge,
                0.3 * y_near + 0.7 * y_far,
                x_edge,
                0.7 * y_near + 0.3 * y_far,
            ]
        return [xs, y_near, xe, y_near] + extra

    def _cross_link_fragment_points(
        self,
        fragment,
        spanA,
        spanB,
        yA,
        yB,
        flip,
    ):
        """Return flat polygon point list for a cross-link on one fragment (PRIVATE)."""
        start_fragA, end_fragA, xAs, xAe, crop_leftA, crop_rightA = spanA
        start_fragB, end_fragB, xBs, xBe, crop_leftB, crop_rightB = spanB

        if fragment < start_fragB or end_fragB < fragment:
            return self._cross_link_edge_points(
                xAs, xAe, yA, yB, fragment < start_fragB, flip
            )
        if fragment < start_fragA or end_fragA < fragment:
            return self._cross_link_edge_points(
                xBs, xBe, yB, yA, fragment < start_fragA, flip
            )
        if not flip:
            return [xAs, yA, xAe, yA, xBe, yB, xBs, yB]
        if (crop_leftA and not crop_rightA) or (crop_leftB and not crop_rightB):
            # On left end of fragment... force "crossing" to margin
            return [xAs, yA, xAe, yA, self.x0, 0.5 * (yA + yB), xBe, yB, xBs, yB]
        if (crop_rightA and not crop_leftA) or (crop_rightB and not crop_leftB):
            # On right end... force "crossing" to margin
            return [
                xAs,
                yA,
                xAe,
                yA,
                xBe,
                yB,
                xBs,
                yB,
                self.x0 + self.pagewidth,
                0.5 * (yA + yB),
            ]
        return [xAs, yA, xAe, yA, xBs, yB, xBe, yB]

    def draw_cross_link(self, cross_link):
        """Draw cross-link between two features."""
        resolved = self._resolve_cross_link(cross_link)
        if resolved is None:
            return None
        trackA, startA, endA, trackB, startB, endB = resolved

        strokecolor, fillcolor = _stroke_and_fill_colors(
            cross_link.color, cross_link.border
        )

        start_fragA, start_offA = self.canvas_location(startA)
        end_fragA, end_offA = self.canvas_location(endA)
        start_fragB, start_offB = self.canvas_location(startB)
        end_fragB, end_offB = self.canvas_location(endB)
        if any(
            f not in self.fragment_limits
            for f in (start_fragA, end_fragA, start_fragB, end_fragB)
        ):
            return None

        # TODO - Better drawing of flips when split between fragments
        btmA, ctrA, topA = self.track_offsets[trackA]
        btmB, ctrB, topB = self.track_offsets[trackB]
        yA_off, yB_off = (topA, btmB) if ctrA < ctrB else (btmA, topB)

        answer = []
        for fragment in range(
            min(start_fragA, start_fragB), max(end_fragA, end_fragB) + 1
        ):
            fbase = self.fragment_lines[fragment][0]
            boundsA = self._fragment_x_bounds(
                fragment, start_fragA, start_offA, endA, end_offA
            )
            boundsB = self._fragment_x_bounds(
                fragment, start_fragB, start_offB, endB, end_offB
            )
            points = self._cross_link_fragment_points(
                fragment,
                (start_fragA, end_fragA, *boundsA),
                (start_fragB, end_fragB, *boundsB),
                yA_off + fbase,
                yB_off + fbase,
                cross_link.flip,
            )
            answer.append(
                Polygon(
                    deduplicate(points),
                    strokeColor=strokecolor,
                    fillColor=fillcolor,
                    # default is mitre/miter which can stick out too much:
                    strokeLineJoin=1,  # 1=round
                    strokewidth=0,
                )
            )
        return answer

    def _feature_label(self, feature, x0, x1, btm, top):
        """Build a rotated label Group for a linear feature, or None (PRIVATE)."""
        if not feature.label:
            return None
        strand = feature.label_strand or feature.location.strand
        if strand != -1:
            rotation = angle2trig(feature.label_angle)
            y_pos = top
            start_x, end_x = x0, x1
        else:
            rotation = angle2trig(feature.label_angle + 180)
            y_pos = btm
            start_x, end_x = x1, x0

        if feature.label_position in ("end", "3'", "right"):
            pos = end_x
        elif feature.label_position in ("middle", "center", "centre"):
            pos = (x1 + x0) / 2.0
        else:
            # Default to start, i.e. 'start', "5'", 'left'
            pos = start_x

        return _make_label_group(
            feature.name,
            feature.label_font,
            feature.label_size,
            feature.label_color,
            (*rotation, pos, y_pos),
        )

    def get_feature_sigil(self, feature, x0, x1, fragment, **kwargs):
        """Get feature sigil.

        Arguments:
         - feature       Feature object
         - x0            Start X coordinate on diagram
         - x1            End X coordinate on diagram
         - fragment      The fragment on which the feature appears

        Returns a drawable indicator of the feature, and any required label
        for it.
        """
        x0, x1 = self.x0 + x0, self.x0 + x1
        btm, ctr, top = self.track_offsets[self.current_track_level]
        try:
            fbase = self.fragment_lines[fragment][0]
            btm += fbase
            ctr += fbase
            top += fbase
        except Exception:  # Only called if the method screws up big time
            print("We've got a screw-up")
            print(f"{self.start} {self.end}")
            print(self.fragment_bases)
            print(f"{x0!r} {x1!r}")
            for locstart, locend in feature.locations:
                print(self.canvas_location(locstart))
                print(self.canvas_location(locend))
            print(f"FEATURE\n{feature}")
            raise

        draw_methods = {
            "BOX": self._draw_sigil_box,
            "ARROW": self._draw_sigil_arrow,
            "BIGARROW": self._draw_sigil_big_arrow,
            "OCTO": self._draw_sigil_octo,
            "JAGGY": self._draw_sigil_jaggy,
        }
        method = draw_methods[feature.sigil]
        _prepare_sigil_kwargs(feature, kwargs)

        sigil = method(
            btm,
            ctr,
            top,
            x0,
            x1,
            strand=feature.location.strand,
            color=feature.color,
            border=feature.border,
            **kwargs,
        )
        return sigil, self._feature_label(feature, x0, x1, btm, top)

    def draw_line_graph(self, graph):
        """Return a line graph as a list of drawable elements.

        Arguments:
         - graph     Graph object

        """
        line_elements = []
        btm, ctr, top = self.track_offsets[self.current_track_level]
        midval, trackheight, resolution = _graph_scale_params(graph, btm, top)

        start, end = self._current_track_start_end()
        data = graph[start:end]

        def y_at(frag, val):
            return (
                trackheight * (val - midval) / resolution
                + self.fragment_lines[frag][0]
                + ctr
            )

        pos, val = data[0]
        lastfrag, lastx = self.canvas_location(pos)
        lastx += self.x0
        lasty = y_at(lastfrag, val)

        for pos, val in data:
            frag, x = self.canvas_location(pos)
            x += self.x0
            y = y_at(frag, val)
            if frag == lastfrag:
                segments = ((lastx, lasty, x, y),)
            else:
                segments = (
                    (lastx, lasty, self.xlim, y_at(lastfrag, val)),
                    (self.x0, y, x, y),
                )
            for sx0, sy0, sx1, sy1 in segments:
                line_elements.append(
                    Line(
                        sx0,
                        sy0,
                        sx1,
                        sy1,
                        strokeColor=graph.poscolor,
                        strokeWidth=graph.linewidth,
                    )
                )
            lastfrag, lastx, lasty = frag, x, y

        return line_elements

    def _iter_fragment_x_spans(self, pos0, pos1, inclusive_end=False):
        """Yield (fragment, x_start, x_end) spans for a bin across fragments (PRIVATE)."""
        fragment0, x0 = self.canvas_location(pos0)
        fragment1, x1 = self.canvas_location(pos1)
        x0, x1 = self.x0 + x0, self.x0 + x1

        if fragment0 == fragment1:
            if pos1 >= self.fragment_limits[fragment0][1]:
                x1 = self.xlim
            yield fragment0, x0, x1
            return

        fragment = fragment0
        start_x = x0
        while (
            self.fragment_limits[fragment][1] <= pos1
            if inclusive_end
            else self.fragment_limits[fragment][1] < pos1
        ):
            yield fragment, start_x, self.xlim
            fragment += 1
            start_x = self.x0
        last_frag = fragment if inclusive_end else fragment1
        yield last_frag, self.x0, x1

    def draw_heat_graph(self, graph):
        """Return a list of drawable elements for the heat graph."""
        heat_elements = []
        data_quartiles = graph.quartiles()
        minval, maxval = data_quartiles[0], data_quartiles[4]
        btm, _ctr, top = self.track_offsets[self.current_track_level]

        start, end = self._current_track_start_end()
        data = intermediate_points(start, end, graph[start:end])
        if not data:
            return []

        for pos0, pos1, val in data:
            heat = colors.linearlyInterpolatedColor(
                graph.poscolor, graph.negcolor, maxval, minval, val
            )
            for fragment, sx0, sx1 in self._iter_fragment_x_spans(
                pos0, pos1, inclusive_end=True
            ):
                fbase = self.fragment_lines[fragment][0]
                heat_elements.append(
                    draw_box(
                        (sx0, btm + fbase), (sx1, top + fbase), color=heat, border=None
                    )
                )

        return heat_elements

    def draw_bar_graph(self, graph):
        """Return list of drawable elements for a bar graph."""
        bar_elements = []
        btm, ctr, top = self.track_offsets[self.current_track_level]
        midval, trackheight, resolution = _graph_scale_params(
            graph, btm, top, default_zero_resolution=True
        )

        start, end = self._current_track_start_end()
        data = intermediate_points(start, end, graph[start:end])
        if not data:
            return []

        for pos0, pos1, val in data:
            barval = trackheight * (val - midval) / resolution
            barcolor = graph.poscolor if barval >= 0 else graph.negcolor
            for fragment, sx0, sx1 in self._iter_fragment_x_spans(
                pos0, pos1, inclusive_end=False
            ):
                tctr = ctr + self.fragment_lines[fragment][0]
                bar_elements.append(
                    draw_box((sx0, tctr), (sx1, tctr + barval), color=barcolor)
                )

        return bar_elements

    def canvas_location(self, base):
        """Canvas location of a base on the genome.

        Arguments:
         - base      The base number on the genome sequence

        Returns the x-coordinate and fragment number of a base on the
        genome sequence, in the context of the current drawing setup
        """
        base = int(base - self.start)
        fragment = int(base / self.fragment_bases)
        if fragment < 1:
            base_offset = base
            fragment = 0
        elif fragment >= self.fragments:
            fragment = self.fragments - 1
            base_offset = self.fragment_bases
        else:
            base_offset = base % self.fragment_bases
        assert fragment < self.fragments, (
            base,
            self.start,
            self.end,
            self.length,
            self.fragment_bases,
        )
        x_offset = self.pagewidth * base_offset / self.fragment_bases
        return fragment, x_offset

    def _draw_sigil_box(self, bottom, center, top, x1, x2, strand, **kwargs):
        """Draw BOX sigil (PRIVATE)."""
        y1, y2 = _strand_bounds(bottom, center, top, strand)
        return draw_box((x1, y1), (x2, y2), **kwargs)

    def _draw_sigil_octo(self, bottom, center, top, x1, x2, strand, **kwargs):
        """Draw OCTO sigil, a box with the corners cut off (PRIVATE)."""
        y1, y2 = _strand_bounds(bottom, center, top, strand)
        return draw_cut_corner_box((x1, y1), (x2, y2), **kwargs)

    def _draw_sigil_jaggy(
        self, bottom, center, top, x1, x2, strand, color, border=None, **kwargs
    ):
        """Draw JAGGY sigil (PRIVATE).

        Although we may in future expose the head/tail jaggy lengths, for now
        both the left and right edges are drawn jagged.
        """
        y1, y2 = _strand_bounds(bottom, center, top, strand)
        teeth = 2 if strand in (1, -1) else 4

        xmin, xmax = min(x1, x2), max(x1, x2)
        height = y2 - y1
        tooth_length = min(height / teeth, (x2 - x1) * 0.5)
        strokecolor, color = _stroke_and_fill_colors(color, border)

        points = []
        for i in range(teeth):
            points.extend(
                (
                    xmin,
                    y1 + i * height / teeth,
                    xmin + tooth_length,
                    y1 + (i + 1) * height / teeth,
                )
            )
        for i in range(teeth):
            points.extend(
                (
                    xmax,
                    y1 + (teeth - i) * height / teeth,
                    xmax - tooth_length,
                    y1 + (teeth - i - 1) * height / teeth,
                )
            )

        return Polygon(
            deduplicate(points),
            strokeColor=strokecolor,
            strokeWidth=1,
            strokeLineJoin=1,  # 1=round
            fillColor=color,
            **kwargs,
        )

    def _draw_sigil_arrow(self, bottom, center, top, x1, x2, strand, **kwargs):
        """Draw ARROW sigil (PRIVATE)."""
        y1, y2 = _strand_bounds(bottom, center, top, strand)
        orientation = "left" if strand == -1 else "right"
        return draw_arrow((x1, y1), (x2, y2), orientation=orientation, **kwargs)

    def _draw_sigil_big_arrow(self, bottom, center, top, x1, x2, strand, **kwargs):
        """Draw BIGARROW sigil, like ARROW but straddles the axis (PRIVATE)."""
        orientation = "left" if strand == -1 else "right"
        return draw_arrow((x1, bottom), (x2, top), orientation=orientation, **kwargs)
