"""Draw the BioPAIthon helix as it turns into a printed circuit."""

import math
import random
from pathlib import Path

W, H = 1600, 900
CY = 450
A = 165
LAM = 420
X0 = 60
X1 = 1540
BG = "#0b1424"
GOLD = "#f4c542"
BLUE = "#5aa9ef"
CYAN = "#8fdcff"
DIM = 0.55
SEAM = 900  # The two styles meet where the strands cross.


def sine(x, phi):
    """Return the vertical coordinate of a strand."""
    return CY + A * math.sin(2 * math.pi * (x - X0) / LAM + phi)


def depth(x, phi):
    """Return positive values for the strand nearest the viewer."""
    return math.cos(2 * math.pi * (x - X0) / LAM + phi)  # >0 means in front


def smooth(phi, xa, xb, step=8):
    """Draw a continuous strand through the sampled positions."""
    xs = list(range(int(xa), int(xb) + 1, step)) + [xb]
    return "M" + " L".join(f"{x:.1f},{sine(x, phi):.1f}" for x in xs)


def traced(phi, xa, xb, step=16):
    """Follow the strand with straight segments and 45-degree bends."""
    x = xa
    y = round(sine(xa, phi))
    pts = [(x, y)]
    while x < xb:
        target = sine(x + step, phi)
        diff = target - y
        rise = step if diff > 0 else -step
        while abs(diff) > step:  # steep part: vertical run first
            y += rise
            pts.append((x, y))
            diff = target - y
        dy = rise if abs(diff) > step / 2 else 0
        x += step
        y += dy
        pts.append((x, y))
    turns = []
    for (ax, ay), (x, y), (bx, by) in zip(pts, pts[1:], pts[2:]):
        if (x - ax, y - ay) == (bx - x, by - y):
            continue
        # Leave room between adjacent contacts.
        if not turns or abs(x - turns[-1][0]) + abs(y - turns[-1][1]) >= 44:
            turns.append((x, y))
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts), turns, pts


STRANDS = ((0.0, GOLD), (math.pi, BLUE))


def rungs(kind):
    """Draw connecting lines with round or square contacts."""
    s = []
    for x in range(X0 + 30, X1 - 20, 42):
        y1, y2 = sine(x, 0.0), sine(x, math.pi)
        if abs(y1 - y2) < 34:
            continue
        if kind == "organic":
            s.append(
                f'<line x1="{x}" y1="{y1:.1f}" x2="{x}" y2="{y2:.1f}" stroke="#c7d7ee" stroke-opacity="0.28" stroke-width="2"/>'
            )
            for y, c in ((y1, GOLD), (y2, BLUE)):
                s.append(
                    f'<circle cx="{x}" cy="{y:.1f}" r="3.2" fill="{c}" fill-opacity="0.9"/>'
                )
        else:
            ym = (y1 + y2) / 2
            s.append(
                f'<line x1="{x}" y1="{y1:.1f}" x2="{x}" y2="{y2:.1f}" stroke="#9db8dd" stroke-opacity="0.35" stroke-width="2"/>'
            )
            s.append(
                f'<rect x="{x - 5}" y="{ym - 9:.1f}" width="10" height="18" rx="1.5" fill="#1b2f52" stroke="#9db8dd" stroke-opacity="0.7" stroke-width="1.5"/>'
            )
            for y, c in ((y1, GOLD), (y2, BLUE)):
                s.append(
                    f'<rect x="{x - 4}" y="{y - 4:.1f}" width="8" height="8" fill="{c}"/>'
                )
    return "".join(s)


def visible_intervals(phi, front):
    """Yield the spans of a strand on the selected side of the helix."""
    start = None
    for x in range(X0, X1 + 1, 2):
        visible = (depth(x, phi) > 0) == front
        if visible and start is None:
            start = x
        elif not visible and start is not None:
            yield start, x
            start = None
    if start is not None:
        yield start, X1


def strand_layers(kind):
    """Draw the back segments first, then the foreground with a halo."""
    out = []
    for pass_ in ("back", "front"):
        for phi, col in STRANDS:
            if kind == "organic":
                d, turns = smooth(phi, X0, X1), []
            else:
                d, turns, _ = traced(phi, X0, X1)
            op = 1.0 if pass_ == "front" else DIM
            for xa, xb in visible_intervals(phi, pass_ == "front"):
                cid = f"k{kind[0]}{pass_[0]}{int(phi * 100)}{int(xa)}"
                out.append(
                    f'<clipPath id="{cid}"><rect x="{xa}" y="0" width="{xb - xa}" height="{H}"/></clipPath>'
                )
                g = f'<g clip-path="url(#{cid})" opacity="{op}">'
                if pass_ == "front":
                    g += f'<path d="{d}" fill="none" stroke="{BG}" stroke-width="16" stroke-linejoin="round"/>'
                if kind == "organic":
                    g += f'<path d="{d}" fill="none" stroke="{col}" stroke-width="5" stroke-linecap="round"/>'
                else:
                    g += f'<path d="{d}" fill="none" stroke="{col}" stroke-width="4" stroke-linejoin="miter"/>'
                    g += "".join(
                        f'<circle cx="{tx}" cy="{ty}" r="5" fill="{col}"/><circle cx="{tx}" cy="{ty}" r="2" fill="{BG}"/>'
                        for tx, ty in turns
                        if xa <= tx <= xb
                    )
                out.append(g + "</g>")
    return "".join(out)


def render():
    """Return the full helix and circuit illustration as SVG."""
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        f'<radialGradient id="bg" cx="0.5" cy="0.5" r="0.75"><stop offset="0" stop-color="#15284a"/><stop offset="1" stop-color="{BG}"/></radialGradient>',
        f'<clipPath id="cOrganic"><rect x="0" y="0" width="{SEAM}" height="{H}"/></clipPath>',
        f'<clipPath id="cSilicon"><rect x="{SEAM}" y="0" width="{W - SEAM}" height="{H}"/></clipPath>',
        f'<radialGradient id="glow"><stop offset="0" stop-color="{CYAN}" stop-opacity="0.9"/><stop offset="0.4" stop-color="{BLUE}" stop-opacity="0.35"/><stop offset="1" stop-color="{BLUE}" stop-opacity="0"/></radialGradient>',
        '<pattern id="dots" width="40" height="40" patternUnits="userSpaceOnUse"><circle cx="20" cy="20" r="1.3" fill="#7fa6d8" fill-opacity="0.35"/></pattern>',
        "</defs>",
        f'<rect width="{W}" height="{H}" fill="url(#bg)"/>',
        f'<rect x="{SEAM}" y="0" width="{W - SEAM}" height="{H}" fill="url(#dots)" clip-path="url(#cSilicon)"/>',
    ]
    svg.append(f'<g clip-path="url(#cOrganic)">{rungs("organic")}</g>')
    svg.append(f'<g clip-path="url(#cSilicon)">{rungs("silicon")}</g>')
    svg.append(f'<g clip-path="url(#cOrganic)">{strand_layers("organic")}</g>')
    svg.append(f'<g clip-path="url(#cSilicon)">{strand_layers("silicon")}</g>')
    # Highlight seven contacts on the circuit.

    rng = random.Random(3)
    _, _, blue_points = traced(math.pi, X0, X1)
    _, _, gold_points = traced(0.0, X0, X1)
    candidates = [p for p in blue_points + gold_points if p[0] > SEAM + 60]
    for x, y in rng.sample(candidates, 7):
        svg.append(
            f'<circle cx="{x}" cy="{y}" r="22" fill="url(#glow)"/><circle cx="{x}" cy="{y}" r="3" fill="{CYAN}"/>'
        )
    svg.append("</svg>")
    return "\n".join(svg)


if __name__ == "__main__":
    Path("hero2.svg").write_text(render(), encoding="utf-8", newline="\n")
    print("written")
