"""Render the BioPAIthon blog illustration of two intertwined snakes."""

import math
import random
from pathlib import Path

W, H = 1600, 900
CY = 450
A = 170
WAVELENGTH = 520
X0 = 100
X1 = X0 + int(1.5 * WAVELENGTH)
Y_PHI = math.pi / 2
B_PHI = 3 * math.pi / 2  # start at the extremes, so the tails are apart


def pt(x, phi):
    """Return the position of a strand at the given horizontal coordinate."""
    return (x, CY + A * math.sin(2 * math.pi * (x - X0) / WAVELENGTH + phi))


def path(phi, xa, xb, dy=0, step=6):
    """Trace the strand between two endpoints with an optional vertical offset."""
    xs = [xa + i * step for i in range(int((xb - xa) / step) + 1)]
    if xs[-1] < xb:
        xs.append(xb)
    return "M" + " L".join(f"{x:.1f},{pt(x, phi)[1] + dy:.1f}" for x in xs)


def front_intervals(phi):
    """Yield the spans where the strand crosses above its partner."""
    start = None
    for x in range(X0, X1 + 1, 2):
        in_front = math.cos(2 * math.pi * (x - X0) / WAVELENGTH + phi) > 0
        if in_front and start is None:
            start = x
        elif not in_front and start is not None:
            yield start, x
            start = None
    if start is not None:
        yield start, X1


def ribbon_yellow(xa, xb):
    """Draw the scales and shading on the yellow snake."""
    return (
        f'<path d="{path(Y_PHI, xa, xb)}" stroke="#4a3608" stroke-width="86" fill="none" stroke-linecap="round"/>'
        f'<path d="{path(Y_PHI, xa, xb)}" stroke="#f2c230" stroke-width="74" fill="none" stroke-linecap="round"/>'
        f'<path d="{path(Y_PHI, xa, xb)}" stroke="url(#scales)" stroke-width="74" fill="none" stroke-linecap="round"/>'
        f'<path d="{path(Y_PHI, xa, xb, -22)}" stroke="#ffe27a" stroke-width="10" fill="none" stroke-linecap="round" stroke-opacity="0.55"/>'
        f'<path d="{path(Y_PHI, xa, xb, 26)}" stroke="#b07f14" stroke-width="12" fill="none" stroke-linecap="round" stroke-opacity="0.45"/>'
    )


def ribbon_blue(xa, xb):
    """Draw the traces and contact pads on the blue snake."""
    s = (
        f'<path d="{path(B_PHI, xa, xb)}" stroke="#050b16" stroke-width="86" fill="none" stroke-linecap="round"/>'
        f'<path d="{path(B_PHI, xa, xb)}" stroke="#15294a" stroke-width="74" fill="none" stroke-linecap="round"/>'
    )
    for dy, wd, op in ((-20, 2.5, 0.95), (-7, 2, 0.7), (7, 2, 0.7), (20, 2.5, 0.95)):
        s += f'<path d="{path(B_PHI, xa, xb, dy)}" stroke="#d98e3a" stroke-width="{wd}" fill="none" stroke-opacity="{op}" stroke-linecap="round"/>'
    x = xa + 30
    while x < xb - 20:
        y = pt(x, B_PHI)[1]
        for dy in (-20, 20):
            s += f'<circle cx="{x:.1f}" cy="{y + dy:.1f}" r="5" fill="#f2c230" stroke="#4a3608" stroke-width="1.5"/>'
        gy = pt(x + 40, B_PHI)[1]
        s += f'<circle cx="{x + 40:.1f}" cy="{gy:.1f}" r="16" fill="url(#glow)"/><circle cx="{x + 40:.1f}" cy="{gy:.1f}" r="3.5" fill="#cfefff"/>'
        x += 80
    return s


def head(phi, fill, outline, eye):
    """Orient the head along the tangent at the end of the strand."""
    x, y = pt(X1, phi)
    dy = (
        2
        * math.pi
        * A
        / WAVELENGTH
        * math.cos(2 * math.pi * (X1 - X0) / WAVELENGTH + phi)
    )
    ang = math.degrees(math.atan2(dy, 1))
    return (
        f'<g transform="translate({x:.1f},{y:.1f}) rotate({ang:.1f})">'
        f'<path d="M-34,-40 C10,-52 70,-40 96,-12 C102,-5 102,5 96,12 C70,40 10,52 -34,40 Z" fill="{fill}" stroke="{outline}" stroke-width="6" stroke-linejoin="round"/>'
        f'<ellipse cx="40" cy="-17" rx="6" ry="8" fill="{eye}"/><ellipse cx="40" cy="17" rx="6" ry="8" fill="{eye}"/>'
        f'<path d="M100,0 l30,-9 M100,0 l30,9" stroke="#e2574c" stroke-width="4" fill="none" stroke-linecap="round"/></g>'
    )


def render():
    """Render the two snakes and their circuit board as an SVG string."""
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
    ]
    clips = []
    groups = [ribbon_yellow(X0, X1), ribbon_blue(X0, X1)]
    for phi, fn in ((Y_PHI, ribbon_yellow), (B_PHI, ribbon_blue)):
        for xa, xb in front_intervals(phi):
            i = len(clips)
            clips.append(
                f'<clipPath id="c{i}"><rect x="{xa}" y="0" width="{xb - xa}" height="{H}"/></clipPath>'
            )
            groups.append(
                f'<g clip-path="url(#c{i})">{fn(max(X0, xa - 60), min(X1, xb + 60))}</g>'
            )
    svg.append(
        '<defs><radialGradient id="glow"><stop offset="0" stop-color="#9fd8ff" stop-opacity="0.95"/><stop offset="0.5" stop-color="#4fa8e8" stop-opacity="0.45"/><stop offset="1" stop-color="#4fa8e8" stop-opacity="0"/></radialGradient>'
        '<radialGradient id="vig" cx="0.35" cy="0.5" r="0.8"><stop offset="0" stop-color="#132742"/><stop offset="1" stop-color="#070e1b"/></radialGradient>'
        '<pattern id="scales" width="26" height="20" patternUnits="userSpaceOnUse"><path d="M0,20 a13,13 0 0 1 26,0 M-13,10 a13,13 0 0 1 26,0 M13,10 a13,13 0 0 1 26,0" fill="none" stroke="#c99a1e" stroke-width="2.2" stroke-opacity="0.75"/></pattern>'
        '<pattern id="grid" width="48" height="48" patternUnits="userSpaceOnUse"><path d="M48,0 L0,0 0,48" fill="none" stroke="#1a2f4f" stroke-width="1"/></pattern>'
        + "".join(clips)
        + "</defs>"
    )
    svg.append(
        f'<rect width="{W}" height="{H}" fill="url(#vig)"/><rect width="{W}" height="{H}" fill="url(#grid)" opacity="0.55"/>'
    )
    rng = random.Random(7)
    pads = []
    svg.append('<g stroke="#223f6b" stroke-width="2" fill="none" opacity="0.55">')
    for _ in range(22):
        x = rng.randint(40, W - 40)
        y = rng.randint(40, H - 40)
        pts = [(x, y)]
        for _ in range(rng.randint(2, 4)):
            dx, dy = rng.choice(
                [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]
            )
            length = rng.randint(60, 220)
            x += dx * length
            y += dy * length
            pts.append((x, y))
        svg.append('<polyline points="' + " ".join(f"{x},{y}" for x, y in pts) + '"/>')
        pads += [pts[0], pts[-1]]
    svg.append(
        '</g><g fill="#0b1526" stroke="#2b4f82" stroke-width="2" opacity="0.7">'
        + "".join(f'<circle cx="{x}" cy="{y}" r="5"/>' for x, y in pads)
        + "</g>"
    )
    svg += [f"<g>{g}</g>" if not g.startswith("<g") else g for g in groups]
    svg.append(head(Y_PHI, "#f2c230", "#4a3608", "#1b1b1b"))
    svg.append(head(B_PHI, "#15294a", "#050b16", "#8fd3ff"))
    svg.append("</svg>")
    return "\n".join(svg)


if __name__ == "__main__":
    Path("hero_vector.svg").write_text(render(), encoding="utf-8", newline="\n")
    print("svg written")
