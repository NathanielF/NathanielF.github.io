"""Draw the 'model at a glance' figure as a hand-placed SVG.

Top band: the three fitted PyMC blocks, with observed data (grey) above the
parameters that generate it. Bottom band: the forward roll-up. Dashed blue
edges carry posterior draws from each parameter down to the part of the
simulation it drives.

    python make_diagram.py   ->  model_glance.svg
"""

from html import escape
from pathlib import Path

W, H = 960, 610
FONT = "Helvetica, Arial, sans-serif"
BLUE, GREEN, GREY = "#4C72B0", "#55A868", "#555555"
out: list[str] = []
titles: list[tuple] = []  # drawn last so arrows pass underneath


def text(x, y, s, size=12, weight="normal", fill="#222", anchor="middle", halo=None):
    lines = escape(s).split("\n")
    h = f' stroke="{halo}" stroke-width="6" paint-order="stroke"' if halo else ""
    y0 = y - (len(lines) - 1) * size * 0.6
    for i, line in enumerate(lines):
        out.append(f'<text x="{x}" y="{y0 + i * size * 1.2 + size * 0.35:.1f}" font-family="{FONT}" '
                   f'font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{h}>{line}</text>')


def cluster(x, y, w, h, label, stroke, fill="none", size=13):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
    titles.append((x + w / 2, y + 16, label, size, stroke, fill if fill != "none" else None))


def ellipse(x, y, label, w=96, h=44, fill="white"):
    out.append(f'<ellipse cx="{x}" cy="{y}" rx="{w / 2}" ry="{h / 2}" fill="{fill}" stroke="{GREY}" stroke-width="1.1"/>')
    text(x, y, label, size=11)


def box(x, y, label, w=118, h=40, fill="white", bold=False, note=False):
    rx = 2 if note else 9
    sw = 2.2 if bold else 1.1
    out.append(f'<rect x="{x - w / 2}" y="{y - h / 2}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
               f'stroke="{"#222" if bold else GREY}" stroke-width="{sw}"/>')
    text(x, y, label, size=11.5, weight="bold" if bold else "normal")


def arrow(x1, y1, x2, y2, color=GREY, dash=None, curve=None, label=None, lx=0, ly=0, marker="arr"):
    d = f"M{x1},{y1} " + (f"Q{curve[0]},{curve[1]} {x2},{y2}" if curve else f"L{x2},{y2}")
    da = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.3"{da} marker-end="url(#{marker})"/>')
    if label:
        text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, size=10, fill="#444")


out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">')
out.append('<defs>'
           f'<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0,0 L10,5 L0,10 z" fill="{GREY}"/></marker>'
           f'<marker id="arrb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0,0 L10,5 L0,10 z" fill="{BLUE}"/></marker></defs>')

# ---- fitted band ---------------------------------------------------------
cluster(8, 8, 944, 262, "Fitted in PyMC: one likelihood per block, on history up to the cutoff", BLUE, "#EEF3FA")
cluster(22, 40, 300, 218, "Conversion & lag", BLUE)
cluster(334, 40, 282, 218, "Monetization", BLUE)
cluster(628, 40, 312, 218, "Retention", BLUE)

ellipse(172, 100, "conversions N[c,s,τ]\n(uncensored cells)", w=176, h=46, fill="#D9D9D9")
ellipse(105, 208, "p[c,s] conversion\nanchor + season +\nrandom walk + price", w=150, h=62)
ellipse(250, 208, "w[s,τ]\nlag weights", w=100)
arrow(120, 177, 150, 125); arrow(242, 186, 196, 125)

ellipse(410, 100, "new logos\nby billing term", w=110, fill="#D9D9D9")
ellipse(545, 100, "new-customer MRR\n(sufficient stats)", w=126, fill="#D9D9D9")
ellipse(410, 208, "θ[s,b]\nbilling mix", w=100)
ellipse(545, 208, "ν, ζ, π, σ\nlog new MRR", w=110)
arrow(410, 186, 410, 124); arrow(545, 186, 545, 124)

for x, obs, par in [(682, "churned\nlogos", "χ, λ, ψ, κ\nchurn hazard"),
                    (785, "expansion\nrates", "ε, φ\nexpansion"),
                    (888, "contraction\nrates", "ρ, η\ncontraction")]:
    ellipse(x, 100, obs, w=94, fill="#D9D9D9")
    ellipse(x, 208, par, w=94)
    arrow(x, 186, x, 124)

# ---- simulation band -----------------------------------------------------
cluster(8, 290, 944, 312, "Forward simulation: for each posterior draw, month by month", GREEN, "#F4F8EF")
R1, R2, R3 = 350, 452, 556
box(75, R1, "funnel plan\nT[t,s]", w=104, fill="#FFF7E0", note=True)
box(230, R1, "in-flight &\nnew cohorts")
box(410, R1, "new logos\n× billing term")
box(560, R1, "New", w=100, fill="#DDEFD9")
box(75, R2, "book at cutoff\nlogos & MRR", w=104, fill="#FFF7E0", note=True)
box(290, R2, "cohort book\nA, M per cell")
box(682, R2, "Churn", w=90, fill="#F6D9D9")
box(785, R2, "Expansion", w=90, fill="#DDEFD9")
box(888, R2, "Contraction", w=90, fill="#F6D9D9")
box(660, R3, "End = Begin + New + Expansion\n− Contraction − Churn", w=270, h=44, bold=True)

arrow(127, R1, 170, R1)
arrow(290, R1, 350, R1, label="lag hazard", ly=-9)
arrow(470, R1, 509, R1, label="price", ly=-9)
arrow(395, R1 + 20, 310, R2 - 20, dash="5,3", label="joins the book", lx=-40, ly=-2)
arrow(127, R2, 230, R2)
arrow(350, R2, 636, R2)
arrow(330, R2 + 20, 760, R2 + 20, curve=(560, R2 + 46))
arrow(320, R2 + 20, 872, R2 + 21, curve=(600, R2 + 70))
arrow(575, R1 + 20, 610, R3 - 22)
arrow(682, R2 + 20, 662, R3 - 22); arrow(785, R2 + 20, 730, R3 - 22); arrow(888, R2 + 20, 780, R3 - 22)
arrow(525, R3, 300, R2 + 21, dash="2,3", curve=(330, R3 + 20), label="Begin(t+1)", lx=-40, ly=22)

# ---- posterior draws drive the simulation --------------------------------
for x1, y1, x2, y2 in [(105, 239, 205, R1 - 20), (250, 230, 245, R1 - 20), (410, 230, 410, R1 - 20),
                       (545, 230, 560, R1 - 20), (682, 230, 682, R2 - 20), (785, 230, 785, R2 - 20),
                       (888, 230, 888, R2 - 20)]:
    arrow(x1, y1, x2, y2, color=BLUE, dash="5,4", marker="arrb")

for x, y, label, size, stroke, bg in titles:
    text(x, y, label, size=size, weight="bold", fill=stroke, halo=bg)
out.append("</svg>")
Path(__file__).with_name("model_glance.svg").write_text("\n".join(out))
print("wrote model_glance.svg")
