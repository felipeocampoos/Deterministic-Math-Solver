#!/usr/bin/env python3
"""Graphical abstract: what the model writes (left), and what that is worth (right).

Hand-written SVG in the house style: one warm hue stepped by lightness so it survives greyscale,
no chartjunk, every value annotated in place rather than read off an axis.

The left panel is the architecture, because the reusable contribution is the interface rather than
the effect sizes: the model writes a program instead of an answer, and a sandbox with an import
allow-list runs it. Labels only; the paper caption carries the explanation and the coverage claim.

The right panel is the result on the full benchmark, four arms per model, because the claim is a
ranking between configurations rather than a single number. The fourth bar is the same program arm
with the formula recalled rather than given. Every number comes from the committed per-case CSVs,
five seeds, and matches Table 1 of the paper.

check_overlap() verifies no two text boxes collide, so a label clash fails loudly rather than
being eyeballed at 4pt.

Nothing is typed in. Every bar is computed here from the committed per-case CSVs, five seeds by
1,100 cases per arm, through the same loader the paired test uses (analysis/solver_vs_openbook.py) and the interval from analysis/paper_paired_stats.paired_gap,
so the figure, Table 1 and the McNemar test cannot disagree. Gold-Solve is not a run: it is the
hand-written route handed the gold variables, 100 on every case whose calculator has a function
in tool_calculators.py and 0 elsewhere, so its bar is the covered fraction of the test set.

    python3 figures/graphical_abstract/build_graphical_abstract.py

writes graphical_abstract.svg, graphical_abstract_numbers.csv and, when cairosvg is importable,
graphical_abstract.pdf and .png next to this file. A missing seed aborts rather than drawing a
bar from fewer runs than the caption says.
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
EVAL = os.path.join(REPO, "gpt_and_med_lm_evaluation")
for p in (EVAL, os.path.join(EVAL, "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)
from solver_vs_openbook import bootstrap_ci, load_arm  # noqa: E402
from tool_calculators import has_tool_calculator  # noqa: E402

N_CASES, N_SEEDS, BOOTSTRAP_DRAWS = 1100, 5, 2000
# (label, family dir, open-book arm, program arm, blind program arm). Same families and arms as
# Table 1's main rows; the blind arm recalls the formula itself and extracts its own variables.
FAMILIES = (
    ("Qwen2.5-7B", "qwen", "A3", "E4", "E1"),
    ("Qwen2.5-32B", "qwen32b", "A3", "E4", "E1"),
)


def arm_accuracy(root, arm):
    """Mean accuracy over the full set and all seeds, after the loader's per-seed de-duplication."""
    frame = load_arm(root, arm, "all")
    seeds = sorted(frame["seed"].unique())
    if len(seeds) != N_SEEDS or len(frame) != N_SEEDS * N_CASES:
        raise SystemExit(f"{arm} under {root}: {len(seeds)} seeds, {len(frame)} rows; "
                         f"want {N_SEEDS} x {N_CASES}")
    return 100.0 * frame["is_correct"].mean(), frame


def gold_solve_ceiling(frame):
    """Hand-written calculators with perfect inputs: 100 on the covered cases, 0 on the rest."""
    one_seed = frame.drop_duplicates(subset=["id"])
    covered = one_seed["calculator_name"].map(has_tool_calculator).sum()
    return 100.0 * covered / len(one_seed), int(covered), len(one_seed)


def paired_ci(left, right):
    """Calculator-cluster bootstrap CI of left minus right, from analysis/paper_paired_stats.paired_gap,
    the single routine behind every interval in Table 2 and the supplement (10,000 draws, rng 0)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "analysis"))
    from paper_paired_stats import paired_gap
    def frame(d):
        return d.rename(columns={"is_correct": "correct", "calculator_name": "calculator"})[["id", "seed", "calculator", "correct"]]
    g = paired_gap(frame(left), frame(right))
    low, high = (float(x) for x in g["cluster95"].strip("[]").split(","))
    return low, high


def compute_groups(experiments_root):
    groups, rows = [], []
    for label, family, ob_arm, prog_arm, blind_arm in FAMILIES:
        root = os.path.join(experiments_root, f"medcalc_bench_decomp_ladder_{family}")
        ob, ob_frame = arm_accuracy(root, ob_arm)
        prog, prog_frame = arm_accuracy(root, prog_arm)
        blind, blind_frame = arm_accuracy(root, blind_arm)
        gold, covered, total = gold_solve_ceiling(prog_frame)
        low, high = paired_ci(prog_frame, ob_frame)
        tie = low <= 0.0 <= high
        groups.append((label, gold, ob, prog, blind, tie))
        rows += [
            (label, family, "A4", "gold_solve_ceiling", N_SEEDS, total, f"{gold:.2f}", f"{covered} of {total} covered"),
            (label, family, ob_arm, "open_book", len(ob_frame["seed"].unique()), len(ob_frame), f"{ob:.2f}", ""),
            (label, family, prog_arm, "program_solve", len(prog_frame["seed"].unique()), len(prog_frame), f"{prog:.2f}",
             f"minus open-book calculator-cluster CI [{low:.2f}, {high:.2f}], {'crosses zero' if tie else 'clear of zero'}"),
            (label, family, blind_arm, "program_solve_blind", len(blind_frame["seed"].unique()), len(blind_frame), f"{blind:.2f}",
             "formula recalled, variables extracted"),
        ]
    return groups, rows


parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--experiments-root", default=os.path.join(EVAL, "output", "experiments"))
args = parser.parse_args()
GROUPS, NUMBER_ROWS = compute_groups(args.experiments_root)
with open(os.path.join(HERE, "graphical_abstract_numbers.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "family", "arm", "series", "n_seeds", "n_rows", "accuracy", "note"])
    w.writerows(NUMBER_ROWS)
for label, gold, ob, prog, blind, tie in GROUPS:
    print(f"{label:14s} gold-solve {gold:.2f}  open-book {ob:.2f}  program {prog:.2f} "
          f"({'CI crosses zero' if tie else 'CI clear of zero'} vs open-book)  blind {blind:.2f}")

# Single-hue warm ramp, dark to light. One hue keeps it publication-neutral and the lightness steps
# stay distinguishable in greyscale, which two competing hues would not.
DEEP = "#7a3310"   # the program arm: what the model writes, run by a general sandbox
MID  = "#c27033"   # the model's own arithmetic
LITE = "#e8c9a8"   # the hand-written clinical calculators
INK, SEC, MUT = "#111111", "#3f3f3f", "#6e6e6e"
GRID, BASE = "#e7ded4", "#b9aa9a"

W, H = 660, 312
out, boxes = [], []


def a(s):
    out.append(s)


def txt(x, y, s, size, fill, weight="400", anchor="start", mono=False):
    wpx = (0.60 if mono else 0.58) * size * len(s)
    x0 = x if anchor == "start" else (x - wpx if anchor == "end" else x - wpx / 2)
    boxes.append((x0, y - size * 0.78, x0 + wpx, y + size * 0.24, s))
    wt = f' font-weight="{weight}"' if weight != "400" else ""
    an = f' text-anchor="{anchor}"' if anchor != "start" else ""
    ff = ' font-family="DejaVu Sans Mono, Menlo, monospace"' if mono else ""
    a(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}"{wt} fill="{fill}"{an}{ff}>{s}</text>')


def box(x, y, w, h, fill, stroke, rx=4, dash=None, sw=1.2):
    """A container. Deliberately NOT registered for the overlap check: its own label sits inside it
    by design, so registering it would report every intended containment as a clash."""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    a(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
      f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def arrow(x1, y1, x2, y2, colour=BASE, sw=1.6):
    a(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{colour}" '
      f'stroke-width="{sw}" marker-end="url(#ah)"/>')


a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
  'font-family="Helvetica, Arial, DejaVu Sans, sans-serif">')
a('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
  f'orient="auto-start-reverse"><path d="M 0 1 L 9 5 L 0 9 z" fill="{BASE}"/></marker></defs>')
a(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')

# Font sizes are chosen for a 660-unit canvas placed at 0.9 of a 5.5 in text width: one unit is
# 0.54 pt on the page, so 13 units is 7 pt, 15 is 8 pt and 17 is 9 pt. Nothing below 13.
F_PANEL, F_LABEL, F_SUB, F_NAME, F_VALUE, F_TICK, F_LEGEND = 17, 14, 13, 15, 14, 13, 13

# ==================== LEFT: the model writes the program, a general sandbox runs it ====================
txt(16, 30, "(a)", F_PANEL, INK, "700")

# Four quadrants: input top-left, model top-right, sandbox bottom-right, answer bottom-left.
BX, BW, BH = 18, 122, 52
COL2 = BX + BW + 32
r1 = 82
r2 = r1 + BH + 40
CY1, CY2 = r1 + BH / 2, r2 + BH / 2

box(BX, r1, BW, BH, "#ffffff", BASE)
txt(BX + BW / 2, r1 + 22, "note, formula,", F_LABEL, INK, anchor="middle")
txt(BX + BW / 2, r1 + 40, "variables", F_LABEL, INK, anchor="middle")

box(COL2, r1, BW, BH, "#fbf1e6", MID)
txt(COL2 + BW / 2, r1 + 22, "LLM writes", F_LABEL, MID, "700", anchor="middle")
txt(COL2 + BW / 2, r1 + 40, "def solve():", F_SUB, MUT, anchor="middle", mono=True)

box(COL2, r2, BW, BH, "#f6e7d8", DEEP)
txt(COL2 + BW / 2, r2 + 22, "executor", F_LABEL, DEEP, "700", anchor="middle")
txt(COL2 + BW / 2, r2 + 40, "math, datetime", F_SUB, MUT, anchor="middle", mono=True)

box(BX, r2, BW, BH, "#ffffff", DEEP)
txt(BX + BW / 2, r2 + 22, "executed", F_LABEL, DEEP, "700", anchor="middle")
txt(BX + BW / 2, r2 + 40, "output", F_LABEL, DEEP, "700", anchor="middle")

arrow(BX + BW + 4, CY1, COL2 - 4, CY1)
arrow(COL2 + BW / 2, r1 + BH + 4, COL2 + BW / 2, r2 - 4)
arrow(COL2 - 4, CY2, BX + BW + 4, CY2)

DIV = 334
a(f'<line x1="{DIV}" y1="40" x2="{DIV}" y2="{H - 16}" stroke="{GRID}" stroke-width="1"/>')

# ==================== RIGHT: what it is worth on the full benchmark ====================
txt(DIV + 16, 30, "(b)", F_PANEL, INK, "700")

# GROUPS is (model, Gold-Solve ceiling, open-book, program arm, blind program arm, tie), computed
# above from the per-case CSVs. Gold-Solve is the hand-written calculators handed the same gold
# variables the program arm gets.
SERIES = (("Gold-Solve library", LITE),
          ("Open-book arithmetic", MID),
          ("Program-Solve (ours)", DEEP),
          ("Blind Program-Solve (ours)", "#ffffff"))
AX0, AX1 = 462, 588
LO, HI = 0.0, 100.0
sx = lambda v: AX0 + (v - LO) / (HI - LO) * (AX1 - AX0)

BARH, GAP = 14, 3
GROUP_TOP, GROUP_PITCH = 48, 4 * (BARH + GAP) + 12
AXIS_BOTTOM = GROUP_TOP + len(GROUPS) * GROUP_PITCH - 12 + 4

for gv in (0, 20, 40, 60, 80, 100):
    a(f'<line x1="{sx(gv):.1f}" y1="42" x2="{sx(gv):.1f}" y2="{AXIS_BOTTOM}" stroke="{GRID}" stroke-width="1"/>')
    txt(sx(gv), AXIS_BOTTOM + 15, str(gv), F_TICK, MUT, anchor="middle", mono=True)
txt((AX0 + AX1) / 2, AXIS_BOTTOM + 33, "accuracy (%)", F_TICK, MUT, anchor="middle", mono=True)

# One-letter series tag on every value label, so a bar reads on its own without tracing back to
# the legend -- reviewer feedback on an earlier draft: "labelled only by value".
TAGS = ("G", "A", "P", "B")
for gi, (name, gold, ob, prog, blind, tie) in enumerate(GROUPS):
    top = GROUP_TOP + gi * GROUP_PITCH
    txt(AX0 - 10, top + 2 * (BARH + GAP) + 4, name, F_NAME, INK, anchor="end")
    for si, v in enumerate((gold, ob, prog, blind)):
        y = top + si * (BARH + GAP)
        stroke = f' stroke="{DEEP}" stroke-width="1.2"' if si == 3 else ""
        a(f'<rect x="{AX0:.1f}" y="{y:.1f}" width="{sx(v) - AX0:.1f}" height="{BARH}" '
          f'fill="{SERIES[si][1]}"{stroke}/>')
        boxes.append((AX0, y, sx(v), y + BARH, f"[bar {name} {si}]"))
        # tie means the paired calculator-cluster bootstrap CI crosses zero, computed above, not typed in
        label = f"{v:.1f} {TAGS[si]}"
        txt(sx(v) + 5, y + BARH - 2, label, F_VALUE, INK if si >= 2 else MUT,
            "700" if si == 2 else "400", mono=True)

LY = AXIS_BOTTOM + 52
for si, (label, colour) in enumerate(SERIES):
    y = LY + si * 16
    stroke = f' stroke="{DEEP}" stroke-width="1.2"' if si == 3 else ""
    a(f'<rect x="{DIV + 18}" y="{y - 11:.1f}" width="15" height="11" fill="{colour}"{stroke}/>')
    txt(DIV + 40, y, label, F_LEGEND, SEC)

a('</svg>')


def check_bounds():
    return [(n, round(x0), round(x1)) for x0, y0, x1, y1, n in boxes
            if x0 < 0 or x1 > W or y0 < 0 or y1 > H]


def check_overlap():
    bad = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            ax0, ay0, ax1, ay1, an = boxes[i]
            bx0, by0, bx1, by1, bn = boxes[j]
            if an.startswith("[") and bn.startswith("["):
                continue
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                bad.append((an, bn))
    return bad


svg_path = os.path.join(HERE, "graphical_abstract.svg")
with open(svg_path, "w") as f:
    f.write("\n".join(out))
clashes, oob = check_overlap(), check_bounds()
print(f"wrote graphical_abstract.svg  ({len(out)} elements)")
print("overlap check:", "clean" if not clashes else f"{len(clashes)} clashes: {clashes[:6]}")
print("bounds check :", "clean" if not oob else f"{len(oob)} off-canvas: {oob[:6]}")
if clashes or oob:
    raise SystemExit("layout check failed; not rendering")
try:
    import cairosvg
except ImportError:
    print("cairosvg not installed: render with  cairosvg graphical_abstract.svg -o graphical_abstract.pdf")
else:
    cairosvg.svg2pdf(url=svg_path, write_to=os.path.join(HERE, "graphical_abstract.pdf"))
    cairosvg.svg2png(url=svg_path, write_to=os.path.join(HERE, "graphical_abstract.png"), output_width=2640)
    print("rendered graphical_abstract.pdf and .png")
