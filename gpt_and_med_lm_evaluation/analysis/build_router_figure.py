"""Risk-coverage figure of the three-way router (journal Figure `fig:router`), from committed CSVs (#180).

One panel per checkpoint the router was built on. The line is the router's cumulative curve
(`router/router_risk_coverage.csv`, gold variant): tiers in order of rising risk, and inside the agree
and disagree tiers rows ordered by leave-one-seed-out consistency (small dots, exploratory). Diamonds
are the operating points C0 to C3 (`router/router_operating_points.csv`). The open square is
Program-Solve alone, abstaining where it returns no value (coverage 100 minus its no-value rate,
accuracy on rows with a value), and the open triangle is Open-book arithmetic, which always answers;
both from `cross_family/gap_decomposition.csv`.

No model calls. Usage, from gpt_and_med_lm_evaluation/:
  python analysis/build_router_figure.py [out.pdf]     (default output/experiments/router/router_risk_coverage.pdf)
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'matplotlib'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

EXP = Path('output/experiments')
FAMS = {'qwen': 'Qwen2.5-7B', 'qwen32b': 'Qwen2.5-32B-AWQ', 'mistral': 'Mistral-7B-v0.3', 'phi35': 'Phi-3.5-mini'}
BLUE, ORANGE, GREY = '#1f5f8b', '#c8601a', '#555555'


def panel_data(fam, exp=EXP, variant='gold'):
    """Everything one panel draws, as plain numbers read from the three CSVs."""
    curve = pd.read_csv(exp / 'router' / 'router_risk_coverage.csv')
    curve = curve[(curve.family == fam) & (curve.variant == variant)]
    pts = pd.read_csv(exp / 'router' / 'router_operating_points.csv')
    pts = pts[(pts.family == fam) & (pts.variant == variant)]
    arms = pd.read_csv(exp / 'cross_family' / 'gap_decomposition.csv').set_index('family').loc[fam]
    return dict(curve=list(zip(curve.coverage_pct, curve.selective_acc)),
                points={r.point: (r.coverage_pct, r.selective_acc) for r in pts.itertuples()},
                program=(round(100 - float(arms.no_value_pct), 2), float(arms.e4_acc_on_valid)),
                arithmetic=(100.0, float(arms.a3_acc)))


def build(out, exp=EXP):
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(5.47, 4.05), sharex=True)
    for ax, (fam, label) in zip(axes.ravel(), FAMS.items()):
        d = panel_data(fam, exp)
        x, y = zip(*d['curve'])
        ax.plot(x, y, '-', color=BLUE, lw=1.3, marker='o', ms=2.2, zorder=2)
        for name, (cx, cy) in d['points'].items():
            ax.plot(cx, cy, 'D', color=BLUE, ms=3.6, zorder=3)
            ax.annotate(name, (cx, cy), textcoords='offset points', xytext=(4, 4 if name in ('C1', 'C2') else -9), fontsize=6.5, color=BLUE)
        ax.plot(*d['program'], 's', mfc='none', mec=ORANGE, mew=1.2, ms=5.5, zorder=3)
        ax.plot(*d['arithmetic'], '^', mfc='none', mec=GREY, mew=1.2, ms=5.5, zorder=3)
        lo = min(min(y), d['program'][1], d['arithmetic'][1])
        ax.set_ylim(5 * (lo // 5) - 5, 102); ax.set_xlim(36, 103)
        ax.set_title(label, loc='left'); ax.grid(True, lw=0.4, color='#dddddd')
    for ax in axes[:, 0]:
        ax.set_ylabel('Accuracy on answered (%)')
    for ax in axes[1, :]:
        ax.set_xlabel('Coverage, cases answered (%)')
    handles = [Line2D([], [], color=BLUE, lw=1.3, marker='D', ms=3.6, label='Router, cumulative tiers'),
               Line2D([], [], ls='', marker='s', mfc='none', mec=ORANGE, mew=1.2, ms=5.5, label='Program-Solve, abstaining when no value'),
               Line2D([], [], ls='', marker='^', mfc='none', mec=GREY, mew=1.2, ms=5.5, label='Open-book arithmetic')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=6.5, handletextpad=0.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); plt.close(fig)
    return out


if __name__ == '__main__':
    print(build(sys.argv[1] if len(sys.argv) > 1 else EXP / 'router' / 'router_risk_coverage.pdf'))
