"""Figures for the write-up: the weekly density map with the letters, and one caption cut into cells.

Usage:  python make_figures.py --data dataset --profile weekly_profile.csv --out figures
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from subtitle_cells import caption_lines, cells  # noqa: E402

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK2 = '#52514e'
DIVERGING = LinearSegmentedColormap.from_list(
    'blue_gray_red', ['#1c5cab', '#86b6ef', '#f0efec', '#f2a3a2', '#e34948', '#b52f2f'])
LETTERS = (('K', 0, 2), ('A', 4, 6), ('M', 8, 12), ('I', 14, 16))   # 0-based column spans


def density_map(profile: Path, out: Path) -> None:
    rows = list(csv.reader(open(profile, encoding='utf-8')))
    weeks = [r[0] for r in rows[1:]]
    width = 18
    D = 100 * np.array([[float(v) for v in r[1:width + 1]] for r in rows[1:]])
    lim = np.abs(D).max()
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.4), facecolor=SURFACE,
                             gridspec_kw=dict(height_ratios=[1, 1], hspace=0.55))
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_yticks(np.arange(len(weeks)) + 0.5)
        ax.set_yticklabels(['week %s' % w[1:] for w in weeks], color=INK2, fontsize=9)
        ax.set_xticks(np.arange(width) + 0.5)
        ax.set_xticklabels([str(i + 1) for i in range(width)], color=INK2, fontsize=8)
        ax.tick_params(length=0)
        ax.invert_yaxis()
    m = axes[0].pcolormesh(D, cmap=DIVERGING, vmin=-lim, vmax=lim, edgecolors=SURFACE, linewidth=2)
    axes[0].set_title('Toorisugari minus everybody: mean ink per character cell (% of the line mean)',
                      color=INK, fontsize=10, loc='left')
    cb = fig.colorbar(m, ax=axes[0], fraction=0.025, pad=0.01)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, labelsize=8, length=0)
    axes[1].pcolormesh((D > 0).astype(float), cmap=LinearSegmentedColormap.from_list('ink', [SURFACE, INK]),
                       vmin=0, vmax=1, edgecolors='#d9d8d4', linewidth=1)
    axes[1].set_title('Cells denser than usual', color=INK, fontsize=10, loc='left')
    axes[1].set_xlabel('character position in the subtitle line, counted from the left', color=INK2, fontsize=9)
    for ch, a, b in LETTERS:
        axes[1].text((a + b + 1) / 2, len(weeks) + 1.25, ch, ha='center', va='top', color=INK, fontsize=14,
                     fontweight='bold')
    fig.savefig(out, dpi=160, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)


def caption_example(photo: Path, out: Path) -> None:
    rgb = Image.open(photo).convert('RGB')
    lines = caption_lines(photo)
    draw = ImageDraw.Draw(rgb)
    for ln in lines:
        c = cells(ln)
        for k in range(c['n'] + 1):
            x = c['x0'] + k * c['em']
            draw.line([x, ln['y0'] - 5, x, ln['y1'] + 5], fill=(227, 73, 72), width=1)
        draw.line([c['x0'], ln['y0'] - 5, c['x0'] + c['n'] * c['em'], ln['y0'] - 5], fill=(227, 73, 72), width=1)
        draw.line([c['x0'], ln['y1'] + 5, c['x0'] + c['n'] * c['em'], ln['y1'] + 5], fill=(227, 73, 72), width=1)
    y0 = max(0, min(l['y0'] for l in lines) - 20)
    y1 = min(rgb.size[1], max(l['y1'] for l in lines) + 20)
    x0 = max(0, min(cells(l)['x0'] for l in lines) - 20)
    x1 = min(rgb.size[0], max(cells(l)['x0'] + cells(l)['n'] * cells(l)['em'] for l in lines) + 20)
    rgb.crop((x0, y0, x1, y1)).save(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset')
    ap.add_argument('--profile', default='weekly_profile.csv')
    ap.add_argument('--example', default='w08_010.jpg')
    ap.add_argument('--out', default='figures')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    density_map(Path(args.profile), out / 'weekly_density_map.png')
    caption_example(Path(args.data) / 'anonymous' / args.example, out / 'cells_example.png')
    print('wrote', out / 'weekly_density_map.png', out / 'cells_example.png')


if __name__ == '__main__':
    main()
