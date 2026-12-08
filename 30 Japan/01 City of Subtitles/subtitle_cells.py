"""City of Subtitles - reading the hidden word from the subtitles.

Hint 4 of the task: look at every subtitle line as a row of character cells counted from the left, measure how
much ink each cell holds (a kanji is denser than a kana), average per position over Toorisugari's photos of one
week and compare with the average over everybody's photos of that week. Stacking weeks 8-12 gives a 5-row
bitmap whose dense cells draw letters.

Pipeline
1. Glyph mask: near-white, near-neutral pixels that stand out from a dark local background (black bar or the
   darkened caption box). Bright details of the photo itself are rejected by a "dark container" test.
2. Text lines: horizontally smeared glyph components with the height of a caption line; the caption block is
   the chain of lines with similar height, overlapping extent and a constant pitch. Lines inside black bars are
   preferred when the photo has bars. For an overlay box, the box's left/right edges (a darkening step present
   in almost every row) clip anything outside the box.
3. Cells: the captions use one monospaced CJK serif at three sizes; one character cell is one em wide
   (26, 32 or 38 px, recognised from the line height). The cell grid phase is the one that puts the least ink
   on the cell borders; the line is the longest run of consecutive cells that contain glyph pixels.
   (Checked against an exact transcription of Toorisugari's 152 lines: every cell count matches.)
4. Density of a cell = ink in the cell / cell area, divided by the mean density of its line (removes contrast
   differences between bars and boxes, photos and font sizes).
5. For each week 8-12: mean density per position over Toorisugari's lines minus the mean over all lines of the
   week; the week's median offset is removed. Positive cells are "denser than usual".

Usage:
    python subtitle_cells.py --data dataset --attribution attribution.csv --png bitmap.png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

EM_SIZES = (26, 32, 38)          # cell width in px for the three caption sizes
NPOS = 20                        # longest caption line has 20 characters


# ----------------------------------------------------------------------------------------------- glyphs and lines
def glyph_masks(rgb: np.ndarray):
    mn = rgb.min(-1)
    mx = rgb.max(-1)
    neutral = (mx - mn) <= 40
    op = ndimage.grey_opening(mn, size=(11, 11))            # local background without the thin strokes
    th = mn - op
    glyph = neutral & (mn >= 160) & (th >= 60) & (op <= 115)
    ok = (mx <= 125) | ndimage.binary_dilation(glyph, iterations=2)
    container = ndimage.uniform_filter(ok.astype(np.float32), size=(25, 61)) >= 0.97
    container = ndimage.binary_opening(container, structure=np.ones((15, 41)))
    container = ndimage.binary_dilation(container, structure=np.ones((5, 9)))
    ink = np.where(neutral, np.clip(th / 200.0, 0, 1), 0) * (op <= 115)
    return glyph & container, ink


def line_candidates(G: np.ndarray) -> list[dict]:
    smeared = ndimage.binary_closing(G, structure=np.ones((1, 45)))
    smeared = ndimage.binary_dilation(smeared, structure=np.ones((3, 1)))
    lab, _ = ndimage.label(smeared)
    out = []
    for i, (ys, xs) in enumerate(ndimage.find_objects(lab)):
        sub = G[ys, xs] & (lab[ys, xs] == i + 1)
        rows = sub.sum(1)
        if rows.max() < 8:
            continue
        keep = np.nonzero(rows >= max(2, 0.08 * rows.max()))[0]
        y0, y1 = ys.start + keep[0], ys.start + keep[-1]
        cols = np.nonzero(sub.sum(0))[0]
        x0, x1 = xs.start + cols[0], xs.start + cols[-1]
        h, w = y1 - y0 + 1, x1 - x0 + 1
        if 16 <= h <= 44 and w >= 1.4 * h:
            out.append(dict(y0=int(y0), y1=int(y1), x0=int(x0), x1=int(x1), h=int(h), npx=int(sub.sum())))
    return sorted(out, key=lambda d: d['y0'])


def merge_split(cands: list[dict]) -> list[dict]:
    """Join pieces of one line that were split at a wide gap (for example after a comma)."""
    out: list[dict] = []
    for c in sorted(cands, key=lambda d: d['x0']):
        for o in out:
            ov = min(o['y1'], c['y1']) - max(o['y0'], c['y0']) + 1
            if ov >= 0.6 * min(o['h'], c['h']) and c['x0'] - o['x1'] <= 1.6 * max(o['h'], c['h']) and c['x0'] > o['x0']:
                o['x1'] = max(o['x1'], c['x1'])
                o['y0'] = min(o['y0'], c['y0'])
                o['y1'] = max(o['y1'], c['y1'])
                o['h'] = o['y1'] - o['y0'] + 1
                o['npx'] += c['npx']
                break
        else:
            out.append(dict(c))
    return sorted(out, key=lambda d: d['y0'])


def caption_block(cands: list[dict]) -> list[dict]:
    """Lines of similar height, horizontally overlapping, at a constant pitch; the one with most glyph pixels."""
    cands = merge_split(cands)

    def compatible(a, b):
        return abs(a['h'] - b['h']) <= 5 and min(a['x1'], b['x1']) - max(a['x0'], b['x0']) >= 0

    def score(blk):
        return sum(b['npx'] for b in blk)

    best: list[dict] = []
    for c0 in cands:
        seconds = [c for c in cands if 1.1 * c0['h'] <= c['y0'] - c0['y0'] <= 2.2 * c0['h'] and compatible(c0, c)]
        for c1 in seconds + [None]:
            blk = [c0]
            if c1 is not None:
                blk.append(c1)
                pitch = c1['y0'] - c0['y0']
                while True:
                    exp = blk[-1]['y0'] + pitch
                    nxt = [c for c in cands if abs(c['y0'] - exp) <= 4 and compatible(blk[-1], c)]
                    if not nxt:
                        break
                    blk.append(max(nxt, key=lambda c: c['npx']))
            if score(blk) > score(best):
                best = blk
    return best


def trim_aligned(blk: list[dict], G: np.ndarray) -> list[dict]:
    """In a left- or right-aligned block, cut stray pixels that stick out beyond the common edge."""
    if len(blk) < 3:
        return blk
    for key in ('x0', 'x1'):
        arr = np.array([b[key] for b in blk])
        med = np.median(arr)
        good = np.abs(arr - med) <= 7
        if good.sum() >= max(2, len(blk) - 1) and (~good).any():
            for b, g in zip(blk, good):
                if g:
                    continue
                cols = G[b['y0']:b['y1'] + 1].sum(0)
                if key == 'x0' and b['x0'] < med - 7:
                    nz = np.nonzero(cols[int(med) - 7:b['x1'] + 1])[0]
                    b['x0'] = int(med) - 7 + int(nz[0])
                elif key == 'x1' and b['x1'] > med + 7:
                    nz = np.nonzero(cols[b['x0']:int(med) + 8])[0]
                    b['x1'] = b['x0'] + int(nz[-1])
    return blk


def box_edges(rgb: np.ndarray, blk: list[dict]):
    """Left/right edge of a semi-transparent caption box: a darkening step present in almost every row."""
    if not blk:
        return None, None
    y0 = max(0, min(b['y0'] for b in blk) - 4)
    y1 = max(b['y1'] for b in blk) + 5
    L = np.log(rgb[y0:y1].mean(-1) + 8.0)
    d = L[:, 2:] - L[:, :-2]
    fneg, fpos = (d < -0.4).mean(0), (d > 0.4).mean(0)
    xl, xr = int(max(b['x0'] for b in blk)), int(min(b['x1'] for b in blk))
    left = right = None
    if xl > 3:
        i = int(np.argmax(fneg[:xl - 2]))
        if fneg[i] >= 0.7:
            left = i + 1
    if xr < len(fpos) - 3:
        j = xr + int(np.argmax(fpos[xr:]))
        if fpos[j] >= 0.7:
            right = j + 1
    return left, right


def caption_lines(path: Path) -> list[dict]:
    rgb = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32)
    G, ink = glyph_masks(rgb)
    cands = line_candidates(G)
    bar_row = (rgb.max(-1) <= 20).mean(1) >= 0.6
    in_bar = [c for c in cands if bar_row[c['y0']:c['y1'] + 1].mean() >= 0.8]
    blk = trim_aligned(caption_block(in_bar or cands), G)
    left, right = box_edges(rgb, blk)
    lines = []
    for b in blk:
        prof = ink[b['y0'] - 3:b['y1'] + 4, :].sum(0).astype(np.float64)
        gprof = G[b['y0']:b['y1'] + 1, :].sum(0).astype(np.float64)
        for p in (prof, gprof):
            if left is not None:
                p[:left + 2] = 0
            if right is not None:
                p[right - 1:] = 0
        lines.append(dict(y0=b['y0'], y1=b['y1'], h=b['h'], x0=b['x0'], x1=b['x1'], prof=prof, gprof=gprof))
    return lines


# ----------------------------------------------------------------------------------------------------- cells
def em_of(h: int) -> int:
    return EM_SIZES[0] if h < 25 else (EM_SIZES[1] if h < 31 else EM_SIZES[2])


def cells(line: dict) -> dict | None:
    em = em_of(line['h'])
    p, g = line['prof'], line['gprof']
    a, b = max(0, line['x0'] - em), min(len(p), line['x1'] + em + 1)
    # grid phase that puts the least ink on the cell borders
    cost = [sum(p[max(0, x - 1):x + 2].sum() for x in range(a + ph, b, em)) for ph in range(em)]
    start = a + int(np.argmin(cost))
    edges = np.arange(start, b + em, em)
    ink = np.array([p[edges[k]:edges[k + 1]].sum() for k in range(len(edges) - 1)])
    gink = np.array([g[edges[k]:edges[k + 1]].sum() for k in range(len(edges) - 1)])
    if gink.max() <= 0:
        return None
    on = list(gink >= 3) + [False]
    runs, s = [], None
    for k, v in enumerate(on):
        if v and s is None:
            s = k
        if not v and s is not None:
            runs.append((s, k))
            s = None
    k0, k1 = max(runs, key=lambda r: gink[r[0]:r[1]].sum())
    area = em * (line['y1'] - line['y0'] + 7)
    return dict(x0=int(edges[k0]), em=em, n=k1 - k0, dens=ink[k0:k1] / area)


# ------------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset')
    ap.add_argument('--attribution', default='attribution.csv')
    ap.add_argument('--who', default='toorisugari')
    ap.add_argument('--png', default='bitmap.png')
    ap.add_argument('--cells-csv', default='cells.csv')
    ap.add_argument('--profile-csv', default='weekly_profile.csv')
    args = ap.parse_args()

    owner = {}
    with open(args.attribution, encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            owner[row['file']] = row['handle']

    files = sorted((Path(args.data) / 'anonymous').glob('*.jpg'))
    per_photo: dict[str, list[np.ndarray]] = {}
    with open(args.cells_csv, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh)
        wr.writerow(['file', 'handle', 'line', 'n_cells', 'em', 'x0', 'y0', 'density_per_cell'])
        for i, f in enumerate(files):
            rows = []
            for j, ln in enumerate(caption_lines(f)):
                c = cells(ln)
                if c is None:
                    continue
                rows.append(c['dens'] / c['dens'].mean())
                wr.writerow([f.name, owner.get(f.name, ''), j, c['n'], c['em'], c['x0'], ln['y0'],
                             ' '.join('%.4f' % v for v in c['dens'])])
            per_photo[f.name] = rows
            if i % 20 == 0:
                print('captions %d/%d' % (i, len(files)), flush=True)

    def profile(names):
        s, n = np.zeros(NPOS), np.zeros(NPOS)
        for name in names:
            for v in per_photo[name]:
                k = min(len(v), NPOS)
                s[:k] += v[:k]
                n[:k] += 1
        return s / np.maximum(n, 1)

    weeks = sorted({int(f.name[1:3]) for f in files})
    D = []
    for wk in weeks:
        names = [f.name for f in files if int(f.name[1:3]) == wk]
        mine = [n for n in names if owner.get(n) == args.who]
        d = profile(mine) - profile(names)
        D.append(d - np.median(d[:NPOS - 2]))
    D = np.array(D)
    width = NPOS - 2                                  # positions 18-19 hold only a handful of lines
    with open(args.profile_csv, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh)
        wr.writerow(['week'] + ['pos%02d' % (c + 1) for c in range(NPOS)])
        for wk, d in zip(weeks, D):
            wr.writerow(['w%02d' % wk] + ['%.5f' % v for v in d])
    print('\nweek  cells denser than usual (%s vs everybody)' % args.who)
    for wk, d in zip(weeks, D):
        print('w%02d   %s' % (wk, ''.join('#' if v > 0 else '.' for v in d[:width])))

    # picture: the bitmap, one square per cell
    s = 24
    img = Image.new('L', (width * s + 2 * s, len(weeks) * s + 2 * s), 255)
    px = np.array(img)
    for r, d in enumerate(D):
        for c in range(width):
            if d[c] > 0:
                px[s + r * s + 2:s + (r + 1) * s - 2, s + c * s + 2:s + (c + 1) * s - 2] = 0
    Image.fromarray(px).save(args.png)
    print('wrote', args.png, args.cells_csv, args.profile_csv)


if __name__ == '__main__':
    main()
