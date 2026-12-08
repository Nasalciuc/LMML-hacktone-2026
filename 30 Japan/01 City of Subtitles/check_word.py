"""How well do the weekly rows match the letters K-A-M-I, compared with chance?

Reads cells.csv (written by subtitle_cells.py) and compares the Toorisugari-minus-everybody rows with the
K-A-M-I bitmap, then does the same for every other sender and for random sets of photos.

Usage:  python check_word.py --cells cells.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

BITMAP = ["#.#." ".#.." "#...#." "###.",
          "#.#." "#.#." "##.##." ".#..",
          "##.." "###." "#.#.#." ".#..",
          "#.#." "#.#." "#...#." ".#..",
          "#.#." "#.#." "#...#." "###."]
T = np.array([[1.0 if ch == '#' else -1.0 for ch in row] for row in BITMAP])
W = T.shape[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', default='cells.csv')
    ap.add_argument('--draws', type=int, default=2000)
    args = ap.parse_args()
    lines = defaultdict(list)
    owner = {}
    for r in csv.DictReader(open(args.cells, encoding='utf-8')):
        v = np.array([float(x) for x in r['density_per_cell'].split()])
        lines[r['file']].append(v / v.mean())
        owner[r['file']] = r['handle']
    weeks = sorted({int(f[1:3]) for f in lines})
    by_week = {wk: sorted(f for f in lines if int(f[1:3]) == wk) for wk in weeks}

    def profile(files):
        s, n = np.zeros(W), np.zeros(W)
        for f in files:
            for v in lines[f]:
                k = min(len(v), W)
                s[:k] += v[:k]
                n[:k] += 1
        return s / np.maximum(n, 1)

    base = {wk: profile(by_week[wk]) for wk in weeks}

    def rows(sets):
        D = np.array([profile(sets[wk]) - base[wk] for wk in weeks])
        return D - np.median(D, axis=1, keepdims=True)

    def corr(D):
        return float(np.corrcoef(D.ravel(), T.ravel())[0, 1])

    for who in sorted(set(owner.values())):
        D = rows({wk: [f for f in by_week[wk] if owner[f] == who] for wk in weeks})
        print('%-12s correlation with K-A-M-I %+.3f, cells agreeing %d of %d'
              % (who, corr(D), int((np.sign(D) == T).sum()), T.size))
    rng = np.random.default_rng(1)
    null = []
    for _ in range(args.draws):
        sets = {wk: list(rng.choice([f for f in by_week[wk] if owner[f] != 'toorisugari'], size=9, replace=False))
                for wk in weeks}
        null.append(corr(rows(sets)))
    null = np.array(null)
    print('random 9 photos per week from the other senders (%d draws): mean %+.3f, sd %.3f, max %+.3f'
          % (args.draws, null.mean(), null.std(), null.max()))


if __name__ == '__main__':
    main()
