# City of Subtitles: solution

**Flag: `SIGMOID_KAMI`**

The 145 nameless photos of weeks 8-12 were attributed to their six senders using the sensor noise (PRNU)
that each phone leaves in the pixels. Toorisugari's 45 photos were then read the way the account wrote
them: each subtitle line is a row of character cells. Per week, Toorisugari's cells are denser than everybody
else's at some positions and lighter at others. Stacking weeks 8-12 draws the letters **K A M I** (神, *kami*).

## 1. Who took which photo

Every photo has the same size, grade, grain and JPEG settings, so only the sensor noise tells the phones apart.

1. **Noise residual.** `W = I - F(I)`, where `F` is a wavelet Wiener denoiser (Mihcak, db4, 4 levels, sigma 8)
   applied to the grey image. The pixels the account added are masked out: caption bars and boxes, the glyphs
   and saturated pixels.
2. **Fingerprints.** For each sender, the maximum-likelihood estimate `K = sum(W*I) / sum(I*I)` over the
   credited photos of weeks 1-7.
3. **Same phone model.** Yakin bought Toorisugari's phone model, and Amayadori and Shuuden also share a model.
   Two phones of one model share a periodic pattern: a 2x2 colour-filter tile, plus the 8x8 JPEG grid and
   row/column patterns. All of it sits on a lattice of DFT bins (multiples of 1/8 cycle per pixel and the two
   axes). Those bins are notched out of residuals and fingerprints. The film grain added by the effect is
   low-pass, so only frequencies above 0.30 cycles/pixel are kept.
4. **Orientation.** Phones were not always held the same way up, even in the credited weeks: 5 of
   Toorisugari's 18 credited photos (and 10 of Yakin's) are rotated 180 degrees. Every photo is tested against
   `K` and against `K` rotated by 180 degrees. The orientation of the credited photos is solved iteratively,
   with leave-one-out fingerprints.
5. **Attribution.** The detector is the normalised correlation at zero shift, as a z-score
   (`z = rho * sqrt(N)`). Anonymous photos with a clear winner (z >= 6 and a margin >= 3, then looser) are
   added to their sender's fingerprint, which is re-estimated before the next round. All scores are
   leave-one-out.
6. **Cross-check with PCE** (peak-to-correlation energy over the whole correlation surface). It picks the
   same sender for **145 of 145** photos.

Result: every week has exactly **9 photos from Toorisugari and 4 from each of the five others**. This
regularity was not imposed; it comes out of the scores. Toorisugari's photos score z = 4.1-21.5 (median 13.7)
and PCE = 9.5-243 (median 99) against Toorisugari's fingerprint.

| week | Toorisugari's photos (`r` = sensor upside down) |
|---|---|
| 8  | 002r 004 006r 010r 011 013r 017 019 023r |
| 9  | 001 004 008 011r 013r 014r 015 021r 022 |
| 10 | 010r 011r 012r 018r 019r 020 022r 027r 028r |
| 11 | 003r 011 012 014 016 025 027 028 029 |
| 12 | 001r 002r 005 008 010r 020 025 027 029 |

The full table is in `attribution_table.csv` (and `attribution_kami.csv`, the same table in the format `subtitle_cells.py` reads). The closest call involving Toorisugari is
`w10_012` (z 4.05 against Yakin's 3.74, same phone model). Leaving it out does not change the word.

## 2. How the word appeared

The secret is in the subtitles. The account wrote Toorisugari's lines so that, week by week, kanji (dense)
and kana (light) fall at chosen positions.

1. **Caption lines.** White, neutral glyph pixels that stand out from a dark local background (a black bar or
   the darkened caption box). Glyph components are smeared horizontally into line candidates. The caption
   block is the chain of lines with similar height, overlapping extent and a constant line pitch; lines inside
   black bars win when the photo has bars. The edges of an overlay box (a darkening step present in almost
   every row) clip anything outside the box.
2. **Character cells.** The subtitles use one monospaced CJK serif at three sizes, so a cell is one em wide:
   26, 32 or 38 px, recognised from the line height. The grid phase is the one that puts the least ink on the
   cell borders. A line is the longest run of consecutive cells that contain glyph pixels. This was checked
   against an exact transcription of Toorisugari's 152 lines, and every cell count matches. In total: 494
   lines and 7,150 cells over the 145 photos.
3. **Density.** Ink in the cell divided by the cell area, then divided by the mean of its line. This removes
   contrast differences between bars and boxes, photos and font sizes.
4. **Weekly rows.** For each week: the mean density at position *i* over Toorisugari's lines, minus the same
   mean over all lines of the week (the week's median offset is removed). Positive means "denser than usual".
5. **Stack weeks 8-12.**

```
w08   ###..#..#...#.###.
w09   #.#.#.#.##.##..#..
w10   ##..###.#.#.#..#..
w11   #.#.#.####..#..#..
w12   #.#.#.#.#...#.###.
      K   A   M     I
```

The letters are a 3x5 pixel font (M is 5 wide) with one empty column between letters, in positions 1-17.
The longest line has 20 characters. Against the K-A-M-I bitmap, 87 of 90 cells agree. The three that do not
(week 8 position 2, week 11 positions 8 and 10) are within ±2% of zero. The correlation with the bitmap is
0.86. Random sets of 9 photos per week from the other senders give -0.46 ± 0.09 (2,000 draws, maximum -0.14).
None of the other five senders shows the letters.

## Reproduce

```
pip install numpy scipy pillow pywavelets
python subtitle_cells.py --data dataset --attribution attribution_kami.csv --png kami_bitmap.png --cells-csv cells.csv --profile-csv weekly_profile.csv
python check_word.py --cells cells.csv
python make_figures.py --data dataset --profile weekly_profile.csv --out figures   # needs matplotlib
```

`dataset/` is the task data (`credited/`, `anonymous/`); it is not in the repo.

| file | content |
|---|---|
| `attribute_final.py`, `finalize_table.py` | PRNU attribution of the 145 anonymous photos |
| `attribution_table.csv` | sender, orientation and z score for each anonymous photo |
| `attribution_kami.csv` | the same attribution as `file,handle,rotated180`, input for `subtitle_cells.py` |
| `subtitle_cells.py` | caption lines, character cells, weekly density rows, bitmap |
| `check_word.py` | match with the K-A-M-I bitmap for every sender and for random sets of photos |
| `make_figures.py` | the weekly density map and a caption cut into cells |

The other scripts in this folder, and `EXPLICATIE.md` / `DETALII.md`, are the search for the word before
Hint 4: pixel, JPEG, chroma and OCR leads that found nothing. They are kept as a record.
