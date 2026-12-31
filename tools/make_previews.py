"""Makes assets/moves.png, the picture of each move shown in the window, from
Kawarimi's own offline drawings. Needs opencv-python.

  for e in crows smoke ...; do kawarimi --offline DIR/$e --effect $e --scenes seen; done
  kawarimi --offline DIR/powers --scenes powers
  python tools/make_previews.py DIR assets/moves.png
"""

import sys

import cv2
import numpy as np

# Each move's sheet and which of its pictures to take, in the window's order.
EFFECTS = [("crows", 3), ("smoke", 8), ("sweep", 0), ("petals", 5), ("burn", 5), ("lightning", 3), ("rift", 3), ("void", 6),
           ("shadow", 5), ("cleave", 8), ("decay", 5), ("step", 3), ("shatter", 6), ("water", 4), ("portal", 6), ("glitch", 5)]
POWERS = [("in-hand", 0), ("chidori", 3), ("kamehameha", 6), ("power-aura", 5), ("hollow-purple", 6), ("spirit-gun", 4), ("mystic-shield", 3), ("heart-hands", 6)]
COLUMNS = 6
SIZE = (400, 225)


def main(source, out):
    sheets = [(f"{source}/{e}/{e}-seen-leaving.bmp", k) for e, k in EFFECTS] + [(f"{source}/powers/power-{p}.bmp", k) for p, k in POWERS]
    cells = []
    for path, k in sheets:
        sheet = cv2.imread(path)
        if sheet is None:
            sys.exit(f"missing: {path}")
        x, y = k % 2 * 640, k // 2 * 360
        # The person and what is round them.
        cells.append(cv2.resize(sheet[y + 60:y + 330, x + 80:x + 560], SIZE, interpolation=cv2.INTER_AREA))
    rows = [np.hstack(cells[i:i + COLUMNS]) for i in range(0, len(cells), COLUMNS)]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_PNG_COMPRESSION, 9])


if __name__ == "__main__":
    main(*sys.argv[1:])
