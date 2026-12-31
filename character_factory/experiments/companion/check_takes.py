"""Contact sheets for the hands, and whether they are home before the closing blend. Runs on the Mac."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from video import decode


def rest_error(frames, tail=9):
    """Largest mean difference from the opening pose, below the face, in the last frames."""
    body = frames[:, int(frames.shape[1] * .4)::3, ::3].astype(np.int16)
    return float(max(np.abs(f - body[0]).mean() for f in body[-tail:]))


def sheet(frames, count=16, columns=4):
    top = int(frames.shape[1] * .38)
    picks = np.linspace(0, len(frames) - 1, count).round().astype(int)
    tiles = []
    for i in picks:
        tile = cv2.resize(frames[i, top:], None, fx=.7, fy=.7, interpolation=cv2.INTER_AREA)
        cv2.putText(tile, str(i), (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 5)
        cv2.putText(tile, str(i), (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        tiles.append(tile)
    return np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, count, columns)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("takes", nargs="+", type=Path, help="Folders that hold raw.mp4")
    for folder in p.parse_args().takes:
        frames = decode(folder / "raw.mp4", 704, 1248)
        cv2.imwrite(str(folder / "hands.jpg"), sheet(frames), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(folder.name, len(frames), "frames, difference from rest at the end:", round(rest_error(frames), 2))
