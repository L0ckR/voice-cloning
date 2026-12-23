"""Select conservative pitch edits using anchors, stress and contour scores."""

import argparse
import re
import shutil
from pathlib import Path

import numpy as np

if __package__:
    from . import evaluate, prepare, voice
else:
    import evaluate
    import prepare
    import voice


def score(grid, metrics, anchor_delta, self_cosine):
    if not grid or not metrics or anchor_delta < 0 or self_cosine < 0.98:
        return None
    if (
        not np.isfinite([anchor_delta, self_cosine]).all()
        or not np.isfinite(metrics).all()
    ):
        return None
    matched = 0
    for word in grid:
        if word["expected"] and word["peak"]:
            if word["expected"] != word["peak"]:
                return None
            matched += 1
    before, after = np.mean(metrics, axis=0)
    return (matched, -float(after)) if before > after else None


def choose(export, dry, grid, candidates, out):
    if out.exists():
        raise ValueError("Choose a new directory")
    rows = voice.export_rows(export)
    ids = prepare.load(voice.SELECTION)["anchors"]
    if set(ids) & set(prepare.load(voice.WORK / "holdout.json")):
        raise ValueError("Anchor recordings overlap the holdout")
    embed = evaluate.speaker_model()

    def vector(path):
        return embed(evaluate.decode(path))

    anchors = np.stack([vector(rows[i - 1][1]) for i in ids])

    def similarity(v):
        return float(np.median(anchors @ v))

    grids = prepare.load(grid)
    sources = [dry, *candidates]
    if len({s.name for s in [*sources, out]}) != len(sources) + 1:
        raise ValueError("Use unique directory names")
    scores = [prepare.load(path / "phrases.json") for path in candidates]
    selected = {}
    for key, words in grids[dry.name].items():
        if not re.fullmatch(r"[0-9]{2,}", key) or not words:
            raise ValueError("Incomplete dry alignment")
        name = key + ".wav"
        original = vector(dry / name)
        base = similarity(original)
        best = None
        selected[key] = dry
        for path, metrics in zip(candidates, scores, strict=True):
            current = grids[path.name][key]
            if len(current) != len(words):
                continue
            v = vector(path / name)
            rank = score(
                current, metrics[key], similarity(v) - base, float(v @ original)
            )
            if rank is not None and (best is None or rank > best):
                selected[key] = path
                best = rank
    out.mkdir(parents=True)
    for key, source in selected.items():
        name = key + ".wav"
        shutil.copyfile(source / name, out / name)
    prepare.save(
        out / "grid.json",
        {out.name: {k: grids[v.name][k] for k, v in selected.items()}},
    )
    prepare.save(
        out / "selection.json", {k: sources.index(v) for k, v in selected.items()}
    )
    print(
        "Selected edits", sum(s != dry for s in selected.values()), "of", len(selected)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "dry", "grid", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("candidates", type=Path, nargs="+")
    a = p.parse_args()
    choose(a.export, a.dry, a.grid, a.candidates, a.out)
