"""Compare the same four Gomoku puzzles across option orders and interventions."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

if __package__:
    from .infer import examples
else:
    from infer import examples

SAMPLES = Path(__file__).resolve().parents[1] / "samples.js"
VIEWS = ("original", "rotated", "mirrored", "ablated")
TARGETS = ("J8", "K7", "H8", None)  # The opening has no unique answer.
BASE = list(examples())


def bundled(path):
    """Decode the literal data array only. Never execute JavaScript."""
    text = path.read_text(encoding="utf-8-sig")
    match = re.search(r"^\s*const\s+GomokuSamples\s*=\s*", text, re.MULTILINE)
    if not match:
        raise ValueError("Expected const GomokuSamples = [ ... ]")
    groups, _ = json.JSONDecoder().raw_decode(text, match.end())
    if not isinstance(groups, list) or len(groups) != len(VIEWS):
        raise ValueError("Expected four arrays in samples.js")
    return dict(zip(VIEWS, groups))


def compare(groups):
    """Validate alignment first, then recover each point by its original option index."""
    rows = []
    if "original" not in groups:
        raise ValueError("Missing original records")
    model = None
    for view in VIEWS:
        if view not in groups:
            continue
        data = groups[view]
        if not isinstance(data, list) or len(data) != 8 or not all(isinstance(r, dict) for r in data):
            raise ValueError(f"{view}: expected 8 records")
        layouts = [(r.get("moves"), r.get("opts")) for r in data]
        angles = (90, 180, 270) if view == "rotated" else (0,)
        angle = next((a for a in angles if layouts == list(examples(a, view == "mirrored"))), None)
        if angle is None:
            raise ValueError(f"{view}: check the moves, option order, and board transform")
        for i, record in enumerate(data):
            signature = tuple(record.get(k) for k in ("modelType", "dim", "heads", "layers"))
            if model is None:
                model = signature
            if signature != model:
                raise ValueError(f"{view}: inconsistent model metadata")
            scores = record.get("probs")
            if (not isinstance(scores, list) or len(scores) != 3
                    or not all(type(x) in (int, float) and 0 <= x <= 1 for x in scores)
                    or not math.isclose(sum(scores), 1, abs_tol=1e-5)):
                raise ValueError(f"{view}: invalid probabilities in record {i + 1}")
            j = scores.index(max(scores))
            point = BASE[i][1][j]
            target = TARGETS[i // 2]
            rows.append(dict(
                condition=view, rotation=angle, puzzle=i // 2 + 1,
                order="CAB" if i % 2 else "ABC", letter="ABC"[j],
                observed=record["opts"][j], mapped=point, weight=scores[j],
                target=target, correct=None if target is None else int(point == target),
                changed_vs_original=int(point != rows[i]["mapped"]) if view != "original" else 0,
                changed_by_reorder=int(point != rows[-1]["mapped"]) if i % 2 else None,
            ))
    return rows


def report(rows):
    print("Condition   Reorder  vs original  #1 J8  #2 K7  #3 H8  Tactical    Mapped picks (ABC/CAB)")
    for i in range(0, len(rows), 8):
        group = rows[i:i + 8]
        name = group[0]["condition"]
        reorder = sum(r["changed_by_reorder"] for r in group[1::2])
        changed = sum(r["changed_vs_original"] for r in group)
        hits = [a["correct"] + b["correct"] for a, b in zip(group[:6:2], group[1:6:2])]
        pairs = "  ".join(a["mapped"] + "/" + b["mapped"] for a, b in zip(group[::2], group[1::2]))
        baseline = "-" if name == "original" else f"{changed}/8"
        print(f"{name:<11} {reorder}/4      {baseline:<10}   "
              + "    ".join(f"{n}/2" for n in hits)
              + f"    {sum(hits)}/6 ({sum(hits) / 6:.0%})   {pairs}")
    print("Puzzle 4 is included in move changes only. Ties use the first listed option.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, help="Bundled samples.js file (default: repository copy)")
    for name in VIEWS:
        parser.add_argument("--" + name, type=Path, metavar="JSON", help=f"{name.capitalize()} run of infer.py")
    parser.add_argument("--csv", type=Path, help="Write per-prompt results to a new CSV file")
    args = parser.parse_args()
    files = {k: getattr(args, k) for k in VIEWS if getattr(args, k)}
    if files and (args.samples or "original" not in files):
        parser.error("Use --samples alone or supply --original alongside the JSON variants")
    try:
        groups = ({k: json.loads(p.read_text(encoding="utf-8-sig")) for k, p in files.items()}
                  if files else bundled(args.samples or SAMPLES))
        rows = compare(groups)
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        report(rows)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
