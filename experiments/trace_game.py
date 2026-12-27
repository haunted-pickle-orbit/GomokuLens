"""Record the live game. Run python -B experiments/trace_game.py --output runs/game-sample.js.

Requires Node.js for the exact browser shortlist and the local Qwen3 checkpoint.
"""
import argparse
import json
from pathlib import Path
import subprocess

if __package__:
    from . import live
else:
    import live


BLACK = ("H8", "G7", "F8", "E8", "J10", "E5", "K11")
PAIR = [210, 211]


def shortlist(moves):
    script = 'console.log(JSON.stringify(require("./lab.js").shortlist(process.argv.slice(1))))'
    return json.loads(subprocess.check_output(["node", "-e", script, *moves], cwd=live.ROOT))


def won(moves):
    stones = {(ord(m[0]), int(m[1:])) for m in moves[::-2]}
    return any(all((x + dx * i, y + dy * i) in stones for i in range(1, 5))
               for x, y in stones for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)))


def play(readout):
    moves, probes = [], []
    for move in BLACK:
        moves.append(move)
        opts = shortlist(moves)
        query = dict(moves=moves.copy(), opts=opts, trace=PAIR)
        live.validate(query)
        probe = readout(**query)
        if "trace" not in probe:
            raise RuntimeError(f"Trace capture failed: {probe.get('traceSkipped')}")
        probabilities = probe["probs"]
        pick = probabilities.index(max(probabilities))
        moves.append(opts[pick])
        probes.append(probe)
        print(move, opts, "->", moves[-1], *probabilities, flush=True)
        if won(moves):
            break
    if not won(moves):
        raise RuntimeError("Expected White to connect five with the pinned checkpoint")
    return dict(moves=moves, probes=probes)


def serialize(game):
    lines = ["const GomokuGameSample = {", f'  "moves":{json.dumps(game["moves"])},"probes":[']
    lines.append(",\n".join("    " + json.dumps(probe, separators=(",", ":"), allow_nan=False)
                             for probe in game["probes"]))
    lines.extend(["  ]", "};", "if (typeof module !== 'undefined') module.exports = GomokuGameSample;"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--embedding-model", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    args.causal_model = None
    if args.output.exists() or args.output.suffix.lower() != ".js":
        parser.error("--output must name a new .js file")
    game = play(live.Readout(args))
    payload = serialize(game)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="ascii", newline="\n") as target:
        target.write(payload)


if __name__ == "__main__":
    main()
