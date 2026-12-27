"""Package verified captures as independent, file:// compatible browser resources."""
import argparse
import base64
import json
from pathlib import Path


def pack(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for index in range(32):
        sample = json.loads((source / f"{index:02d}.json").read_text(encoding="utf-8-sig"))
        if sample["layers"] != [1, 14, 28] or sample["heads"] != [3, 4] or sample["kvHead"] != 2:
            raise ValueError("Unexpected layer/head layout")
        if sample["width"] != 128 or len(sample["data"]) != 3:
            raise ValueError("Unexpected dimensions")
        for layer in sample["data"]:
            for field in ("q3", "q4", "k", "v"):
                if len(base64.b64decode(layer[field], validate=True)) != len(sample["ids"]) * 128 * 4:
                    raise ValueError(f"Invalid matrix size in record {index}")
        # JSON is serialized, not copied as executable source. Only model data is stored.
        payload = json.dumps(sample, separators=(",", ":"), allow_nan=False)
        (destination / f"{index:02d}.js").write_bytes(
            f"GomokuQKVData({index},{payload});\n".encode("ascii")
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "qkv-data")
    args = parser.parse_args()
    pack(args.source, args.out)
