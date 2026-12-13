"""Check both final adapters and their submitted files with only the standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(folder, selected):
    info = json.loads((folder / "run.json").read_text())
    cfg = json.loads((folder / "adapter/adapter_config.json").read_text())
    weights = folder / "adapter/adapter_model.safetensors"
    assert cfg["base_model_name_or_path"] == info["model"] == MODEL
    assert cfg["r"] == 8 and cfg["lora_alpha"] == 16
    assert set(cfg["target_modules"]) == {"q_proj", "v_proj", "o_proj"}
    with weights.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    assert len(header) == 24 * 3 * 2 and all("lora_" in k for k in header)
    count = sum(math.prod(v["shape"]) for v in header.values())
    assert count == info["params"] == 884736
    assert max(v["data_offsets"][1] for v in header.values()) + length + 8 == weights.stat().st_size
    csv_path = folder / "submission.csv"
    assert checksum(csv_path) == info["sha256"]
    assert selected[info["kaggle"]["ref"]] == info["kaggle"]["fileName"]
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["id", "answer"]
        rows = list(reader)
    assert len(rows) == len({r["id"] for r in rows}) == 600
    assert all(r["id"] and int(r["answer"]) != -999999 for r in rows)
    print(f"{info['adapter']}   {count:,} parameters   {len(rows)} rows   {checksum(csv_path)}")
    return [r["id"] for r in rows]


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert checksum(ROOT / name) == digest, name
    chosen = json.loads((ROOT / "metrics/finals.json").read_text())
    filenames = {str(r["ref"]): r["file"] for r in chosen}
    assert check(ROOT, filenames) == check(ROOT / "early", filenames)
    print("Both selected submissions and all listed files passed.")
