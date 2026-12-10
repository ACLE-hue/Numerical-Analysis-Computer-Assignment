"""运行计划书试验，或从已有运行记录重绘。"""

import argparse
import csv
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from .experiments import run_experiments
from .figures import plot_results


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "plan.json"
PLOT_INPUTS = ("summary.csv", "comparisons.csv", "calibration.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, contents):
    path.write_text(json.dumps(contents, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def redraw(output):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    for name in PLOT_INPUTS:
        if digest(output / name) != manifest["artifact_sha256"][name]:
            raise ValueError(f"Plot input differs from the run manifest: {name}")
    plot_results(output)


def run(config_path, output):
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes.decode("utf-8-sig"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".towed-array-", dir=output.parent) as folder:
        destination = Path(folder) / "run"
        destination.mkdir()
        start = perf_counter()
        result = run_experiments(config)
        elapsed = perf_counter() - start
        write_json(destination / "calibration.json", result.calibration)
        write_json(destination / "verification.json", result.verification)
        write_rows(destination / "trials.csv", result.trials)
        write_rows(destination / "summary.csv", result.summary)
        write_rows(destination / "comparisons.csv", result.comparisons)
        write_rows(destination / "decisions.csv", result.decisions)
        source_files = sorted((ROOT / "towed_array").glob("*.py"))
        artifact_files = sorted(destination.iterdir())
        write_json(destination / "manifest.json", {
            "schema_version": 1,
            "command": ["python", "-m", "towed_array", *sys.argv[1:]],
            "versions": {"python": platform.python_version(), "numpy": version("numpy"),
                         "matplotlib": version("matplotlib")},
            "config_file": config_path.name, "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "config": config, "experiments": result.sweeps,
            "source_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in source_files},
            "artifact_sha256": {p.name: digest(p) for p in artifact_files},
            "computation_seconds": elapsed,
        })
        redraw(destination)
        destination.rename(output)
    print(f"Results: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG, help="试验 JSON 配置")
    parser.add_argument("--output", type=Path, help="运行产物目录")
    parser.add_argument("--plot-only", type=Path, metavar="RUN", help="核对已有记录并重绘")
    args = parser.parse_args()
    if args.plot_only:
        if args.output is not None or args.config != CONFIG:
            parser.error("--plot-only uses the saved run and takes no other options")
        redraw(args.plot_only)
        print(f"Figures: {args.plot_only / 'figures'}")
        return
    output = args.output or ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    run(args.config, output)


if __name__ == "__main__":
    main()
