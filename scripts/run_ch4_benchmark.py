from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from mffd.experiments import load_benchmark_config, run_benchmark
from mffd.utils import ensure_directory, select_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Chapter 4 benchmark experiments")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "ch4_benchmark.yaml",
        help="Path to the benchmark YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_benchmark_config(args.config)
    if config.model.num_classes != config.data.num_classes:
        raise ValueError("model.num_classes must match data.num_classes in benchmark config")

    set_seed(config.seed)
    device = select_device(config.runtime.device)
    result = run_benchmark(config, PROJECT_ROOT, device)

    output_dir = ensure_directory(PROJECT_ROOT / config.runtime.output_dir)
    output_path = output_dir / "chapter4_benchmark.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
