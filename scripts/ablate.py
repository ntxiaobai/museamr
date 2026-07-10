from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


ABLATIONS = {
    "base": {"use_spotlight": True, "use_pos_embedding": True, "use_glove_init": True},
    "nosp": {"use_spotlight": False, "use_pos_embedding": True, "use_glove_init": True},
    "nope": {"use_spotlight": True, "use_pos_embedding": False, "use_glove_init": True},
    "noglv": {"use_spotlight": True, "use_pos_embedding": True, "use_glove_init": False},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MuseAMR ablation smoke jobs.")
    parser.add_argument("--config", default="configs/museamr.yaml")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--ablation", choices=["base", "nosp", "nope", "noglv"], default="base")
    parser.add_argument("--fast-dev-run", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    config.setdefault("model", {}).update(ABLATIONS[args.ablation])
    config["model"]["ablation"] = args.ablation
    config.setdefault("logging", {})["output_dir"] = str(
        Path(config.get("logging", {}).get("output_dir", "outputs")) / "ablations" / args.ablation
    )
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
        temp_config = handle.name
    try:
        command = [
            sys.executable,
            "scripts/train.py",
            "--config",
            temp_config,
            "--fold",
            str(args.fold),
            "--device",
            "cpu",
        ]
        if args.fast_dev_run:
            command.append("--fast-dev-run")
        subprocess.run(command, check=True)
    finally:
        Path(temp_config).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
