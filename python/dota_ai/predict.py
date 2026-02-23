from __future__ import annotations

import argparse
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Rust Dota analyzer from Python")
    parser.add_argument("--input", required=True, help="Path to JSON feature snapshot")
    parser.add_argument("--model", default=None, help="Optional trained model path")
    parser.add_argument("--rust-binary", default="cargo run --quiet --", help="Rust runner command")
    args = parser.parse_args()

    cmd = [*args.rust_binary.split(), "--input", args.input]
    if args.model:
        cmd.extend(["--model", args.model])

    completed = subprocess.run(cmd, check=True, text=True, capture_output=True)
    print(completed.stdout)


if __name__ == "__main__":
    main()
