from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHARED_RUNS = ROOT.parent / "shared" / "runs"
DEFAULT_RUNS_REPORT = ROOT.parent / "shared" / "runs_report"
DEFAULT_BENCHMARK = ROOT / "reports" / "benchmarks" / "benchmark_policy_v3.json"


def resolve_existing(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = ROOT / resolved
    resolved = resolved.resolve()
    if not resolved.exists():
        raise SystemExit(f"Path not found: {resolved}")
    return resolved


def resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = ROOT / resolved
    return resolved.resolve()


def same_file(path_a: Path, path_b: Path) -> bool:
    try:
        return path_a.exists() and path_b.exists() and path_a.samefile(path_b)
    except OSError:
        return False


def copy_checkpoint(source: Path, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if same_file(source, dest):
        return "already_registered"
    shutil.copy2(source, dest)
    return "copied"


def link_checkpoint(source: Path, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if same_file(source, dest):
        return "already_registered"
    if dest.exists():
        dest.unlink()
    try:
        os.link(source, dest)
        return "hardlinked"
    except OSError:
        shutil.copy2(source, dest)
        return "hardlink_failed_copied"


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def find_related_runs_report(runs_report_dir: Path, run_name: str, checkpoint: Path, cache: Path) -> list[Path]:
    if not runs_report_dir.exists():
        return []
    needles = {
        run_name.lower(),
        checkpoint.name.lower(),
        checkpoint.stem.lower(),
        str(cache).lower(),
        cache.name.lower(),
    }
    matches: list[Path] = []
    for run_dir in sorted(path for path in runs_report_dir.iterdir() if path.is_dir()):
        haystack = run_dir.name.lower()
        for filename in ["summary.json", "config.json"]:
            path = run_dir / filename
            if path.exists():
                try:
                    haystack += "\n" + path.read_text(encoding="utf-8").lower()
                except OSError:
                    pass
        if "policy_v3" in haystack and any(needle and needle in haystack for needle in needles):
            matches.append(run_dir)
    return matches


def maybe_copy_benchmark(benchmark_path: Path, run_dir: Path) -> str | None:
    if not benchmark_path.exists():
        return None
    dest = run_dir / benchmark_path.name
    shutil.copy2(benchmark_path, dest)
    return str(dest)


def write_config(
    path: Path,
    *,
    run_name: str,
    checkpoint: Path,
    registered_checkpoint: Path,
    cache: Path,
    registration_mode: str,
    benchmark_copy: str | None,
    related_runs_report: list[Path],
) -> None:
    config = {
        "run_name": run_name,
        "policy_name": "policy_v3" if "policy_v3" in run_name.lower() or "policy_v3" in checkpoint.name.lower() else None,
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_source": str(checkpoint),
        "checkpoint_registered": str(registered_checkpoint),
        "cache": str(cache),
        "registration_mode": registration_mode,
        "model_content_modified": False,
        "retrained": False,
        "benchmark_report": benchmark_copy,
        "related_runs_report": [str(path) for path in related_runs_report],
    }
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_readme(
    path: Path,
    *,
    run_name: str,
    checkpoint: Path,
    registered_checkpoint: Path,
    cache: Path,
    registration_mode: str,
    benchmark_copy: str | None,
    related_runs_report: list[Path],
) -> None:
    lines = [
        f"Run: {run_name}",
        "",
        "This directory registers an existing policy checkpoint under shared/runs.",
        "No model weights were modified and no training was run by this registration tool.",
        "",
        f"Source checkpoint: {checkpoint}",
        f"Registered checkpoint: {registered_checkpoint}",
        f"Cache: {cache}",
        f"Registration mode: {registration_mode}",
    ]
    if benchmark_copy:
        lines.extend(["", f"Benchmark report copied: {benchmark_copy}"])
    else:
        lines.extend(["", "Benchmark report copied: none"])
    if related_runs_report:
        lines.append("")
        lines.append("Related shared/runs_report entries were detected and left untouched:")
        lines.extend(f"- {path}" for path in related_runs_report)
    else:
        lines.extend(["", "Related shared/runs_report entries: none detected"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Register an existing policy checkpoint under shared/runs without training.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--runs-dir", default=str(DEFAULT_SHARED_RUNS))
    parser.add_argument("--runs-report-dir", default=str(DEFAULT_RUNS_REPORT))
    parser.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--copy", action="store_true", help="Copy the checkpoint into the registered run directory.")
    mode.add_argument("--link", action="store_true", help="Hardlink the checkpoint; fallback to copy if linking fails.")
    args = parser.parse_args()

    checkpoint = resolve_existing(args.checkpoint)
    cache = resolve_existing(args.cache)
    runs_dir = resolve_path(args.runs_dir)
    runs_report_dir = resolve_path(args.runs_report_dir)
    benchmark = resolve_path(args.benchmark)

    run_dir = runs_dir / args.run_name
    checkpoints_dir = run_dir / "checkpoints"
    registered_checkpoint = checkpoints_dir / checkpoint.name
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.copy:
        registration_mode = copy_checkpoint(checkpoint, registered_checkpoint)
    else:
        registration_mode = link_checkpoint(checkpoint, registered_checkpoint)

    related_runs_report = find_related_runs_report(runs_report_dir, args.run_name, checkpoint, cache)
    benchmark_copy = maybe_copy_benchmark(benchmark, run_dir)
    write_config(
        run_dir / "config.json",
        run_name=args.run_name,
        checkpoint=checkpoint,
        registered_checkpoint=registered_checkpoint,
        cache=cache,
        registration_mode=registration_mode,
        benchmark_copy=benchmark_copy,
        related_runs_report=related_runs_report,
    )
    write_readme(
        run_dir / "README.txt",
        run_name=args.run_name,
        checkpoint=checkpoint,
        registered_checkpoint=registered_checkpoint,
        cache=cache,
        registration_mode=registration_mode,
        benchmark_copy=benchmark_copy,
        related_runs_report=related_runs_report,
    )

    result = {
        "run_dir": str(run_dir),
        "registered_checkpoint": str(registered_checkpoint),
        "registration_mode": registration_mode,
        "checkpoint_size": registered_checkpoint.stat().st_size,
        "benchmark_report": benchmark_copy,
        "related_runs_report_count": len(related_runs_report),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
