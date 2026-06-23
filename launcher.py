from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


REQUIRED_PATHS = (
    Path(".venv") / "Scripts" / "python.exe",
    Path("app.py"),
    Path("frontend"),
    Path("backend"),
    Path("tools"),
    Path("models") / "policy_v3_full_e20.pt",
)


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def executable_dir() -> Path:
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def has_project_files(root: Path) -> bool:
    return all((root / path).exists() for path in REQUIRED_PATHS)


def project_root() -> Path:
    root = executable_dir()
    if has_project_files(root):
        return root

    # PyInstaller leaves the onefile artifact in dist by default. This keeps the
    # build smoke path usable while production launchers should live at project root.
    if root.name.lower() == "dist" and has_project_files(root.parent):
        return root.parent

    return root


def missing_paths(root: Path) -> list[Path]:
    return [path for path in REQUIRED_PATHS if not (root / path).exists()]


def print_missing_requirements(root: Path, missing: list[Path]) -> None:
    print("Headtris launcher cannot start because required files are missing.")
    print("")
    print(f"Project root checked: {root}")
    print("")
    print("Missing:")
    for path in missing:
        print(f"  - {path}")
    print("")
    print("This launcher exe is not standalone. Keep it next to the Headtris")
    print("project files, including .venv, frontend, backend, tools, and models.")


def main() -> int:
    root = project_root()
    missing = missing_paths(root)
    if missing:
        print_missing_requirements(root, missing)
        input("Press Enter to exit...")
        return 1

    python_exe = root / ".venv" / "Scripts" / "python.exe"
    app_py = root / "app.py"
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")

    print(f"Headtris project root: {root}")
    print(f"Starting: {python_exe} {app_py.name}")
    return subprocess.call([str(python_exe), str(app_py)], cwd=str(root), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
