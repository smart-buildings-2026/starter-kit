"""Build the Kaggle Dataset zip for the current submission (a3-kit.zip / a4-kit.zip).

The policy and variant come from SUBMISSION_POLICY / SUBMISSION_VARIANT in
smart_buildings/baselines/transfer_policy.py. Upload the zip as a Kaggle Dataset
(e.g. slug ``a4-kit-data``) and attach it to ``kaggle_submission.ipynb``. The
zip carries KAGGLE_SOURCE.json with the git commit, the working-tree dirty flag,
the policy/variant TransferPolicy uses, and a sha256 per file, so a Kaggle score
can be traced to the exact source.

    python scripts/build_a3_kit.py            # -> <policy>-kit.zip at the repo root
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = ("LICENSE", "NOTICE", "README.md", "pyproject.toml", "kaggle_submission.ipynb")
SKIP_PARTS = {"__pycache__", "results", ".ipynb_checkpoints"}
REQUIRED = (
    "smart_buildings/__init__.py",
    "smart_buildings/baselines/pid.py",
    "smart_buildings/baselines/pid_plus.py",
    "smart_buildings/baselines/a3_policy.py",
    "smart_buildings/baselines/a4_policy.py",
    "smart_buildings/baselines/hbd_policy.py",
    "smart_buildings/baselines/transfer_policy.py",
)


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def source_paths() -> list[Path]:
    paths = [Path(p) for p in ROOT_FILES if (ROOT / p).is_file()]
    for path in sorted((ROOT / "smart_buildings").rglob("*")):
        rel = path.relative_to(ROOT)
        if path.is_file() and not SKIP_PARTS.intersection(rel.parts) and path.suffix != ".pyc":
            paths.append(rel)
    return paths


def _transfer_constant(name: str) -> str:
    text = (ROOT / "smart_buildings/baselines/transfer_policy.py").read_text(encoding="utf-8")
    match = re.search(rf'^{name}\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return match.group(1) if match else "unknown"


def build(output: Path) -> None:
    paths = source_paths()
    names = {p.as_posix() for p in paths}
    missing = [r for r in REQUIRED if r not in names]
    if missing:
        raise SystemExit(f"missing required files: {missing}")

    manifest = {
        "submission": _transfer_constant("SUBMISSION_POLICY").upper(),
        "variant": _transfer_constant("SUBMISSION_VARIANT"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", "smart_buildings")),
        "files": {},
    }
    tmp = output.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
        for rel in paths:
            payload = (ROOT / rel).read_bytes()
            manifest["files"][rel.as_posix()] = sha256(payload).hexdigest()
            archive.writestr(rel.as_posix(), payload)
        archive.writestr("KAGGLE_SOURCE.json", json.dumps(manifest, indent=2) + "\n")
    tmp.replace(output)
    print(f"{output}: {len(paths)} files, policy={manifest['submission']}, variant={manifest['variant']}, "
          f"commit={manifest['git_commit'][:10]}, dirty={manifest['git_dirty']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None,
                        help="default: <policy>-kit.zip at the repo root")
    output = parser.parse_args().output
    if output is None:
        output = ROOT / f"{_transfer_constant('SUBMISSION_POLICY').lower()}-kit.zip"
    build(output.resolve())


if __name__ == "__main__":
    main()
