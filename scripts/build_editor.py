#!/usr/bin/env python3
"""Build the patched SuperSplat editor (served under /editor/) into editor-dist/."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "supersplat"
PATCH = ROOT / "editor-patches" / "0001-samsplat-bridge.patch"
REPO = "https://github.com/playcanvas/supersplat"
COMMIT = "7912e1d78b7a98cff26f7c8c2820a784b537819e"  # tag v3.9.2
NPM = shutil.which("npm")

for tool in ("git", "node", "npm"):
    if not shutil.which(tool):
        sys.exit(f"error: '{tool}' not found on PATH (Node >= 20.19 and git are required)")


def run(*cmd, cwd=VENDOR, check=True, **kwargs):
    return subprocess.run(cmd, cwd=cwd, check=check, **kwargs)


if not (VENDOR / ".git").exists():
    run("git", "clone", REPO, str(VENDOR), cwd=ROOT)
if run("git", "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip() != COMMIT:
    run("git", "fetch", "--tags", "origin", check=False)
    run("git", "checkout", "--detach", COMMIT)

already_applied = run("git", "apply", "--reverse", "--check", str(PATCH), check=False, capture_output=True).returncode == 0
if not already_applied:
    run("git", "apply", str(PATCH))

run(NPM, "ci")
shutil.rmtree(VENDOR / "dist", ignore_errors=True)
run(NPM, "run", "build", env={**os.environ, "BASE_HREF": "/editor/", "BUILD_TYPE": "release"})

shutil.rmtree(ROOT / "editor-dist", ignore_errors=True)
shutil.copytree(VENDOR / "dist", ROOT / "editor-dist")
print("editor built into editor-dist/")
