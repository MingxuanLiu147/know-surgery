"""Setuptools build hooks for the public Know-Surgery distribution.

PEP 621 metadata, including the release version, lives in pyproject.toml.
"""

from pathlib import Path
from runpy import run_path
import subprocess

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "webui/frontend"
RESTRICTED = ("unke_editor.py", "preservation.py", "research_unke_backend.py")


def require_public_source():
    """Reject private editor implementations before building an archive."""
    for name in RESTRICTED:
        if (ROOT / "src/trainer/edit" / name).exists():
            raise RuntimeError(
                f"Restricted implementation cannot be distributed: {name}"
            )


def build_frontend():
    """Git builds need Node. Release sdists already contain the compiled UI."""
    index = FRONTEND / "dist/index.html"
    if index.is_file():
        if not (ROOT / ".git").exists():
            return  # Published sdists include the frontend and need only Python.
        inputs = [
            *FRONTEND.glob("*.json"),
            FRONTEND / "index.html",
            FRONTEND / "vite.config.ts",
        ]
        for folder in ("src", "public"):
            inputs.extend(
                path for path in (FRONTEND / folder).rglob("*") if path.is_file()
            )
        if all(path.stat().st_mtime <= index.stat().st_mtime for path in inputs):
            return
    try:
        subprocess.run(
            ["npm", "ci", "--no-audit", "--no-fund"], cwd=FRONTEND, check=True
        )
        subprocess.run(["npm", "run", "build"], cwd=FRONTEND, check=True)
    except FileNotFoundError as error:
        raise RuntimeError(
            "Building from a Git checkout requires Node.js 22.18+ and npm."
        ) from error


class SourceDistribution(sdist):
    def run(self):
        require_public_source()
        build_frontend()
        super().run()


class BuildPy(build_py):
    def run(self):
        require_public_source()
        if not self.editable_mode:
            build_frontend()
        super().run()
        if self.editable_mode:
            return
        # Keep checkout-relative paths for Hydra, Skills, examples and the WebUI.
        for directory, suffixes, destination in (
            (
                ".claude/skills",
                {".md", ".py", ".json", ".yaml"},
                "know_surgery/.claude/skills",
            ),
            (
                "demos",
                {".json", ".jsonl", ".md", ".yaml", ".png"},
                "know_surgery/demos",
            ),
            (
                "webui/frontend/dist",
                {
                    ".html",
                    ".js",
                    ".css",
                    ".png",
                    ".svg",
                    ".woff2",
                    ".txt",
                    ".md",
                    ".json",
                    ".ico",
                    ".map",
                },
                "webui/frontend/dist",
            ),
        ):
            source_root = ROOT / directory
            for source in sorted(source_root.rglob("*")):
                if not source.is_file() or source.suffix not in suffixes:
                    continue
                if "__pycache__" in source.parts:
                    continue
                target = (
                    Path(self.build_lib) / destination / source.relative_to(source_root)
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                self.copy_file(str(source), str(target))
        scripts = Path(self.build_lib) / "know_surgery/scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        for name in run_path(str(ROOT / "src/know_surgery/skill_export.py"))[
            "WORKFLOW_SCRIPTS"
        ]:
            self.copy_file(str(ROOT / "scripts" / name), str(scripts / name))


setup(
    cmdclass={"build_py": BuildPy, "sdist": SourceDistribution},
    packages=find_packages("src") + ["know_surgery.configs", "webui", "webui.backend"],
    package_dir={"": "src", "know_surgery.configs": "configs", "webui": "webui"},
    py_modules=[path.stem for path in sorted((ROOT / "src").glob("*.py"))],
    package_data={
        "know_surgery.configs": [
            path.relative_to(ROOT / "configs").as_posix()
            for path in sorted((ROOT / "configs").rglob("*"))
            if path.is_file() and path.suffix in {".yaml", ".json"}
        ],
    },
    include_package_data=False,
)
