"""Check the public Docker context without pulling or building runtime images."""

import os
import re
import tarfile
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RESTRICTED_MODULES = (
    "unke_editor.py",
    "preservation.py",
    "research_unke_backend.py",
)


DEMO_FILES = (
    "examples/demo_real_edit.py",
    "examples/data/eiffel_tower.jsonl",
    "examples/data/replacement_requests.jsonl",
    "examples/data/retention_benchmark.json",
    "examples/data/rule_ruletaker.json",
    "examples/data/procedure_wikihow.json",
    "examples/data/fact.json",
    "examples/data/event.json",
    "examples/data/sharegpt_sample.json",
    "examples/counterfact_anyedit/README.md",
    "examples/counterfact_anyedit/results/command.txt",
)
PRIVATE_DIRS = (
    "docs/codex-tasks",
    "emnlp_demo",
    "paper",
    "papers",
    "experiments",
    "artifacts",
    "saves",
    "code",
    ".local",
)
MACHINE_PATH = re.compile(rb"/(?:home/[^/\s]+/|netcache/|netdisk/)")


def test_source_manifest_boundaries():
    from setuptools._distutils.filelist import FileList

    candidates = [
        *DEMO_FILES,
        "docs/architecture.md",
        "examples/unlisted.txt",
        *(f"{name}/internal.md" for name in PRIVATE_DIRS),
        *(f"src/trainer/edit/{name}" for name in RESTRICTED_MODULES),
    ]
    manifest = FileList()
    manifest.set_allfiles(candidates)
    for line in (ROOT / "MANIFEST.in").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            manifest.process_template_line(line)
    assert set(manifest.files) == {*DEMO_FILES, "docs/architecture.md"}


@unittest.skipUnless(shutil.which("docker"), "Docker is not installed")
class DockerContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            result = subprocess.run(
                ["docker", "info"],
                capture_output=True,
                timeout=15,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise unittest.SkipTest("Docker daemon is unavailable") from exc
        if result.returncode:
            raise unittest.SkipTest("Docker daemon is unavailable")

    def test_context_can_build_public_python_package(self):
        # Use Docker's actual ignore processing, including negation order.
        with tempfile.TemporaryDirectory(prefix="know-surgery-context-") as directory:
            context = Path(directory) / "context"
            result = subprocess.run(
                [
                    "docker",
                    "build",
                    "--network=none",
                    "--pull=false",
                    "--progress=plain",
                    "--output",
                    f"type=local,dest={context}",
                    "-f",
                    "-",
                    str(ROOT),
                ],
                input="FROM scratch\nCOPY . /\n",
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env={**os.environ, "DOCKER_BUILDKIT": "1"},
                timeout=120,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            for name in RESTRICTED_MODULES:
                self.assertFalse((context / "src/trainer/edit" / name).exists(), name)
            for name in (
                "src/surgery.py",
                "webui/frontend/package.json",
                "setup.py",
                *DEMO_FILES,
            ):
                self.assertTrue((context / name).is_file(), name)

            for name in (
                *PRIVATE_DIRS,
                "scripts/size-baseline.json",
                ".claude/commands",
                "webui/frontend/vite.config.js",
                "webui/frontend/vite.config.d.ts",
            ):
                self.assertFalse((context / name).exists(), name)
            examples_files = {
                f.relative_to(context).as_posix()
                for f in (context / "examples").rglob("*")
                if f.is_file()
            }
            self.assertTrue(set(DEMO_FILES) <= examples_files)
            self.assertIn(
                "examples/counterfact_anyedit/results/run_trace.json",
                examples_files,
            )
            for path in context.rglob("*"):
                if path.is_file() and path.suffix in {
                    ".md",
                    ".py",
                    ".yaml",
                    ".jsonl",
                    ".ts",
                    ".tsx",
                }:
                    self.assertIsNone(
                        MACHINE_PATH.search(path.read_bytes()),
                        str(path.relative_to(context)),
                    )

            package = Path(directory) / "package"
            result = subprocess.run(
                [sys.executable, "setup.py", "build_py", "--build-lib", str(package)],
                cwd=context,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=120,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertTrue((package / "surgery.py").is_file())
            source_dist = Path(directory) / "dist"
            subprocess.run(
                [
                    sys.executable,
                    "setup.py",
                    "--quiet",
                    "sdist",
                    "--dist-dir",
                    str(source_dist),
                ],
                cwd=context,
                capture_output=True,
                check=True,
                timeout=120,
            )
            with tarfile.open(next(source_dist.glob("*.tar.gz"))) as archive:
                files = {name.partition("/")[2] for name in archive.getnames()}
            self.assertTrue(set(DEMO_FILES) <= files)
            self.assertFalse(
                any(
                    name == d or name.startswith(d + "/")
                    for name in files
                    for d in PRIVATE_DIRS
                )
            )
            for name in RESTRICTED_MODULES:
                self.assertFalse((package / "trainer/edit" / name).exists(), name)


if __name__ == "__main__":
    unittest.main()
