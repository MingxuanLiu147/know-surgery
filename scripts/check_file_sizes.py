"""Enforce the 20 KiB source-size ratchet on staged blobs, a PR, or a checkout."""

import argparse
import fnmatch
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

LIMIT = 20_480
BASELINE = "scripts/size-baseline.json"
# The local research checkout also tracks historical non-product artifacts.
# Only the whole-working-tree inventory excludes them. Staging a change or
# submitting a PR still checks the actual changed paths.
LOCAL_ONLY = {
    ".cache",
    "artifacts",
    "code",
    "emnlp_demo",
    "experiments",
    "paper",
    "papers",
    "saves",
}


def git(*args):
    return subprocess.run(["git", *args], stdout=subprocess.PIPE, check=True).stdout


def names(*args):
    return [os.fsdecode(name) for name in git(*args).split(b"\0") if name]


def exempt(path):
    name = PurePosixPath(path)
    return (
        path.startswith(
            (
                "configs/",
                "examples/counterfact_anyedit/results/",
                "docs/codex-tasks/",
                "webui/frontend/public/fonts/",
            )
        )
        or path == "webui/frontend/src/data/benchmark-results.json"
        or name.name == "package-lock.json"
        or fnmatch.fnmatchcase(name.name, "requirements*.lock")
        or name.suffix.lower() in {".woff2", ".png", ".svg", ".pdf"}
    )


def tree_sizes(ref):
    """Read immutable Git sizes, excluding tree entries and submodule commits."""
    sizes = {}
    for record in git("ls-tree", "-rlz", ref).split(b"\0"):
        if record:
            header, path = record.split(b"\t", 1)
            _, kind, _, size = header.split()
            if kind == b"blob":
                sizes[os.fsdecode(path)] = int(size)
    return sizes


def baseline(raw):
    if raw is None:
        return {}

    def distinct(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError(f"duplicate entry in {BASELINE}")
        return result

    caps = json.loads(raw, object_pairs_hook=distinct)
    if not isinstance(caps, dict) or any(
        type(size) is not int or size <= LIMIT or exempt(path)
        for path, size in caps.items()
    ):
        raise ValueError(
            f"{BASELINE} must map non-exempt oversized paths to integer byte counts"
        )
    return caps


def staged_snapshot(paths):
    entries = {}
    for record in git("ls-files", "--stage", "-z").split(b"\0"):
        if record:
            header, raw_path = record.split(b"\t", 1)
            mode, object_id, stage = header.split()
            path = os.fsdecode(raw_path)
            if stage != b"0":
                raise ValueError(f"unmerged index entry: {path!r}")
            if mode != b"160000" and path in paths:
                entries[path] = int(git("cat-file", "-s", object_id.decode()))
    return entries


def working_snapshot():
    sizes = {}
    for path in names("ls-files", "-z", "--cached", "--others", "--exclude-standard"):
        if path.split("/", 1)[0] in LOCAL_ONLY:
            continue
        file = Path(path)
        if file.is_symlink() or file.is_file():
            sizes[path] = file.lstat().st_size
    return sizes


def check(options):
    os.chdir(os.fsdecode(git("rev-parse", "--show-toplevel").rstrip(b"\n")))
    has_head = (
        subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "HEAD"],
            stdout=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    ref = (
        os.fsdecode(git("merge-base", options.base, "HEAD").strip())
        if options.base
        else "HEAD"
    )
    previous = tree_sizes(ref) if has_head else {}
    has_baseline = BASELINE in previous
    old = baseline(git("show", f"{ref}:{BASELINE}") if has_baseline else None)

    if options.all:
        sizes = working_snapshot()
        caps = baseline(Path(BASELINE).read_bytes() if BASELINE in sizes else None)
        checked = set(sizes)
    elif options.base:
        sizes = tree_sizes("HEAD")
        caps = baseline(git("show", f"HEAD:{BASELINE}") if BASELINE in sizes else None)
        checked = set(names("diff", "--no-renames", "--name-only", "-z", ref, "HEAD"))
    else:
        checked = set(names("diff", "--cached", "--no-renames", "--name-only", "-z"))
        caps = baseline(
            git("show", f":{BASELINE}")
            if names("ls-files", "-z", "--", BASELINE)
            else None
        )
        sizes = staged_snapshot(checked | old.keys() | caps.keys())

    errors = []
    for path in sorted(checked | old.keys() | caps.keys()):
        if exempt(path):
            continue
        size = sizes.get(path, 0)
        cap = caps.get(path)
        if size <= LIMIT:
            if cap is not None:
                errors.append(f"{path!r}: remove the entry from {BASELINE} ({size} B)")
            continue
        # Bootstrap only from an already oversized blob in the trusted parent.
        # Later edits cannot grant new exceptions, raise a cap or undo a shrink.
        previous_size = previous.get(path, 0)
        ceiling = min(
            previous_size, old.get(path, LIMIT) if has_baseline else previous_size
        )
        if cap is None or size > ceiling or cap != size:
            errors.append(
                f"{path!r}: {size} B; allowed {max(LIMIT, ceiling) if cap is not None else LIMIT} B; "
                f"{BASELINE} must record the actual size of a grandfathered file"
            )
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--base", metavar="REF", help="check committed changes since the merge base"
    )
    mode.add_argument(
        "--all", action="store_true", help="check product files in the working tree"
    )
    try:
        errors = check(parser.parse_args())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"File-size check failed: {exc}", file=sys.stderr)
        return 1
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"File-size check passed ({LIMIT:,} B limit).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
