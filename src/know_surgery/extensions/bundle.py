"""Read untrusted extension bundles and locate installed manifests."""

from __future__ import annotations

import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import yaml

from .schema import ExtensionManifest, ExtensionSchemaError, _safe_relative_path

MAX_BUNDLE_BYTES = 50 * 1024 * 1024
MAX_BUNDLE_FILES = 1_000
ALLOWED_BUNDLE_ROOTS = frozenset(
    ("extension.yaml", "README.md", "configs", "data", "src", "tests")
)


@dataclass(frozen=True)
class _BundleView:
    source: Path
    files: dict[str, bytes]
    directories: frozenset[str]

    def has_file(self, path: str) -> bool:
        return path in self.files

    def has_tree(self, root: str) -> bool:
        prefix = root.rstrip("/") + "/"
        return root in self.directories or any(
            path.startswith(prefix) for path in self.files
        )

    def read(self, path: str) -> bytes:
        return self.files[path]


def _normalize_archive_member(name: str) -> str:
    if "\\" in name:
        raise ExtensionSchemaError(f"archive member {name!r} must use POSIX separators")
    if name.startswith("/") or "\x00" in name:
        raise ExtensionSchemaError(f"unsafe archive member: {name!r}")
    path = PurePosixPath(name.rstrip("/"))
    if not path.parts or ".." in path.parts or "." in path.parts:
        raise ExtensionSchemaError(f"unsafe archive member: {name!r}")
    if ":" in path.parts[0]:
        raise ExtensionSchemaError(f"unsafe archive member: {name!r}")
    return path.as_posix()


def _strip_single_bundle_root(
    files: dict[str, bytes], directories: set[str]
) -> tuple[dict[str, bytes], set[str]]:
    if "extension.yaml" in files:
        return files, directories
    roots = {PurePosixPath(path).parts[0] for path in (*files.keys(), *directories)}
    if len(roots) != 1:
        return files, directories
    root = next(iter(roots))
    prefix = root + "/"
    stripped_files = {
        path[len(prefix) :]: payload
        for path, payload in files.items()
        if path.startswith(prefix)
    }
    stripped_directories = {
        path[len(prefix) :]
        for path in directories
        if path.startswith(prefix) and path != root
    }
    return stripped_files, stripped_directories


def _check_bundle_roots(files: Mapping[str, bytes], directories: set[str]) -> None:
    roots = {
        PurePosixPath(path).parts[0] for path in (*files.keys(), *directories) if path
    }
    unknown = roots - ALLOWED_BUNDLE_ROOTS
    if unknown:
        raise ExtensionSchemaError(
            f"bundle contains unsupported top-level entries: {sorted(unknown)}"
        )


def _read_zip_bundle(path: Path) -> _BundleView:
    if path.stat().st_size > MAX_BUNDLE_BYTES:
        raise ExtensionSchemaError("bundle exceeds the 50 MB upload limit")
    files: dict[str, bytes] = {}
    directories: set[str] = set()
    folded: set[str] = set()
    total = 0
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if len(infos) > MAX_BUNDLE_FILES:
            raise ExtensionSchemaError("bundle contains too many files")
        for info in infos:
            normalized = _normalize_archive_member(info.filename)
            casefolded = normalized.casefold()
            if casefolded in folded:
                raise ExtensionSchemaError(
                    f"duplicate or case-colliding archive member: {normalized}"
                )
            folded.add(casefolded)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ExtensionSchemaError(
                    f"archive symlinks are not allowed: {normalized}"
                )
            if info.is_dir():
                directories.add(normalized)
                continue
            total += info.file_size
            if info.file_size > MAX_BUNDLE_BYTES or total > MAX_BUNDLE_BYTES:
                raise ExtensionSchemaError(
                    "uncompressed bundle exceeds the 50 MB limit"
                )
            files[normalized] = archive.read(info)
    files, directories = _strip_single_bundle_root(files, directories)
    _check_bundle_roots(files, directories)
    return _BundleView(path, files, frozenset(directories))


def _read_directory_bundle(path: Path) -> _BundleView:
    files: dict[str, bytes] = {}
    directories: set[str] = set()
    folded: set[str] = set()
    total = 0
    for entry in sorted(path.rglob("*")):
        if entry.is_symlink():
            raise ExtensionSchemaError(
                f"bundle symlinks are not allowed: {entry.relative_to(path)}"
            )
        relative = entry.relative_to(path).as_posix()
        normalized = _normalize_archive_member(relative)
        casefolded = normalized.casefold()
        if casefolded in folded:
            raise ExtensionSchemaError(
                f"duplicate or case-colliding bundle path: {normalized}"
            )
        folded.add(casefolded)
        if entry.is_dir():
            directories.add(normalized)
            continue
        if not entry.is_file():
            raise ExtensionSchemaError(f"unsupported bundle entry: {normalized}")
        total += entry.stat().st_size
        if total > MAX_BUNDLE_BYTES:
            raise ExtensionSchemaError("bundle exceeds the 50 MB upload limit")
        if len(files) >= MAX_BUNDLE_FILES:
            raise ExtensionSchemaError("bundle contains too many files")
        files[normalized] = entry.read_bytes()
    files, directories = _strip_single_bundle_root(files, directories)
    _check_bundle_roots(files, directories)
    return _BundleView(path, files, frozenset(directories))


def _read_bundle(path: str | Path) -> _BundleView:
    bundle_path = Path(path).expanduser().resolve()
    if not bundle_path.exists():
        raise ExtensionSchemaError(f"bundle does not exist: {bundle_path}")
    if bundle_path.is_dir():
        return _read_directory_bundle(bundle_path)
    if not zipfile.is_zipfile(bundle_path):
        raise ExtensionSchemaError("bundle must be a directory or ZIP archive")
    return _read_zip_bundle(bundle_path)


def _safe_yaml(payload: bytes, where: str) -> Any:
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ExtensionSchemaError(f"{where} must be UTF-8") from error
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ExtensionSchemaError(f"invalid YAML in {where}: {error}") from error


def _project_root(project_root: str | Path | None) -> Path:
    if project_root is None:
        from know_surgery.resources import resource_root

        return resource_root()
    return Path(project_root).expanduser().resolve()


def _safe_project_path(project_root: Path, relative: str) -> Path:
    safe = _safe_relative_path(relative, "repository path")
    candidate = (project_root / safe).resolve()
    try:
        candidate.relative_to(project_root.resolve())
    except ValueError as error:
        raise ExtensionSchemaError(
            f"path escapes the project root: {relative}"
        ) from error
    return candidate


def _load_yaml_ref(
    relative: str, *, project_root: Path, bundle: _BundleView | None
) -> Any:
    if bundle is not None and bundle.has_file(relative):
        return _safe_yaml(bundle.read(relative), relative)
    path = _safe_project_path(project_root, relative)
    if not path.is_file():
        raise ExtensionSchemaError(f"referenced file does not exist: {relative}")
    return _safe_yaml(path.read_bytes(), relative)


def _ref_exists(
    relative: str, *, project_root: Path, bundle: _BundleView | None
) -> bool:
    if bundle is not None and bundle.has_file(relative):
        return True
    return _safe_project_path(project_root, relative).is_file()


def _installed_manifest_paths(
    project_root: Path, registry: Mapping[str, Any]
) -> tuple[list[tuple[Path, ExtensionManifest]], list[str]]:
    manifests: list[tuple[Path, ExtensionManifest]] = []
    errors: list[str] = []
    for index, raw in enumerate(registry.get("installed", [])):
        try:
            relative = _safe_relative_path(raw, f"installed[{index}]")
            path = _safe_project_path(project_root, relative)
            if not path.is_file():
                raise ExtensionSchemaError(
                    f"installed manifest does not exist: {relative}"
                )
            manifest = ExtensionManifest.from_mapping(
                _safe_yaml(path.read_bytes(), relative)
            )
            manifests.append((path, manifest))
        except ExtensionSchemaError as error:
            errors.append(str(error))
    counts: dict[str, int] = {}
    for _, manifest in manifests:
        counts[manifest.id] = counts.get(manifest.id, 0) + 1
    duplicates = sorted(
        extension_id for extension_id, count in counts.items() if count > 1
    )
    if duplicates:
        errors.append(f"duplicate installed extension ids: {duplicates}")
    return manifests, errors
