"""Build a Windows source bundle with compiled Web assets from selected paths."""

from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]
RUNTIME = {
    "agent", "control_plane", "durable_control", "evaluation", "graphMemory",
    "main_agent", "orchestration", "workspace", "web_host",
}
WEB_BUILD_FILES = {
    "web/index.html", "web/package.json", "web/package-lock.json",
    "web/tsconfig.json", "web/vite.config.ts",
}
SKIP_DIRS = {
    "backups", "fixtures", "logs", "node_modules", "output", "reports", "tests",
}
BUNDLE_FILES = (
    "README.md", "Start-Zhijuan.cmd", "start_zhijuan.py", "requirements-windows.txt",
    "Start-NovelAGI.cmd", "start_novelagi.py",
)


def source_paths() -> list[Path]:
    """Select explicitly allowed working-tree source paths, including new modules."""
    listing = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--",
         *sorted(RUNTIME), "web", "pyproject.toml", "LICENSE", "NOTICE"],
        cwd=REPO,
    )
    paths = {Path(name) for name in listing.decode("utf-8").split("\0") if name}
    return sorted(path for path in paths if include_source(path) and (REPO / path).is_file())


def include_source(path: Path) -> bool:
    """Allow source modules, frontend build inputs and declared root metadata."""
    if any(part.startswith(".") or part in SKIP_DIRS for part in path.parts):
        return False
    if path.parts[0] in RUNTIME:
        return (
            path.suffix == ".py"
            and not path.name.startswith(("test_", "conftest."))
        )
    if path.parts[:2] == ("web", "src"):
        return path.suffix in {".ts", ".tsx", ".css", ".svg", ".png", ".woff2"}
    return path.as_posix() in WEB_BUILD_FILES | {"pyproject.toml", "LICENSE", "NOTICE"}


def copy_source(target: Path, paths: list[Path]) -> None:
    """Stage a regular-file copy and reject links outside the source tree."""
    for path in paths:
        source = REPO / path
        if source.resolve() != source:
            raise ValueError(f"Release source must be a regular path: {path}")
        destination = target / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    for name in BUNDLE_FILES:
        shutil.copyfile(TOOLS / name, target / name)


def build_frontend(target: Path) -> None:
    """Compile the staged sources, independently of any repo-local web/dist."""
    npm = shutil.which("npm.cmd")
    if npm is None:
        raise RuntimeError("The bundle builder requires Node.js and npm in PATH.")
    web = target / "web"
    subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=web, check=True)
    subprocess.run([npm, "run", "build"], cwd=web, check=True)
    if not (web / "dist" / "index.html").is_file():
        raise RuntimeError("The frontend build did not create web/dist/index.html.")

    write_frontend_notices(web, npm)


def write_frontend_notices(web: Path, npm: str) -> None:
    """Keep package notices with the compiled browser assets."""
    listing = subprocess.check_output(
        [npm, "ls", "--omit=dev", "--all", "--parseable"], cwd=web, text=True,
    )
    packages = sorted({Path(line) for line in listing.splitlines()} - {web.resolve()})
    notices = ["Third-party notices for the Zhijuan web bundle"]
    for package in packages:
        metadata = json.loads((package / "package.json").read_text(encoding="utf-8"))
        license_files = sorted(
            path for path in package.iterdir()
            if path.is_file() and path.name.lower().startswith(("license", "licence", "copying", "notice"))
        )
        if not license_files:
            raise ValueError(f"Missing license text for {metadata['name']}")
        notices.append(f"{metadata['name']} {metadata['version']}")
        notices.extend(path.read_text(encoding="utf-8").strip() for path in license_files)
    (web / "dist" / "THIRD-PARTY-NOTICES.txt").write_text(
        "\n\n".join(notices) + "\n", encoding="utf-8",
    )


def manifest(target: Path, paths: list[Path]) -> dict:
    """Identify the Git base and hash every payload file from the staged copy."""
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    return {
        "format": 1,
        "base_commit": base,
        "source": "selected working-tree source files",
        "sha256": {path.as_posix(): sha256((target / path).read_bytes()).hexdigest() for path in paths},
    }


def build(output: Path) -> Path:
    """Write a uniquely named ZIP outside the isolated staging tree."""
    output.mkdir(parents=True, exist_ok=True)
    name = f"Zhijuan-MVP-Windows-{datetime.now():%Y%m%d-%H%M%S}"
    archive = output / f"{name}.zip"
    with TemporaryDirectory(prefix="novelagi-windows-build-") as work:
        target = Path(work) / name
        selected = source_paths()
        copy_source(target, selected)
        build_frontend(target)
        compiled = [item.relative_to(target) for item in (target / "web" / "dist").rglob("*") if item.is_file()]
        paths = sorted([*selected, *map(Path, BUNDLE_FILES), *compiled])
        manifest_path = Path("BUILD-MANIFEST.json")
        (target / manifest_path).write_text(
            json.dumps(manifest(target, paths), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        with ZipFile(archive, "x", compression=ZIP_DEFLATED) as bundle:
            for path in [*paths, manifest_path]:
                bundle.write(target / path, (Path(name) / path).as_posix())
    return archive


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO / "artifacts" / "mvp")
    print(build(parser.parse_args().output_dir))
