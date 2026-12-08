"""Install this local bundle and delegate startup to the production Web host."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / "Scripts" / "python.exe"


def environment_python() -> Path:
    """Return the bundle's interpreter after a successful dependency install.

    The stamp includes the source location because editable installs bind to
    that path. An interrupted install leaves the bundle eligible for retry.
    """
    if not PYTHON.is_file():
        print("正在创建 织卷 的独立 Python 环境…", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
    stamp = VENV / "novelagi-install.sha256"
    requirements = ROOT / "requirements-windows.txt"
    install_digest = sha256(
        (ROOT / "pyproject.toml").read_bytes() + requirements.read_bytes() + os.fsencode(ROOT),
    ).hexdigest()
    if not stamp.is_file() or stamp.read_text(encoding="ascii").strip() != install_digest:
        print("正在安装网页和本地向量依赖，首次需要联网…", flush=True)
        subprocess.run(
            [str(PYTHON), "-m", "pip", "install", "-r", str(requirements)],
            cwd=ROOT, check=True,
        )
        stamp.write_text(install_digest + "\n", encoding="ascii")
    return PYTHON


def prepare_embedding() -> None:
    """Ensure the model can be located offline, downloading the default if missing."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from graphMemory import config

    model = config.EMBEDDING_MODEL
    if config.EMBEDDING_PROVIDER != "local" or Path(model).is_dir():
        return
    try:
        snapshot = Path(snapshot_download(model, local_files_only=True))
    except LocalEntryNotFoundError:
        snapshot = None
    if model != "BAAI/bge-m3":
        if snapshot is None:
            raise ValueError("找不到所配置的 embedding 模型，请先放入本机缓存或指定本地模型目录。")
        return
    if snapshot and ((snapshot / "model.safetensors").is_file() or (snapshot / "pytorch_model.bin").is_file()):
        return
    print("正在下载默认向量模型 BAAI/bge-m3，首次需要联网和约数 GB 磁盘空间…", flush=True)
    snapshot_download(model, allow_patterns=[
        "*.json", "sentencepiece.bpe.model", "pytorch_model.bin",
    ])


def init_workspace(path: Path) -> None:
    """Initialize an empty directory, or validate an already initialized workspace.

    Raises:
        ValueError: If a nonempty directory lacks any required workspace file.
    """
    from workspace.workspace_manager import WorkspaceManager

    path.mkdir(parents=True, exist_ok=True)
    manager = WorkspaceManager(path)
    if any(path.iterdir()):
        missing = manager.validate_workspace()
        if missing:
            raise ValueError(f"目录已有文件但不是完整的 织卷 工作区：{path}")
        return
    manager.init_workspace(path.name)


def first_workspace(local: Path) -> tuple[Path, str]:
    """Return a durable pairing of a starter workspace and a unique novel ID."""
    local.mkdir(parents=True, exist_ok=True)
    marker = local / "starter-novel-id.txt"
    if not marker.exists():
        try:
            with marker.open("x", encoding="ascii") as handle:
                handle.write(f"novel-{uuid4().hex}\n")
        except FileExistsError:
            pass
    workspace = local / "我的小说"
    init_workspace(workspace)
    return workspace, marker.read_text(encoding="ascii").strip()


def launch(arguments: list[str]) -> int:
    """Apply bundle defaults and start the same Web entry point as the source tree."""
    from web_host.cli import main

    if "--help" in arguments or "-h" in arguments:
        return main(arguments)
    if shutil.which("git") is None:
        raise ValueError("请先安装 Git for Windows，并让 Git 可从命令行调用。")
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--init-workspace", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--settings-file", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--novel")
    args, options = parser.parse_known_args(arguments)
    if args.init_workspace is not None:
        init_workspace(args.init_workspace.resolve())
        print(f"工作区已就绪：{args.init_workspace.resolve()}", flush=True)
        return 0
    prepare_embedding()
    if args.prepare_only:
        return 0

    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "NovelAGI" / "MVP"
    settings = args.settings_file or local / "web-settings.json"
    if args.settings_file is None and not settings.exists() and args.workspace is None and args.novel is None:
        args.workspace, args.novel = first_workspace(local)
    options.extend(("--settings-file", str(settings)))
    if args.workspace is not None:
        options.extend(("--workspace", str(args.workspace)))
    if args.novel is not None:
        options.extend(("--novel", args.novel))
    return main(options)


def main(arguments: list[str]) -> int:
    """Bootstrap once, then let the bundle environment run the Web host."""
    if Path(sys.executable).absolute() != PYTHON.absolute():
        interpreter = environment_python()
        return subprocess.run(
            [str(interpreter), "-X", "utf8", __file__, *arguments], cwd=ROOT,
        ).returncode
    return launch(arguments)


def entrypoint(arguments: list[str] | None = None) -> int:
    """Run the launcher and turn expected setup failures into an actionable exit.

    Args:
        arguments: CLI arguments; None reads the current process arguments.

    Returns:
        The production host's exit status, or 1 after a setup failure.
    """
    try:
        return main(sys.argv[1:] if arguments is None else arguments)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"启动未完成。请检查上方信息后重新运行。\n{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(entrypoint())
