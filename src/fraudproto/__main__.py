import argparse
import os
import sys
from pathlib import Path


def _ensure_openmp() -> None:
    if sys.platform != "darwin" or os.environ.get("FRAUDPROTO_OMP"):
        return
    if any(Path(p).exists() for p in ("/opt/homebrew/opt/libomp/lib/libomp.dylib", "/usr/local/opt/libomp/lib/libomp.dylib")):
        return
    import importlib.util
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        return
    lib = Path(spec.origin).parent / "lib"
    env = dict(os.environ, FRAUDPROTO_OMP="1")
    env["DYLD_LIBRARY_PATH"] = f"{lib}:{env.get('DYLD_LIBRARY_PATH', '')}".rstrip(":")
    os.execve(sys.executable, [sys.executable, "-m", "fraudproto", *sys.argv[1:]], env)


def main() -> None:
    parser = argparse.ArgumentParser(prog="fraudproto")
    parser.add_argument("command", choices=["run", "train", "evaluate", "synthetic"])
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--rows", type=int, default=20_000)
    args = parser.parse_args()

    if args.command == "synthetic":
        from .synthetic import write_dataset
        write_dataset(args.data, n=args.rows)
        return

    _ensure_openmp()
    from .config import Config
    from . import pipeline
    cfg = Config(raw_dir=args.data, out_dir=args.out)
    getattr(pipeline, args.command)(cfg)


if __name__ == "__main__":
    main()
