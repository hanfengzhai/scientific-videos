from pathlib import Path
import argparse, sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for folder in (ROOT, SRC):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from studio.server import StudioServer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the 3-view Studio")
    parser.add_argument("manifest_path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--slurm", action="store_true")
    args = parser.parse_args()
    server = StudioServer(args.manifest_path, host=args.host, port=args.port, slurm=args.slurm)
    server.bind()
    server.announce()
    server.httpd.serve_forever()
