"""
One command to set everything up and start the web interface.

    python setup_and_run.py                 # create .venv, install libraries, start the server
    python setup_and_run.py --install-only  # set up the environment but do not start the server
    python setup_and_run.py --reinstall     # force a fresh install of all libraries

Then open  http://127.0.0.1:5000  in your browser.
Only Python 3.9+ is required. FFmpeg does NOT need to be installed separately.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import venv
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
MARKER = VENV / ".installed"


def venv_python():
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(cmd, **kw):
    print("  $", " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], **kw)


def req_hash(files):
    h = hashlib.sha256()
    for f in files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--install-only", action="store_true")
    ap.add_argument("--reinstall", action="store_true")
    ap.add_argument("--port", default="5000")
    args = ap.parse_args()

    if sys.version_info < (3, 9):
        sys.exit("Python 3.9 or newer is required.")

    # 1. virtual environment
    if not venv_python().exists():
        print(f"Creating virtual environment in {VENV} ...")
        try:
            venv.create(VENV, with_pip=True)
        except Exception as e:
            sys.exit(f"Could not create the environment: {e}\n"
                     "On Ubuntu/Debian try:  sudo apt install python3-venv")

    py = venv_python()

    # 2. libraries (skipped if requirements have not changed)
    files = [HERE / "requirements.txt"]
    digest = req_hash(files)
    if args.reinstall or not MARKER.exists() or MARKER.read_text().strip() != digest:
        print("Installing libraries (the first time this takes several minutes) ...")
        run([py, "-m", "pip", "install", "--upgrade", "pip"], check=True)
        for f in files:
            if run([py, "-m", "pip", "install", "-r", f]).returncode != 0:
                sys.exit(f"Installing {f.name} failed. Read the error above and try again.")
        MARKER.write_text(digest)
        print("All libraries installed.")
    else:
        print("Libraries already installed.")

    if args.install_only:
        print("Done. Start the interface with:  python setup_and_run.py")
        return

    # 3. start the server
    env = dict(os.environ, PORT=str(args.port))
    print(f"\nStarting the interface at http://127.0.0.1:{args.port}  (press Ctrl+C to stop)\n")
    try:
        subprocess.call([str(py), str(HERE / "server.py")], cwd=HERE, env=env)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
