"""Launch real Webots experiments; no off-simulator navigation fallback.

Usage (from the project root):
    python3 tools/run_er.py MODE [--gui] [--webots PATH] [--config FILE] [--run-dir DIR]
MODE: train (new GA run), resume (continue the latest run), evaluate (re-test
the trained model), demo (one trial per maze), smoke (quick start-up check).
Opens worlds/e-puck_Robotics_TMaze_ER.wbt in Webots R2023b (batch, fast mode);
the ER supervisor reads the mode from the ER_MODE environment variable.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "resume", "evaluate", "demo", "smoke"))
    parser.add_argument("--webots", help="Path to the Webots R2023b executable")
    parser.add_argument("--config", help="Configuration path, relative to the project root or absolute")
    parser.add_argument("--run-dir", help="Existing run to resume/evaluate; defaults to latest run")
    parser.add_argument("--gui", action="store_true", help="Enable rendering")
    args = parser.parse_args()
    executable = args.webots or shutil.which("webots") or shutil.which("webots.exe")
    if not executable:
        candidates = [Path(os.environ.get("WEBOTS_HOME", "C:/Program Files/Webots")) / "msys64/mingw64/bin/webots.exe",
                      Path("C:/Program Files/Webots/webots.exe"), Path("/Applications/Webots.app/Contents/MacOS/webots"),
                      Path("/usr/local/webots/webots")]
        executable = next((str(p) for p in candidates if p.is_file()), None)
    if not executable or not Path(executable).is_file():
        parser.error("Webots was not found. Install R2023b, then provide --webots PATH or put webots on PATH.")
    version = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=30)
    if "R2023b" not in version.stdout + version.stderr:
        parser.error("This project requires Webots R2023b; check the supplied executable.")
    env = os.environ.copy()
    env["ER_MODE"] = args.mode
    env["PYTHONUNBUFFERED"] = "1"
    for name, value in (("ER_CONFIG", args.config), ("ER_RUN_DIR", args.run_dir)):
        if value:
            env[name] = value
        else:
            env.pop(name, None)
    command = [executable, "--batch", "--mode=fast", "--stdout", "--stderr"]
    if not args.gui:
        command.append("--no-rendering")
    command.append(str(ROOT / "worlds/e-puck_Robotics_TMaze_ER.wbt"))
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
