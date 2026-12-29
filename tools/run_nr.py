"""Launch the NR experiments in Webots R2023b.

Usage (from the project root):
    python3 tools/run_nr.py demo     [--gui] [--webots PATH] [--output DIR]
    python3 tools/run_nr.py evaluate [--webots PATH] [--output DIR]
    python3 tools/run_nr.py study    [--webots PATH] [--output DIR]
    python3 tools/run_nr.py replay   [--source DIR] [--output DIR]

The project is copied to a temporary folder and worlds/tmaze_nr.wbt is run there
with controllers/supervisor_nr (modes are explained in that file). Results go to
results/nr/new_runs/<mode>/ unless --output is given; an existing run is never
overwritten. Webots is found from --webots, the WEBOTS_EXE variable, the PATH,
or the standard install locations on Windows, macOS and Linux.
"""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description='Run the NR controller in Webots R2023b.')
parser.add_argument('mode', choices=['demo', 'evaluate', 'study', 'replay'])
parser.add_argument('--webots', default=os.environ.get('WEBOTS_EXE'), help='Path to the Webots executable')
parser.add_argument('--output', default=None, help='New folder for the results')
parser.add_argument('--gui', action='store_true', help='Show the simulation in real time')
parser.add_argument('--source', default=None, help='replay only: folder of recorded trials')
args = parser.parse_args()

# Find Webots: explicit path, then PATH, then the usual install locations.
STANDARD_LOCATIONS = [
    r'C:\Program Files\Webots\msys64\mingw64\bin\webots.exe',
    r'C:\Program Files\Webots\webots.exe',
    '/Applications/Webots.app/Contents/MacOS/webots',
    '/usr/local/webots/webots',
]
exe = (shutil.which(args.webots) or args.webots) if args.webots else (
    shutil.which('webots') or next((p for p in STANDARD_LOCATIONS if Path(p).is_file()), None))
if not exe or not Path(exe).is_file():
    raise SystemExit('Webots was not found; pass --webots PATH or set WEBOTS_EXE.')
version = subprocess.run([exe, '--version'], capture_output=True, text=True, check=True)
if 'R2023b' not in version.stdout + version.stderr:
    raise SystemExit('This project requires Webots R2023b.')
output = Path(args.output).resolve() if args.output else ROOT / 'results' / 'nr' / 'new_runs' / args.mode
if (output / 'summary.json').exists():
    raise SystemExit('Results already exist; choose a new --output directory.')
# Run from a temporary copy so that Webots and runtime.ini changes never touch the project.
with tempfile.TemporaryDirectory(prefix='tmaze-nr-') as temp:
    project = Path(temp)
    for directory in ['controllers', 'worlds', 'config']:
        shutil.copytree(ROOT / directory, project / directory, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT / 'nr.py', project / 'nr.py')
    # replay: recorded closed-loop trials to feed back (default: the NR study in results/nr/).
    source = Path(args.source).resolve() if args.source else ROOT / 'results' / 'nr' / 'frozen_study'
    # Make Webots use the same Python interpreter that runs this script.
    for controller in ['epuck_nr', 'supervisor_nr']:
        (project / 'controllers' / controller / 'runtime.ini').write_text('[python]\nCOMMAND = "' + sys.executable + '"\n')
    env = dict(os.environ, NR_MODE=args.mode, NR_OUTPUT=str(output), NR_GUI=str(int(args.gui)),
               NR_SOURCE=str(source))
    command = [exe, '--batch', '--mode=realtime' if args.gui else '--mode=fast', '--stdout', '--stderr']
    if not args.gui:
        command += ['--no-rendering', '--minimize']
    command += [str(project / 'worlds/tmaze_nr.wbt')]
    result = subprocess.run(command, env=env)
    if result.returncode or not (output / 'summary.json').exists():
        raise SystemExit('Simulation did not complete; see Webots errors above.')
