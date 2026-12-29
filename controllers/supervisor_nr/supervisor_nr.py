"""NR: Webots supervisor for the spiking controller.

World: worlds/tmaze_nr.wbt. Normally started through tools/run_nr.py, which sets:
  NR_MODE    demo     one baseline trial per maze
             evaluate baseline and sensor-noise trials, evaluation_repeats each
             study    evaluate, plus two changed parameter sets (threshold 1.25, tau_m 10 ms)
             replay   recorded inputs fed back offline (nr.run_replay); no trials are run
  NR_OUTPUT  output folder (default results/nr/new_runs/demo)
Trial seeds: config/nr.json seed + repeat (2026, 2027, ...).
Each trial is saved as <variant>_<condition>_<maze>_<repeat>.json.gz plus summary.json.
"""
from pathlib import Path
import sys
import os
import json
import traceback
import gzip
import hashlib
from datetime import datetime, timezone

# Project root (this file is in controllers/supervisor_nr/); nr.py is there.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from controller import Supervisor
from nr import WebotsEvaluator
from nr import summarize

# Settings (seed, LIF parameters, repeats, noise level) from config/nr.json;
# mode and output folder from the environment set by tools/run_nr.py.
supervisor = Supervisor()
cfg = json.loads((ROOT / 'config/nr.json').read_text())
mode = os.environ.get('NR_MODE', 'demo')
output = Path(os.environ.get('NR_OUTPUT', str(ROOT / 'results/nr/new_runs/demo')))
output.mkdir(parents=True, exist_ok=True)

try:
    # NR replay study: replay needs no simulation, only the recorded trials.
    if mode == 'replay':
        from nr import run_replay
        run_replay(Path(os.environ['NR_SOURCE']), output, cfg)
        supervisor.simulationQuit(0)
        sys.exit(0)
    # The same trial runner as Benchmark (nr.WebotsEvaluator).
    evaluator = WebotsEvaluator(supervisor, cfg)
    # Parameter sets to test: the hand-set baseline, plus two changed copies
    # in the NR parameter study study (higher firing threshold; shorter membrane tau).
    variants = [('baseline', cfg['parameters'])]
    if mode == 'study':
        variants += [('threshold_1.25', {**cfg['parameters'], 'threshold': 1.25}),
                     ('tau_0.01', {**cfg['parameters'], 'tau_m': .010})]
    repeats = cfg['evaluation_repeats'] if mode in ('evaluate', 'study') else 1
    trials = []
    # Every parameter set x condition x maze x repeat; demo runs baseline only.
    for variant, parameters in variants:
        for condition, noise in [('baseline', 0.), ('noise', cfg['robustness_noise_std'])]:
            if mode not in ('evaluate', 'study') and noise:
                continue
            for maze in ('A', 'B'):
                for repeat in range(repeats):
                    trial = evaluator.run_trial(parameters, maze, cfg['seed'] + repeat,
                                                condition=condition, noise_std=noise, trace=True)
                    trial['variant'] = variant
                    trial['parameters'] = parameters
                    # Full trial (trajectory + neural telemetry), compressed.
                    name = f'{variant}_{condition}_{maze}_{repeat:02}.json.gz'
                    with gzip.open(output / name, 'wt', encoding='utf-8') as stream:
                        json.dump(trial, stream, separators=(',', ':'), allow_nan=False)
                    trials.append({k: v for k, v in trial.items() if k not in ('telemetry', 'trajectory')})
                    print(variant, condition, maze, repeat, trial['reason'], trial['elapsed_s'], flush=True)
    # summary.json: per-variant statistics, every trial without telemetry, and
    # the SHA-256 of nr.py so the results can be matched to the code.
    summary = {name: summarize([t for t in trials if t['variant'] == name]) for name, _ in variants}
    (output / 'summary.json').write_text(json.dumps({'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_sha256': hashlib.sha256((ROOT / 'nr.py').read_bytes()).hexdigest(),
        'config': cfg, 'summary': summary, 'trials': trials}, indent=2, allow_nan=False))
    # With --gui the window stays open (paused); otherwise Webots quits with
    # exit status 0 (or 1 on error) for the launcher.
    if os.environ.get('NR_GUI') == '1':
        supervisor.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
    else:
        supervisor.simulationQuit(0)
except Exception:
    traceback.print_exc()
    supervisor.simulationQuit(1)
