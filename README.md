# T-Maze Controller Benchmark

**Comparative robotics engineering: behaviour-based control, evolutionary recurrent networks and spiking neural control.**

A reproducible Webots simulation framework for investigating how intelligent robot controllers retain environmental cues, make autonomous decisions and respond to sensor noise. Three independent controllers navigate a shared memory-dependent e-puck T-maze, using the same simulation environment, sensor pipeline, actuator limits and experimental protocol.

| Platform | Language | Control methods | Evaluation |
| --- | --- | --- | --- |
| Webots R2023b, e-puck | Python, NumPy | Subsumption, genetic algorithms, recurrent neural networks, LIF spiking neurons | 120 trials, matched random seeds |

## The problem

A robot approaching a T-junction must select the correct arm based on a floor cue encountered earlier in the corridor. The marker is no longer directly visible when the robot makes its decision. A successful controller must navigate the corridor, account for obstacles and preserve or exploit information about the cue until the junction.

The project addresses three engineering questions:

1. Can a purely reactive architecture solve cue-dependent navigation without internal neural memory?
2. Can an evolved recurrent neural controller discover an effective navigation policy without a hand-coded turn rule?
3. Can a biologically inspired spiking controller maintain a persistent cue representation and remain robust to sensor perturbation?

The comparison separates controller design from simulation infrastructure, making the trade-offs in reliability, navigation efficiency, memory and computational cost measurable.

![Two T-maze configurations with reward locations and cue position](docs/figures/fig_maze_schematic.png)

| Maze | Cue | Correct action |
| --- | --- | --- |
| A | No visible black floor marker | Turn left |
| B | Black floor marker | Turn right |

The simulated e-puck receives three ground and eight proximity sensor readings. Ground-truth position and maze identity are used by the supervisor for scoring, not as direct controller inputs.

## Controller architectures

### 1. Behaviour-based robotics (BBR)

A five-layer reactive subsumption architecture combines goal stopping, obstacle avoidance, cue response, wall following and forward motion. Independent behaviours compete through prioritised inhibition and output suppression.

Instead of storing the cue in an internal variable, the robot uses **embodied memory**: the cue redirects it towards a wall, and subsequent wall-following behaviour retains that spatial choice. The side of the corridor becomes the physical representation of the earlier input.

![Behavioural layers and inhibition](docs/figures/fig_bbr_subsumption.png)

### 2. Evolutionary robotics (ER)

A leaky recurrent neural network maps the 11 sensor values to two differential-drive wheel commands using six hidden units and tanh activation. Its 128 parameters include input, recurrent and output weights, biases and per-unit leak rates.

A genetic algorithm evolves the controller in Webots using tournament selection, elitism, crossover and Gaussian mutation. Candidate fitness is evaluated using navigation performance in both maze configurations.

![Evolved neural network](docs/figures/fig_er_network.png)

| Training setting | Value |
| --- | ---: |
| Population | 40 |
| Generations | 60 |
| Candidate evaluations | 2,400 |
| Simulated navigation trials | 4,800 |
| Evolution seed | 2026 |
| Best recorded generation (zero-indexed) | 56 |
| Best training fitness | 116.0 |
| Recorded training wall-clock time | 2.58 h |

![Recorded evolutionary fitness progression](docs/figures/fig_er_fitness.png)

The trained model is included, along with its checksum, evolutionary history and evaluation logs. Retraining is not necessary to demonstrate or benchmark the archived policy.

### 3. Neurorobotics (NR)

Five leaky integrate-and-fire (LIF) neurons form a compact spiking neural controller: one self-exciting cue-memory neuron and four motor neurons representing antagonistic wheel commands.

Membrane potentials evolve using exponential decay, threshold-triggered spiking and a refractory interval. Wheel velocity is decoded from differences in filtered firing rates. Unlike the evolved network, the spiking controller uses hand-defined parameters.

![Spiking neural architecture](docs/figures/fig_nr_architecture.png)

The supporting experiments study firing threshold and membrane time constant, and compare closed-loop control with replay of recorded sensor inputs. The frozen recordings preserve the neural traces for further analysis.

## Software architecture

The benchmark follows a shared controller contract: reset internal state, receive the same normalised sensor vector, return two bounded wheel commands and expose available state and trace data.

```mermaid
flowchart TD
    A["Webots supervisor: reset pose, select maze and seed"] --> B["Shared e-puck runtime"]
    B --> C["Normalise sensors and apply seeded noise"]
    C --> D["Controller adapter"]
    D --> E["BBR: subsumption"]
    D --> F["ER: recurrent network"]
    D --> G["NR: spiking network"]
    E --> H["Bound and apply wheel commands"]
    F --> H
    G --> H
    H --> B
    B --> I["Record trajectories, sensor data and controller state"]
    I --> J["Validation and statistical analysis"]
    J --> K["Performance tables and figures"]
```

### Engineering principles

| Principle | Application |
| --- | --- |
| High cohesion | Behaviour rules, recurrent-network computation, genetic search, simulation orchestration and reporting have distinct responsibilities. |
| Loose coupling | The shared controller interface allows the benchmark to evaluate different policies without embedding controller-specific logic in the experiment loop. |
| Separation of concerns | A supervisor manages simulation resets and scoring, while the robot runtime handles sensors and actuators. Offline reporting operates on persisted data. |
| Encapsulation | Individual behaviours, neural-network state and model parameters are managed within their respective controller implementations. |
| Reusability | The common evaluator and robot runtime are reused across controller comparisons; the original policies are not retrained or tuned by the benchmark. |
| Configuration-driven experiments | JSON configurations define the experimental conditions, time limit, wheel-speed bound, seed schedule and model selection. |
| Testability and reproducibility | Automated tests exercise model checksum validation, evolutionary checkpoint/resume behaviour, the shared controller interface and arena consistency. Recorded telemetry supports independent metric recomputation. |

## Experimental methodology

A controlled factorial experiment evaluates the frozen controllers across the two maze layouts and two sensor conditions, with ten repetitions per combination.

| Parameter | Value |
| --- | --- |
| Experimental trials | 3 controllers x 2 mazes x 2 conditions x 10 repetitions = 120 |
| Baseline | No injected sensor noise |
| Perturbation | Zero-mean Gaussian noise, standard deviation 0.02 |
| Input normalisation | Ground readings / 1023; proximity readings / 4095; clipped to [0, 1] |
| Control interval | 32 ms |
| Nominal navigation timeout | 35 s (effective maximum 34.976 s) |
| Maximum wheel velocity | 3 rad/s |
| Matched trial seeds | 2036 to 2045 |
| Webots physics seed | 2026 |

Noise is applied to all 11 normalised inputs before clipping and controller evaluation. Each trial resets the robot pose, simulation physics state and controller state. Success means entering the correct reward region; autonomous stopping is not required.

Metrics include success and wrong-turn rates, successful completion time, trajectory length, wall-contact episodes and duration, commanded wheel-motion effort, and measured controller-update latency. The common experiment reports sample standard deviations. Pilot experiments are retained separately and excluded from the final dataset.

## Results

**110 of 120 trials succeeded. Both neural controllers achieved 40/40 successes across the baseline and sensor-noise conditions.** All ten failures were wrong turns by the reactive controller under noise.

| Controller | Baseline success | Noise success | Baseline mean time | Noise mean time |
| --- | ---: | ---: | ---: | ---: |
| BBR | 20/20 (100%) | 10/20 (50%) | 19.08 s | 19.69 s |
| ER | 20/20 (100%) | 20/20 (100%) | 20.44 s | 20.53 s |
| NR | 20/20 (100%) | 20/20 (100%) | 18.94 s | 19.03 s |

Completion times are means over successful trials only, so the noisy BBR mean excludes its ten wrong turns.

![Comparison of success rates across controllers and noise conditions](results/benchmark/final/20261205_140448_9d68ee/analysis/figures/robustness_comparison.png)

| Controller | Baseline wall-contact duration | Baseline path length | Mean baseline update latency |
| --- | ---: | ---: | ---: |
| BBR | 0.008 s | 0.797 m | 0.019 ms |
| ER | 11.749 s | 0.806 m | 0.013 ms |
| NR | 1.357 s | 0.831 m | 0.864 ms |

The ER policy retained successful navigation under the tested noise but spent substantially more time in contact with walls. NR achieved the lowest mean successful completion time in both conditions, at a higher per-update computational cost. BBR was efficient at baseline but its reactive wall-side selection was sensitive to perturbation. These are measured trade-offs, not a claim that any controller is universally superior.

![Recorded baseline and noisy trial trajectories for both mazes](docs/figures/fig_trajectories.png)

### Understanding memory and failure

Analysis of the raw recordings provides insight beyond aggregate success:

- **BBR:** measured wall-side choice oscillation increased from approximately 0.02 to 4.64 flips per second when noise was introduced, indicating sensitivity in the reactive decision mechanism.
- **ER:** replay with the marker removed produced a maximum measured difference in recurrent state lasting seven control steps (0.224 s at the specified 0.05 tolerance). The recorded side-proximity differences suggest that embodied navigation cues also contribute to the policy. Success alone does not demonstrate long-term neural memory.
- **NR:** the mean firing rate of the cue-memory neuron was 0 Hz in Maze A and 143.3 Hz in Maze B over the measured post-marker corridor interval, demonstrating persistent cue-dependent activity in the recorded trials.

![Spiking memory-cell rates and parameter sensitivity](docs/figures/fig_nr_memory.png)

The complete [per-controller results](results/benchmark/final/20261205_140448_9d68ee/analysis/comparison_by_controller.csv), [per-maze results](results/benchmark/final/20261205_140448_9d68ee/analysis/comparison_by_maze.csv), [memory analysis](results/benchmark/final/20261205_140448_9d68ee/analysis/memory_analysis.json) and compressed trial-level telemetry are included.

## Getting started

Install [Webots R2023b](https://cyberbotics.com/), Python 3 and the dependencies. The Webots Python command in Preferences must point to the Python interpreter used for this project.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Optional: plotting tools
python -m pip install -r requirements-dev.txt
```

On Windows, activate using `.\.venv\Scripts\Activate.ps1` in PowerShell. All commands below run from the repository root.

### Demonstrate the controllers

| Controller | Instructions |
| --- | --- |
| BBR | Open `worlds/e-puck_Robotics_TMaze_BBR.wbt`, run the simulation. A/B/R repeat Maze A, Maze B or both. |
| ER | Open `worlds/e-puck_Robotics_TMaze_ER.wbt`, run, click the 3D view, press R to demonstrate the trained model. |
| NR | Run `python tools/run_nr.py demo --gui --output results/nr/new_runs/demo_01`. |

The ER and NR launchers accept `--webots PATH` if Webots is not located automatically. The ER E key/evaluation command writes evaluation results into its selected model-run directory; copy that directory before reevaluating if you want to preserve the archived evidence.

### Reproduce the benchmark analysis without Webots

```bash
python -m unittest discover -s tests -v

RUN=results/benchmark/final/20261205_140448_9d68ee
python tools/validate_benchmark.py "$RUN"
python tools/analyse_benchmark.py "$RUN"
python tools/plot_benchmark.py "$RUN"
python tools/analyse_memory.py "$RUN"
python tools/reporting/make_experiment_figures.py . docs/figures
```

For Windows PowerShell, set `$RUN = "results/benchmark/final/20261205_140448_9d68ee"` and then run each command separately with `$RUN`.

### Run a fresh experiment

Open `worlds/tmaze_benchmark.wbt` in Webots R2023b, then start the simulation. A timestamped output directory is created under `results/benchmark/final/`. Set `run_mode` to `pilot` in `config/benchmark.json` for a quicker one-repeat-per-condition check.

### Retrain and investigate

```bash
python tools/run_er.py train
python tools/run_er.py resume
python tools/run_nr.py evaluate --output results/nr/new_runs/eval_01
python tools/run_nr.py study --output results/nr/new_runs/study_01
python tools/run_nr.py replay --output results/nr/new_runs/replay_01
```

The ER training and resume modes are alternatives depending on whether a run already exists. New training records are stored separately. The benchmark uses the model path specified in `config/benchmark.json`.

## Repository structure

```text
controllers/           Webots robot and supervisor entry points
  epuck_bbr/           Reactive behaviours and subsumption coordinator
  epuck_er/            Evolutionary robot controller
  supervisor_er/      Evolution and frozen-model evaluation
  epuck_nr/            Spiking robot controller
  epuck_benchmark/     Shared robot runtime
  supervisor_benchmark/ Shared experimental orchestration
libraries/er/          Network, genetic algorithm, fitness, model persistence
evaluation/            Common controller adapters
nr.py                  LIF controller and shared simulation/measurement runtime
config/                Model and experimental settings
worlds/                Webots simulation environments
tools/                 Launchers, validation, analysis and plotting
tests/                 Offline regression tests
results/               Frozen model, raw telemetry, metrics and pilots
docs/                  Experimental methodology, provenance and illustrations
```

## Verification and reproducibility

During portfolio preparation, all **24 offline software tests passed** both before and after file renaming, and **all 120 final trial recordings passed** automated validation. The validator recomputes trial coverage, elapsed time, path length, contact duration and episodes, wheel-motion effort, sensor-noise inputs and final reward-region classification. It also checks bounded velocities, shared start position and the recorded source/model provenance.

The original run's SHA-256 values are retained. The [source migration manifest](docs/benchmark/source_migration.json) records hashes of the verified original bundle and the renamed portfolio copy separately; it does not imply that the simulator was rerun using the renamed files. The existing measurements are the archived experiments, independently checked from recorded telemetry.

See [experimental methodology](docs/benchmark/README.md) and [dataset notes](results/benchmark/README.md) for additional detail.

## Limitations and next steps

- Evaluation is restricted to a fixed simulated arena and one non-zero Gaussian noise intensity. Ten repeats per combination limit generalisation.
- Wheel effort is commanded angular motion, not measured physical energy consumption.
- Controller-update latency is machine-dependent and excludes total simulation overhead.
- Contact classification and world geometry may differ from physical hardware; no physical e-puck performance is claimed.
- Further work could compare unseen maze layouts, different cue positions, sensor dropout, multiple noise intensities and more random seeds, then test on a physical robot.

## Asset provenance

The T-maze environment and e-puck device/channel conventions are adapted from supplied Webots simulation resources. The world files retain the original Laboratory of Intelligent Systems (LIS), EPFL attribution and external Cyberbotics PROTO references. Those assets retain their applicable terms. Verify redistribution permissions before publishing; no blanket licence is assigned to the team or third-party assets.

## Contributors

This project was developed collaboratively by five team members:

- **Gopikrishnan Gopysh**
- **Ross Bannerman**
- **Aryan Satghare**
- **Tehan Miskin**
- **Taha Faisal**

The team designed, implemented and evaluated the three controllers and the common comparison. Claude, Gemini and GitHub Copilot assisted with development, documentation and debugging, as recorded in the original development material.
