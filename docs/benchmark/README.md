# Benchmark - Fair Evaluation and Comparison

## 1. Overview

Benchmark provides a common experimental environment for evaluating the final Behaviour-Based Robotics (BBR), Evolutionary Robotics (ER) and Neurorobotics (NR) controllers.

The original controller algorithms and trained parameters are retained. The shared implementation handles experimental conditions, robot resets, navigation measurements and result storage.

## 2. Development environment

- Webots R2023b
- Python 3
- NumPy

Matplotlib is used only for optional offline figure generation. It is not required by the Webots controllers.

## 3. Implementation files

| File | Responsibility |
|---|---|
| config/benchmark.json | Common experimental settings |
| evaluation/controller_adapter.py | Controller selection and adaptation |
| controllers/epuck_benchmark/epuck_benchmark.py | Robot runtime |
| controllers/supervisor_benchmark/supervisor_benchmark.py | Experiment management |
| nr.py | Shared runtime and navigation measurements |
| worlds/tmaze_benchmark.wbt | Common simulation environment |
| tools/validate_benchmark.py | Measurement verification |
| tools/analyse_benchmark.py | Statistical analysis |
| tools/plot_benchmark.py | Offline figure generation |
| tools/prepare_benchmark_evidence.py | Evidence index generation |
| tests/test_benchmark.py | Controller compatibility tests |

## 4. Common evaluation procedure

The supervisor loads the frozen controller configurations and checks that the shared control interval, trial limit and wheel-speed bound agree with the ER and NR configurations.

For each trial:

1. Select the original controller.
2. Stop and reset the robot.
3. Restore its initial pose and physics state.
4. Set the required maze configuration.
5. Initialise the controller state and seeded random number generator.
6. Start navigation at the scheduled simulation time.
7. Read and normalise the ground and proximity sensors.
8. Apply the selected sensor-noise condition.
9. Update the controller and send bounded wheel commands.
10. Record trajectory and controller telemetry.
11. Stop the trial when a terminal outcome or time limit is reached.
12. Save the complete recording and trial summary.

All robot motion takes place inside Webots. Robot position is obtained by the supervisor for evaluation only; it is not supplied as a controller input.

## 5. Experimental configuration

| Setting | Value |
|---|---|
| Controllers | BBR, ER, NR |
| Maze configurations | A and B |
| Conditions | Baseline and sensor noise |
| Repetitions | 10 per controller, maze and condition |
| Total trials | 120 |
| Random seeds | 2036-2045 |
| Control interval | 32 ms |
| Nominal time limit | 35 seconds |
| Maximum wheel speed | 3 rad/s |
| Ground sensors | 3 |
| Proximity sensors | 8 |
| Baseline noise standard deviation | 0 |
| Perturbed noise standard deviation | 0.02 |

The nominal time limit is converted to a whole number of simulation steps. At 32 ms per step, the effective maximum duration is 34.976 seconds.

Maze A has no visible black floor marker and requires a left turn. Maze B contains the marker and requires a right turn.

The experimental perturbation does not change the maze walls or the prescribed marker location within Maze B.

## 6. Sensor handling and robustness implementation

Ground readings are divided by 1023 and proximity readings by 4095. Values are clipped to the interval from zero to one.

The sensor vector is ordered as gs0, gs1, gs2, followed by ps0 to ps7.

During noisy trials, zero-mean Gaussian noise with a standard deviation of 0.02 is added to every normalised sensor input. The resulting values are clipped to the same valid interval.

A seeded random number generator produces reproducible noise sequences. The same seed schedule is used for every controller and maze combination.

The raw and perturbed readings are retained in the recorded telemetry.

## 7. Evaluation metrics

### Success and failure

The shared outcome() function in nr.py determines the terminal outcome.

A trial succeeds when the robot enters the configured correct reward region. Entering the opposing arm beyond the specified threshold is classified as a wrong turn.

Timeouts, invalid poses and out-of-bounds positions are also recognised as failure conditions.

Success does not require the controller to stop autonomously.

Success and wrong-turn rates use the total number of trials as the denominator.

### Completion time

Elapsed simulation time is calculated from the trial start and end timestamps.

Successful completion-time statistics exclude failed trials. Overall trial-duration statistics are retained separately.

### Wall contacts

The evaluator checks the robot's contact points for contacts above 0.005 metres in height.

A transition from no detected contact to detected contact counts as a new contact episode. Consecutive contact samples belong to the same episode.

Contact duration is calculated using the number of contact samples and the simulation interval.

This is a height-based wall-contact proxy, not a measurement of collision force or severity.

### Path length

Path length is calculated by summing the planar Euclidean distances between consecutive recorded robot positions.

The result is expressed in metres.

### Wheel-motion effort

Wheel-motion effort is calculated by integrating the sum of the absolute commanded wheel angular velocities over the trial.

The result is expressed in radians. It is not a direct measurement of energy consumption.

### Runtime computational cost

The runtime measures elapsed wall-clock time around the controller update and wheel-command scaling operation.

The average update time is recorded in milliseconds for each trial. This is distinct from navigation completion time and does not represent the total cost of running Webots.

## 8. Statistical analysis

The common comparison uses mean and sample standard deviation.

The analysis includes all trials in success-rate, wrong-turn-rate and general performance statistics.

Completion time is calculated separately for successful trials. Additional successful-trial distance and effort statistics are available.

Representative trajectory comparisons use repeat zero. Additional BBR outcome plots use the first successful and first wrong-turn noisy trial in each maze.

## 9. ER training cost

The final ER controller is loaded from:

results/er/seed2026_20261119_001534_30bfe9/best_model.json

Its original training records contain:

- Population size: 40
- Completed generations: 60
- Candidate evaluations: 2400
- Navigation trials: 4800
- Evolution seed: 2026
- Recorded training wall-clock time: 9274.1206235 seconds
- Recorded simulated navigation time: 141580.512 seconds

The source of these measurements is training_cost.json, metadata.json and history.csv in the same ER run directory.

No further evolution is performed during Benchmark.

## 10. Running a new evaluation

Open worlds/tmaze_benchmark.wbt in Webots R2023b and start the simulation.

The configuration selects final mode with ten repetitions for every controller, maze and condition combination.

A new timestamped output directory is created automatically under results/benchmark/final/.

The existing final experiment does not need to be repeated to analyse its results.

## 11. Reproducing the existing analysis

Run all commands from the main project directory.

Software tests:

    python3 -m unittest discover -s tests -v

Experimental validation:

    python3 tools/validate_benchmark.py results/benchmark/final/20261205_140448_9d68ee

Statistical tables:

    python3 tools/analyse_benchmark.py results/benchmark/final/20261205_140448_9d68ee

Optional offline figures:

    python3 tools/plot_benchmark.py results/benchmark/final/20261205_140448_9d68ee

Evidence index:

    python3 tools/prepare_benchmark_evidence.py results/benchmark/final/20261205_140448_9d68ee

These commands refer to the recorded final dataset. A new experiment will have its own output directory.

## 12. Verification

- 24 software tests passed.
- 120 final experimental recordings passed automated validation.
- Original experimental source and model hashes passed verification before portfolio migration. The migration manifest tracks renamed source separately.
- All three statistical tables were checked against the original trial records.
- All 17 figures were generated in PNG and PDF formats.

## 13. Measurement limitations

- Only one non-zero sensor-noise intensity was evaluated.
- Ten repetitions per group limit the strength of generalisations.
- Starting orientation is restored by the evaluator but is not independently recorded for each trial.
- Physical wall-contact accuracy has not been independently verified through visual inspection.
- Wheel effort measures commanded angular motion rather than energy.
- Runtime measurements depend on the computer and execution environment.
- Individual controller-update timings are not retained in the final compressed telemetry.
- Failed trials can end earlier than successful trials.

## 14. Code attribution

The original group implementations of BBR, ER and NR were reused without further tuning.

The Benchmark evaluation also reuses the original NR runtime and supervisor measurement infrastructure.

The team developed and verified the controller implementations.
