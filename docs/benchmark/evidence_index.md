# Benchmark evidence index

Working reference for reproducible experiment reporting.

## Final experimental dataset

- Run: results/benchmark/final/20261205_140448_9d68ee
- Trials: 120
- Successes: 110
- Wrong turns: 10
- Controllers: BBR, ER, NR
- Mazes: A, B
- Repetitions: 10
- Control interval: 32 ms
- Nominal time limit: 35.0 s
- Wheel-speed bound: 3.0 rad/s
- First seed: 2036
- Last seed: 2045
- Conditions: {'baseline': 0.0, 'sensor_noise': 0.02}

## Final comparison tables

- [FOUND] results/benchmark/final/20261205_140448_9d68ee/summary.json
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/all_trials.csv
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/comparison_by_maze.csv
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/comparison_by_controller.csv

## Final comparison figures

- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/completion_time.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/completion_time.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/computational_cost.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/computational_cost.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/contact_duration.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/contact_duration.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/path_length.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/path_length.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/robustness_comparison.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/robustness_comparison.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/success_rate.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/success_rate.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/successful_path_length.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/successful_path_length.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/successful_wheel_effort.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/successful_wheel_effort.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/trajectory_A_baseline.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/trajectory_A_baseline.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/trajectory_A_sensor_noise.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/trajectory_A_sensor_noise.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/trajectory_BBR_A_outcomes.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/trajectory_BBR_A_outcomes.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/trajectory_BBR_B_outcomes.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/trajectory_BBR_B_outcomes.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/trajectory_B_baseline.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/trajectory_B_baseline.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/trajectory_B_sensor_noise.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/trajectory_B_sensor_noise.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/wall_contacts.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/wall_contacts.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/wheel_effort.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/wheel_effort.png
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/wrong_turn_rate.pdf
- [FOUND] results/benchmark/final/20261205_140448_9d68ee/analysis/figures/wrong_turn_rate.png

## ER training evidence

- Seed: 2026
- Population: 40
- Generations: 60
- Candidate evaluations: 2400
- Navigation trials: 4800
- Wall-clock seconds: 9274.120623499999
- Simulated navigation seconds: 141580.5120000011
- Highest recorded generation fitness: 115.994747
- Generation index: 56
- Hidden units: 6
- Training timing note: Wall time includes logging and setup; simulator state is not checkpointed.

- [FOUND] results/er/seed2026_20261119_001534_30bfe9/training_cost.json
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/metadata.json
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/history.csv
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/candidates.jsonl
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/best_model.json
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/evaluation.json
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/report.md

## Final controller runtime measurements

| Controller | Maze | Condition | n | Mean update time (ms) | Sample SD (ms) |
|---|---|---|---:|---:|---:|
| BBR | A | baseline | 10 | 0.020999 | 0.006550 |
| BBR | A | sensor_noise | 10 | 0.017721 | 0.000606 |
| BBR | B | baseline | 10 | 0.017256 | 0.001107 |
| BBR | B | sensor_noise | 10 | 0.016885 | 0.002462 |
| ER | A | baseline | 10 | 0.013439 | 0.000581 |
| ER | A | sensor_noise | 10 | 0.012968 | 0.000562 |
| ER | B | baseline | 10 | 0.013285 | 0.000837 |
| ER | B | sensor_noise | 10 | 0.012474 | 0.000661 |
| NR | A | baseline | 10 | 0.841939 | 0.030072 |
| NR | A | sensor_noise | 10 | 0.852105 | 0.051187 |
| NR | B | baseline | 10 | 0.886987 | 0.105046 |
| NR | B | sensor_noise | 10 | 0.879811 | 0.033169 |

## Controller implementation evidence

- [FOUND] controllers/epuck_bbr/epuck_bbr.py
- [FOUND] controllers/epuck_bbr/subsumption.py
- [FOUND] libraries/er/network.py
- [FOUND] nr.py
- [FOUND] evaluation/controller_adapter.py
- [FOUND] controllers/epuck_benchmark/epuck_benchmark.py
- [FOUND] controllers/supervisor_benchmark/supervisor_benchmark.py
- [FOUND] worlds/tmaze_benchmark.wbt
- [FOUND] config/benchmark.json
- [FOUND] config/er.json
- [FOUND] config/nr.json
- [FOUND] tests/test_benchmark.py
- [FOUND] tools/validate_benchmark.py
- [FOUND] tools/analyse_benchmark.py
- [FOUND] tools/plot_benchmark.py

### BBR existing figures

- [FOUND] results/bbr/original/figures/bbr_subsumption_architecture_300dpi.png
- [FOUND] results/bbr/original/figures/bbr_trajectories_300dpi.png
- [FOUND] docs/figures/fig_bbr_subsumption.png

### ER existing figures

- [FOUND] results/er/seed2026_20261119_001534_30bfe9/figures/controller_trace_A.png
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/figures/controller_trace_A.svg
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/figures/controller_trace_B.png
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/figures/controller_trace_B.svg
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/figures/fitness_progression.png
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/figures/fitness_progression.svg
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/figures/maze_performance.png
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/figures/maze_performance.svg
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/figures/trajectories.png
- [FOUND] results/er/seed2026_20261119_001534_30bfe9/figures/trajectories.svg
- [FOUND] docs/figures/fig_er_fitness.png
- [FOUND] docs/figures/fig_er_network.png

### NR existing figures

- [FOUND] results/nr/figures/closed_vs_replay_A.png
- [FOUND] results/nr/figures/closed_vs_replay_B.png
- [FOUND] results/nr/figures/memory_zoom_B.png
- [FOUND] results/nr/figures/neural_trace_A.png
- [FOUND] results/nr/figures/neural_trace_B.png
- [FOUND] results/nr/figures/parameter_experiments.png
- [FOUND] results/nr/figures/trajectories.png
- [FOUND] docs/figures/fig_nr_architecture.png
- [FOUND] docs/figures/fig_nr_memory.png

## Verification evidence

- [FOUND] docs/benchmark/analysis_verification.txt
