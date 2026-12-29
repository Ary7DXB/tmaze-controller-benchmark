# Benchmark - Common Controller Evaluation

The evaluation package connects the three final controllers to a shared Webots runtime.

## Implementation

controller_adapter.py provides a common interface for the BBR, ER and NR controllers.

The BBR adapter converts the ordered sensor vector into the sensor dictionary expected by the original subsumption coordinator. Its motor outputs are clipped to the original normalised range.

The ER adapter uses the original recurrent neural network and saved evolved parameters.

The NR controller uses the original SpikingController implementation and its frozen configuration.

## Shared runtime

controllers/epuck_benchmark/epuck_benchmark.py selects and initialises the requested controller for each trial.

The runtime inherited from nr.py handles sensor readings, noise application, controller updates, wheel commands and telemetry.

controllers/supervisor_benchmark/supervisor_benchmark.py manages the experimental conditions, repetitions, random seeds and result storage.

The supervisor also uses the existing WebotsEvaluator from nr.py for resetting the robot and measuring navigation performance.

## Evaluation settings

All controllers use the same normalised sensor inputs, starting pose, control interval, wheel-speed bounds and trial time limit.

The common evaluator does not train or tune any controller.

The final experiment and analysis are documented in docs/benchmark/README.md.
