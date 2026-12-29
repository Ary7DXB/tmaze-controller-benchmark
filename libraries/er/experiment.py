"""Population search, generation checkpoints and frozen-model evaluation.

train()     the genetic algorithm (settings in config/er.json): 40 candidates x
            60 generations, each candidate tested once in Maze A and once in
            Maze B. After every generation it saves checkpoint.json (to resume),
            history.csv (fitness per generation), candidates.jsonl (every
            candidate and trial) and best_model.json (best genome so far).
evaluate()  loads the frozen best_model.json and runs 10 repeats x 2 mazes in
            the baseline and the sensor-noise condition; saves evaluation.json,
            then report.md and evaluation.csv (reporting.py).
Everything is written to the run folder results/er/seed<seed>_<date>_<id>/.
"""
import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from .evolution import initialize, reproduce, aggregate_fitness
from .metrics import summarize
from .storage import save_json, save_model, load_model, digest


def train(evaluator, cfg, run_dir, resume=False):
    """Run the GA in Webots and save checkpoint.json, history.csv and best_model.json.

    Every candidate is tested in Maze A and Maze B; its fitness is
    aggregate_fitness() of those trials. With resume=True training continues
    from the last completed generation, with the same random state.
    """
    run_dir = Path(run_dir)
    checkpoint_path = run_dir / "checkpoint.json"
    # One random generator for the whole GA, seeded from config/er.json (2026).
    rng = np.random.default_rng(cfg["seed"])
    history, first, best_score, best_genes, best_generation = [], 0, None, None, None
    sim_seconds, previous_wall, trial_count = 0.0, 0.0, 0
    # Resume: restore population, random state, history and best model from
    # the last checkpoint, so the result equals an uninterrupted run.
    if resume:
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if saved["config"] != cfg:
            raise ValueError("Resume requires the exact saved config (including generation budget)")
        population = np.asarray(saved["next_population"], dtype=float)
        rng.bit_generator.state = saved["rng_state"]
        history, first = saved["history"], saved["next_generation"]
        best_score = saved["best_fitness"]
        best_genes = np.asarray(saved["best_genes"]) if saved["best_genes"] is not None else None
        best_generation = saved["best_generation"]
        if best_genes is not None:
            # Roll back a model written just before an interrupted checkpoint commit.
            save_model(run_dir / "best_model.json", best_genes, cfg, best_generation, best_score)
        previous_wall, sim_seconds = saved["training_wall_seconds"], saved["training_sim_seconds"]
        trial_count = saved["training_trials"]
        # Discard an incomplete generation from an interrupted attempt.
        log = run_dir / "candidates.jsonl"
        if log.exists():
            rows = []
            for line in log.read_text().splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    break  # A crash may leave one partial final append.
            log.write_text("".join(json.dumps(row) + "\n" for row in rows if row["generation"] < first), encoding="utf-8")
    # New run: create the folder (never overwrite one), a random initial
    # population, metadata.json and a generation-0 checkpoint.
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        population = initialize(cfg, rng)
        save_json(run_dir / "metadata.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
                  "status": "training", "config": cfg, "python": platform.python_version(),
                  "numpy": np.__version__, "target_webots": "R2023b",
                  "world": "worlds/e-puck_Robotics_TMaze_ER.wbt",
                  "controller": "11 inputs / 6 hidden by default / 2 outputs; leaky recurrent tanh"})
        save_json(checkpoint_path, {"config": cfg, "next_generation": 0,
                  "next_population": population.tolist(), "rng_state": rng.bit_generator.state,
                  "history": [], "best_fitness": None, "best_genes": None, "best_generation": None,
                  "training_wall_seconds": 0.0, "training_sim_seconds": 0.0, "training_trials": 0})
    started = time.perf_counter()
    # Main GA loop: evaluate every candidate in Webots, keep the best, breed.
    for generation in range(first, cfg["generations"]):
        scores, all_trials = [], []
        for index, genes in enumerate(population):
            trials = []
            for repeat in range(cfg["training_repeats"]):
                for maze_index, maze in enumerate(("A", "B")):
                    # Training trial seeds: config seed + 1000 + 2*repeat + maze (A=0, B=1).
                    seed = cfg["seed"] + 1000 + 2 * repeat + maze_index
                    trials.append(evaluator.run_trial(genes, maze, seed, condition="training"))
            # Candidate fitness combines its Maze A and Maze B trials (evolution.py).
            score = aggregate_fitness(trials)
            scores.append(score)
            all_trials.extend(trials)
            sim_seconds += sum(t["elapsed_s"] for t in trials)
            trial_count += len(trials)
            with (run_dir / "candidates.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"generation": generation, "candidate": index,
                                        "fitness": score, "genes": genes.tolist(), "trials": trials}) + "\n")
            print(f"Generation {generation + 1}/{cfg['generations']} candidate {index + 1}/{len(population)} "
                  f"fitness={score:.3f} successes={sum(t['success'] for t in trials)}/{len(trials)}", flush=True)
        # Keep the best genome seen in any generation (not only the last).
        winner = int(np.argmax(scores))
        if best_score is None or scores[winner] > best_score:
            best_score, best_genes = scores[winner], population[winner].copy()
            best_generation = generation
            save_model(run_dir / "best_model.json", best_genes, cfg, generation, best_score)
        row = {"generation": generation, "best": float(np.max(scores)), "mean": float(np.mean(scores)),
               "std": float(np.std(scores)), "median": float(np.median(scores)),
               "worst": float(np.min(scores)), "best_so_far": best_score}
        for maze in ("A", "B"):
            maze_trials = [t for t in all_trials if t["maze"] == maze]
            row[f"maze_{maze}_success_rate"] = float(np.mean([t["success"] for t in maze_trials]))
            row[f"maze_{maze}_fitness_mean"] = float(np.mean([t["fitness"] for t in maze_trials]))
        history.append(row)
        with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        # Next generation: elitism, tournament selection, crossover, mutation.
        if generation + 1 < cfg["generations"]:
            population = reproduce(population, scores, cfg, rng)
        save_json(checkpoint_path, {"config": cfg, "next_generation": generation + 1,
                  "next_population": population.tolist(), "rng_state": rng.bit_generator.state,
                  "history": history, "best_fitness": best_score, "best_genes": best_genes.tolist(),
                  "best_generation": best_generation,
                  "training_wall_seconds": previous_wall + time.perf_counter() - started,
                  "training_sim_seconds": sim_seconds, "training_trials": trial_count})
    # Training finished: record its cost, then evaluate the best model.
    save_json(run_dir / "training_cost.json", {"completed_generations": len(history),
              "trial_count": trial_count, "navigation_sim_seconds": sim_seconds,
              "wall_seconds": previous_wall + time.perf_counter() - started,
              "note": "Wall time includes logging and setup; simulator state is not checkpointed."})
    evaluate(evaluator, cfg, run_dir)


def evaluate(evaluator, cfg, run_dir, demo=False):
    """Test the frozen best_model.json: baseline and sensor-noise trials (demo: one baseline per maze)."""
    run_dir = Path(run_dir)
    genes = load_model(run_dir / "best_model.json", cfg)
    repeats = 1 if demo else cfg["evaluation_repeats"]
    conditions = [("baseline", 0.0)] if demo else [("baseline", 0.0), ("sensor_noise", cfg["robustness_noise_std"])]
    trials = []
    started = time.perf_counter()
    for condition, noise in conditions:
        for repeat in range(repeats):
            for maze_index, maze in enumerate(("A", "B")):
                # Evaluation trial seeds: config seed + 100000 + 2*repeat + maze (A=0, B=1).
                seed = cfg["seed"] + 100000 + repeat * 2 + maze_index
                result = evaluator.run_trial(genes, maze, seed, condition=condition, noise_std=noise, trace=True)
                result["repeat"] = repeat
                trials.append(result)
                print(f"Final {condition} {maze} repeat {repeat + 1}: {result['reason']} "
                      f"in {result['elapsed_s']:.3f}s", flush=True)
    payload = {"schema": "er-evaluation-v1", "config": cfg, "model_sha256": digest(genes),
               "wall_seconds": time.perf_counter() - started, "summary": summarize(trials), "trials": trials}
    save_json(run_dir / ("demo.json" if demo else "evaluation.json"), payload)
    # The full evaluation also writes report.md / evaluation.csv and marks the
    # run as evaluated in metadata.json; the demo only writes demo.json.
    if not demo:
        from .reporting import generate_report
        generate_report(run_dir)
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        metadata["status"] = "evaluated"
        metadata["evaluation_summary"] = payload["summary"]
        save_json(run_dir / "metadata.json", metadata)
    return payload
