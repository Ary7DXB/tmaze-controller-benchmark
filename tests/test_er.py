"""Software tests only: numerical/transport fixtures are not navigation evidence."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "libraries"))
from er.config import load_config
from er.network import RecurrentController, parameter_count, normalize_sensors
from er.evolution import initialize, reproduce, tournament, aggregate_fitness
from er.metrics import outcome, trial_fitness, summarize
from er.storage import save_model, load_model
from er.robot_runtime import RobotRuntime
from er.evaluator import WebotsEvaluator
from er.experiment import train
from er.experiment import evaluate


class NetworkTests(unittest.TestCase):
    def test_input_mapping_and_clipping(self):
        out = normalize_sensors([0, 1023, 511.5], [4095, -1, 8190, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(out[:6], [0, 1, .5, 1, 0, 1])

    def test_count_and_bounded_output(self):
        self.assertEqual(parameter_count(6), 128)
        net = RecurrentController(np.full(128, 4.0))
        for _ in range(100):
            self.assertTrue(np.all(np.abs(net.step(np.ones(11))) <= 1))

    def test_reset_reproduces_initial_response(self):
        genes = np.random.default_rng(4).normal(size=128)
        net = RecurrentController(genes)
        first = net.step(np.full(11, .8))
        net.step(np.zeros(11))
        net.reset()
        np.testing.assert_allclose(first, net.step(np.full(11, .8)))

    def test_past_input_can_change_future_output(self):
        # One recurrent neuron retains a past cue after current inputs become equal.
        genes = np.zeros(parameter_count(1))
        genes[0], genes[11], genes[13] = 1.0, 1.0, 1.0
        a, b = RecurrentController(genes, 1), RecurrentController(genes, 1)
        a.step(np.ones(11)); b.step(np.zeros(11))
        self.assertNotEqual(a.step(np.full(11, .5))[0], b.step(np.full(11, .5))[0])

    def test_reject_wrong_model_and_nan(self):
        for genes in (np.zeros(10), np.full(128, np.nan)):
            with self.assertRaises(ValueError):
                RecurrentController(genes)


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {**load_config(), "population_size": 6, "elite_count": 2}

    def test_seeded_reproduction_and_unchanged_elites(self):
        pop = initialize(self.cfg, np.random.default_rng(8))
        original = pop.copy()
        fitness = [-10, 10, -3, 20, -100, 0]
        child = reproduce(pop, fitness, self.cfg, np.random.default_rng(3))
        np.testing.assert_array_equal(child[:2], pop[[3, 1]])
        np.testing.assert_array_equal(pop, original)
        np.testing.assert_array_equal(child, reproduce(pop, fitness, self.cfg, np.random.default_rng(3)))
        self.assertFalse(np.shares_memory(pop, child))

    def test_mutation_without_crossover_and_clipping(self):
        cfg = {**self.cfg, "crossover_probability": 0, "mutation_probability": 1, "mutation_sigma": 100}
        pop = np.zeros((6, 128))
        child = reproduce(pop, np.arange(6), cfg, np.random.default_rng(0))
        self.assertTrue(np.any(child[2:] != 0))
        self.assertTrue(np.all(np.abs(child) <= 4))

    def test_tournament_uses_entire_population(self):
        class Draw:
            def integers(self, low, high, size):
                self.high = high
                return np.array([1, 2, 1])
        rng = Draw()
        self.assertEqual(tournament([100, -4, 7, 9], rng, 3), 2)
        self.assertEqual(rng.high, 4)

    def test_both_mazes_matter(self):
        balanced = [{"maze": "A", "fitness": 50}, {"maze": "B", "fitness": 50}]
        one_side = [{"maze": "A", "fitness": 130}, {"maze": "B", "fitness": -80}]
        self.assertGreater(aggregate_fitness(balanced), aggregate_fitness(one_side))


class ScoringAndStorageTests(unittest.TestCase):
    def test_reward_zones_wrong_turns_and_outside_arm(self):
        self.assertEqual(outcome("A", [-.30, 0, -.16]), "success")
        self.assertEqual(outcome("B", [.30, 0, -.16]), "success")
        self.assertEqual(outcome("A", [.20, 0, -.16]), "wrong_turn")
        self.assertIsNone(outcome("A", [-.30, 0, -.30]))
        self.assertEqual(outcome("B", [1, 0, 0]), "out_of_bounds")

    def test_success_dominates_shaped_failure_and_contacts_penalized(self):
        base = {"max_progress": 1, "success": False, "wrong_turn": False, "reason": "timeout",
                "contact_time_s": 0, "wall_contacts": 0, "elapsed_s": 35, "wheel_effort_rad": 0}
        success = {**base, "success": True, "reason": "success", "wall_contacts": 10, "contact_time_s": 35}
        self.assertGreater(trial_fitness(success, 35), trial_fitness(base, 35))
        self.assertLess(trial_fitness({**base, "wall_contacts": 1}, 35), trial_fitness(base, 35))

    def test_model_integrity_and_architecture(self):
        cfg = load_config()
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            path = Path(directory) / "model.json"
            genes = np.linspace(-1, 1, 128)
            save_model(path, genes, cfg, 0, 42)
            np.testing.assert_array_equal(load_model(path, cfg), genes)
            with self.assertRaises(ValueError):
                load_model(path, {**cfg, "trial_seconds": 60})
            data = json.loads(path.read_text())
            data["genes"][0] += 1
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_model(path, cfg)


class Device:
    def __init__(self, value=0):
        self.value, self.messages = value, []
    def enable(self, period): pass
    def setPosition(self, position): pass
    def setVelocity(self, velocity): self.velocity = velocity
    def getValue(self): return self.value
    def send(self, message): self.messages.append(json.loads(message))
    def getQueueLength(self): return len(self.messages)
    def getString(self): return json.dumps(self.messages[0])
    def nextPacket(self): self.messages.pop(0)


class RobotFixture:
    def __init__(self):
        self.devices, self.time = {}, 0.0
    def getBasicTimeStep(self): return 32
    def getDevice(self, name):
        if name not in self.devices:
            self.devices[name] = Device(800 if name.startswith("gs") else 100)
        return self.devices[name]
    def getTime(self): return self.time


class ProtocolTests(unittest.TestCase):
    def test_repeated_genotype_reset_and_scheduled_motion(self):
        robot = RobotFixture()
        runtime = RobotRuntime(robot)
        prepare = {"type": "prepare", "trial_id": "first", "genes": [0.2] * 128,
                   "hidden_size": 6, "time_step_ms": 32, "max_wheel_speed": 3, "noise_std": 0, "seed": 1}
        runtime.handle(prepare)
        runtime.handle({"type": "start", "trial_id": "first", "start_time": .096, "end_time": .16})
        robot.time = .064
        runtime.tick()
        self.assertEqual(runtime.motors[0].velocity, 0)
        robot.time = .096
        runtime.tick()
        self.assertTrue(np.any(runtime.network.state))
        self.assertLessEqual(abs(runtime.motors[0].velocity), 3)
        runtime.handle({**prepare, "trial_id": "second"})
        np.testing.assert_array_equal(runtime.network.state, np.zeros(6))
        self.assertEqual(runtime.motors[0].velocity, 0)
        # A delayed old start cannot launch a new trial.
        runtime.handle({"type": "start", "trial_id": "first", "start_time": 2, "end_time": 3})
        self.assertIsNone(runtime.start_time)

    def test_automatic_deadline_stops_robot(self):
        robot = RobotFixture()
        runtime = RobotRuntime(robot)
        runtime.handle({"type": "prepare", "trial_id": "t", "genes": [0.2] * 128,
                        "hidden_size": 6, "time_step_ms": 32, "max_wheel_speed": 3, "noise_std": 0, "seed": 1})
        runtime.handle({"type": "start", "trial_id": "t", "start_time": .032, "end_time": .096})
        robot.time = .032; runtime.tick()
        self.assertNotEqual(runtime.motors[0].velocity, 0)
        robot.time = .096; runtime.tick()
        self.assertEqual(runtime.motors[0].velocity, 0)

    def test_supervisor_drops_stale_packets_and_surfaces_errors(self):
        evaluator = object.__new__(WebotsEvaluator)
        evaluator.supervisor = type("StepOnly", (), {"step": lambda self, dt: 0})()
        evaluator.dt_ms, evaluator.trial_id = 32, "new"
        evaluator.samples, evaluator.acks = [], set()
        evaluator.receiver = Device()
        evaluator.receiver.messages = [{"type": "sample", "trial_id": "old"}, {"type": "ready", "trial_id": "new"}]
        evaluator.step()
        self.assertEqual(evaluator.samples, [])
        self.assertIn("ready", evaluator.acks)
        evaluator.receiver.messages = [{"type": "error", "trial_id": "new", "message": "bad sensors"}]
        with self.assertRaisesRegex(RuntimeError, "bad sensors"):
            evaluator.step()


class IntegrationTests(unittest.TestCase):
    def test_frozen_evaluation_and_reports_include_failures(self):
        cfg = {**load_config(), "evaluation_repeats": 2}
        class EvaluationFixture:
            def run_trial(self, genes, maze, seed, condition, noise_std, trace):
                return {"maze": maze, "condition": condition, "seed": seed, "noise_std": noise_std,
                        "success": maze == "A", "wrong_turn": maze == "B", "reason": "success" if maze == "A" else "wrong_turn",
                        "elapsed_s": 10, "steps": 10, "wall_contacts": 0, "contact_time_s": 0,
                        "path_length_m": .5, "wheel_effort_rad": 30, "max_progress": 1,
                        "final_position": [0, 0, 0], "fitness": 100 if maze == "A" else -80,
                        "trajectory": [], "telemetry": []}
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            run = Path(directory)
            save_model(run / "best_model.json", np.zeros(128), cfg, 0, 0)
            (run / "metadata.json").write_text(json.dumps({"status": "training", "config": cfg}))
            before = (run / "best_model.json").read_bytes()
            result = evaluate(EvaluationFixture(), cfg, run)
            self.assertEqual(len(result["trials"]), 8)
            self.assertEqual(result["summary"]["baseline"]["A"]["success_rate"], 1)
            self.assertIsNone(result["summary"]["baseline"]["B"]["completion_time_mean_s"])
            self.assertEqual(before, (run / "best_model.json").read_bytes())
            self.assertIn("N/A (no successes)", (run / "report.md").read_text())
            self.assertEqual(len((run / "evaluation.csv").read_text().splitlines()), 9)

    def test_generation_checkpoint_resume_matches_uninterrupted_ga(self):
        cfg = {**load_config(), "population_size": 4, "elite_count": 1, "generations": 3}
        class NumericalFixture:
            calls = 0
            interrupt_at = None
            def run_trial(self, genes, maze, seed, condition):
                self.calls += 1
                if self.calls == self.interrupt_at:
                    raise RuntimeError("interrupted")
                return {"fitness": float(-np.sum(np.asarray(genes) ** 2)), "maze": maze,
                        "success": False, "elapsed_s": 1.0}
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory, patch("er.experiment.evaluate"):
            a, b = Path(directory) / "a", Path(directory) / "b"
            train(NumericalFixture(), cfg, a)
            interrupted = NumericalFixture()
            interrupted.interrupt_at = 11
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                train(interrupted, cfg, b)
            train(NumericalFixture(), cfg, b, resume=True)
            self.assertEqual(json.loads((a / "checkpoint.json").read_text())["history"],
                             json.loads((b / "checkpoint.json").read_text())["history"])
            self.assertEqual((a / "best_model.json").read_text(), (b / "best_model.json").read_text())
            self.assertEqual(len((b / "candidates.jsonl").read_text().splitlines()), 12)

    def test_worlds_keep_the_reference_arena(self):
        # Every world uses the same reference T-maze. With its
        # controller names and randomSeed line removed, must match this SHA-256
        # of the reference T-maze world.
        reference_arena = "9dae54f71e48fbe92db1a0edf938ac3d6970303a0b6159c8b1adc37453ca0a89"
        for world in sorted((ROOT / "worlds").glob("*.wbt")):
            lines = [line.strip() for line in world.read_text(encoding="utf-8-sig").splitlines()]
            arena = "\n".join(line for line in lines if line and not line.startswith(
                ("randomSeed", "controller ", "controllerArgs")))
            with self.subTest(world=world.name):
                self.assertEqual(hashlib.sha256(arena.encode()).hexdigest(), reference_arena)

    def test_er_world_has_required_nodes(self):
        # The supervisor finds the robot and marker by DEF name; the world must
        # start the two ER controllers and fix the physics seed.
        er = (ROOT / "worlds/e-puck_Robotics_TMaze_ER.wbt").read_text(encoding="utf-8-sig")
        for text in ("DEF Controller", "DEF Mark", 'controller "supervisor_er"',
                     'controller "epuck_er"', "randomSeed 2026"):
            with self.subTest(text=text):
                self.assertIn(text, er)

    def test_all_python_files_compile(self):
        for path in ROOT.rglob("*.py"):
            with self.subTest(file=str(path.relative_to(ROOT))):
                compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")


if __name__ == "__main__":
    unittest.main()
