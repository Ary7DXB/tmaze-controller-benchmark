"""Software tests for the Benchmark controller adapters."""

import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "libraries"))

from evaluation.controller_adapter import make_controller
from er.network import RecurrentController
from er.storage import load_model
from nr import SpikingController


class BenchmarkAdapterTests(unittest.TestCase):
    """Verify the adapters against the original controllers."""

    def setUp(self):
        """Prepare sample sensor inputs for software testing."""

        self.sensors = np.array([
            .83, .83, .83,
            .1, .2, .3, .4, .3, .2, .1, .05
        ])

    def test_bbr_matches_original(self):
        """Check that the BBR adapter preserves behaviour outputs."""

        stub = types.ModuleType("controller")
        stub.Robot = stub.Receiver = stub.Emitter = object

        with patch.dict(sys.modules, {"controller": stub}):

            adapter = make_controller({"kind": "BBR"})

            from epuck_bbr import SubsumptionCoordinator

            original = SubsumptionCoordinator()

            names = (
                [f"gs{i}" for i in range(3)]
                + [f"ps{i}" for i in range(8)]
            )

            # Compare outputs using different sensor readings.
            for sensed in (
                self.sensors,
                np.full(11, .3),
                self.sensors
            ):
                left, right, layer = original.step(
                    dict(zip(names, sensed))
                )

                np.testing.assert_allclose(
                    adapter.step(sensed),
                    np.clip([left, right], -1, 1)
                )

                self.assertEqual(
                    adapter.trace["active_layer"], layer
                )

            # Verify that both controllers reset consistently.
            adapter.reset()
            original.reset()

            left, right, _ = original.step(
                dict(zip(names, self.sensors))
            )

            np.testing.assert_allclose(
                adapter.step(self.sensors),
                np.clip([left, right], -1, 1)
            )

    def test_er_matches_frozen_network(self):
        """Check that the evolved network outputs remain unchanged."""

        cfg = json.loads(
            (ROOT / "config/er.json").read_text()
        )

        shared = json.loads(
            (ROOT / "config/benchmark.json").read_text()
        )

        genes = load_model(ROOT / shared["er_model"], cfg)

        adapter = make_controller({
            "kind": "ER",
            "genes": genes,
            "hidden_size": cfg["hidden_size"]
        })

        original = RecurrentController(
            genes, cfg["hidden_size"]
        )

        # Compare the original and adapted network outputs.
        for sensed in (
            self.sensors,
            np.full(11, .3),
            self.sensors
        ):
            np.testing.assert_allclose(
                adapter.step(sensed),
                original.step(sensed)
            )

        # Check that recurrent state resets correctly.
        adapter.reset()
        original.reset()

        np.testing.assert_allclose(
            adapter.step(self.sensors),
            original.step(self.sensors)
        )

    def test_nr_matches_frozen_network(self):
        """Check the SNN outputs and reset behaviour."""

        params = json.loads(
            (ROOT / "config/nr.json").read_text()
        )["parameters"]

        adapter = make_controller({
            "kind": "NR",
            "parameters": params
        })

        original = SpikingController(params)

        # Compare outputs across a sequence of sensor readings.
        for sensed in (
            self.sensors,
            np.full(11, .3),
            self.sensors
        ):
            np.testing.assert_allclose(
                adapter.step(sensed),
                original.step(sensed)
            )

        # Verify that neural state resets consistently.
        adapter.reset()
        original.reset()

        np.testing.assert_allclose(
            adapter.step(self.sensors),
            original.step(self.sensors)
        )

    def test_unknown_controller_rejected(self):
        """Check that invalid controller names are rejected."""

        with self.assertRaises(ValueError):
            make_controller({"kind": "unknown"})


if __name__ == "__main__":
    unittest.main()
