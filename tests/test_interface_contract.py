import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulation.interface import (  # noqa: E402
    SIMULATED_FIELDS,
    EVChargingSimulator,
    Metrics,
    SimState,
    StepResult,
)


class InterfaceContractTest(unittest.TestCase):
    def test_required_methods_exist(self) -> None:
        for name in ("reset", "get_state", "step", "get_metrics"):
            self.assertTrue(hasattr(EVChargingSimulator, name), name)
            self.assertTrue(getattr(EVChargingSimulator, name).__isabstractmethod__)

    def test_simulated_fields_documented(self) -> None:
        self.assertIn("common", SIMULATED_FIELDS)
        self.assertIn("ev2gym", SIMULATED_FIELDS)
        self.assertIn("acnsim", SIMULATED_FIELDS)
        self.assertTrue(any("discharge" in f for f in SIMULATED_FIELDS["acnsim"]))

    def test_dataclasses_construct(self) -> None:
        state = SimState(
            step=0,
            timestamp="2026-01-01T00:00:00",
            step_minutes=15.0,
            vehicles=[],
            chargers=[],
            stations=[],
            transformers=[],
        )
        self.assertEqual(state.to_dict()["step"], 0)
        result = StepResult(state=state, reward=0.0, done=False)
        self.assertFalse(result.done)
        metrics = Metrics(0, 0, 0, 1.0, 0, 0, 0, 0)
        self.assertEqual(metrics.n_steps, 0)


if __name__ == "__main__":
    unittest.main()
