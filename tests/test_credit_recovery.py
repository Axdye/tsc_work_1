"""Repeated inlet visits, incomplete validation and scheduler recovery."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tsc_experiments.checkpoints import checkpoint_path
from tsc_experiments.common import ROOT, configuration, write_json
from tsc_experiments.inlet import InletVisits, audit_visits
from tsc_experiments.suite import make_plan, command, recover_jobs


class RecoveryTests(unittest.TestCase):
    def test_reentry_boundary_and_shadow(self):
        node = SimpleNamespace(
            inter_name="j", list_lane_vehicle_current_step_in=["a", "a_shadow"]
        )
        engine = SimpleNamespace(get_vehicles=lambda include_waiting: ["a", "b"])
        env = SimpleNamespace(
            time=10,
            horizon=15,
            env=SimpleNamespace(eng=engine, list_intersection=[node]),
        )
        visits = InletVisits(env)
        for now, cars in enumerate([["a"], [], [], ["a"], ["a", "b"]], 11):
            node.list_lane_vehicle_current_step_in = cars
            env.time = now
            visits.observe(env)
        ledger = visits.ledger()
        self.assertEqual(
            ledger["visits"],
            [("j", "a", 10, 12), ("j", "a", 14, None), ("j", "b", 15, None)],
        )
        metrics, differences = audit_visits(ledger, 10, 15, {"a": 5, "b": 0})
        self.assertEqual(differences, 1)
        self.assertEqual(metrics["inlet_ATT"], 1.5)
        self.assertEqual(metrics["ATT_minus_inlet"], 1)
        self.assertEqual(visits.metrics(2.5)["inlet_ATT"], 1.5)

    def test_interrupted_suite(self):
        with tempfile.TemporaryDirectory() as path:
            out = Path(path)
            plan = make_plan(ROOT / "configs/credit_suite.json", out)
            jobs = {j["id"]: j for j in plan["jobs"]}
            train = jobs["train-full-s0"]
            latest = checkpoint_path(train["output"])
            latest.parent.mkdir(parents=True)
            latest.touch()
            test = jobs["eval-fixedtime-jinan1-e0"]
            failure = Path(test["output"])
            failure.mkdir(parents=True)
            (failure / "decisions.jsonl").touch()
            done = jobs["eval-maxpressure-jinan1-e0"]
            for name in ("metrics", "manifest"):
                write_json(Path(done["output"]) / (name + ".json"), {})
            status = {train["id"]: {"state": "running", "pid": 1234}}
            with patch("tsc_experiments.suite.os.kill", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "still running"):
                    recover_jobs(jobs, status, out)
            with patch("tsc_experiments.suite.os.kill", side_effect=ProcessLookupError):
                recovered = recover_jobs(jobs, status, out)
            self.assertEqual(set(recovered), {done["id"]})
            self.assertIn("--resume", command(train, resume=True))
            self.assertNotIn("--resume", command(test, resume=True))
            self.assertTrue(latest.is_file())
            self.assertFalse(failure.exists())
            self.assertEqual(
                len(list((out / ".interrupted").rglob("decisions.jsonl"))), 1
            )

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy not installed")
    def test_validation_retries_partial_and_reuses_committed_result(self):
        from tsc_experiments.runner import validation_run

        c = configuration(ROOT / "configs/credit_smoke.json", ["method=colight"])
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            target = root / "validation/round-0001"
            target.mkdir(parents=True)
            (target / "decisions.jsonl").touch()

            def evaluate(config, output, **kwargs):
                self.assertFalse(output.exists())
                metrics = dict(
                    ATT=1, inlet_ATT=2, AWT=3, AQL=4, **kwargs["run_metadata"]
                )
                write_json(output / "metrics.json", metrics)
                return metrics

            with patch("tsc_experiments.runner.evaluate", side_effect=evaluate) as fn:
                for i in range(2):
                    self.assertEqual(
                        validation_run(c, root, None, 1, 300, 1.3)[
                            "validation_inlet_ATT"
                        ],
                        2,
                    )
                self.assertEqual(fn.call_count, 1)
