"""Thesis self-training: controlled branches, coverage, LoRA and suite isolation."""

import importlib.util
import gzip
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from test_credit_experiments import FakeEnv
from tsc_experiments import sft
from tsc_experiments.common import PHASES, configuration, read_json, write_json
from tsc_experiments.policy import LLMPolicy, Response
from tsc_experiments.suite import command, make_plan


def reply(action, reason="优先放行排队车辆。"):
    return Response(
        [],
        [1, 2],
        [3, action + 4, 8],
        f"{reason}\n<signal>{PHASES[action]}</signal>",
        action,
    )


class SFTTests(unittest.TestCase):
    def setUp(self):
        self.config = configuration(ROOT / "configs/credit_main.json")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def test_selection_is_within_state_and_does_not_advance_the_branch(self):
        env = FakeEnv()
        candidates = [reply(0, ""), reply(2), reply(1), reply(3)]
        candidates[-1].truncated = True
        # Second junction only proposed phase 3. Don't manufacture a better reply.
        candidates += [reply(3) for _ in range(4)]
        log = io.StringIO()
        with patch.object(sft.ScriptedSFT, "sample", return_value=candidates):
            winners = sft.collect(
                env,
                sft.ScriptedSFT(),
                dict(self.config, warmup_steps=0),
                4,
                1,
                log,
                random.Random(0),
            )
        self.assertEqual(env.time, 1)
        self.assertEqual(env.phases, [0, 0])
        self.assertIs(winners[0], candidates[2])
        self.assertEqual(winners[0].reward, -81)
        self.assertEqual(winners[1].reward, -107)
        first = json.loads(log.getvalue().splitlines()[0])
        self.assertEqual(
            [r["score"] for r in first["candidates"]], [None, -82, -81, None]
        )
        self.assertEqual(first["winner"], 2)
        with self.assertRaisesRegex(ValueError, "cutoff"):
            sft.collect(
                env,
                sft.ScriptedSFT(),
                dict(self.config, warmup_steps=0),
                4,
                1,
                log,
                random.Random(0),
            )

    def test_balance_caps_by_junction_and_phase(self):
        rows = []
        for name, action, score, mean in [
            ("a", 0, -10, -11),
            ("a", 0, -30, -40),
            ("a", 1, -20, -22),
            ("b", 0, -20, -20),
        ]:
            row = reply(action)
            row.reward = score
            row.metadata = {"intersection": name, "returns": [mean] * 4}
            rows.append(row)
        kept = sft.balance(rows, 3, random.Random(0))
        self.assertCountEqual(kept, rows[1:])
        self.assertEqual(len(sft.balance(rows * 200, 512, random.Random(0))), 512)
        self.assertFalse(sft.valid_reply(reply(0, "另一个<signal>ETWT</signal>")))

    def test_training_split_and_scripted_isolation(self):
        for changes in ({"train_dataset": "jinan1"}, {"train_seconds": 3600}):
            with self.assertRaisesRegex(ValueError, "synthetic"):
                sft.generate_data(dict(self.config, **changes), self.out, scripted=True)
        with self.assertRaisesRegex(ValueError, "horizon"):
            sft.generate_data(self.config, self.out, scripted=True, steps=82)
        write_json(self.out / "summary.json", {"kind": "sft-data", "scripted": True})
        with self.assertRaisesRegex(ValueError, "scripted"):
            sft.load_data(self.out)
        with self.assertRaisesRegex(ValueError, "learned"):
            sft.initialization(self.out, self.config)

    def test_compressed_data_keeps_token_ids_and_detects_changes(self):
        data = self.out / "selected.jsonl.gz"
        row = reply(3)
        with gzip.open(data, "wt", encoding="utf-8") as f:
            sft.write_line(f, vars(row))
        config = self.out / "config.json"
        write_json(config, self.config)
        write_json(
            self.out / "summary.json",
            dict(
                kind="sft-data",
                scripted=False,
                selected=1,
                data_sha256=sft.sha(data),
                config_sha256=sft.sha(config),
            ),
        )
        recovered, rows, _ = sft.load_data(self.out)
        self.assertEqual(recovered, self.config)
        self.assertEqual(rows, [row])
        data.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "changed"):
            sft.load_data(self.out)

    def test_suite_shares_only_the_pinned_adapter_across_llm_training(self):
        run = self.out / "warmup"
        adapter = run / "adapter"
        write_json(run / "config.json", self.config)
        write_json(adapter / "adapter_config.json", {})
        weights = adapter / "adapter_model.safetensors"
        weights.write_bytes(b"fixture")
        write_json(
            run / "summary.json",
            dict(
                kind="sft",
                final_adapter=str(adapter),
                scripted=False,
                adapter_sha256=sft.adapter_hashes(adapter),
            ),
        )
        plan = make_plan(
            ROOT / "configs/credit_suite.json", self.out / "suite", sft_run=run
        )
        jobs = {j["id"]: j for j in plan["jobs"]}
        self.assertEqual(len(jobs), 87)
        for job in jobs.values():
            if job["kind"] == "train":
                init = read_json(job["config"]).get("sft_init")
                self.assertEqual(init, plan["sft_init"] if job["gpu"] else None)
        baseline = jobs["eval-sft-jinan1-e0"]
        self.assertEqual(baseline["method_label"], "sft")
        self.assertIn(str(adapter.resolve()), command(baseline))
        self.assertNotIn("--adapter", command(jobs["eval-llm-jinan1-e0"]))
        with self.assertRaisesRegex(ValueError, "model"):
            sft.initialization(run, dict(self.config, model="other"))
        weights.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            command(baseline)

    @unittest.skipUnless(
        all(importlib.util.find_spec(n) for n in ("torch", "transformers", "peft")),
        "Requires PyTorch, transformers and PEFT",
    )
    def test_completion_loss_and_trainable_peft_reload(self):
        import copy
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(1)
        base = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
        )
        policy = LLMPolicy.__new__(LLMPolicy)
        policy.device, policy.torch = torch.device("cpu"), torch
        policy.model = get_peft_model(
            copy.deepcopy(base),
            LoraConfig(
                r=2,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        rows = [reply(0), reply(2)]
        rows[1].completion_ids = [5, 8]
        before = policy.token_logps(rows[0]).detach()
        total = 0
        for row in rows:
            ids = torch.tensor([row.prompt_ids + row.completion_ids])
            labels = ids.clone()
            labels[:, : len(row.prompt_ids)] = -100
            total += base(ids, labels=labels).loss.item() * len(row.completion_ids)
        metrics = sft.fit(policy, rows, self.config, epochs=1, learning_rate=0.01)
        self.assertAlmostEqual(metrics[0]["loss"], total / 5, places=5)
        self.assertEqual(metrics[0]["optimizer_steps"], 1)
        after = policy.token_logps(rows[0]).detach()
        self.assertFalse(torch.allclose(after, before))
        policy.model.save_pretrained(self.out)
        policy.model = PeftModel.from_pretrained(base, self.out, is_trainable=True)
        self.assertTrue(any(p.requires_grad for p in policy.model.parameters()))
        torch.testing.assert_close(policy.token_logps(rows[0]), after)
        torch.testing.assert_close(policy.token_logps(rows[0], reference=True), before)


if __name__ == "__main__":
    unittest.main()
