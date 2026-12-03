"""Verify CLI isolation and model routing offline with synthetic AFlow inputs."""
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scale_search import run as launcher


class Launch(unittest.IsolatedAsyncioTestCase):
    async def test_isolated_workspace_and_all_historical_candidates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "fixture"
            prefix = source / "workspace/MATH/workflows"
            first = prefix / "round_1"
            first.mkdir(parents=True)
            (prefix / "template").mkdir()
            (first / "graph.py").write_text("# inert fixture\n")
            (first / "prompt.py").write_text("# inert fixture\n")
            (first / "log.json").write_text("stale upstream log")
            (prefix / "template/operator.json").write_text("[]")
            (prefix / "results.json").write_text("stale results")
            def git(*args):
                return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()
            git("init", "--quiet")
            git("add", "workspace")
            git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                "commit", "--quiet", "-m", "inert input")
            digest = git("rev-parse", "HEAD")
            validation = root / "validation.jsonl"
            validation.write_text('{"problem":"a"}\n{"problem":"b"}\n')
            settings = root / "env"
            settings.write_text("OPENAI_BASE_URL=https://example.invalid/v1\nSYMBIO_API_KEY_3=fixture\n")
            directory = root / "run"
            argv = ["run", "--aflow", str(source), "--run-dir", str(directory), "--dataset", "MATH",
                    "--validation", str(validation), "--description", "fixture", "--symbio-env", str(settings),
                    "--rounds", "7", "--warmup", "2", "--sample-ratio", ".02", "--temperature", "1",
                    "--tolerance", ".05", "--alpha-max", ".5", "--seed", "23"]
            calls = []

            class FixtureOptimizer:
                def __init__(self, **kw):
                    self.evaluation_utils = object()
                    self.parameters = kw

                async def _optimize_graph(self):
                    calls.append((self.round, self.parameters, self.evaluation_utils))
            stubs = {
                "run": SimpleNamespace(EXPERIMENT_CONFIGS={"MATH": SimpleNamespace(
                    dataset="MATH", question_type="math", operators=["Custom"])}),
                "scripts.async_llm": SimpleNamespace(LLMConfig=dict),
                "scripts.evaluator": SimpleNamespace(Evaluator=object),
                "scripts.optimizer": SimpleNamespace(Optimizer=FixtureOptimizer),
                "numpy": SimpleNamespace(random=SimpleNamespace(seed=lambda _: None)),
            }
            cwd, paths, rng = Path.cwd(), sys.path[:], random.getstate()
            try:
                with patch.object(launcher, "REVISION", digest), patch.object(sys, "argv", argv), patch.dict(sys.modules, stubs):
                    await launcher.run()
                    self.assertEqual(random.random(), random.Random(23).random())
                    self.assertEqual(Path.cwd(), directory.resolve())
            finally:
                os.chdir(cwd)
                sys.path[:] = paths
                random.setstate(rng)
            self.assertEqual([round_no for round_no, _, _ in calls], list(range(1, 7)))
            params = calls[0][1]
            self.assertEqual(params["sample"], 7)
            self.assertEqual(params["opt_llm_config"]["model"], "DeepSeek-V3.2")
            self.assertEqual(params["exec_llm_config"]["model"], "Qwen3.8-27B")
            self.assertEqual(calls[0][2].examples, [{"problem": "a"}, {"problem": "b"}])
            self.assertFalse((directory / "workspace/MATH/workflows/round_1/log.json").exists())
            self.assertFalse((directory / "workspace/MATH/workflows/results.json").exists())
            self.assertEqual((directory / "data/datasets/math_validate.jsonl").read_bytes(), validation.read_bytes())
            self.assertEqual((prefix / "results.json").read_text(), "stale results")
