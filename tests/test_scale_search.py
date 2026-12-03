"""Offline acceptance checks for the paper-derived SCALE evaluation hook.

Set AFLOW_ROOT to FoundationAgents/AFlow at 3f457218 and install numpy and
pandas to additionally test its actual on-disk parent selection. No model or
generated workflow code runs in these fixtures.
"""
import hashlib
import importlib.util
import json
import logging
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from scale_search.aflow import Parameters, calibrated, few_shot_indices, install


PARAMS = Parameters(warmup=2, sample_ratio=0.02, temperature=0.1,
                    tolerance=0.125, alpha_max=0.5, seed=7)


class Equations(unittest.TestCase):
    def test_tolerance_proportional_weight_and_cap(self):
        for observed, ratio, expected_weight, expected_score in (
                (0.625, 0.02, 0, 0.75),       # Exactly at the tolerance.
                (0.25, 0.02, 0.08, 0.71),     # Four tolerances × 2 percent.
                (0.0, 0.10, 0.5, 0.375)):     # 0.6 capped at 0.5.
            with self.subTest(observed=observed):
                value, weight = calibrated(0.75, observed, ratio, PARAMS)
                self.assertAlmostEqual(weight, expected_weight)
                self.assertAlmostEqual(value, expected_score)

    def test_sampling_follows_warmup_bins_without_replacement(self):
        # Concentrate almost all sampling mass in different bins when query
        # difficulties switch. Uniform and fixed-position sampling fail this test.
        params = Parameters(warmup=2, sample_ratio=0.03, temperature=1.0,
                            tolerance=0.125, alpha_max=0.5, seed=19)
        for large_bin in (set(range(80)), set(range(20, 100))):
            scores = [float(index in large_bin) for index in range(100)]
            subset = few_shot_indices([scores, scores], params)
            self.assertEqual(len(set(subset)), 3)
            self.assertTrue(set(subset) <= large_bin)
        with self.assertRaises(ValueError):
            few_shot_indices([[0, 1, 0], [1]], params)


class SearchContract(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.workflows = self.root / "workflows"
        self.workflows.mkdir()
        self.results = self.workflows / "results.json"
        self.data = []
        self.queries = [{"id": n} for n in range(100)]
        self.executions = []
        self.current = 0

        benchmark = Mock()
        benchmark.load_data = AsyncMock(side_effect=lambda: self.queries)
        benchmark.get_result_columns.return_value = ["question", "cost", "score"]

        async def execute(inputs, graph):
            ids = [row["id"] for row in inputs]
            self.executions.append((self.current, ids))
            scores = self.trials(self.current)
            return [(index, float(offset + 1), scores[index])
                    for offset, index in enumerate(ids)]
        benchmark.evaluate_all_problems = execute
        evaluator = Mock()
        evaluator.dataset_configs = {"MATH": Mock(return_value=benchmark)}
        evaluator._configure_graph = AsyncMock(return_value=object())

        def result(number, value, average, total):
            return {"round": number, "score": value, "avg_cost": average, "total_cost": total}

        optimizer = SimpleNamespace(
            root_path=str(self.root), dataset="MATH", operators=["Generate"],
            execute_llm_config={}, graph=None, data_utils=Mock(),
            graph_utils=Mock(), evaluation_utils=Mock(), optimize_llm=AsyncMock())
        optimizer.optimize_llm.get_usage_summary = Mock(return_value={"total_tokens": 0})
        optimizer.data_utils.create_result_data.side_effect = result
        optimizer.graph_utils.read_graph_files.side_effect = lambda n, path: ("prompt", "graph-" + str(n))
        optimizer.graph_utils.load_operators_description.return_value = "Generate"
        self.optimizer = install(optimizer, PARAMS, description="Fixture", examples=[],
                                 executor="offline", evaluator_factory=Mock(return_value=evaluator))

    @staticmethod
    def trials(number):
        if number in (1, 2):
            # Alternating scores make a row permutation visible.
            return [int(index % 10 < (3 if number == 1 else 5)) for index in range(100)]
        return [int(number == 4)] * 100

    async def evaluate(self, number):
        self.current = number
        self.optimizer.round = max(1, number - 1)
        self.optimizer.optimize_llm.return_value = "<box>{}</box>".format({3: 1.0, 4: 0.88}.get(number, 0.1))
        value = await self.optimizer.evaluation_utils.evaluate_graph(
            self.optimizer, str(self.workflows), 1, self.data, initial=(number == 1))
        return value

    async def test_validation_switch_query_order_and_persisted_score(self):
        for n in (1, 2, 3, 4):
            value = await self.evaluate(n)
            row = self.data[-1]
            self.assertAlmostEqual(value, (0.30, 0.50, 0.84, 0.88)[n - 1])
            self.assertAlmostEqual(row["score"], value)
            round_num, ids = self.executions[-1]
            self.assertEqual(round_num, n)
            self.assertEqual(len(ids), 100 if n <= 2 else 2)
            self.assertEqual(row["scale"]["indices"], ids)
            self.assertEqual(row["scale"]["query_scores"], [self.trials(n)[i] for i in ids])
            self.assertEqual(len(ids), len(set(ids)))
            if n <= 2:
                self.assertEqual(ids, list(range(100)))
        self.assertEqual(json.loads(self.results.read_text()), self.data)

    async def test_changed_validation_order_is_rejected_on_resume(self):
        await self.evaluate(1)
        self.queries.reverse()
        with self.assertRaises(ValueError):
            await self.evaluate(2)
        self.assertEqual(len(self.executions), 1)
        self.assertEqual(len(json.loads(self.results.read_text())), 1)

    @unittest.skipUnless(os.environ.get("AFLOW_ROOT"), "requires pinned AFlow and numpy/pandas")
    async def test_pinned_aflow_chooses_parent_using_surrogate(self):
        # Load the unmodified upstream DataUtils. Substitute only its support
        # logger and file reader; pandas grouping and the actual selector run.
        path = Path(os.environ["AFLOW_ROOT"]) / "scripts/optimizer_utils/data_utils.py"
        raw = path.read_bytes()
        oid = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        self.assertEqual(oid, "3cdbda8816bc8bc3ffbefdd5511a936d1ed381e5")
        spec = importlib.util.spec_from_file_location("pinned_aflow_data_utils", path)
        upstream = importlib.util.module_from_spec(spec)
        support = {
            "scripts.logs": SimpleNamespace(logger=logging.getLogger(__name__)),
            "scripts.utils.common": SimpleNamespace(
                read_json_file=lambda path, encoding: json.loads(Path(path).read_text(encoding)),
                write_json_file=None),
        }
        import pandas  # Load its registry before the temporary module patch.
        with patch.dict(sys.modules, support):
            spec.loader.exec_module(upstream)
        self.optimizer.data_utils = upstream.DataUtils(str(self.root))
        for number in range(1, 7):
            await self.evaluate(number)
            if number in (3, 4):
                # A shortlist of one removes sampling randomness. With raw few-shot
                # score R3 would lose to R2. With raw prediction R4 would lose to R3.
                candidates = self.optimizer.data_utils.get_top_rounds(1)
                parent = self.optimizer.data_utils.select_round(candidates)
                self.assertEqual(parent["round"], number)
                self.assertAlmostEqual(parent["score"], 0.84 if number == 3 else 0.88)

        # Generating candidate seven in paper mode leaves all six prior
        # rounds eligible. Force the last choice to exercise the tail.
        choices = self.optimizer.data_utils.get_top_rounds(7)
        self.assertEqual({row["round"] for row in choices}, set(range(1, 7)))
        ranked = sorted(choices, key=lambda row: row["score"], reverse=True)
        weights = [math.exp(20 * (row["score"] - ranked[0]["score"])) for row in ranked]
        expected = [0.3 / 6 + 0.7 * w / sum(weights) for w in weights]
        with patch.object(upstream.np.random, "choice", return_value=5) as draw:
            self.assertEqual(self.optimizer.data_utils.select_round(choices), ranked[-1])
        self.assertEqual(draw.call_args.args, (6,))
        for actual, probability in zip(draw.call_args.kwargs["p"], expected):
            self.assertAlmostEqual(actual, probability)


if __name__ == "__main__":
    unittest.main()
