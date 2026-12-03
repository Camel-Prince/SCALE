"""Run the reconstructed evaluation inside an isolated copy of AFlow's workspace layout."""
import argparse
import asyncio
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

from .aflow import Parameters, install

REVISION = "3f457218fc716093fe53f6df8a5d5e6379d66346"
TASKS = ("MATH", "DROP", "GSM8K", "HotpotQA", "MBPP", "HumanEval")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aflow", required=True, type=Path, help="Checkout of the pinned upstream revision")
    parser.add_argument("--run-dir", required=True, type=Path, help="New directory for an independent search")
    parser.add_argument("--validation", required=True, type=Path, help="Upstream-format validation JSONL for the selected dataset")
    parser.add_argument("--dataset", choices=TASKS, required=True)
    parser.add_argument("--description", required=True, help="Task description for the independent prediction prompt")
    parser.add_argument("--symbio-env", required=True, type=Path, help="Trusted file pairing key3 with the HTTPS endpoint")
    parser.add_argument("--executor", default="Qwen3.8-27B")
    parser.add_argument("--optimizer", default="DeepSeek-V3.2")
    parser.add_argument("--warmup", required=True, type=int)
    parser.add_argument("--rounds", required=True, type=int, help="Total candidate count, including the initial graph")
    parser.add_argument("--sample-ratio", required=True, type=float)
    parser.add_argument("--temperature", required=True, type=float, help="Difficulty bin count multiplier gamma")
    parser.add_argument("--tolerance", required=True, type=float)
    parser.add_argument("--alpha-max", required=True, type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-repeats", type=int, default=1)
    return parser.parse_args()


def model_settings(path):
    names = {"OPENAI_BASE_URL", "SYMBIO_API_KEY_3"}
    values = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() in names:
            values[key.strip()] = value.strip().strip("'").strip('"')
    base = values.get("OPENAI_BASE_URL", "").rstrip("/")
    url = urlsplit(base)
    if (url.scheme != "https" or not url.hostname or url.username or url.password or url.query
            or url.fragment or not values.get("SYMBIO_API_KEY_3")):
        raise ValueError("A trusted Symbio configuration must contain a paired HTTPS base URL and key3")
    return {"base_url": base, "key": values["SYMBIO_API_KEY_3"]}


def prepare(aflow, directory, dataset, validation):
    revision = subprocess.check_output(["git", "-C", str(aflow), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError("AFlow has a different HEAD. Check out " + REVISION)
    prefix = f"workspace/{dataset}/workflows"
    changed = subprocess.run(["git", "-C", str(aflow), "diff", "--quiet", "HEAD", "--",
                              "run.py", "scripts", "benchmarks", f"{prefix}/round_1", f"{prefix}/template"])
    if changed.returncode:
        raise ValueError("Use a clean checkout of the pinned AFlow code and seed graph")
    directory.mkdir(parents=True, exist_ok=False)
    template = directory / prefix / "template"
    shutil.copytree(aflow / prefix / "template", template, ignore=shutil.ignore_patterns("__pycache__"))
    first = directory / prefix / "round_1"
    first.mkdir()
    for name in ("graph.py", "prompt.py", "__init__.py"):
        file = aflow / prefix / "round_1" / name
        if file.exists():
            shutil.copyfile(file, first / name)
    datasets = directory / "data" / "datasets"
    datasets.mkdir(parents=True)
    shutil.copyfile(validation, datasets / (dataset.lower() + "_validate.jsonl"))
    # Generated AFlow graphs import workspace.<dataset>...; prefer this private working copy.
    (directory / "workspace" / "__init__.py").touch()


async def run():
    args = arguments()
    params = Parameters(args.warmup, args.sample_ratio, args.temperature, args.tolerance, args.alpha_max, args.seed)
    if args.rounds < 2 or args.rounds <= args.warmup or args.validation_repeats < 1:
        raise ValueError("Request at least one full and one surrogate round with positive repeats")
    root, directory, validation = args.aflow.resolve(), args.run_dir.resolve(), args.validation.resolve()
    settings = model_settings(args.symbio_env)
    with validation.open() as handle:
        examples = [json.loads(line) for _, line in zip(range(2), handle)]
    prepare(root, directory, args.dataset, validation)
    os.chdir(directory)
    sys.path[:0] = [str(directory), str(root)]
    import numpy as np
    from run import EXPERIMENT_CONFIGS
    from scripts.async_llm import LLMConfig
    from scripts.optimizer import Optimizer

    random.seed(args.seed)
    np.random.seed(args.seed)
    task = EXPERIMENT_CONFIGS[args.dataset]
    opt = Optimizer(dataset=task.dataset, question_type=task.question_type, operators=task.operators,
                    opt_llm_config=LLMConfig(dict(settings, model=args.optimizer)),
                    exec_llm_config=LLMConfig(dict(settings, model=args.executor)),
                    optimized_path="workspace", sample=args.rounds, max_rounds=args.rounds - 1,
                    validation_rounds=args.validation_repeats)
    install(opt, params, description=args.description, examples=examples, executor=args.executor)
    for parent_round in range(1, args.rounds):
        opt.round = parent_round
        await opt._optimize_graph()
    print(directory / "workspace" / args.dataset / "workflows" / "results.json")


if __name__ == "__main__":
    asyncio.run(run())
