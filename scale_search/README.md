# Reconstructing SCALE on AFlow

This is a new implementation of the scoring and search feedback in [Wang et al., §4.2 and Appendix A.1](https://aclanthology.org/2026.findings-acl.254/). It uses [AFlow at 3f457218](https://github.com/FoundationAgents/AFlow/tree/3f457218fc716093fe53f6df8a5d5e6379d66346). The authors' historical source, workflow ranking and original execution logs were unavailable when this reconstruction was made.

## What goes back into search

The original [optimizer loop](https://github.com/FoundationAgents/AFlow/blob/3f457218fc716093fe53f6df8a5d5e6379d66346/scripts/optimizer.py#L120-L198) still expands graphs, samples parents and records the result in each child's experience. The hook changes its evaluation step. Warm-up writes the mean of full validation to the ordinary `score` field. Later rounds write Eq. 8 using the weight from Eq. 9. AFlow's [DataUtils](https://github.com/FoundationAgents/AFlow/blob/3f457218fc716093fe53f6df8a5d5e6379d66346/scripts/optimizer_utils/data_utils.py#L171-L192) reads that field for parent ranking. The same value returns to the optimizer for the experience update.

For each candidate the optimizer LLM makes a separate prediction before any execution of that candidate. Its dedicated prompt includes the candidate graph and prompts, operator descriptions, two validation examples, and earlier warm-up graphs with their measured and predicted scores. Computing predictions during warm-up supports the reference history in Appendix A.1. Full execution alone determines each warm-up score. Source code is included as data in the prediction prompt.

The launcher's parent candidate limit equals the planned total number of rounds, so every existing candidate remains eligible as in Eq. 4. The pinned selector multiplies fractional scores by 100 and applies its softmax coefficient 0.2 and uniform mixture weight 0.3. The seed initializes the Python and NumPy generators; it cannot determine responses from a hosted LLM.

The calibration subset is drawn once deterministically from the warm-up item scores. Ten equally spaced bins and the initial bin-size softmax determine sampling. Exhausted bins are removed and their probability mass is redistributed. A fractional item count is rounded up. Eq. 9 uses the resulting actual sampling fraction. These rounding, seed and fixed-subset choices are explicit reconstruction decisions.

## Run with the selected models

Use a checkout of the pinned AFlow with its Python dependencies and an upstream-format validation JSONL. The command creates a new run directory and copies only the requested seed graph, templates and validation split. AFlow loads generated Python workflows. Run model-backed searches in an isolated inference environment approved for that code and model credential. The offline checks use test doubles and do not load generated workflows.

From the SCALE repository root:

```bash
python -B -m scale_search.run --help
python -B -m scale_search.run \
  --aflow "$AFLOW_CHECKOUT" --run-dir "$NEW_RUN_DIR" \
  --symbio-env "$SYMBIO_ENV_FILE" --dataset MATH --validation "$MATH_VALIDATION_JSONL" \
  --description "Solve competition mathematics problems; answers are graded with the AFlow MATH scorer." \
  --executor Qwen3.8-27B --optimizer DeepSeek-V3.2 \
  --warmup 2 --rounds 3 --sample-ratio 0.02 --temperature 1 \
  --tolerance 0.05 --alpha-max 0.5 --seed 23 --validation-repeats 1
```

The numerical settings above illustrate a small three-candidate run, not the paper's verified historical hyperparameters. Warm-up executes the entire provided validation file; use a documented small validation slice for a connectivity pilot, with at least two rows. A two-row slice and rounded calibration size of one have a realized ratio of 0.5. Provide the original split and parameters separately for a quantitative reproduction. The configured models are requested by their exact IDs. Inference still requires the provider to accept both IDs for the configured credential. No fallback or automatic benchmark download is implemented.

Per-round results are in `workspace/<dataset>/workflows/results.json` in the run directory. The ordinary AFlow cost fields retain the benchmark's unit; these are estimated monetary costs for the pinned MATH seed graph. `scale.executor_tokens`, `scale.prediction_tokens` and `scale.optimizer_tokens_before_prediction` are separate tracker counts; the last captures optimizer work since the previous scored candidate in this process. A missing tracker is recorded as `null`. They cannot establish usage from untracked clients. Each record also includes validation indices, their scores, calibration weight, standalone prediction and the effective search score. Keep generated graphs, validation data, mismatches and service logs in the private run directory.
