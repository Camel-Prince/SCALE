# SCALE reproduction

The project reconstructs the method in [Wang et al., Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.254/). [Stage #2](https://github.com/Camel-Prince/SCALE/issues/2) tracks the conference baseline. [Issue #1](https://github.com/Camel-Prince/SCALE/issues/1) tracks the subsequent equal-budget journal experiment.

## Starting in VS Code

Open `SCALE.code-workspace`. Choose **Tasks: Run Task** and **SCALE: 启动 Codex MAS** to launch the interactive Codex CLI in the integrated terminal. This uses the locally installed `codex` on PATH. The second task, **SCALE: 运行离线验收**, runs the Python verification suite.

## Coordinating work

On start or resume, the coordinator reads the stage issue, task claims, open and merged PRs, and tested commit IDs. Check for an existing sibling AFlow checkout before reconstructing missing behavior. Inspect that checkout read-only and preserve local edits. Record which evidence comes from historical source, historical runs, the published paper, or a fresh implementation.

Use the [Symbio GitHub collaboration procedure](https://github.com/Camel-Prince/symbio-collective-intelligence/blob/b57dd96637487e67bf39a6eb4e373300268f81e2/docs/collaboration/MAS.md). Assign an implementation worker and a separate verifier to distinct branches and worktrees. Record each claim on its task issue. The verifier traces the score that AFlow actually uses to rank and select a parent. The implementer reviews the verifier's tests. The coordinator integrates reviewed revisions into the stage branch and records the exact verification command, revision and any skipped checks.

## Evidence for this stage

Keep offline fixtures and model-backed benchmark results distinct in issue and PR descriptions. For a live pilot, use Qwen3.8-27B for execution and DeepSeek-V3.2 for search and self-prediction. Record the data split, workflow IDs and available usage for both models. Keep API keys and private traces in local configuration. Any parameters chosen for reconstruction should be labeled as such. Published task-level Top-5 and Repeat-5 performance and coverage are distinct from the single aggregated answer planned for the journal experiment.
