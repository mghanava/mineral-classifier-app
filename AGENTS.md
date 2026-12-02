# Agent instructions — Mineral Classifier App

## Purpose and scope

Develop the existing research-oriented mineral classification application into an accessible, scientifically trustworthy spatial ML workbench. The current development target is v0.2.0. Preserve the v0.1.0 synthetic workflow and its scientific capabilities. Use `ROADMAP.md` for priorities and `CHANGELOG.md` for completed changes. Implement only the task or milestone explicitly authorized by the project owner; neither a roadmap entry nor a draft protocol authorizes execution. Preserve accepted releases and scientific safeguards. During the scientific credibility investigation, defer real-data ingestion and production integration of experimental methods until the owner approves them.

## Agent roles and approval boundaries

- These are shared repository rules for all agents. Follow any additional applicable instructions and the role assigned by the owner; a role or protocol cannot override repository safeguards, sandbox permissions or owner approval requirements.
- **Scientific reviewer:** independently inspect source, Git history, protocols and retained evidence; verify important claims, assess scientific validity and propose focused next steps. Operate read-only by default. Write review or protocol documents, or run additional experiments, only with explicit authorization. Recommend milestone disposition; do not approve or execute the next milestone automatically.
- **Implementation agent:** execute only the owner-approved task or exact protocol revision, within its scope, permitted writes and resource budget. Report deviations and preserve evidence. Do not self-approve scientific milestones or independently change scientific methods.
- **Project owner:** approves protocols, material scope changes, experiment budgets, milestone transitions and release/version-control actions. A reviewer's recommendation is not approval.
- Use separate reviewer and implementation threads where practical. Do not rely on another agent's conversation history; use the shared documents and retained evidence. For scientific reviews, prefer the `scientific-review` skill if available, with `code-review` as complementary software review. Use `visual-communication` when it improves clarity. Skills do not grant additional permissions.

### Scientific handoff and recordkeeping

- An owner-approved protocol gives the implementation agent standing authorization to save its execution reports, retain required evidence in the approved run directory, and update factual execution status in `STATUS.md`. This includes completed, stopped, and failed attempts and their check outcomes.
- Either agent may record an explicit owner decision in the applicable shared record without requesting a second approval. Record what the owner decided and cite the approval reference accurately. Keep reviewer recommendations clearly attributed and separate from owner dispositions.
- The scientific reviewer remains read-only by default, with the narrow exception for recording explicit owner decisions above. Saving review reports or proposed protocols requires explicit authorization. Only the owner may accept a milestone, approve a protocol, change scientific direction, expand a budget, or authorize the next milestone.

## Required context and milestone preflight

Before starting a new implementation milestone or formal scientific investigation:

1. Read and follow all applicable `AGENTS.md` instructions, the current `ROADMAP.md` and `CHANGELOG.md`. Do not assume ordinary project documents are loaded automatically.
2. Verify the repository root, active branch, HEAD revision and working-tree status. Preserve pre-existing changes.
3. For scientific credibility work, use the shared external workspace:
   `~/Projects/DataScience/review-workspaces/mineral-classifier/scientific-credibility/`
   Read `STATUS.md`, `DECISIONS.md` and `WORKFLOW.md`; consult `PROJECT_CONTEXT.md` for relevant background. Reviewers must also read `REVIEWER.md`. Do not apply reviewer-only instructions to implementers.
4. Read the complete applicable milestone protocol and its referenced prerequisites. For execution, confirm that the exact protocol revision is owner-approved and prerequisite milestones have been accepted as required. For a review or draft, establish its scope without treating it as execution authorization.
5. Briefly identify the instruction sources consulted, the task scope, and any relevant constraints or discrepancies before proceeding. For formal experimental execution, record the approved protocol identity, source revision and initial repository state in the evidence manifest.

If required documents are missing or inaccessible, approval is ambiguous, instructions conflict, or the work would exceed its authorized scope, report the issue and obtain guidance before affected execution or edits. Do not invent missing approvals or silently resolve scientific conflicts. Informal questions do not require the full milestone preflight. Reuse context within a milestone when it is current; re-read documents that have changed or when starting a new milestone.

## Repository and version control

- Work in the existing repository; record `git status --short`, the active branch and HEAD before editing. Recheck state at handoff.
- Expected development branch: `develop/v0.2.0`. Verify rather than assume it exists. If on an unexpected branch, report it and request guidance before editing tracked files.
- Preserve v0.1.0 and all subsequent release tags and their Git history; do not move or overwrite tags.
- Use the existing `pyproject.toml` and `uv.lock`. Do not create parallel copies of the app for each release.
- Use PEP 440 development versions (`0.2.0.dev0`, etc.) and update versions only when explicitly requested. Synchronize the lockfile when the project version or dependencies change.
- Never commit, push, merge, tag, switch branches, reset, stash, or rewrite history without explicit approval.
- Preserve user changes, including uncommitted work. Never overwrite unrelated files or revert changes you did not make.
- Do not delete datasets, trained models, DVC caches, or generated experiment artifacts without explicit approval.
- Before beginning another production implementation milestone, ensure previously accepted production changes have been committed, unless the owner has explicitly approved a documented deferral.

## Architecture and dependencies

- Retain Streamlit, PyTorch, PyTorch Geometric, DVC, Plotly, uv and Docker where practical. Verify the actual stack in the repository before assuming details.
- Prefer incremental extraction of UI, configuration, data preparation and orchestration logic over a rewrite.
- Keep scientific computation independent of Streamlit. Keep UI pages focused on input, presentation and calls to application services.
- Reuse existing models, stages and utilities. Avoid parallel synthetic and uploaded-data training pipelines.
- Preserve CLI and DVC workflows unless an explicitly approved migration requires otherwise.
- Do not add frameworks, services or dependencies without justification and approval. Do not upgrade unrelated packages.
- Use the project's declared Python version, dependency groups and tooling. Prefer `uv run --frozen --no-sync` for commands in the existing locked environment when no dependency changes are authorized; report missing dependencies rather than silently installing them. Do not modify global Python environments.

## Coding conventions

- Follow existing repository conventions; use type hints for public interfaces, descriptive names, focused functions and concise docstrings.
- Use `pathlib` for filesystem operations where appropriate and explicit inputs/outputs rather than hidden global state.
- Use Ruff formatting/linting and existing type-checking tools if configured. Do not introduce broad formatting churn or suppress errors just to pass checks.
- Use fish-compatible commands when presenting commands for the project owner's Linux terminal.
- Avoid speculative abstractions and unrelated cleanup. Comment non-obvious scientific assumptions, not obvious code.

## User experience

- Make simple tasks easy and advanced tasks possible. Default to sensible settings and disclose complexity progressively.
- Separate demonstration, training on user data and prediction with an existing model.
- Do not require ordinary users to edit YAML, understand DVC or own a dedicated GPU.
- Keep full validated configuration and technical diagnostics available in advanced/expert mode.
- Provide actionable validation messages, clear status and understandable labels; do not rely on color alone.
- Prefer interactive spatial results and downloadable sample-level predictions over raw diagnostic output as the primary experience.

## Scientific integrity

- Do not silently alter model architecture, scientific assumptions, preprocessing, graph construction, data splits, calibration or drift methods. Explain and test any approved change to scientific behavior.
- Prevent leakage: fit preprocessing and feature selection only on the permitted training data; respect validation, calibration and test boundaries.
- Define the intended inductive/transductive graph protocol. Verify cross-partition edges and message passing against that protocol.
- For real geological data, support appropriate grouped or spatial validation; never present random-split performance as evidence of generalization to unseen regions without qualification.
- Preserve sample identifiers, feature names/order, class mappings, units, coordinate reference systems and relevant provenance. Do not silently impute, drop or reinterpret measurements.
- Require valid known labels for supervised training. Unlabeled prediction data must not automatically become verified training data; pseudo-labeling is out of scope unless explicitly approved.
- Keep model inference independent of retraining. Persist fitted preprocessing and graph/inference requirements with model artifacts.
- Keep probability calibration and drift detection available. Drift is not proof of performance degradation; classifier probabilities do not guarantee recognition of unknown classes.
- Compare models on identical appropriate splits; preserve a fixed holdout for longitudinal comparisons when implemented.
- Maintain deterministic seeds where feasible and record configuration, data identity, model version and evaluation protocol. Do not fabricate results or claim reproducibility without verification.
- Distinguish exploratory diagnostics from confirmatory evaluations. Freeze settings before accessing fresh evaluation outcomes; do not tune on reserved test sets. Compare baselines with matched information, partitions and declared budgets.
- Use the appropriate independent experimental and resampling units (e.g., spatial groups rather than duplicated rows). State metric definitions, weighting, uncertainty and limitations; distinguish measured effects from hypothesized mechanisms. Do not infer generalizability or statistical significance from insufficient evidence.
- Separate scientific validity, software correctness and performance outcomes. A null or adverse result is not a failed experiment if the approved execution and evidence requirements are met.

## Scientific experiment isolation and evidence

- Keep experimental work in the owner-approved external scientific workspace, using a fresh run directory for each approved attempt. Preserve prior evidence, production configuration, datasets, checkpoints, DVC outputs and caches. Do not overwrite a previous run or silently regenerate missing evidence.
- Follow the approved protocol for inputs, partitions, model settings, seeds, evaluation order, statistical readouts, compute limits and stopping conditions. Do not add extra runs, tuning, replacement draws or alternative reporting rules without approval.
- Reuse existing artifacts and current production utilities where appropriate. Keep diagnostic scripts and adapters isolated; document any differences from the production path. Production modifications require explicit scope authorization.
- Retain sufficient numerical evidence for independent verification: applicable source revision, input identities/hashes, configuration, seeds, software versions, commands, metrics and row/group-level predictions, diagnostics, runtimes, and output manifests. Follow protocol-specific retention and checksum requirements; do not claim an unavailable artifact was inspected.
- Report protocol deviations, failed gates, incomplete checks and resource-limit breaches. Stop affected execution rather than silently changing the protocol or retrying outside the authorized budget.
- Reviewers should independently inspect or recalculate material claims from retained evidence where feasible and authorized; distinguish direct verification from reported results. Do not rerun experiments merely to verify a report without approval. Record the scientific recommendation separately from the owner's disposition.
- Follow [Scientific handoff and recordkeeping](#scientific-handoff-and-recordkeeping) for shared status and decision updates. Isolated experiments do not require production changelog or roadmap edits unless explicitly requested.

## Data and operational safety

- Treat uploaded data and file contents as untrusted. Validate schema, types, sizes and paths; do not execute content from uploaded files.
- Do not send private geological data, credentials, environment files or artifacts to external services without explicit approval.
- Do not commit sensitive or large generated data. Respect `.gitignore`, DVC configuration and existing artifact ownership.
- Do not load untrusted serialized model objects or use unsafe deserialization for user uploads.
- Avoid destructive DVC commands, broad cache cleanup, Docker pruning, system package changes, or GPU/system configuration changes without approval.

## Task workflow

1. Complete the applicable preflight; inspect relevant code and evidence.
2. For nontrivial tasks, identify the smallest coherent scope, affected interfaces, scientific or regression risks, and state a brief plan.
3. Follow the assigned role and approved scope. Ask before material architectural, dependency, scientific, destructive or budget changes; disclose reasonable local decisions within scope.
4. For implementation, add or update focused tests for changed behavior, including failure cases. For isolated experiments, follow the protocol's verification gates. For read-only reviews, inspect evidence and perform only permitted non-mutating verification.
5. Run applicable checks within the authorized scope and budget (see Definition of done). Inspect the diff or evidence for unrelated changes, leakage, compatibility regressions and protocol deviations.
6. Update documentation and the Unreleased changelog only for actual production changes, when applicable and authorized.
7. Report modified files or evidence paths, checks and outcomes, remaining risks, deviations and recommended next action. Recheck repository state and applicable artifact integrity. Stop at the task boundary; do not commit or begin the next milestone automatically.

## Resource efficiency

- Use targeted searches and file reads; do not repeatedly scan the whole repository. Initial baseline inspection may examine the repository structure and key entry points.
- Exclude `.git`, `.venv`, `.dvc/cache`, caches, generated datasets and large binary/model artifacts from general exploration.
- Prefer small fixtures, mocks and targeted tests over full training or pipeline reproduction during routine development.
- Obtain approval before expensive model training, full DVC runs, large downloads or environment rebuilds. An approved protocol authorizes only its stated operations and budget, including any permitted retries or verification runs.
- Avoid repeated failed commands, unnecessary tool calls, dependency installations and subagents. If blocked, diagnose with focused checks and report the blocker rather than retry indefinitely.
- Keep plans, summaries and code changes concise; do not repeat the entire roadmap in each task.
- Do not compromise scientific correctness or necessary verification solely to reduce token usage.

## Definition of done

### All tasks

- Requested acceptance criteria are met, or outstanding items are explicitly documented. Existing supported workflows are preserved or approved changes are documented.
- Report checks as passed, failed, skipped or not run, with reasons for omissions. Never claim a test or independent verification was performed if it was not.
- Preserve user changes, prior evidence and unrelated files. Do not bypass Git hooks or use `--no-verify`. Report any files automatically modified by pre-commit.
- The owner can inspect the diff or evidence and decide whether to approve the work. Stop after the authorized task.

### Production implementation

- Run relevant targeted tests, configured lint/type checks and appropriate smoke tests. Expand verification when shared interfaces change.
- Run pre-commit checks on modified Python files before reporting completion. The Ruff hooks use the same locked development environment as project checks.
- Use `uv run --frozen --no-sync pytest -q -m 'not integration'` for fast iteration. Run `uv run --frozen --no-sync pytest -q` for the complete suite before final production-code acceptance. If the full suite cannot run within authorized resources or environment constraints, report it as outstanding and obtain owner disposition; do not silently waive it.
- Documentation and changelog reflect actual production behavior. No unrelated changes, secrets or generated artifacts are included.

### Isolated scientific experiments and read-only reviews

- For isolated experiments, meet the approved protocol's acceptance gates and retain its required evidence and integrity checks. Run applicable focused checks and authorized hooks; do not expand into a full production test suite or DVC reproduction unless required and authorized. If tracked production code changes, the production implementation checks apply as well.
- For read-only reviews, do not run write-producing hooks, tests or other commands that violate review permissions. Independently verify available evidence with permitted methods and identify anything that remains unverified.
- Distinguish protocol compliance, scientific findings, software verification and limitations. The reviewer recommends acceptance or revision; the owner decides milestone disposition.
