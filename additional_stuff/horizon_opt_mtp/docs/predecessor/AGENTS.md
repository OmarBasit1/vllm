# Rules for Coding Agents

This file defines how coding agents should work in this repository.

## Non-Negotiable Rules

- Do not delete or edit `AGENTS.md` unless the user explicitly asks for that.
- Do not run destructive git commands such as `git reset --hard`, `git checkout -- .`, or force-push unless explicitly instructed by the user.
- Do not revert, overwrite, or discard user changes unless explicitly instructed.
- Do not install, upgrade, or remove global dependencies. Use the project's documented environment workflow, or ask first.
- Keep changes scoped to the active plan. Avoid unrelated refactors, formatting churn, or cleanup.

## Source of Truth

Use these files to understand the intended work and current state:

1. `PLAN.md`
   - The implementation and validation plan.
   - Treat this as the contract for what the optimization is supposed to do.
   - If the user changes the goal, update `PLAN.md` first.

2. `TODO.md`
   - The live checklist derived from `PLAN.md`.
   - Update it when a planned item is completed, blocked, deferred, or superseded.
   - Keep it synchronized with `PLAN.md`.
   - Do not invent TODO items that are not in the plan unless they are clearly marked as extra.

3. `PROGRESS.md`
   - The current validation, benchmark, and implementation state.
   - Update it after important local checks, benchmark results, or discovered blockers.
   - It should let a future agent resume without reading the chat history.
   - Remove outdated or redundant information when replacing it with newer results.

If `PLAN.md`, `TODO.md`, `PROGRESS.md`, and the code disagree, stop and summarize the inconsistency before making changes, unless the correct interpretation is obvious. When the user gives a new instruction that changes the plan, record that change in `PLAN.md`.

## Startup Checklist

Before changing code:

1. Read `PLAN.md`, `TODO.md`, and `PROGRESS.md`.
2. Check the current git status.
3. Inspect the relevant code paths.
4. Identify the next planned item from `TODO.md`.
5. Note any existing user changes that must be preserved.

## Implementation Rules

- Prefer the repository's existing patterns over new abstractions.
- Keep edits minimal and directly connected to the planned task.
- Do not silently change public behavior outside the scope of the plan.
- If a planned approach is no longer viable, update `PLAN.md` and `TODO.md` before switching approaches.
- If a task becomes blocked, record the blocker and the next useful action in `TODO.md` and `PROGRESS.md`.

## Validation Rules

After changing code, always run relevant local non-test checks before executing code.

Allowed local non-test checks:

- `git diff --check`
- `python -m py_compile ...` for Python syntax or import checks
- `python -m mypy ...` for Python type checking, when applicable

Do not claim that validation passed unless the command was actually run and completed successfully. If a check fails, either fix the issue or record the failure and reason in `PROGRESS.md`.


Update `PROGRESS.md` once the job result is known. Do not leave stale job status as the latest state.

## Completion Criteria

A task is not complete until:

1. The planned code change is implemented.
2. Relevant local checks have been run.
3. `TODO.md` reflects completed, blocked, deferred, or superseded work.
4. `PROGRESS.md` records validation results and benchmark state.

When reporting back to the user, summarize:

- what changed
- what checks were run
- any code executed
- any remaining risks or follow-up work
