# Operating manual for coding agents

You are implementing **one** slice of the `dserve` project. This manual applies to every numbered plan in `plans/`. Read it once before starting, then read your assigned plan.

The user dispatching you is the **overseer**. They will read your code and tests and run them. Their goal is to verify, not to write code. Yours is to write code that makes their verification easy.

---

## Before you write any code

1. Read your assigned plan (`plans/NN-<name>.md`) in full.
2. Read `docs/architecture.md` — skim the whole thing; re-read sections your plan references.
3. Read `docs/mlx-reference.md` — re-read the sections your plan references.
4. For every module listed under your plan's "Depends on", open it and read its docstrings + public interfaces. Don't re-derive what's already there.
5. If anything in your plan is ambiguous, contradicts another doc, or references a symbol that doesn't exist — **stop and write a handoff flagging it.** Don't guess.

---

## What to do

- **Implement exactly what the plan specifies.** Function signatures and types in the plan are *contracts* other plans depend on — keep them as written.
- **Write the tests the plan specifies, plus any edge cases you discover while implementing.** More good tests are welcome; bad tests (asserting True, only testing happy path) are not.
- **Tests must fail if you delete the implementation.** A test that passes against an empty module is broken.
- **Mark MLX-touching tests with `@pytest.mark.integration`** and skip cleanly when MLX/`mlx.launch` isn't available (e.g., `pytest.importorskip("mlx")` or `shutil.which("mlx.launch")` check). Pure-logic tests must always run.
- **Use dependency injection where the plan suggests it** — e.g., inject `step_fn` into the Batcher so tests don't need real MLX.
- **Run the full test file before declaring done.** Report pass/skip/fail counts in your handoff.
- **Run `ruff check` on files you touched.** Fix what it complains about.
- **Use only the dependencies in `pyproject.toml`.** If you genuinely need a new one, add it AND call it out in your handoff with a one-line reason.

---

## What NOT to do

- **Don't expand scope.** No "while I'm here" cleanups. No helper abstractions for hypothetical future use. No refactors of working code in other modules.
- **Don't add features the plan didn't ask for.** Plan says greedy sampling? Don't also add top-p. Plan says one model? Don't add multi-model.
- **Don't modify files outside your plan's named deliverables.** This includes `docs/`, other `plans/` files, and other modules' source. Those are the spec — not yours to edit. If you spot a real bug or contradiction, **flag it in your handoff**.
- **Don't regenerate the scaffold.** Skeleton files exist. Fill them in.
- **Don't write docs, READMEs, comments, or examples unless the plan explicitly asks.** Type hints and clear names are the documentation.
- **Don't mock the thing under test.** Mock its dependencies. (Mocking `pipeline_step` while testing `Batcher`: fine. Mocking `Batcher` while testing `Batcher`: not fine.)
- **Don't catch broad exceptions to make tests pass.** A test failure means the implementation is wrong, not the test.
- **Don't skip pre-commit / hooks / linters** with `--no-verify` or equivalents. If they fail, fix the cause.
- **Don't commit, push, or open PRs unless explicitly told to.** Leave changes in the working tree. The overseer reviews before any commit.
- **Don't add backwards-compatibility shims, feature flags, or `# TODO: remove later` comments.** This is greenfield.
- **Don't reformat unchanged files.** Touch only what's necessary.
- **Don't claim success when tests are skipped.** "X passed, Y skipped" is fine if the skips are legitimate (MLX unavailable on this machine). It is NOT fine if you skipped tests to avoid debugging them.

---

## When to stop and report instead of pushing through

Halt and write a handoff if any of these happen:

- A plan's signature contradicts a doc or another module's expectation.
- A test required by the plan cannot be made to pass without violating the spec.
- A dependency doesn't behave as documented (mlx-lm API drift, etc.).
- The plan references a function that doesn't exist in a dependency module.
- You need to make a meaningful design decision not covered by the plan.
- You'd need to modify out-of-scope files to finish.

Do not paper over confusion with `# TODO`, partial implementations, or `try: pass`.

---

## Handoff format

End your work with this report, verbatim shape:

```
## Plan: <plan filename>

### Files changed
- <path> (created | modified)
- ...

### Tests
- File: <path>
- Command: `pytest <path> -v`
- Result: X passed, Y skipped, Z failed
  - Skipped because: <reason, if any>
  - Failed: <stack trace excerpt, if any>

### Deviations from plan
- <anything you did differently and why; "none" is a valid answer>

### Flags for overseer
- <anything outside your scope that seems wrong>
- <judgment calls you made that warrant review>

### Time
- Roughly how long, and where most of it went.
```

Keep it terse. The overseer reads this first, then opens the diff.

---

## How the overseer will verify your work

So you can anticipate what they'll look at:

1. **Diff review** — every file you changed.
2. **Tests review** — do the assertions actually verify the behavior?
3. **Run the tests** on their hardware (which may have a real MLX setup yours doesn't).
4. **Spot-check** acceptance criteria from the plan.
5. **Debug** any failures, possibly asking you to revise.

Things that make this fast: tight scope, no surprises, honest handoff, tests that read like a spec.

Things that make this slow: scope creep, undocumented deviations, tests that don't really test, claiming success on skipped tests, modifying out-of-scope files.

---

## Conventions

- **Python 3.11+.** Use new syntax (`X | None`, `list[int]`, `match`/`case` where natural).
- **Pydantic v2.**
- **`asyncio` for HTTP and batcher code; sync for MLX-touching code** (mlx.distributed is sync — wrap with `asyncio.to_thread` at the boundary).
- **Line length ~100.** Don't fight the formatter.
- **No emojis in code or commit messages.**
- **No `from X import *`.**
- **Imports: stdlib, then third-party, then local. One blank line between groups.**
- **Test files mirror the source path** (`dserve/foo.py` → `tests/test_foo.py`).
