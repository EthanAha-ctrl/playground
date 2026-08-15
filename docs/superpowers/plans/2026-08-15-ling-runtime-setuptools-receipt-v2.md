# Ling Runtime Setuptools Receipt v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Pin setuptools 80.9.0 in the existing Ling runtime installer and schema-v2 receipt, then atomically migrate the live venv receipt without interrupting training.

**Architecture:** `ling_contract.py` owns the canonical setuptools version and receipt schemas. `install_ling_runtime.py` installs, probes, and smoke-tests the exact dashboard dependency. `migrate_ling_runtime_receipt.py` validates one exact schema-v1 preimage, publishes schema v2 atomically, and verifies the active trainer/TensorBoard health boundary.

**Tech Stack:** Python 3.10, dataclasses, importlib.metadata, atomic POSIX file publication, pytest, uv, TensorBoard 2.20.

## Global Constraints

- Keep `configs/ling_router_distillation.json` byte-for-byte unchanged.
- Do not signal, stop, restart, or replace the active trainer, vLLM EngineCore, or TensorBoard process.
- Do not install or remove packages during live receipt migration.
- Use only `/mnt/s8t/scratch-up-llm/playground/.venv/ling-runtime.json`; create no second receipt.
- Pin setuptools exactly to 80.9.0 and fail loudly on any mismatch.
- Normal validation accepts schema v2 only; schema v1 is accepted only by the one-way migrator.
- Preserve every schema-v1 payload field and add only `runtime.packages.setuptools`.
- Publish the migrated receipt with same-directory fsync plus atomic replace.

---

### Task 1: Receipt v2 Contract

**Files:**
- Modify: `ling_contract.py`
- Modify: `tests/test_install_ling_runtime.py`

**Interfaces:**
- Produces: `SETUPTOOLS_VERSION: str`, `RUNTIME_RECEIPT_SCHEMA_VERSION = 2`, `LEGACY_RUNTIME_RECEIPT_SCHEMA_VERSION = 1`.
- Produces: schema-aware receipt payload validation used by fresh install and migration.

- [ ] **Step 1: Write failing schema-v2 tests**

Add tests asserting that `build_runtime_receipt(...)` emits schema 2, the exact runtime package map contains `"setuptools": "80.9.0"`, normal validation rejects a schema-v1 envelope, and missing/extra/wrong setuptools values are fatal.

```python
def test_runtime_receipt_v2_requires_exact_setuptools(_runtime_receipt_fixture):
    receipt = json.loads(receipt_path.read_text())
    assert receipt["schema_version"] == 2
    assert receipt["payload"]["runtime"]["packages"]["setuptools"] == "80.9.0"
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_install_ling_runtime.py -k 'receipt and setuptools' -q`

Expected: FAIL because the current receipt is schema 1 and its runtime snapshot omits setuptools.

- [ ] **Step 3: Implement the minimal schema-v2 contract**

Add the canonical constant, increment the receipt schema, include setuptools in `_expected_runtime_snapshot`, and parameterize the internal payload validator so the migrator can validate an exact legacy snapshot without weakening normal validation.

```python
SETUPTOOLS_VERSION = "80.9.0"
LEGACY_RUNTIME_RECEIPT_SCHEMA_VERSION = 1
RUNTIME_RECEIPT_SCHEMA_VERSION = 2
```

- [ ] **Step 4: Run focused receipt tests and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_install_ling_runtime.py -k 'receipt or runtime_snapshot' -q`

Expected: PASS.

- [ ] **Step 5: Commit Task 1**

```bash
git add ling_contract.py tests/test_install_ling_runtime.py
git commit -m "feat: version Ling runtime receipt with setuptools"
```

---

### Task 2: Fresh Installer Pin and Dashboard Smoke

**Files:**
- Modify: `install_ling_runtime.py`
- Modify: `tests/test_install_ling_runtime.py`

**Interfaces:**
- Consumes: `SETUPTOOLS_VERSION` from `ling_contract.py`.
- Produces: `tensorboard_cli_smoke(python: Path) -> None`.
- Produces: fresh-install runtime snapshot containing setuptools 80.9.0.

- [ ] **Step 1: Write failing installer and smoke tests**

Assert that the explicit uv requirement list contains `setuptools==80.9.0`, `_runtime_snapshot` probes setuptools, and `tensorboard_cli_smoke` raises on nonzero exit or version drift.

```python
assert "setuptools==80.9.0" in installed_requirements
with pytest.raises(RuntimeError, match="TensorBoard CLI"):
    tensorboard_cli_smoke(failing_python)
```

- [ ] **Step 2: Run the focused installer tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_install_ling_runtime.py -k 'runtime_pins or project_metadata or tensorboard_cli or runtime_snapshot' -q`

Expected: FAIL because the destructive installer omits setuptools and has no CLI smoke.

- [ ] **Step 3: Implement the exact pin and smoke**

Import `SETUPTOOLS_VERSION`, add its exact requirement to the destructive install list, include it in `_runtime_snapshot` and `_validate_runtime_snapshot`, then run the target venv's TensorBoard entry point with `--version` after `uv pip check`.

```python
result = run(
    [str(python.parent / "tensorboard"), "--version"],
    cwd=REPO_ROOT,
    capture=True,
)
if result.stdout.strip() != config.runtime.tensorboard:
    raise RuntimeError("TensorBoard CLI version drift")
```

- [ ] **Step 4: Run focused installer tests and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_install_ling_runtime.py -k 'runtime_pins or project_metadata or tensorboard_cli or runtime_snapshot' -q`

Expected: PASS.

- [ ] **Step 5: Commit Task 2**

```bash
git add install_ling_runtime.py tests/test_install_ling_runtime.py
git commit -m "fix: pin TensorBoard setuptools runtime"
```

---

### Task 3: Atomic Live Receipt Migration

**Files:**
- Create: `migrate_ling_runtime_receipt.py`
- Create: `tests/test_migrate_ling_runtime_receipt.py`
- Modify: `ling_contract.py`

**Interfaces:**
- Produces: `migrate_runtime_receipt_v1_to_v2(...) -> Mapping[str, object]` in `ling_contract.py`.
- Produces: CLI `migrate_ling_runtime_receipt.py --receipt PATH --run-dir PATH --trainer-session NAME --tensorboard-session NAME`.

- [ ] **Step 1: Write failing migration transaction tests**

Cover valid migration, malformed digest, wrong package version, symlink source, stale temporary, source identity change before replace, and post-write schema-v2 validation. Assert every pre-replace failure leaves the original receipt bytes and inode unchanged.

```python
before = receipt_path.read_bytes()
with pytest.raises(RuntimeError, match="source identity changed"):
    migrate_runtime_receipt_v1_to_v2(...)
assert receipt_path.read_bytes() == before
```

- [ ] **Step 2: Run migration tests and verify RED**

Run: `.venv/bin/python -m pytest tests/test_migrate_ling_runtime_receipt.py -q`

Expected: FAIL during import because the migration API and CLI do not exist.

- [ ] **Step 3: Implement legacy validation and atomic publication**

Implement stable non-symlink receipt reads, exact schema-v1 validation with the legacy runtime package map, schema-v2 reconstruction, same-directory `O_EXCL` temporary creation, flush/fsync, source identity recheck, `os.replace`, parent fsync, and destination revalidation.

The migration path adds exactly this package entry:

```python
packages = dict(legacy_payload["runtime"]["packages"])
packages["setuptools"] = SETUPTOOLS_VERSION
```

- [ ] **Step 4: Implement active health gates**

The CLI records trainer/tmux/EngineCore identities, latest token/step values, and TensorBoard `/data/runs`; performs receipt-only migration; then requires identical process identities, live GPU allocations, run `training`, non-regressing metrics, and bounded metrics advancement.

- [ ] **Step 5: Run migration tests and verify GREEN**

Run: `.venv/bin/python -m pytest tests/test_migrate_ling_runtime_receipt.py tests/test_install_ling_runtime.py -q`

Expected: PASS.

- [ ] **Step 6: Commit Task 3**

```bash
git add ling_contract.py migrate_ling_runtime_receipt.py tests/test_migrate_ling_runtime_receipt.py
git commit -m "feat: migrate live Ling runtime receipt to v2"
```

---

### Task 4: Verification and Live Rollout

**Files:**
- Modify: `docs/superpowers/specs/2026-08-15-ling-runtime-setuptools-receipt-v2-design.md` only if verification exposes a factual correction.

**Interfaces:**
- Consumes all prior tasks.
- Produces a validated schema-v2 `/mnt/s8t/scratch-up-llm/playground/.venv/ling-runtime.json` while the active training job continues.

- [ ] **Step 1: Run complete unit verification**

Run: `.venv/bin/python -m pytest -q`

Expected: PASS with zero skips/xfails.

- [ ] **Step 2: Capture live pre-migration state**

Require both tmux sessions alive, record trainer and EngineCore PID/start ticks, verify TensorBoard run `training`, record latest metrics token/step, and verify setuptools/TensorBoard exact versions.

- [ ] **Step 3: Execute the one-way live migration**

```bash
.venv/bin/python migrate_ling_runtime_receipt.py \
  --receipt /mnt/s8t/scratch-up-llm/playground/.venv/ling-runtime.json \
  --run-dir /mnt/s8t/scratch-up-llm/playground/runs/ling-router-distill \
  --trainer-session ling-router-phase1 \
  --tensorboard-session ling-router-tensorboard
```

Expected: schema 2 published, both sessions and process identities unchanged, TensorBoard reachable, metrics advance.

- [ ] **Step 4: Validate the migrated receipt through normal runtime preflight**

Run the exact receipt validator and TensorBoard CLI smoke against the active venv. Require `runtime.packages.setuptools == "80.9.0"` and a valid envelope digest.

- [ ] **Step 5: Recheck active training after a bounded interval**

Require global tokens and optimizer steps to advance after migration. Any dead process, regression, or stalled metrics is fatal.

- [ ] **Step 6: Commit any verification-only factual correction**

If no source or documentation changed during rollout, do not create an empty commit.
