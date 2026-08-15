# Ling Runtime Setuptools Receipt v2 Design

## 1. Objective

Make the TensorBoard dashboard reproducible from a fresh Ling runtime installation by pinning and
verifying `setuptools==80.9.0` in the existing `ling-runtime.json` receipt.

The migration must not interrupt the active Phase 1 job. It may not stop, signal, restart, or replace
the trainer, vLLM teacher, or TensorBoard processes. It may not reinstall packages while those processes
are running.

## 2. Current State and Root Cause

The project metadata and lock already contain exact compatible pins:

```text
setuptools==80.9.0
tensorboard==2.20.0
```

`install_ling_runtime.py` performs a separate destructive runtime installation with an explicit package
list. That list contains TensorBoard but omits setuptools. Dependency resolution therefore installed
setuptools 84.0.0, which no longer provides `pkg_resources`; TensorBoard 2.20 fails before binding its
HTTP port.

The current venv has already been corrected to setuptools 80.9.0 and the live TensorBoard server has
passed an HTTP check. The existing `ling-runtime.json` is still schema v1 and its `runtime.packages`
snapshot does not contain setuptools.

## 3. Invariants

The implementation must preserve all of these invariants:

1. `configs/ling_router_distillation.json` remains byte-for-byte unchanged. The active run's source
   config hash and base provenance digest therefore remain valid.
2. The active trainer PID/start ticks, vLLM EngineCore, and TensorBoard session remain alive throughout
   migration.
3. No package installation, removal, or replacement occurs during the live migration.
4. `ling-runtime.json` remains the single runtime receipt. No dashboard-specific receipt is created.
5. Fresh installation pins setuptools exactly, records it in the runtime snapshot, and fails loudly if
   the TensorBoard CLI cannot load.
6. Normal runtime validation accepts only the new receipt schema after migration. Legacy schema v1 is
   accepted only by the dedicated one-way migrator.
7. Every validation, migration, and publication error is fatal; there is no fallback or best-effort path.

## 4. Chosen Architecture

### 4.1 One canonical package version

`ling_contract.py` exports one canonical constant:

```text
SETUPTOOLS_VERSION = "80.9.0"
```

The runtime installer, runtime snapshot validator, receipt builder, receipt validator, and migration
logic all consume this constant. `pyproject.toml` and `uv.lock` remain exact external declarations and
are tested against the same value.

The training config does not gain a `runtime.setuptools` field because changing that file would break
the active run's exact config binding.

### 4.2 Receipt schema v2

The existing envelope shape remains:

```json
{
  "schema_version": 2,
  "payload": {"runtime": {"packages": {"setuptools": "80.9.0"}}},
  "digest": "sha256-of-canonical-payload"
}
```

All existing payload fields remain unchanged. The only runtime package addition is the exact setuptools
entry. The payload's `provenance_digest` remains unchanged because the training config remains unchanged.
The envelope digest changes because the payload now includes setuptools.

Schema v2 validation requires the exact full package mapping, including setuptools. Missing, extra, or
wrong-version package entries fail.

### 4.3 Fresh installation

`install_ling_runtime.py` adds `setuptools==80.9.0` to its explicit `uv pip install` requirements. Its
post-install runtime snapshot includes setuptools and is written into schema-v2 `ling-runtime.json`.

After `uv pip check`, installation runs a real dashboard smoke through the target venv's TensorBoard
entry point. The command must exit zero and report TensorBoard 2.20.0. This catches the exact
`pkg_resources` failure that escaped the original installation gates.

### 4.4 Live schema-v1 to schema-v2 migration

A dedicated migrator performs this one-way transaction:

1. Resolve `ling-runtime.json` as a non-symlink regular file.
2. Open and validate the complete schema-v1 envelope, digest, provenance, compiler/toolchain records,
   vLLM patch record, xFormers source/ABI records, and installed-file inventories under the legacy
   schema-v1 contract.
3. Probe the active Python environment and require setuptools 80.9.0 plus the complete existing runtime
   snapshot. Import `pkg_resources` and run the TensorBoard CLI smoke. Any mismatch aborts before write.
4. Rebuild the receipt as schema v2, preserving every validated payload field and adding only the
   setuptools package entry.
5. Create a same-directory temporary with exclusive creation, write canonical JSON, flush and fsync it.
6. Recheck the source receipt's device, inode, size, mtime, and digest to detect concurrent replacement.
7. Atomically replace the old receipt, fsync the parent directory, reopen the destination, and validate
   the complete schema-v2 receipt.

If a failure happens before atomic replace, schema v1 remains intact. If the process dies after replace,
the complete schema-v2 file is already visible. No partial receipt can become the destination.

## 5. Active Training Safety Gate

The migration wrapper records before-state for:

- trainer PID and `/proc/<pid>/stat` start ticks;
- tmux sessions `ling-router-phase1` and `ling-router-tensorboard`;
- vLLM EngineCore PID;
- latest `metrics.jsonl` token count and optimizer step;
- TensorBoard HTTP `/data/runs` response.

It performs the receipt-only migration, then requires:

- identical live process identities;
- both tmux sessions still alive;
- trainer and EngineCore still allocated on the GPU;
- TensorBoard still reports run `training`;
- metrics token count and optimizer step have not regressed;
- a subsequent bounded observation sees metrics advance.

The wrapper never sends a signal to any live process. Failure preserves diagnostic output and exits
nonzero.

## 6. Compatibility and Resume

The active run manifest binds the source config and resolved config, not the mutable venv receipt digest.
Because the config is unchanged, its launch provenance remains stable. Future resume uses the updated
code and validates the schema-v2 receipt already present in the venv.

There is a short deployment ordering requirement:

1. Commit schema-v2 code and tests.
2. Immediately run the receipt migration while training stays alive.
3. Verify schema v2 and active-process health.

Until step 2 completes, the newly committed validator will reject the old schema-v1 receipt. The rollout
must execute these steps in one supervised session and stop loudly on any error.

## 7. Tests

Required tests:

1. Project metadata, lock, installer requirements, and canonical constant all resolve to setuptools
   80.9.0.
2. Fresh runtime snapshots and schema-v2 receipts contain the exact setuptools entry.
3. Schema-v2 validation rejects missing, extra, or wrong setuptools values.
4. Normal validation rejects schema v1 after the migration feature lands.
5. The migrator accepts one exact valid schema-v1 receipt and produces a valid schema-v2 receipt.
6. The migrator rejects bad legacy digests, payload drift, package drift, symlinks, stale temporaries,
   source identity changes, and destination collisions without modifying the source receipt.
7. TensorBoard CLI smoke reproduces the setuptools-84 failure in a fixture and passes with 80.9.0.
8. Full unit suite passes with zero skips or xfails.
9. Live migration verification proves that training and TensorBoard remain available and metrics advance.

## 8. Non-Goals

- No training config change.
- No change to model, optimizer, loss, data, checkpoint, or evaluation behavior.
- No trainer, teacher, or TensorBoard restart.
- No runtime reinstall during migration.
- No additional receipt file.
