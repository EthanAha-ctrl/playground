# Ling Multi-GPU Target FIFO Design

## 1. Objective

Pipeline two Ling teacher producers on RTX 5070 Ti GPUs into the existing student trainer on the RTX
6000 Ada. A bounded GPU-resident FIFO overlaps teacher forward, host-mediated cross-GPU transfer, and
student training without changing model mathematics or deterministic corpus order.

Both teacher producers and the student model execute statically compiled compute graphs in production.
Eager execution is restricted to explicit parity baselines and is never an operational fallback.

## 2. Fixed Topology and Payload

- Teacher producer 0: RTX 5070 Ti GPU 0, one complete FP8 Ling teacher instance.
- Teacher producer 1: RTX 5070 Ti GPU 1, one complete FP8 Ling teacher instance.
- Student consumer: RTX 6000 Ada, existing 12-block student and optimizer.
- One queue item: exactly one existing 8K packed trajectory batch with 13 BF16 taps.
- One full 8,192-token item occupies 327,155,712 bytes, approximately 312 MiB.
- FIFO capacity: 16 preallocated target slots on the RTX 6000 Ada, approximately 4.88 GiB total.

The measured host-mediated 5070 Ti to RTX 6000 copy rate is approximately 0.77 GB/s. CUDA peer-to-peer
access is unavailable on every pair in this machine. The implementation must never claim or require
GPU-to-GPU RDMA.

## 3. Ordering and Ownership

The coordinator assigns a globally monotonic `batch_id` before dispatch. Producers may finish out of
order. A ready map holds completed IDs until the next required `batch_id` is available; the student
consumes strictly in ascending ID order.

Every preallocated slot has exactly one state:

```text
FREE -> FILLING -> READY -> CONSUMING -> FREE
```

Each transition records the owning producer, `batch_id`, token digest, per-tap metadata, and CUDA event.
Duplicate IDs, missing IDs, invalid transitions, stale ownership, tap mismatch, copy failure, producer
death, or timeout aborts training. Slots are never overwritten or dropped.

## 4. Transfer and Backpressure

The existing `/dev/shm` safetensors artifact path is removed. Each producer owns two preallocated
page-locked host staging buffers and independent D2H/H2D transfer streams. Target tensors move through a
fixed producer staging buffer and then into the reserved RTX 6000 FIFO slot. There is no filesystem
serialization, per-batch allocation, pageable-host fallback, or direct-RDMA claim.

A producer may reserve only a FREE slot. A slot becomes READY only after both transfer events succeed and
the complete target contract has been validated on the student side. The student stream waits on the H2D
completion event without a device-wide synchronization.

When all 16 slots are occupied or reserved, producers block at the queue boundary. Backpressure does not
advance the dataset cursor and does not allocate overflow storage. The fixed ring storage prevents
allocator churn and bounds RTX 6000 memory consumption.

The pipeline must measure concurrent two-producer transfer throughput with the exact 312 MiB payload.
Single-link measurements cannot substitute for the aggregate test.

## 5. Checkpoint and Resume Semantics

Prefetch is speculative. Only a batch actually consumed by the student may advance the durable corpus
cursor, eligible-token count, optimizer state, checkpoint state, or publication schedule.

Queue contents are ephemeral and are not serialized into the rolling checkpoint. On failure or resume,
all unconsumed slots are discarded and regenerated deterministically from the last durable student
cursor. The regenerated item must carry the same `batch_id`, token digest, lengths, and targets. A
producer may never publish an item from an earlier queue generation.

Checkpoint and evaluation pauses may fill the queue and trigger normal backpressure. They do not require
the producers to stay busy and do not justify increasing capacity dynamically.

## 6. Metrics and Acceptance

Durable diagnostics record queue depth, per-producer forward throughput, per-producer transfer
throughput, aggregate transfer throughput, producer backpressure time, student empty-queue wait time,
and reorder depth. Training TensorBoard keeps the existing sparse token-based write cadence and exposes
throughput/occupancy curves rather than per-step duration curves.

The pipeline passes only if:

1. single-teacher and two-teacher runs produce targets identical to the existing serial path;
2. student consumption order and loss inputs are identical to the serial path;
3. crash/resume regenerates unconsumed prefetch without skipping or duplicating a batch;
4. FIFO memory remains fixed at 16 slots with no hidden overflow allocation;
5. two-producer sustained supply, including transfer, reaches at least 1.2 times the measured student
   consumption rate when teacher capacity permits it;
6. no queue or transfer failure is skipped, retried with weaker validation, or converted into a serial
   fallback;
7. both teacher instances and the student prove one static compiled graph for their fixed 8K compute
   shape, with zero graph breaks, dynamic recompilations, or eager fallback;
8. repository and runtime scans prove that Phase 1 no longer materializes hidden targets through
   `/dev/shm`, safetensors, or another file-backed per-batch transport.

## 7. Failure Handling

All producer and transfer processes are supervised. The first fatal producer, CUDA, validation,
ordering, timeout, or IPC error cancels outstanding work, prevents further student optimizer steps,
preserves the last durable checkpoint, and exits nonzero with the failing producer, `batch_id`, slot,
and queue generation.

Normal backpressure and temporary empty-queue waiting are observable states. They do not trigger a
fallback topology or data-order change.

## 8. Non-Goals

- No model, loss, optimizer, gradient-accumulation, or attention change.
- No activation-checkpointing or fused-optimizer experiment in this workstream.
- No eager production execution or dynamic-shape student graph.
- No unbounded queue, dynamic slot growth, batch dropping, arrival-order consumption, or queue
  serialization in checkpoints.
- No assumption that the measured 5070-to-5070 bandwidth applies to the RTX 6000 path.
- No CUDA P2P, CUDA IPC peer-memory, GPUDirect RDMA, or direct remote-write claim on this topology.
