# System Architecture

## Overview

The system processes a directory of log files using MPI. Rank 0 coordinates scheduling, failure handling, and checkpoint persistence, while worker ranks process files and return aggregated counts for log levels such as `INFO`, `WARN`, `ERROR`, and `DEBUG`.

## Master-Worker Model

- The master owns global task state and aggregate counters.
- Workers are stateless between tasks aside from the file currently being processed.
- Workers request work from the master instead of receiving a fixed partition up front, which keeps the design simple and allows dynamic balancing.

## Task Lifecycle

Each file moves through a small explicit state machine:

- `pending`: waiting to be assigned
- `in-flight`: assigned to a worker and currently being processed
- `completed`: result received and checkpointed by the master

This state model is the foundation for reassignment and restart recovery.

## Scheduling Strategy

The master uses dynamic scheduling: workers request the next available file when idle. Before scheduling starts, the file list is sorted by file size in descending order so larger files are dispatched earlier. This is a simple heuristic that reduces long-tail idle time without adding much complexity.

## Failure Handling

Workers send heartbeat messages periodically while waiting for work and while processing a file. The master stores the last heartbeat timestamp for each worker.

Failure handling follows this sequence:

- heartbeat received
- heartbeat becomes stale
- worker exceeds timeout threshold
- worker is marked dead
- its in-flight file is returned to the pending queue

This approach is intentionally conservative and easy to explain. It favors clarity over sophisticated fault-detection protocols.

## Checkpointing and Recovery

The master writes `checkpoint.json` after each completed task. The checkpoint stores:

- aggregate counts
- pending tasks
- in-flight tasks
- completed files

On restart, the master loads the checkpoint, requeues unfinished in-flight tasks, filters out completed files, and resumes processing from the saved state.

## Duplicate Prevention

Duplicate processing is avoided by keeping the completed file set on the master and by rebuilding the pending queue from checkpoint state during recovery. Files already recorded in `completed_files` are never reassigned.

## Trade-offs

- Dynamic task requests are simpler than static partitioning for uneven workloads.
- Master-owned checkpointing keeps recovery logic small, but centralizes state.
- Heartbeat timeouts are easy to reason about, but less precise than richer liveness protocols.

## Limitations

- The master process is not replicated.
- Worker failure is inferred by timeout, not explicit crash reporting.
- The design is suitable for demonstration, prototyping, and interview discussion, but not for production deployment without stronger durability and coordination guarantees.
