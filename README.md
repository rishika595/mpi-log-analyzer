# Distributed Log Processing System (MPI)

## Overview

This project implements a fault-aware MPI log processing system for large collections of log files. It is designed to demonstrate a clear master-worker architecture, dynamic task distribution, and simple recovery mechanisms that keep work moving when a worker stops responding.

The codebase focuses on explainable distributed systems behavior rather than production-scale infrastructure. It is intended to be easy to read, easy to run in a local MPI environment, and easy to discuss in an interview.

## Architecture

- Rank 0 acts as the master scheduler.
- Worker ranks request work, process assigned log files, and return partial counts.
- MPI messages are used for work requests, task assignment, result delivery, and heartbeat updates.
- The master persists task state to `checkpoint.json` so interrupted runs can resume without reprocessing completed files.

Architecture details are documented in [Architecture](docs/architecture.md).

## Key Features

- Parallel log processing across multiple MPI ranks
- Dynamic load balancing with worker-driven task requests
- Heartbeat-based worker monitoring
- Timeout-based failure detection
- Task reassignment after worker failure
- JSON checkpointing on the master
- Restart recovery from saved checkpoint state
- No duplicate processing for files already marked complete
- File-size-aware scheduling by assigning larger files first

## How It Works

1. The master discovers `.log` files, sorts them by size, and builds the pending task queue.
2. Workers send heartbeats and request tasks from rank 0.
3. The master moves tasks from `pending` to `in-flight` when assigning work.
4. Each worker processes one file, sends its counts back, and requests more work.
5. The master records completed files, updates aggregate counts, and writes a checkpoint after each completed task.
6. If a worker stops sending heartbeats, the master marks it failed and returns its in-flight task to the queue.
7. On restart, the master loads the checkpoint and resumes with only unfinished work.

## Running the Project

Preferred command:

```bash
mpiexec -n 4 python src/mpi_log_analyzer.py <log_directory>
```

Alternative command used by many MPI distributions:

```bash
mpirun -np 4 python src/mpi_log_analyzer.py <log_directory>
```

Sequential baseline:

```bash
python benchmarks/sequential_analyzer.py <log_directory>
```

Optional test data generation:

```bash
python benchmarks/log_generator.py
```

## Example Output

Example output shape from the MPI analyzer:

```text
Found 10000 log file(s) to analyze
Resuming with 10000 pending task(s)
Starting parallel analysis...

=================================================
ANALYSIS RESULTS
=================================================
DEBUG: <count>
ERROR: <count>
INFO: <count>
WARN: <count>
=================================================
Total time: <seconds>
Completed files: <count>
=================================================
```

The repository does not claim benchmark numbers that are not checked in or reproducible from the local environment.

## Limitations

- Rank 0 is a single point of failure.
- Failure handling is intentionally simple and timeout-based.
- Checkpointing is centralized on the master.
- The system is designed as a demonstration project, not production-grade infrastructure.

## Future Work

- Distributed checkpoint replication
- Smarter scheduling policies based on runtime history
- Automated benchmark harness and result export
- Integration with streaming or remote log sources

## Tech Stack

- Python 3
- `mpi4py`
- OpenMPI or MS-MPI compatible runtime
