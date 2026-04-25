#!/usr/bin/env python3
"""
MPI-based log analyzer with simple fault-aware scheduling.

Rank 0 manages task assignment, worker liveness tracking, checkpointing, and
recovery. Workers process one log file at a time and periodically send
heartbeats while waiting or working.
"""

from collections import defaultdict, deque
import json
import os
import sys
import time

from mpi4py import MPI


TAG_WORK_REQUEST = 0
TAG_ASSIGNMENT = 1
TAG_STOP = 2
TAG_RESULT = 3
TAG_HEARTBEAT = 4

HEARTBEAT_INTERVAL_SECONDS = 2.0
WORKER_TIMEOUT_SECONDS = 8.0
CHECKPOINT_FILE = "checkpoint.json"


def analyze_log_file(file_path):
    """Count log levels in a single file."""
    counts = defaultdict(int)

    with open(file_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if "[INFO]" in line:
                counts["INFO"] += 1
            elif "[WARN]" in line or "[WARNING]" in line:
                counts["WARN"] += 1
            elif "[ERROR]" in line:
                counts["ERROR"] += 1
            elif "[DEBUG]" in line:
                counts["DEBUG"] += 1

    return counts


def analyze_log_file_with_heartbeats(file_path, comm, rank):
    """Process one file and emit periodic heartbeat messages to the master."""
    counts = defaultdict(int)
    last_heartbeat_time = time.time()

    with open(file_path, "r", encoding="utf-8") as handle:
        for line in handle:
            current_time = time.time()
            if current_time - last_heartbeat_time >= HEARTBEAT_INTERVAL_SECONDS:
                comm.send({"type": "heartbeat", "rank": rank}, dest=0, tag=TAG_HEARTBEAT)
                last_heartbeat_time = current_time

            if "[INFO]" in line:
                counts["INFO"] += 1
            elif "[WARN]" in line or "[WARNING]" in line:
                counts["WARN"] += 1
            elif "[ERROR]" in line:
                counts["ERROR"] += 1
            elif "[DEBUG]" in line:
                counts["DEBUG"] += 1

    comm.send({"type": "heartbeat", "rank": rank}, dest=0, tag=TAG_HEARTBEAT)
    return counts


def merge_counts(total_counts, partial_counts):
    """Merge one partial result into the aggregate counts."""
    for level, count in partial_counts.items():
        total_counts[level] += count


def build_checkpoint_payload(total_counts, pending_tasks, in_flight_tasks, completed_files):
    """Convert scheduler state into a JSON-serializable checkpoint payload."""
    return {
        "counts": dict(total_counts),
        "pending_tasks": list(pending_tasks),
        "in_flight_tasks": {str(rank): task for rank, task in in_flight_tasks.items()},
        "completed_files": sorted(completed_files),
    }


def save_checkpoint(total_counts, pending_tasks, in_flight_tasks, completed_files):
    """Persist master state after each completed task."""
    payload = build_checkpoint_payload(
        total_counts,
        pending_tasks,
        in_flight_tasks,
        completed_files,
    )
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def load_checkpoint():
    """Restore prior master state if a checkpoint file is present."""
    if not os.path.exists(CHECKPOINT_FILE):
        return None

    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    total_counts = defaultdict(int, payload.get("counts", {}))
    completed_files = set(payload.get("completed_files", []))
    pending_tasks = list(payload.get("pending_tasks", []))
    in_flight_tasks = payload.get("in_flight_tasks", {})

    for task in in_flight_tasks.values():
        if task not in completed_files and task not in pending_tasks:
            pending_tasks.append(task)

    filtered_pending_tasks = [task for task in pending_tasks if task not in completed_files]
    return total_counts, deque(filtered_pending_tasks), completed_files


def requeue_failed_worker_task(worker_rank, pending_tasks, in_flight_tasks, failed_workers):
    """Mark a worker as failed and return its in-flight task to the queue."""
    if worker_rank in failed_workers:
        return

    failed_workers.add(worker_rank)
    failed_task = in_flight_tasks.pop(worker_rank, None)
    if failed_task is not None:
        pending_tasks.appendleft(failed_task)


def discover_log_files(log_dir):
    """Load candidate log files and order them by size descending."""
    log_files = [
        os.path.join(log_dir, file_name)
        for file_name in os.listdir(log_dir)
        if file_name.endswith(".log")
    ]
    log_files.sort(key=os.path.getsize, reverse=True)
    return log_files


def run_master(comm, world_size, log_dir):
    """Run the rank 0 scheduler."""
    if not os.path.isdir(log_dir):
        print(f"Error: {log_dir} is not a valid directory")
        sys.exit(1)

    discovered_files = discover_log_files(log_dir)
    if not discovered_files:
        print(f"No .log files found in {log_dir}")
        sys.exit(1)

    checkpoint_state = load_checkpoint()
    if checkpoint_state is None:
        total_counts = defaultdict(int)
        pending_tasks = deque(discovered_files)
        completed_files = set()
    else:
        total_counts, pending_tasks, completed_files = checkpoint_state
        for file_path in discovered_files:
            if file_path not in completed_files and file_path not in pending_tasks:
                pending_tasks.append(file_path)

        print(f"Loaded checkpoint from {CHECKPOINT_FILE}")
        print(f"Recovered {len(completed_files)} completed file(s)")

    in_flight_tasks = {}
    last_heartbeat_times = {}
    failed_workers = set()
    stopped_workers = set()

    print(f"Found {len(discovered_files)} log file(s) to analyze")
    print(f"Resuming with {len(pending_tasks)} pending task(s)")
    print("Starting parallel analysis...\n")

    start_time = time.time()

    if world_size == 1:
        while pending_tasks:
            task = pending_tasks.popleft()
            if task in completed_files:
                continue

            try:
                counts = analyze_log_file(task)
            except OSError as exc:
                print(f"Error reading {task}: {exc}")
                continue

            merge_counts(total_counts, counts)
            completed_files.add(task)
            save_checkpoint(total_counts, pending_tasks, in_flight_tasks, completed_files)
    else:
        active_workers = set(range(1, world_size))
        for worker_rank in active_workers:
            last_heartbeat_times[worker_rank] = time.time()

        while len(stopped_workers) + len(failed_workers) < len(active_workers):
            current_time = time.time()

            # Timeout-based failure detection and task reassignment remain owned
            # by the master so recovery decisions stay centralized and explicit.
            for worker_rank in active_workers:
                if worker_rank in failed_workers or worker_rank in stopped_workers:
                    continue
                if current_time - last_heartbeat_times.get(worker_rank, current_time) > WORKER_TIMEOUT_SECONDS:
                    print(f"[Master] Worker {worker_rank} timed out; reassigning its task")
                    requeue_failed_worker_task(
                        worker_rank,
                        pending_tasks,
                        in_flight_tasks,
                        failed_workers,
                    )
                    save_checkpoint(total_counts, pending_tasks, in_flight_tasks, completed_files)

            handled_message = False
            while True:
                status = MPI.Status()
                if not comm.Iprobe(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status):
                    break

                handled_message = True
                source_rank = status.Get_source()
                message_tag = status.Get_tag()

                if source_rank in failed_workers:
                    comm.recv(source=source_rank, tag=message_tag)
                    continue

                if message_tag == TAG_HEARTBEAT:
                    heartbeat_message = comm.recv(source=source_rank, tag=TAG_HEARTBEAT)
                    if heartbeat_message.get("type") == "heartbeat":
                        last_heartbeat_times[source_rank] = time.time()

                elif message_tag == TAG_WORK_REQUEST:
                    comm.recv(source=source_rank, tag=TAG_WORK_REQUEST)
                    last_heartbeat_times[source_rank] = time.time()

                    next_task = None
                    while pending_tasks:
                        candidate = pending_tasks.popleft()
                        if candidate not in completed_files:
                            next_task = candidate
                            break

                    if next_task is None:
                        stop_request = comm.isend(None, dest=source_rank, tag=TAG_STOP)
                        stop_request.Wait()
                        stopped_workers.add(source_rank)
                    else:
                        in_flight_tasks[source_rank] = next_task
                        save_checkpoint(total_counts, pending_tasks, in_flight_tasks, completed_files)

                        assignment_request = comm.isend(
                            next_task,
                            dest=source_rank,
                            tag=TAG_ASSIGNMENT,
                        )
                        assignment_request.Wait()

                elif message_tag == TAG_RESULT:
                    result = comm.recv(source=source_rank, tag=TAG_RESULT)
                    last_heartbeat_times[source_rank] = time.time()

                    finished_task = result["file"]
                    in_flight_tasks.pop(source_rank, None)

                    if finished_task not in completed_files:
                        merge_counts(total_counts, result["counts"])
                        completed_files.add(finished_task)

                    save_checkpoint(total_counts, pending_tasks, in_flight_tasks, completed_files)

            if not handled_message:
                time.sleep(0.1)

    total_time = time.time() - start_time

    print("=================================================")
    print("ANALYSIS RESULTS")
    print("=================================================")
    for level in sorted(total_counts.keys()):
        print(f"{level}: {total_counts[level]}")
    print("=================================================")
    print(f"Total time: {total_time:.2f}s")
    print(f"Completed files: {len(completed_files)}")
    print("=================================================")


def run_worker(comm, rank):
    """Run the worker loop for ranks greater than 0."""
    while True:
        comm.send({"type": "heartbeat", "rank": rank}, dest=0, tag=TAG_HEARTBEAT)
        comm.send(None, dest=0, tag=TAG_WORK_REQUEST)

        status = MPI.Status()
        receive_request = comm.irecv(source=0, tag=MPI.ANY_TAG)

        while True:
            completed, payload = receive_request.test(status=status)
            if completed:
                task = payload
                break

            comm.send({"type": "heartbeat", "rank": rank}, dest=0, tag=TAG_HEARTBEAT)
            time.sleep(HEARTBEAT_INTERVAL_SECONDS / 2)

        if status.Get_tag() == TAG_STOP or task is None:
            break

        try:
            counts = analyze_log_file_with_heartbeats(task, comm, rank)
        except OSError as exc:
            print(f"[Worker {rank}] Error reading {task}: {exc}")
            counts = defaultdict(int)

        comm.send({"file": task, "counts": dict(counts)}, dest=0, tag=TAG_RESULT)


def main():
    """Entrypoint for MPI execution."""
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world_size = comm.Get_size()

    if len(sys.argv) < 2:
        if rank == 0:
            print("Usage: python src/mpi_log_analyzer.py <log_directory>")
        sys.exit(1)

    log_dir = sys.argv[1]

    if rank == 0:
        run_master(comm, world_size, log_dir)
    else:
        run_worker(comm, rank)

    MPI.Finalize()


if __name__ == "__main__":
    main()
