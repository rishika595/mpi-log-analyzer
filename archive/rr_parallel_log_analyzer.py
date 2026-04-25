#!/usr/bin/env python3
"""
Parallel Log Analyser (Round-Robin Static)
Keeps the structure as close as possible to base_log_analyser.py
"""

from mpi4py import MPI
import os
import sys
import time
from collections import defaultdict
from base_log_analyzer import analyse_log_file, merge_counts


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if len(sys.argv) < 2:
        if rank == 0:
            print("Usage: mpirun -np <N> python3 parallel_log_analyser.py <log_directory>")
        sys.exit(1)

    log_dir = sys.argv[1]

    if rank == 0:
        # -------------------------------
        # MASTER PROCESS
        # -------------------------------
        if not os.path.isdir(log_dir):
            print(f"Error: {log_dir} is not a valid directory")
            sys.exit(1)

        log_files = [os.path.join(log_dir, f) for f in os.listdir(log_dir) if f.endswith('.log')]

        if not log_files:
            print(f"No .log files found in {log_dir}")
            sys.exit(1)

        print(f"Found {len(log_files)} log file(s) to analyse")
        print("Starting parallel analysis...\n")

        start_time = time.time()

        # Round-robin distribution among all ranks
        chunks = [[] for _ in range(size)]
        for i, file in enumerate(log_files):
            chunks[i % size].append(file)

        # Send file lists to workers
        for worker_rank in range(1, size):
            comm.send(chunks[worker_rank], dest=worker_rank, tag=0)

        # Master analyses its own files
        total_counts = defaultdict(int)
        for log_file in chunks[0]:
            counts = analyse_log_file(log_file)
            merge_counts(total_counts, counts)

        # Receive partial results from workers
        for worker_rank in range(1, size):
            worker_counts = comm.recv(source=worker_rank, tag=1)
            merge_counts(total_counts, worker_counts)

        sequential_time = 19.35
        end_time = time.time()
        total_time = end_time - start_time
        speedup = sequential_time / total_time

        # Print results
        print("=" * 49)
        print("ANALYSIS RESULTS")
        print("=" * 49)
        for level in sorted(total_counts.keys()):
            print(f"{level}: {total_counts[level]}")
        print("=" * 49)
        print(f"Total time: {total_time:.2f}s")
        print(f"Speedup: {speedup:.1f}x")

        print("=" * 49)

    else:
        # -------------------------------
        # WORKER PROCESS
        # -------------------------------
        files_to_process = comm.recv(source=0, tag=0)
        local_counts = defaultdict(int)

        for log_file in files_to_process:
            counts = analyse_log_file(log_file)
            merge_counts(local_counts, counts)

        comm.send(local_counts, dest=0, tag=1)

    MPI.Finalize()


if __name__ == "__main__":
    main()
