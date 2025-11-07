#!/usr/bin/env python3
"""
Parallel Log Analyser (Block-Cyclic Static)
Hybrid between Block and Round-Robin distribution
Keeps structure close to base_log_analyser.py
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
            print("Usage: mpiexec -np <N> python parallel_log_analyzer.py <log_directory>")
        sys.exit(1)

    log_dir = sys.argv[1]

    if rank == 0:
        if not os.path.isdir(log_dir):
            print(f"Error: {log_dir} is not a valid directory")
            sys.exit(1)

        log_files = [os.path.join(log_dir, f) for f in os.listdir(log_dir) if f.endswith('.log')]

        if not log_files:
            print(f"No .log files found in {log_dir}")
            sys.exit(1)

        print(f"Found {len(log_files)} log file(s) to analyse")
        print("Starting parallel analysis (Block-Cyclic)...")

        start_time = time.time()

    else:
        log_files = None

    # Broadcast all file names to all ranks
    log_files = comm.bcast(log_files, root=0)
    n_files = len(log_files)
    block_size = max(1, n_files // (size * 4))  # adjustable granularity (e.g., 1/4 of total per rank)

    # Compute block-cyclic distribution
    local_files = []
    for start in range(rank * block_size, n_files, size * block_size):
        end = min(start + block_size, n_files)
        local_files.extend(log_files[start:end])

    # Analyse local files
    local_counts = defaultdict(int)
    for f in local_files:
        counts = analyse_log_file(f)
        merge_counts(local_counts, counts)

    # Gather all results at rank 0
    all_counts = comm.gather(local_counts, root=0)

    if rank == 0:
        total_counts = defaultdict(int)
        for c in all_counts:
            merge_counts(total_counts, c)

        end_time = time.time()
        total_time = end_time - start_time
        speedup = 19.35 / total_time  # Sequential time reference

        # Print results in uniform format
        print("\n" + "=" * 49)
        print("ANALYSIS RESULTS")
        print("=" * 49)
        for level in sorted(total_counts.keys()):
            print(f"{level}: {total_counts[level]}")
        print("=" * 49)
        print(f"Total time: {total_time:.2f}s")
        print(f"Speedup: {speedup:.1f}x")
        print("=" * 49)

    MPI.Finalize()


if __name__ == "__main__":
    main()
