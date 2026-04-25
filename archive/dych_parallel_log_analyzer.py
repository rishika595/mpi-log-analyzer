#!/usr/bin/env python3
"""
Dynamic Chunked Master-Worker Parallel Log Analyser
Sends multiple files at a time to reduce MPI overhead.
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

    sequential_time = 19.35  # baseline sequential runtime
    chunk_size = 10  # number of files sent per request

    if len(sys.argv) < 2:
        if rank == 0:
            print("Usage: mpirun -np <N> python3 dyn_chunked_log_analyzer.py <log_directory>")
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
        total_counts = defaultdict(int)

        # Single process fallback
        if size == 1:
            for f in log_files:
                counts = analyse_log_file(f)
                merge_counts(total_counts, counts)
        else:
            file_index = 0
            num_workers_done = 0

            while num_workers_done < size - 1:
                # Receive request from any worker
                status = MPI.Status()
                comm.recv(source=MPI.ANY_SOURCE, tag=0, status=status)
                worker_rank = status.Get_source()

                if file_index < len(log_files):
                    # Prepare next chunk of files
                    chunk = log_files[file_index : file_index + chunk_size]
                    comm.send(chunk, dest=worker_rank, tag=1)
                    file_index += len(chunk)
                else:
                    # No more files, tell worker to stop
                    comm.send(None, dest=worker_rank, tag=2)
                    num_workers_done += 1

                # Check for incoming results
                while comm.Iprobe(source=MPI.ANY_SOURCE, tag=3):
                    counts = comm.recv(source=MPI.ANY_SOURCE, tag=3)
                    merge_counts(total_counts, counts)

        end_time = time.time()
        parallel_time = end_time - start_time
        speedup = sequential_time / parallel_time

        # Print results
        print("=================================================")
        print("ANALYSIS RESULTS")
        print("=================================================")
        for level in sorted(total_counts.keys()):
            print(f"{level}: {total_counts[level]}")
        print("=================================================")
        print(f"Total time: {parallel_time:.2f}s")
        print(f"Speedup: {speedup:.1f}x")
        print("=================================================")

    else:
        # -------------------------------
        # WORKER PROCESS
        # -------------------------------
        local_counts = defaultdict(int)
        while True:
            # Request work from master
            comm.send(None, dest=0, tag=0)
            chunk = comm.recv(source=0, tag=MPI.ANY_TAG, status=MPI.Status())
            tag = MPI.Status().Get_tag()

            if tag == 2 or chunk is None:
                # Master says done
                if local_counts:
                    comm.send(local_counts, dest=0, tag=3)
                break

            # Analyse all files in the chunk
            for f in chunk:
                counts = analyse_log_file(f)
                merge_counts(local_counts, counts)

            # Send partial results
            comm.send(local_counts, dest=0, tag=3)
            local_counts = defaultdict(int)

    MPI.Finalize()

if __name__ == "__main__":
    main()
