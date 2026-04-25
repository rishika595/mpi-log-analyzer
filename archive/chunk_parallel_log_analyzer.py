#!/usr/bin/env python3
"""
Optimized Parallel Log Analyser (Block Chunks Static)
Uses MPI.Reduce for faster aggregation and keeps structure similar to base_log_analyzer.py
"""

from mpi4py import MPI
import os
import sys
import time
from collections import defaultdict
from base_log_analyzer import analyse_log_file

def merge_counts_list_to_dict(counts_list, levels):
    """Convert list back to dict with log levels as keys"""
    return {level: counts_list[i] for i, level in enumerate(levels)}

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    if len(sys.argv) < 2:
        if rank == 0:
            print("Usage: mpirun -np <N> python3 chunk_parallel_log_analyzer.py <log_directory>")
        sys.exit(1)
    
    log_dir = sys.argv[1]
    levels = ['DEBUG', 'INFO', 'WARN', 'ERROR']
    
    if rank == 0:
        if not os.path.isdir(log_dir):
            print(f"Error: {log_dir} is not a valid directory")
            sys.exit(1)
        log_files = [os.path.join(log_dir, f) for f in os.listdir(log_dir) if f.endswith('.log')]
        if not log_files:
            print(f"No .log files found in {log_dir}")
            sys.exit(1)
        print(f"Found {len(log_files)} log file(s) to analyse")
        print("Starting parallel analysis (Block Chunks)...")
        start_time = time.time()
    else:
        log_files = None
    
    # Broadcast log_files to all ranks
    log_files = comm.bcast(log_files, root=0)
    
    # Divide files into contiguous chunks
    n_files = len(log_files)
    chunk_size = n_files // size
    remainder = n_files % size
    
    start_idx = rank * chunk_size + min(rank, remainder)
    end_idx = start_idx + chunk_size + (1 if rank < remainder else 0)
    local_files = log_files[start_idx:end_idx]
    
    # Analyse assigned files
    local_counts = defaultdict(int)
    for f in local_files:
        counts = analyse_log_file(f)
        for level in levels:
            local_counts[level] += counts.get(level, 0)
    
    # Convert dict to list for MPI.Reduce
    local_counts_list = [local_counts[level] for level in levels]
    
    # Reduce to master
    total_counts_list = comm.reduce(local_counts_list, op=MPI.SUM, root=0)
    
    if rank == 0:
        end_time = time.time()
        total_counts = merge_counts_list_to_dict(total_counts_list, levels)
        
        print("\n" + "="*50)
        print("ANALYSIS RESULTS")
        print("="*50)
        for level in levels:
            print(f"{level}: {total_counts[level]}")
        print("="*50)
        total_time = end_time - start_time
        speedup = 19.35 / total_time  # Sequential time given
        print(f"Total time: {total_time:.2f}s")
        print(f"Speedup: {speedup:.1f}x")
        print("="*50)

if __name__ == "__main__":
    main()
