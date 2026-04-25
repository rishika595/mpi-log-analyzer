#!/usr/bin/env python3
"""
Sequential baseline for the MPI log analyzer.
"""

from collections import defaultdict
import os
import sys
import time


def analyze_log_file(file_path):
    """Count log levels in a single file."""
    counts = defaultdict(int)

    try:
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
    except OSError as exc:
        print(f"Error reading {file_path}: {exc}")

    return counts


def merge_counts(total_counts, partial_counts):
    """Merge one partial result into the running aggregate."""
    for level, count in partial_counts.items():
        total_counts[level] += count


def main():
    if len(sys.argv) < 2:
        print("Usage: python benchmarks/sequential_analyzer.py <log_directory>")
        sys.exit(1)

    log_dir = sys.argv[1]
    if not os.path.isdir(log_dir):
        print(f"Error: {log_dir} is not a valid directory")
        sys.exit(1)

    log_files = [
        os.path.join(log_dir, file_name)
        for file_name in os.listdir(log_dir)
        if file_name.endswith(".log")
    ]

    if not log_files:
        print(f"No .log files found in {log_dir}")
        sys.exit(1)

    print(f"Found {len(log_files)} log file(s) to analyze")
    print("Starting sequential analysis...")

    start_time = time.time()
    total_counts = defaultdict(int)

    for log_file in log_files:
        merge_counts(total_counts, analyze_log_file(log_file))

    total_time = time.time() - start_time

    print("=================================================")
    print("ANALYSIS RESULTS")
    print("=================================================")
    for level in sorted(total_counts.keys()):
        print(f"{level}: {total_counts[level]}")
    print("=================================================")
    print(f"Total time: {total_time:.2f}s")
    print("=================================================")


if __name__ == "__main__":
    main()
