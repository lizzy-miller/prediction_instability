"""
paths.py — centralized directory configuration.

Set the BASE environment variable to point to your project root, or
pass --base_dir on the command line in each script.

Usage in scripts:
    from paths import BASE, data_dir, results_dir, plots_dir, tables_dir

Or override at runtime:
    BASE_DIR=/path/to/project python run_experiment.py ...
"""

import os

# Resolve base directory: env var > default (repo root)
BASE = os.environ.get("BASE_DIR", os.path.dirname(os.path.abspath(__file__)))

def data_dir(*parts):
    return os.path.join(BASE, "data", *parts)

def results_dir(*parts):
    return os.path.join(BASE, "results", *parts)

def plots_dir(*parts):
    return os.path.join(BASE, "plots", *parts)

def tables_dir(*parts):
    return os.path.join(BASE, "tables", *parts)
