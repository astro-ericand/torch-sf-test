#!/bin/sh
#SBATCH --job-name=torch
#SBATCH -n 6
#SBATCH --time=0-01:00:00

mpiexec --mca orte_base_help_aggregate 0 -n 1 python bridge_multiples.py

