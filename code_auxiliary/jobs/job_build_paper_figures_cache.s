#!/bin/bash
# Build paper_figures_cache for notebooks/2026-11-22_paper_figures.ipynb (code_auxiliary/build_paper_figures_cache.py),
# then report per-figure peak memory when reading from cache. Usage (from code_auxiliary/):
#   sbatch --job-name=build_paper_figures_cache jobs/job_build_paper_figures_cache.s [--only fig4 figA ...]
#SBATCH --qos=regular
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=/scratch/kstoreyf/muchisimocks/logs_v2/%x-%j.out
. ~/load_modules.sh
source /scicomp/builds/Rocky/8.7/Common/software/Anaconda3/2023.03-1/etc/profile.d/conda.sh
conda activate benv
source /home/kstoreyf/muchisimocks/code_auxiliary/env_v2.sh
python /home/kstoreyf/muchisimocks/code_auxiliary/build_paper_figures_cache.py --build --read "$@"
echo "Done $(date)"
