#!/bin/bash
# Paper contour figures (3, 6, 7, A, B) with alternative KDE settings (code_auxiliary/kde_contour_variants.py),
# saved to figures/2026-12-09_kde_contour_variants/. Usage (from code_auxiliary/):
#   sbatch --job-name=kde_contour_variants jobs/job_kde_contour_variants.s
#SBATCH --qos=regular
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=/scratch/kstoreyf/muchisimocks/logs_v2/%x-%j.out
. ~/load_modules.sh
source /scicomp/builds/Rocky/8.7/Common/software/Anaconda3/2023.03-1/etc/profile.d/conda.sh
conda activate benv
source /home/kstoreyf/muchisimocks/code_auxiliary/env_v2.sh
python /home/kstoreyf/muchisimocks/code_auxiliary/kde_contour_variants.py
echo "Done $(date)"
