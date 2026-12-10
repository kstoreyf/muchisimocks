#!/bin/bash
# Trial KDE settings for the paper contour figures (code_auxiliary/contour_kde_factor_test.py). From code_auxiliary/:
#   sbatch --job-name=contour_kde_factor_test jobs/job_contour_kde_factor_test.s
#SBATCH --qos=regular
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=/scratch/kstoreyf/muchisimocks/logs_v2/%x-%j.out
. ~/load_modules.sh
source /scicomp/builds/Rocky/8.7/Common/software/Anaconda3/2023.03-1/etc/profile.d/conda.sh
conda activate benv
source /home/kstoreyf/muchisimocks/code_auxiliary/env_v2.sh
python /home/kstoreyf/muchisimocks/code_auxiliary/contour_kde_factor_test.py
echo "Done $(date)"
