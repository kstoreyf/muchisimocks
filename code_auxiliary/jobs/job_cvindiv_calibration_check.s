#!/bin/bash
# Calibration of the 1000 CV-indiv posteriors at the SHAMe point (code_auxiliary/cvindiv_calibration_check.py).
#   cd code_auxiliary && sbatch --job-name=cvindiv_calib jobs/job_cvindiv_calibration_check.s
#SBATCH --qos=regular
#SBATCH --job-name=cvindiv_calib
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --ntasks=1
#SBATCH --mem=80G
#SBATCH --output=/scratch/kstoreyf/muchisimocks/logs_v2/%x-%j.out

echo "$(date) | job ${SLURM_JOB_ID} node ${SLURMD_NODENAME}"
. ~/load_modules.sh
source /scicomp/builds/Rocky/8.7/Common/software/Anaconda3/2023.03-1/etc/profile.d/conda.sh
conda activate benv
source /home/kstoreyf/muchisimocks/code_auxiliary/env_v2.sh
cd /home/kstoreyf/muchisimocks
python code_auxiliary/cvindiv_calibration_check.py "$@" || exit 1
echo "Done $(date)"
