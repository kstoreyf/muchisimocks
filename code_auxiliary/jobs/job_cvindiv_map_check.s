#!/bin/bash
# Posterior peak vs marginal mean on the CV-indiv mocks (code_auxiliary/cvindiv_map_check.py).
#   cd code_auxiliary && sbatch --job-name=cvindiv_map jobs/job_cvindiv_map_check.s
#SBATCH --qos=regular
#SBATCH --job-name=cvindiv_map
#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --mem=80G
#SBATCH --output=/scratch/kstoreyf/muchisimocks/logs_v2/%x-%j.out

echo "$(date) | job ${SLURM_JOB_ID} node ${SLURMD_NODENAME}"
. ~/load_modules.sh
source /scicomp/builds/Rocky/8.7/Common/software/Anaconda3/2023.03-1/etc/profile.d/conda.sh
conda activate benv
source /home/kstoreyf/muchisimocks/code_auxiliary/env_v2.sh
cd /home/kstoreyf/muchisimocks
python code_auxiliary/cvindiv_map_check.py "$@" || exit 1
echo "Done $(date)"
