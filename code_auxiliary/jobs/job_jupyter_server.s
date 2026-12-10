#!/bin/bash
# Jupyter server on a compute node, to attach VSCodium notebooks to (login node caps users at 2 GiB).
# Usage: sbatch --job-name=jupyter_server code_auxiliary/jobs/job_jupyter_server.s
# Then: grep -m1 "http://hyperion" /scratch/kstoreyf/muchisimocks/logs_v2/jupyter_server-<jobid>.out
# and in VSCodium: Select Kernel -> Existing Jupyter Server -> paste that URL.
#SBATCH --qos=regular
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/kstoreyf/muchisimocks/logs_v2/%x-%j.out
. ~/load_modules.sh
source /scicomp/builds/Rocky/8.7/Common/software/Anaconda3/2023.03-1/etc/profile.d/conda.sh
conda activate benv
cd ~/muchisimocks
PORT=$(shuf -i 20000-29999 -n 1)
jupyter server --no-browser --ip=$(hostname) --port=$PORT
