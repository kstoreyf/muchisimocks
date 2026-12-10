#!/bin/bash
# Execute notebooks/2026-11-22_paper_figures.ipynb top to bottom on a compute node (saves the figures as the notebook
# does). Runs on a snapshot; the executed notebook replaces the original atomically at the end, but only if the original
# was not edited meanwhile (else it is left as <name>.executed-<jobid>.ipynb). Usage (from code_auxiliary/):
#   sbatch --job-name=run_paper_figures_nb jobs/job_run_paper_figures_nb.s
#SBATCH --qos=regular
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/scratch/kstoreyf/muchisimocks/logs_v2/%x-%j.out
. ~/load_modules.sh
source /scicomp/builds/Rocky/8.7/Common/software/Anaconda3/2023.03-1/etc/profile.d/conda.sh
conda activate benv
source /home/kstoreyf/muchisimocks/code_auxiliary/env_v2.sh
set -e
NB_DIR=/home/kstoreyf/muchisimocks/notebooks
NB=2026-11-22_paper_figures.ipynb
cd $NB_DIR
SUM0=$(md5sum $NB | cut -d' ' -f1)
SNAP=.${NB%.ipynb}.snapshot-$SLURM_JOB_ID.ipynb
OUT=.${NB%.ipynb}.executed-$SLURM_JOB_ID.ipynb
cp $NB $SNAP
echo "Start $(date)"
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
    --output $OUT $SNAP
rm -f $SNAP
if [ "$(md5sum $NB | cut -d' ' -f1)" == "$SUM0" ]; then
    mv -f $OUT $NB
    echo "Replaced $NB_DIR/$NB with the executed notebook"
else
    mv -f $OUT ${NB%.ipynb}.executed-$SLURM_JOB_ID.ipynb
    echo "WARNING: $NB changed during the run; executed copy left at $NB_DIR/${NB%.ipynb}.executed-$SLURM_JOB_ID.ipynb"
fi
echo "Done $(date)"
