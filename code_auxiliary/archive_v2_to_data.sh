#!/bin/bash
#
# Archive v2 products scratch -> /data (2026-12-01), via code/sync_scratch_to_data.sh.
# /data is read-only on compute nodes, so run on a login node:
#   nohup bash code_auxiliary/archive_v2_to_data.sh > /data/kstoreyf/muchisimocks/logs/archive_v2_<stamp>.log 2>&1 &
#
# Never uses --delete. Files on /data replaced by newer scratch versions (only in results/)
# are moved to results_old_2026-12-01/ (same relative paths) instead of being lost.
# After copying: dry-run re-check of every path (must transfer 0 files), plus a checksum
# (-c) dry-run for the new mock libraries, data_v2, and muchisimocks_lib_ood.

set -uo pipefail

SYNC="/home/kstoreyf/muchisimocks/code/sync_scratch_to_data.sh"
S=/scratch/kstoreyf/muchisimocks
D=/data/kstoreyf/muchisimocks
BACKUP_DIR="${D}/results_old_2026-12-01"
NICE=(nice -n 10 ionice -c2 -n7)

PATHS=(configs data muchisimocks_lib_ood results data_v2 results_v2
       muchisimocks_lib_coveragev2_p5_n1000 muchisimocks_lib_cvshamev2_p0_n1000
       logs_v2 nbexec)
CHECKSUM_PATHS=(muchisimocks_lib_coveragev2_p5_n1000 muchisimocks_lib_cvshamev2_p0_n1000
                data_v2 muchisimocks_lib_ood)

echo "### archive_v2_to_data start $(date -Is) on $(hostname)"
failed=()
for p in "${PATHS[@]}"; do
  extra=(--info=progress0)
  if [[ "${p}" == results ]]; then
    extra+=(--backup "--backup-dir=${BACKUP_DIR}" --itemize-changes)
  fi
  echo "### copy ${p}  $(date -Is)"
  "${NICE[@]}" bash "${SYNC}" --path "${p}" -- "${extra[@]}" || failed+=("${p}")
done

echo "### verify (size+mtime dry-run; expect 0 files)  $(date -Is)"
for p in "${PATHS[@]}"; do
  excl=()
  [[ "${p}" == data ]] && excl=(--exclude=noise_fields/)
  n=$("${NICE[@]}" rsync -a -n -i "${excl[@]}" "${S}/${p}/" "${D}/${p}/" | grep -c '^>f')
  echo "VERIFY ${p}: files_differing=${n}"
done

echo "### verify (checksum dry-run; expect 0 files)  $(date -Is)"
for p in "${CHECKSUM_PATHS[@]}"; do
  n=$("${NICE[@]}" rsync -a -n -i -c "${S}/${p}/" "${D}/${p}/" | grep -c '^>f')
  echo "CHECKSUM ${p}: files_differing=${n}"
done

echo "### failed copies: ${failed[*]:-none}"
echo "### archive_v2_to_data done $(date -Is)"
