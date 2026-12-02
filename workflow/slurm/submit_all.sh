#!/usr/bin/env bash
# Submit every stage as a SLURM job, each waiting for the previous one. Run from the repo root
# with bash (not sbatch). Set PARTITION (and optionally ACCOUNT, EXCLUDE) for your cluster;
# FROM=04 starts from stage 04. Logs: logs/slurm/<stage>_<jobid>.out
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${PARTITION:?set PARTITION to a SLURM partition}"
FROM="${FROM:-00}"
mkdir -p logs/slurm
# stage : cpus : memory : time
STAGES="00_download:4:8G:24:00:00 01_nwb_to_npz:32:64G:12:00:00 02_ramp_qc:32:32G:02:00:00
03_best_ramp:32:32G:01:00:00 04_features:32:64G:04:00:00 04b_passive:32:64G:01:00:00 05_clustering:16:64G:06:00:00
06_nss:32:32G:04:00:00 07_rna:16:96G:04:00:00 08_analysis:16:128G:12:00:00 09_figures:4:32G:01:00:00"
dep=""
for s in $STAGES; do
  IFS=: read -r name cpus mem hh mm ss <<< "$s"
  [[ "${name:0:2}" < "$FROM" ]] && continue
  jid=$(sbatch --parsable -p "$PARTITION" ${ACCOUNT:+-A $ACCOUNT} ${EXCLUDE:+--exclude=$EXCLUDE} \
        --job-name="alps_$name" --cpus-per-task="$cpus" --mem="$mem" --time="$hh:$mm:$ss" \
        --output="logs/slurm/${name}_%j.out" ${dep:+--dependency=afterok:$dep} \
        --export=ALL,STAGE="$name" workflow/slurm/stage.sbatch)
  echo "$name -> $jid"
  dep="$jid"
done
