#!/bin/bash

set -euo pipefail

job_id="${1:?usage: ysu_continuous_firebird_pull.sh JOB_ID [INITIAL_TRANSFER_PID]}"
initial_transfer_pid="${2:-}"
run_id="chembl34-1k-x1k-firebird-v6-4gpu"
firebird_host="hrant@46.70.194.14"
identity_file="/home/mbedrosian/.ssh/codex-keys/firebird_ed25519"
remote_run_root="/mnt/fs2/casf-chembl34/runs/${run_id}/spool/${run_id}"
destination_root="/mnt/weka/mbedrosian/firebird-artifacts/casf-chembl34/${run_id}"
transfer_command="/tmp/casf-tiered-inference-next/.venv/bin/casf-inference"
log_path="${destination_root}/continuous_pull.log"
pid_path="${destination_root}/continuous_pull.pid"
lock_path="${destination_root}/continuous_pull.lock"

mkdir -p "${destination_root}"
exec 9>"${lock_path}"
if ! flock -n 9; then
  echo "continuous pull supervisor already owns ${lock_path}" >&2
  exit 2
fi
printf '%s\n' "$$" >"${pid_path}"
trap 'rm -f -- "${pid_path}"' EXIT

log() {
  printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >>"${log_path}"
}

wait_interval() {
  local minutes="${1:?set minutes}"
  local count
  for ((count = 0; count < minutes; count++)); do
    sleep 60
  done
}

if [[ -n "${initial_transfer_pid}" ]]; then
  if [[ ! "${initial_transfer_pid}" =~ ^[1-9][0-9]*$ ]]; then
    log "invalid initial transfer pid: ${initial_transfer_pid}"
    exit 2
  fi
  log "waiting for initial transfer pid ${initial_transfer_pid}"
  while kill -0 "${initial_transfer_pid}" 2>/dev/null; do
    wait_interval 1
  done
fi

if [[ ! -x "${transfer_command}" ]]; then
  log "transfer command is missing or not executable: ${transfer_command}"
  exit 2
fi
if [[ ! -r "${identity_file}" ]]; then
  log "identity file is missing or unreadable: ${identity_file}"
  exit 2
fi

log "continuous pull supervisor started for Slurm job ${job_id}"
while true; do
  if "${transfer_command}" pull-firebird-shards \
    --host "${firebird_host}" \
    --remote-run-root "${remote_run_root}" \
    --destination-run-root "${destination_root}" \
    --identity-file "${identity_file}" >>"${log_path}" 2>&1; then
    log "validated transfer pass completed"
  else
    log "validated transfer pass failed; Firebird copies retained; retrying"
    wait_interval 2
    continue
  fi

  job_state="$(
    ssh -o BatchMode=yes -o IdentitiesOnly=yes -i "${identity_file}" \
      "${firebird_host}" \
      "sacct -X -j ${job_id} --format=State -n -P | head -n 1" \
      2>>"${log_path}" | cut -d'|' -f1 | tr -d '[:space:]'
  )"
  remote_shards="$(
    ssh -o BatchMode=yes -o IdentitiesOnly=yes -i "${identity_file}" \
      "${firebird_host}" \
      "root='${remote_run_root}/generated_dataset/shards'; test -d \"\${root}\" || exit 0; find \"\${root}\" -mindepth 1 -maxdepth 1 -type d -name 'shard_*' -exec test -f '{}/shard.json' ';' -print | wc -l" \
      2>>"${log_path}" | tr -d '[:space:]'
  )"
  log "job_state=${job_state:-unknown} remote_sealed_shards=${remote_shards:-unknown}"

  case "${job_state}" in
    RUNNING|PENDING|CONFIGURING|COMPLETING|REQUEUED|RESIZING|SUSPENDED)
      wait_interval 5
      ;;
    *)
      if [[ "${remote_shards}" == "0" ]]; then
        log "job is terminal and all remote sealed shards are drained"
        break
      fi
      wait_interval 1
      ;;
  esac
done
