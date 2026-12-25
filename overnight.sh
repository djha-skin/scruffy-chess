#!/usr/bin/env bash
# This script deliberately starts no background processes itself.
# Run under a user systemd unit for cgroup memory limits and durable ownership.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
if [[ $# != 2 || ! $2 =~ ^[1-9][0-9]*$ ]]; then
    echo "usage: $0 RUN_DIRECTORY SECONDS_PER_ARM" >&2
    exit 2
fi
dir="$(realpath -m "$1")"
seconds="$2"
# Do not accidentally overwrite an existing experiment.
if [[ -e "$dir" ]]; then
    echo "Refusing existing experiment directory: $dir" >&2
    exit 2
fi
mkdir -p "$dir"
phase=setup
status() {
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$phase" "$1" >"$dir/status.tsv.tmp"
    mv "$dir/status.tsv.tmp" "$dir/status.tsv"
}
trap 'rc=$?; if (( rc != 0 )); then status "failed:$rc"; fi' EXIT
status running
for phase in lamarckian evolution-only; do
    status running
    extra=()
    if [[ "$phase" == evolution-only ]]; then extra=(--evolution-only); fi
    /usr/bin/time -f 'elapsed_seconds=%e peak_process_rss_kib=%M' \
        taskset -c "${SCRUFFY_CPU:-0}" nice -n 15 ./run.ros \
        --seed 77 --population 6 --generations 1000000 --max-plies 200 \
        --benchmark-every 50 --seconds "$seconds" \
        --checkpoint "$dir/$phase.sexp" "${extra[@]}" \
        >"$dir/$phase.log" 2>&1
    status completed
done
phase=all
status completed
