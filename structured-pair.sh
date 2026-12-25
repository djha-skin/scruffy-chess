#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
[[ $# = 4 ]] || exit 2
base="$1" seed="$2" cpu="$3" seconds="$4"
modes=(lamarckian conventional)
[[ "$seed" = 101 ]] && modes=(conventional lamarckian)
phase=setup
for mode in "${modes[@]}"; do
    d="$base/$seed-$mode"
    [[ ! -e "$d" ]] || exit 2
    mkdir -p "$d"
    status() { printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$mode" "$seed" "$cpu" "$1" >"$d/status.tsv.tmp"; mv "$d/status.tsv.tmp" "$d/status.tsv"; }
    trap 'rc=$?; if (( rc != 0 )); then status "failed:$rc"; fi' EXIT
    status running
    extra=()
    [[ $mode = conventional ]] && extra+=(--conventional)
    /usr/bin/time -f 'elapsed_seconds=%e user_seconds=%U system_seconds=%S peak_process_rss_kib=%M' taskset -c "$cpu" nice -n 15 ./run.ros --population 4 --seed "$seed" --generations 1000000 --max-plies 160 --benchmark-every 25 --expanded-benchmark --seconds "$seconds" --final-audit --checkpoint "$d/checkpoint.sexp" --stop-file "$d/stop" "${extra[@]}" >"$d/train.log" 2>&1
    test -s "$d/checkpoint.sexp"
    if [[ -e "$d/stop" || -e "$base/stop" ]]; then status stopped; exit 0; else status completed; fi
done
