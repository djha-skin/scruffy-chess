#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
if [[ ( $# != 5 && $# != 6 ) || ! $2 =~ ^[0-9]+$ || ! $4 =~ ^[1-9][0-9]*$ || ! $5 =~ ^[0-9]+$ ]]; then
    echo "usage: $0 ARM_DIRECTORY SEED {lamarckian|evolution-only} SECONDS CPU [FORMAT2_SOURCE_CHECKPOINT]" >&2
    exit 2
fi
dir="$(realpath -m "$1")"
seed=$2 mode=$3 seconds=$4 cpu=$5
extra=()
case "$mode" in
    lamarckian) ;;
    evolution-only) extra+=(--evolution-only);;
    *) echo "invalid mode" >&2; exit 2;;
esac
if [[ -e "$dir" ]]; then
    echo "Refusing existing arm directory: $dir" >&2; exit 2
fi
mkdir -p "$dir"
if [[ $# = 6 ]]; then
    source=$(realpath "$6")
    test -s "$source"
    cp --reflink=auto --preserve=timestamps "$source" "$dir/source-format2.sexp"
    cmp -s "$source" "$dir/source-format2.sexp"
    chmod a-w "$dir/source-format2.sexp"
    (cd "$dir"; sha256sum source-format2.sexp >source.sha256)
    extra+=(--resume-from "$dir/source-format2.sexp" --final-audit)
fi
status() {
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$mode" "$seed" "$cpu" "$1" >"$dir/status.tsv.tmp"
    mv "$dir/status.tsv.tmp" "$dir/status.tsv"
}
trap 'rc=$?; if (( rc != 0 )); then status "failed:$rc"; fi' EXIT
status running
/usr/bin/time -f 'elapsed_seconds=%e user_seconds=%U system_seconds=%S peak_process_rss_kib=%M' \
    taskset -c "$cpu" nice -n 15 ./run.ros \
    --seed "$seed" --population 6 --generations 1000000 --max-plies 200 \
    --benchmark-every 50 --expanded-benchmark --seconds "$seconds" \
    --checkpoint "$dir/checkpoint.sexp" --stop-file "$dir/stop" "${extra[@]}" \
    >"$dir/train.log" 2>&1
test -s "$dir/checkpoint.sexp"
if [[ -e "$dir/stop" ]]; then status stopped; else status completed; fi
