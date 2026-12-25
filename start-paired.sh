#!/usr/bin/env bash
# Explicit launcher: invoke only when ready for six CPU-bound experiments.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
if [[ ( $# != 3 && $# != 4 ) || ! $1 =~ ^[a-z0-9-]+$ || ! $3 =~ ^[1-9][0-9]*$ ]]; then
    echo "usage: $0 UNIT_PREFIX RUN_DIRECTORY SECONDS_PER_ARM [COMPLETED_PREVIOUS_RUN_DIRECTORY]" >&2
    exit 2
fi
prefix="$1" base="$(realpath -m "$2")" seconds="$3"
if [[ -e "$base" ]]; then echo "Refusing existing run directory" >&2; exit 2; fi
available_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
if (( available_kib < 1800 * 1024 )); then
    echo "Less than 1.8 GiB available; refusing six concurrent arms." >&2; exit 2
fi
for cpu in {0..5}; do taskset -c "$cpu" true; done
previous=""
if [[ $# = 4 ]]; then
    previous="$(realpath "$4")"
    for seed in 77 101 203; do
        for mode in lamarckian evolution-only; do
            prior="$previous/$seed-$mode"
            test -s "$prior/checkpoint.sexp"
            [[ "$(cut -f5 "$prior/status.tsv")" = completed ]] || {
                echo "Previous arm incomplete: $seed-$mode" >&2; exit 2; }
        done
    done
fi
mkdir -p "$base"
cpu=0
for seed in 77 101 203; do
    for mode in lamarckian evolution-only; do
        unit="$prefix-$seed-$mode"
        path="$base/$seed-$mode"
        extra=()
        if [[ -n "$previous" ]]; then
            extra+=("$previous/$seed-$mode/checkpoint.sexp")
        fi
        systemd-run --user --unit="$unit" \
            --property=MemoryHigh=192M --property=MemoryMax=256M \
            --property=MemorySwapMax=0 --property=CPUQuota=100% \
            --property=Nice=15 --working-directory="$PWD" \
            "$PWD/arm.sh" "$path" "$seed" "$mode" "$seconds" "$cpu" "${extra[@]}"
        printf '%s\t%s\t%s\t%s\n' "$unit" "$path" "$seed" "$cpu" >>"$base/units.tsv"
        ((cpu+=1))
    done
done
