#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
[[ $# = 3 && $1 =~ ^[a-z0-9-]+$ && $3 =~ ^[1-9][0-9]*$ ]] || exit 2
prefix="$1" base="$(realpath -m "$2")" seconds="$3"
[[ ! -e "$base" ]] || exit 2
available=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
(( available >= 1300*1024 )) || { echo "Insufficient available RAM"; exit 2; }
test "$(cat /sys/class/power_supply/AC/online)" = 1
mkdir -p "$base"
cpu=3
for seed in 77 101 203; do
    unit="$prefix-$seed"
    for mode in lamarckian conventional; do printf '%s\t%s\t%s\t%s\n' "$unit" "$base/$seed-$mode" "$seed" "$cpu" >>"$base/units.tsv"; done
    systemd-run --user --unit="$unit" --property=MemoryHigh=192M --property=MemoryMax=256M --property=MemorySwapMax=0 --property=CPUQuota=100% --property=Nice=15 --working-directory="$PWD" "$PWD/structured-pair.sh" "$base" "$seed" "$cpu" "$seconds"
    ((cpu+=1))
done
