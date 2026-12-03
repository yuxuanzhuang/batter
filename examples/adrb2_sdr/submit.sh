#!/usr/bin/env bash
# Run inside the staged pilot directory. Each invocation submits one manager.
set -euo pipefail

case ${1:-} in
    equil) phase=--only-equil ;;
    pilot) phase=--full ;;
    *) echo "Usage: $0 {equil|pilot} [partition-list]" >&2; exit 2 ;;
esac
if (( $# > 2 )); then
    echo "Expected one phase and at most one partition list." >&2
    exit 2
fi

sha256sum -c inputs.sha256
exec batter run adrb2_sdr_pilot.yaml --no-dry-run "$phase" \
    --run-id g1i-pilot --slurm-submit --partition "${2:-rondror,owners}"
