#!/usr/bin/env bash
set -eu
directory="${1:-outputs/lora-comparison}"
if [[ ! -d "$directory" ]]; then
    echo "Usage: $0 [directory containing comparison videos]" >&2
    exit 1
fi
find "$directory" -type f -name '*_no_lora.mp4' -print0 |
while IFS= read -r -d '' first; do
    second="${first%_no_lora.mp4}_with_lora.mp4"
    if [[ -f "$second" ]]; then
        printf '%s\n' "$first" "$second"
    else
        printf 'Missing comparison for %s\n' "$first" >&2
    fi
done
