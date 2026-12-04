#!/bin/bash
# usage: tools/setup/export_lists.sh [--port DIR] OUT
# Writes the recipe lists that tools/setup.sh --lists reads, taken from a workspace whose build/ already holds the
# overlays and the world tier (default: this checkout). The lists are shader names and pipeline descriptions recorded
# from runs of the game: game-derived, so they are written outside the repository and never committed by this script.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
port="$(cd "$here/../.." && pwd)"
if [ "${1:-}" = "--port" ]; then port="$(cd "$2" && pwd)"; shift 2; fi
out="${1:?usage: export_lists.sh [--port DIR] OUT}"
b="$port/build"
mkdir -p "$out"

rows() { grep -v '^#' "$1" | cut -f1; }
need() { [ -f "$1" ] || { echo "export_lists: missing $1" >&2; exit 1; }; }

need "$b/mspeed-x86_64/overlay.tsv"
rows "$b/mspeed-x86_64/overlay.tsv" >"$out/mspeed.names"
need "$b/expo-x86_64/rectvs/manifest.tsv"
rows "$b/expo-x86_64/rectvs/manifest.tsv" >"$out/rectvs.names"
need "$b/gpass-x86_64/mop/overlay.tsv"
rows "$b/gpass-x86_64/mop/overlay.tsv" >"$out/mop.names"
need "$b/tmem-x86_64/overlay.tsv"
grep -v '^#' "$b/tmem-x86_64/overlay.tsv" | awk -F'\t' '$9 ~ /merge_typed_reads/ {print $1}' >"$out/tmem-merge.names"
grep -v '^#' "$b/tmem-x86_64/overlay.tsv" | awk -F'\t' '$9 ~ /loop_cap/ {print $1}' >"$out/tmem-loopcap.names"
need "$b/mcc-x86_64/overlay.tsv"
rows "$b/mcc-x86_64/overlay.tsv" >"$out/mcc.names"
need "$b/d3d12_metal-msl-overrides/manifest.tsv"
grep -v '^#' "$b/d3d12_metal-msl-overrides/manifest.tsv" | awk -F'\t' '$11 == "split64" {print $1}' >"$out/overrides-split.names"
grep -v '^#' "$b/d3d12_metal-msl-overrides/manifest.tsv" | awk -F'\t' '$11 != "split64" {print $1}' >"$out/overrides-pack.names"
need "$b/uintps-x86_64/overlay.tsv"
grep -v '^#' "$b/uintps-x86_64/overlay.tsv" | awk -F'\t' '$3 == "ps" {print $1}' >"$out/uintps.names"
grep -v '^#' "$b/uintps-x86_64/overlay.tsv" | awk -F'\t' '$3 != "ps" && $1 !~ /^fspx\// {print $1}' >"$out/uintps-also.names"
grep -v '^#' "$b/uintps-x86_64/overlay.tsv" | awk -F'\t' '$1 ~ /^fspx\// {print $1}' >"$out/uintps-fspx.names"
need "$b/wired2-x86_64/psni/overlay.tsv"
rows "$b/wired2-x86_64/psni/overlay.tsv" >"$out/psni.names"
need "$b/wired2-x86_64/csov/overlay.tsv"
need "$b/wired2-x86_64/cssc/overlay.tsv"
rows "$b/wired2-x86_64/cssc/overlay.tsv" >"$out/csov-merge.names"
rows "$b/wired2-x86_64/csov/overlay.tsv" | grep -vxFf "$out/csov-merge.names" >"$out/csov-int.names"
need "$b/sstruct-x86_64/mesh/overlay.tsv"
grep -v '^#' "$b/sstruct-x86_64/mesh/overlay.tsv" | awk -F'\t' '$5 ~ /\/ms-fold\// {print $1}' >"$out/sstruct-fold.names"
grep -v '^#' "$b/sstruct-x86_64/mesh/overlay.tsv" | awk -F'\t' '$5 ~ /\/ms-ft\// {print $1}' >"$out/sstruct-ft.names"
need "$b/speckle-x86_64/a64/overlay.tsv"
rows "$b/speckle-x86_64/a64/overlay.tsv" >"$out/a64.names"
need "$b/stencil-x86_64/ednk/overlay.tsv"
rows "$b/stencil-x86_64/ednk/overlay.tsv" >"$out/ednk.names"
need "$b/pc7/arch-world/pcache-tier.txt"
cp "$b/pc7/arch-world/pcache-tier.txt" "$out/world-tier.txt"

defaults="$port/d3d12_metal/tools/default_overlays.txt"
extra=()
while read -r kind path; do
    [ "$kind" = tier ] || continue
    case "$path" in /*) t="$path" ;; *) t="$port/$path" ;; esac
    [ "$t/pcache-tier.txt" = "$b/pc7/arch-world/pcache-tier.txt" ] && continue
    [ -f "$t/pcache-tier.txt" ] && extra+=("$t/pcache-tier.txt")
done <"$defaults"
if [ "${#extra[@]}" -gt 0 ]; then
    { grep '^#' "$out/world-tier.txt" | head -2
      awk -F'\t' 'NR == FNR {if ($0 !~ /^#/) seen[$1] = 1; next} $0 !~ /^#/ && NF >= 5 && !($1 in seen) {seen[$1] = 1; print}' \
          "$out/world-tier.txt" "${extra[@]}"
    } >"$out/tier-extra.txt"
else
    rm -f "$out/tier-extra.txt"
fi

cat >"$out/README.txt" <<'EOF'
Recipe lists for tools/setup.sh --lists (game-derived: shader names and pipeline descriptions; do not publish
without deciding to).
  mspeed.names           mesh + pixel shaders rebuilt with the mesh-speed passes (shaderc_msl/tools/mspeed_overlay.py)
  rectvs.names           rect-list vertex shaders given their MSL (d3d12_metal/tools/rect_vs.py)
  mop.names              hot G-buffer mesh rows rebuilt with private outputs (mesh_out_private.py --force)
  tmem-merge.names       compute kernels rebuilt with merge_typed_reads (tmem_overlay.py --merge)
  tmem-loopcap.names     compute kernels rebuilt with loop_cap 16384 (tmem_overlay.py --loop-cap)
  mcc.names              hw-route mesh rows with private outputs (mesh_out_private.py --list; --scan finds the same set)
  overrides-pack.names   mesh rows packed under the threadgroup limit (mesh_tg_pack.py)
  overrides-split.names  mesh rows rebuilt through the meshlet split (mesh_tg_pack.py --split)
  uintps.names           pixel shaders with integer-output variants (output_variants.py build --names)
  uintps-also.names      compute kernels rebuilt with batch options in the same overlay (--also)
  uintps-fspx.names      FSR4 programs the store lacks (rows only when the corpus has them)
  psni.names             pixel shaders with the bindless probe out of line (wired2_rebuild.py, hash_noinline)
  csov-int.names         compute kernels with integer helpers out of line (int_helpers_noinline)
  csov-merge.names       compute kernels with int_helpers_noinline + merge_typed_reads
  sstruct-fold.names     mesh shaders through the translator fork, --fold-waterfalls
  sstruct-ft.names       mesh shaders through the translator fork, --fold-waterfalls --barrier-tail
  a64.names              64-bit image atomics (fork --image-atomic64, speckle_msl.py --atomic64)
  ednk.names             early-fragment-test pixel shaders without KILL_ENABLE (speckle_msl.py --early-depth)
  world-tier.txt         the world pipeline list (prepare_shaders --manifest) for the pipeline tier
  tier-extra.txt         pipelines the other tiers of the defaults manifest hold that world-tier.txt lacks (read by the
                         stages that pick pipelines from the world list; absent when there are none)
EOF
wc -l "$out"/*.names "$out/world-tier.txt" $( [ -f "$out/tier-extra.txt" ] && echo "$out/tier-extra.txt" ) | sed 's/^/  /'
echo "lists written to $out"
