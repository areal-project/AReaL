#!/usr/bin/env bash
# Apply the recipe patches to a fresh, isolated installation.
set -euo pipefail
if [[ $# != 3 || ( $1 != --check && $1 != --apply ) ]]; then
    echo "Usage: $0 --check|--apply SITE_PACKAGES SGLANG_CHECKOUT" >&2
    exit 2
fi
patches=$(cd "$(dirname "$0")/../runtime" && pwd -P)
site=$(cd "$2" && pwd -P)
sglang=$(cd "$3" && pwd -P)
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
# Bridge TP4 must be checked against the result of the base Bridge patch.
apply_stack() {
    local target=$1 patch
    shift
    for patch in "$@"; do
        git -C "$target" apply --check "$patches/$patch"
        git -C "$target" apply "$patches/$patch"
    done
}
layers=(awex-aeec8a8.patch mcore-bridge-1.7.2.patch mcore-bridge-1.7.2-tp4.patch megatron-core-0.19.0.patch)
image=sglang-b69214f3-image.patch
# Test the entire sequence against private copies before touching either installation.
for patch in "${layers[@]}" "$image"; do
    from=$site
    if [[ $patch == "$image" ]]; then from=$sglang; fi
    while read -r rel; do
        mkdir -p "$stage/$(dirname "$rel")"
        cp "$from/$rel" "$stage/$rel"
    done < <(sed -n 's|^--- a/||p' "$patches/$patch")
done
apply_stack "$stage" "${layers[@]}" "$image"
if [[ $1 == --apply ]]; then
    apply_stack "$site" "${layers[@]}"
    apply_stack "$sglang" "$image"
fi
