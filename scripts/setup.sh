#!/bin/bash
set -eu
fail() { echo "$*" >&2; exit 1; }
[ "$#" -le 1 ] || fail "Usage: $0 [SSD_ROOT]"
checkout=$(cd "$(dirname "$0")/.." && pwd -P)
setting=$checkout/.cs680-ssd-root
if [ -L "$setting" ] || { [ -e "$setting" ] && [ ! -f "$setting" ]; }; then
    fail "Conflicting local setting: $setting"
fi
if [ "$#" -eq 1 ]; then
    root=$1
elif [ -f "$setting" ]; then
    IFS= read -r root < "$setting" || fail "Cannot read mount path from $setting"
else
    fail "First setup requires a storage root: $0 PATH_TO_STORAGE_ROOT"
fi
[ -d "$root" ] || fail "SSD root unavailable: $root. Local build and fixture tests work offline."
root=$(cd -- "$root" && pwd -P)
shared=$root/Repos/CS680_Project2_YOLOX
links=()
for name in docs results submission; do
    target=$shared/$name
    entry=$checkout/$name
    [ -d "$target" ] && [ -r "$target" ] && [ -x "$target" ] || fail "Missing or inaccessible shared directory: $target"
    if [ "$name" != docs ] && [ ! -w "$target" ]; then
        echo "Read-only output directory: $target. Saving $name requires write access." >&2
    fi
    if [ -e "$entry" ] || [ -L "$entry" ]; then
        [ "$entry" -ef "$target" ] || fail "Conflict: $entry must resolve to $target. Existing entry preserved."
    else
        links+=("$name")
    fi
done

# Finish preflight before creating any links. ln never replaces a conflicting file.
for name in ${links[@]+"${links[@]}"}; do
    ln -s "$shared/$name" "$checkout/$name"
done
if [ ! -f "$setting" ] || [ "$(cat "$setting")" != "$root" ]; then
    tmp=$(mktemp "$checkout/.cs680-ssd-root.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    printf '%s\n' "$root" > "$tmp"
    mv "$tmp" "$setting"
fi
printf 'Shared folders ready in %s\nDataset: %s\nModel directory: %s\n' "$checkout" "$root/Datasets/MIT_DriveSeg_Manual" "$root/Models/YOLOX"
