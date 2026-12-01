#!/bin/bash
set -eu
source_dir=$(cd "$(dirname "$0")/.." && pwd -P)
tmp=$(mktemp -d)
tmp=$(cd "$tmp" && pwd -P)
trap 'rm -rf "$tmp"' EXIT
root="$tmp/Mounted SSD"
shared="$root/Repos/CS680_Project2_YOLOX"
clone="$tmp/local checkout"
mkdir -p "$shared"/{docs,results,submission,scripts} "$clone/scripts"
cp "$source_dir/scripts/setup.sh" "$shared/scripts/"
cp "$source_dir/scripts/setup.sh" "$clone/scripts/"

"$shared/scripts/setup.sh" "$root"
"$shared/scripts/setup.sh"
for name in docs results submission; do
    [ ! -L "$shared/$name" ]
done

expect_failure() {
    if "$@" > "$tmp/log" 2>&1; then
        echo "Unexpected success: $*" >&2
        exit 1
    fi
}
setup="$clone/scripts/setup.sh"
expect_failure "$setup" "$tmp/offline"
grep -F "$tmp/offline" "$tmp/log"
mkdir "$clone/submission"
echo preserved > "$clone/submission/existing"
expect_failure "$setup" "$root"
grep -F "$clone/submission" "$tmp/log"
grep -Fx preserved "$clone/submission/existing"
[ ! -L "$clone/docs" ]
mv "$clone/submission" "$tmp/preserved"
ln -s "$tmp/missing" "$clone/results"
expect_failure "$setup" "$root"
[ "$(readlink "$clone/results")" = "$tmp/missing" ]
[ ! -L "$clone/docs" ]
unlink "$clone/results"

chmod a-w "$shared/results"
"$setup" "$root" > "$tmp/log" 2>&1
chmod u+w "$shared/results"
grep -F "Read-only output directory: $shared/results" "$tmp/log"
"$setup"
for name in docs results submission; do
    [ -L "$clone/$name" ] && [ "$clone/$name" -ef "$shared/$name" ] || exit 1
done
echo shared > "$clone/results/test-output"
grep -Fx shared "$shared/results/test-output"
