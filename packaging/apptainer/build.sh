#!/usr/bin/env bash
set -euo pipefail

repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
work=$(mkdir -p "${1:?supply a new build directory}" && cd "$1" && pwd)
revision=$(git -C "$repo" rev-parse HEAD)
[[ $(uname -sm) == "Linux x86_64" ]] || { echo "Requires Linux x86_64." >&2; exit 1; }
if [[ -n $(git -C "$repo" status --porcelain --untracked-files=no) ]] ||
    git -C "$repo" submodule status | grep -Eq '^[-+U]'; then
    echo "Use a clean checkout with the recorded submodule revisions." >&2
    exit 1
fi
lockfile=${2:+$(realpath "$2")}
cd "$work"
prefix="$work/build-env"
for item in "$prefix" source runtime.tar.gz; do
    [[ ! -e $item ]] || { echo "Build path already exists: $item" >&2; exit 1; }
done
# Build the recorded tree, including only tracked data in the wheel.
git clone --quiet --no-checkout --local "$repo" source
git -C source checkout --quiet --detach "$revision"
for module in extern/ParmEd extern/alchemlyb extern/rocklinc; do
    git clone --quiet --no-checkout --local "$repo/$module" "source/$module"
    git -C "source/$module" checkout --quiet --detach "$(git -C "$repo" rev-parse "HEAD:$module")"
done
source_dir="$work/source"
mamba=${MICROMAMBA_EXE:-micromamba}
python3 "$repo/packaging/apptainer/runtime-spec.py" > runtime.yml
"$mamba" create -y -p "$prefix" --override-channels -c conda-forge -f "${lockfile:-runtime.yml}"
"$mamba" list -p "$prefix" --explicit --md5 > conda-linux-64.explicit
# Replace the stock ParmEd distribution so conda-pack verifies the resulting prefix.
"$mamba" remove -y -p "$prefix" --force parmed
export PATH="$prefix/bin:$PATH"
python -m pip install --no-deps "$source_dir/extern/ParmEd" \
    "$source_dir/extern/alchemlyb" "$source_dir/extern/rocklinc" "$source_dir"
python -m pip check
python -m pip list --format=freeze > python-distributions.txt
mkdir -p "$prefix/share/batter-release"
cp conda-linux-64.explicit python-distributions.txt runtime.yml "$prefix/share/batter-release/"
git -C "$repo" submodule status > "$prefix/share/batter-release/submodules.txt"
echo "$revision" > "$prefix/share/batter-release/revision"
conda-pack -p "$prefix" --dest-prefix /opt/batter --format tar.gz --compress-level 1 --n-threads 4 -o runtime.tar.gz
image="batter-${revision:0:12}-linux-amd64.sif"
apptainer build --mksquashfs-args "-Xcompression-level 3" --build-arg "revision=$revision" "$image" "$repo/packaging/apptainer/batter.def"
apptainer test --cleanenv "$image"
sha256sum "$image" > "$image.sha256"
