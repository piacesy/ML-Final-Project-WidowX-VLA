# Run with bash from a fresh clone. Reuses only the expected revisions.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ML_WORKSPACE"
UV="${UV_BIN:-uv}"
test -n "$(command -v "$UV")" || { echo 'Install uv or set UV_BIN' >&2; exit 1; }
mkdir -p uvs/pythons final_pj/third_party data checkpoints
PROJECT="$ML_WORKSPACE/final_pj"
OPENVLA="$PROJECT/third_party/openvla"

checkout_source() {
    local folder="$1" url="$2" revision="$3"
    if [[ ! -e "$folder" ]]; then
        git -c http.proxy= clone --no-checkout "$url" "$folder"
        git -C "$folder" checkout --detach "$revision"
    fi
    [[ "$(git -C "$folder" rev-parse HEAD)" == "$revision" ]] || {
        echo "Unexpected revision at $folder" >&2
        exit 1
    }
}

ensure_patch() {
    local folder="$1" patch="$2"
    if git -C "$folder" apply --check "$patch" 2>&1; then
        git -C "$folder" apply "$patch"
    else
        git -C "$folder" apply --reverse --check "$patch"
        echo "Already applied $(basename "$patch")"
    fi
}

checkout_source "$INTACT_ROOT" https://github.com/ai4ce/INT-ACT.git 66ae3ed4719c68cb2f3f22868015a7a171b04e1f
checkout_source "$OPENVLA" https://github.com/openvla/openvla.git c8f03f48af692657d3060c19588038c7220e9af9
for spec in 'lerobot 35f6e02315dcb3fa25f3a740478265c6c793a95e' \
            'SimplerEnv fea52fbb9e0da8a2e4e7e5a155b8e5b7f9dd5b87' \
            'ManiSkill2_real2sim eeb04c788feafdf08f4565bcda34370e5a555325'; do
    read -r name revision <<< "$spec"
    path="third_party/$name"
    if [[ ! -e "$INTACT_ROOT/$path/.git" ]]; then
        git -C "$INTACT_ROOT" -c http.proxy= submodule update --init -- "$path"
        git -C "$INTACT_ROOT/$path" checkout --detach "$revision"
    fi
    [[ "$(git -C "$INTACT_ROOT/$path" rev-parse HEAD)" == "$revision" ]]
done
ensure_patch "$INTACT_ROOT" "$PROJECT/patches/intact.patch"
ensure_patch "$INTACT_ROOT/third_party/lerobot" "$PROJECT/patches/lerobot.patch"
"$UV" python install 3.10.12
interpreter=$("$UV" python find --managed-python 3.10.12)
[[ "$interpreter" == "$UV_PYTHON_INSTALL_DIR/"* ]] || { echo 'Unexpected Python install directory' >&2; exit 1; }
for kind in train sim openvla; do
    venv="$ML_WORKSPACE/uvs/final-pj-$kind/.venv"
    if [[ ! -e "$venv" ]]; then
        "$UV" venv "$venv" --python "$interpreter"
    fi
    py="$venv/bin/python"
    "$py" -c 'import os,sys; from pathlib import Path; assert sys.version_info[:3] == (3,10,12) and Path(sys.base_prefix).resolve().is_relative_to(Path(os.environ["UV_PYTHON_INSTALL_DIR"]).resolve())'
    # Snapshots already pin transitive packages. Install editable sources separately.
    "$UV" pip install --python "$py" --no-deps -r "$PROJECT/requirements/$kind.txt"
    editables=(-e "$INTACT_ROOT/packages/policy-server-client")
    case "$kind" in
        train) editables+=(-e "$INTACT_ROOT/third_party/lerobot" -e "$INTACT_ROOT") ;;
        sim) editables+=(-e "$INTACT_ROOT/third_party/lerobot" -e "$INTACT_ROOT/third_party/SimplerEnv" -e "$INTACT_ROOT/third_party/ManiSkill2_real2sim") ;;
        openvla) editables+=(-e "$OPENVLA") ;;
    esac
    "$UV" pip install --python "$py" --no-deps "${editables[@]}"
done
if [[ ! -e "$MS2_REAL2SIM_ASSET_DIR" ]]; then
    cp -a "$INTACT_ROOT/third_party/ManiSkill2_real2sim/data" "$MS2_REAL2SIM_ASSET_DIR"
fi
echo 'Sources and Python environments prepared. Check NVIDIA and Vulkan on the evaluation host.'
