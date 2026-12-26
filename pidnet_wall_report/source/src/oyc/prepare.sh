#!/usr/bin/env bash
# Run only on a fresh AutoDL workspace. Existing files are preserved and checked.
set -euo pipefail
cd "$(dirname "$0")"
[[ -d .venv ]] || "${PYTHON:-/root/miniconda3/bin/python}" -m venv .venv
py=.venv/bin/python
"$py" -m pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
"$py" -m pip install --no-cache-dir -r requirements.txt -i "${PIP_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
mkdir -p data weights/segformer-b0
if [[ -z "${CITYSCAPES:-}" ]]; then
    source_dir="${CITY_ZIPS:-/root/autodl-pub/cityscapes}"
    unzip -qn "$source_dir/gtFine_trainvaltest.zip" 'gtFine/train/*/*_gtFine_labelIds.png' 'gtFine/val/*/*_gtFine_labelIds.png' -d data
    unzip -qn "$source_dir/leftImg8bit_trainvaltest.zip" 'leftImg8bit/train/*' 'leftImg8bit/val/*' -d data
fi
fetch() {
    [[ ! -s "$2" ]] || return 0
    curl --retry 3 --connect-timeout 15 -fLsS "$1" -o "$2.part"
    mv -n "$2.part" "$2"
}
pid=weights/PIDNet_S_Cityscapes_val.pt
fetch 'https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/pidnet/v2/PIDNet_S_Cityscapes_val.pt' "$pid"
for f in config.json preprocessor_config.json pytorch_model.bin; do
    fetch "${HF_ENDPOINT:-https://huggingface.co}/nvidia/segformer-b0-finetuned-cityscapes-1024-1024/resolve/main/$f" "weights/segformer-b0/$f"
done
echo "b51aa935bdb64a0779d776f38267fd49f7cce59413910abbbf0a74934b3d7c01  $pid" | sha256sum -c -
echo "027ed78d8ff9c535df5a66361c92b9673cca3cb923cbeb8c5802385b6b93194c  weights/segformer-b0/pytorch_model.bin" | sha256sum -c -
"$py" checks.py
