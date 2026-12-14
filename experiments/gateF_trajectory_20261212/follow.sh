set -euo pipefail
here=/data/liyanlei/watermark2_exp/gateF_trajectory_20261212
cd "$here"
umask 077
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_CACHE_DIR="$here/numba_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
py=/data/liyanlei/envs/stego_attack/bin/python
slot=${1:?slot}
[[ "$slot" =~ ^[0123]$ ]]
sha256sum -c - <<'HASH'
bff2a4b227b3e567ae3a7223dd3b23540e5f8e053a762bfa138717da00d7b9ed  transfer_protocol.md
f2b48dcd7bf5bd12dcb47b20db39e92fc10d3bcfb17ff4c94937ce7a4c71d958  transfer.py
f8e715ffc14d986f867245fabc755dbf7852ae4d6d9cfc58c054796f269a2b99  panel.py
HASH
exec 9>"follow-$slot.lock"
flock -n 9
"$py" -u transfer.py --slot "$slot" --stage main
"$py" -u panel.py --slot "$slot"
"$py" -u transfer.py --slot "$slot" --stage remaining
echo "FINISHED $slot"
