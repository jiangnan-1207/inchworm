#!/bin/bash
# Exercise the real launcher against isolated fake executables, with no cluster access.
set -euo pipefail
dir=$(mktemp -d)
trap 'rm -rf -- "$dir"' EXIT
export CONFIG_FILE="$dir/config" ASSETS_ROOT="$dir/assets" EFG_D="$dir/d" EFG_FOUR="$dir/four"
export EFG_ROOT="$dir/out" CAPTURE="$dir/calls" EFG_SHARDS=32 EFG_CONCURRENT=8
mkdir -p "$EFG_D" "$EFG_FOUR" "$ASSETS_ROOT/benchmarks/geneval/evaluation" "$dir/data/models/Janus-Pro-1B"
touch "$ASSETS_ROOT/benchmarks/geneval/evaluation/evaluate_images.py" "$dir/data/models/Janus-Pro-1B/config.json"
cat > "$CONFIG_FILE" <<EOF
DATA_ROOT="$dir/data"
JANUS_PYTHON=/bin/true
GENEVAL_PYTHON=/bin/true
PARTITION=gpu-l40s
GPU_REQUEST=gpu:l40s:1
EOF
cat > "$dir/sbatch" <<'EOF'
#!/bin/bash
echo "$*" >> "$CAPTURE"
wc -l < "$CAPTURE" | tr -d ' '
EOF
chmod +x "$dir/sbatch"
export PATH="$dir:$PATH"
[[ $(command -v sbatch) == "$dir/sbatch" ]]
script=scripts/submit_efg.sh
bash "$script" --check-only
[[ ! -f "$EFG_ROOT/logs/submissions.txt" && $(grep -c -- --test-only "$CAPTURE") == 3 ]]
bash "$script" --submit
grep -q -- '--partition=cpu-small .* calibrate$' "$CAPTURE"
grep -q -- '--array=0-95%8 .*--dependency=afterok:4 .* generate$' "$CAPTURE"
grep -q -- '--dependency=afterok:5 .* score$' "$CAPTURE"
if bash "$script" --submit; then exit 1; fi
[[ $(wc -l < "$CAPTURE") -eq 6 ]]
echo EFG_LAUNCHER_TEST_OK
