# Grete job setup. Sources .envrc for env vars, sets GWDG proxy for internet access.
# Assumes working directory is repo root (SLURM default = submission dir).

# GWDG proxy — required for HuggingFace Hub (teacher model download)
export HTTPS_PROXY="http://www-cache.gwdg.de:3128"
export https_proxy="http://www-cache.gwdg.de:3128"
export HTTP_PROXY="http://www-cache.gwdg.de:3128"
export http_proxy="http://www-cache.gwdg.de:3128"

source .envrc.grete

# HF Hub offline (2026-12-21, canvit_manager's OK): every start asked the Hub for the cached, gated DINOv3 teacher, and
# a transient 401 killed exp38 chunk 18224989_3. Everything is in $HF_HOME; tested offline with no network for distill
# (canvit_claude/canvit/active_pretraining/exp38_15retinas/offline_load_test.py) and exp53. A NEW model must be
# downloaded once on a login node first. The proxy above stays for W&B.
export HF_HUB_OFFLINE=1

echo "[env] Done"
