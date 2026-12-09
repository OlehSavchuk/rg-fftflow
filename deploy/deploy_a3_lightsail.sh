#!/usr/bin/env bash
# Turnkey AWS Lightsail (`Ubuntu-1`) deployment script for Bot #2 (`multi_asset_bot.py`, Model M6) & Bot #3 (`a3_dmn_bot.py`, Setup A3).
# Usage: ./deploy/deploy_a3_lightsail.sh [LIGHTSAIL_PUBLIC_IP] [SSH_KEY_PATH]
set -euo pipefail

HOST_IP="${1:-}"
SSH_KEY="${2:-$HOME/.ssh/lightsail_quant.pem}"

if [[ -z "$HOST_IP" ]]; then
  echo "Resolving Ubuntu-1 public IP via AWS Lightsail CLI (profile: aws-bot, region: us-east-1)..."
  AWS_BIN="$(command -v aws || echo "$HOME/.local/bin/aws")"
  HOST_IP="$("$AWS_BIN" lightsail get-instance --instance-name Ubuntu-1 --profile aws-bot --region us-east-1 --query 'instance.publicIpAddress' --output text)"
fi

echo "Deploying Bot #2 (m6-multi-asset-bot.service) & Bot #3 (a3-dmn-bot.service) to ubuntu@${HOST_IP} ..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=accept-new "ubuntu@${HOST_IP}" 'bash -s' <<'EOF'
set -euo pipefail
if [[ ! -d "$HOME/rg-fftflow/.git" ]]; then
  git clone https://github.com/OlehSavchuk/rg-fftflow.git "$HOME/rg-fftflow"
else
  git -C "$HOME/rg-fftflow" fetch origin main
  git -C "$HOME/rg-fftflow" reset --hard origin/main
fi

cd "$HOME/rg-fftflow"
if [[ ! -x ".venv/bin/python" ]]; then
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
  .venv/bin/pip install numpy pandas scipy matplotlib requests
fi

# Verify one-shot live Coinbase inference before enabling daemons
.venv/bin/python multi_asset_bot.py --source coinbase --engine m6 --capital-usd 10000 --fee-bps 3
.venv/bin/python a3_dmn_bot.py --source coinbase --mode paper --capital-usd 1000 --fee-bps 3

sudo systemctl disable --now multi-asset-bot.service 2>/dev/null || true
sudo cp deploy/m6-multi-asset-bot.service /etc/systemd/system/m6-multi-asset-bot.service
sudo cp deploy/a3-dmn-bot.service /etc/systemd/system/a3-dmn-bot.service
sudo systemctl daemon-reload
sudo systemctl enable --now m6-multi-asset-bot.service a3-dmn-bot.service
sudo systemctl status m6-multi-asset-bot.service a3-dmn-bot.service --no-pager -l
EOF
