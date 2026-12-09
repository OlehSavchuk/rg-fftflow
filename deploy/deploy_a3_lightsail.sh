#!/usr/bin/env bash
# Turnkey AWS Lightsail (`Ubuntu-1`) deployment script for Bot #3 (`a3_dmn_bot.py`).
# Usage: ./deploy/deploy_a3_lightsail.sh [LIGHTSAIL_PUBLIC_IP] [SSH_KEY_PATH]
set -euo pipefail

HOST_IP="${1:-}"
SSH_KEY="${2:-$HOME/.ssh/lightsail_quant.pem}"

if [[ -z "$HOST_IP" ]]; then
  echo "Resolving Ubuntu-1 public IP via AWS Lightsail CLI (profile: aws-bot, region: us-east-1)..."
  AWS_BIN="$(command -v aws || echo "$HOME/.local/bin/aws")"
  HOST_IP="$("$AWS_BIN" lightsail get-instance --instance-name Ubuntu-1 --profile aws-bot --region us-east-1 --query 'instance.publicIpAddress' --output text)"
fi

echo "Deploying Bot #3 (a3-dmn-bot.service) to ubuntu@${HOST_IP} ..."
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

# Verify one-shot live Coinbase inference before enabling daemon
.venv/bin/python a3_dmn_bot.py --source coinbase --mode paper --capital-usd 1000 --fee-bps 3

sudo cp deploy/a3-dmn-bot.service /etc/systemd/system/a3-dmn-bot.service
sudo systemctl daemon-reload
sudo systemctl enable --now a3-dmn-bot.service
sudo systemctl status a3-dmn-bot.service --no-pager -l
EOF
