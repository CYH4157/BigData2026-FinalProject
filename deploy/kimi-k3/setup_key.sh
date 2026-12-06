#!/bin/bash
# Store the NCHC GenAI API key where 03b_absa_api.py reads it. The key is never echoed.
set -e
mkdir -p ~/.config/nchc
umask 077
echo "Paste the API key, press Enter, then Ctrl-D:"
cat > ~/.config/nchc/api_key
chmod 600 ~/.config/nchc/api_key
echo "saved: $(wc -c < ~/.config/nchc/api_key) bytes in ~/.config/nchc/api_key (mode 600)"
