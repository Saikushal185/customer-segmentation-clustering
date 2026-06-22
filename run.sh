#!/usr/bin/env bash
# Generate customers and compare clustering algorithms against true segments.
set -e
cd "$(dirname "$0")"

pip install -r requirements.txt
python3 src/generate_data.py
python3 src/cluster.py
echo ""
echo "See reports/clusters.png and reports/metrics.json"
