#!/bin/bash
# Starts, checks and stops Mistral 5 Flash on four, three, two or one DGX Sparks. `./launch.sh --help` lists the commands.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
PYTHONPATH=.:third_party/sparknet exec python3 -m ml5_spark.launch "$@"
