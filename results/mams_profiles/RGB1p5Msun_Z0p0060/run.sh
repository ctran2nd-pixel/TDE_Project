#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
./star > mesa.out 2> mesa.err
