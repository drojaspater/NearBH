#!/bin/bash
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
exec bash "$ROOT/scripts/run-bondi.sh" beta100 "$@"
