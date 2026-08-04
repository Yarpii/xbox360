#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

ACTIVATE_SCRIPT="$PROJECT_DIR/scripts/activate_tf.sh"

if [[ ! -f "$ACTIVATE_SCRIPT" ]]; then
    echo "Error: activate_tf.sh was not found in $PROJECT_DIR/scripts" >&2
    exit 1
fi

source "$ACTIVATE_SCRIPT"
exec python3 "$PROJECT_DIR/tf_runner.py" "$@"
