#!/bin/bash
# update_session_graph.sh
# Wrapper for the session graph updater.
# Runs the Python script and only emits output if there were changes.
# Cron-friendly: silent when 0 new sessions.

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
SKILL_DIR="$(dirname "$SCRIPT_DIR")"
VENV_ACTIVATE="$HOME/.knowledge-graph-builder/.venv/bin/activate"

if [ -f "$VENV_ACTIVATE" ]; then
    source "$VENV_ACTIVATE"
fi

cd "$SKILL_DIR" || exit 1

OUTPUT=$(python scripts/update_session_graph.py --auto 2>&1)
EXIT_CODE=$?

# Only print if there was actual output or an error
if [ -n "$OUTPUT" ]; then
    echo "$OUTPUT"
fi

exit $EXIT_CODE