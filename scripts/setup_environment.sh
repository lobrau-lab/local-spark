#!/usr/bin/env bash
# Interactive setup helper for Local Spark directories, .spark/env, and launcher symlink.
# Requires explicit confirmation before creating directories or modifying files.
# Never runs pip install, Homebrew, or Cargo installs automatically.
set -euo pipefail

SPARK_REPO="/Users/tk/projects/local-spark-agent"
EXPORT_DIR="${SPARK_EXPORT_DIR:-/Users/tk/projects/spark-exports}"
TOOLS_DIR="${SPARK_TOOLS_DIR:-/Users/tk/projects/spark-tools}"
ENV_EXAMPLE="$SPARK_REPO/.spark/env.example"
ENV_FILE="$SPARK_REPO/.spark/env"
RELEASE_BIN="$SPARK_REPO/target/release/local-spark-agent"
LAUNCHER_DIR="$HOME/.local/bin"
LAUNCHER_BIN="$LAUNCHER_DIR/spark"

confirm() {
    local prompt="$1"
    if [ ! -t 0 ]; then
        printf 'Non-interactive stdin: refusing mutation (%s).\n' "$prompt" >&2
        return 1
    fi
    printf '%s [y/N]: ' "$prompt"
    local ans=""
    read -r ans || return 1
    case "$ans" in
        y|Y|yes|YES) return 0 ;;
        *) return 1 ;;
    esac
}

printf 'Local Spark Environment Setup\n'
printf 'This script never installs packages automatically (no pip/brew/cargo install).\n\n'

if [ ! -d "$EXPORT_DIR" ] || [ ! -d "$TOOLS_DIR/manifests" ] || [ ! -d "$TOOLS_DIR/tools" ] || [ ! -d "$TOOLS_DIR/outputs" ]; then
    printf 'Planned directories:\n'
    printf '  - %s\n' "$EXPORT_DIR"
    printf '  - %s/manifests\n' "$TOOLS_DIR"
    printf '  - %s/tools\n' "$TOOLS_DIR"
    printf '  - %s/outputs\n' "$TOOLS_DIR"
    if confirm "Create missing Spark directories?"; then
        mkdir -p "$EXPORT_DIR" "$TOOLS_DIR/manifests" "$TOOLS_DIR/tools" "$TOOLS_DIR/outputs"
        printf 'Created Spark directories.\n'
    else
        printf 'Skipped directory creation.\n'
    fi
else
    printf 'Spark directories already exist.\n'
fi

if [ ! -f "$ENV_FILE" ] && [ -f "$ENV_EXAMPLE" ]; then
    if confirm "Copy $ENV_EXAMPLE to $ENV_FILE?"; then
        mkdir -p "$(dirname "$ENV_FILE")"
        cp "$ENV_EXAMPLE" "$ENV_FILE"
        chmod 600 "$ENV_FILE"
        printf 'Created %s (mode 0600).\n' "$ENV_FILE"
    else
        printf 'Skipped .spark/env creation.\n'
    fi
fi

if [ -x "$RELEASE_BIN" ]; then
    current_target=""
    if [ -L "$LAUNCHER_BIN" ]; then
        current_target="$(readlink "$LAUNCHER_BIN" 2>/dev/null || true)"
    fi
    if [ "$current_target" != "$RELEASE_BIN" ]; then
        if confirm "Point $LAUNCHER_BIN -> $RELEASE_BIN?"; then
            mkdir -p "$LAUNCHER_DIR"
            ln -sfn "$RELEASE_BIN" "$LAUNCHER_BIN"
            printf 'Updated %s -> %s\n' "$LAUNCHER_BIN" "$RELEASE_BIN"
        else
            printf 'Skipped launcher symlink update.\n'
        fi
    else
        printf 'Launcher symlink already points to %s.\n' "$RELEASE_BIN"
    fi
else
    printf 'Release binary not built yet. Build manually with:\n'
    printf '  cd %s && cargo build --release\n' "$SPARK_REPO"
fi

printf '\nRunning read-only check:\n'
"$SPARK_REPO/scripts/check_environment.sh" || true
