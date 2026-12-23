#!/usr/bin/env bash
# Strictly read-only environment readiness check for Local Spark.
# Never installs packages, modifies files, or mutates system state.
set -euo pipefail

SPARK_REPO="/Users/tk/projects/local-spark-agent"
EVR_BIN="/Users/tk/projects/evr-universe/server/evrd"
TOKEN_FILE="${EVR_AUTH_TOKEN_FILE:-$HOME/.evr/auth_token}"
EXPORT_DIR="${SPARK_EXPORT_DIR:-/Users/tk/projects/spark-exports}"
TOOLS_DIR="${SPARK_TOOLS_DIR:-/Users/tk/projects/spark-tools}"
RELEASE_BIN="$SPARK_REPO/target/release/local-spark-agent"
LAUNCHER_BIN="$HOME/.local/bin/spark"

missing=0
warn=0

ok()   { printf '  [OK]   %s\n' "$1"; }
miss() { printf '  [MISS] %s\n' "$1"; missing=$((missing + 1)); }
note() { printf '  [WARN] %s\n' "$1"; warn=$((warn + 1)); }

printf 'Spark Environment Check (read-only)\n'

if command -v cargo >/dev/null 2>&1; then
    ok "cargo: $(command -v cargo) ($(cargo --version 2>/dev/null || echo unknown))"
else
    miss "cargo not found on PATH"
fi

if command -v rustc >/dev/null 2>&1; then
    ok "rustc: $(command -v rustc) ($(rustc --version 2>/dev/null || echo unknown))"
else
    miss "rustc not found on PATH"
fi

if command -v python3 >/dev/null 2>&1; then
    ok "python3: $(command -v python3) ($(python3 --version 2>/dev/null || echo unknown))"
else
    note "python3 not found on PATH (needed for python3 custom tools)"
fi

if [ -x "$EVR_BIN" ]; then
    ok "evrd binary: $EVR_BIN"
else
    note "evrd binary not found at $EVR_BIN"
fi

if [ -f "$TOKEN_FILE" ]; then
    mode="$(stat -f '%Lp' "$TOKEN_FILE" 2>/dev/null || stat -c '%a' "$TOKEN_FILE" 2>/dev/null || echo 'unknown')"
    if [ "$mode" = "600" ] || [ "$mode" = "400" ]; then
        ok "auth token: $TOKEN_FILE (mode $mode)"
    else
        note "auth token permissions at $TOKEN_FILE are $mode (expected 600)"
    fi
else
    note "auth token file not found at $TOKEN_FILE"
fi

if [ -d "$EXPORT_DIR" ]; then
    ok "export dir: $EXPORT_DIR"
else
    miss "export dir missing: $EXPORT_DIR (run scripts/setup_environment.sh)"
fi

for sub in manifests tools outputs; do
    if [ -d "$TOOLS_DIR/$sub" ]; then
        ok "tools dir: $TOOLS_DIR/$sub"
    else
        miss "tools dir missing: $TOOLS_DIR/$sub (run scripts/setup_environment.sh)"
    fi
done

if [ -x "$RELEASE_BIN" ]; then
    ok "release binary: $RELEASE_BIN ($("$RELEASE_BIN" --version 2>/dev/null || echo 'no --version'))"
else
    miss "release binary missing: $RELEASE_BIN (run: cargo build --release)"
fi

if [ -L "$LAUNCHER_BIN" ]; then
    target="$(readlink "$LAUNCHER_BIN" 2>/dev/null || true)"
    if [ "$target" = "$RELEASE_BIN" ]; then
        ok "launcher symlink: $LAUNCHER_BIN -> $target"
    else
        note "launcher symlink points elsewhere: $LAUNCHER_BIN -> $target"
    fi
elif [ -e "$LAUNCHER_BIN" ]; then
    note "launcher at $LAUNCHER_BIN is a regular file, not a symlink to $RELEASE_BIN"
else
    note "launcher symlink not installed at $LAUNCHER_BIN"
fi

printf 'Summary: %d missing, %d warning(s).\n' "$missing" "$warn"
if [ "$missing" -gt 0 ]; then
    exit 1
fi
exit 0
