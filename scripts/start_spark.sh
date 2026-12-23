#!/usr/bin/env bash
# Controlled startup wrapper for Local Spark (Section 6 & Section 7).
# Never silently installs packages or silently changes the selected model.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPARK_REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="$SPARK_REPO/.spark/env"
RELEASE_BIN="$SPARK_REPO/target/release/local-spark-agent"

# 1. Load project-local environment file if present (.spark/env)
if [ -f "$ENV_FILE" ]; then
    # shellcheck disable=SC1090
    set -a
    source "$ENV_FILE"
    set +a
fi

PASS_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --native-mlx)
            export EVR_NATIVE_MLX=1
            ;;
        --check)
            exec "$SPARK_REPO/scripts/check_environment.sh"
            ;;
        *)
            PASS_ARGS+=("$arg")
            ;;
    esac
done

# 2. Apply safe defaults & Section 7 startup model resolution
export EVR_URL="${EVR_URL:-${EVR_BASE_URL:-http://127.0.0.1:8080}}"
export EVR_BASE_URL="${EVR_BASE_URL:-$EVR_URL}"
export EVR_AUTH_TOKEN_FILE="${EVR_AUTH_TOKEN_FILE:-$HOME/.evr/auth_token}"
export SPARK_EXPORT_DIR="${SPARK_EXPORT_DIR:-/Users/tk/projects/spark-exports}"
export SPARK_TOOLS_DIR="${SPARK_TOOLS_DIR:-/Users/tk/projects/spark-tools}"
export SPARK_SESSION_DIR="${SPARK_SESSION_DIR:-.spark/sessions}"
export SPARK_HISTORY_FILE="${SPARK_HISTORY_FILE:-.spark/history}"

if [ -z "${EVR_MODEL:-}" ]; then
    if [ "${EVR_NATIVE_MLX:-0}" = "1" ]; then
        export EVR_MODEL="mlx/evr-qwen"
    else
        export EVR_MODEL="EVR-LUNI"
    fi
fi

# 3. Verify auth-token file exists and has safe permissions (<= 0600) unless EVR_AUTH_TOKEN is set
if [ -z "${EVR_AUTH_TOKEN:-}" ]; then
    if [ ! -f "$EVR_AUTH_TOKEN_FILE" ]; then
        printf '[spark] Missing auth token file: %s\n' "$EVR_AUTH_TOKEN_FILE" >&2
        printf 'Start evrd first or verify EVR_AUTH_TOKEN_FILE.\n' >&2
        exit 1
    fi
    mode="$(stat -f '%Lp' "$EVR_AUTH_TOKEN_FILE" 2>/dev/null || stat -c '%a' "$EVR_AUTH_TOKEN_FILE" 2>/dev/null || echo '777')"
    case "$mode" in
        600|400) ;;
        *)
            printf '[spark] Refusing insecure permissions (%s) on %s (must be 0600 or 0400).\n' "$mode" "$EVR_AUTH_TOKEN_FILE" >&2
            exit 1
            ;;
    esac
    AUTH_TOKEN_VAL="$(tr -d '\r\n ' < "$EVR_AUTH_TOKEN_FILE")"
else
    AUTH_TOKEN_VAL="$EVR_AUTH_TOKEN"
fi

# 4. Check required local tools & release binary
for tool in curl python3; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf '[spark] Required local tool "%s" is missing. Run scripts/check_environment.sh.\n' "$tool" >&2
        exit 1
    fi
done

if [ ! -x "$RELEASE_BIN" ]; then
    printf '[spark] Release binary not found at %s\n' "$RELEASE_BIN" >&2
    printf 'Build it with:\n  cd %s && cargo build --release\n' "$SPARK_REPO" >&2
    exit 1
fi

# 5. Check that EVR is reachable (bypassing any HTTP proxy for loopback)
BASE_CLEAN="${EVR_BASE_URL%/}"
if ! curl --noproxy '*' -fsS --max-time 3 "$BASE_CLEAN/health" >/dev/null 2>&1; then
    printf 'EVR-Universe is not reachable.\n\nExpected endpoint:\n  %s\n\nStart native MLX evrd first:\n  cd /Users/tk/projects/evr-universe && EVR_NATIVE_MLX=1 ./server/evrd --model-root /Users/tk/projects/models --native-mlx\n' "$EVR_BASE_URL" >&2
    exit 1
fi

# 6. Check that selected model exists and is compatible (never silently change EVR_MODEL)
MODELS_JSON="$(curl --noproxy '*' -fsS --max-time 4 -H "Authorization: Bearer $AUTH_TOKEN_VAL" "$BASE_CLEAN/v1/models" 2>/dev/null || true)"
if [ -z "$MODELS_JSON" ]; then
    printf 'EVR-Universe rejected authentication or /v1/models failed at %s.\n' "$EVR_BASE_URL" >&2
    exit 1
fi

python3 - "$EVR_MODEL" "${EVR_NATIVE_MLX:-0}" "$MODELS_JSON" <<'PY'
import json, sys
target, native_flag, raw = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.loads(raw).get("data", [])
entry = next((m for m in data if m.get("id") == target), None)
if entry is None:
    avail = ", ".join(m.get("id", "?") for m in data) or "(none)"
    sys.stderr.write(f"Model unavailable:\n  {target}\n\nReason:\n  model not advertised by evrd /v1/models (available: {avail})\n")
    sys.exit(1)
compat = entry.get("compatibility") or {}
if compat.get("unsupported") and not compat.get("dev_fallback_only"):
    reason = compat.get("reason") or "model reported as unsupported by evrd"
    sys.stderr.write(f"Model unavailable:\n  {target}\n\nReason:\n  {reason}\n")
    if target.startswith("mlx/") and native_flag != "1":
        sys.stderr.write("Hint: Ensure evrd was started with EVR_NATIVE_MLX=1 --native-mlx and pass EVR_NATIVE_MLX=1.\n")
    sys.exit(1)
PY

# 7. Ensure export directory exists safely
mkdir -p "$SPARK_EXPORT_DIR"

# 8. Start Spark from current directory (or SPARK_REPO if outside a project) with resolved environment
if [ "${#PASS_ARGS[@]}" -eq 0 ]; then
    exec "$RELEASE_BIN"
else
    exec "$RELEASE_BIN" "${PASS_ARGS[@]}"
fi
