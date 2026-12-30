# Local Spark Environment & Runtime Architecture

Local Spark separates dependencies cleanly across four runtime classes so no monolithic virtual environment or unapproved auto-installer is ever required.

## 1. Separated Runtime Classes

1. **Native MLX Inference (`evrd`)**
   - Handled exclusively by the `evr-universe` server (`./server/evrd --model-root /Users/tk/projects/models --native-mlx`) and its bundled native Apple Silicon Metal/MLX libraries.
   - Spark communicates with `evrd` strictly over authenticated loopback HTTP/SSE (`EVR_URL`).
2. **Python Fallback Inference**
   - Handled by `evrd`'s configured Python provider environment (`mlx_provider.py` / `gguf_provider.py`) only when `evrd` advertises a fallback provider. Spark never spawns or installs Python ML packages itself.
3. **Web Search & Custom Tool Workshop**
   - Built-in `/search` and `web_search` run directly in pure Rust (`ureq` HTTP client with timeouts, retries, domain/recency filters, DuckDuckGo HTML Lite + Instant Answer JSON + optional `SPARK_SEARCH_ENDPOINT`) with zero Python dependencies.
   - Self-created custom tools (`create_tool` / `/tools`) live outside the repository in `/Users/tk/projects/spark-tools` (`manifests/`, `tools/`, `outputs/`) and execute under `python3` or `sh` only after explicit allowlisting (`/tools allow <name>`) and per-run operator confirmation, with a scrubbed environment (`env_clear()`).
4. **Rust Spark Client (`local-spark-agent`)**
   - Handled purely by `Cargo.toml` / `Cargo.lock` (`cargo build --release`), using POSIX `termios` raw-mode line editing and ANSI scroll-region viewport rendering.

## 2. Startup & Environment Scripts

- `scripts/check_environment.sh`: Strictly read-only diagnostic check. Verifies `cargo`, `rustc`, `python3`, `evrd`, `~/.evr/auth_token` file mode (`0600`/`0400`), `/Users/tk/projects/spark-exports`, `/Users/tk/projects/spark-tools`, `target/release/local-spark-agent`, and `~/.local/bin/spark`.
- `scripts/setup_environment.sh`: Interactive bootstrap helper. Prompts for explicit `[y/N]` user confirmation before creating directories, copying `.spark/env.example` to `.spark/env` (`0600`), or updating `~/.local/bin/spark`. Never runs `pip`, `brew`, or `cargo install` silently.
- `scripts/start_spark.sh`: Controlled launcher that resolves the repo root from its own location, loads `.spark/env` if present, applies safe defaults, verifies `~/.evr/auth_token` permissions, verifies `evrd` reachability and `/v1/models` compatibility for `EVR_MODEL` (never silently changing models), ensures `SPARK_EXPORT_DIR` exists, and execs Spark.

## 3. Environment Variables, Defaults & Security Implications

| Variable | Default | Purpose & Security Implication |
| --- | --- | --- |
| `EVR_URL` / `EVR_BASE_URL` | `http://127.0.0.1:8080` | Loopback `evrd` gateway URL. Keep bound to `127.0.0.1` unless behind mutually authenticated TLS. |
| `EVR_AUTH_TOKEN_FILE` | `$HOME/.evr/auth_token` | File containing bearer token for `evrd`. Refused at startup if group/world permissions are non-zero (`> 0600`). |
| `EVR_AUTH_TOKEN` | _(unset)_ | Optional in-memory bearer token override. Never persisted to `.spark/history`, `.spark/sessions/`, or `/export` files. |
| `EVR_NATIVE_MLX` | `0` (`1` in `.spark/env.example`) | Client hint that native MLX `evrd` was requested. Does not change the default model id. |
| `EVR_MODEL` | `evr-qwen` | Requested model ID advertised by local `evrd` `/v1/models`. Verified against `/v1/models` compatibility; Spark never silently substitutes another model. Use this exact id (`mlx/evr-qwen` is not advertised). |
| `SPARK_EXPORT_DIR` | `/Users/tk/projects/spark-exports` | Confined destination for `/export`. Path traversal (`..`, `/`), symlinks, and silent overwrites are rejected; files written `0600` with secrets redacted. |
| `SPARK_TOOLS_DIR` | `/Users/tk/projects/spark-tools` | External directory for `create_tool` / `/tools` manifests, scripts, and outputs so generated tools never pollute git. |
| `SPARK_SESSION_DIR` | `.spark/sessions` | Append-only per-session JSONL directory (`0600`, secret-redacted, gitignored). Written for both REPL and one-shot runs. |
| `SPARK_HISTORY_FILE` | `.spark/history` | Persistent raw-mode command/prompt history (`0600`, max 500 entries, secret lines skipped, gitignored). |
| `SPARK_SEARCH_TIMEOUT_SECS` | `8` | Per-attempt HTTP timeout (clamped `1..=30`s) for `/search` and `web_search`. |
| `SPARK_SEARCH_ENDPOINT` | _(unset)_ | Optional custom JSON search backend URL (e.g. local SearXNG). |
| `SPARK_OS_SANDBOX` | `1` | Wraps `run_command` executions in macOS Seatbelt (`sandbox-exec`) with scrubbed environment variables. |
| `SPARK_NO_RAIL` | `0` | Set to `1` to start with the Forge diagnostics rail in `HIDDEN` mode. |
| `SPARK_NO_ALT_SCREEN` | `0` | Set to `1` to disable alternate screen buffer (`\x1b[?1049h`) on interactive TTYs. |
| `SPARK_DEBUG` | `0` | Enables action/trace footer rendering and live raw JSON stream inspection. |
| `NO_COLOR` | _(unset)_ | Disables ANSI color escapes across the status rail and transcript viewport. |
