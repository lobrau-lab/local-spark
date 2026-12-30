# Local Spark

Local Spark is a private on-device Rust agent that talks to a local `evrd` server.

## Default model

When `EVR_MODEL` is unset, Spark uses **`evr-qwen`**, the model id advertised by local `evrd` `/v1/models`.

- Explicit `EVR_MODEL` always wins and is never rewritten.
- `mlx/evr-qwen` is not advertised by `evrd` and fails with `Model unavailable`.
- `EVR-LUNI` remains selectable with `EVR_MODEL=EVR-LUNI`.

Copy `.spark/env.example` to `.spark/env` for a local template. See [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for the full environment table.

## One-shot runs

```bash
spark "Summarize the attached README excerpt in exactly 3 bullet points."
```

A finished one-shot run prints `[Completed]: ...`. That label means the agent loop finished. It does not grade whether the answer is correct.

If a model repeats the same turn or tool call, Spark stops with a loop-breaker error that names the model and suggests trying another one. One-shot runs write a JSONL session log under `.spark/sessions/` (or `SPARK_SESSION_DIR`) so those failures can be inspected.

## Interactive REPL

```bash
spark
```

or:

```bash
spark --repl
```
