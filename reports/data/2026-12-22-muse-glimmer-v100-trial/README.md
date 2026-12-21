# Raw data — Muse Glimmer 1.5 30B on 2x Tesla V100-SXM2-16GB, 2026-12-22

This directory holds the raw artifacts behind
[`../../2026-12-22-muse-glimmer-v100-trial.md`](../../2026-12-22-muse-glimmer-v100-trial.md).
Everything here was produced by the scripts in `scripts/` on the 2x V100-16GB host; nothing was
edited by hand after collection.

| path | what |
|---|---|
| `summary.json` | the machine-readable master record: every arm, every request, the timings and the rates |
| `manifest.txt` | the run inventory, one line per request, with status codes and wall times |
| `serve.log` | the serving run's log, from startup to the last request |
| `run.log` | the harness log |
| `STATUS` | the harness completion marker |
| `http/` | the 34 raw API responses (`*.body`) and their metadata (`*.meta`) |
| `oneshot/` | the five one-shot `ninfer` runs: diagnostic, answer and metadata |
| `plan/` | the seven `--memory-plan` arms |
| `ab/`, `ab2/` | the four drafter A/B arms |
| `gpu-*.txt`, `host-mem-*.txt` | resource snapshots taken during the run |
| `reqs/` | the request payloads |
| `scripts/` | `prep.py`, `trial.sh`, `analyze.py`, `ab.sh`, `ab2.sh` |

## Reproducing the inputs

`scripts/prep.py` generates every request payload deterministically — it uses no random source
and no seed — so the request set can be rebuilt byte for byte:

```
python3 scripts/prep.py --out /tmp/muse-trial
```

The five large prompt bodies are not committed here because they are 339 KB of generated filler
text; their SHA256 sums are recorded in the report so a regenerated copy can be checked:

```
3eeaa548eb663360a6228c6a21f00b8e3e0999fb4bb0080ced59605fbb6cbe07  prompt-4k.json
205962491f33c98c5810df1a7d9042d1819c20273a67b81c146215cc5d62d52d  prompt-12k.json
d5efc2a72815982b6b47b92153de9d016104f8111dd4af8d17cf8d956a352591  prompt-14k.json
601f984379f31791373e6154da339d6290d3263e5ffd91d8045e9bc4c47f6ba4  prompt-28k.json
668b62b32fab41854496366b5a958d19a4f8071edb5fe9626f6c70980caa5845  req-longchat.json
```

The `reqs/` directory here keeps the 18 small payloads that were sent as they are.

## Reading `summary.json`

Top-level keys: `manifest`, `http` (34 entries), `concurrency` (12), `oneshot` (5), `plans` (7),
`serve_log_tail`, `gpu_during_serve`, `host_mem`, `status`.

Each `http` entry carries `name`, `http_code`, `wall_ms`, `bytes`, the error fields when the
request failed, and for a successful request `content`, `reasoning`, `prompt_tokens`,
`completion_tokens`, `reasoning_tokens`, `cached_tokens`, `ttft_ms`, `predict_ms`,
`decode_tok_s` and `prefill_tok_s`.

## Collecting a new run

The harness collects raw artifacts in the container (which has `curl`, `base64`, `awk` and `sed`
but no `python3`) and the host parses them:

```
docker run --rm --gpus all -v /data/muse-trial:/trial -v /data/muse-trial-results:/results \
  -e TZ=Asia/Shanghai -v /usr/share/zoneinfo:/usr/share/zoneinfo:ro \
  ghcr.io/mizuno1982/ninfer-volta:v0.1.2 bash /trial/trial.sh
python3 /data/muse-trial/analyze.py /data/muse-trial-results > /data/muse-trial-results/summary.json
```

The container needs a GPU to start, and it needs the host timezone: the Muse chat template
injects the current date, and the `chat-date` request checks that the container sees the local
date.
