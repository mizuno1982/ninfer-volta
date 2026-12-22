#!/usr/bin/env python3
"""Muse Glimmer V100 试跑结果解析：把 /data/muse-trial-results 的原始采集整理成 summary.json + report.md"""
import json
import os
import re
import sys

R = "/data/muse-trial-results"
OUT_JSON = os.path.join(R, "summary.json")
OUT_MD = os.path.join(R, "report.md")


def read(path, default=""):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return default


def parse_manifest():
    rows = []
    for line in read(os.path.join(R, "manifest.txt")).splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            rows.append({"kind": parts[0], "name": parts[1], "result": parts[2], "elapsed": parts[3] if len(parts) > 3 else ""})
    return rows


def parse_http(name):
    meta = read(os.path.join(R, "http", name + ".meta")).split()
    code = meta[0] if meta else "?"
    ms = meta[1] if len(meta) > 1 else "?"
    body = read(os.path.join(R, "http", name + ".body"))
    out = {"name": name, "http_code": code, "wall_ms": ms, "bytes": len(body)}
    try:
        j = json.loads(body)
    except Exception:
        out["raw_head"] = body[:400]
        return out
    if "error" in j:
        out["error"] = j["error"].get("code") or j["error"].get("message")
        out["error_msg"] = (j["error"].get("message") or "")[:200]
        return out
    if "data" in j and isinstance(j["data"], list):
        m = j["data"][0]
        out["model_id"] = m.get("id")
        out["context_length"] = m.get("context_length")
        out["modalities"] = m.get("modalities")
        out["input_modalities"] = m.get("architecture", {}).get("input_modalities")
        out["meta"] = m.get("meta")
        return out
    ch = (j.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    out["finish_reason"] = ch.get("finish_reason")
    out["content"] = (msg.get("content") or "")[:1200]
    out["reasoning"] = (msg.get("reasoning_content") or "")[:600]
    u = j.get("usage") or {}
    out["prompt_tokens"] = u.get("prompt_tokens")
    out["completion_tokens"] = u.get("completion_tokens")
    out["reasoning_tokens"] = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    out["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    t = j.get("timings") or {}
    out["ttft_ms"] = round(t.get("prompt_ms", 0), 1)
    out["predict_ms"] = round(t.get("predicted_ms", 0), 1)
    out["decode_tok_s"] = round(t.get("predicted_per_second", 0), 2)
    out["prefill_tok_s"] = round(t.get("prompt_per_second", 0), 2)
    if body.lstrip().startswith("data:"):
        out["stream"] = True
        out["stream_chunks"] = body.count("data:")
        out["stream_done"] = "data: [DONE]" in body
    return out


def parse_oneshot(name):
    diag = read(os.path.join(R, "oneshot", name + ".diag.txt"))
    ans = read(os.path.join(R, "oneshot", name + ".answer.txt"))
    meta = read(os.path.join(R, "oneshot", name + ".meta")).split()
    out = {
        "name": name,
        "rc": meta[0] if meta else "?",
        "wall_ms": meta[1] if len(meta) > 1 else "?",
        "answer": ans.strip()[:900],
        "summary": {},
        "dflash2": {},
    }
    for line in diag.splitlines():
        s = line.strip()
        if s.startswith("summary "):
            kv = s[len("summary "):].split(None, 1)
            if len(kv) == 2:
                k, v = kv[0], kv[1].strip()
                out["summary"][k] = v
        m = re.search(r"dflash2 (\w[\w ]*?)\s{2,}(\S+)$", s)
        if m:
            out["dflash2"][m.group(1).strip()] = m.group(2)
    for key, pat in (
        ("prompt_tokens", r"summary\s+prompt tokens\s+(\d+)"),
        ("generated_tokens", r"summary\s+generated tokens\s+(\d+)"),
        ("prefill_tok_s", r"summary\s+prefill speed\s+([\d.]+k?)"),
        ("decode_tok_s", r"summary\s+decode speed\s+([\d.]+)"),
        ("elapsed", r"summary\s+model elapsed\s+(\S+)"),
        ("finish_reason", r"summary\s+finish reason\s+(\S+)"),
        ("kv_capacity", r"summary\s+KV capacity\s+(\d+)"),
        ("kv_dtype", r"summary\s+kv cache dtype\s+(\S+)"),
        ("free_after_startup", r"summary\s+free after startup\s+(\S+ \S+)"),
        ("planned_total", r"summary\s+planned device total\s+(\S+ \S+)"),
        ("kv_payload", r"summary\s+kv cache payload\s+(\S+ \S+)"),
    ):
        mm = re.search(pat, diag)
        if mm:
            out[key] = mm.group(1)
    return out


def parse_plan(name):
    txt = read(os.path.join(R, "plan", name + ".txt"))
    out = {"name": name, "ok": "error:" not in txt, "lines": {}}
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("capacity |"):
            out["lines"]["capacity"] = s
        elif s.startswith("device "):
            out["lines"][s.split("|")[0].strip()] = s
        elif s.startswith("host |"):
            out["lines"]["host"] = s
    out["head"] = "\n".join(txt.splitlines()[:6])
    return out


def main():
    manifest = parse_manifest()
    http_names = sorted(
        f[:-5] for f in os.listdir(os.path.join(R, "http")) if f.endswith(".meta")
    )
    http = [parse_http(n) for n in http_names]
    oneshots = [parse_oneshot(n[:-5]) for n in sorted(os.listdir(os.path.join(R, "oneshot"))) if n.endswith(".meta")]
    plans = [parse_plan(n[:-4]) for n in sorted(os.listdir(os.path.join(R, "plan"))) if n.endswith(".txt")]
    conc = []
    for f in sorted(os.listdir(os.path.join(R, "http"))):
        if f.startswith("conc-") and f.endswith(".meta"):
            body = read(os.path.join(R, "http", f.replace(".meta", ".body")))
            meta = read(os.path.join(R, "http", f)).split()
            code = meta[0] if meta else "?"
            tt = meta[1] if len(meta) > 1 else "?"
            c = {}
            try:
                j = json.loads(body)
                c["content"] = ((j.get("choices") or [{}])[0].get("message") or {}).get("content", "")[:120]
                c["completion_tokens"] = (j.get("usage") or {}).get("completion_tokens")
            except Exception:
                pass
            conc.append({"file": f, "http_code": code, "time_total_s": tt, **c})
    result = {
        "manifest": manifest,
        "http": http,
        "concurrency": conc,
        "oneshot": oneshots,
        "plans": plans,
        "serve_log_tail": read(os.path.join(R, "serve.log")).splitlines()[-40:],
        "gpu_during_serve": read(os.path.join(R, "gpu-during-serve.txt")),
        "host_mem": read(os.path.join(R, "host-mem-during-serve.txt")),
        "status": read(os.path.join(R, "STATUS")).strip(),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("wrote", OUT_JSON)
    print("http tests:", len(http), "| oneshot:", len(oneshots), "| plans:", len(plans), "| conc:", len(conc))
    return result


if __name__ == "__main__":
    main()
