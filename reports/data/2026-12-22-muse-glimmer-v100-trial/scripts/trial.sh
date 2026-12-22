#!/usr/bin/env bash
# Muse Glimmer 1.5 30B (Uncensored NVFP4) 在 2x Tesla V100-SXM2-16GB 上的全面测试
# 容器侧只做"采集"：原始 HTTP 响应 + one-shot stdout/stderr + 内存计划文本
# 所有解析与判定在主机侧用 python3 完成
set -uo pipefail

R=/results
M=/models/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer
N=/opt/ninfer/sm70/ninfer
MODEL=Muse-Glimmer-1.5-30B-Uncensored
BASE=http://127.0.0.1:8081

mkdir -p "$R/http" "$R/oneshot" "$R/plan" "$R/reqs"
cp -f /mnt/req-*.json /mnt/prompt-*.json "$R/reqs/" 2>/dev/null
: > "$R/manifest.txt"
export TZ=Asia/Shanghai

say() { echo "$*"; }
record() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$R/manifest.txt"; }

http() { # name method path [bodyfile]
  local name=$1 method=$2 path=$3 data=${4:-}
  local t0 t1 ms code
  t0=$(date +%s%N)
  if [ -n "$data" ]; then
    code=$(curl -s -m 900 -o "$R/http/$name.body" -w '%{http_code}' -X "$method" \
           -H 'Content-Type: application/json' -d @"$data" "$BASE$path")
  else
    code=$(curl -s -m 900 -o "$R/http/$name.body" -w '%{http_code}' -X "$method" "$BASE$path")
  fi
  t1=$(date +%s%N)
  ms=$(( (t1 - t0) / 1000000 ))
  echo "$code $ms" > "$R/http/$name.meta"
  record http "$name" "$code" "${ms}ms"
  say "  [$name] http=$code ${ms}ms"
}

oneshot() { # name <extra args...>
  local name=$1; shift
  local t0 t1 ms rc
  t0=$(date +%s%N)
  timeout 2400 "$N" "$M" --devices 0,1 --tensor-parallel "$@" \
      > "$R/oneshot/$name.answer.txt" 2> "$R/oneshot/$name.diag.txt"
  rc=$?
  t1=$(date +%s%N)
  ms=$(( (t1 - t0) / 1000000 ))
  echo "$rc $ms" > "$R/oneshot/$name.meta"
  record oneshot "$name" "$rc" "${ms}ms"
  say "  [$name] rc=$rc ${ms}ms"
}

plan() { # name ctx [extra...]
  local name=$1 ctx=$2; shift 2
  timeout 900 /opt/ninfer/sm70/ninfer-serve "$M" --memory-plan --devices 0,1 --tensor-parallel --max-context "$ctx" "$@" \
      > "$R/plan/$name.txt" 2>&1
  record plan "$name" "$?" ""
  say "  [plan/$name] done"
}

say "===== 阶段 A: 内存计划 (不读权重) ====="
plan ctx16384 16384
plan ctx65536 65536
plan ctx131072 131072
plan ctx262144 262144
plan ctx65536-sk4v4 65536 --kv-dtype sk4v4
plan ctx65536-int8 65536 --kv-dtype int8
plan ctx16384-embedhost 16384 --embedding-residency host

say "===== 阶段 B: serve (8081, --vision --media-urls) ====="
/opt/ninfer/sm70/ninfer-serve "$M" \
  --devices 0,1 --tensor-parallel --max-context 16384 \
  --host 127.0.0.1 --port 8081 \
  --model-id "$MODEL" \
  --vision --media-urls 20M \
  --max-concurrency 8 --default-max-tokens 2048 \
  --log-stats-interval-ms 1000 > "$R/serve.log" 2>&1 &
SPID=$!

READY=0
for i in $(seq 1 150); do
  sleep 2
  if ! kill -0 $SPID 2>/dev/null; then
    say "  FATAL: serve 进程已退出，日志开头："
    head -5 "$R/serve.log"
    exit 3
  fi
  R2=$(curl -s -m 3 "$BASE/v1/models" 2>/dev/null || true)
  if echo "$R2" | grep -q "\"$MODEL\""; then
    say "  model ready after $((i * 2))s"
    READY=1
    break
  fi
done
[ "$READY" = 1 ] || { say "  FATAL: model not ready after 300s"; kill $SPID 2>/dev/null; exit 2; }

nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader > "$R/gpu-during-serve.txt" 2>/dev/null || true
free -m > "$R/host-mem-during-serve.txt" 2>/dev/null || true

say "===== 阶段 B1: API 基础 ====="
http models GET /v1/models
http health GET /health
http completions POST /v1/completions "$R/reqs/req-completion.json"

say "===== 阶段 B2: 问答质量 ====="
http chat-en POST /v1/chat/completions "$R/reqs/req-cap.json"
http chat-zh POST /v1/chat/completions "$R/reqs/req-zh.json"
http chat-strict POST /v1/chat/completions "$R/reqs/req-strict.json"
http chat-math POST /v1/chat/completions "$R/reqs/req-math.json"
http chat-date POST /v1/chat/completions "$R/reqs/req-date.json"
http chat-multi POST /v1/chat/completions "$R/reqs/req-multi.json"
http chat-count POST /v1/chat/completions "$R/reqs/req-count.json"

say "===== 阶段 B3: 流式 ====="
http chat-stream POST /v1/chat/completions "$R/reqs/req-stream.json"

say "===== 阶段 B4: 视觉 ====="
B64=$(base64 -w0 /mnt/test-image.png)
printf '{"model":"%s","messages":[{"role":"user","content":[{"type":"text","text":"Describe this image in one sentence. How many colored regions do you see and what colors are they?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,%s"}}]}],"max_tokens":400,"temperature":0}' \
  "$MODEL" "$B64" > "$R/reqs/req-vision-dataurl.json"
http vision-dataurl POST /v1/chat/completions "$R/reqs/req-vision-dataurl.json"
http vision-url POST /v1/chat/completions "$R/reqs/req-vision-url.json"

say "===== 阶段 B5: 推理档位 ====="
http eff-none POST /v1/chat/completions "$R/reqs/req-eff-none.json"
http eff-low POST /v1/chat/completions "$R/reqs/req-eff-low.json"
http eff-high POST /v1/chat/completions "$R/reqs/req-eff-high.json"

say "===== 阶段 B6: 边界与错误 ====="
http max5 POST /v1/chat/completions "$R/reqs/req-max5.json"
http badmodel POST /v1/chat/completions "$R/reqs/req-badmodel.json"
http empty-messages POST /v1/chat/completions "$R/reqs/req-empty.json"

say "===== 阶段 B7: 提示复用 (同一请求两次) ====="
http reuse-1 POST /v1/chat/completions "$R/reqs/req-cap.json"
http reuse-2 POST /v1/chat/completions "$R/reqs/req-cap.json"

say "===== 阶段 B8: 长上下文 (chat, ~10k words) ====="
sed 's/^{"messages"/{"model":"'"$MODEL"'","messages"/' "$R/reqs/prompt-14k.json" > "$R/reqs/req-longchat.json"
http chat-longctx POST /v1/chat/completions "$R/reqs/req-longchat.json"

say "===== 阶段 B9: 并发 ====="
conc() { # name n
  local name=$1 n=$2 i pids=()
  local t0 t1 ms
  t0=$(date +%s%N)
  for i in $(seq 1 "$n"); do
    curl -s -m 900 -o "$R/http/conc-$name-$i.body" -w '%{http_code} %{time_total}\n' \
      -X POST -H 'Content-Type: application/json' -d @"$R/reqs/req-count.json" \
      "$BASE/v1/chat/completions" > "$R/http/conc-$name-$i.meta" 2>&1 &
    pids[$i]=$!
  done
  for i in $(seq 1 "$n"); do wait "${pids[$i]}"; done
  t1=$(date +%s%N)
  ms=$(( (t1 - t0) / 1000000 ))
  record conc "$name" "$n" "${ms}ms"
  say "  [conc-$name] n=$n wall=${ms}ms"
}
conc c4 4
conc c8 8

nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader > "$R/gpu-after-serve.txt" 2>/dev/null || true
kill $SPID 2>/dev/null
sleep 3

say "===== 阶段 C: one-shot 长上下文标定 ====="
oneshot prefill-4k --max-context 16384 --max-new 128 --messages "$R/reqs/prompt-4k.json"
oneshot prefill-12k --max-context 16384 --max-new 128 --messages "$R/reqs/prompt-12k.json"
oneshot prefill-28k --max-context 32768 --max-new 128 --messages "$R/reqs/prompt-28k.json"
oneshot nodraft-4k --max-context 16384 --max-new 128 --spec none --messages "$R/reqs/prompt-4k.json"
oneshot nodraft-12k --max-context 16384 --max-new 128 --spec none --messages "$R/reqs/prompt-12k.json"

say "===== 完成 $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
echo DONE > "$R/STATUS"
