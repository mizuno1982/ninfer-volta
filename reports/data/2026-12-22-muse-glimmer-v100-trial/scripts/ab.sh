#!/usr/bin/env bash
# Muse Glimmer: serve 侧并发门槛对草稿 (DFlash2 / context lookup) 的影响 A/B
set -uo pipefail
R=/results
M=/models/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer
MODEL=Muse-Glimmer-1.5-30B-Uncensored
BASE=http://127.0.0.1:8081
mkdir -p "$R/ab"
export TZ=Asia/Shanghai

req() { # name datafile
  curl -s -m 900 -o "$R/ab/$1.body" -w '%{http_code} %{time_total}\n' \
    -X POST -H 'Content-Type: application/json' -d @"$2" "$BASE/v1/chat/completions" \
    > "$R/ab/$1.meta" 2>&1
}

run_serve() { # name concurrency
  local name=$1 c=$2 pid i pids=()
  /opt/ninfer/sm70/ninfer-serve "$M" \
    --devices 0,1 --tensor-parallel --max-context 16384 \
    --host 127.0.0.1 --port 8081 --model-id "$MODEL" \
    --vision --media-urls 20M \
    --max-concurrency "$c" --default-max-tokens 2048 \
    --log-stats-interval-ms 1000 > "$R/ab/$name.serve.log" 2>&1 &
  pid=$!
  for i in $(seq 1 100); do
    sleep 2
    if ! kill -0 $pid 2>/dev/null; then
      echo "  [$name] serve died:"; head -3 "$R/ab/$name.serve.log"; return 1
    fi
    if curl -s -m 3 "$BASE/v1/models" 2>/dev/null | grep -q "\"$MODEL\""; then
      echo "  [$name] ready after $((i * 2))s (max-concurrency=$c)"; break
    fi
  done
  grep -oE "Muse Glimmer: (context-lookup[^,]*|DFlash2 drafter[^,]*)" "$R/ab/$name.serve.log" \
    | head -2 | sed 's/^/    engine: /'
  req "$name.single" /mnt/req-count.json
  echo "    single: $(cat "$R/ab/$name.single.meta")"
  if [ "$c" -ge 2 ]; then
    for i in 1 2; do
      req "$name.c2-$i" /mnt/req-count.json &
      pids[$i]=$!
    done
    for i in 1 2; do wait "${pids[$i]}"; done
    echo "    pair:   $(cat "$R/ab/$name.c2-1.meta") | $(cat "$R/ab/$name.c2-2.meta")"
  fi
  kill $pid 2>/dev/null
  sleep 3
}

run_serve conc1 1
run_serve conc2 2
echo "AB DONE"
echo DONE > "$R/AB_STATUS"
