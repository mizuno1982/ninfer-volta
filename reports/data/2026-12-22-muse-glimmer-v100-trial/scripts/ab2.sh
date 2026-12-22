#!/usr/bin/env bash
# Muse Glimmer: 显式 --spec dflash2 能否在 --max-concurrency 8 下保留草稿并保住并发吞吐
set -uo pipefail
R=/results
M=/models/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer
MODEL=Muse-Glimmer-1.5-30B-Uncensored
BASE=http://127.0.0.1:8081
mkdir -p "$R/ab2"
export TZ=Asia/Shanghai

req() { curl -s -m 900 -o "$R/ab2/$1.body" -w '%{http_code} %{time_total}\n' \
    -X POST -H 'Content-Type: application/json' -d @/mnt/req-count.json "$BASE/v1/chat/completions" \
    > "$R/ab2/$1.meta" 2>&1; }

run_serve() { # name concurrency [extra...]
  local name=$1 c=$2; shift 2
  local pid i pids=()
  /opt/ninfer/sm70/ninfer-serve "$M" \
    --devices 0,1 --tensor-parallel --max-context 16384 \
    --host 127.0.0.1 --port 8081 --model-id "$MODEL" \
    --vision --media-urls 20M \
    --max-concurrency "$c" --default-max-tokens 2048 \
    --log-stats-interval-ms 1000 "$@" > "$R/ab2/$name.serve.log" 2>&1 &
  pid=$!
  for i in $(seq 1 100); do
    sleep 2
    if ! kill -0 $pid 2>/dev/null; then
      echo "  [$name] serve died:"; head -4 "$R/ab2/$name.serve.log"; return 1
    fi
    if curl -s -m 3 "$BASE/v1/models" 2>/dev/null | grep -q "\"$MODEL\""; then
      echo "  [$name] ready after $((i * 2))s (conc=$c, extra: $*)"; break
    fi
  done
  grep -oE "Muse Glimmer: (context-lookup[^,]*|DFlash2 drafter[^,]*)" "$R/ab2/$name.serve.log" \
    | head -2 | sed 's/^/    engine: /'
  req "$name.single" /mnt/req-count.json
  echo "    single: $(cat "$R/ab2/$name.single.meta")"
  for i in 1 2 3 4 5 6 7 8; do
    req "$name.c8-$i" /mnt/req-count.json &
    pids[$i]=$!
  done
  for i in 1 2 3 4 5 6 7 8; do wait "${pids[$i]}"; done
  echo "    8-way metas:"; for i in 1 2 3 4 5 6 7 8; do echo "      $(cat "$R/ab2/$name.c8-$i.meta")"; done
  kill $pid 2>/dev/null
  sleep 3
}

run_serve spec8 8 --spec dflash2
echo "AB2 DONE"
echo DONE > "$R/AB2_STATUS"
