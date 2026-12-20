#!/usr/bin/env bash
# Container entrypoint for the Volta-only fork of NInfer-all. The image carries a single sm_70 build
# (Tesla V100); the entrypoint verifies the GPUs are compute capability 7.0 and runs that build, then
# runs one of:
#
#   run <model> [profile]     scripts/run.sh: the measured serving profiles (default: run qwen38-27b)
#   download <model>          scripts/download-model.sh into /models
#   ninfer | serve | perplexity | calibrate | ngram-profile [args]   the binary itself; serve
#                             listens on NINFER_HOST:NINFER_PORT unless the arguments or their
#                             --config files give host and port
#   anything else             executed as given
#
# This fork targets Tesla V100 only. Any GPU that is not compute capability 7.0 is rejected with a
# clear message -- use the parent NInfer-all image for other architectures. NINFER_IMAGE_ARCH=sm70
# skips detection; CUDA_VISIBLE_DEVICES hides a GPU from the container.
set -euo pipefail
home=/opt/ninfer
: "${NINFER_HOST:=0.0.0.0}" "${NINFER_PORT:=8080}"

# The build of one compute capability, or nothing for a non-Volta one.
build_of() {
  case "${1// /}" in
    7.0) printf 'sm70' ;;
  esac
}

select_arch() {
  if [[ -n "${NINFER_IMAGE_ARCH:-}" ]]; then
    printf '%s' "$NINFER_IMAGE_ARCH"
    return
  fi
  local capabilities
  if ! capabilities="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null)" ||
     [[ -z "$capabilities" ]]; then
    printf 'No GPU visible in the container. Start it with --gpus all (docker run) or a GPU\n' >&2
    printf 'reservation (compose), with the NVIDIA Container Toolkit installed on the host.\n' >&2
    exit 1
  fi
  # Volta-only: every visible GPU must be a Tesla V100 (compute capability 7.0).
  local capability
  while read -r capability; do
    [[ -n "$capability" ]] || continue
    if [[ -z "$(build_of "$capability")" ]]; then
      printf 'Compute capability %s is not supported: this is the Volta-only fork and runs on\n' "$capability" >&2
      printf 'Tesla V100 (compute capability 7.0) only. Use the parent NInfer-all image for other GPUs.\n' >&2
      exit 1
    fi
  done <<<"$capabilities"
  printf 'sm70'
}

command="${1:-run}"
(( $# )) && shift
case "$command" in
  download)
    exec "$home/download-model.sh" "$@" ;;
esac

arch="$(select_arch)"
bin="$home/$arch"
[[ -x "$bin/ninfer-serve" ]] || { printf 'This image has no %s build.\n' "$arch" >&2; exit 1; }

case "$command" in
  run)
    model="${1:-qwen38-27b}"
    graft_dir="${NINFER_GRAFT_DIR:-/grafts/$model}"
    exec env NINFER_SERVER="$bin/ninfer-serve" NINFER_GRAFT_DIR="$graft_dir" \
      "$home/run.sh" "$model" "${@:2}" ;;
  ninfer) exec "$bin/ninfer" "$@" ;;
  serve)
    # ninfer-serve binds 127.0.0.1 by default, which nothing outside the container reaches. The
    # container's address is the first configuration layer: the caller's --config files and
    # options override it. The artifact, when given, stays the first argument.
    if [[ $# -gt 0 && "$1" != -* ]]; then
      exec "$bin/ninfer-serve" "$1" \
        --config <(printf 'host = %s\nport = %s\n' "$NINFER_HOST" "$NINFER_PORT") "${@:2}"
    fi
    exec "$bin/ninfer-serve" \
      --config <(printf 'host = %s\nport = %s\n' "$NINFER_HOST" "$NINFER_PORT") "$@" ;;
  perplexity) exec "$bin/ninfer-perplexity" "$@" ;;
  calibrate) exec "$bin/ninfer-calibrate" "$@" ;;
  ngram-profile) exec "$bin/ninfer-ngram-profile" "$@" ;;
  *) exec "$command" "$@" ;;
esac
