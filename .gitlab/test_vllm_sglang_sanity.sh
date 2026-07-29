#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# 1-prefill / 1-decode NIXL KV-transfer sanity for vLLM or SGLang.
#
# Runs INSIDE the per-PR framework image on a GPU node. The image carries the freshly
# built NIXL wheels; the test model (NIXL_SANITY_MODEL_ID) is prefetched at runtime rather
# than baked into the image. Brings up a prefill instance and a decode instance wired
# through the framework's NIXL disaggregation path, sends one request, and asserts a
# non-empty completion came back through the transfer.
#
# Usage: test_vllm_sglang_sanity.sh <vllm|sglang>
set -euo pipefail

FRAMEWORK="${1:?usage: test_vllm_sglang_sanity.sh <vllm|sglang>}"
# Weights are NOT baked into the base image (keeps it small / the pull fast); vllm/sglang
# resolve the model by its HuggingFace repo id from the cache prefetched below.
MODEL="${NIXL_SANITY_MODEL_ID:?NIXL_SANITY_MODEL_ID not set (set by the base image)}"

# Multiple sanity jobs can share a SLURM node (8 GPUs, 2 per job) and the srun/enroot
# containers use HOST networking, so fixed ports would collide across concurrent jobs.
# Reuse the CI helper (from the workspace copied into the image) to hand out free TCP
# ports that roll over. common.sh references unset env vars (CI_CONCURRENT_ID/
# EXECUTOR_NUMBER) at source time, so disable nounset while sourcing, then restore it.
#
# Neither CI_CONCURRENT_ID nor EXECUTOR_NUMBER is set inside the enroot container, so
# common.sh would fall back to a random concurrency id over its FULL port space (base
# ports up to ~65500). SGLang derives internal ports from the server port (e.g.
# SGLANG_GRPC_PORT = port + 10000), which overflows 65535 for base ports > 55535 and
# kills the server on startup. Pin the id so every handed-out port stays <= 55500.
CI_CONCURRENT_ID="${CI_CONCURRENT_ID:-$((RANDOM % 45))}"
export CI_CONCURRENT_ID
set +u
# shellcheck disable=SC1091
. /workspace/nixl/.ci/scripts/common.sh
set -u
PREFILL_PORT="${PREFILL_PORT:-$(get_next_tcp_port)}"
DECODE_PORT="${DECODE_PORT:-$(get_next_tcp_port)}"
PROXY_PORT="${PROXY_PORT:-$(get_next_tcp_port)}"
PROMPT="${PROMPT:-San Francisco is a}"
SERVER_TIMEOUT="${SERVER_TIMEOUT:-300}"
# Fraction of GPU memory each server may claim. The frameworks default to ~0.9, which
# demands nearly the whole GPU to be free at startup; on the shared GB200 CI nodes other
# processes may already hold GPU memory, and the sanity model needs only a small slice
# anyway (0.3 of a 186 GiB GB200 is ~56 GiB, ample for 8B weights + KV cache).
GPU_MEM_FRACTION="${GPU_MEM_FRACTION:-0.3}"
PROXY_TIMEOUT="${PROXY_TIMEOUT:-120}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-120}"

# SGLang gsm8k accuracy test (runs through the PD router). Dataset is baked into the
# image (.ci/dockerfiles/Dockerfile.sglang-base) so the test never downloads at runtime.
# GSM8K_MIN_ACCURACY is a correctness floor: Qwen3-8B clears 0.9 on a healthy NIXL
# transfer (0.8 leaves headroom for run-to-run variance), while a broken transfer
# collapses toward 0.
GSM8K_DATA_PATH="${GSM8K_DATA_PATH:-/opt/gsm8k/test.jsonl}"
GSM8K_NUM_QUESTIONS="${GSM8K_NUM_QUESTIONS:-200}"
GSM8K_MIN_ACCURACY="${GSM8K_MIN_ACCURACY:-0.8}"

log() { echo "[sanity:${FRAMEWORK}] $*"; }

# Per-request curl caps so a stalled/half-open connection can't hang past the loop's
# timeout budget (each loop iteration is accounted as ~1s).
CURL_OPTS=(--connect-timeout 5 --max-time 30)

wait_for() {  # wait_for <url> <timeout_s>
  local url="$1" t="${2:-180}" i=0
  until curl -sf "${CURL_OPTS[@]}" "$url" >/dev/null 2>&1; do
    i=$((i + 1))
    if [ "$i" -ge "$t" ]; then
      log "timeout (${t}s) waiting for ${url}"
      return 1
    fi
    sleep 1
  done
  log "ready: ${url}"
}

# Servers are started with setsid so each gets its own process group; cleanup signals the
# whole group so forked engine/worker subprocesses can't survive and keep holding GPUs on
# the shared SLURM node.
pids=()
cleanup() {
  for p in "${pids[@]:-}"; do
    kill -TERM -- "-$p" 2>/dev/null || true
  done
}
trap cleanup EXIT

# Pick the two GPUs the prefill and decode servers run on. Pinning them to indices 0 and 1
# made this job ignore its own SLURM allocation: the node has 4 GB200s and the job requests
# --gres=gpu:2, but the enroot container is not device-constrained (nvidia-smi -L lists all
# four cards), so index 0 is the node's first physical GPU regardless of which two SLURM
# handed out. When the allocation was not 0 and 1, the servers landed on another tenant's
# cards -- the prefill saw ~15 GiB free of 186 GiB while its sibling card was untouched, then
# died with "Not enough memory" (SGLang) or a free-memory ValueError (vLLM), and the health
# check burned its full timeout waiting on a process that was already gone.
#
# So prefer the allocation SLURM gave us. If it is not visible in the environment, fall back
# to the two emptiest visible cards, which at least avoids the cards someone else is already
# using. Either way the pick is checked for free memory up front, so a doomed run fails in
# seconds with the per-GPU numbers instead of after the health-check timeout.
#
# The pick is handed to the servers as an nvidia-smi index, not a UUID: vLLM parses
# CUDA_VISIBLE_DEVICES with int() (platforms/interface.py, device_id_to_physical_device_id)
# and dies on a UUID, though SGLang accepts one. CUDA_DEVICE_ORDER below keeps those indices
# meaning the same card in both tools. UUIDs are still used internally to tell the devices
# apart, since an index and a UUID can name the same GPU.
select_gpus() {
  GPU_TABLE="$(nvidia-smi --query-gpu=index,uuid,memory.free,memory.total \
                          --format=csv,noheader,nounits)" \
  GPU_MEM_FRACTION="$GPU_MEM_FRACTION" python3 - <<'PY'
import os
import sys

frac = float(os.environ["GPU_MEM_FRACTION"])
gpus = []
for line in os.environ["GPU_TABLE"].splitlines():
    if not line.strip():
        continue
    idx, uuid, free, total = (f.strip() for f in line.split(","))
    gpus.append({"idx": idx, "uuid": uuid, "free": int(free), "total": int(total)})


def fits(gpu):
    # Both frameworks size their allocation as a fraction of the card total, so a GPU only
    # fits a server if it currently has that much free; 1 GiB of slack covers the context.
    return gpu["free"] >= frac * gpu["total"] + 1024


# SLURM advertises the allocation as device indices (or UUIDs) in one of these; the first
# that names at least two devices wins. CUDA_VISIBLE_DEVICES comes last because a stale
# value inherited from the surrounding environment is likelier than a stale SLURM_* one.
source, wanted = "free-memory", []
for var in ("SANITY_GPUS", "SLURM_STEP_GPUS", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES"):
    names = [n for n in os.environ.get(var, "").replace(",", " ").split() if n]
    if len(names) >= 2:
        source, wanted = var, names
        break

by_name = {}
for gpu in gpus:
    by_name[gpu["idx"]] = gpu
    by_name[gpu["uuid"]] = gpu

if wanted:
    missing = [n for n in wanted if n not in by_name]
    if missing:
        sys.exit("{} names devices this node does not expose: {}".format(
            source, ", ".join(missing)))
    # An index and a UUID can name the same card, so de-duplicate on the resolved device
    # rather than on the name. Putting both servers on one GPU would still pass the
    # per-GPU memory check below and could even run green without ever moving a KV block
    # between devices, which is the whole point of the test.
    chosen, seen = [], set()
    for name in wanted:
        gpu = by_name[name]
        if gpu["uuid"] not in seen:
            seen.add(gpu["uuid"])
            chosen.append(gpu)
    if len(chosen) < 2:
        sys.exit("{} names only one distinct GPU: {}".format(source, " ".join(wanted)))
    chosen = chosen[:2]
else:
    chosen = sorted((g for g in gpus if fits(g)), key=lambda g: -g["free"])[:2]

detail = ", ".join("{idx}/{uuid}: {free}/{total} MiB free".format(**g) for g in gpus)
if len(chosen) < 2:
    sys.exit("need 2 GPUs with at least {} of their memory free, found {} ({})".format(
        frac, len(chosen), detail or "no GPUs visible"))
if not all(fits(g) for g in chosen):
    sys.exit("GPUs selected via {} do not have {} of their memory free -- another process "
             "is using them ({})".format(source, frac, detail))
print(chosen[0]["idx"], chosen[0]["uuid"], chosen[1]["idx"], chosen[1]["uuid"], source)
PY
}

log "model: ${MODEL}"
nvidia-smi -L
# nvidia-smi always enumerates in PCI bus order, CUDA defaults to ordering by device
# capability, so pin CUDA to the same order to keep an index meaning the same card in both.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU_PAIR="$(select_gpus)"
read -r PREFILL_GPU PREFILL_UUID DECODE_GPU DECODE_UUID GPU_SOURCE <<<"$GPU_PAIR"
log "GPUs chosen via ${GPU_SOURCE} -- prefill: ${PREFILL_GPU} (${PREFILL_UUID}), decode: ${DECODE_GPU} (${DECODE_UUID})"
python3 -c "import nixl; from importlib.metadata import version; print('nixl', version('nixl'))"

# Prefetch the model weights before launching the servers. The weights are not baked into
# the image, and vllm/sglang otherwise discover the cache miss deep in their own startup
# path (burning the health-check timeout); an explicit download fails fast and clearly.
# huggingface_hub ships in both framework images, so no extra install is needed.
#
# HF_ENDPOINT (set by the CI step to SANITY_HF_ENDPOINT, the internal HuggingFace mirror)
# routes the pull through the mirror instead of huggingface.co, which rate-limits the shared
# CI egress IP; huggingface_hub reads it from the environment, and the mirror allows anonymous
# reads so no token is needed. Unset (e.g. a local run) it falls back to huggingface.co. The
# long HF_HUB_*_TIMEOUT values keep the mirror's cold-cache first fetch from tripping the
# default (10s) metadata/download timeouts.
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-86400}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-86400}"
log "prefetching ${MODEL}"
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL}')"

if [ "$FRAMEWORK" = "vllm" ]; then
  python3 -c "from importlib.metadata import version; print('vllm', version('vllm'))"

  # Prefill and decode are co-located on one node, so each needs its own NIXL
  # side-channel handshake port (default 5600 for both -> "Address already in use"),
  # and they must be host-unique so concurrent jobs on the same node don't collide.
  PREFILL_SIDE_PORT="$(get_next_tcp_port)"
  DECODE_SIDE_PORT="$(get_next_tcp_port)"
  setsid env CUDA_VISIBLE_DEVICES="$PREFILL_GPU" VLLM_NIXL_SIDE_CHANNEL_PORT="$PREFILL_SIDE_PORT" \
    vllm serve "$MODEL" --port "$PREFILL_PORT" \
    --enforce-eager --gpu-memory-utilization "$GPU_MEM_FRACTION" \
    --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' &
  pids+=($!)

  setsid env CUDA_VISIBLE_DEVICES="$DECODE_GPU" VLLM_NIXL_SIDE_CHANNEL_PORT="$DECODE_SIDE_PORT" \
    vllm serve "$MODEL" --port "$DECODE_PORT" \
    --enforce-eager --gpu-memory-utilization "$GPU_MEM_FRACTION" \
    --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' &
  pids+=($!)

  wait_for "http://localhost:${PREFILL_PORT}/health" "$SERVER_TIMEOUT"
  wait_for "http://localhost:${DECODE_PORT}/health" "$SERVER_TIMEOUT"

  # toy_proxy_server.py was baked into the image at a fixed path by contrib/Dockerfile.vllm.
  # Its health endpoint is /healthcheck (polling /health only 404s until the timeout).
  setsid python3 /usr/local/bin/toy_proxy_server.py --port "$PROXY_PORT" \
    --prefiller-ports "$PREFILL_PORT" --decoder-ports "$DECODE_PORT" &
  pids+=($!)
  wait_for "http://localhost:${PROXY_PORT}/healthcheck" "$PROXY_TIMEOUT"
  ENDPOINT="http://localhost:${PROXY_PORT}/v1/completions"

elif [ "$FRAMEWORK" = "sglang" ]; then
  python3 -c "from importlib.metadata import version; print('sglang', version('sglang'))"

  # The prefill binds a bootstrap server on --disaggregation-bootstrap-port (default
  # 8998); make it host-unique so concurrent jobs on the same node don't collide. Both
  # sides are configured with the same port (decode connects to the prefill's bootstrap).
  BOOTSTRAP_PORT="$(get_next_tcp_port)"
  setsid env CUDA_VISIBLE_DEVICES="$PREFILL_GPU" python3 -m sglang.launch_server --model-path "$MODEL" \
    --mem-fraction-static "$GPU_MEM_FRACTION" \
    --disaggregation-mode prefill --disaggregation-transfer-backend nixl \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --trust-remote-code --host 0.0.0.0 --port "$PREFILL_PORT" &
  pids+=($!)

  setsid env CUDA_VISIBLE_DEVICES="$DECODE_GPU" python3 -m sglang.launch_server --model-path "$MODEL" \
    --mem-fraction-static "$GPU_MEM_FRACTION" \
    --disaggregation-mode decode --disaggregation-transfer-backend nixl \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --trust-remote-code --host 0.0.0.0 --port "$DECODE_PORT" &
  pids+=($!)

  wait_for "http://localhost:${PREFILL_PORT}/health" "$SERVER_TIMEOUT"
  wait_for "http://localhost:${DECODE_PORT}/health" "$SERVER_TIMEOUT"

  # Re-pick PROXY_PORT now that the SGLang servers are fully up. SGLang binds internal
  # ports derived from its base port (gRPC, ZMQ, etc.) that aren't visible to
  # get_next_tcp_port() until the servers are running; re-allocating here ensures the
  # router gets a port that doesn't collide with any of those.
  PROXY_PORT="$(get_next_tcp_port)"

  # sglang-router fronts the prefill/decode pair (replaces the removed in-core mini_lb).
  # Installed into the sglang weights-base image (contrib/Dockerfile.sglang-base).
  setsid python3 -m sglang_router.launch_router --pd-disaggregation \
    --prefill "http://localhost:${PREFILL_PORT}" \
    --decode "http://localhost:${DECODE_PORT}" \
    --host 0.0.0.0 --port "$PROXY_PORT" &
  pids+=($!)
  wait_for "http://localhost:${PROXY_PORT}/health" "$PROXY_TIMEOUT"
  ENDPOINT="http://localhost:${PROXY_PORT}/v1/completions"

else
  log "unknown framework: ${FRAMEWORK}"
  exit 2
fi

# The proxy/router may report /health ready before its workers are registered
# (the sglang-router initializes workers in the background and 503s with
# "No prefill workers available" until then). Wait until it actually serves a
# request before running the real check.
log "waiting for the proxy to accept requests"
i=0
until curl -sf "${CURL_OPTS[@]}" "$ENDPOINT" -H 'Content-Type: application/json' \
        -d "{\"model\":\"${MODEL}\",\"prompt\":\"hi\",\"max_tokens\":1,\"temperature\":0}" >/dev/null; do
  i=$((i + 1))
  if [ "$i" -ge "$REQUEST_TIMEOUT" ]; then
    log "timeout (${REQUEST_TIMEOUT}s) waiting for the proxy to serve a request"
    exit 1
  fi
  sleep 1
done
log "proxy is serving"

if [ "$FRAMEWORK" = "sglang" ]; then
  # Correctness check: run gsm8k through the PD router and assert accuracy. A healthy
  # NIXL KV transfer scores at the model baseline; a broken one collapses toward 0.
  log "running gsm8k accuracy (${GSM8K_NUM_QUESTIONS} questions) through the router"
  OUT="$(python3 -m sglang.test.few_shot_gsm8k \
    --num-questions "$GSM8K_NUM_QUESTIONS" \
    --host 127.0.0.1 --port "$PROXY_PORT" \
    --data-path "$GSM8K_DATA_PATH")"
  echo "$OUT"
  ACC="$(printf '%s\n' "$OUT" | sed -n 's/^Accuracy:[[:space:]]*\([0-9.]*\).*/\1/p' | tail -1)"
  [ -n "$ACC" ] || { log "could not parse gsm8k accuracy from output"; exit 1; }
  ACC="$ACC" THR="$GSM8K_MIN_ACCURACY" python3 - <<'PY'
import os
import sys

acc = float(os.environ["ACC"])
thr = float(os.environ["THR"])
print(f"[sanity] gsm8k accuracy={acc:.3f} threshold={thr:.3f}")
if acc < thr:
    print(f"[sanity] FAIL: accuracy {acc:.3f} below threshold {thr:.3f}")
    sys.exit(1)
print("[sanity] transfer OK")
PY

else
  # vLLM: assert a non-empty completion for our prompt through toy_proxy.
  log "sending completion request through the disaggregation proxy"
  RESP="$(curl -sf "${CURL_OPTS[@]}" "$ENDPOINT" -H 'Content-Type: application/json' \
    -d "{\"model\":\"${MODEL}\",\"prompt\":\"${PROMPT}\",\"max_tokens\":16,\"temperature\":0}")"
  echo "$RESP"
  RESP="$RESP" python3 - <<'PY'
import json
import os

resp = json.loads(os.environ["RESP"])
text = resp["choices"][0]["text"]
assert text and text.strip(), f"empty completion: {resp!r}"
print("[sanity] transfer OK, completion:", repr(text))
PY
fi

log "PASS"
