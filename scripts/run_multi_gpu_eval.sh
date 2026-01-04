#!/usr/bin/env bash
set -euo pipefail

# Run multiple OmniGibson evals in parallel (one task per GPU), each connecting to its own policy websocket server.
#
# Usage (recommended: edit the USER CONFIG below, then just run):
#   bash scripts/run_multi_gpu_eval.sh
#
# Override tasks via CLI args if you want a subset:
#   bash scripts/run_multi_gpu_eval.sh freeze_pies make_microwave_popcorn

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# =========================
# USER CONFIG (edit here)
# =========================
# Split GPUs (global GPU indices):
# - servers run on CFG_SERVER_GPUS
# - eval (Isaac Sim) runs on CFG_EVAL_GPUS
CFG_SERVER_GPUS="0 1 2 3"
CFG_EVAL_GPUS="4 5 6 7"
# Path to your checkpoint directory.
CFG_CHECKPOINT_DIR="/data2/junjie_data/weights/behavior_submission/checkpoint_1"
# Optional: enable multi-checkpoint serving (recommended when you have checkpoint_1..4).
# The server will switch checkpoints based on task_id embedded in observations.
# Set empty ("") to disable and always use CFG_CHECKPOINT_DIR for every task.
CFG_TASK_CHECKPOINT_MAPPING_JSON="${ROOT_DIR}/task_checkpoint_mapping.json"
# Policy config name passed to serve_b1k.py
CFG_POLICY_CONFIG="pi_behavior_b1k_fast"
# Base port; server index i uses (BASE_PORT + i)
CFG_BASE_PORT=8001
# Policy server JAX memory fraction (serve_b1k.py defaults to 0.5)
CFG_SERVER_XLA_MEM_FRACTION="0.9"
# Which instances to eval per task
CFG_EVAL_INSTANCE_IDS='[0,1,2,3]'
# Run Isaac Sim headless (recommended for multi-GPU nodes where only GPU0 may be wired to a display)
CFG_HEADLESS=true
# Before starting, kill any leftover servers/evals from previous runs (frees GPU memory / cached weights).
CFG_CLEAN_BEFORE_START=false
# Where to write logs/videos. Empty => ${ROOT_DIR}/eval_logs_multi
CFG_LOG_ROOT=""

# Task list. Will be assigned to EVAL_GPUS round-robin.
# If you want to run a subset, just delete items from this list
# (or pass tasks as CLI args to override).
CFG_TASKS=(
  "turning_on_radio"
  "picking_up_trash"
  "putting_away_Halloween_decorations"
  "cleaning_up_plates_and_food"
  "can_meat"
  "setting_mousetraps"
  "hiding_Easter_eggs"
  "picking_up_toys"
  "rearranging_kitchen_furniture"
  "putting_up_Christmas_decorations_inside"
  "set_up_a_coffee_station_in_your_kitchen"
  "putting_dishes_away_after_cleaning"
  "preparing_lunch_box"
  "loading_the_car"
  "carrying_in_groceries"
  "bringing_in_wood"
  "moving_boxes_to_storage"
  "bringing_water"
  "tidying_bedroom"
  "outfit_a_basic_toolbox"
  "sorting_vegetables"
  "collecting_childrens_toys"
  "putting_shoes_on_rack"
  "boxing_books_up_for_storage"
  "storing_food"
  "clearing_food_from_table_into_fridge"
  "assembling_gift_baskets"
  "sorting_household_items"
  "getting_organized_for_work"
  "clean_up_your_desk"
  "setting_the_fire"
  "clean_boxing_gloves"
  "wash_a_baseball_cap"
  "wash_dog_toys"
  "hanging_pictures"
  "attach_a_camera_to_a_tripod"
  "clean_a_patio"
  "clean_a_trumpet"
  "spraying_for_bugs"
  "spraying_fruit_trees"
  "make_microwave_popcorn"
  "cook_cabbage"
  "chop_an_onion"
  "slicing_vegetables"
  "chopping_wood"
  "cook_hot_dogs"
  "cook_bacon"
  "freeze_pies"
  "canning_food"
  "make_pizza"
)

# =========================
# End USER CONFIG
# =========================

LOG_ROOT="${CFG_LOG_ROOT:-${ROOT_DIR}/eval_logs_multi}"

if [[ -z "${CFG_CHECKPOINT_DIR}" ]]; then
  echo "ERROR: CFG_CHECKPOINT_DIR is required (path to checkpoint directory)." >&2
  echo "Example:" >&2
  echo "  Edit CFG_CHECKPOINT_DIR in scripts/run_multi_gpu_eval.sh" >&2
  exit 2
fi

if [[ -n "${CFG_TASK_CHECKPOINT_MAPPING_JSON}" ]] && [[ ! -f "${CFG_TASK_CHECKPOINT_MAPPING_JSON}" ]]; then
  echo "ERROR: CFG_TASK_CHECKPOINT_MAPPING_JSON not found: ${CFG_TASK_CHECKPOINT_MAPPING_JSON}" >&2
  echo "Fix it by editing CFG_TASK_CHECKPOINT_MAPPING_JSON (or set it to empty to disable multi-checkpoint)." >&2
  exit 2
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: uv not found in PATH. Install uv or run from the environment where uv is available." >&2
  exit 2
fi

HEADLESS_LC="$(echo "${CFG_HEADLESS}" | tr '[:upper:]' '[:lower:]')"
if [[ "${HEADLESS_LC}" != "true" && "${HEADLESS_LC}" != "1" && "${HEADLESS_LC}" != "t" ]]; then
  if ! command -v xvfb-run >/dev/null 2>&1; then
    echo "ERROR: xvfb-run not found (required when HEADLESS=false)." >&2
    echo "Install it (e.g., sudo apt-get install -y xvfb) or set HEADLESS=true." >&2
    exit 2
  fi
fi

mkdir -p "${LOG_ROOT}"

# Parse GPU lists into arrays
read -r -a SERVER_GPUS <<< "${CFG_SERVER_GPUS}"
read -r -a EVAL_GPUS <<< "${CFG_EVAL_GPUS}"

NUM_SERVER_GPUS="${#SERVER_GPUS[@]}"
NUM_EVAL_GPUS="${#EVAL_GPUS[@]}"

if [[ "${NUM_SERVER_GPUS}" -le 0 ]]; then
  echo "ERROR: SERVER_GPUS is empty." >&2
  exit 2
fi
if [[ "${NUM_EVAL_GPUS}" -le 0 ]]; then
  echo "ERROR: EVAL_GPUS is empty." >&2
  exit 2
fi

# Sanity check: no overlap between server and eval GPU lists (recommended).
for sgpu in "${SERVER_GPUS[@]}"; do
  for egpu in "${EVAL_GPUS[@]}"; do
    if [[ "${sgpu}" == "${egpu}" ]]; then
      echo "ERROR: GPU ${sgpu} is listed in both SERVER_GPUS and EVAL_GPUS. Please split them." >&2
      exit 2
    fi
  done
done

# Cleanup helpers
kill_matching_pids() {
  local pattern="$1"
  local desc="$2"
  local pids
  pids="$(pgrep -u "$(id -u)" -f "${pattern}" || true)"
  if [[ -z "${pids}" ]]; then
    return 0
  fi
  echo "Found existing ${desc}: ${pids}. Terminating..."
  kill ${pids} >/dev/null 2>&1 || true
  sleep 2
  pids="$(pgrep -u "$(id -u)" -f "${pattern}" || true)"
  if [[ -n "${pids}" ]]; then
    echo "Force killing ${desc}: ${pids}"
    kill -9 ${pids} >/dev/null 2>&1 || true
  fi
}

# Optionally kill stale processes from previous runs to free GPU memory.
CLEAN_BEFORE_START_LC="$(echo "${CFG_CLEAN_BEFORE_START}" | tr '[:upper:]' '[:lower:]')"
if [[ "${CLEAN_BEFORE_START_LC}" == "true" || "${CLEAN_BEFORE_START_LC}" == "1" || "${CLEAN_BEFORE_START_LC}" == "t" ]]; then
  echo "Cleaning up old servers/evals from previous runs..."
  # Kill eval processes first (they are the heavy Isaac Sim clients).
  kill_matching_pids "BEHAVIOR-1K/OmniGibson/omnigibson/learning/eval\\.py" "eval.py processes" || true
  # Kill any serve_b1k servers on the ports we may use.
  for server_idx in $(seq 0 $(( NUM_SERVER_GPUS - 1 ))); do
    port=$(( CFG_BASE_PORT + server_idx ))
    kill_matching_pids "scripts/serve_b1k\\.py.*--port[= ]${port}" "serve_b1k.py server on port ${port}" || true
  done
fi

# Build task assignment per EVAL GPU.
# We always end up with an associative array EVAL_GPU_TASKS_CSV[gpu]="task1,task2,..."
declare -A EVAL_GPU_TASKS_CSV

TASKS_FROM_ARGS=("$@")
if [[ "${#TASKS_FROM_ARGS[@]}" -gt 0 ]]; then
  # CLI args override everything: assign round-robin to EVAL_GPUS.
  for idx in "${!TASKS_FROM_ARGS[@]}"; do
    gpu="${EVAL_GPUS[$(( idx % NUM_EVAL_GPUS ))]}"
    task="${TASKS_FROM_ARGS[$idx]}"
    cur="${EVAL_GPU_TASKS_CSV[$gpu]-}"
    if [[ -z "${cur}" ]]; then
      EVAL_GPU_TASKS_CSV["$gpu"]="${task}"
    else
      EVAL_GPU_TASKS_CSV["$gpu"]="${cur},${task}"
    fi
  done
else
  # No CLI tasks: use CFG_TASKS.
  if [[ "${#CFG_TASKS[@]}" -gt 0 ]]; then
    for idx in "${!CFG_TASKS[@]}"; do
      gpu="${EVAL_GPUS[$(( idx % NUM_EVAL_GPUS ))]}"
      task="${CFG_TASKS[$idx]}"
      cur="${EVAL_GPU_TASKS_CSV[$gpu]-}"
      if [[ -z "${cur}" ]]; then
        EVAL_GPU_TASKS_CSV["$gpu"]="${task}"
      else
        EVAL_GPU_TASKS_CSV["$gpu"]="${cur},${task}"
      fi
    done
  else
    echo "ERROR: No tasks provided." >&2
    echo "Provide tasks as CLI args, OR set CFG_TASKS in scripts/run_multi_gpu_eval.sh" >&2
    exit 2
  fi
fi

SERVER_PIDS=()

cleanup() {
  # Kill servers if still running
  for pid in "${SERVER_PIDS[@]:-}"; do
    kill "${pid}" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT INT TERM

wait_for_healthz() {
  local host="$1"
  local port="$2"
  local timeout_s="${3:-120}"
  local start
  start="$(date +%s)"
  while true; do
    if curl -sf "http://${host}:${port}/healthz" >/dev/null 2>&1; then
      return 0
    fi
    local now
    now="$(date +%s)"
    if (( now - start > timeout_s )); then
      echo "ERROR: server health check timed out for ${host}:${port}" >&2
      return 1
    fi
    sleep 1
  done
}

# Determine which EVAL GPUs are actually used (have tasks assigned).
USED_EVAL_GPUS=()
for egpu in "${EVAL_GPUS[@]}"; do
  if [[ -n "${EVAL_GPU_TASKS_CSV[$egpu]-}" ]]; then
    USED_EVAL_GPUS+=("${egpu}")
  fi
done

if [[ "${#USED_EVAL_GPUS[@]}" -le 0 ]]; then
  echo "ERROR: No EVAL GPU has tasks assigned. Check CFG_TASKS / CLI args." >&2
  exit 2
fi

NUM_SERVERS_TO_START="${#USED_EVAL_GPUS[@]}"
if [[ "${NUM_SERVERS_TO_START}" -gt "${NUM_SERVER_GPUS}" ]]; then
  NUM_SERVERS_TO_START="${NUM_SERVER_GPUS}"
fi

echo "Starting ${NUM_SERVERS_TO_START} policy servers on GPUs: ${SERVER_GPUS[*]:0:${NUM_SERVERS_TO_START}}"
for server_idx in $(seq 0 $(( NUM_SERVERS_TO_START - 1 ))); do
  server_gpu="${SERVER_GPUS[$server_idx]}"
  port=$(( CFG_BASE_PORT + server_idx ))
  server_log="${LOG_ROOT}/server_gpu${server_gpu}_port${port}.log"

  # Pin JAX to a single GPU via CUDA_VISIBLE_DEVICES.
  # Server GPUs are dedicated, so we can raise XLA_PYTHON_CLIENT_MEM_FRACTION to avoid JAX OOM on checkpoint switches.
  (
    cd "${ROOT_DIR}"
    extra_args=()
    if [[ -n "${CFG_TASK_CHECKPOINT_MAPPING_JSON}" ]]; then
      extra_args+=(--task-checkpoint-mapping "${CFG_TASK_CHECKPOINT_MAPPING_JSON}")
    fi
    CUDA_VISIBLE_DEVICES="${server_gpu}" \
    XLA_PYTHON_CLIENT_MEM_FRACTION="${CFG_SERVER_XLA_MEM_FRACTION}" \
    uv run scripts/serve_b1k.py \
      --port "${port}" \
      "${extra_args[@]}" \
      policy:checkpoint \
      --policy.config "${CFG_POLICY_CONFIG}" \
      --policy.dir "${CFG_CHECKPOINT_DIR}"
  ) >"${server_log}" 2>&1 &

  SERVER_PIDS+=("$!")
done

echo "Waiting for servers to become healthy..."
for server_idx in $(seq 0 $(( NUM_SERVERS_TO_START - 1 ))); do
  port=$(( CFG_BASE_PORT + server_idx ))
  wait_for_healthz "127.0.0.1" "${port}" 180
done

echo "Running evals on GPUs: ${USED_EVAL_GPUS[*]} (Isaac Sim) ..."

EVAL_WORKER_PIDS=()
worker_idx=0
for eval_gpu in "${USED_EVAL_GPUS[@]}"; do
  server_idx=$(( worker_idx % NUM_SERVERS_TO_START ))
  port=$(( CFG_BASE_PORT + server_idx ))
  server_gpu="${SERVER_GPUS[$server_idx]}"
  tasks_csv="${EVAL_GPU_TASKS_CSV[$eval_gpu]}"

  (
    cd "${ROOT_DIR}"
    export OMNI_KIT_ACCEPT_EULA=YES
    export OMNIGIBSON_SKIP_VIEWPORT_WAIT=1
    # IMPORTANT: Do NOT set CUDA_VISIBLE_DEVICES for Isaac Sim / Omniverse.
    # Omniverse uses Vulkan GPU enumeration, and CUDA_VISIBLE_DEVICES can put CUDA interop into a bad state:
    #   "Setting CUDA_VISIBLE_DEVICES can lead to undesired behavior or crashes."
    # Instead, select the GPU via OMNIGIBSON_GPU_ID (global GPU index as shown in the Vulkan table).
    unset CUDA_VISIBLE_DEVICES || true
    export OMNIGIBSON_GPU_ID="${eval_gpu}"

    # Reuse appdata per GPU (NOT per task) to avoid re-downloading extensions / re-compiling shaders for every task.
    # This directory is safe because we run only one eval process per GPU at a time.
    gpu_appdata_dir="${LOG_ROOT}/omnigibson_appdata_gpu${eval_gpu}"
    mkdir -p "${gpu_appdata_dir}"
    export OMNIGIBSON_APPDATA_PATH="${gpu_appdata_dir}"

    IFS=',' read -r -a TASKS_FOR_GPU <<< "${tasks_csv}"
    for raw_task in "${TASKS_FOR_GPU[@]}"; do
      task="$(echo "${raw_task}" | xargs)"
      [[ -z "${task}" ]] && continue

      echo "[EVAL GPU ${eval_gpu}] Starting task '${task}' using server GPU ${server_gpu} (port ${port})..."

      run_log_dir="${LOG_ROOT}/${task}_gpu${eval_gpu}"
      mkdir -p "${run_log_dir}"

      eval_log="${run_log_dir}/eval.log"
      if [[ "${HEADLESS_LC}" == "true" || "${HEADLESS_LC}" == "1" || "${HEADLESS_LC}" == "t" ]]; then
        python \
          BEHAVIOR-1K/OmniGibson/omnigibson/learning/eval.py \
            headless=true \
            policy=websocket \
            model.host=127.0.0.1 model.port="${port}" \
            task.name="${task}" \
            log_path="${run_log_dir}" \
            eval_instance_ids="${CFG_EVAL_INSTANCE_IDS}" \
          >"${eval_log}" 2>&1
      else
        xvfb-run -a -s "-screen 0 1280x720x24" \
          python \
          BEHAVIOR-1K/OmniGibson/omnigibson/learning/eval.py \
            headless=false \
            policy=websocket \
            model.host=127.0.0.1 model.port="${port}" \
            task.name="${task}" \
            log_path="${run_log_dir}" \
            eval_instance_ids="${CFG_EVAL_INSTANCE_IDS}" \
          >"${eval_log}" 2>&1
      fi

      echo "[EVAL GPU ${eval_gpu}] Finished task '${task}'. Logs: ${run_log_dir}"
    done
  ) &

  EVAL_WORKER_PIDS+=("$!")
  worker_idx=$(( worker_idx + 1 ))
done

for pid in "${EVAL_WORKER_PIDS[@]}"; do
  wait "${pid}"
done

echo "All tasks finished. Logs at: ${LOG_ROOT}"


