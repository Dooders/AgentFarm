#!/usr/bin/env bash
# Run the inheritance dose ladder on one CPU-only machine in Google Cloud.
#
# Use it from Cloud Shell, which is already signed in. It needs no other file from the
# repository. RUN is stage1 or pilot:
#
#   bash ladder_cpu_run.sh check RUN     # is there enough CPU quota? Costs nothing
#   bash ladder_cpu_run.sh start RUN     # asks first, then starts the machine
#   bash ladder_cpu_run.sh status RUN    # progress so far (counts only, no results)
#   bash ladder_cpu_run.sh results RUN   # download everything, then delete the machine
#   bash ladder_cpu_run.sh stop RUN      # delete the machine now
#
#   stage1   seeds 11 to 40, every start and parent, plus 10 repeats of the pilot starts
#   pilot    seeds 1 to 6, 10 repeats. Already done once, on commit 96ff357
#
# Guide: docs/guides/gcp-spot-vm-sweep.md
# Protocol: docs/research/experiments/intrinsic_evolution/inheritance_dose_ladder.md
#
# A running machine is deleted after MAX_HOURS. One that finishes shuts down, and may leave
# its disk behind until you run results or stop. Results are kept in a storage bucket, which
# this script never deletes.

set -euo pipefail

ACTION="${1:-}"
RUN="${2:-}"
usage() { sed -n '2,17p' "$0"; exit 1; }
case "$RUN" in
  stage1) SEEDS="$(seq -s ' ' 11 40)"; default_machine=c4-standard-32; default_hours=8; DISK=200GB; PER_SEED=184 ;;
  pilot) SEEDS="1 2 3 4 5 6"; default_machine=c4-standard-8; default_hours=4; DISK=100GB; PER_SEED=120 ;;
  *) usage ;;
esac

PROJECT="${PROJECT:-agent-farm-experiments}"
ZONE="${ZONE:-us-central1-a}"
MACHINE="${MACHINE:-$default_machine}"
MAX_HOURS="${MAX_HOURS:-$default_hours}"
COMMIT="${COMMIT:-565c9574473fe6d1c0acf9acb0a100ac10f0c871}"   # recorded for Stage 1 on #1271

REGION="${ZONE%-*}"
VCPUS="${MACHINE##*-}"
VM="ladder-cpu-$RUN"
BUCKET="gs://${PROJECT}-ladder-cpu"
STORE="$BUCKET/$RUN"
# C4 machines only take the newer Hyperdisk. Older series such as N2 use the usual disk.
case "$MACHINE" in c4*) DISK_TYPE=hyperdisk-balanced ;; *) DISK_TYPE=pd-balanced ;; esac

free_quota() {  # reads "metric,limit,usage" lines. Prints what is free, or nothing if not listed
  awk -F, -v want="$1" '$1 == want { print int($2 - $3) }'
}

check_quota() {
  local format='csv[no-heading](quotas.metric,quotas.limit,quotas.usage)' project_quotas region_quotas all family short=0
  project_quotas="$(gcloud compute project-info describe --project="$PROJECT" --flatten='quotas[]' --format="$format")"
  region_quotas="$(gcloud compute regions describe "$REGION" --project="$PROJECT" --flatten='quotas[]' --format="$format")"
  all="$(free_quota CPUS_ALL_REGIONS <<<"$project_quotas")"
  family="$(free_quota "$(tr '[:lower:]' '[:upper:]' <<<"${MACHINE%%-*}")_CPUS" <<<"$region_quotas")"
  echo "$MACHINE needs $VCPUS vCPUs. Free: ${all:-not listed} in all regions, ${family:-not listed} for ${MACHINE%%-*} in $REGION."
  [[ -z "$all" || "$all" -ge "$VCPUS" ]] || short=1
  [[ -z "$family" || "$family" -ge "$VCPUS" ]] || short=1
  if (( short )); then
    echo "That is not enough. Ask for more here, then run this again:"
    echo "  https://console.cloud.google.com/iam-admin/quotas?project=$PROJECT"
    return 1
  fi
}

vm_state() {  # RUNNING, TERMINATED (stopped, disk kept) and so on. Nothing if there is no machine
  gcloud compute instances list --project="$PROJECT" --filter="name=$VM" --format='value(status)'
}

delete_vm() {
  if [[ -n "$(vm_state)" ]]; then
    gcloud compute instances delete "$VM" --project="$PROJECT" --zone="$ZONE" --quiet
  else
    echo "No machine is running."
  fi
}

write_startup_script() {  # everything below runs on the machine, as root
  cat <<EOF
#!/usr/bin/env bash
RUN="$RUN"
STORE="$STORE"
COMMIT="$COMMIT"
SEEDS="$SEEDS"
PER_SEED="$PER_SEED"
EOF
  cat <<'EOF'
set -uo pipefail
export PATH="$PATH:/snap/bin"   # where Ubuntu keeps gcloud
export HOME=/root PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORK="${WORK:-/opt/ladder}"
REPO="$WORK/AgentFarm"
OUT="$WORK/out"
mkdir -p "$OUT/logs" "$OUT/newborns" "$OUT/colonies/patchy" "$OUT/colonies/spread" "$WORK/colonies"

say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$OUT/status.txt"; }
upload() { gcloud storage rsync "$OUT" "$STORE" --recursive >/dev/null 2>&1; }
save_and_stop() {
  local meta=http://metadata.google.internal/computeMetadata/v1/instance
  for _ in 1 2 3 4 5; do
    # "saved" goes up only after everything else has, so it proves that nothing is missing.
    if upload && touch "$OUT/saved" && upload; then
      # Deleting itself needs a permission the machine may not have. Shutting down is the
      # fallback: the CPUs stop billing, and "results" or "stop" removes the disk.
      gcloud compute instances delete "$(hostname -s)" --quiet \
        --zone="$(curl -s -H Metadata-Flavor:Google "$meta/zone" | awk -F/ '{print $NF}')" >/dev/null 2>&1
      break
    fi
    sleep "${RETRY:-30}"
  done
  # If nothing could be saved, this keeps the disk. Starting the machine again retries.
  shutdown -h now
  exit 0
}
finish() { say "$1"; save_and_stop; }

# A restart must not run anything twice. It only saves what is on the disk.
if [ -e "$WORK/started" ]; then
  grep -qE ' (DONE|FAILED) ' "$OUT/status.txt" 2>/dev/null || say "FAILED the machine restarted before the run ended"
  save_and_stop
fi
touch "$WORK/started"

say "SETUP installing"
{
  snap install google-cloud-cli --classic >/dev/null 2>&1
  apt-get -o DPkg::Lock::Timeout=600 update -qq &&
  DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -qq git python3.12-venv python3-tk &&
  git clone -q https://github.com/Dooders/AgentFarm.git "$REPO" &&
  git -C "$REPO" checkout -q "$COMMIT" &&
  "${PYTHON312:-/usr/bin/python3.12}" -m venv "$WORK/venv" &&
  "$WORK/venv/bin/pip" install -q --upgrade pip &&
  "$WORK/venv/bin/pip" install -q -r "$REPO/requirements-lock.txt" &&
  "$WORK/venv/bin/pip" install -q --no-deps -e "$REPO"
} >"$OUT/logs/setup.log" 2>&1 || finish "FAILED setup. See logs/setup.log"

cd "$REPO" || finish "FAILED no repository"
# New bucket permissions can take a few minutes. Do not run anything that could not be saved.
for _ in $(seq 20); do upload && break; sleep "${RETRY:-30}"; done
upload || finish "FAILED cannot write to $STORE"

PY="$WORK/venv/bin/python"
LADDER="$REPO/scripts/run_inheritance_ladder.py"
{ git rev-parse HEAD; lscpu; free -g; "$PY" -m pip freeze; } >"$OUT/environment.txt" 2>&1

newborns() { "$PY" "$LADDER" newborns --colonies "$WORK/colonies" --output-dir "$OUT/newborns" --seeds "$@"; }
run_seed() {
  "$PY" "$LADDER" colonies --output-dir "$WORK/colonies" --seeds "$1" --restart-unfinished || return 1
  # Keep each colony's settings and birth log. Its checkpoint and database are too large.
  (cd "$WORK/colonies" && find . -path "*/seed_$1/*" -name '*.json*' -size -50M -exec cp --parents {} "$OUT/colonies" \;)
  if [ "$RUN" = stage1 ]; then newborns "$1" || return 1; fi
  newborns "$1" --starts cold dose_0 dose_1 --donors most_trained --steps 50 --long-starts --repeats 10
}
total=$(( PER_SEED * $(wc -w <<<"$SEEDS") ))
report() {
  echo "$(date -u +%H:%M:%S) newborn runs finished: $(cat "$OUT"/newborns/seed_*.jsonl 2>/dev/null | wc -l) of $total." \
    "Memory: $(free -g | awk '/^Mem/ { print $3 " of " $2 " GB used" }')" >"$OUT/progress.txt"
  upload || true
}
run_batch() {  # run_batch LIMIT SEED...: up to LIMIT seeds side by side
  local limit="$1" seed; shift
  for seed in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge "$limit" ]; do sleep "${POLL:-60}"; report; done
    ( run_seed "$seed" >>"$OUT/logs/seed_$seed.log" 2>&1; echo "$?" >"$OUT/logs/seed_$seed.exit" ) &
  done
  while [ -n "$(jobs -rp)" ]; do sleep "${POLL:-60}"; report; done
  wait
}
failed_seeds() { for seed in $SEEDS; do [ "$(cat "$OUT/logs/seed_$seed.exit" 2>/dev/null)" = 0 ] || echo "$seed"; done; }

# One vCPU stays free, or the machine stops answering.
limit=$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))
say "RUN $RUN: $(wc -w <<<"$SEEDS") seeds, up to $limit side by side"
begin=$(date +%s)
run_batch "$limit" $SEEDS
bad="$(failed_seeds | xargs)"
if [ -n "$bad" ]; then
  # The protocol allows a crashed seed to be re-run on the same commit. Fewer at once, in case
  # memory ran out. Newborns that were already recorded are kept.
  say "RETRY seeds $bad"
  run_batch 4 $bad
  bad="$(failed_seeds | xargs)"
fi
report
say "RUN took $(( ($(date +%s) - begin) / 60 )) minutes"

warnings=$(cat "$OUT"/logs/seed_*.log | grep -c "Training failed")
[ "$warnings" -gt 0 ] && say "WARNING $warnings training steps failed. See the seed logs"
# No results until every seed is in, so nobody sees them before a re-run.
[ -n "$bad" ] && finish "FAILED seeds $bad. Not analyzed. See their logs"

if [ "$RUN" = pilot ]; then
  "$PY" "$LADDER" food-check --colonies "$WORK/colonies" >"$OUT/food_check.txt" 2>&1
  "$PY" "$LADDER" pilot-check --newborns "$OUT/newborns" >"$OUT/pilot_check.txt" 2>&1
fi
"$PY" "$LADDER" analyze --newborns "$OUT/newborns" --output "$OUT/results.json" >"$OUT/analyze.txt" 2>&1 ||
  finish "FAILED analysis. The records are saved. See analyze.txt"
finish "DONE all seeds finished"
EOF
}

start() {
  check_quota
  if [[ -n "$(vm_state)" ]]; then echo "$VM already exists. Use status, results or stop."; return 1; fi
  if gcloud storage ls "$STORE/**" >/dev/null 2>&1; then
    echo "$STORE already holds results. Move or delete them first, so two runs are not mixed."
    return 1
  fi
  echo "This starts $RUN on one $MACHINE in $ZONE (project $PROJECT), for at most $MAX_HOURS hours."
  read -r -p "Type yes to start it: " answer
  [[ "$answer" == yes ]] || { echo "Nothing was started."; return 1; }

  gcloud services enable compute.googleapis.com storage.googleapis.com --project="$PROJECT"
  gcloud storage buckets describe "$BUCKET" >/dev/null 2>&1 ||
    gcloud storage buckets create "$BUCKET" --project="$PROJECT" --location="$REGION" \
      --uniform-bucket-level-access --public-access-prevention
  # Let the machine write to this one bucket.
  local number script
  number="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"
  gcloud storage buckets add-iam-policy-binding "$BUCKET" --role=roles/storage.objectAdmin \
    --member="serviceAccount:${number}-compute@developer.gserviceaccount.com" >/dev/null

  script="$(mktemp)"
  write_startup_script >"$script"
  gcloud compute instances create "$VM" --project="$PROJECT" --zone="$ZONE" \
    --machine-type="$MACHINE" --provisioning-model=STANDARD \
    --max-run-duration="${MAX_HOURS}h" --instance-termination-action=DELETE \
    --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
    --boot-disk-size="$DISK" --boot-disk-type="$DISK_TYPE" --scopes=cloud-platform \
    --metadata-from-file=startup-script="$script"
  rm -f "$script"
  echo "Started. You can close this window. Check back with: bash $0 status $RUN"
}

status() {
  gcloud storage cat "$STORE/status.txt" 2>/dev/null || echo "Nothing reported yet."
  gcloud storage cat "$STORE/progress.txt" 2>/dev/null || true
  case "$(vm_state)" in
    '') echo "The machine is gone, so nothing is billing except storage." ;;
    TERMINATED) echo "The machine has stopped. Its disk is kept until you run results or stop." ;;
    *) echo "The machine is running." ;;
  esac
}

results() {
  local folder="ladder_cpu_$RUN"
  if ! gcloud storage ls "$STORE/saved" >/dev/null 2>&1; then
    case "$(vm_state)" in
      '') echo "The machine was deleted before the run ended, so these records are partial." ;;
      TERMINATED)
        echo "The machine stopped before everything was saved. The rest is still on its disk."
        echo "Start it again to retry the upload, then run results. Do not run stop: it deletes the disk."
        echo "  gcloud compute instances start $VM --project=$PROJECT --zone=$ZONE"
        return 1 ;;
      *) echo "It is still running. Use status, or stop to give up."; return 1 ;;
    esac
  fi
  mkdir -p "$folder"
  gcloud storage cp --recursive "$STORE/*" "$folder/"
  delete_vm
  echo "Saved in $folder/"
  cat "$folder/status.txt" "$folder/analyze.txt" 2>/dev/null || true
}

case "$ACTION" in
  check) check_quota ;;
  start) start ;;
  status) status ;;
  results) results ;;
  stop) delete_vm ;;
  *) usage ;;
esac
