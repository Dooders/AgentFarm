#!/usr/bin/env bash
# Run the inheritance dose ladder on one CPU-only machine in Google Cloud.
#
# Use it from Cloud Shell, which is already signed in. It needs no other file from the
# repository. RUN is stage2-trial, stage2, stage1 or pilot:
#
#   bash ladder_cpu_run.sh check RUN     # is there enough CPU quota? Costs nothing
#   bash ladder_cpu_run.sh start RUN     # asks first, then starts the machine
#   bash ladder_cpu_run.sh status RUN    # progress so far (counts only, no results)
#   bash ladder_cpu_run.sh results RUN   # download everything, then delete the machine
#   bash ladder_cpu_run.sh stop RUN      # delete the machine now
#
#   stage2-trial   seeds 7 to 10 under all four birth rules. Has to pass before stage2
#   stage2         seeds 41 to 80 under all four birth rules
#   stage1         seeds 11 to 40, every start and parent, plus 10 repeats of the pilot
#                  starts. Already done once, on commit 565c957
#   pilot          seeds 1 to 6, 10 repeats. Already done once, on commit 96ff357
#
# Both Stage 2 runs need COMMIT, the full commit recorded on #1384. What the trial decides
# can be set the same way, with SEEDS, STEPS, CAP and MAX_HOURS. For example:
#
#   COMMIT=0123... STEPS=6000 bash ladder_cpu_run.sh start stage2-trial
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
usage() { sed -n '2,/^# Guide/p' "$0" | sed '$d'; exit 1; }
# The project may use only 24 C4 CPUs, so the large runs use an N2. Stage 1 ran on one too.
case "$RUN" in
  stage2-trial) SEEDS="${SEEDS:-7 8 9 10}"; default_machine=n2-standard-32; default_hours=5; DISK=200GB ;;
  stage2) SEEDS="${SEEDS:-$(seq -s ' ' 41 80)}"; default_machine=n2-standard-32; default_hours=12; DISK=200GB ;;
  stage1) SEEDS="$(seq -s ' ' 11 40)"; default_machine=n2-standard-32; default_hours=8; DISK=200GB; PER_SEED=184 ;;
  pilot) SEEDS="1 2 3 4 5 6"; default_machine=c4-standard-8; default_hours=4; DISK=100GB; PER_SEED=120 ;;
  *) usage ;;
esac
STEPS="${STEPS:-4000}"   # Stage 2 only, like CAP
CAP="${CAP:-96}"

PROJECT="${PROJECT:-agent-farm-experiments}"
ZONE="${ZONE:-us-central1-a}"
MACHINE="${MACHINE:-$default_machine}"
MAX_HOURS="${MAX_HOURS:-$default_hours}"
case "$RUN" in
  stage2*) COMMIT="${COMMIT:-}" ;;   # recorded on #1384 before each run, so there is no default
  *) COMMIT="${COMMIT:-565c9574473fe6d1c0acf9acb0a100ac10f0c871}" ;;   # recorded for Stage 1 on #1271
esac

REGION="${ZONE%-*}"
VCPUS="${MACHINE##*-}"
VM="ladder-cpu-$RUN"
BUCKET="gs://${PROJECT}-ladder-cpu"
STORE="$BUCKET/$RUN"
TRIAL="$BUCKET/stage2-trial"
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
TRIAL="$TRIAL"
STAGE_1="$BUCKET/stage1"
COMMIT="$COMMIT"
SEEDS="$SEEDS"
PER_SEED="${PER_SEED:-}"
STEPS="$STEPS"
CAP="$CAP"
EOF
  cat <<'EOF'
set -uo pipefail
export PATH="$PATH:/snap/bin"   # where Ubuntu keeps gcloud
export HOME=/root PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORK="${WORK:-/opt/ladder}"
REPO="$WORK/AgentFarm"
OUT="$WORK/out"
mkdir -p "$OUT/logs" "$OUT/newborns" "$OUT/colonies/patchy" "$OUT/colonies/spread" "$WORK/colonies" "$WORK/stage1_match"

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

if [ "$RUN" = stage2 ]; then
  # The analysis reads the trial to tell whether colonies had room to gain. Get it now, so that
  # a problem with it stops the run at the start and not after the last colony.
  mkdir -p "$WORK/trial"
  gcloud storage cp "$TRIAL/scores/*.json" "$WORK/trial/" >/dev/null 2>&1 || finish "FAILED cannot read $TRIAL/scores"
fi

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
grow() {  # grow BIRTHS WORLD SEED STEPS CAP: one Stage 2 colony, in its birth rule's own directory
  "$PY" "$LADDER" colonies --births "$1" --output-dir "$WORK/colonies/$1" --worlds "$2" --seeds "$3" \
    --num-steps "$4" --max-population "$5" --no-checkpoint --restart-unfinished
}
run_colony() {  # run_colony BIRTHS WORLD SEED: grow it, score it, then free its disk space
  local folder="$WORK/colonies/$1/$2/seed_$3" saved="$OUT/colonies/$1/$2/seed_$3"
  grow "$1" "$2" "$3" "$STEPS" "$CAP" || return 1
  mkdir -p "$saved" && cp "$folder"/{ladder_colony.json,ladder_config.json,births.jsonl} "$saved/" || return 1
  "$PY" "$LADDER" score --colonies "$folder" --output-dir "$OUT/scores" || return 1
  # Hundreds of databases might not fit on the disk. A colony that could not be scored is
  # kept, so the retry only has to score it.
  rm -rf "$folder"
}
match_stage_1() {  # match_stage_1 WORLD SEED: does this commit still grow Stage 1's colony?
  # Keep this colony out of colonies/cold, which a trial seed override can also use.
  local folder="$WORK/stage1_match/$1/seed_$2" theirs="$WORK/stage1_$1_$2.jsonl" result
  "$PY" "$LADDER" colonies --births cold --output-dir "$WORK/stage1_match" --worlds "$1" --seeds "$2" \
    --num-steps 3000 --max-population 48 --no-checkpoint --restart-unfinished || return 1
  if ! gcloud storage cp "$STAGE_1/colonies/$1/seed_$2/births.jsonl" "$theirs" >/dev/null 2>&1; then
    result="not compared, because Stage 1's birth log could not be read"
  elif cmp -s "$folder/births.jsonl" "$theirs"; then
    result="the same births as in Stage 1"
  else
    # The same seed also grows another colony on another type of CPU, so rule that out first.
    result="DIFFERENT births from Stage 1. Compare the CPU in both environment.txt files"
  fi
  echo "$1 seed $2: $result" >"$OUT/stage1_match_$1.txt"
  rm -rf "$folder"
}
# What runs side by side: whole seeds, or in Stage 2 single colonies named BIRTHS-WORLD-SEED.
case "$RUN" in
  stage2*)
    unit=colonies; counted=colonies; tasks=""
    for seed in $SEEDS; do for world in patchy spread; do for births in cold mixed full copied; do
      tasks+="$births-$world-$seed "
    done; done; done
    total=$(wc -w <<<"$tasks")
    # Seed 11 is from Stage 1. With Stage 1's settings it has to grow the same colony again.
    [ "$RUN" = stage2-trial ] && tasks+="match-patchy-11 match-spread-11"
    finished() { ls "$OUT"/scores/*.json 2>/dev/null | wc -l; } ;;
  *)
    unit=seeds; counted="newborn runs"; tasks="$SEEDS"
    total=$(( PER_SEED * $(wc -w <<<"$SEEDS") ))
    finished() { cat "$OUT"/newborns/seed_*.jsonl 2>/dev/null | wc -l; } ;;
esac
run_task() {
  local births world seed
  IFS=- read -r births world seed <<<"$1"
  case "$1" in
    match-*) match_stage_1 "$world" "$seed" ;;
    *-*) run_colony "$births" "$world" "$seed" ;;
    *) run_seed "$1" ;;
  esac
}
most_memory=0
report() {
  local used all
  read -r used all < <(free -g | awk '/^Mem/ { print $3, $2 }')
  [ "$used" -gt "$most_memory" ] && most_memory="$used"
  echo "$(date -u +%H:%M:%S) $counted finished: $(finished) of $total." \
    "Memory: $used of $all GB used, $most_memory at most" >"$OUT/progress.txt"
  upload || true
}
run_batch() {  # run_batch LIMIT TASK...: up to LIMIT tasks side by side
  local limit="$1" task; shift
  for task in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge "$limit" ]; do sleep "${POLL:-60}"; report; done
    ( run_task "$task" >>"$OUT/logs/$task.log" 2>&1; echo "$?" >"$OUT/logs/$task.exit" ) &
  done
  while [ -n "$(jobs -rp)" ]; do sleep "${POLL:-60}"; report; done
  wait
}
failed_tasks() { for task in $tasks; do [ "$(cat "$OUT/logs/$task.exit" 2>/dev/null)" = 0 ] || echo "$task"; done; }

# One vCPU stays free, or the machine stops answering. Without --all, nproc follows
# OMP_NUM_THREADS, which is 1 here, and only one task would run at a time.
cpus=$(nproc --all)
limit=$(( cpus > 1 ? cpus - 1 : 1 ))
say "RUN $RUN: $(wc -w <<<"$tasks") $unit, up to $limit side by side"
begin=$(date +%s)
run_batch "$limit" $tasks
bad="$(failed_tasks | xargs)"
if [ -n "$bad" ]; then
  # The protocol allows a crashed seed to be re-run on the same commit. Fewer at once, in case
  # memory ran out. Newborns that were already recorded are kept.
  say "RETRY $unit $bad"
  run_batch 4 $bad
  bad="$(failed_tasks | xargs)"
fi
report
say "RUN took $(( ($(date +%s) - begin) / 60 )) minutes and at most $most_memory GB of memory"

warnings=$(cat "$OUT"/logs/*.log | grep -c "Training failed")
[ "$warnings" -gt 0 ] && say "WARNING $warnings training steps failed. See the logs"
if [ "$RUN" = stage2-trial ]; then
  cat "$OUT"/stage1_match_*.txt >"$OUT/stage1_match.txt" 2>/dev/null
  if grep -qE "DIFFERENT|not compared" "$OUT/stage1_match.txt"; then
    finish "FAILED Stage 1 birth logs did not match. See stage1_match.txt"
  fi
fi
# No results until everything is in, so nobody sees them before a re-run.
[ -n "$bad" ] && finish "FAILED $unit $bad. Not analyzed. See their logs"

case "$RUN" in
  stage2-trial)
    # This exits with 1 when a check fails, which is a result and not a crash.
    "$PY" "$LADDER" trial-check --scores "$OUT/scores" >"$OUT/trial_check.txt" 2>&1
    finish "DONE all $unit finished" ;;
  stage2)
    "$PY" "$LADDER" analyze-colonies --scores "$OUT/scores" --trial "$WORK/trial" --output "$OUT/results.json" \
      >"$OUT/analyze.txt" 2>&1 || finish "FAILED analysis. The records are saved. See analyze.txt"
    finish "DONE all $unit finished" ;;
esac
if [ "$RUN" = pilot ]; then
  "$PY" "$LADDER" food-check --colonies "$WORK/colonies" >"$OUT/food_check.txt" 2>&1
  "$PY" "$LADDER" pilot-check --newborns "$OUT/newborns" >"$OUT/pilot_check.txt" 2>&1
fi
"$PY" "$LADDER" analyze --newborns "$OUT/newborns" --output "$OUT/results.json" >"$OUT/analyze.txt" 2>&1 ||
  finish "FAILED analysis. The records are saved. See analyze.txt"
finish "DONE all $unit finished"
EOF
}

start() {
  if [[ "$RUN" == stage2* && ! "$COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Set COMMIT to the full 40-character commit recorded on #1384 for this run."
    return 1
  fi
  check_quota
  if [[ -n "$(vm_state)" ]]; then echo "$VM already exists. Use status, results or stop."; return 1; fi
  if gcloud storage ls "$STORE/**" >/dev/null 2>&1; then
    echo "$STORE already holds results. Move or delete them first, so two runs are not mixed."
    return 1
  fi
  if [[ "$RUN" == stage2 ]]; then
    echo "What the trial found:"
    # Only the checks, which come before the first heading.
    local trial_checks stage1_match
    trial_checks="$(gcloud storage cat "$TRIAL/trial_check.txt" 2>/dev/null | awk '/^## / { rest = 1 } !rest' || true)"
    stage1_match="$(gcloud storage cat "$TRIAL/stage1_match.txt" 2>/dev/null || true)"
    if [[ -z "$trial_checks" ]]; then
      echo "Nothing yet. Run stage2-trial first, because it decides whether this run can go ahead."
      return 1
    fi
    echo "$trial_checks"
    if ! grep -q '^\*\*All checks pass\.\*\*' <<<"$trial_checks"; then
      echo "The trial did not pass, so the main run cannot go ahead."
      return 1
    fi
    if [[ "$(grep -c 'the same births as in Stage 1' <<<"$stage1_match")" -ne 2 ]]; then
      echo "Stage 1 birth logs did not match, so the main run cannot go ahead."
      return 1
    fi
  fi
  if [[ "$RUN" == stage2* ]]; then
    echo "$(( $(wc -w <<<"$SEEDS") * 8 )) colonies of $STEPS steps, population cap $CAP, commit $COMMIT."
    echo "Seeds: $SEEDS"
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
  cat "$folder"/{status,stage1_match,trial_check,analyze}.txt 2>/dev/null || true
}

case "$ACTION" in
  check) check_quota ;;
  start) start ;;
  status) status ;;
  results) results ;;
  stop) delete_vm ;;
  *) usage ;;
esac
