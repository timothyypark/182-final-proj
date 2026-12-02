#!/bin/bash
# End-to-end automation, run from tiamat:
#   1. LR sweep at p_bursty=1.0 (tiamat GPU 3 now; bahamut GPUs 0,1 after the
#      already-running p_bursty=0.5 sweep finishes there)
#   2. wait for both sweeps, pulling logs + refreshing progress figures every 5 min
#   3. pick best LR per optimizer per mixture, train seeds 1 and 2
#   4. pull all checkpoints back to tiamat, verify them, write final figures + tables
# Progress: logs/pipeline.log    Finished when it prints PIPELINE_DONE.
cd "$(dirname "$0")"
PY=/data/maitree-tiamat/miniconda3/envs/navila/bin/python
TIA_GPU=GPU-48ae2050-ef0d-f098-3ec1-9aa2f9367d2e
SSH="ssh -o ControlPath=none -o BatchMode=yes -o ConnectTimeout=20"
BDIR=/data/maitree-tiamat/icl-optimizers
say(){ echo "$(date '+%F %T') $*"; }
push(){ rsync -a --exclude runs --exclude logs --exclude refs --exclude .git --exclude figs -e "$SSH" ./ bahamut:$BDIR/; }
pull(){ rsync -a "$@" -e "$SSH" bahamut:$BDIR/runs/ runs/; }
bah_done(){ $SSH bahamut "grep -q 'queue $1 finished' $BDIR/logs/$2" 2>/dev/null; }
tia_done(){ grep -q "queue $1 finished" logs/$2 2>/dev/null; }
plots(){
  $PY plot.py runs/sweep/* --out figs/sweep_pb0.5.png --title "LR sweep, 50% bursty" >/dev/null 2>&1
  $PY plot.py runs/sweep_pb1.0/* --out figs/sweep_pb1.0.png --title "LR sweep, 100% bursty" >/dev/null 2>&1
}
mkdir -p logs figs runs/sweep_pb1.0

# ---- stage 1: p_bursty=1.0 sweep ------------------------------------------
if [ ! -e jobs/pb1_tiamat.txt ]; then
cat > jobs/pb1_tiamat.txt <<'J'
muon_lr1e-2 --opt muon --lr 1e-2 --p_bursty 1.0
sgd_lr1e-1 --opt sgd --lr 1e-1 --p_bursty 1.0
adamw_lr3e-4 --opt adamw --lr 3e-4 --p_bursty 1.0
muon_lr3e-2 --opt muon --lr 3e-2 --p_bursty 1.0
J
cat > jobs/pb1_gpu0.txt <<'J'
adamw_lr3e-3 --opt adamw --lr 3e-3 --p_bursty 1.0
sgd_lr3e-1 --opt sgd --lr 3e-1 --p_bursty 1.0
muon_lr1e-1 --opt muon --lr 1e-1 --p_bursty 1.0
sgd_lr1e-2 --opt sgd --lr 1e-2 --p_bursty 1.0
J
cat > jobs/pb1_gpu1.txt <<'J'
adamw_lr1e-4 --opt adamw --lr 1e-4 --p_bursty 1.0
sgd_lr1e0 --opt sgd --lr 1.0 --p_bursty 1.0
muon_lr3e-3 --opt muon --lr 3e-3 --p_bursty 1.0
sgd_lr3e-2 --opt sgd --lr 3e-2 --p_bursty 1.0
J
fi
# the still-running pilot is the adamw lr 1e-3 member of this sweep
[ -e runs/sweep_pb1.0/adamw_lr1e-3 ] || ln -s ../pilot/adamw_lr1e-3_pb1.0 runs/sweep_pb1.0/adamw_lr1e-3
push
say "stage 1: launching p_bursty=1.0 sweep"
nohup ./run_queue.sh jobs/pb1_tiamat.txt $TIA_GPU 3 runs/sweep_pb1.0 > logs/queue_pb1_tiamat.log 2>&1 &
for g in 0 1; do
  $SSH -f bahamut "cd $BDIR && nohup bash -c 'until grep -q finished logs/queue_sweep_gpu$g.log; do sleep 30; done; ./run_queue.sh jobs/pb1_gpu$g.txt $g 4 runs/sweep_pb1.0' > logs/queue_pb1_gpu$g.log 2>&1 < /dev/null &"
done

# ---- stage 2: wait for sweeps ---------------------------------------------
until tia_done jobs/pb1_tiamat.txt queue_pb1_tiamat.log && bah_done jobs/pb1_gpu0.txt queue_pb1_gpu0.log \
      && bah_done jobs/pb1_gpu1.txt queue_pb1_gpu1.log \
      && grep -q '"kind": "\(done\|diverged\)"' runs/pilot/adamw_lr1e-3_pb1.0/log.jsonl; do
  sleep 300; pull --exclude ckpt --exclude last.pt; plots
  say "sweeps: $(cat runs/sweep/*/log.jsonl runs/sweep_pb1.0/*/log.jsonl 2>/dev/null | grep -c '"kind": "\(done\|diverged\)"')/26 runs finished"
done
pull --exclude ckpt --exclude last.pt; plots
say "stage 2: sweeps finished"

# ---- stage 3: seeds at the best LR ----------------------------------------
$PY summarize.py select runs/sweep --pb 0.5 --jobs_prefix jobs/seeds_pb0.5
$PY summarize.py select runs/sweep_pb1.0 --pb 1.0 --jobs_prefix jobs/seeds_pb1.0
push
say "stage 3: launching seed runs"
for pb in 0.5 1.0; do
  nohup ./run_queue.sh jobs/seeds_pb${pb}_0.txt $TIA_GPU 2 runs/final_pb$pb > logs/queue_seeds_pb${pb}_tiamat.log 2>&1 &
  for g in 0 1; do
    $SSH -f bahamut "cd $BDIR && nohup ./run_queue.sh jobs/seeds_pb${pb}_$((g+1)).txt $g 2 runs/final_pb$pb > logs/queue_seeds_pb${pb}_gpu$g.log 2>&1 < /dev/null &"
  done
done
finals(){
  $PY summarize.py final runs/sweep runs/final_pb0.5 --out figs/final_pb0.5 --title "50% bursty / 50% non-bursty training" > /dev/null 2>&1
  $PY summarize.py final runs/sweep_pb1.0 runs/final_pb1.0 --out figs/final_pb1.0 --title "100% bursty training" > /dev/null 2>&1
}
sleep 60
until tia_done jobs/seeds_pb0.5_0.txt queue_seeds_pb0.5_tiamat.log && tia_done jobs/seeds_pb1.0_0.txt queue_seeds_pb1.0_tiamat.log \
      && bah_done jobs/seeds_pb0.5_1.txt queue_seeds_pb0.5_gpu0.log && bah_done jobs/seeds_pb1.0_1.txt queue_seeds_pb1.0_gpu0.log \
      && bah_done jobs/seeds_pb0.5_2.txt queue_seeds_pb0.5_gpu1.log && bah_done jobs/seeds_pb1.0_2.txt queue_seeds_pb1.0_gpu1.log; do
  sleep 300; pull --exclude ckpt --exclude last.pt; finals
  say "seeds: $(cat runs/final_pb*/*/log.jsonl 2>/dev/null | grep -c '"kind": "\(done\|diverged\)"')/12 runs finished"
done

# ---- stage 4: collect everything ------------------------------------------
say "stage 4: pulling all checkpoints to tiamat"
pull
finals; plots
bad=0
for d in runs/sweep/* runs/sweep_pb1.0/* runs/final_pb*/*; do
  CUDA_VISIBLE_DEVICES=$TIA_GPU $PY verify_ckpt.py $d > logs/verify_$(echo $d | tr / _).log 2>&1 || { bad=$((bad+1)); say "checkpoint problem in $d"; }
done
say "checkpoint verification: $bad runs with problems"
cat figs/final_pb0.5_summary.md figs/final_pb1.0_summary.md
say PIPELINE_DONE
