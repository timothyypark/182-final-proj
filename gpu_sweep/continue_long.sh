#!/bin/bash
# After the 500k stage finishes: continue 3 runs on tiamat, ship 4 to bahamut, all to 1M steps.
cd "$(dirname "$0")"
SSH="ssh -o ControlPath=none -o BatchMode=yes"; B=/data/maitree-tiamat/icl-optimizers
until grep -q "queue jobs/long_tiamat.txt finished" logs/queue_long_tiamat.log; do sleep 60; done
for r in pb1.0_muon_lr1e-3 pb1.0_sgd_lr3e-3 pb1.0_adamw_lr1e-3 pb0.5_adamw_lr1e-3; do
  sed -i '/"kind": "done"/d' runs/long/$r/log.jsonl
  rsync -a runs/long/$r/ -e "$SSH" bahamut:$B/runs/long/$r/
done
for r in pb1.0_muon_lr3e-3 pb1.0_adamw_lr3e-4 pb1.0_sgd_lr1e-2; do sed -i '/"kind": "done"/d' runs/long/$r/log.jsonl; done
for g in 0 1; do $SSH -f bahamut "cd $B && nohup ./run_queue.sh jobs/long3_gpu$g.txt $g 5 runs/long > logs/queue_long3_gpu$g.log 2>&1 < /dev/null &"; done
./run_queue.sh jobs/long3_tiamat.txt GPU-48ae2050-ef0d-f098-3ec1-9aa2f9367d2e 3 runs/long > logs/queue_long3_tiamat.log 2>&1
echo "$(date) tiamat long3 finished"
