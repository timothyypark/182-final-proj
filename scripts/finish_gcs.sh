#!/bin/bash
# finish_gcs.sh SESSION : wait for runs, pack new metrics, upload to GCS, verify, shut down
S=$1; B=gs://agrosbio-icl-runs
cd ~/182-final-proj
while tmux has-session -t "=$S" 2>/dev/null; do sleep 60; done
find runs/drawer_bursty50 -newer ~/START_$S -type f ! -path '*/checkpoints/*' > ~/files_$S.txt
tar czf ~/${S}_metrics.tgz -C ~/182-final-proj -T ~/files_$S.txt -C ~ $S.log
touch ~/DONE_$S
for i in 1 2 3 4 5; do
  gcloud storage cp ~/${S}_metrics.tgz $B/${S}_metrics.tgz && gcloud storage ls -l $B/${S}_metrics.tgz && { touch ~/UPLOADED_$S; break; }
  sleep 60
done
if [ -f ~/UPLOADED_$S ]; then sudo shutdown -h now; fi
# upload failed: keep the VM up for 3h for a manual pull, then stop anyway
for i in $(seq 1 180); do [ -f ~/PULLED_$S ] && break; sleep 60; done
sudo shutdown -h now
