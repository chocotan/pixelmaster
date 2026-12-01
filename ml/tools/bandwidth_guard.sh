#!/usr/bin/env bash
# Background: give FFHQ priority. While FFHQ is still downloading, SIGSTOP FiveK/CRHD aria2 jobs;
# resume them once FFHQ finishes. Self-exits when FFHQ is done and others are resumed.
cd "$(dirname "$0")/.."
FFPID=$(cat logs/ffhq_aria.pid 2>/dev/null)
OTHERS=$(ps -eo pid,args | grep -E "[a]ria2c.*(fivek|crhd)" | awk '{print $1}')
echo "guard start: ffpid=$FFPID others=$OTHERS"
for p in $OTHERS; do kill -STOP $p 2>/dev/null; done
while ps -p "$FFPID" >/dev/null 2>&1; do sleep 60; done
for p in $OTHERS; do kill -CONT $p 2>/dev/null; done
echo "FFHQ finished; resumed $OTHERS  $(date)"
