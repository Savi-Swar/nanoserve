#!/bin/zsh
setopt NO_BG_NICE
M=${0:h}; PY=/usr/bin/python3; N=200
echo "{\"driver_pri_nice\": \"$(ps -o pri=,nice= -p $$)\", \"start\": \"$(date -u +%FT%TZ)\"}"
run() { case $1 in normal) $PY -I $M/timer.py normal $N;; utility) taskpolicy -c utility $PY -I $M/timer.py utility $N;; bg) taskpolicy -b $PY -I $M/timer.py bg $N;; esac; }
r=0; for order in "normal utility bg" "bg utility normal" "utility bg normal" "normal bg utility"; do
  r=$((r+1)); for a in ${=order}; do run $a | sed "s/^{/{\"round\": $r, /"; done; done
echo "{\"end\": \"$(date -u +%FT%TZ)\"}"
