#!/bin/zsh
# step 5 (docs/mac_demo_defaults.md + addendum): both orders on AC, lid open, under HARD,
# only once the addendum is merged on origin/main (the deploy worktree moves to that commit);
# addendum 3: no start cap on swap in use (compare --max-swap-gb 0); instead, a SOFT lock and
# 60 s with 0 swap-outs right before HARD, giving up after 10 min. Addendum 4: compare also
# settles each cell (60 s, 0 swap-outs) between its warmup and its first timed run, and counts its
# 1 GB growth abort from there. abmon.py aborts on AC loss, or on swap-outs > 0 /
# growth > 256 MB inside a cell's timed window; swap at start, startup and timed deltas
# recorded per cell. Releases the lock by deleting the file.
# Addendum 5: the timed processes run at normal priority. No zsh background nice; before the
# timed work a probe launched through guarded exactly as compare is must read PRI 31 and nice 0,
# or the session does not start; during each order compare and every python process under it
# are read every 10 s, and any reading other than PRI 31 / nice 0 aborts the session.
set -o pipefail
setopt NO_BG_NICE                 # addendum 5: zsh would add nice +5 to every `cmd &`
SELF=${0:A}                       # this script, absolute
A=$1; shift                       # attempt label, e.g. attempt5
S=/private/tmp/claude-501/s/494295464672/scratchpad/demo/ab
D=$S/$A; mkdir -p $D
L=~/Projects/.bench-lock
LOG=$S/gate.log
W=~/Projects/nanoserve-demo
PY=$W/.venv/bin/python
hot() { ps -Ao pid,pcpu,comm -r | awk 'NR>1 && $2>50 {print $1":"$2":"$3}' | tr '\n' ' '; }
lidopen() { ioreg -r -k AppleClamshellState -d 4 | grep -c '"AppleClamshellState" = No' >/dev/null; }
# main must hold all four addenda, this exact script and the monitor it runs, so a session's
# recorded commit holds what gated it
merged() {
  git -C $W show origin/main:docs/mac_demo_defaults.md 2>/dev/null | grep -c '^## Addendum (2026-12-11' >/dev/null &&
    git -C $W show origin/main:docs/mac_demo_defaults.md 2>/dev/null | grep -c '^### Addendum 2 (2026-12-12' >/dev/null &&
    git -C $W show origin/main:docs/mac_demo_defaults.md 2>/dev/null | grep -c '^### Addendum 3 (2026-12-12' >/dev/null &&
    git -C $W show origin/main:docs/mac_demo_defaults.md 2>/dev/null | grep -c '^### Addendum 4 (2026-12-12' >/dev/null &&
    git -C $W show origin/main:docs/mac_demo_defaults.md 2>/dev/null | grep -c '^### Addendum 5 (2026-12-13' >/dev/null &&
    git -C $W show origin/main:results/mac_demo_defaults/driver/ab3.sh 2>/dev/null | cmp -s - "$SELF" &&
    git -C $W show origin/main:results/mac_demo_defaults/driver/abmon.py 2>/dev/null | cmp -s - "${SELF:h}/abmon.py"
}
swapmb() { sysctl -n vm.swapusage | awk '{print int($6)}'; }
# addendum 5: normal priority is PRI 31 and nice 0 (taskpolicy -b reads PRI 4; nice shows in NI)
desc() { local c; for c in $(pgrep -P $1); do print $c; desc $c; done; }
killtree() { local c; for c in $(pgrep -P $2); do killtree $1 $c; done; kill -$1 $2 2>/dev/null; }
swapouts() { vm_stat | awk '/^Swapouts:/ {gsub(/\./, "", $2); print $2}'; }
echo "=== $A armed $(date -u +%T) ===" >> $LOG
end=$(( $(date +%s) + 43200 ))
ok=0
lastfetch=0
while [ $(date +%s) -lt $end ]; do
  cur=$(cat $L 2>/dev/null)
  case "$cur" in ""|nanoserve-demo*) ;; *) echo "$(date -u +%T) lock held by other: $cur" >> $LOG; sleep 30; continue;; esac
  if [ $(( $(date +%s) - lastfetch )) -ge 300 ]; then git -C $W fetch -q origin 2>>$LOG; lastfetch=$(date +%s); fi
  if ! merged; then echo "$(date -u +%T) addenda, this driver or its monitor not on origin/main yet ($(git -C $W rev-parse --short origin/main))" >> $LOG; sleep 60; continue; fi
  ac=$(pmset -g batt | head -1 | grep -c "AC Power")
  l=$(sysctl -n vm.loadavg | awk '{print $2}')
  h=$(hot); lid=0; lidopen && lid=1
  echo "$(date -u +%T) ac=$ac lid_open=$lid load1=$l swapMB=$(swapmb) hot=[$h]" >> $LOG
  if [ "$ac" = 1 ] && [ $lid = 1 ] && [ -n "$l" ] && awk -v l=$l 'BEGIN{exit !(l<=2.5)}' && [ -z "$h" ]; then ok=1; break; fi
  sleep 20
done
if [ $ok != 1 ]; then echo "$A GATE NEVER PASSED" >> $LOG; exit 3; fi
cur=$(cat $L 2>/dev/null); if [ -n "$cur" ] && [ "${cur%% *}" != nanoserve-demo ]; then echo "$(date -u +%T) lost the lock race to: $cur" >> $LOG; exit 5; fi
git -C $W checkout -q --detach origin/main || { echo "$(date -u +%T) could not move the deploy worktree" >> $LOG; exit 6; }
# settle (addendum 3, as search's r3 gate): HARD only after 60 s with 0 swap-outs; give up after 10 min
echo "nanoserve-demo $(date -u +%Y-%m-%dT%H:%M:%SZ) SOFT mps A/B $A: settling (0 swap-outs for 60 s) before HARD" > $L
settled=0; t0=$(date +%s)
while [ $(( $(date +%s) - t0 )) -lt 600 ]; do
  a=$(swapouts); sleep 60; d=$(( $(swapouts) - a ))
  # a window counts only if the pre-start gates still hold at its end
  l=$(sysctl -n vm.loadavg | awk '{print $2}'); h=$(hot)
  echo "$(date -u +%T) settle: swapouts +$d in 60 s, swapMB=$(swapmb) load1=$l hot=[$h]" >> $LOG
  [ $d -eq 0 ] && [ -n "$l" ] && awk -v l=$l 'BEGIN{exit !(l<=2.5)}' && [ -z "$h" ] && { settled=1; break; }
done
if [ $settled != 1 ]; then
  [ "$(cut -d' ' -f1 $L 2>/dev/null)" = nanoserve-demo ] && rm -f $L
  echo "$(date -u +%T) $A GAVE UP: no clean 60 s window (0 swap-outs, load1 <= 2.5, no hot process) within 10 min; lock released, no session" >> $LOG
  exit 7
fi
echo "nanoserve-demo $(date -u +%Y-%m-%dT%H:%M:%SZ) HARD mps A/B $A (~25 min)" > $L
echo "$(date -u +%T) HARD taken: $(cat $L) git=$(git -C $W rev-parse --short HEAD) swapMB=$(swapmb) swapouts=$(swapouts) load1=$(sysctl -n vm.loadavg | awk '{print $2}') hot=[$(hot)]" >> $LOG
# addendum 5: a probe launched exactly as compare is must run at normal priority, or no session
GUARDED_OWNER=nanoserve-demo ~/Projects/bin/guarded zsh -c 'ps -o pri=,nice= -p $$' > $D/qos_probe.txt 2>>$LOG &
wait $!
read ppri pnice < $D/qos_probe.txt
read dpri dnice <<< "$(ps -o pri=,nice= -p $$)"   # the driver's own, recorded with every order
echo "$(date -u +%T) qos probe through guarded: pri=$ppri nice=$pnice; driver pri=$dpri nice=$dnice" >> $LOG
if ! { [ -n "$ppri" ] && [ -n "$pnice" ] && [ "$ppri" -ge 31 ] && [ "$pnice" -le 0 ] &&
       [ "$dpri" -ge 31 ] && [ "$dnice" -le 0 ]; }; then
  [ "$(cut -d' ' -f1 $L 2>/dev/null)" = nanoserve-demo ] && rm -f $L
  echo "$(date -u +%T) $A QOS GATE FAILED: the probe or the driver is not at PRI 31 / nice 0; lock released, no session" >> $LOG
  exit 8
fi
cd $W || exit 4
mkdir -p results/mac_demo_defaults/ab
if [ $# -gt 0 ]; then tags=($@); else tags=(off_first on_first); fi
rc=0
for tag in $tags; do
  if [ $tag = off_first ]; then servers=(nanoserve nanoserve_default); else servers=(nanoserve_default nanoserve); fi
  out=results/mac_demo_defaults/ab/$tag.json
  rm -f $out results/mac_demo_defaults/ab/$tag.md
  echo "$(date -u +%T) start $tag servers=$servers load=$(sysctl -n vm.loadavg) hot=[$(hot)] swapMB=$(swapmb)" >> $LOG
  GUARDED_OWNER=nanoserve-demo ~/Projects/bin/guarded $PY -m bench.compare \
    --servers $servers --workload short --concurrency 1 4 --runs 3 \
    --device mps --engine paged --model Qwen/Qwen2.5-0.5B-Instruct \
    --max-swap-gb 0 --settle-swapouts-s 60 --settle-timeout-s 600 --swap-growth-from cell \
    --out $out --md results/mac_demo_defaults/ab/$tag.md > $D/$tag.log 2>&1 &
  job=$!
  echo "$(date -u +%T) driver pid $$ pri=$dpri nice=$dnice; rows: time pid pri nice command" > $D/${tag}_qos.log
  # addendum 5: compare and every python process under it stay at PRI 31 / nice 0, or the session ends
  ( while kill -0 $job 2>/dev/null; do
      for p in $job $(desc $job); do
        c=$(ps -o comm= -p $p 2>/dev/null); case $c in *[Pp]ython*) ;; *) continue;; esac
        q=$(ps -o pri=,nice= -p $p 2>/dev/null); [ -n "$q" ] || continue
        echo "$(date -u +%T) $p $q $c" >> $D/${tag}_qos.log
        set -- ${=q}
        if [ "$1" -lt 31 ] || [ "$2" -gt 0 ]; then
          echo "$(date -u +%T) QOS ABORT $tag: pid $p pri=$1 nice=$2 $c" >> $LOG
          touch $D/${tag}_qos_abort; killtree TERM $job; exit 1
        fi
      done
      sleep 10
    done ) &
  qw=$!
  $PY -I ${SELF:h}/abmon.py $job $out $D/${tag}_mon.jsonl $D/${tag}_mon_summary.json >> $LOG 2>&1
  m=$?
  wait $job; r=$?
  kill $qw 2>/dev/null; wait $qw 2>/dev/null
  [ $m != 0 ] && r=90
  [ -e $D/${tag}_qos_abort ] && r=91
  cp -p $out results/mac_demo_defaults/ab/$tag.md $D/ 2>/dev/null
  echo "$(date -u +%T) end $tag rc=$r (compare/monitor) load=$(sysctl -n vm.loadavg) hot=[$(hot)] ac=$(pmset -g batt | head -1 | grep -c 'AC Power') swapMB=$(swapmb)" >> $LOG
  [ $r != 0 ] && rc=$r
  [ $r = 91 ] && break              # addendum 5: no further order after a priority abort
done
[ "$(cut -d' ' -f1 $L 2>/dev/null)" = nanoserve-demo ] && rm -f $L
echo "$(date -u +%T) $A lock released rc=$rc" >> $LOG
exit $rc
