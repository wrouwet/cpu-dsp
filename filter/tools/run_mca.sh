#!/bin/sh
# Cycle table for docs/performance.md: tools/run_mca.sh <build-a64 dir> [a55|a78]
# (filt_trace built for aarch64; needs qemu-aarch64 and llvm-mca).
B=$1; V=${2:-a55}; M="python3 $(dirname $0)/filt_mca.py --cpus cortex-a55,cortex-a78,neoverse-n1"
T=$B/filt_trace
run() { d=$1; shift; printf '%-28s ' "$*"; $M --div $d $T $V "$@"; }
for t in 16 32 64; do run $((1024*t)) fir $t 1024; done
run $((1024*32)) ctaps 32 1024
for t in 16 32 64; do run $((1024*t)) fir16 $t 1024; done
for r in "1 2" "1 4" "1 8" "1 16" "2 1" "4 1" "8 1" "3 4" "4 3" "2 3" "3 2" "4 5" "5 4" "3 32"; do
  set -- $r; n=$((1536 * $2 / $1)); out=$((n * $1 / $2)); run $out resamp $1 $2 $n
done
for ro in 35 20 5; do for s in 2 4; do
  run $((256*s)) rrc $ro $s 0 256; run $((512)) rrc $ro $s 1 512; run 128 rrc $ro $s 2 $((128*s))
done; done
for w in 8 9 12 14 16; do run 32 bfpc $w 32; run 32 bfpd $w 32; done
for w in 8 9 12 14; do run 32 mulawc $w 32; run 32 mulawd $w 32; done
for k in s2f s2fs f2s pack12 unpack12 dc dc16 iqcorr iqcorr16 stats stats16; do run 1024 $k 1024; done
