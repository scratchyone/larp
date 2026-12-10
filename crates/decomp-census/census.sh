#!/bin/bash
# census.sh <git-ref> <name> [stride]: on the census box, build decomp-census (attrib) at <ref>
# (decomp-census and the attrib feature merged in from gtasix/HOME-2996/measure when missing),
# run it over every <stride>th container (default 8) at nice 10 with 4 threads, summarize, and
# compare with the base run in $W/base-s<stride>. Outputs counts only, under $W/runs/<name>.
set -eu
ref=$1; name=$2; stride=${3:-8}
W=${CENSUS_HOME:-/home/user/w/HOME-2996}; REPO=$W/larp; WT=$W/wt/$name
cd $REPO && git fetch -q gh "$ref" 2>/dev/null || git fetch -q gh
git worktree remove -f $WT 2>/dev/null || true; rm -rf $WT; git worktree prune
git worktree add -q -f --detach $WT FETCH_HEAD
cd $WT
[ -d crates/decomp-census ] || git -c user.name=census -c user.email=census@local merge -q --no-edit gh/gtasix/HOME-2996/measure
CARGO_TARGET_DIR=$W/tgt-runs nice -n 10 cargo build -q --release -j4 -p decomp-census --features attrib
mkdir -p $W/runs && rm -rf $W/runs/$name
CENSUS_STRIDE=$stride CENSUS_THREADS=${CENSUS_THREADS:-4} nice -n 10 $W/tgt-runs/release/decomp-census /home/user/w/created-shaders.bin $W/runs/$name 2>&1 | grep -v RT-HOST | tail -1
python3 $WT/crates/decomp-census/summarize.py $W/runs/$name > /dev/null
echo "$ref $(git -C $WT rev-parse HEAD)" > $W/runs/$name/REF
[ -f $W/base-s$stride/shaders.csv ] && python3 $WT/crates/decomp-census/compare.py $W/base-s$stride/shaders.csv $W/runs/$name/shaders.csv
