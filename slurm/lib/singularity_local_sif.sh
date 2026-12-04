#!/bin/bash
# Singularity for mini-swe-agent: builds each task's sandbox from its local SIF file instead of docker://, and passes every other call through.
if [[ $1 == build && $2 == --sandbox && $4 == docker://* ]]; then
    image=${4##*/}
    exec singularity build --sandbox "$3" "$SWE_BENCH_SIF_DIR/${image%%:*}.sif"
fi
exec singularity "$@"
