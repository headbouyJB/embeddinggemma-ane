#!/bin/bash
# usage: bench/to.sh SECONDS CMD...  run CMD with a hard time limit (SIGALRM to that process only)
T=$1; shift; exec perl -e 'alarm shift; exec @ARGV or die' "$T" "$@"
