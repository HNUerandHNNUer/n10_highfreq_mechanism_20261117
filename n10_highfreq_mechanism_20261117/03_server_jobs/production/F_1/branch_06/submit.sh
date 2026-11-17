#!/bin/bash
set -u
cd /home/user/n10_highfreq_mechanism_20261117/production/F_1/branch_06
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C
if ! mkdir .launch_once; then exit 99; fi
echo $$ > job_pid.txt
printf "RUNNING\n" > status.txt
mpirun --nooversubscribe --bind-to none -np 4 bash rank.sh > stdout.log 2> stderr.log
rc=$?
printf "%s\n" "$rc" > exit_code.txt
if [ "$rc" -eq 0 ]; then printf "COMPLETED\n" > status.txt; else printf "FAILED\n" > status.txt; fi
exit "$rc"
