#!/bin/bash
set -eu
cpus=(8 9 10 11)
rank=${OMPI_COMM_WORLD_LOCAL_RANK:-${PMI_RANK:?}}
exec taskset -c "${cpus[$rank]}" /home/user/soft/lammps-22Jul2025/build/lmp -nonbuf -in bd.in
