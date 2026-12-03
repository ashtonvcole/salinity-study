#!/bin/bash
#SBATCH -J TX2008_wind_short
#SBATCH -A ADCIRC
#SBATCH -o TX2008_wind_short.o%j
#SBATCH -e TX2008_wind_short.e%j
#SBATCH -p gh
#SBATCH -N 16
#SBATCH --tasks-per-node 1
#SBATCH -t 3:00:00
#SBATCH --mail-user=ashtonvcole@utexas.edu
#SBATCH --mail-type=all
date>run.timing
ibrun ./dgswem
date>>run.timing
