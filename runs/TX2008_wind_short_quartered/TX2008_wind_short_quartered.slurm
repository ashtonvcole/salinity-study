#!/bin/bash
#SBATCH -J TX2008_wind_short_quartered
#SBATCH -A ADCIRC
#SBATCH -o TX2008_wind_short_quartered.o%j
#SBATCH -e TX2008_wind_short_quartered.e%j
#SBATCH -p gh
#SBATCH -N 16
#SBATCH --tasks-per-node 1
#SBATCH -t 3:00:00
#SBATCH --mail-user=ashtonvcole@utexas.edu
#SBATCH --mail-type=all
date>run.timing
ibrun ./dgswem
date>>run.timing
