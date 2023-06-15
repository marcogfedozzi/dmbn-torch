#!/bin/sh
#PBS -N dmbn-training
#PBS -l select=1:ncpus=8:mpiprocs=8:ngpus=4:scratch=8gb
#PBS -q gpu
#PBS -M marco.fedozzi@iit.it
#PBS -m abe
#PBS -j oe

USER=mfedozzi

WORKDIR=/work/$USER

cp -r data $PBS_SCRATCHDIR

cd $WORKDIR/dmbn-torch
module load go-1.19.4/apptainer-1.1.8 # the "new singularity"
apptainer run -c --nv --bind ./:/home/$USER dmbn-train.sif model=dmbn model.name=test train=debug dataset/params=dmbn

cp -r $PBS_SCRATCHDIR/results $PBS_O_WORKDIR