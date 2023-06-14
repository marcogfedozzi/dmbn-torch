#!/bin/sh
#PBS -N dmbn-training
#PBS -l select=1:ncpus=8:mpiprocs=8:ngpus=4:scratch=8gb
#PBS -q gpu
#PBS -M marco.fedozzi@iit.it
#PBS -m abe
#PBS -j oe

WORKDIR=/work/mfedozzi

cp -r data $PBS_SCRATCHDIR
cp -r $PBS_SCRATCHDIR/results $PBS_O_WORKDIR

cd $WORKDIR/dmbn-torch
singularity run -c --bind ./:$WORKDIR dmbn-torch.sif model=dmbn model.name=tgit statest train=debug dataset/params=dmbn