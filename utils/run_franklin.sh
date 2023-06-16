#!/bin/sh
#PBS -N dmbn-training
#PBS -l select=4:ncpus=8:mpiprocs=8:ngpus=4:scratch=8gb
#PBS -q gpu
#PBS -M marco.fedozzi@iit.it
#PBS -m abe
#PBS -j oe

USER=mfedozzi

WORKDIR=/work/$USER

DATASET_NAME=bair

if [ -n "$PBS_SCRATCHDIR" ]
	then
		echo "PBS_SCRATCHDIR set to $PBS_SCRATCHDIR"
		echo "Copying data to scratchdir"
		cp -r $PBS_O_WORKDIR/data $PBS_SCRATCHDIR
		DATADIR=$PBS_SCRATCHDIR
	else
		echo "PBS_SCRATCHDIR not set, using current directory"
		DATADIR=$PBS_O_WORKDIR
fi

cd $WORKDIR/dmbn-torch
module load go-1.19.4/apptainer-1.1.8 # the "new singularity"
apptainer run -c --nv --bind ./:/home/$USER dmbn-train.sif \
	model=dmbn model.name=test train=short dataset/params=$DATASET_NAME ++train.test=False \
	++dataset.params.datapath=$DATADIR/data/data_$DATASET_NAME ++dataset.params.savepath=$DATADIR/results \
	+train.batch=128

if [ -n "$PBS_SCRATCHDIR" ]
	cp -r $PBS_SCRATCHDIR/results $PBS_O_WORKDIR
fi