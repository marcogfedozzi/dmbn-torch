#!/bin/bash

# check if the variable $FRANKLIN_USERNAME is set
if [ -z "$FRANKLIN_USERNAME" ]
then
		echo "Please set the FRANKLIN_USERNAME environment variable with your Franklin username."
		exit 1
fi

scp -r data configs scripts utils/run_franklin.sh dmbn-train.sif $FRANKLIN_USERNAME@fe01.franklin.iit.local:/work/$FRANKLIN_USERNAME/dmbn-torch