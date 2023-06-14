#!/bin/bash

USERNAME=mfedozzi

scp -r data configs scripts utils/run_franklin.sh dmbn-train.sif $USERNAME@fe01.franklin.iit.local:/work/$USERNAME/dmbn-torch