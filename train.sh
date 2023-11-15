#!/bin/bash

# retrieve the path to this bash file
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
# activate the dmbn-env conda environment
echo "running training with arguments "$@
conda run -n dmbn-env --cwd $SCRIPT_DIR --live-stream lightning run model scripts/train.py $@