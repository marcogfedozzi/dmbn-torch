#!/bin/bash

# check if the variable $FRANKLIN_USERNAME is set
if [ -z "$FRANKLIN_USERNAME" ]
then
		echo "Please set the FRANKLIN_USERNAME environment variable with your Franklin username."
		exit 1
fi

FILES_TO_COPY=()
FILES_TO_EXCLUDE=()

set_file_names () {
# a function that reads the command line arguments and flags and adds them to two separate lists
# the first list is for the files to be copied from Franklin, identified by the -f flag
# the second list is for the files to be excluded from the copy, identified by the -e flag

	while getopts "f:e:" option; do
			case $option in
					f) # files to be copied
							FILES_TO_COPY+=(${OPTARG});;
					e) # files to be excluded
							FILES_TO_EXCLUDE+=(${OPTARG});;
					\?)
							echo "Error: Invalid Option"
							exit;;
			esac
	done
	}

set_file_names "$@"

# get the location of this bash script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
SAVE_DIR=$SCRIPT_DIR/../results

echo "donwloading files $FILES_TO_COPY from Franklin and ignoring $FILES_TO_EXCLUDE, saving to $SAVE_DIR"

ssh $FRANKLIN_USERNAME@fe01.franklin.iit.local tar -C /work/$FRANKLIN_USERNAME/dmbn-torch/results -cf - $FILES_TO_COPY --exclude=$FILES_TO_EXCLUDE | tar -C $SAVE_DIR -xvf -