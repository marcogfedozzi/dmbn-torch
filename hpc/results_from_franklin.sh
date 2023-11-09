#!/bin/bash

ADDR=""
PATH_TO_RESULTS=""

DIR_SUFFIX=""
LEN_FTC=0
FILES=()

set_file_names () {
	# a function that reads all the trailing command line arguments and adds them to the FILES_TO_COPY array

	# loop over all the arguments
	for arg in "$@"
	do
		# if the argument starts with a dash, add it to the FILES_TO_EXCLUDE array
		if [[ $arg == "-h" ]]
		then
			echo "Usage: hpc/results_from_franklin.sh [-b] [-d] <files to copy> <-files to ignore>"
			echo "  -d: copy files trained on DMBN dataset"
			echo "  -b: copy files trained on BAIR dataset"
			echo "  NOTE: prefix a file with a dash to ignore it"
			echo "  --franklin: copy files from Franklin"
			echo "  --gpu5k: copy files from icub-gpu5k"
			echo "  --gpu6k: copy files from icub-gpu6k"
			exit 0
		elif [[ $arg == "-d" ]]
		then
			DIR_SUFFIX="_d"
		elif [[ $arg == "-b" ]]
		then
			DIR_SUFFIX="_b"
		elif [[ $arg == "-a" ]]
		then
			DIR_SUFFIX="_ae"

		# otherwise, add it to the FILES_TO_COPY array
		elif [[ $arg == "--franklin" ]]
		then
			# check if the variable $FRANKLIN_USERNAME is set
			if [ -z "$FRANKLIN_USERNAME" ]
			then
				echo "Please set the FRANKLIN_USERNAME environment variable with your Franklin username."
				exit 1
			fi
			ADDR=$FRANKLIN_USERNAME@fe01.franklin.iit.local
			PATH_TO_RESULTS="/work/$FRANKLIN_USERNAME/dmbn-torch/results$DIR_SUFFIX"

		elif [[ $arg == "--gpu5k" ]]
		then
			ADDR=icub-gpu5k
			PATH_TO_RESULTS="/home/icub/Documents/MarcoGF/dmbn-torch/results$DIR_SUFFIX"

		elif [[ $arg == "--gpu6k" ]]
		then
			ADDR=icub-gpu6k
			PATH_TO_RESULTS="/home/icub/MarcoGF/dmbn-torch/results$DIR_SUFFIX"

		elif [[ $arg == -* ]]
		then
			# remove the dash from the argument
			FILES_TO_EXCLUDE+=(${arg:1})

		else
			# add the first name in args to the FILES_TO_COPY array prefixed with '--name '
			# if more files are present in arg then parse them with a for, adding them to the FILES_TO_COPY array
			# prefixed with '-o --name '
			LEN_FTC=$((LEN_FTC+1))

			FILES+=($arg)

			if [ -z "$FILES_TO_COPY" ]; then
				FILES_TO_COPY+="-name '$arg'"
			else
				FILES_TO_COPY+=" -o -name '$arg'"
			fi

		fi
	done
}


set_file_names "$@"

# get the location of this bash script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
SAVE_DIR=$SCRIPT_DIR/../results$DIR_SUFFIX

FILES_TO_COPY="\( $FILES_TO_COPY \)"
echo "FILES_TO_COPY: ${FILES_TO_COPY}"


STR="donwloading files "${FILES[@]}" from Franklin"


# check if FILES_TO_EXCLUDE is not empty	

if [ ${#FILES_TO_EXCLUDE[@]} -ne 0 ]
then
	# if it is not empty, print the files to exclude
	STR+=" ,ignoring "${FILES_TO_EXCLUDE[@]}
	EXC=--exclude=${FILES_TO_EXCLUDE[@]}
fi

echo $STR" and saving them to $SAVE_DIR"


ssh $ADDR "find $PATH_TO_RESULTS -maxdepth 1 $FILES_TO_COPY -fprintf $PATH_TO_RESULTS/.findout '%P\0' ; tar --null -C $PATH_TO_RESULTS --files-from=$PATH_TO_RESULTS/.findout -cf - ${EXC}" | tar -C $SAVE_DIR -xvf -

# go into each copied folder, under the /models subfolder, and refactor the last.ckpt symlink to copy to the local
# folder instead of the remote one


for dir in ${FILES[@]}; do
    # Iterate through all the symbolic links in the current directory
    find "$SAVE_DIR/$dir" -type l | while read symlink; do
        # Get the target of the symlink
        symlink_target=$(readlink "$symlink")

        # Check if the symlink target is an absolute path pointing to the remote server
        if [[ $symlink_target == "$PATH_TO_RESULTS"* ]]; then
            # Extract the filename from the remote path
            remote_filename=$(basename "$symlink_target")

            # Get the directory containing the symlink
            symlink_directory=$(dirname "$symlink")

            # Update the symlink to point to the local copy in the same directory
            new_target="$symlink_directory/$remote_filename"
            ln -sf "$new_target" "$symlink"

            echo "Updated symlink: $symlink -> $new_target"
        fi
    done
done