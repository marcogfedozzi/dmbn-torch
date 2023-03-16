#!/bin/bash

DMBN_GIT="https://github.com/myunusseker/Deep-Modality-Blending-Networks/"

DATAPATH="../data/data2020"
NEW_DATAPATH="data/data_dmbn"

REMOVE_ORIGINAL_REPO=0
DWNLD_ROOT="tmp-dir"

HELP () {
    echo    "Script to copy the original DMBN dataset to a new folder while" \
            "formatting it for the current implementation"
    echo    "The original dataset can be found here: $DMBN_GIT"
    echo    "Options:"
    echo    "   -p <path>:  Specify the relative location to the original data folder to copy [default: $DATAPATH]"
    echo    "   -n <path>:  Specify the relative location to the new data folder to generate [default: $NEW_DATAPATH]"
    echo    "   -d       :  Download the original folder, copy the datafolder and then remove it autonomously"
    echo    "   -h       :  Display this help"
}

download_original_repo () {
    echo "Cloning $DMBN_GIT into the temporary directory $DWNLD_ROOT"
    git clone \
        --depth 1 \
        --filter=blob:none \
        $DMBN_GIT \
        tmp-dir
    
    DATAPATH=$DWNLD_ROOT/$DATAPATH
}

has_param () {
    local term=$1
    shift

    for arg; do
        echo "params $arg"
        if [[ $arg == $term ]]; then
            return 0
        fi
    done
    return 1
}


while getopts "hdp:n:" option; do
    case $option in
        p) # original data path
            # Only allow this flag if not downloading the repo
            if ! has_param '-d' "$@"; then
                DATAPATH=${OPTARG}
            fi
            ;;
        n) # original data path
            NEW_DATAPATH=${OPTARG};;
        d)
            REMOVE_ORIGINAL_REPO=1
            download_original_repo;;
        h)
            HELP
            exit;;
        \?)
            echo "Error: Invalid Option"
            exit;;
    esac
done

echo "Moving files from $DATAPATH to $NEW_DATAPATH"

N_SAMPLES=$(ls -l $DATAPATH | grep -c ^d)

mkdir -p $NEW_DATAPATH


TRAIN_PERC=70
VALID_PERC=20

N_TRAIN_SAMPLES=$(($N_SAMPLES*$TRAIN_PERC/100))
N_VALID_SAMPLES=$(($N_SAMPLES*$VALID_PERC/100))
N_VALID_LIM=$(($N_VALID_SAMPLES+$N_TRAIN_SAMPLES))

# echo $N_TRAIN_SAMPLES

ACTIONS=("grasp" "move")
D_TYPES=("train" "valid" "test")
N_DATA=($N_TRAIN_SAMPLES $N_VALID_LIM $N_SAMPLES)

CURR_D_TYPE=""
CURR_DATA_LIM=0

COUNTER=0

copy_dataset () {
    mkdir -p $NEW_DATAPATH/$CURR_D_TYPE

    for ACTION in ${ACTIONS[@]}; do
        mkdir -p $NEW_DATAPATH/$CURR_D_TYPE/$ACTION
    done

    # Copy only as many images as there are lines in the joint_X.txt file
    # WARN: the last image will be dropped, as there is always one less line then there
    # are good images
    while [ $COUNTER -lt $CURR_DATA_LIM ]; do
        for ACTION in ${ACTIONS[@]}; do
            # cp -r $DATAPATH/$COUNTER/$ACTION $NEW_DATAPATH/train/$ACTION/$COUNTER
            local OLD_PATH=$DATAPATH/$COUNTER/$ACTION
            local NEW_PATH=$NEW_DATAPATH/$CURR_D_TYPE/$ACTION/$COUNTER

            mkdir -p $NEW_PATH

            local SEQ_LEN=$(grep -c ^ $OLD_PATH/joint_$COUNTER.txt)
            local SEQ_COUNTER=0

            while [ $SEQ_COUNTER -lt  $SEQ_LEN ]; do
                cp $OLD_PATH/$SEQ_COUNTER.jpeg $NEW_PATH/
                let SEQ_COUNTER=SEQ_COUNTER+1
            done
            
            cp $OLD_PATH/*.txt $NEW_PATH/
        done

        let COUNTER=COUNTER+1
    done
} 

for i in ${!D_TYPES[@]}; do
    CURR_D_TYPE=${D_TYPES[$i]}
    CURR_DATA_LIM=${N_DATA[$i]}

    copy_dataset
done

if [ $REMOVE_ORIGINAL_REPO -eq 1 ]; then
    echo "Removed $DWNLD_ROOT"
    rm -rf $DWNLD_ROOT
fi