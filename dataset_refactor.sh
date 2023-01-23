#!/bin/bash

DMBN_GIT="https://github.com/myunusseker/Deep-Modality-Blending-Networks/"

DATAPATH="./data/data2020"
NEW_DATAPATH="./data"

HELP () {
    echo    "Script to copy the original DMBN dataset to a new folder while" \
            "formatting it for the current implementation"
    echo    "The original dataset can be found here: $DMBN_GIT"
    echo    "Options:"
    echo    "   -p <path>:  Specify the relative location to the original data folder to copy [default: $DATAPATH]"
    echo    "   -n <path>:  Specify the relative location to the new data folder to generate [default: $NEW_DATAPATH]"
    echo    "   -h       :  Display this help"
}



while getopts "hp:n:" option; do
    case $option in
        p) # original data path
            DATAPATH=${OPTARG};;
        n) # original data path
            NEW_DATAPATH=${OPTARG};;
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


TRAIN_PERC=80

N_TRAIN_SAMPLES=$(($N_SAMPLES*$TRAIN_PERC/100))

# echo $N_TRAIN_SAMPLES

ACTIONS=("grasp" "move")
D_TYPES=("train" "test")
N_DATA=($N_TRAIN_SAMPLES $N_SAMPLES)

CURR_D_TYPE=""
CURR_DATA_LIM=0

COUNTER=0

copy_dataset () {
    mkdir -p $NEW_DATAPATH/$CURR_D_TYPE

    echo $ACTIONS
    for ACTION in ${ACTIONS[@]}; do
        echo $ACTION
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

            echo "SEQ_LEN $SEQ_LEN, SEQ_COUNTER $SEQ_COUNTER"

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

