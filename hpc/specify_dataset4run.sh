FILES_TO_CONVERT=()

replace_placeholders(){
    # a function that reads a file (passed as argument) and replaces all the placeholders with the corresponding values

    # read the file passed as argument
    file=$(cat $1)
    # substitute all the placeholders with the corresponding values
    file=${file//@DATASET_NAME@/$DATASET_NAME}
    file=${file//@MODEL_SUFFIX@/$MODEL_SUFFIX}
    file=${file//@VAR_CAPACITY@/$VAR_CAPACITY}
    file=${file//@DATASET_AUGMENTATION@/$DATASET_AUGMENTATION}
    file=${file//@LOSS_BETA@/$LOSS_BETA}

    filename=$(basename -- "$1")
    extension="${filename##*.}"
    filename="${filename%.sh.template}"
    
    # save the modified file as a new file with the same name and the $MODEL_SUFFIX suffix

    echo "$file" > $filename"_"$MODEL_SUFFIX".sh"
}

# read flags from command line:
# -d: specify the dataset name (either 'dmbn' or 'bair')

while getopts ":d:" opt; do
  case $opt in
    d) DATASET_NAME="$OPTARG"
    if [ $DATASET_NAME == "dmbn" ]
    then
        DATASET_NAME="dmbn"
        MODEL_SUFFIX="d"
        VAR_CAPACITY=10
        LOSS_BETA=0.01
        DATASET_AUGMENTATION="default"
    elif [ $DATASET_NAME == "bair" ]
    then
        DATASET_NAME="bair"
        MODEL_SUFFIX="b"
        VAR_CAPACITY=64
        LOSS_BETA=0.1
        DATASET_AUGMENTATION="vanilla"
    else
        echo "Invalid dataset name: $DATASET_NAME"
        exit 1
    fi
    ;;
    \?) echo "Invalid option -$OPTARG" >&2
    ;;
  esac
done



# loop over all the files in the FILES_TO_CONVERT list
for arg in "${@:3}"
do
    # if the file is a directory, add all the files in the directory to the FILES_TO_CONVERT list
    if [ -d $arg ]
    then
        FILES_TO_CONVERT+=($arg/*)
    # otherwise, add the file to the FILES_TO_CONVERT list
    else
        FILES_TO_CONVERT+=($arg)
    fi

done

for file in "${FILES_TO_CONVERT[@]}"
do
    echo "Substituting placeholders in " $file
    replace_placeholders $file
done