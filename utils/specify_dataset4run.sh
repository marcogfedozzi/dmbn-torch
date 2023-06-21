FILES_TO_CONVERT=()
DATASET_NAME="dmbn"
MODEL_SUFFIX="d"
VAR_CAPACITY=10
DATASET_AUGMENTATION="default"

replace_placeholders(){
    # a function that reads a file (passed as argument) and replaces all the placeholders with the corresponding values
    # list of placeholders and corresponding values:
    # - @DATASET_NAME@: $DATASET_NAME
    # - @MODEL_SUFFIX@: $MODEL_SUFFIX
    # - @VAR_CAPACITY@: $VAR_CAPACITY
    # - @DATASET_AUGMENTATION@: $DATASET_AUGMENTATION

    # read the file passed as argument
    file=$(cat $1)
    # substitute all the placeholders with the corresponding values
    file=${file//@DATASET_NAME@/$DATASET_NAME}
    file=${file//@MODEL_SUFFIX@/$MODEL_SUFFIX}
    file=${file//@VAR_CAPACITY@/$VAR_CAPACITY}
    file=${file//@DATASET_AUGMENTATION@/$DATASET_AUGMENTATION}
    # save the modified file as a new file with the same name and the $MODEL_SUFFIX suffix
    # splitting the extension from the filename
    filename="$1"
    extension="${filename##*.}"
    filename="${filename%.*}"
    # save the modified file as a new file with the same name and the $MODEL_SUFFIX suffix

    echo "$file" > $filename"_"$MODEL_SUFFIX"."$extension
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
        DATASET_AUGMENTATION="default"
    elif [ $DATASET_NAME == "bair" ]
    then
        DATASET_NAME="bair"
        MODEL_SUFFIX="b"
        VAR_CAPACITY=64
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