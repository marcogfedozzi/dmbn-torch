# Using the templates

The ones presented in this directory are pre-made templates to be used for specific training
runs of the network. While only few are presented, their parameters can be customized to
generate multiple variations.
The files are not executable as-is, as they need first to be "specialized" for one of the two
dataset considered in this project ('dmbn' or 'bair'). To do so call the `specify_dataset4run.sh` bash script, with the following signature:

```bash

dmbn-torch$ bash hpc/specify_dataset4run.sh -d <datasetname> <hpc/runfiles/runfilename.sh.template>
```

where `datasetname` is one of 'dmbn' or 'bair'. A list of runfiles can be passed at once to be converted in batch, or a directory that will be traversed and all the files in it converted.

> NOTE: The specified copy of the template files will be saved in the current working directory.