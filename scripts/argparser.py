import argparse

def parse_args():
	parser = argparse.ArgumentParser(description="Train the DMBN model")
	parser.add_argument('-d', '--dataset', default='DMBN', choices=['DMBN', 'BAIR'])
	parser.add_argument('--augmentation', choices=['DEFAULT', 'FULLDS', 'TEST', 'DEFAULT_ST'])
	parser.add_argument('-n', '--name', default=None,
		    help="the model's name (will be used to load the best one)")
	parser.add_argument('-l', '--load', nargs='?', const="load-best", default=None, 
		    help=
		    	"specify if this training should resume from a checkpoint. You can specify the path to that "+
				"`.tar` file as an argument, otherwise the best one with the current name will be loaded")
	parser.add_argument('--no-save', action='store_true', 
		    help='avoid saving the models')
	parser.add_argument('-e', '--epochs', default=10000)
	parser.add_argument('-w', '--warmup', default=3000)
	parser.add_argument('--compile', action='store_true', help='try to compile the model using Dynamo (experimental, requires Pytorch2.0.0 installed)')
	parser.add_argument('--config',
		    help='specify the path to a config.yml file with in-depth specifics for the training run')
	parser.add_argument('--config-model',
		    help='specify the path to a config.yml file with specifics for model')
	parser.add_argument('--config-dataset',
		    help='specify the path to a config.yml file with specifics for the dataset')
	parser.add_argument('--lr-cycle',
		    help='cycle for the learning rate (default equals warmup)', default=None)
	parser.add_argument('--lr-slow-start', 
		    help='slowly increase the LR from roughly zero to the desired LR with in the specified number of epochs', default=None)
	parser.add_argument('-b', '--batch', default=None, help='batch size (default value depends on augmentation)', type=int)
	parser.add_argument('-v', "--verbose", action='count', default=0, help="set verbosity level")

	parser.parse_args()
	
    

# TODO: if config file are passed use OmegaConf to read them
# given their dictionaries
# update then those dictionaries with the args read from cmdline