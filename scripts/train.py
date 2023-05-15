#!/usr/bin/env python
# coding: utf-8

# # Original DMBN
# 
# Replication of the original model and training  loop.

import torch

from dmbn.model import DMBN
from dmbn.dataset.dataset import get_dataloaders
from dmbn.dataset.configs import DatasetParams
from dmbn.modules import DMBNLoss
from dmbn.modules.early_stopper import EMAEarlyStopper		
from dmbn.utils import load_checkpoint, get_last_checkpoint, train, test, save_checkpoint
import logging
import argparse
from dmbn.conf_loader import CheckpointManager, get_training_params, get_model_params, get_dataset_params

from torch.utils.tensorboard import SummaryWriter

import os

import warnings
warnings.simplefilter('ignore', UserWarning) # Warning due to pytorch 2.0.0 transformer implementation


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#torch.autograd.set_detect_anomaly(True)

torch.set_default_dtype(torch.float32)
torch.set_default_tensor_type(torch.FloatTensor)

torch.backends.cudnn.benchmark = True # see [1] 

print(f"TORCH device {device}")

TO_COMPILE = False # TODO: have yet to optimize the graph of the net
IS_PYTORCH_2 = int(torch.__version__.split('.')[0]) >= 2

logging.basicConfig()
logger = logging.getLogger('train')

def main():

	parser = argparse.ArgumentParser(description="Train the DMBN model")
	parser.add_argument('-d', '--dataset', default='DMBN', choices=['DMBN', 'BAIR'])
	parser.add_argument('--augmentation', choices=['DEFAULT', 'FULLDS', 'TEST', 'DEFAULT_ST'])
	parser.add_argument('-n', '--name', default=None,
		    help="the model's name (will be used to load the best one)")
	parser.add_argument('-l', '--load', nargs='?', const="load-best", default=None, 
		    help=
		    	"specify is this training should resume from a checkpoint. You can specify the path to that "+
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

	args = parser.parse_args()

	logger.setLevel(max(40-10*args.verbose, 10))

	logger.info(f"PyTorch version: {torch.__version__}")

	checkpoint_manager: CheckpointManager = None
	validation_epoch = float("inf")
	if args.config is not None:
		logger.info(f"Loading training configuration file at {args.config}")
		epochs, warmup, lr_cycle, checkpoint_manager = get_training_params(args.config, not args.no_save)
		validation_epoch = checkpoint_manager.get_checkpoint_epoch("valid")
	else:
		epochs, warmup = args.epochs, args.warmup
		lr_cycle = args.lr_cycle if args.lr_cycle is not None else args.warmup

	if args.config_dataset is not None:
		logger.info(f"Loading dataset configuration file at {args.config_dataset}")
		dataset, augmentation = get_dataset_params(args.config_dataset)
	else:
		dataset, augmentation = args.dataset, args.augmentation


	kwargs = {}
	if args.config_model is not None:
		logger.info(f"Loading model configuration file at {args.config_model}")
		model_name, model_merged_size, model_split_heads, model_npf_kwargs, time_kwargs, emb_kwargs = get_model_params(args.config_model)
		kwargs = {'npf_kwargs': model_npf_kwargs, 'time_kwargs': time_kwargs, 'embedding_kwargs': emb_kwargs}
	else:
		model_merged_size, model_split_heads =  1024, True

	if args.name is not None:
		model_name = args.name # overwrite config name from CMD line

	kwargs.update(
		{
			'name': model_name, 'merged_size': model_merged_size, 'split_heads': model_split_heads, 'warmup': warmup
		}
	)

	dp = DatasetParams(logger)

	train_dl, valid_dl, test_dl, (frame_size, joint_size), (output_frame_size, output_joint_size) = get_dataloaders(
		*dp(dataset, augmentation, batch_size=args.batch),
			mod_names=("frame", "joint"), 
			num_workers=8, data_rel='.')

	model = DMBN(
		frame_size, joint_size, 
		output_frame_size, output_joint_size,
		**kwargs
		).to(device=device, dtype=torch.float32)

	optimizer = torch.optim.Adam([
		{'params': (p for m in model.base_layers.values() for p in m.parameters())},
		{'params': (p for m in model.mean_layers.values() for p in m.parameters())},
		{'params': (p for m in model.variance_layers.values() for p in m.parameters()), 
   			'lr': 1e-9 if IS_PYTORCH_2 else 1e-3, 'weight_decay': 1e-1},
		],
		lr=1e-3)

	lr_scheduler = None
	if IS_PYTORCH_2:
		# NOTE: add this only if pytorch ver > 2.0 (pickle error for lower ver)
		lr_scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, 
			#[1e-3, 1e-3, 1e-4], [1e-3, 1e-4, 1e-3],
			[1e-3, 1e-3, 1e-9], [1e-3, 1e-9, 1e-3],
			lr_cycle, mode="triangular2", cycle_momentum=False)
	
		logger.info(f"LR Scheduler with lr cycle {lr_cycle}")
	
	if args.lr_slow_start is not None:
		milestone = int(args.lr_slow_start)
		lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer,
			[
				torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-6, end_factor=1, total_iters=milestone),
				lr_scheduler
			],
			[milestone]
		)
		logger.info(f"Sequential LR Scheduler with milestone at {milestone}")


	criterion = DMBNLoss(weights={'frame':1.0, 'joint':1.0}, criterion_type="gnllloss-beta", beta=0.5, variance_type="log")

	early_stopper = EMAEarlyStopper(patience=20, burn_in=min(warmup//validation_epoch, 10))

	logger.debug(early_stopper)

	writer = SummaryWriter(log_dir=f"results/{model.name}/runs")

	
	MODEL_SAVE_DIR = f"results/{model.name}/models"
	FIG_SAVE_PATH = f"results/{model.name}/images"
	os.makedirs(FIG_SAVE_PATH, exist_ok=True)
	start_epoch = 0

	if args.load is not None:
		if args.load == 'load-best':
			logger.debug(f"Attempting to load best saved model {model.name}")

			model_saved_name = get_last_checkpoint(model.name, MODEL_SAVE_DIR)
		else:
			model_saved_name = args.load 
		
		logger.info(f"Loaded checkpoint at {model_saved_name}") 	 	

			model_saved_name = args.load
			
		if model_saved_name is not None:
			logger.debug(f"Loading model {model_name}")

			loss, start_epoch = load_checkpoint(model_saved_name,
											model, optimizer, early_stopper, criterion, lr_scheduler)
		else:
			logger.warning(f"Unable to load {model.name}")
		
	if IS_PYTORCH_2:
		torch.set_float32_matmul_precision('high')
		if args.compile:
			logger.debug(f"Attempting to compile model as pytorch version is {torch.__version__}")
			try:
				model = torch.compile(model, backend='eager', mode='reduce-overhead')
				torch._dynamo.config.log_level=logging.ERROR
				#torch._dynamo.config.verbose=True
				# https://pytorch.org/docs/master/compile/troubleshooting.html#torchdynamo-errors
			except AttributeError as e:
				logger.debug(f"Unable to compile the model, will fall back to eager execution. {e}")
			else:
				logger.debug("Model successfuly compiled")
	logger.info(f"Model warmup status: {'HOT' if model.hot else 'COLD'}")

	if checkpoint_manager is not None:
		checkpoint_manager.set_context(
			model=model, optimizer=optimizer, criterion=criterion, early_stopper=early_stopper,
			lr_scheduler=lr_scheduler,train_dl=train_dl, valid_dl=valid_dl,
			writer=writer, logger=logger, save_dir=MODEL_SAVE_DIR, fig_save_dir=FIG_SAVE_PATH
		)

	logger.debug(model)

	for epoch in range(start_epoch+1, start_epoch+epochs+1):
		stop = False

		train_epoch_cumloss, observation, y_hat, target, query_times, target_lens = train(model, train_dl, optimizer, criterion, lr_scheduler=lr_scheduler)

		checkpoint_manager.step(loss=train_epoch_cumloss, epoch=epoch)

		stop = checkpoint_manager.status.get('stop', False)
		if stop:
			logger.info(f"Early Stopping at epoch {epoch}")
			break

	writer.flush()
	writer.close()

	# # Best Model
	# 
	# Take the best model from the one held into the early stopper

	best_params = early_stopper.get_best()
	if 'model' in best_params:
		model.load_state_dict(best_params["model"])
		optimizer.load_state_dict(best_params["optimizer"])
		epoch 		= best_params["epoch"]
		loss 			= best_params["loss"]
		save_checkpoint(MODEL_SAVE_DIR, model, optimizer, epoch, loss, early_stopper, criterion, lr_scheduler, "_best")

	else:
		logger.warning("No validation performed, results will refer to training only!")

	epoch_cumloss, _, _, _, _, _ = test(model, test_dl, optimizer, criterion)
	logger.info(f"Final model test loss on one epoch: {epoch_cumloss}")

if __name__=='__main__':
	main()