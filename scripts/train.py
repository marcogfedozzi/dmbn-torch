#!/usr/bin/env python
# coding: utf-8

# # Original DMBN
# 
# Replication of the original model and training  loop.

import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

from dmbn.model import DMBN
from dmbn.dataset.dataset import get_dataloaders
from dmbn.dataset.configs import DatasetParams
from dmbn.modules import DMBNLoss
from dmbn.modules.early_stopper import EMAEarlyStopper		
from dmbn.utils import load_checkpoint, get_last_checkpoint, train, test, save_checkpoint
import logging
import argparse
from dmbn.conf_loader import CheckpointManager, get_training_params, get_model_params, get_dataset_params
from dmbn.lit_trainer import LitDMBN_Trainer, PlotCallback, PrintCallback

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

logging.basicConfig()
logger = logging.getLogger('train')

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

	return parser.parse_args()

#################################################################################################

def main():

	args = parse_args()	

	logger.setLevel(max(40-10*args.verbose, 10))

	logger.info(f"PyTorch version: {torch.__version__}")

	train_kwargs = {}
	if args.config is not None:
		logger.info(f"Loading training configuration file at {args.config}")
		train_kwargs = get_training_params(args.config, not args.no_save)
	else:
		epochs, warmup = args.epochs, args.warmup
		lr_cycle = args.lr_cycle if args.lr_cycle is not None else args.warmup
		train_kwargs = {'epochs': epochs, 'warmup': warmup, 'lr_cycle': lr_cycle}

	if args.config_dataset is not None:
		logger.info(f"Loading dataset configuration file at {args.config_dataset}")
		dataset, augmentation = get_dataset_params(args.config_dataset)
	else:
		dataset, augmentation = args.dataset, args.augmentation


	model_kwargs = {}
	if args.config_model is not None:
		logger.info(f"Loading model configuration file at {args.config_model}")
		model_name, model_merged_size, model_split_heads, model_npf_kwargs, time_kwargs, emb_kwargs = get_model_params(args.config_model)
		model_kwargs = {'npf_kwargs': model_npf_kwargs, 'time_kwargs': time_kwargs, 'embedding_kwargs': emb_kwargs}
	else:
		model_merged_size, model_split_heads =  1024, True

	if args.name is not None:
		model_name = args.name # overwrite config name from CMD line

	model_kwargs.update(
		{
			'name': model_name, 'merged_size': model_merged_size, 'split_heads': model_split_heads, 'warmup': train_kwargs['warmup']
		}
	)

	dp = DatasetParams(logger)

	train_dl, valid_dl, test_dl, (frame_size, joint_size), (output_frame_size, output_joint_size) = get_dataloaders(
		*dp(dataset, augmentation, batch_size=args.batch),
			mod_names=("frame", "joint"), 
			num_workers=8, data_rel='.')
	
	model_kwargs.update(
		{
			'frame_size': frame_size, 'joint_size': joint_size, 
			'output_frame_size': output_frame_size, 'output_joint_size': output_joint_size
		}
	)

	MODEL_SAVE_DIR 	= f"results/{model_kwargs['name']}/models"
	FIG_SAVE_PATH 	= f"results/{model_kwargs['name']}/images"
	os.makedirs(FIG_SAVE_PATH, exist_ok=True)

	model = LitDMBN_Trainer(model_kwargs, train_kwargs, logger)

	callbacks = [
			PlotCallback(int(train_kwargs["checkpoints"]["plot"]), FIG_SAVE_PATH),
			PrintCallback(int(train_kwargs["checkpoints"]["print"]), logger),
			EarlyStopping(monitor="valid_loss", mode="min")
		]

	if not args.no_save:
		callbacks.append(ModelCheckpoint(
				dirpath=MODEL_SAVE_DIR,
				filename=model.name+"_ep{epoch}",
		   		every_n_epochs=int(train_kwargs["checkpoints"]["save"]),
				monitor="valid_loss",
				save_last=True,
				save_top_k=-1
			)
		)

	trainer = Trainer(callbacks=callbacks,
		check_val_every_n_epoch=int(train_kwargs["checkpoints"]["valid"]),
		default_root_dir=MODEL_SAVE_DIR,
		max_epochs=train_kwargs['epochs']
	)

	if args.load:
		ckpt_path = os.path.join(MODEL_SAVE_DIR, "last.ckpt")
	else:
		ckpt_path = None
	
	trainer.fit(model, train_dl, valid_dl, ckpt_path=ckpt_path)


	epoch_cumloss = trainer.test(model, test_dl)
	logger.info(f"Final model test loss on one epoch: {epoch_cumloss}")

if __name__=='__main__':
	main()


