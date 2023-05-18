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
import hydra
from hydra.core.config_store import ConfigStore
from dmbn.conf_loader import CheckpointManager, get_training_params, get_model_params, get_dataset_params
from dmbn.lit_trainer import LitDMBN_Trainer, PlotCallback, PrintCallback
from config import InstanceConfig
from omegaconf import OmegaConf
from config import hydra_instantiate
from hydra.utils import get_original_cwd, to_absolute_path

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


cs = ConfigStore.instance()
cs.store(name="instance_config", node=InstanceConfig)

#################################################################################################

#hydra.job.chdir=False


@hydra.main(config_path="../configs", config_name="config", version_base='1.1')
def main(cfg: InstanceConfig):

	#args = hydra.utils.instantiate(cfg)
	args = hydra_instantiate(cfg)

	print(OmegaConf.to_yaml(cfg))

	logger.setLevel(args.train.verbose)

	logger.info(f"PyTorch version: {torch.__version__}")


	dp = DatasetParams(logger)
	print(os.getcwd())

	train_dl, valid_dl, test_dl, (frame_size, joint_size), (output_frame_size, output_joint_size) = get_dataloaders(
		*dp(args.dataset.name, args.dataset.augmentation, args.dataset.time_representation, batch_size=args.train.batch),
			mod_names=("frame", "joint"), 
			num_workers=8, data_rel=get_original_cwd())
	
	args.model.update(
		{
			'frame_size': frame_size, 'joint_size': joint_size, 
			'output_frame_size': output_frame_size, 'output_joint_size': output_joint_size
		}
	)

	MODEL_SAVE_DIR 	= to_absolute_path(f"results/{args.model.name}/models")
	FIG_SAVE_PATH 	= to_absolute_path(f"results/{args.model.name}/images")
	os.makedirs(FIG_SAVE_PATH, exist_ok=True)

	model = LitDMBN_Trainer(args.model, args.train, logger)

	callbacks = [
			PlotCallback(args.train.checkpoints.plot, FIG_SAVE_PATH),
			PrintCallback(args.train.checkpoints.print, logger),
			EarlyStopping(monitor="valid_loss", mode="min")
		]

	if not args.no_save:
		callbacks.append(ModelCheckpoint(
				dirpath=MODEL_SAVE_DIR,
				filename=model.name+"_ep{epoch}",
		   		every_n_epochs=args.train.checkpoints.save,
				monitor="valid_loss",
				save_last=True,
				save_top_k=-1
			)
		)

	trainer = Trainer(callbacks=callbacks,
		check_val_every_n_epoch=int(args.train.checkpoints.valid),
		default_root_dir=MODEL_SAVE_DIR,
		max_epochs=args.train.epochs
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


