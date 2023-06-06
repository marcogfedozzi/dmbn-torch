#!/usr/bin/env python
# coding: utf-8

# # Original DMBN
# 
# Replication of the original model and training  loop.

import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, StochasticWeightAveraging
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger
from lightning import Fabric

from dmbn.dataset.dataset import get_dataloaders
import logging
import hydra
from hydra.core.config_store import ConfigStore
from dmbn.lit_trainer import LitDMBN, PlotCallback, PrintCallback, LogEmbeddingCallback, LogGraph
from config import InstanceConfig
from omegaconf import OmegaConf
from config import hydra_instantiate
from hydra.utils import get_original_cwd, to_absolute_path

import os

import warnings
warnings.simplefilter('ignore', UserWarning) # Warning due to pytorch 2.0.0 transformer implementation

fabric = Fabric(precision='bf16-mixed')

#device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#torch.autograd.set_detect_anomaly(True)

torch.set_default_dtype(torch.float32)
torch.set_default_tensor_type(torch.FloatTensor)

torch.backends.cudnn.benchmark = True # see [1] 

#print(f"TORCH device {device}")

logging.basicConfig()
print_logger = logging.getLogger('train')


cs = ConfigStore.instance()
cs.store(name="instance_config", node=InstanceConfig)

#################################################################################################

@hydra.main(config_path="../configs", config_name="config", version_base='1.1')
def main(cfg: InstanceConfig):

	args = hydra_instantiate(cfg)

	print(OmegaConf.to_yaml(cfg))

	print_logger.setLevel(args.train.verbose)

	print_logger.info(f"PyTorch version: {torch.__version__}")


	print(os.getcwd())

	train_dl, valid_dl, test_dl, (frame_size, joint_size), (output_frame_size, output_joint_size) = get_dataloaders(
			dataset_params=args.dataset.params,
			dataset_augmentation=args.dataset.augmentation,
			batch_size=args.train.batch,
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
	LOG_SAVE_PATH 	= to_absolute_path(f"results/{args.model.name}")
	os.makedirs(FIG_SAVE_PATH, exist_ok=True)
	os.makedirs(LOG_SAVE_PATH, exist_ok=True)

	tb_logger = TensorBoardLogger(save_dir=LOG_SAVE_PATH)

	model = LitDMBN(args.model, args.train, print_logger)

	callbacks = [
			PlotCallback(args.train.checkpoints.plot, FIG_SAVE_PATH),
			PrintCallback(args.train.checkpoints.print, print_logger),
			EarlyStopping(monitor="valid_loss", mode="min"),
			#LogGraph(tb_logger, test_dl),
#			StochasticWeightAveraging(swa_lrs=1e-2) # currently not supported for multiple optimizers/schedulers
		]

	if not args.train.no_save:
		callbacks.append(ModelCheckpoint(
				dirpath=MODEL_SAVE_DIR,
				filename=model.name+"_ep{epoch}",
		   		every_n_epochs=args.train.checkpoints.save,
				monitor="valid_loss",
				save_last=True,
				save_top_k=-1
			)
		)
	
	if args.train.checkpoints.get('log_embeddings', None) is not None \
		and \
		args.train.checkpoints.log_embeddings > 0:
		
		callbacks.append(LogEmbeddingCallback(
			args.train.checkpoints.log_embeddings, tb_logger)
		)


	trainer = Trainer(callbacks=callbacks,
		check_val_every_n_epoch=int(args.train.checkpoints.valid),
		default_root_dir=MODEL_SAVE_DIR,
		min_epochs=max(
			args.train.min_epochs,
			max(
				args.train.warmup, 
				args.train.lr_cycle, 
				args.train.lr_slow_start, 
				args.model.variational_kwargs.warmup)*2
			),
		max_epochs=args.train.epochs,
		logger=tb_logger
	)

	if args.train.load:
		ckpt_path = os.path.join(MODEL_SAVE_DIR, "last.ckpt")
	else:
		ckpt_path = None
	
	trainer.fit(model, train_dl, valid_dl, ckpt_path=ckpt_path)


	epoch_cumloss = trainer.test(model, test_dl)
	print_logger.info(f"Final model test loss on one epoch: {epoch_cumloss}")

if __name__=='__main__':
	main()


