#!/usr/bin/env python
# coding: utf-8

# # Original DMBN
# 
# Replication of the original model and training  loop.

import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import TQDMProgressBar, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger
from lightning import Fabric

from dmbn.dataset.lit_datamodule import LitDMBNDataModule
from dmbn.callbacks import PlotCallback, LogEmbeddingCallback, UpdateDatamoduleEpochCallback

import logging
import hydra
from hydra.core.config_store import ConfigStore
from config import InstanceConfig
from omegaconf import OmegaConf
from hydra.utils import get_original_cwd, to_absolute_path

import os

import warnings
warnings.simplefilter('ignore', UserWarning) # Warning due to pytorch 2.0.0 transformer implementation
warnings.filterwarnings("ignore", module="matplotlib")

fabric = Fabric(precision='bf16-mixed')

torch.backends.cudnn.benchmark = True # see [1]
torch.set_float32_matmul_precision('high')

logging.basicConfig()
print_logger = logging.getLogger('train')


cs = ConfigStore.instance()
cs.store(name="instance_config", node=InstanceConfig)

#################################################################################################

@hydra.main(config_path="../configs", config_name="config", version_base='1.1')
def main(cfg: InstanceConfig):

	args = hydra.utils.instantiate(cfg)
	

	print_logger.info(OmegaConf.to_yaml(cfg))

	print_logger.setLevel(args.train.verbose)

	print_logger.info(f"PyTorch version: {torch.__version__}")

	datamodule = LitDMBNDataModule(
		args.dataset.params, 
		args.dataset.augmentation, 
		data_rel=get_original_cwd(), 
		num_workers=8,
		batch_size=args.train.batch
	)

	datamodule.prepare_data()
	datamodule.setup('fit') # manual call to ensure proper "sizes" initialization
	
	(frame_size, joint_size) = datamodule.get_input_sizes() 
	(output_frame_size, output_joint_size) = datamodule.get_output_sizes()
	

	args.model.update(
		{
			'frame_size': frame_size, 'joint_size': joint_size, 
			'output_frame_size': output_frame_size, 'output_joint_size': output_joint_size
		}
	)

	print(f"Input frame size: {frame_size}, input joint size: {joint_size}, output frame size: {output_frame_size}, output joint size: {output_joint_size}")

	# Setting PATHs

	LOG_SAVE_PATH 	= os.path.join(args.dataset.params.savepath,args.model.name)
	if not os.path.isabs(LOG_SAVE_PATH):
		LOG_SAVE_PATH 	= to_absolute_path(LOG_SAVE_PATH)
	
	MODEL_SAVE_DIR = os.path.join(LOG_SAVE_PATH, "models")
	FIG_SAVE_PATH = os.path.join(LOG_SAVE_PATH, "images")

	os.makedirs(FIG_SAVE_PATH, exist_ok=True)
	os.makedirs(LOG_SAVE_PATH, exist_ok=True)

	tb_logger = TensorBoardLogger(save_dir=LOG_SAVE_PATH)

	# Model
	LITMODEL = args.model.type
	model = LITMODEL(args, print_logger)


	callbacks = [
			PlotCallback(
				args.train.checkpoints.plot, FIG_SAVE_PATH, args.dataset.params.modality_names, 
				ppc_encoder=datamodule.ppc_encoder, time_as_channel=model.time_as_channel, has_var=model.is_variational),
			EarlyStopping(monitor="validation_loss/loss", mode="min", patience=10),
		]

	if not args.train.no_save:
		callbacks.append(ModelCheckpoint(
				dirpath=MODEL_SAVE_DIR,
				filename=model.name+"_ep{epoch}",
		   		every_n_epochs=args.train.checkpoints.save,
				monitor="validation_loss/loss",
				save_last=True,
				save_top_k=3
			)
		)
	
	if 	args.model.variational_subnet.beta is not None \
		and \
		args.train.checkpoints.get('log_embeddings', None) is not None \
		and \
		args.train.checkpoints.log_embeddings > 0:
		
		callbacks.append(LogEmbeddingCallback(
			args.train.checkpoints.log_embeddings, tb_logger)
		)
	
	if args.dataset.augmentation.obs_tgt_splitter_kwargs.get('sequence_length', None) is not None:
		print_logger.info(f"Using sequence length {args.dataset.augmentation.obs_tgt_splitter_kwargs.sequence_length} for training.")
		callbacks.append(UpdateDatamoduleEpochCallback())

	callbacks.append(TQDMProgressBar(refresh_rate=10))
	callbacks.append(LearningRateMonitor(logging_interval='epoch'))

	if args.model.variational_subnet.beta is not None and args.model.variational_subnet.wait > 0:
		strategy = "ddp_find_unused_parameters_true"
	else:
		strategy = "ddp"

	trainer = Trainer(callbacks=callbacks,
		check_val_every_n_epoch=int(args.train.checkpoints.valid),
		default_root_dir=MODEL_SAVE_DIR,
		min_epochs=max(
			args.train.min_epochs,
			args.train.lr_slow_start+args.train.warmup,
			args.model.variational_subnet.wait+args.model.variational_subnet.warmup
		),
		max_epochs=args.train.epochs,
		logger=tb_logger,
		num_sanity_val_steps=2,
		benchmark=args.train.benchmark,
		strategy=strategy
		#limit_train_batches=50, limit_val_batches=50
		#fast_dev_run=True
		#profiler="simple"
	)

	if args.train.load:
		ckpt_path = os.path.join(MODEL_SAVE_DIR, "last.ckpt")
	else:
		ckpt_path = None
	
	trainer.fit(model, datamodule, ckpt_path=ckpt_path)


	if args.train.test:
		datamodule.setup('test')
		cp_ = "last" if args.dataset.augmentation.obs_tgt_splitter == "random-subsequence" or args.train.checkpoints.save == 0 else "best"
		# always load the last checkpoint for testing if "incremental sequence length" is used
		epoch_cumloss = trainer.test(model, datamodule, ckpt_path=cp_)
		print_logger.info(f"Final model test loss on one epoch: {epoch_cumloss}")
	else:
		print_logger.info(f"Training finished without testing.")


if __name__=='__main__':
	main()