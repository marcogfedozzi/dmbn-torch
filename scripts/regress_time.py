# Regress Encodings
# 
# In this notebook we'll load pretrained `dmbn` models, using their encoder as the backbone of a net, 
# appending a single fully-connected layer. The aim will be to train that final layer only 
# (therefore leavig the previous encoder unvaried) to regress the time instant at which observation 
# was taken.
# Given the multimodal nature of the net two FCNs will actually be used, one head for each modality, 
# to verify possibile differences in their behavior.
# 
# ## What to expect
# 
# - if the time is encoded as a channel and we don't manage to regress to it, then the network is
# 	 actively removing the information, meaning it wasn't found useful to reconstruct the output.
# - if the time is added as context (and given we use the encoded value before the addition of the 
# 	time as context) the net should have no way of regressing back to it. Any ability to do so would 
# 	mean the net has learned an implicit ordering of the data.
# 
# The ability of the net to _not_ use the time is not inherently detrimental, 
# but is a strong flag signaling the possibility of overfitting on the training set, 
# or the excessive simplicity of the latter.

import torch
from torch import nn

from lightning.pytorch import Trainer, LightningModule, Callback
from lightning import Fabric
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import ModelCheckpoint

from dmbn.dataset.lit_datamodule import LitDMBNDataModule
from dmbn.lit_trainer import LitDMBN
from dmbn.modules.utils import TimeDistributed, reshape_padded_td, expand_time_indexes
import os
from typing import Any

from lightning.pytorch.utilities.types import STEP_OUTPUT


import logging
import hydra
from hydra.core.config_store import ConfigStore
from hydra.utils import get_original_cwd, to_absolute_path

from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from functools import partial
from omegaconf import OmegaConf
from config import InstanceConfig, hydra_instantiate


from contextlib import nullcontext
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

class TimeRegressor(LightningModule):
	def __init__(self, name, backbone: nn.ModuleDict, backbone_output_size, contextualizer, time_as_channel):
		super().__init__()
		self.save_hyperparameters()

		self.name = name
		self.modalities = list(backbone.keys())
		self.backbone = backbone
		self.contextualizer = contextualizer
		self.time_as_channel = time_as_channel
		self.regressor = nn.ModuleDict(
			{k: nn.Sequential(nn.Linear(backbone_output_size, 1), nn.Sigmoid()) for k in backbone.keys()}
		) # time in [0,1]
		# TODO: check also usage of ReLU clamped in [0,1]
		self.criterion = nn.MSELoss()
		
		for s in ('training', 'validation', 'test'):
			setattr(self, f'{s}_step', partial(getattr(self, f'x_step'), step=s))
	
	
	def forward(self, observation, obs_lens, obs_times) -> Dict[str, torch.Tensor]:
		t_hat = {}
		# TODO: set time = 0 if time_as_channel and null_obs
		for k in self.modalities:
			with torch.no_grad():
				x = self.backbone[k](observation[k], obs_lens).squeeze(1)
				x = self.contextualizer(x, {'time': obs_times})

			t_hat[k] = self.regressor[k](x)
		return t_hat


	def x_step(self, batch, batch_idx, step: str) -> STEP_OUTPUT:
		"""
		The loss is the mean of that produced by each FCN head.
		Notice that grad of the loss wrt to each FCN depends only
		on the result produced by that FCN head, so it is as if the
		heads were trained independently.
		"""

		t_hat = self(batch['observation'], batch['obs_lens'], batch['obs_times'])

		idx = expand_time_indexes(batch['obs_lens'], torch.max(batch['obs_lens']).to(self.device))
		t 	= reshape_padded_td(batch['obs_times'], idx)

		loss = torch.tensor(0.0, device=self.device)
		# TODO: add time contextualizer to get behavior of dmbn-cntxt

		for k in self.modalities:
			t_h_ 	= reshape_padded_td(t_hat[k].squeeze(-1), idx)

			l = self.criterion(t_h_, t)
			self.log(f'{step}_{k}_loss', l)
			loss += l/len(t_hat.keys())

		self.log(f'{step}_loss', loss)

		return {'loss': loss, 't_hat': t_hat}
	
	def configure_optimizers(self) -> Any:
		return torch.optim.Adam(self.regressor.parameters(), lr=1e-3)
	
class ZeroOutTime(Callback):
	"""
	A callback that zeroes out the time in the observation before that is passed
	to the net for training.
	"""
	def __init__(self):
		super().__init__()

	def on_train_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
		if pl_module.time_as_channel:
			for mod in pl_module.modalities:
				batch['observation'][mod][:,:,-1] = torch.zeros_like(batch['observation'][mod][:,:,-1])

#################################################################################################

@hydra.main(config_path="../configs", config_name="regress-time", version_base='1.1')
def main(cfg: InstanceConfig):
	args = hydra_instantiate(cfg)

	print(OmegaConf.to_yaml(cfg))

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
	datamodule.setup('fit')

	(frame_size, joint_size) = datamodule.get_input_sizes() 
	(output_frame_size, output_joint_size) = datamodule.get_output_sizes()

	args.model.update(
		{
			'frame_size': frame_size, 'joint_size': joint_size, 
			'output_frame_size': output_frame_size, 'output_joint_size': output_joint_size
		}
	)

	callbacks=[]

	model_save_name = args.model.name
			
	if "-notime" in args.model.name:
		callbacks.append(ZeroOutTime())
		print_logger.info("Zeroing out time in the observation")
		args.model.name = args.model.name.replace("-notime", "")
	
	
	LOG_SAVE_PATH 	= os.path.join(args.dataset.params.savepath,args.model.name)
	if not os.path.isabs(LOG_SAVE_PATH):
		LOG_SAVE_PATH 	= to_absolute_path(LOG_SAVE_PATH)

	MODEL_SAVE_DIR = os.path.join(LOG_SAVE_PATH, "models", "last.ckpt")

	print(MODEL_SAVE_DIR)

	REGR_SAVE_PATH = to_absolute_path(f'results_t/{args.model.name}')
	os.makedirs(REGR_SAVE_PATH, exist_ok=True)

	callbacks += [
		EarlyStopping(monitor='validation_loss', patience=5, mode='min'),
		ModelCheckpoint(dirpath=REGR_SAVE_PATH,
		filename=model_save_name+"_{epoch}",
		monitor="validation_loss",
		every_n_epochs=None,
		save_last=True,
		save_top_k=1)
		]

	if args.model.name[:6] == 'random':
		print_logger.info("Randomly initialized model (frozen)")
		fullmodel = LitDMBN(args.model, args.train, print_logger, modalities=tuple(args.dataset.params.modality_names))
	else:
		fullmodel = LitDMBN.load_from_checkpoint(MODEL_SAVE_DIR)

	
	
	model = TimeRegressor(args.model.name, 
		       fullmodel.model.encoders, 
					 fullmodel.model.emb_len_before_xnp,
					 fullmodel.model.hidden.contextualizer,
					 fullmodel.time_as_channel
					)


	

	tb_logger = TensorBoardLogger(save_dir=REGR_SAVE_PATH)

	trainer = Trainer(
		check_val_every_n_epoch=10, 
		logger=tb_logger, default_root_dir=MODEL_SAVE_DIR,
		max_epochs=args.train.epochs,
		callbacks=callbacks
	)

	trainer.fit(model, datamodule=datamodule)

	datamodule.setup('test')

	loss = trainer.test(model, datamodule=datamodule, ckpt_path='best')
	print(f"Final model test losses: {loss}")

if __name__=='__main__':
	main()