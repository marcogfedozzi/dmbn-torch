# Regress Encodings
# 
# In this notebook we'll load pretrained `dmbn` models, using their encoder as the backbone of a net, 
# appending a single fully-connected layer. The aim will be to train that final layer only 
# (therefore leavig the previous encoder unvaried) to classify the action executed by the arm.
# Given the multimodal nature of the net two FCNs will actually be used, one head for each modality, 
# to verify possibile differences in their behavior.

import torch
from torch import nn

from torchmetrics.classification import MulticlassConfusionMatrix

from lightning.pytorch import Trainer, LightningModule, Callback
from lightning.pytorch.callbacks import TQDMProgressBar
from lightning import Fabric
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import ModelCheckpoint

from dmbn.dataset.lit_datamodule import LitDMBNDataModule
from dmbn.lit_DMBN import LitDMBN
from dmbn.lit_AE import LitAE
from dmbn.modules.masking import get_masked_len
import os
from typing import Any, List

from lightning.pytorch.utilities.types import STEP_OUTPUT

from lightning.pytorch import LightningModule


import logging
import hydra
from hydra.core.config_store import ConfigStore
from hydra.utils import get_original_cwd, to_absolute_path

from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from functools import partial
from omegaconf import OmegaConf, DictConfig, open_dict
from config import InstanceConfig, hydra_instantiate, MultimodalWeightSampler, VariationalSubnet, ImageSubnet, PPCSubnet


import pandas as pd
import seaborn as sns


from contextlib import nullcontext
import warnings

warnings.simplefilter('ignore', UserWarning) # Warning due to pytorch 2.0.0 transformer implementation
warnings.filterwarnings("ignore", module="matplotlib")

fabric = Fabric(precision='bf16-mixed', accelerator='cuda')

torch.backends.cudnn.benchmark = True # see [1]
torch.set_float32_matmul_precision('high')

logging.basicConfig()
print_logger = logging.getLogger('train')


cs = ConfigStore.instance()
cs.store(name="instance_config", node=InstanceConfig)

class ActionClassifier(LightningModule):
	def __init__(self, name,
	      	backbone_type,
	      	backbone_kwargs,  
			backbone_state_dict=None, 
			n_samples=None, 
		  	savepath=None):
		
		super().__init__()

		self.save_hyperparameters(ignore='backbone_state_dict')

		self.name = name

		self.backbone = backbone_type(backbone_kwargs)

		if backbone_state_dict is not None:
			print(f"Loading pretrained backbone")
			backbone_type.load_state_dict(self.backbone, state_dict=backbone_state_dict, strict=False)

		backbone_output_size = self.backbone.emb_len_before_xnp
		self.modalities = self.backbone.modality_names
		self.backbone.freeze()


		self.is_variational = hasattr(self.backbone, 'variational_net') and self.backbone.is_variational

		if self.is_variational and n_samples is None:
			n_samples = self.backbone.variational_subnet.valid_samples,

		self.n_samples = n_samples
		self.savepath = savepath

		# FCN classifier that takes as input the output of the backbone and outputs the action (binary value)

		keys = self.modalities.copy()
		insize = {k: backbone_output_size for k in keys}

		if self.is_variational:
			for p in ('posterior', 'prior'):
				keys.append(f'variational-{p}')
				insize[f'variational-{p}'] = 2*self.backbone.variational_net.capacity if self.n_samples <= 0 else self.backbone.variational_net.capacity

		self.classify_z = self._classify_pz_ if self.n_samples <= 0 else self._classify_z_samples_

		# either 2 or 3 depending on the presence of the variational net
		# NOTE: if the variational net is present I expect the action information
		# to be extracted from the the var net output only, as that would mean that the
		# stochastic info is entirely contained in the var net

		self.classifier = nn.ModuleDict(
			{k: nn.Linear(insize[k], 2) for k in keys}
		) # two actions: 0 = grasp, 1 = move

		self.classifier.add_module('hidden', nn.Linear(self.backbone.emb_len_after_xnp if isinstance(self.backbone, LitDMBN) else self.backbone.emb_len_before_decoding,2))

		self.criterion = nn.CrossEntropyLoss()
		
		self.metric = nn.ModuleDict({k: MulticlassConfusionMatrix(num_classes=2) for k in self.classifier.keys()})

		for s in ('training', 'validation', 'test'):
			setattr(self, f'{s}_step', partial(getattr(self, f'x_step'), step=s))
	

	def _get_variational_input_(self, h_obs, tgt, tgt_lens):
		# VM expects a list from which to gather the first element only
		e = []
		with torch.no_grad():
			for k in self.modalities:
				e.append(self.backbone[k](tgt[k], tgt_lens).squeeze(1))
		return e

	def _classify_pz_(self, pz_post, pz_pre):
		"""take as input the latent distribution and return the action logits"""
		return self.classifier['variational-posterior'](pz_post.squeeze(1)),self.classifier['variational-prior'](pz_pre.squeeze(1))
	
	def _classify_z_samples_(self, pz_post, pz_pre):
		"""take as input samples from the latent distribution and return the action logits"""
		z_post = self.backbone.variational_net.sample(self.n_samples, 'train')
		z_pre = self.backbone.variational_net.sample(self.n_samples, 'test')

		return self.classifier['variational-posterior'](z_post).mean(dim=1), \
				self.classifier['variational-prior'](z_pre).mean(dim=1)

	
	def forward(self, batch) -> Dict[str, torch.Tensor]:
		a_hat = {}
		x = {}
		e = self.backbone.encode(batch['observation'], batch['obs_lens'])

		for i, k in enumerate(self.modalities):
			x[k] = e[i] # [batch, time, b_o_s]
			
			per_frame_logits = self.classifier[k](x[k]) # [batch, time, 2]

			# we need to reduce the dimensionality by averaging the logits over time, ignoring padding
			mask = get_masked_len(per_frame_logits, batch['obs_lens'], True).unsqueeze(-1) # [batch, time, 1]
			a_hat[k] = per_frame_logits.masked_fill(~mask, torch.nan).nanmean(dim=1) # [batch, 2]
		

		# TODO: make this as transparent as possible
		if isinstance(self.backbone, LitDMBN):
			# generate the hidden representation after the XNP by querying for the last time step
			tgt_lens = torch.ones_like(batch['tgt_lens'], dtype=torch.int64, device=batch['tgt_lens'].device)
			tgt_times = torch.ones((batch['tgt_times'].shape[0],1), dtype=torch.float32, device=batch['tgt_times'].device)

			h = self.backbone.hidden(e, batch['obs_lens'], tgt_times, tgt_lens, context={'time': batch['obs_times']})
		
		elif isinstance(self.backbone, LitAE):
			# generaate the hidden representation after the projection by simply averaing the values
			# across the autoencoded signal

			h = self.backbone.projector(torch.sum(e, dim=0)) # [batch, 1, capacity]

			mask = get_masked_len(h, batch['obs_lens'], True).unsqueeze(-1) # [batch, time, 1]
			h = h.masked_fill(~mask, torch.nan).nanmean(dim=1) # [batch, 2]

		a_hat['hidden'] = self.classifier['hidden'](h.squeeze(1))

		if self.is_variational: # shallow and deep VM
			# NOTE: For a deep variational net, only the frame information is used
			with torch.no_grad():
				self.backbone.variational_net.forward(
					e, 
					batch['observation'], batch['obs_lens'], 
					batch['target'], batch['tgt_lens'],
					self.backbone.encode,
					'train' # to generate both posterior and prior pz
				)
				
				pz_post = self.backbone.variational_net.pz['posterior']
				pz_pre = self.backbone.variational_net.pz['prior']

			# print the self.backbone.variational_net weights

			a_hat['variational-posterior'], a_hat['variational-prior'] = self.classify_z(pz_post, pz_pre) # [batch, 2]
		

		return a_hat

	def x_step(self, batch, batch_idx, step: str) -> STEP_OUTPUT:
		"""
		The loss is the mean of that produced by each FCN head.
		Notice that grad of the loss wrt to each FCN depends only
		on the result produced by that FCN head, so it is as if the
		heads were trained independently.
		"""

		a_hat = self(batch) # [batch, 2]


		loss = torch.tensor(0.0, device=self.device)

		for k in a_hat.keys():

			l = self.criterion(a_hat[k], batch['label'].to(dtype=torch.long))
			self.log(f'{step}_{k}_loss', l)
			loss += l/len(a_hat.keys())

		self.log(f'{step}_loss', loss)


		return {'loss': loss, 'a_hat': a_hat, 'a': batch['label']}
	
	def on_test_batch_end(self, outputs: STEP_OUTPUT | None, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> None:
		for k, v in outputs['a_hat'].items():
			self.metric[k](v, outputs['a'].to(dtype=torch.long, device=self.device))
	
	def on_test_epoch_end(self) -> None:
		for k, v in self.metric.items():
			cm_ = v.compute().detach().cpu().numpy().astype(np.int32)

			fig_ = create_confusion_matrix(cm_, f"ConfusionMatrix {k}")
			if self.savepath is not None:
				plt.savefig(os.path.join(self.savepath,f"confusion_matrix_{k}.png"))
			# log the confusion matrix as an image
			self.logger.experiment.add_figure(f"ConfusionMatrix {k}", fig_, self.current_epoch)

			#v.reset()
	
	def configure_optimizers(self) -> Any:
		return torch.optim.Adam(self.classifier.parameters(), lr=1e-3)

def create_confusion_matrix(cm: np.ndarray, title: str, labels: List[str] = ['0', '1']) -> plt.Figure:
	"""Genereate the image of a confusion matrix by using pandas and seaborn"""
	df_confmat = pd.DataFrame(cm, index=labels, columns=labels)
	fig = plt.figure(figsize=(5, 5))
	ax = sns.heatmap(df_confmat, annot=True, fmt="d", cmap=plt.cm.Blues)
	ax.set_ylabel('True label')
	ax.set_xlabel('Predicted label')
	ax.set_title(title)
	return fig

	
class ZeroOutTime(Callback):
	"""
	A callback that zeroes out the time in the observation before that is passed
	to the net for training.
	"""
	def __init__(self, time_as_channel: bool):
		super().__init__()
		self.time_as_channel = time_as_channel

	def on_train_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
		if self.time_as_channel:
			for mod in pl_module.modalities:
				batch['observation'][mod][:,:,-1] = torch.zeros_like(batch['observation'][mod][:,:,-1])

#################################################################################################

@hydra.main(config_path="../configs", config_name="clsf-action", version_base='1.1')
def main(cfg: InstanceConfig):
	args = hydra_instantiate(cfg)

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
	datamodule.setup("fit")

	(frame_size, joint_size) = datamodule.get_input_sizes() 
	(output_frame_size, output_joint_size) = datamodule.get_output_sizes()

	args.model.update(
		{
			'frame_size': frame_size, 'joint_size': joint_size, 
			'output_frame_size': output_frame_size, 'output_joint_size': output_joint_size
		}
	)
	
	LOG_SAVE_PATH 	= os.path.join(args.dataset.params.savepath,args.model.name)
	if not os.path.isabs(LOG_SAVE_PATH):
		LOG_SAVE_PATH 	= to_absolute_path(LOG_SAVE_PATH)

	MODEL_SAVE_DIR = os.path.join(LOG_SAVE_PATH, "models", "last.ckpt")

	print_logger.debug(f"Model save dir: {MODEL_SAVE_DIR}")

	LITMODEL: LightningModule = args.model.type
	

	if args.model.name[:6] == 'random':
		print_logger.info("Randomly initialized model (frozen)")
		state_dict = None
	else:
		print_logger.info(f"Loading state dict and kwargs from  {MODEL_SAVE_DIR}")

		args, state_dict = fix_old_models(MODEL_SAVE_DIR, args)
		
		#try:
		
		#except KeyError as e:
		#	print("### Unable to load model directly from checkpoint, resorting to hybrid loading ###")
		#	hparams = torch.load(MODEL_SAVE_DIR)['hyper_parameters']
		#	hparams['model_kwargs']['image_subnet'] = args.model.image_subnet
		#	hparams['model_kwargs']['ppc_subnet'] = args.model.ppc_subnet
		#	fullmodel = LitDMBN.load_from_checkpoint(MODEL_SAVE_DIR, 
		#				model_kwargs=hparams['model_kwargs'])


	print_logger.info(f"Num samples: {args.model.variational_subnet.valid_samples}")
	
	REGR_SAVE_PATH = to_absolute_path(f"results_a/{args.model.name}/{args.dataset.augmentation.obs_tgt_splitter_kwargs.get('type', 'random')}")
	os.makedirs(REGR_SAVE_PATH, exist_ok=True)

	model = ActionClassifier(args.model.name, 
			   	LITMODEL,
				backbone_kwargs=args,
				backbone_state_dict=state_dict, 
				n_samples=args.model.variational_subnet.valid_samples,
				savepath=REGR_SAVE_PATH,
			)

	callbacks=[
			EarlyStopping(monitor='validation_loss', patience=5, mode='min'),
			ModelCheckpoint(dirpath=REGR_SAVE_PATH,
				filename=model.name+"_{epoch}",
				monitor="validation_loss",
				every_n_epochs=None,
				save_last=True,
				save_top_k=1)
		]
	if "notime" in args.model.name:
		callbacks.append(ZeroOutTime(model.backbone.time_as_channel))
		print_logger.info("Zeroing out time in the observation")

	tb_logger = TensorBoardLogger(save_dir=REGR_SAVE_PATH)

	callbacks.append(TQDMProgressBar(refresh_rate=10))

	trainer = Trainer(
		check_val_every_n_epoch=10, 
		logger=tb_logger, default_root_dir=MODEL_SAVE_DIR,
		max_epochs=args.train.epochs,
		callbacks=callbacks
	)

	trainer.fit(model, datamodule=datamodule)

	datamodule.setup("test")

	loss = trainer.test(model, datamodule=datamodule, ckpt_path='best')
	
	print(f"Final model test losses: {loss}")

def fix_old_models(checkpoint, args):
	CP = torch.load(checkpoint, map_location=lambda storage, loc: storage)

	hyperparams:DictConfig = CP["hyper_parameters"]
	kwargs = {}

	if "model_kwargs" in hyperparams:
		if 'variational_kwargs' in hyperparams['model_kwargs']:
			with open_dict(hyperparams['model_kwargs']):
				hyperparams['model_kwargs']['variational_subnet'] = VariationalSubnet(**hyperparams['model_kwargs']['variational_kwargs'])
				hyperparams['model_kwargs']['variational_subnet']['_target_']  = 'config.VariationalSubnet'

				tmp = hyperparams['model_kwargs']['variational_subnet']['capacity']
				if tmp is None or tmp<0:
					hyperparams['model_kwargs']['variational_subnet']['capacity'] = 0

		if not 'embedding_size' in hyperparams['model_kwargs']:
			with open_dict(hyperparams['model_kwargs']):
				hyperparams['model_kwargs']['embedding_size'] = 128

		if not 'mmw_sampler' in hyperparams['model_kwargs']:
			with open_dict(hyperparams['model_kwargs']):
				hyperparams['model_kwargs']['mmw_sampler'] = MultimodalWeightSampler()
		
		if not 'image_subnet' in hyperparams['model_kwargs']:
			with open_dict(hyperparams['model_kwargs']):
				hyperparams['model_kwargs']['image_subnet'] = ImageSubnet()
		if not 'ppc_subnet' in hyperparams['model_kwargs']:
			with open_dict(hyperparams['model_kwargs']):
				hyperparams['model_kwargs']['ppc_subnet'] = PPCSubnet()


		args = DictConfig({'model': hyperparams['model_kwargs'], 'train': hyperparams['train_kwargs'], 'dataset':args.dataset,
			'modalities': hyperparams['model_kwargs']['modality_names']})


	state_dict = CP['state_dict']

	for k in list(state_dict.keys()):
		# check if k begins with 'model.'
		if k[:6] == 'model.':
			state_dict[k[6:]] = state_dict.pop(k)
	
	if 'training_variational_model.projector.0.bias' in state_dict:
		beta = hyperparams['model_kwargs']['variational_subnet']['beta'] if 'model_kwargs' in hyperparams else hyperparams['args'].model.variational_subnet.beta
		beta = torch.as_tensor([]) if beta is None else torch.as_tensor(beta)
		state_dict['variational_net.beta'] = beta


		capacity  = hyperparams['model_kwargs']['variational_subnet']['capacity'] if 'model_kwargs' in hyperparams else hyperparams['args'].model.variational_subnet.capacity
		state_dict['variational_net.capacity'] = torch.as_tensor(capacity)

		state_dict['variational_net.projector.0.bias'] = state_dict.pop('training_variational_model.projector.0.bias')
		state_dict['variational_net.projector.0.weight'] = state_dict.pop('training_variational_model.projector.0.weight')

		state_dict.pop('validation_variational_model.projector.0.bias')
		state_dict.pop('validation_variational_model.projector.0.weight')

		state_dict['variational_net.model.posterior.projector.0.bias'] = state_dict['variational_net.projector.0.bias']
		state_dict['variational_net.model.posterior.projector.0.weight'] = state_dict['variational_net.projector.0.weight']
		state_dict['variational_net.model.prior.projector.0.bias'] = state_dict['variational_net.projector.0.bias']
		state_dict['variational_net.model.prior.projector.0.weight'] = state_dict['variational_net.projector.0.weight']
	
	if 'mmw_sampler.alpha' in state_dict:
		if state_dict['mmw_sampler.alpha'].dim() == 1:	state_dict['mmw_sampler.alpha'].unsqueeze_(1)



	return args, state_dict

if __name__=='__main__':
	main()
