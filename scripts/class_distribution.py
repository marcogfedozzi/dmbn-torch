# Load pretrained classifiers head and backbone, and compute the mean and variance of the 
# Bernoulli emerging from it logits when presented with different inputs.

import torch
from torch import nn

from torchmetrics.classification import MulticlassConfusionMatrix

from lightning.pytorch import Trainer, LightningModule, Callback, seed_everything
from lightning.pytorch.callbacks import TQDMProgressBar
from lightning import Fabric
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import ModelCheckpoint

from dmbn.dataset.lit_datamodule import LitDMBNDataModule
from dmbn.lit_DMBN import LitDMBN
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
import matplotlib
import numpy as np
from functools import partial
from omegaconf import OmegaConf, DictConfig, open_dict
from config import InstanceConfig, hydra_instantiate, MultimodalWeightSampler, VariationalSubnet

import pandas as pd
import seaborn as sns

from contextlib import nullcontext
import warnings

from classify_action import ActionClassifier


logging.basicConfig()
print_logger = logging.getLogger('train')


subplot_adjust = dict(wspace=0.1, hspace=0.1, left=0.05, right=0.8, top=0.9, bottom=0.1)
#################################################################################################

plt.style.use('seaborn')
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'

@hydra.main(config_path="../configs", config_name="clsf-distribution", version_base='1.1')
def main(cfg: InstanceConfig):
	seed_everything(42, workers=True)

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
	datamodule.setup("test")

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
	
	MODEL_SAVE_DIR = os.path.join(LOG_SAVE_PATH,'random',"last.ckpt")



	model = ActionClassifier.load_from_checkpoint(MODEL_SAVE_DIR, strict=False)
	model.freeze()

	test_dl = datamodule.test_dataloader()

	# test_sequence = next(iter(test_dl))
	#idx_test_sequence = [0,4,5,9]
	idx_test_sequence = torch.arange(10)
	num_test_sequences = len(idx_test_sequence)

	params = []
	labels = []

	max_len = 20
	#max_len = test_sequence['observation']['frame'].shape[1]

	k = 0

	mks = list(model.metric.keys())
	print(f"###\n{mks}\n###")

	for j, test_sequence in enumerate(test_dl):

		if j not in idx_test_sequence:
			continue

		params.append({})
		labels.append(np.ones((max_len))*test_sequence['label'].squeeze().detach().cpu().numpy())

		for tail in ('start', 'end'):
			params[k][tail] = {m: np.zeros((max_len, 2)) for m in mks}

			for i in range(max_len):
				num_obs = i+1
				batch = get_obs(test_sequence, num_obs, tail)

				out = model(batch)

				for mod, v in out.items():
					params[k][tail][mod][i,:] = get_mu_sigma(v)
		k += 1


	colors = ['tab:blue', 'tab:orange', 'tab:purple']#, 'tab:red']

	#for fig_num, (subcolors, submod) in enumerate(zip(np.array_split(colors,len(colors)//2), np.array_split(mks,len(mks)//2))):
	
	fig, axes = plt.subplots(num_test_sequences,2)

	supp_ = np.arange(max_len)
	nth_tick = 5

	for row_ax, p, label in zip(axes, params, labels):
		for ax, tail in zip(row_ax, ('start', 'end')):
			for c, mod in zip(colors, mks):
				mu = p[tail][mod][:,0]
				std = p[tail][mod][:,1]
				ax.plot(supp_, mu, label=mod, color=c)
				ax.fill_between(supp_, mu+std, mu-std, alpha=0.2, color=c)

			ax.plot(supp_, label, label='label', color='tab:green', linestyle=' ', marker='o', markersize=4)
			ax.set_xticks(supp_, supp_+1)
			ax.set_yticks([0,1], ['m', 'g'], fontsize=14)
			ax.set_xlim([0, max_len-1])
			ax.set_ylim([-0.2, 1.2])
	
	[l.set_visible(False) for ax in axes[:-1].flatten() for l in ax.xaxis.get_ticklabels()]	

	[l.set_visible(False) for ax in axes[:, -1] for l in ax.yaxis.get_ticklabels() ]	


	# Show only extremas
	for ax, tail in zip(axes[0], ('start', 'end')):
		ax.set_title(f'{tail} observations', 
				fontfamily='STIXGeneral',
				fontweight='bold',fontsize=20)
		

	for ax in axes[-1]:
		ax.set_xlabel('number of observations',
				fontfamily='STIXGeneral',fontsize=16)

		ax.set_xticks(supp_, supp_+1, fontsize=14)
		[l.set_visible(False) for (i,l) in enumerate(ax.xaxis.get_ticklabels()) if ((i+1) % nth_tick != 0 and i != 0)]	
		
	
	handles = [
		plt.plot([],[], color=c, label=m.replace('variational-posterior', 'post').replace('variational-prior', 'prior'))[0] 
					for c, m in zip(colors, mks)
	]
	handles.append(plt.plot([],[], color='tab:green', label='label', linestyle=' ', marker='o')[0])


	axes[0,-1].legend(handles=handles, fontsize=16, bbox_to_anchor=(1.0, 1.0))
	fig.subplots_adjust(**subplot_adjust)
	fig.savefig(os.path.join(LOG_SAVE_PATH, 'random', f'distribution{max_len}-0.png'), dpi=300)


	plt.show(block=False)

	input()

	
def get_obs(test_sequence, num_obs, tail='start'):
	"""Get a random observation from the test sequence"""
	out = {}
	#idxs_ = torch.randperm(num_obs)

	with torch.device('cuda' if torch.cuda.is_available() else 'cpu'):
		for k, v in test_sequence.items():

			if k == 'obs_lens' or k == 'tgt_lens':
				out[k] = torch.as_tensor(num_obs).unsqueeze(0)
				continue

			if k == 'label':
				out[k] = v
				continue

			if isinstance(v, dict):
				out[k] = {}
				for kk, vv in test_sequence[k].items():
					out[k][kk] = vv[:,:num_obs] if tail=='start' else vv[:,-num_obs:]
					out[k][kk] = torch.as_tensor(out[k][kk])
			
			else:

				out[k] = v[:,:num_obs] if tail=='start' else v[:,-num_obs:]
				out[k] = torch.as_tensor(out[k])

	return out

def get_mu_sigma(logits):
	"""
	Compute the mean and standard deviation of the Bernoulli emerging from the logits
	"""

	qp = nn.functional.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()

	mu = qp[1]
	sigma = np.sqrt(qp[1]*qp[0])

	return mu, sigma

if __name__=='__main__':
	main()
