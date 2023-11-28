# Load pretrained classifiers head and backbone, and compute the mean and variance of the 
# Bernoulli emerging from it logits when presented with different inputs.

import torch
from torch import nn

from lightning.pytorch import seed_everything

from dmbn.dataset.lit_datamodule import LitDMBNDataModule
import os
from omegaconf.listconfig import ListConfig

import logging
import hydra
from hydra.utils import get_original_cwd, to_absolute_path

from typing import Dict

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from config import ClassificationConfig
from utils import get_version_from_load_name


from classify_action import ActionClassifier
from math import ceil


logging.basicConfig()
print_logger = logging.getLogger('train')


subplot_adjust = dict(wspace=0.1, hspace=0.1, left=0.05, right=0.8, top=0.9, bottom=0.1)
#################################################################################################

plt.style.use('seaborn')
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'

colors = ['tab:blue', 'tab:orange', 'tab:purple', 'tab:red', 'tab:green']

#mod_to_print = ['frame', 'joint', 'hidden']
mod_to_print = ['hidden',]

#EXTREMA_ = ('start', 'end'); MAX_LEN = 21
EXTREMA_ = ('full',); MAX_LEN = 40 # actually the number of intervals in which to divide the full observable sequence

PREDICTED_TIME = 'last' # 'end'
# last: the final observed frame (the only possible one for the autoencoder)
# end: the instant t=1

@hydra.main(config_path="../configs", config_name="clsf-distribution", version_base='1.1')
def main(cfg: ClassificationConfig):
	seed_everything(42, workers=True)

	args = hydra.utils.instantiate(cfg)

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
	
	test_dl = datamodule.test_dataloader()

	if isinstance(args.train.loaded_version,ListConfig):
		loaded_versions = list(args.train.loaded_version)
	else:
		loaded_versions = [args.train.loaded_version,]

	models = {}


	for version in loaded_versions:
		MODEL_SAVE_DIR = os.path.join(LOG_SAVE_PATH,'random','obs' if args.predict_last_obs else 'tgt')

		models[version] = ActionClassifier.load_from_checkpoint(os.path.join(MODEL_SAVE_DIR, f"{version}.ckpt"), strict=False)
		models[version].freeze()


	# test_sequence = next(iter(test_dl))
	# idx_test_sequence = [9]
	idx_test_sequence = torch.arange(10)
	num_test_sequences = len(idx_test_sequence)

	params = []
	labels = []

	#max_len = test_sequence['observation']['frame'].shape[1]

	k = 0

	mks = list(list(models.values())[0].metric.keys())


	for j, test_sequence in enumerate(test_dl):

		if j not in idx_test_sequence:
			continue

		params.append({})
		labels.append(np.ones(MAX_LEN)*test_sequence['label'].squeeze().detach().cpu().numpy())

		for tail in EXTREMA_:
			params[k][tail] = {}
			for version in models:
				params[k][tail][version] = {m: np.zeros((MAX_LEN, 2)) for m in mks}

			for i in range(MAX_LEN):
				num_obs = i+1
				batch = get_obs(test_sequence, num_obs, tail)

				for version, model in models.items():
					
					out = model(batch)

					for mod, v in out.items():
						params[k][tail][version][mod][i,:] = get_mu_sigma(v)
		k += 1

	plot2(params, labels, num_test_sequences, MAX_LEN, mks, MODEL_SAVE_DIR, 
	   version='all' if len(loaded_versions)>1 else f"v-{get_version_from_load_name(loaded_versions[0])}")

	plt.show(block=False)

	#print("Press a key to close")
	#input()


def get_obs(test_sequence, num_obs, tail='start'):
	"""
	Get a random observation from the test sequence
	
	The target is always the last observation.
	"""

	out = {}
	#idxs_ = torch.randperm(num_obs)

	with torch.device('cuda' if torch.cuda.is_available() else 'cpu'):
		if tail == 'start':
			indexes	= torch.arange(num_obs)
		elif tail == 'end':
			if num_obs == MAX_LEN:
				indexes = torch.arange(-MAX_LEN,0)
			else:
				indexes = torch.arange(-MAX_LEN,-MAX_LEN+num_obs)
		else:
			indexes = torch.arange(min(ceil(test_sequence['obs_lens'][0].item()/MAX_LEN * num_obs), test_sequence['obs_lens'][0].item()))

		indexes = indexes.to(dtype=torch.long, device='cpu')

		#print(f"[DEBUG]  {indexes[-1]}/{test_sequence['obs_lens'][0].item()-1} [{num_obs}]")
		for k, v in test_sequence.items():

			if k == 'obs_lens':
				out[k] = torch.as_tensor(indexes.shape)
				continue

			if k == 'tgt_lens':
				out[k] = torch.as_tensor(1).unsqueeze(0)
				continue

			if k == 'label':
				out[k] = v
				continue

			if k == 'observation': # observation or target
				out[k] = {}
				for kk, vv in test_sequence[k].items():
					out[k][kk] = torch.as_tensor(vv[:,indexes])

				continue

			if k == 'target': continue
			
			else:
				out[k] = torch.as_tensor(v[:, indexes])


	return out

def get_mu_sigma(logits):
	"""
	Compute the mean and standard deviation of the Bernoulli emerging from the logits
	"""

	qp = nn.functional.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()

	mu = qp[1]
	sigma = np.sqrt(qp[1]*qp[0])

	return mu, sigma

def plot1(params, labels, num_test_sequences, max_len, mks, LOG_SAVE_PATH):

	fig, axes = plt.subplots(num_test_sequences,len(EXTREMA_))

	supp_ = np.arange(max_len)
	nth_tick = 5

	for row_ax, p, label in zip(axes, params, labels):
		for ax, tail in zip(row_ax, EXTREMA_):
			for c, mod in zip(colors, mks):
				mu = p[tail][mod][:,0]
				std = p[tail][mod][:,1]
				ax.plot(supp_, mu, label=mod, color=c)
				ax.fill_between(supp_, np.clip(mu+std, 0.0, 1.0), np.clip(mu-std, 0.0, 1.0), alpha=0.2, color=c)

			ax.plot(supp_, label, label='label', color='tab:green', linestyle=' ', marker='o', markersize=4)
			ax.set_xticks(supp_, supp_+1)
			ax.set_yticks([0,1], ['m', 'g'], fontsize=14)
			ax.set_xlim([0, max_len-1])
			ax.set_ylim([-0.2, 1.2])
	
	[l.set_visible(False) for ax in axes[:-1].flatten() for l in ax.xaxis.get_ticklabels()]	

	[l.set_visible(False) for ax in axes[:, -1] for l in ax.yaxis.get_ticklabels() ]	


	# Show only extremas
	for ax, tail in zip(axes[0], EXTREMA_):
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


def plot2(params, labels, _, max_len, mks, savepath, version='0'):
	# Plot the distance between the mean of the classifier Bernoulli the label
	# for all actions in the same graph (dividing start and end)
	# Ignore the STD as it can be derived from the mean

	fig, axes = plt.subplots(len(EXTREMA_), 1, figsize=(4,len(EXTREMA_)*3))

	axes = np.atleast_1d(axes)

	supp_ = np.arange(max_len)
	nth_tick = MAX_LEN // 4

	for ax, tail in zip(axes, EXTREMA_):
		# reference lines
		ax.plot(supp_, np.zeros_like(supp_), 	color='tab:green', linestyle='--')
		ax.plot(supp_, np.ones_like(supp_)*0.5, color='tab:grey',  linestyle='--')


		for c, mod in zip(colors, mks):

			if mod not in mod_to_print: continue 
			dmu = []
			for p, label in zip(params, labels):
				for pv in p[tail].values():
					mu = pv[mod][:,0]
					delta_mu = np.abs(mu - label)
					dmu.append(delta_mu)
					# mse_mu = (mu - label)**2
					ax.plot(delta_mu, label=mod, color=c, alpha=0.4 if len(p[tail]) == 1 else 0.1, linestyle=(0, (3,1,1,1,1,1)), linewidth=1)
		
			mean_mu = np.mean(dmu, axis=0)
			std_mu = np.std(dmu, axis=0)

			ax.plot(mean_mu, label='mean', color=c, linestyle='-', linewidth=4)
			ax.fill_between(supp_, np.clip(mean_mu+std_mu, 0.0, 1.0), np.clip(mean_mu-std_mu, 0.0, 1.0), alpha=0.2, color=c)


		if tail == "start":
			ax.set_xticks(supp_, supp_+1, fontsize=14)
		elif tail == "end":
			ax.set_xticks(supp_, -supp_[::-1]-1, fontsize=14)
		else:
			ax.set_xticks(supp_, [f"{ceil(100/MAX_LEN * i)}%" for i in range(1,MAX_LEN+1)], fontsize=11)

		ax.set_yticks(np.linspace(0,1,11), np.arange(0,11)/10, fontsize=11)
		ax.set_xlim([0, max_len-1])
		ax.set_ylim([-0.1, 1.1])

		#ax.set_title(f'AE (M={len(p[tail])})', 
		ax.set_title(f'{tail} observations (M={len(p[tail])})', 
				fontfamily='STIXGeneral',
				fontweight='bold',fontsize=16)
		ax.set_ylabel('$|a - \mu_a|$',
				fontfamily='STIXGeneral',fontsize=14)

		[l.set_visible(False) for (i,l) in enumerate(ax.xaxis.get_ticklabels()) if ((i+1) % nth_tick != 0 and i != 0)]	
		[l.set_visible(False) for l in ax.yaxis.get_ticklabels() if l.get_text() not in ['0.0', '0.5', '1.0']]

		ax.set_aspect(10)

	
	axes[-1].set_xlabel('fraction observed',
			fontfamily='STIXGeneral',fontsize=12)
	handles = [
		plt.plot([],[], color=c, label=m.replace('variational-posterior', 'post').replace('variational-prior', 'prior'))[0] 
					for c, m in zip(colors, mks) if m in mod_to_print
	]
	axes[0].legend(handles=handles, fontsize=14, loc='upper right', bbox_to_anchor=(1.02, 1.07), ncol=3, handlelength=1.0)
	#axes[0].legend(handles=handles, fontsize=16, loc='upper center', bbox_to_anchor=(0.5, 1.07), ncol=3, handlelength=1.0)

	#fig.subplots_adjust(**subplot_adjust)
	fig.tight_layout()
	fig.savefig(os.path.join(savepath, f'distribution{max_len}-{len(EXTREMA_)}-{version}.png'), dpi=300, bbox_inches="tight")


if __name__=='__main__':
	main()
