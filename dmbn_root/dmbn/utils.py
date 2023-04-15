__all__ = ["get_last_checkpoint", "save_checkpoint", "print_stats", "load_checkpoint", "train", "test", "validate"]

import torch
import os
from dmbn.dataset.dataset import  obs_tgt_dict_to, unique_times
from dmbn.modules import reshape_padded_td, expand_time_indexes
from dmbn.visualize import plot_observed_target_generated, save_joints_target_generated

import os

from contextlib import nullcontext
from functools import partial

def get_last_checkpoint(model_name, path, limit_max_epoch=None):
	"""Retrieve the latest-saved version of a model with `model_name` name"""

	max_ep = 0
	if not os.path.exists(path): return None
	
	for mod_name in os.listdir(path):
		try:
			# "name_epXYZ.tar"
			ep = int(mod_name.split(f"{model_name}_ep")[1].split(".")[0])
		except (IndexError,  ValueError):
			continue
	
		if ep > max_ep and (limit_max_epoch is None or ep <= limit_max_epoch):
			max_ep = ep
	
	return os.path.join(path, f"{model_name}_ep{max_ep}.tar") if max_ep > 0 else None


def save_checkpoint(save_dir, model, optimizer, epoch, loss, early_stopper, criterion, lr_scheduler=None):
	"""Save the current status of stateful operators"""

	model_name = f"{model.name}_ep{epoch}.tar"

	os.makedirs(save_dir, exist_ok=True)

	lr_sd = {}
	if lr_scheduler is not None:	lr_sd = lr_scheduler.state_dict()

	torch.save({
		'epoch': 					epoch,
		'loss': 					loss,
		'model_state_dict': 		model.state_dict(),
		'optimizer_state_dict': 	optimizer.state_dict(),
		'early_stopper_state_dict': early_stopper.state_dict(),
		'criterion_state_dict': 	criterion.state_dict(),
		'lr_scheduler_state_dict': 	lr_sd
	}, os.path.join(save_dir, model_name))

def print_stats(model, train_dl, criterion, logger=None):
	"""Print simple statistics on the target and generated signals"""

	observation, target, obs_times, tgt_times , _, observation_lens, target_lens = next(iter(train_dl)) # get one example only
	device = next(model.parameters()).device
	obs_times, tgt_times = unique_times(obs_times, tgt_times, device)
	loss, y_hat = _get_loss_(
		observation, target, obs_times, tgt_times, observation_lens, target_lens,
		model, train_dl, criterion, device, context={"time": obs_times})
	
	idx = expand_time_indexes(target_lens, target["frame"].shape[1], target["frame"].device)
	td_tgt = reshape_padded_td(target["frame"], idx).permute((1, 0, 2, 3))
	td_gen = reshape_padded_td(y_hat["frame"], idx).permute((1, 0, 2, 3))

	td_tgt = td_tgt.reshape((td_tgt.shape[0], -1))
	td_gen = td_gen.reshape((td_gen.shape[0], -1))

	if logger is None: return
	logger.debug(f"mean value in frames: " + \
			f"TGT[{td_tgt[:3].detach().clone().cpu().mean(1).numpy()}] vs " + \
			f"GEN[{td_gen[:3].detach().clone().cpu().mean(1).numpy()}] " + \
			f"VAR[{td_gen[3:].detach().clone().cpu().mean(1).numpy()}]"
	)
	logger.debug(f"max value in frames: " + \
			f"TGT[{td_tgt[:3].detach().clone().cpu().max(1)[0].numpy()}] vs " + \
			f"GEN[{td_gen[:3].detach().clone().cpu().max(1)[0].numpy()}] " + \
			f"VAR[{td_gen[3:].detach().clone().cpu().max(1)[0].numpy()}]"
	)

def load_checkpoint(
		model_saved_name,
		model, optimizer, early_stopper, criterion, lr_scheduler=None, logger=None):
	"""
	Reload the state dicts of stateful operators from a saved file
	"""
	
	if logger is not None:
		logger.info(f"## Loaded {os.path.split(model_saved_name)[1]} checkpoint ##")
	checkpoint = torch.load(model_saved_name)
	start_epoch = checkpoint['epoch']
	loss = checkpoint['loss']
	model.load_state_dict(_rename_compiled_model_keys_(checkpoint['model_state_dict']))
	optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
	early_stopper.load_state_dict(checkpoint.get('early_stopper_state_dict', {}))
	criterion.load_state_dict(checkpoint.get('criterion_state_dict', {}))
	if lr_scheduler is not None: lr_scheduler.load_state_dict(checkpoint.get('lr_scheduler_state_dict', {}))
	return loss, start_epoch

def _rename_embedder_keys_(sd):
	"""Need to modify keys of older saved models to match neweer embedder architecture"""
	clean_sd_ = {}
	for k, v in sd.items():
		if 'submodel-encoder-e' not in k: clean_sd_[k] = v
		else:
			w_t = k.split('.')[-1] # weight or bias
			clean_sd_[k.replace(f'network.{w_t}', f'network.0.{w_t}')] = v
	return clean_sd_

def _rename_compiled_model_keys_(sd):
	"""Need to modify keys if loading compiled models"""
	clean_sd_ = {}
	for k, v in sd.items():
		clean_sd_[k.replace('_orig_mod.', '')] = v
	return clean_sd_

def _get_loss_(observation, target, obs_times, tgt_times, observation_lens, target_lens,
		   model, dl, criterion, device, context=None):
	"""Utility function to compute the loss given an observation and target set"""

	observation, target = obs_tgt_dict_to(observation, target, device)

	#query_times = dl.dataset.get_time_instants(target).to(dtype=torch.float32, device=device)
	y_hat = model(observation, observation_lens, tgt_times, target_lens, context=context)

	loss = criterion(y_hat, target, target_lens)

	return loss, y_hat

def _run_(model, dl, optimizer, criterion, lr_scheduler=None, is_train: bool = False):
	""" 
	Function that implements either training or inference on a model for one epo

	Returns:
	- epoch_avgloss: average loss for the epoch
	- observation: the last observation set received as input by the net
	- y_hat: the last generated output of the net
	- target: the last target output for the net
	- query_times: the time instants used to condition the net output
	- target_lens: the number of points in the target set required to the net per each batch
	"""

	model.train(is_train)
	cntx = nullcontext if is_train else torch.no_grad
	epoch_cumloss = 0.0
	device = next(model.parameters()).device

	context_info = {"time": None}

	with cntx():
		for observation, target, obs_times, tgt_times, train_labels, observation_lens, target_lens in dl:
			obs_times, tgt_times = unique_times(obs_times, tgt_times, device)
			context_info["time"] = obs_times
			loss, y_hat = _get_loss_(
										observation, target, 
										obs_times, tgt_times, 
										observation_lens, target_lens, 
										model, dl, criterion, device,
										context_info
									)

			if is_train:
				optimizer.zero_grad(set_to_none=True) # see [2]  
				loss.backward()
				optimizer.step()

			epoch_cumloss += loss.detach().item()

		if is_train:
			try: criterion.step() # for warmup
			except AttributeError(): pass

			if lr_scheduler is not None: lr_scheduler.step()

			model.warm()

	return epoch_cumloss/len(dl), observation, y_hat, target, tgt_times, target_lens

train 		= partial(_run_, is_train=True)
validate 	= partial(_run_, is_train=False)
test 		= partial(_run_, is_train=False)
"""Partial functions specializing the generic _run_"""


def valid_checkpoint(model, train_dl, valid_dl, optimizer, criterion, early_stopper, epoch, writer, logger=None):
	"""
	Computes the per-epoch loss on the validation and training set, and adds those values to the
	Tensorboard writer for tracking.
	
	WARN: this runs inference on the model twice, for a single example each, causing an
	added overload.
	"""
	if logger is not None:
		logger.info(f"########## EPOCH {epoch} ##########")
	train_epoch_cumloss, _, _, _, _, _ = validate(model, train_dl, optimizer, criterion)
	valid_epoch_cumloss, _, _, _, _, _ = validate(model, valid_dl, optimizer, criterion)
	stop = early_stopper(model=model, optimizer=optimizer, loss=valid_epoch_cumloss, epoch=epoch)

	writer.add_scalars("Loss",
		{
			"train": train_epoch_cumloss,
			"validation": valid_epoch_cumloss,
			"es_reference": early_stopper.reference
		},
		epoch
	)

	return {'stop': stop}

def plot_frames_save_joints(fig_save_dir, model, train_dl, valid_dl, criterion, epoch, logger=None):
	"""
	Plot the generated mean and variance images and save the generated mean and var joints.

	WARN: this runs inference on the model twice, for a single example each, causing an
	added overload.
	"""
	if logger is not None:
		logger.info("Plot of reconstructed images")

	device = next(model.parameters()).device
	
	for dl, pfx in zip((train_dl, valid_dl), ("Train", "Valid")):
		observation, target, obs_times, tgt_times, _, observation_lens, target_lens = next(iter(dl))
		obs_times, tgt_times = unique_times(obs_times, tgt_times, device)
		loss, y_hat = _get_loss_(
			observation, target, obs_times, tgt_times, observation_lens, target_lens,
			model, dl, criterion, device, context={"time": obs_times})
		
		plot_observed_target_generated(
			observation["frame"].detach().clone(),
			y_hat["frame"].detach().clone(),
			target["frame"].detach().clone(),
			obs_times.detach().clone(),
			tgt_times.detach().clone(),
			title_prefix=f"{pfx}_Epoch_{epoch}",
			savepath=fig_save_dir
		)

		save_joints_target_generated(
			y_hat["joint"].detach().clone(),
			target["joint"].detach().clone(),
			tgt_times.detach().clone(),
			dirname=f"{pfx}_Epoch_{epoch}",
			savepath=fig_save_dir
			)

	