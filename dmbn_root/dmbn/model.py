__all__ = ["DMBN"]

def __dir__():
	return __all__

import torch
import torch.nn as nn
from typing import Dict, List, Union
from collections import OrderedDict

import matplotlib.pyplot as plt
from functools import partial

# Model structure:
from dmbn.modules import DMBNOriginalFrameFabricator, DMBNOriginalJointFabricator, DMBNOriginalHiddenFabricator

class DMBN(nn.Module):
	def __init__(self,
				 frame_size, joint_size,
				 output_frame_size, output_joint_size,
				 embedding_size=128, merged_size=1024,
				 verbose=False, name="",
				 model_size="large", split_head=False, 
				 warmup=0,
				 npf_kwargs={},
				 time_kwargs={},
				 embedding_kwargs={},
				 *args, **kwargs
		):
		super().__init__()
		# Submodels
		self.name = name
		self.encoders = nn.ModuleDict()
		self.decoders = nn.ModuleDict()
		self.encoders["frame"], self.decoders["frame"] = DMBNOriginalFrameFabricator("frame-submodel", 
									       frame_size, output_frame_size, embedding_size, merged_size, 
												 size=model_size, split_heads=split_head, embedding_kwargs=embedding_kwargs)()
		self.encoders["joint"], self.decoders["joint"] = DMBNOriginalJointFabricator("joint-submodel", 
									       joint_size, output_joint_size, embedding_size, merged_size, 
												 size=model_size, split_heads=split_head, embedding_kwargs=embedding_kwargs)()
		self.verbose = verbose
		self.register_buffer("counter", torch.as_tensor(0))
		self.register_buffer("warmup", torch.as_tensor(warmup))

		self.hidden, self.projector = DMBNOriginalHiddenFabricator(
										"hidden", 
										hidden_size=embedding_size, output_size=merged_size, 
										npf_kwargs=npf_kwargs, time_kwargs=time_kwargs)()
	
		
		
		self.base_layers 			= OrderedDict()
		self.mean_layers 			= OrderedDict()
		self.variance_layers 	= OrderedDict()

		self.emb_len_before_xnp = embedding_size
		self.emb_len_after_xnp 	= self.projector[0].in_features
		self.emb_len_before_decoding = merged_size

		self.discover_variance_layers()
		if split_head:
			self._init_variance_wb_()
		
		self.freeze_variance_layers     = partial(self._fuf_variance_layers_, False)
		self.unfreeze_variance_layers   = partial(self._fuf_variance_layers_, True)
		self.frozen = False
		if not self.hot: self.freeze_variance_layers()

	def forward(self, x, context=None): # mm_input: Dict[str, torch.tensor], input_time_lens, target_times, target_time_lens, context=None):
		"""
		Expects to have as many input tensors as the networks here present,
		placed in a dict with the same modality name as key. Available names:
		- frame
		- joint

		`input_time_lens` represents the number of instants in time used as observation (true cardinality of each batch)

		`target_times` has to  be a list with the time instants in which the modalities
		have to be reconstructed.

		`target_time_lens` represents the number of instants in time used for targets (true cardinality of each batch)

		"""

		##### UNIMODAL ENCODING #####
		# Encode each modality independently of the others
		hidden_modalities = self.encode(x['observation'], x['obs_lens'])
		##### UNI TO MULTIMODAL & TARGET TIMES INSERTION #####
		# Add the information regarding the target times to the multimodal representation
		hidden_target_repr = self.xnp(hidden_modalities, x['obs_lens'], x['tgt_times'], x['tgt_lens'])
		hidden_target_repr = self.project(hidden_target_repr)

		##### TARGET DECODING #####
		# Decode targets for each time instant queried in each batch
		output_modalities = self.decode(hidden_target_repr, x['tgt_lens'])

		return output_modalities
	
	def encode(self, observation, obs_lens):
		"""Encode each modality individually"""
		hidden_modalities = []
		
		for mod, obs in observation.items():
			hidden_modalities.append(self.encoders[mod](obs, obs_lens))

		return hidden_modalities

	def decode(self, hidden_target_repr, tgt_lens):
		"""Decode from a multimodal encoding to the unimodal signals"""
		output_modalities = {}
		for mod, model in self.decoders.items():
			output_modalities[mod] = model(hidden_target_repr, tgt_lens)
		
		return output_modalities

	def xnp(self, hidden_modalities, obs_lens, tgt_times, tgt_lens, context):
		"""Apply the Neural Process instance"""
		hidden_target_repr = self.hidden(hidden_modalities, obs_lens, tgt_times, tgt_lens, context=context)

		return hidden_target_repr

	def project(self, hidden_target_repr):
		"""Project the result of xnp to higher dimension for decoding"""
		
		return self.projector(hidden_target_repr)
	
	def _init_variance_wb_(self):
		"""Initialize parameters of variance layers"""
		op_weight   = lambda t :  t.data.normal_(mean=0.0, std=0.1)
		op_bias     = lambda t :  t.data.zero_().add_(1.0)
		self._apply_to_variance_layers_(op_weight, op_bias)

	def _fuf_variance_layers_(self, unfreeze: bool):
		"""Freeze parameters of variance layers"""
		op_weight   = lambda t :  t.requires_grad_(unfreeze)
		op_bias     = lambda t :  t.requires_grad_(unfreeze)
		self._apply_to_variance_layers_(op_weight, op_bias)
		self.frozen = not unfreeze
		
		if self.verbose:
			print(f"{'un' if unfreeze else ''}freezing variance layers")
	
	def _gradprint_variance_layers_(self):
		"""Print layer's grads"""
		op_   = lambda t: print(t.grad)
		self._apply_to_variance_layers_(op_, op_)

	def _gradnone_variance_layers_(self):
		"""Grads to None"""
		op_   = lambda t: setattr(t, "grad", None)
		self._apply_to_variance_layers_(op_, op_)

	def _apply_to_variance_layers_(self, op_weight, op_bias):
		"""Apply operations only on variance layers"""
		for m in self.variance_layers.values():
			op_weight(m.weight)
			if m.bias is not None:
				op_bias(m.bias)

	def discover_variance_layers(self):
		"""Self-discovery of variance layers"""
		m_, v_, b_ = {}, {}, {}
		for name, module in self.named_modules():
			if  not isinstance(module, nn.Module) or \
		 		not hasattr(module, "weight"): continue
			if  "mean" in name: 	m_[name] = module
			elif "psvar" in name: 	v_[name] = module
			else:					b_[name] = module

		self.base_layers 		= OrderedDict(sorted(b_.items()))
		self.mean_layers 		= OrderedDict(sorted(m_.items()))
		self.variance_layers 	= OrderedDict(sorted(v_.items()))

	@property
	def hot(self):
		return self.counter >= self.warmup

	def warm(self):
		"""Increase counter and unfreeze variance layers if warmed up"""
		self.counter += 1
		if self.hot and self.frozen:
			self.unfreeze_variance_layers()
	
	def set_grad(self):
		"""
		Set variance grad to None explicitly
		
		Might be needed for Adam optimizer to correctly handle
		freezing/defreezing layers, given its stateful nature.

		NOTE: Must be called after loss.backward() but before optim.step()
		"""

		if self.hot: return
		
		self._gradnone_variance_layers_()
	
	#def set_extra_state(self, state):
	#	# freeze if needed, after properly initializing
	#	# the counter 
	#	if not self.hot:    self.freeze_variance_layers()
	#	else:               self.unfreeze_variance_layers()