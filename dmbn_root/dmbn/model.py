__all__ = ["IMeanVarianceEstimator"]

def __dir__():
	return __all__

import torch
import torch.nn as nn
from collections import OrderedDict

from functools import partial

# Model structure:
from dmbn.modules import (
	DMBNOriginalFrameFabricator, 
	DMBNOriginalJointFabricator, 
	DMBNOriginalHiddenFabricator, 
	MultimodalWeightSamplerFabricator, MultimodalWeighter)

from dmbn.typing import modalities as DTM
from dmbn.typing import joints as DTJ
from dmbn.typing import frames as DTF

class IMeanVarianceEstimator(nn.Module):
	def  __init__(self, *args, **kwargs) -> None:
		super().__init__(*args, **kwargs)

		self.encoders = nn.ModuleDict()
		self.decoders = nn.ModuleDict()

		self.base_layers 			= OrderedDict()
		self.mean_layers 			= OrderedDict()
		self.variance_layers 		= OrderedDict()
		self.backbone_layers 		= OrderedDict() # pretrained backbone layers
		self.npf_layers 			= OrderedDict() 

		
		self.modality_names = args.model.modality_names
		
		##### Modality Types #####

		self.modality_types = {}
		self.modality_types[self.modality_names[0]]: type[DTF.IFrames] = args.model.image_subnet.encoding
		self.modality_types[self.modality_names[1]]: type[DTJ.IJoints] = args.model.ppc_subnet.encoding

		##### ////// #####

	def init_variance_layers(self, split_head):
		self.discover_variance_layers()
		if split_head:
			self._init_variance_wb_()

	def encode(self, observation, obs_lens):
		"""
		Encode each modality individually
		
		return shape [M, B, T, D]
		M: num of modalities
		B: batch size
		T: time length
		D: embedding size
		"""

		hidden_modalities = []
		
		for mod, obs in observation.items():
			hidden_modalities.append(self.encoders[mod](obs, obs_lens))
		
		return torch.stack(hidden_modalities, dim=0)

	def decode(self, hidden_target_repr, tgt_lens):
		"""Decode from a multimodal encoding to the unimodal signals"""
		output_modalities = {}
		for mod, model in self.decoders.items():
			output_modalities[mod] = model(hidden_target_repr, tgt_lens).as_subclass(self.modality_types[mod])
		
		return output_modalities

	def _init_variance_wb_(self):
		"""Initialize parameters of variance layers"""
		op_weight   = lambda t :  t.data.normal_(mean=0.0, std=0.1)
		op_bias     = lambda t :  t.data.zero_().add_(1.0)
		self._apply_to_variance_layers_(op_weight, op_bias)
	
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

			elif module not in self.backbone_layers.values() and \
				 module not in self.npf_layers.values():		 	
				b_[name] = module

		self.base_layers 		= OrderedDict(sorted(b_.items()))
		self.mean_layers 		= OrderedDict(sorted(m_.items()))
		self.variance_layers 	= OrderedDict(sorted(v_.items()))