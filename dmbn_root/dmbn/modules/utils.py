import torch
import torch.nn as nn
from functools import partial
import abc

from collections import OrderedDict

__all__ = ["TimeDistributed",
		"LayerChainGenerator",
		"LayerMultiHeadGenerator",
		"BatchNormSequenceGenerator",
		"GroupNormSequenceGenerator",
		"DropoutSequenceGenerator",
		"expand_time_indexes",
		"reshape_padded_td"]

DATA_TYPE_ = torch.float32


# SEE: https://discuss.pytorch.org/t/any-pytorch-function-can-work-as-keras-timedistributed/1346/4
# NOTE: working on batch is identical to working on a set of data as weights of the 
# components are shared across batches the same way they would be shared across samples in a set
# Here the NPF implementation will then operate differently downstream, by merging the "samples as batches"
# without propagating them in parallel until the end.

def expand_time_indexes(time_per_batch, pad_time_len, device='cpu'):
		starts = torch.arange(time_per_batch.shape[0])*pad_time_len
		ranges = [torch.arange(s, s + t) for s, t in zip(starts, time_per_batch)]
		return torch.cat(ranges).to(device)
		
def reshape_padded_td(x: torch.Tensor, exp_indices: torch.Tensor):
		print(f"TimeDistributed: {x.shape=} -> {exp_indices.shape=} {torch.max(exp_indices)=}")
		
		return torch.index_select(x.contiguous().view((-1, *list(x.shape[2:]))), 0, exp_indices) # concat in 1D only the "true" input values, avoiding the padding ones
		 
##### TIMEDISTRIBUTED #####

class TimeDistributed(nn.Module):
		def __init__(self, module, batch_first=False):
				super().__init__()
				self.inner = module
				self.batch_first = batch_first

		def forward(self, x: torch.Tensor, time_per_batch, y: torch.Tensor = None):
				"""
				NOTE: if y is not provided, x is assumed to be the padded input to a net:
							if y is provided, x is assumed to be the target time and y the net
							input (e.g. used in joining hidden representations and query times
							in CNP)
				"""

				# Split de-batching and rebatching into foos to be reused for subclassed instance

				if y is not None:
						# reshape into [b,t,c=1]
						# if t is 1d, each means that t there is 1 time frame per batch
						# t: shape [b,t,c] -> the time might be encoded to higher dim (d)

						if x.ndim < 3: x = torch.atleast_2d(x).unsqueeze(2)
						if y.ndim < 3: y = y.unsqueeze(1)
						# y: shape [b,1,c,(w,h)] -> no time dimension, needs to be unsqzs and expndd
						y = y.expand(y.shape[0], x.shape[1], *list(y.shape[2:])) if self.batch_first else y.expand(x.shape[0], y.shape[1], *list(y.shape[2:]))

				if len(x.size()) <= 2:
						return self.inner(x)

				# Squash samples and timesteps into a single axis
				# x_reshape = x.contiguous().view(-1, *list(x.shape[2:]))  # (samples * timesteps, input_size)

				batch_size      = x.size(0) if self.batch_first else x.size(1)
				pad_time_len    = x.size(1) if self.batch_first else x.size(0)

				# NOTE: while MaskedTensors would be the simplest implementation for this problem, their
				# propagation through a Module seems to not be supported yet.

				# exp_indices = torch.as_tensor([j for i, k in enumerate(batch_len) for j in np.arange(k)+pad_time_len*i]).requires_grad_(False).to(device=x.device)
				exp_indices = expand_time_indexes(time_per_batch, pad_time_len, x.device)

				# x_reshape   = torch.index_select(x.contiguous().view((-1, *list(x.shape[2:]))), 0, exp_indices) # concat in 1D only the "true" input values, avoiding the padding ones
				x_reshape   = reshape_padded_td(x, exp_indices)
				
				if y is not None:
						y_reshape   = reshape_padded_td(y, exp_indices)
						out = self.inner(x_reshape, y_reshape)
				else:
						out = self.inner(x_reshape)

				# We now need to re-pad the output

				out_pad = torch.zeros((batch_size*pad_time_len, *list(out.shape[1:])), device=x.device)
				out_pad[exp_indices] = out # grads are passed through the "IndexPut" block

				# We have to reshape Y
				if self.batch_first:
						out_pad = out_pad.contiguous().view(x.size(0), -1, *list(out_pad.shape[1:]))  # (samples, timesteps, output_size)
				else:
						out_pad = out_pad.contiguous().view(-1, x.size(1), *list(out_pad.shape[1:]))  # (timesteps, samples, output_size)

				return out_pad
		
		# def __getattr__(self, *args):
				# return self.inner.__
				
		def get_output_size(self, *args):
				# TODO: this in not robust, should use "__getattr__" but there appears to be some underlying magic
				# that causes recursion
				if hasattr(self.inner, 'get_output_size'):
						return self.inner.get_output_size(*args)
				else:
						return None


##### ///////// #####
##### GENERATOR #####

# TODO: handle dictionaries as well as list, adding default names (numbers)

class LayerChainGenerator(nn.Module, abc.ABC):
		"""
		Class to generate chains of modules in a general way. Can be used for decoder and encoder modules
		alike, with high flexibility. Each call acts on the same chain, therefore the order of
		operations is important!
		"""

		def __init__(self):
				super().__init__()

				self.layer_list = OrderedDict()
		
		def add_chain_link(self, module: type[nn.Module], name="unknown"):
				"""
				Add a single module to the chain in the current last position.

				`module`: the **type** of the module to add (*class*, not *instance*)
				"""
				
				try:
					len(module)
				except TypeError:
					self.layer_list[name] = (module(),)
				else:
					self.layer_list[name] = ((m() for m in module))

		
		def add_chain_segment(self,
								layer: type[nn.Module],
								activation: type[nn.Module],
								channel_list,
								pre_linear=(nn.Identity,), # use `partial(module, params)` to pass module classes with parameters
								pre_activation=(nn.Identity,),
								post_activation=(nn.Identity,),
								name="unknown"):
				"""
				Add a sequence of "cells" to the chain in the current last position.
				Each cell is composed of different phases:
				1. pre_linear
				2. linear
				3. pre_activation
				4. activation
				5. post_activation

				`layer`: the **type** of each single layer to add (e.g. `torch.nn.Conv2d`)
				`activation`: the **type** of each non-linear function (e.g. `torch.nn.Relu`)
				`channel_list`: the list of features/channel dimensions, 
						assuming that two sequential elements will be the input and output sieze of a layer, respectively.
				`pre_linear`: the list of **types** of modules to insert before the linear layer
				`pre_activation`: the list of **types** of modules to insert before the non-linear layer
				`post_activation`: the list of **types** of modules to insert after the non-linear layer
				"""
				
				self.layer_list.update(
					self._construct_layer_list_(
					name, layer, activation, 
					pre_linear, pre_activation, 
					post_activation, channel_list)
				)
		
		def close_chain(self, final_transform, name="end"):
				
				layers = nn.Sequential()

				for n, cell in self.layer_list.items():
					for i, mod in enumerate(cell):
						layers.add_module(f"{n}-{i}", mod)

				for i, mod in enumerate(final_transform):
					layers.add_module(f"{name}-{i}", mod())
				
				# self.layers =  nn.Sequential(
				# 		*[l_ for cell in self.layer_list for l_ in cell],
				# 		*[pe() for pe in final_transform]
				# )
				return layers

		@classmethod
		def _construct_layer_list_(cls, name, layer: nn.Module, activation, pre_linear, pre_activation, post_activation, channel_list):
				return OrderedDict({
					f"{name}-{i}":
					(
						*(pl() for pl in pre_linear),
						layer(
								in_c,
								out_c,
								dtype=DATA_TYPE_
						),
						*(pa() for pa in pre_activation),
						activation(), 
						*(po() for po in post_activation),
					) for i, (in_c, out_c) in enumerate(zip(channel_list[:-1], channel_list[1:]))}) # features or channels
	
###

class LayerMultiHeadGenerator(LayerChainGenerator):

	class Hydra(nn.Module):
		"""
		A simple module with multiple heads, intended as the final
		layer in a net, to be put after a chain of other layers.
		Its output is merely the concatenation of the output of
		all its heads (on the 'channel' dimension).
		"""

		def __init__(self, heads: OrderedDict):
			super().__init__()
			self.heads = nn.ModuleDict()
			for name, h in heads.items():
				self.heads.add_module(name, nn.Sequential(*(m() for m in h)))
			#self.heads = nn.ModuleList([nn.Sequential(*(m() for m in h)) for h in heads])

		def forward(self, x):
			xs = [h(x) for h in self.heads.values()]
			return torch.cat(xs, 1)

	def close_chain(self, final_transform_list, name="end"):
		if isinstance(final_transform_list, OrderedDict):
			return super().close_chain((partial(self.Hydra,final_transform_list),))
		else:
			return super().close_chain(final_transform_list, name=name)

###########

class BatchNormSequenceGenerator():
	def __init__(self, dim, n_features_sequence, batchnorm_kwargs={}):
		if dim == 1:
			self.batch_t = nn.BatchNorm1d
		elif dim == 2:
			self.batch_t = nn.BatchNorm2d
		elif dim == 3:
			self.batch_t = nn.BatchNorm3d
		else:
			raise ValueError(f"BatchNorm has to have dimension between 1 and 3, got {dim}")
		
		self.nfs = iter(n_features_sequence)
		self.batch_t = partial(self.batch_t, **batchnorm_kwargs)
	
	def __call__(self):
		"""
		Generate each time a new batchnorm having the number of input features
		returned by the iterator.
		"""

		return self.batch_t(next(self.nfs))

class GroupNormSequenceGenerator():
	def __init__(self, n_features_sequence, max_num_groups=32, groupnorm_kwargs={}):
		self.nfs = iter(n_features_sequence)
		self.group_t = partial(nn.GroupNorm, **groupnorm_kwargs)
		self.mng = max_num_groups
	
	def __call__(self):
		"""
		Generate each time a new batchnorm having the number of input features
		returned by the iterator.
		"""
		n_channels = next(self.nfs)
		n_groups = self.mng if n_channels >= self.mng else n_channels # resort to InstanceNorm if too few channels
		return self.group_t(n_groups, n_channels)
	
class DropoutSequenceGenerator():
	def __init__(self, dim, n_features_sequence):
		if dim <= 0:
			self.drop_t = partial(nn.Dropout, p=0.5)
		elif dim == 1:
			self.drop_t = partial(nn.Dropout1d, p=0.2)
		elif dim == 2:
			self.drop_t = partial(nn.Dropout2d, p=0.1)
		elif dim == 3:
			self.drop_t = partial(nn.Dropout3d, p=0.1)
		else:
			raise ValueError(f"DropoutNd has to have dimension between lower than 3, got {dim}")
		
		self.nfs = iter(n_features_sequence)

	def __call__(self):
		# TODO: make the dropout probability dependant on depth
		return self.drop_t()
