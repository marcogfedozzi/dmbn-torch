__all__ = [
	"DMBNOriginalFrameFabricator", 
	"DMBNOriginalJointFabricator", 
	"DMBNOriginalHiddenFabricator",
	"MultimodalWeightSamplerFabricator",
	]

def __dir__():
	return __all__

import torch
from torch import Tensor
import torch.nn as nn

from dmbn.modules.net_components import (
	SetRepresenter,
	SingleModalityFabricator,
	FrameDecoder, FrameEncoder,
	JointDecoder, JointEncoder,
	TimeConcat, TimeAdd, TimeSub,
	IdentityTimeEncoder, ProjectorTimeEncoder, PositionalTimeEncoder, FFNTimeEncoder,
	MultimodalHiddenRepresenter,
	MultimodalConstantWeighter, MultimodalDirichletRandomWeighter,StepperMultimodalDirichletRandomWeighter
)
from dmbn.modules.contextualizers import EmptyContextualizer, TimeContextualizer, TimeContextualizer_Reproject
from dmbn.modules.pretrained_utils import PretrainedModelDispatcher
	
from dmbn.modules.utils import (
	reshape_padded_td, expand_time_indexes,
	TimeDistributed, BatchNormSequenceGenerator,
	GroupNormSequenceGenerator, DropoutSequenceGenerator
)

from dmbn.modules.npf_modules import CNP, AttnCNP
import dmbn.typing.joints as DTJ

from typing import Dict

from torch.distributions import Independent, Normal

from functools import partial
from collections import OrderedDict

import lpips

class DMBNOriginalFrameFabricator(SingleModalityFabricator):
	def __init__(self, 
	      		frame_size=(3,128,128), 
	      		output_frame_size=(6,128,128),
				embedding_size=128, merged_size=1024, size="large", 
	      		split_head=False, 
				image_subnet={}, 
				embedding_kwargs={}, 
				backbone_layers_dict={},
				**kwargs
	):
		
		name 	= image_subnet['name']
		weights = image_subnet['weights']

		super().__init__(name, frame_size, output_frame_size, embedding_size, merged_size)

		model = None 
		if size =="small":
			enc_conv_channels = (self.input_size[0], 32, 64)
			enc_pool_kernel_size = (8,8)
			enc_conv_kernel_size = (3,3)
			dec_usample_conv_channels   = (64, 32)
			dec_conv_channels           = (16, 8)
			dec_conv_kernel_size = (3,3)
			dec_upsample_scale = 8
		
		elif size == "large":
			enc_conv_channels = (self.input_size[0], 32, 64, 64, 128, 128, 256)
			enc_pool_kernel_size = (2,2)
			enc_conv_kernel_size = (3,3)
			dec_usample_conv_channels   = (256, 128, 128, 64, 64, 32)
			dec_conv_channels           = (16, 8)
			dec_conv_kernel_size = (3,3)
			dec_upsample_scale = 2
		else:
			raise ValueError(f"Expected size to be either `small` or `large`, got {name} instead")

		if weights is None or frame_size[0] > 3: # no pretrained backbone if asked OR time-as-channel
			proj_size = enc_conv_channels[-1]
			pre_flattener = partial(nn.Conv2d, proj_size, proj_size, 2) # a sort of "learned average pooling", it's a 2x2 kernel on a 2x2 "image"
			
			model = FrameEncoder(
				f"{name}-encoder",
				self.input_size, self.embedding_size,
				enc_conv_channels, enc_conv_kernel_size, enc_pool_kernel_size,
				conv_layer_params={"bias":False},
				pre_linear=(DropoutSequenceGenerator(2, enc_conv_channels[:-1]),),
				pre_activation=(GroupNormSequenceGenerator(enc_conv_channels[1:]),),
				proj_size=proj_size,
				pre_flattener=pre_flattener,
				embedder_params=embedding_kwargs
			)
			
		else:

			model, bbld = PretrainedModelDispatcher(name, weights, **image_subnet['kwargs'])(image_subnet['unfreeze_from'], embedding_size, embedding_kwargs)
			backbone_layers_dict.update(bbld) # inplace update
			
		
		self.encoder = SetRepresenter(model, batch_first=True)


		#upsampler = partial(nn.Upsample, scale_factor=dec_upsample_scale, mode=dec_upsample_mode)
		up_linear = partial(nn.ConvTranspose2d, kernel_size=dec_upsample_scale+1, stride=dec_upsample_scale,  padding=1, output_padding=1, bias=False)
	
		unflattened_merged_shape = (self.merged_size//4, 2, 2) # split the merged repr to a 2D repr with size 2x2 and N channels

		# Unflatten by using a transposed convolution instead of a simple unflatten, 
		# to decouple the semantic hidden representation (depth-only) with the
		# positional information
		unflattener = (
			partial(
				nn.Unflatten, 
					1, (self.merged_size,1,1)
			),
			partial(
				nn.ConvTranspose2d, 
					self.merged_size, self.merged_size//4, 
					kernel_size=3, stride=2, 
					padding=1, output_padding=1
			)
		)
		if not split_head:
			final_heads = None
		else:
			final_heads = OrderedDict(
				{   
					"mean":
					(
						partial(nn.Conv2d,
								in_channels=dec_conv_channels[-1],
								out_channels=self.output_size[0]//2, # channel first
								kernel_size=dec_conv_kernel_size,
								padding="same", bias=True),
						nn.Sigmoid
					),
					"psvar": # "pseudo"-variance, as it could be its log depending on the choice of the loss func
					( 
						partial(nn.Conv2d,
								in_channels=dec_conv_channels[-1],
								out_channels=self.output_size[0]//2, # channel first
								kernel_size=dec_conv_kernel_size,
								padding="same", bias=True),
						nn.Tanh,
						partial(nn.Conv2d,
								in_channels=self.output_size[0]//2,
								out_channels=self.output_size[0]//2, # channel first
								kernel_size=dec_conv_kernel_size,
								padding="same", bias=True)
					)
				}
			)

		self.decoder = TimeDistributed(
			FrameDecoder(
				f"{name}-decoder",
				unflattened_merged_shape, self.output_size,
				dec_usample_conv_channels, dec_conv_kernel_size,
				dec_conv_channels,
				unflattener=unflattener,
				upsample_pre_activation=(GroupNormSequenceGenerator(dec_usample_conv_channels),),
				upsample_linear=up_linear,
				#upsample_post_activation=(upsampler,),
				conv_layer_params={"bias":False},
				pre_activation=(GroupNormSequenceGenerator(dec_conv_channels),),
				final_heads=final_heads
			),
			batch_first=True
		)

class DMBNOriginalJointFabricator(SingleModalityFabricator):
	def __init__(self, 
		joint_size=(7,), 
		output_joint_size=(14,), 
		embedding_size=128, merged_size=1024, size="large", 
		split_head=False,
		ppc_subnet={},
		embedding_kwargs={},
		**kwargs):

		name = ppc_subnet['name']

		super().__init__(name, joint_size, output_joint_size, embedding_size, merged_size)

		if size == "small":
			enc_fcn_features = (self.input_size[0], 32, 64)
			dec_fcn_features = (64, 32)
		elif size == "large":
			enc_fcn_features = (self.input_size[0], 32, 64, 64, 128, 128, 256)
			dec_fcn_features = (512, 216, 128, 32)
		else:
			raise ValueError(f"Expected size to be either `small` or `large`, got {size} instead")
		
		if ppc_subnet['type'] == "fcn":
			model =JointEncoder(
				f"{name}-encoder",
				self.input_size, self.embedding_size,
				enc_fcn_features, 
				linear_layer_params={"bias":False},
				pre_linear=(DropoutSequenceGenerator(0, enc_fcn_features[:-1]),),
				pre_activation=(BatchNormSequenceGenerator(1, enc_fcn_features[1:]),),
				embedder_params=embedding_kwargs
			)
		elif ppc_subnet['type'] == "transformer":
			projector = nn.Linear(self.input_size[0], 128)
			layer = nn.TransformerEncoderLayer(
				batch_first=True, 
				d_model=128,
				**ppc_subnet['layer_params']
				)
			model = nn.Sequential(
				projector,
				nn.TransformerEncoder(layer, num_layers=ppc_subnet['num_layers'])
			)
		
		self.joint_type: type[DTJ.IJoints] = ppc_subnet['encoding'] # Interface

		self.encoder = SetRepresenter(model, batch_first=True)

		if not split_head:
			final_heads = None
		else:
			mean_shape 	= int(self.joint_type.mean_len(self.output_size)[0])
			var_shape 	= int(self.joint_type.var_len(self.output_size)[0])

			final_heads = OrderedDict(
				{
					"mean":
					(   # Mean
						partial(nn.Linear, dec_fcn_features[-1], mean_shape, bias=True),
						nn.Tanh,
						partial(nn.Linear, mean_shape, mean_shape, bias=True) if issubclass(self.joint_type, DTJ.IAngleJoints) else nn.Identity,
						# NOTE: could use a Tanh and rescale it between [-pi, +pi] for joint angles,
						# [0,1] for eef position
					),
					"psvar":
					(   # Variance
						partial(nn.Linear, dec_fcn_features[-1], var_shape, bias=True),
						nn.Tanh,
						partial(nn.Linear, var_shape, var_shape, bias=True),
					)
				}
			)

		self.decoder = TimeDistributed(
			JointDecoder(
				f"{name}-decoder",
				self.merged_size, self.output_size,
				dec_fcn_features,
				linear_layer_params={"bias":False}, pre_activation=(BatchNormSequenceGenerator(1, dec_fcn_features),),
				final_heads=final_heads
			),
			batch_first=True
		)

class DMBNOriginalHiddenFabricator():
	def __init__(self, name, hidden_size, output_size, npf_kwargs, time_kwargs):
		self.name =  name
		self.hidden_size = hidden_size
		self.output_size = output_size

		time_encoding = time_kwargs.time_encoding
		time_support = time_kwargs.time_support
		tjt_cls = TimeSub if time_kwargs.invert_join else TimeAdd

		if time_support == "discrete":
			time_enc = PositionalTimeEncoder(hidden_size, **time_kwargs)
		elif time_support == "ffn":
			time_enc = FFNTimeEncoder(hidden_size, **time_kwargs)
		else:
			time_enc = ProjectorTimeEncoder(hidden_size, **time_kwargs)

		if time_encoding == "channel" or time_encoding == "none":
			contextualizer = EmptyContextualizer()
		elif time_encoding == "context":
			contextualizer = TimeContextualizer(time_enc, hidden_size)
		elif time_encoding == "context-reproject":
			contextualizer = TimeContextualizer_Reproject(time_enc, hidden_size)
		else:
			raise AttributeError(f"Unknown time encryption type {time_kwargs['time_encoding']}")

		np_type = npf_kwargs.name
		if np_type == 'CNP':
			if time_encoding == "channel":
				time_joiner = TimeConcat(batch_first=True) # TimeAdd(batch_first=True)
				time_enc 	= IdentityTimeEncoder() # ProjectorTimeEncoder(hidden_size)
			else:
				time_joiner = tjt_cls(batch_first=True)
				time_enc = time_enc

			npf = CNP(
				hidden_size, output_size, 
				time_joiner=time_joiner,
				time_encoder=time_enc,
				batch_first=True,
				**npf_kwargs
			)

			self.projector_size = hidden_size+time_joiner.get_output_size(time_enc.get_output_size())

		elif np_type == "AttnCNP":
			npf = AttnCNP(
				hidden_size, output_size,
				time_encoder=time_enc,
				batch_first=True,
				**npf_kwargs
			)

			self.projector_size = hidden_size

		else:
			raise AttributeError(f"Unknown NPF type {np_type}")
		
		
		self.module = MultimodalHiddenRepresenter(npf, contextualizer)
		
	
	def __call__(self):
		return self.module, self.projector_size
		

###################################################################################ÀÀ	

	


class MultimodalWeightSamplerFabricator():
	def __init__(self, mmws_kwargs: dict, modality_names) -> None:
		num_mods = len(modality_names)
		if mmws_kwargs is None or mmws_kwargs == {}:
			mmws_kwargs = {"type": "constant", "alpha": torch.ones(num_mods)}
		elif isinstance(mmws_kwargs["alpha"], float):
			mmws_kwargs["alpha"] = torch.ones(num_mods)*mmws_kwargs["alpha"] 

		mmws_type = mmws_kwargs["type"]
		self.mmws = None

		if mmws_type == "constant":
			self.mmws = MultimodalConstantWeighter(**mmws_kwargs)
		elif mmws_type == "random":
			self.mmws = MultimodalDirichletRandomWeighter(**mmws_kwargs)
		elif mmws_type == "random-incremental":
			self.mmws = StepperMultimodalDirichletRandomWeighter(**mmws_kwargs)
		else:
			raise ValueError(f"Unknown multimodal weight sampler type {mmws_type}")
	
	def __call__(self):
		return self.mmws