__all__ = [
	"DMBNOriginalFrameFabricator", 
	"DMBNOriginalJointFabricator", 
	"DMBNOriginalHiddenFabricator",
	"MultimodalWeightSamplerFabricator",
	"DMBNLoss"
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


		self.encoder = SetRepresenter(model, batch_first=True)

		if not split_head:
			final_heads = None
		else:
			final_heads = OrderedDict(
				{
					"mean":
					(   # Mean
						partial(nn.Linear, dec_fcn_features[-1], self.output_size//2, bias=True),
						nn.Tanh,
						partial(nn.Linear, self.output_size//2, self.output_size//2, bias=True),
						# NOTE: could use a Tanh and rescale it between [-pi, +pi] for joint angles,
						# [0,1] for eef position
					),
					"psvar":
					(   # Variance
						partial(nn.Linear, dec_fcn_features[-1], self.output_size//2, bias=True),
						nn.Tanh,
						partial(nn.Linear, self.output_size//2, self.output_size//2, bias=True),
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

	
class MVND(nn.Module):
	"""
	See https://github.com/pytorch/pytorch/issues/73582
	"""

	def __init__(self, dim_to_keep=2):
		"""
		dim_to_keep = 1: consider only batch and time as independent (teoretically correct, numerically less stable)
		"""
		super().__init__()

		self.d2k = dim_to_keep
		
	def forward(self, mean, target, var):
		c_ = torch.as_tensor(mean.shape[self.d2k:]).prod() # normalizing factor taking into account the dimension of the generated value
		return -Independent(Normal(mean, var.sqrt()), mean.dim()-self.d2k).log_prob(target).div(c_)
	
		# mean.dim()-1 is used to consider the generated elements independent 
		# on the first dimension (combination of batch and time)
	
class BetaGaussianNLLLoss(nn.GaussianNLLLoss):
	def __init__(self, *, full: bool = False, eps: float = 0.000001, reduction: str = 'mean', beta=0.5) -> None:
		"""
		En extension of the NLLLoss, using the exponentiated variance as a sort of variable Learning Rate,
		encouraging to lower the overestimation of the variance [1] 

		beta = 0 -> NLLLoss
		beta = 1 -> MSE
		beta in (0,1) -> intermediate
		---
		[1] Seitzer, Maximilian, et al. "On the pitfalls of heteroscedastic uncertainty 
				estimation with probabilistic neural networks." arXiv preprint arXiv:2203.09168 (2022).
		"""

		super().__init__(full=full, eps=eps, reduction=reduction)
		assert beta is not None, "If GaussianNLLLoss is chosen, beta must be specified"
		self.beta = beta
	
	def forward(self, input: torch.Tensor, target: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
		c_ = var.detach().pow(self.beta)
		return c_ * super().forward(input, target, var)
	
class WrapMSELoss(nn.MSELoss):
	def forward(self, input: Tensor, target: Tensor, _) -> Tensor:
		return super().forward(input, target)
	
class WrapL1Loss(nn.L1Loss):
	def forward(self, input: Tensor, target: Tensor, _) -> Tensor:
		return super().forward(input, target)
	
class WrapLPIPSLoss(nn.Module):
	def __init__(self, beta, func=nn.functional.mse_loss):
		"""
		beta: relative weight between Perceptual and MSE loss
		"""

		super().__init__()

		self.lossnet = lpips.LPIPS(net='alex')
		self.beta = beta
		self.func = func

	def forward(self, input, target, _):
		return 	self.beta*self.lossnet.forward(input, target, False, True) + \
				(1-self.beta)*self.func(input, target)

class DMBNLoss(nn.Module):
	def __init__(self, weights = {}, criterion_type="mvnd", variance_type="log", warmup=0,
		  			over_channel_op="mean", over_batch_time_op="mean", beta=None,
					modalities=('frame, joint'),
					latent_error_weight=0.0, encoders=nn.Identity(), projector=nn.Identity()):
		"""
		GaussianNLLLoss with weights for each modality and custom reduction
		"""
		super().__init__()

		self.criterion_type 		= criterion_type
		self.over_batch_time_op_	= over_batch_time_op
		self.over_channel_op_		= over_channel_op
		self.weights              	= weights
		self.warmup               	= warmup
		self.beta 					= beta
		self.counter             	= 0
		self.get_t 					= None
		self.modalities				= modalities

				
		self.over_channel_op_       = torch.mean 	if over_channel_op=="mean" 		else None
		self.over_batch_time_op_    = torch.mean 	if over_batch_time_op=="mean" 	else None

		self.criterion 				= self._init_criterion_(self.criterion_type, self.beta)
		self.variance_processer 	= self._init_variance_processor_(variance_type, criterion_type)

		# if compute_latent_error then encode the targets using the encoder
		# and compute the loss on the latent space between their encoding and that
		# of the generated output
		self.latent_error_weight 	= latent_error_weight
		self.encoders 				= encoders
		self.projector 				= projector

		self.c_hidden_loss = self.compute_hidden_loss if self.latent_error_weight > 0 else lambda _, __, ___, ____: 0
		

	def forward(self, output: Dict[str, torch.Tensor], target: Dict[str, torch.Tensor], target_lens, hidden=None) -> torch.Tensor:
		"""
		This function can work on sequences of targets/ outputs in case
		of multiple reconstructions
		"""

		loss = torch.zeros((1,), device=next(iter(output.values())).device)
		tot_w = 0

		gain_ = 1.0 if self.hot else 2.0

		idx 	= expand_time_indexes(target_lens, next(iter(target.values())).shape[1], target_lens.device)

		for mod in output.keys():
			out = output[mod]
			tgt = target[mod]
			w   = self.weights.get(mod, 1.0)
			tot_w += w

			# if target has the temporal dimension whilst
			# output does not add back in the time dimension
			# print(out.shape, tgt.shape)

			if out.dim() < tgt.dim():
				out = out.unsqueeze(1)
			
			# TimeDistribution of the generated and target tensors, removing time-padding
			td_tgt 	= reshape_padded_td(tgt, idx)
			td_out 	= reshape_padded_td(out, idx)
			# WARN: the reshaped tensors lost the first dimension
			# [bt, c, (w, h)]

			mean_, pseudo_var_, tgt_ = self.get_t(td_out, td_tgt)

			l_ = self.criterion[mod](mean_, tgt_, self.variance_processer(pseudo_var_))

			# Reduce
			l_ = self._reduce_loss_(l_)

			loss += l_.mul(w)
		
		generated_loss = loss.mul(gain_).div(tot_w)

		hidden_loss = self.c_hidden_loss(hidden, target, target_lens, idx)

		total_loss = hidden_loss*self.latent_error_weight + generated_loss*(1-self.latent_error_weight)

		return total_loss
	
	def compute_hidden_loss(self, h, target, target_lens, idx):
		"""
		Compute the loss on the latent space between the hidden state
		and the target
		"""
		# compute the hidden state of the target

		encoded_tgt = 0

		for mod, tgt in target.items():
			encoded_tgt += self.encoders[mod](tgt, target_lens)/2.0
		
		hidden_target = self.projector(encoded_tgt) # multimodal

		print(f"###\n{hidden_target.shape=}\n###")

		h_tgt_gen 	= reshape_padded_td(h, idx)				# encoded generated targets
		h_tgt_gt 	= reshape_padded_td(hidden_target, idx) # encoded groung truth targets

		loss = self.criterion['hidden'](h_tgt_gen, h_tgt_gt)

		return loss

	def step(self):
		"""Excplicit call to step allows either sample- or batch-referred warmup"""
		self.counter += 1
	
	def set_extra_state(self, state_dict):
		"""
		Given the possible warmup, this element is stateful and needs
		therefore to be saved and restored.
		"""

		for k, v in state_dict.items():
			self.__setattr__(k, v)

		self._init_criterion_(self.criterion_type, self.beta)
	
	def _get_mvt_(self, output, target):
		"""
		If variance is generated by the net then split the output
		tensor in mean and variance components
		"""

		ch_size = output.shape[1]//2

		# size [bt,c//2,(w,h)]
		mean_       = output[:,:ch_size]

		# detaching makes it so that the backprop will not
		# update the weights depending on the variance
		# NOTE: is this different from freezing the weights?
		if not self.hot:
			pseudo_var_    = output[:,ch_size:].detach()
		else:            
			pseudo_var_    = output[:,ch_size:]
			pseudo_var_.requires_grad_(True)
					
		# size [bt,c-1,(w,h)], remove time channel
		tgt_        = target[:,:ch_size]

		return mean_, pseudo_var_, tgt_
	
	def _get_ot_(self, output, target):
		"""
		If no variance is generated simply return the tensors.
		"""

		ch_size = output.shape[1]
		# size [bt,c,(w,h)]
		return output, None, target[:,:ch_size]
		
	
	@property
	def hot(self):
		return self.counter >= self.warmup

	def get_extra_state(self):
		return {
			"criterion_type": 		self.criterion_type,
			"over_batch_time_op": self.over_batch_time_op_,
			"over_channel_op": 		self.over_channel_op_,
			"weights": 						self.weights, 
			"warmup": 						self.warmup,
			"beta": 							self.beta 
		}
	
	def _init_criterion_(self, criterion_type, beta=None):
		self.get_t = self._get_mvt_

		h_ = nn.MSELoss()

		if criterion_type=="mvnd":				c_ = d_ = MVND(1) 
			
		elif criterion_type=="gnllloss": 		c_ = d_ = nn.GaussianNLLLoss(reduction="none")
		elif criterion_type=="gnllloss-beta": 	c_ = d_ = BetaGaussianNLLLoss(reduction="none", beta=beta)
		elif criterion_type=="mse": 					
			c_ = d_ = WrapMSELoss(reduction="none")
			self.get_t = self._get_ot_
			# WARN: assumes that MSE will be selected only if the variance is not computed
		elif criterion_type=="l1": 					
			c_ = d_ = WrapL1Loss(reduction="none")
			h_ = nn.L1Loss()
			self.get_t = self._get_ot_
			# WARN: assumes that MSE will be selected only if the variance is not computed
		elif criterion_type=="perceptualloss": 					
			c_ = WrapLPIPSLoss(beta=self.beta)
			d_ = WrapMSELoss(reduction="none")
			self.get_t = self._get_ot_
		elif criterion_type=="perceptualloss-l1": 					
			c_ = WrapLPIPSLoss(beta=self.beta, func=torch.nn.functional.l1_loss)
			d_ = WrapL1Loss(reduction="none")
			h_ = nn.L1Loss()

			self.get_t = self._get_ot_

		else: raise ValueError(f'Unrecognized criterion_type {criterion_type}')

		return nn.ModuleDict({self.modalities[0]: c_, self.modalities[1]: d_, 'hidden': h_})
	
	def _init_variance_processor_(self, variance_type, criterion_type):
		
		if 'gnllloss' in criterion_type:
			if 		variance_type=="log": 		return torch.exp 	
			elif 	variance_type=="softplus": 	return torch.nn.functional.softplus

		return lambda x: x

	
	def _reduce_loss_(self, loss: torch.Tensor) -> torch.Tensor:
		"""
		Sum across channels and support, average across batch and time.
		"""
		return self.over_batch_time_op_(
			self.over_channel_op_(
				loss, dim=list(range(1,loss.dim()))
				)
			)   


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