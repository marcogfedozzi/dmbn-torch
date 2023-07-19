__all__ = ["TransformGetter"]

import torch
import torch.nn as nn
from torchvision import transforms as T
from dmbn.dataset.transforms import *
from dmbn.dataset.samplers import *
from dmbn.dataset.types import *
from typing import Dict

		
# Image Transformations

## AugMix

FrameTransform_AugMix = MultiTransform(
		all=T.Compose([
						T.ToTensor(),
						T.ConvertImageDtype(torch.float32),
					]),
		observation=nn.Identity(),
		target=nn.Identity()               
)
SequenceTransform_AugMix = MultiTransform(
		all=nn.Identity(),
		observation=T.Compose([
							T.ConvertImageDtype(torch.uint8),
							T.AugMix(severity=3),
							T.ConvertImageDtype(torch.float32),
							T.ColorJitter(0.2, 0.2, 0.2, 0.5),
						]),
		target=nn.Identity()
)

## Random

FrameTransform_Random = MultiTransform(
		all=T.Compose([
						T.ToTensor(),
						T.ConvertImageDtype(torch.float32),
					]),
		observation=T.ColorJitter(0.1, 0.1, 0.1, 0.0),
		target=nn.Identity()               
)
SequenceTransform_Random = MultiTransform(
		all=nn.Identity(),
		observation=T.RandomChoice(
							[
								T.GaussianBlur(3),
								T.RandomPerspective(p=1.0),
								T.Compose([
										T.ConvertImageDtype(torch.uint8),
										T.AugMix(severity=3),
										T.ConvertImageDtype(torch.float32),
								]),
								T.RandomAffine(degrees=20,translate=(0.1,0.1),scale=(0.8,1.2)),
								T.ColorJitter(0.2, 0.2, 0.2, 0.5),
								T.GaussianBlur(5),
								T.Grayscale(3),
							], p=[0.2,0.2,0.15,0.15,0.1,0.1,0.1]),
		target=nn.Identity()
)
        
## Sharpen

FrameTransform_Blur = MultiTransform(
		all=T.Compose([
						T.ToTensor(),
						T.ConvertImageDtype(torch.float32),
					]),
		observation=T.RandomChoice(
							[
								nn.Identity(),
								T.GaussianBlur(3),
								T.GaussianBlur(5),
								T.GaussianBlur(7),
								T.GaussianBlur(9),
							], p=[0.5, 0.2, 0.15, 0.1, 0.05]),
		target=nn.Identity()               
)
SequenceTransform_Blur = MultiTransform(
		all=nn.Identity(),
		observation=T.RandomChoice(
							[
								nn.Identity(),
								T.GaussianBlur(3),
								T.GaussianBlur(5),
							], p=[0.7, 0.2, 0.1]),
		target=nn.Identity()
)

## Default

FrameTransform_Default = MultiTransform(
		all=T.Compose([
						T.ToTensor(),
						T.ConvertImageDtype(torch.float32),
					]),
		observation=nn.Identity(),
		target=nn.Identity()               
)
SequenceTransform_Default = MultiTransform(
		all=nn.Identity(),
		observation=nn.Identity(),
		target=nn.Identity()
)

# Proprioception Transforms

ProprioceptionTransform_Default = MultiTransform(
		all=T.ConvertImageDtype(torch.float32),
		observation=nn.Identity(),
		target=nn.Identity()
)

# Stop Time randomly

StopMotionTranform = MultiTransform(
				all=T.RandomApply(torch.nn.ModuleList([StopMotion(50)]), p=0.2),
				observation=nn.Identity(),
				target=nn.Identity()
			)

# Disable one of the modalities in the input
RandomUnimodalTransform = MultiTransform(
				observation=T.RandomApply(torch.nn.ModuleList([RemoveRandomModality((0.5,0.5))]), p=0.2),
				all=nn.Identity(),
				target=nn.Identity()
			)

TimeContraction = T.RandomChoice(
	[
		ConstantContinuousTimeDeltaGenerator(),
		SinusoidTimeDeltaGenerator()
	],
	p=[0.5, 0.5]
)

class TransformGetter():
	def __init__(self, dataset_params: Dict, augmentation: Dict):
		self.dataset_params 	= dataset_params
		self.augmentation 	= augmentation
		
	def __call__(self, stage: str = 'fit'):
		"""
		Return standardized transformation collections from a list
		"""

		image_type 				= self.augmentation["image_transform"]
		ppc_type 				= self.augmentation["ppc_transform"]
		input_transform_type 	= self.augmentation["input_transform"]
		obs_tgt_split_kwargs 	= self.augmentation["obs_tgt_splitter_kwargs"]
		time_inserter_type 		= self.augmentation["time_inserter"]
		time_aug_type			= self.augmentation["time_augmentation"]
		time_repr_type			= self.augmentation["time_representation"]

		frame_t 			= None
		sequence_t 			= None
		ppc_t 				= None
		input_t 			= None
		time_aug_t			= None
		obs_tgt_splitter_t 	= None

		if image_type == "default":
			frame_t = FrameTransform_Default
			sequence_t = SequenceTransform_Default
		elif image_type == "normed":
			frame_t = MultiTransform(
				all=T.Compose([
							T.ToTensor(),
							T.ConvertImageDtype(torch.float32)
						]),
				observation=T.Normalize(self.dataset_params["frame_mean"], self.dataset_params["frame_std"]),
				target=nn.Identity()
			)
			sequence_t = MultiTransform(
				all=nn.Identity(),
				observation=nn.Identity(),
				target=nn.Identity()
			)
		elif image_type	== "augmix":			
			frame_t = FrameTransform_AugMix
			sequence_t = SequenceTransform_AugMix
		elif image_type	== "random":			
			frame_t = FrameTransform_Random
			sequence_t = SequenceTransform_Random
		elif image_type	== "blur":			
			frame_t = FrameTransform_Blur
			sequence_t = SequenceTransform_Blur
		else:
			raise ValueError(f"Unknown image transform type {image_type}")
		
		if ppc_type == "default":
			ppc_t = ProprioceptionTransform_Default
		elif ppc_type == "normed":
			ppc_t = MultiTransform(
				all=T.ConvertImageDtype(torch.float32),
				observation=Normalize1D(self.dataset_params["ppc_mean"], self.dataset_params["ppc_std"]),
				target=nn.Identity()
			)
		elif ppc_type == "noise":
			ppc_t = MultiTransform(
				all=T.ConvertImageDtype(torch.float32),
				observation=GaussNoise1D(torch.zeros(self.dataset_params["ppc_size"][0]), torch.as_tensor(self.dataset_params["ppc_std"]).mul(0.05)),
				target=nn.Identity()
			)
		else:
			raise ValueError(f"Unknown proprioception transform type {ppc_type}")

		if input_transform_type == "default" or stage == "test":
			input_t = MultiTransform(
				all=nn.Identity(),
				observation=nn.Identity(),
				target=nn.Identity()
			)
		elif input_transform_type == "stop":
			input_t = StopMotionTranform
		elif "unimodal" in input_transform_type:
			o_ = input_transform_type.split("_")
			if len(o_) < 4:
				w1, w2, p = 1.0, 1.0, 0.2
			else:
				_, w1, w2, p = o_

			input_t = MultiTransform(
				observation=T.RandomApply(torch.nn.ModuleList([RemoveRandomModality((float(w1),float(w2)))]), p=float(p)),
				all=nn.Identity(),
				target=nn.Identity()
			)
		else:
			raise ValueError(f"Unknown input transform type {input_transform_type}")
	
		if obs_tgt_split_kwargs['name'] == "no_split":
			obs_tgt_splitter_t = NoSplitObsTgtSampler()
		elif obs_tgt_split_kwargs['name'] == "random" or \
			 (obs_tgt_split_kwargs['name'] == "random-subsequence" and stage == "test"):
			
			obs_tgt_splitter_t = UncorrelatedObsTgtSampler(
				**obs_tgt_split_kwargs
				#target_include_obs 	= 	self.augmentation["target_include_observation"],
				#obs_min_samples 	=	self.augmentation["obs_sample_lim"][0], 
				#obs_max_samples 	=	self.augmentation["obs_sample_lim"][1],
				#tgt_min_samples 	=	self.augmentation["tgt_sample_lim"][0], 
				#tgt_max_samples 	=	self.augmentation["tgt_sample_lim"][1]
			)
		elif obs_tgt_split_kwargs['name'] == "random-subsequence":
			# NOTE: during test we sample from the full subsequence 
			obs_tgt_splitter_t = RandomSequenceSample(
				**obs_tgt_split_kwargs

				#target_include_obs 	= 	self.augmentation["target_include_observation"],
				#obs_min_samples 	=	self.augmentation["obs_sample_lim"][0], 
				#obs_max_samples 	=	self.augmentation["obs_sample_lim"][1],
				#tgt_min_samples 	=	self.augmentation["tgt_sample_lim"][0], 
				#tgt_max_samples 	=	self.augmentation["tgt_sample_lim"][1],
				#sequence_length 	=	self.augmentation["sequence_length"]
			)

		elif obs_tgt_split_kwargs['name'] == "fixed":
			obs_tgt_splitter_t = FixedExtremaSample(
				**obs_tgt_split_kwargs
			)


		if time_inserter_type == "channel":
			time_inserter_t = TimeAsChannelTransform(time_repr_type)
		elif time_inserter_type in ("context","context-reproject", "none"):
			time_inserter_t = TimeImageSplitTransform(time_repr_type)
		else:
			raise ValueError(f"Unknown {time_inserter_type=}")
		
		if time_aug_type == "default":
			time_aug_t = ConstantContinuousTimeDeltaGenerator()
		elif time_aug_type == "random_contraction":
			time_aug_t = TimeContraction
		elif time_aug_type == "discrete":
			time_aug_t = ConstantDiscreteTimeDeltaGenerator()
		else:
			raise ValueError(f"Unknown {time_aug_type=}")

		return {"frame_transform": 				frame_t, 
	  			"sequence_transform": 			sequence_t, 
				"ppc_sequence_transform": 		ppc_t, 
				"input_transform": 				input_t, 
				"observation_target_splitter": 	obs_tgt_splitter_t, 
				"delta_time_generator": 		time_aug_t, 
				"time_inserter": 				time_inserter_t}