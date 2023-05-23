__all__ = ["TransformGetter"]

import torch
import torch.nn as nn
from torch.nn import Module as M
from torchvision import transforms as T
from torch.nn.utils.rnn import pad_sequence
from typing import TypedDict, List, Tuple
from math import ceil, floor
from dmbn.dataset.transforms import *
from dmbn.dataset.types import *

		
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

TimeContraction = T.RandomChoice(
	[
		ConstantContinuousTimeDeltaGenerator(),
		SinusoidTimeDeltaGenerator()
	],
	p=[0.5, 0.5]
)

class TransformGetter():
	def __init__(self, dataset_params: DatasetParamsDict, training_params: TrainingParamsDict):
		self.dataset_params 	= dataset_params
		self.training_params 	= training_params
		
	def __call__(self):
		"""
		Return standardized transformation collections from a list
		"""

		image_type 				= self.training_params["image_transform"]
		ppc_type 				= self.training_params["ppc_transform"]
		input_transform_type 	= self.training_params["input_transform"]
		obs_tgt_split_type 		= self.training_params["obs_tgt_splitter"]
		time_inserter_type 		= self.training_params["time_inserter"]
		time_aug_type			= self.training_params["time_augmentation"]

		frame_t 			= None
		sequence_t 			= None
		ppc_t 				= None
		input_t 			= None
		time_aug_t			= None
		obs_tgt_splitter_t 	= None

		if image_type == ImageTEnum.Default:
			frame_t = FrameTransform_Default
			sequence_t = SequenceTransform_Default
		elif image_type == ImageTEnum.Normed:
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
		elif image_type	== ImageTEnum.AugMix:			
			frame_t = FrameTransform_AugMix
			sequence_t = SequenceTransform_AugMix
		elif image_type	== ImageTEnum.Random:			
			frame_t = FrameTransform_Random
			sequence_t = SequenceTransform_Random
		else:
			raise ValueError(f"Unknown image transform type {image_type}")
		
		if ppc_type == PPCTEnum.Default:
			ppc_t = ProprioceptionTransform_Default
		elif ppc_type == PPCTEnum.Normed:
			ppc_t = MultiTransform(
				all=T.ConvertImageDtype(torch.float32),
				observation=Normalize1D(self.dataset_params["ppc_mean"], self.dataset_params["ppc_std"]),
				target=nn.Identity()
			)
		elif ppc_type == PPCTEnum.Noise:
			ppc_t = MultiTransform(
				all=T.ConvertImageDtype(torch.float32),
				observation=GaussNoise1D(torch.zeros(self.dataset_params["ppc_size"][0]), torch.as_tensor(self.dataset_params["ppc_std"]).mul(0.05)),
				target=nn.Identity()
			)
		else:
			raise ValueError(f"Unknown proprioception transform type {ppc_type}")

		if input_transform_type == InputTEnum.Default:
			input_t = MultiTransform(
				all=nn.Identity(),
				observation=nn.Identity(),
				target=nn.Identity()
			)
		elif input_transform_type == InputTEnum.Stop:
			input_t = StopMotionTranform
	
		if obs_tgt_split_type == ObsTgtSplitterEnum.NoSplit:
			obs_tgt_splitter_t = NoSplitObsTgtSampler()
		elif obs_tgt_split_type == ObsTgtSplitterEnum.Random:
			obs_tgt_splitter_t = UncorrelatedObsTgtSampler(
				target_include_obs 	= 	self.training_params["target_include_observation"],
				obs_min_samples 	=	self.training_params["obs_sample_lim"][0], 
				obs_max_samples 	=	self.training_params["obs_sample_lim"][1],
				tgt_min_samples 	=	self.training_params["tgt_sample_lim"][0], 
				tgt_max_samples 	=	self.training_params["tgt_sample_lim"][1]
			)
		if time_inserter_type == TimeInserterEnum.AsChannel:
			time_inserter_t = TimeAsChannelTransform()
		elif time_inserter_type == TimeInserterEnum.Split:
			time_inserter_t = TimeImageSplitTransform()
		elif time_inserter_type == TimeInserterEnum.Discrete:
			time_inserter_t = DiscreteTimeImageSplitTransform()
		
		if time_aug_type == TimeAugTEnum.Default:
			time_aug_t = ConstantContinuousTimeDeltaGenerator()
		elif time_aug_type == TimeAugTEnum.RandomContraction:
			time_aug_t = TimeContraction
		elif time_aug_type == TimeAugTEnum.Discrete:
			time_aug_t = ConstantDiscreteTimeDeltaGenerator()


		return frame_t, sequence_t, ppc_t, input_t, obs_tgt_splitter_t, time_aug_t, time_inserter_t