__all__ = ["TransformGetter"]

import torch
from torchvision import transforms as T
from torch.nn.utils.rnn import pad_sequence
from typing import TypedDict, List, Tuple
from math import ceil, floor
from dmbn.dataset.transforms import *
from enum import Enum, auto
from dmbn.dataset.configs import DatasetParams

class MultiTransform(TypedDict):
	all: 			T
	observation: 	T
	target: 		T
		
# Image Transformations

## AugMix

FrameTransform_AugMix = MultiTransform(
		all=T.Compose([
						T.ToTensor(),
						T.ConvertImageDtype(torch.float32),
					]),
		observation=None,
		target=None               
)
SequenceTransform_AugMix = MultiTransform(
		all=None,
		observation=T.Compose([
							T.ConvertImageDtype(torch.uint8),
							T.AugMix(severity=3),
							T.ConvertImageDtype(torch.float32),
							T.ColorJitter(0.2, 0.2, 0.2, 0.5),
						]),
		target=None
)

## Random

FrameTransform_Random = MultiTransform(
		all=T.Compose([
						T.ToTensor(),
						T.ConvertImageDtype(torch.float32),
					]),
		observation=T.ColorJitter(0.1, 0.1, 0.1, 0.0),
		target=None               
)
SequenceTransform_Random = MultiTransform(
		all=None,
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
		target=None
)

## Default

FrameTransform_Default = MultiTransform(
		all=T.Compose([
						T.ToTensor(),
						T.ConvertImageDtype(torch.float32),
					]),
		observation=None,
		target=None               
)
SequenceTransform_Default = MultiTransform(
		all=None,
		observation=None,
		target=None
)

# Proprioception Transforms

ProprioceptionTransform_Default = MultiTransform(
		all=T.ConvertImageDtype(torch.float32),
		observation=None,
		target=None
)

class TransformGetter():
		
	class ImageTEnum(Enum):
		Default: 	auto()
		Normed:	  auto()
		AugMix: 	auto()
		Random:		auto()
	
	class PPCTEnum(Enum):
		Default: 	auto()
		Normed:		auto()
		Noise: 		auto()

	class TgtObsSplitterEnum(Enum):
		NoSplit: 	auto()
		Random:		auto()

	def __init__(self, dataset_params: DatasetParams):
		self.dataset_params = DatasetParams
		
	def __call__(self, image_type: ImageTEnum, ppc_type: PPCTEnum, tgt_obs_split_type: TgtObsSplitterEnum):
		"""
		Return standardized transformation collections from a list
		"""

		frame_t 			= None
		sequence_t 			= None
		ppc_t 				= None
		tgt_obs_splitter_t 	= None

		if image_type == self.ImageTEnum.Default:
			frame_t = FrameTransform_Default
			sequence_t = SequenceTransform_Default
		elif image_type == self.ImageTEnum.Normed:
			frame_t = MultiTransform(
				all=T.Compose([
							T.ToTensor(),
							T.ConvertImageDtype(torch.float32)
						]),
				observation=T.Normalize(self.dataset_params["frame_mean"], self.dataset_params["frame_std"]),
				target=None
			)
			sequence_t = MultiTransform(
				all=None,
				observation=None,
				target=None
			)
		elif image_type	== self.ImageTEnum.AugMix:			
			frame_t = FrameTransform_AugMix
			sequence_t = SequenceTransform_AugMix
		elif image_type	== self.ImageTEnum.Random:			
			frame_t = FrameTransform_Random
			sequence_t = SequenceTransform_Random
		else:
			raise ValueError(f"Unknown image transform type {image_type}")
		
		if ppc_t == self.PPCTEnum.Default:
			ppc_t = ProprioceptionTransform_Default
		elif ppc_t == self.PPCTEnum.Normed:
			ppc_t = MultiTransform(
				all=T.ConvertImageDtype(torch.float32),
				observation=Normalize1D(self.dataset_params["ppc_mean"], self.dataset_params["ppc_std"]),
				target=None
			)
		elif ppc_t == self.PPCTEnum.Noise:
			ppc_t = MultiTransform(
				all=T.ConvertImageDtype(torch.float32),
				observation=GaussNoise1D(torch.zeros(self.dataset_params["ppc_size"]), torch.as_tensor(self.dataset_params["ppc_std"]).mul(0.05)),
				target=None
			)
		else:
			raise ValueError(f"Unknown proprioception transform type {ppc_type}")
	
		if tgt_obs_split_type == self.TgtObsSplitterEnum.NoSplit:
			tgt_obs_splitter_t = NoSplitObsTgtSampler()
		elif tgt_obs_split_type == self.TgtObsSplitterEnum.Random:
			tgt_obs_splitter_t = UncorrelatedObsTgtSampler(
				target_include_obs=self.dataset_params["target_include_observation"],
				obs_min_samples=self.dataset_params["obs_sample_lim"][0], 
				obs_max_samples=self.dataset_params["obs_sample_lim"][1],
				tgt_min_samples=self.dataset_params["tgt_sample_lim"][0], 
				tgt_max_samples=self.dataset_params["tgt_sample_lim"][1]
			)

		return frame_t, sequence_t, ppc_t, tgt_obs_splitter_t