__all__ = ["IFrames", "DeterministicFrames", "StochasticFrames"]

import torch
from torch import Size as S
from dmbn.typing.modalities import IModalities, IDeterministicModalities, IStochasticModalities

class IFrames(IModalities):
	# Channel is third to last
	# [(b), (t), c, h, w]
	c: int = -3 # channel location

class IDeterministicFrames(IFrames, IDeterministicModalities): pass

class IStochasticFrames(IFrames, IStochasticModalities): pass
	

class DeterministicFrames(IDeterministicFrames): pass

class StochasticFrames(IStochasticFrames): pass