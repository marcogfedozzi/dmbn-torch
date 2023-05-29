__all__ = ["MultiTransform"]

from typing import TypedDict
from enum import Enum, auto
from torch.nn import Module as M


class MultiTransform(TypedDict):
	all: 			M
	observation: 	M
	target: 		M