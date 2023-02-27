__all__ = ["EarlyStopper"]
import copy

class EarlyStopper():
	"""
	Class that checks for the need to stop early by monitoring the monotonic decrease of a metric.
	The best state of multiple parameters can be returned, as those are also kept track of.

	WARN: as those parameters are deepcopied, the memory (and time) requirements can increase significantly
	if large objects, e.g. model parameters, are to be tracked.
	"""

	def __init__(self, patience, metric="loss"):
		self.counter = 0
		self.patience = patience
		self.metric = metric
		self.best = {self.metric: float('inf')}
											
	def __call__(self, **kwargs):
		"""
		Signal if the metric has stopped decreasing, with a patience value to allow for stochasticity.
		Returns also the last epoch in which there was a decrease in the metric.
		"""

		if self.best[self.metric] > kwargs[self.metric]:
			self.counter	= 0
			for k, v in kwargs.items():
				self.best[k] 	= copy.deepcopy(v)
		else:
			self.counter 				+= 1
		
		return self.counter > self.patience
	
	def get_best(self):
		return self.best
