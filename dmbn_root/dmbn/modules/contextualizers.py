import torch.nn as nn
from abc import ABC

class MetaContextualizer(nn.Module, ABC):
    pass

class EmptyContextualizer(MetaContextualizer):
    def forward(self, sequence, context):
        """Return the sequence as-is, without context"""
        
        return sequence
    
class TimeContextualizer(MetaContextualizer):
    """
    Add observation time to observed sequences.
    
    The time is first projected with a projector passed at initialization
    (e.g. use the same projector used for the query time in a transformer net
    to train it to have a meaningful representation for both observation and query)
    """

    def __init__(self, projector, input_shape) -> None:
        super().__init__()

        self.projector = projector
        self.ln = nn.LayerNorm(input_shape)
    def forward(self, sequence, context):
        """
        Project the time, then add it to the sequence and normalize
        
        Assume context is a dict with a "time" key.
        """

        t_ = self.projector(context["time"].unsqueeze(2))

        # Watch for time being specified for a single modality
        # while the sequence could be multimodal
        # NOTE: repeating before the projection would push training
        # with double strength towards the observation when compared
        # with the query
        t_ = t_.repeat(1, sequence.shape[1]//t_.shape[1], 1)

        sequence = self.ln(sequence+t_)
        
        return sequence
    
class TimeContextualizer_Reproject(TimeContextualizer):
    """Identical to the parent class, but reprojects the sequence+time after the sum"""

    def __init__(self, projector, input_shape) -> None:
        super().__init__(projector, input_shape)

        self.ln = nn.Sequential(
            nn.Linear(input_shape, input_shape),
            nn.ReLU(),
            nn.LayerNorm(input_shape)
        )