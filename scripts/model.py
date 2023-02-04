import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

from typing import Dict, List

# Model structure:
from utils import DMBNOriginalFrameFabricator, DMBNOriginalJointFabricator, DMBNOriginalHiddenModel

class DMBN(nn.Module):
    def __init__(self, frame_size, joint_size, embedding_size=128, merged_size=1024):
        super().__init__()
        # Submodels
       
        self.encoders = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        self.encoders["frame"], self.decoders["frame"] = DMBNOriginalFrameFabricator("frame-submodel", frame_size, embedding_size, merged_size)()
        self.encoders["joint"], self.decoders["joint"] = DMBNOriginalJointFabricator("joint-submodel", joint_size, embedding_size, merged_size)()
        
        self.hidden             = DMBNOriginalHiddenModel("hidden-submodel", hidden_size=embedding_size, output_size=merged_size)

    def forward(self, mm_input: Dict[str, torch.tensor], input_time_lens, target_times):
        """
        Expects to have as many input tensors as the networks here present,
        placed in a dict with the same modality name as key. Available names:
        - frame
        - joint

        `input_time_lens` represents the number of instants in time used as observation (true cardinality of each batch)

        `target_times` has to  be a list with the time isntants in which the modalities
        have to be reconstructed.
        """

        # TODO: think about a handling unimodal information (should simply skip the MM merging part)
        hidden_modalities = []
        
        for mod, obs in mm_input.items():
            print(f"ENCODING {mod}")
            hidden_modalities.append(self.encoders[mod](obs, input_time_lens))
        
        
        # Notice how the hidden representations of each individual modality is
        # computed only once, despite multiple target points
        # the decoding however is computed once for each target time, as the
        # queried time instant is necessary to decode the hidden representation
        for tt in target_times:
            hidden_mm_repr = self.hidden(hidden_modalities, tt)

            output_modalities = {}
            for mod, model in self.decoders.items():
                print(f"DECODING {mod}")
                output_modalities[mod] = model(hidden_mm_repr)

            yield output_modalities
    
def main():
    from torchviz import make_dot
    from dataset import get_original_dataloaders
    import os

    torch.set_default_dtype(torch.float32)
    torch.set_default_tensor_type(torch.FloatTensor)

    torch.manual_seed(42) # reproducibility

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    frame_size = torch.Size((4, 128, 128))
    joint_size = torch.Size((8,))

    # not setting device, as memory-pinned cpu dataset is pushed to gpu instead of loading it already in gpu
    train_dl, _ = get_original_dataloaders(mod_names=("frame", "joint"), device=device, batch_size=4)

    model = DMBN(frame_size, joint_size).to(device, dtype=torch.float32)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.GaussianNLLLoss(reduction="mean")

    # print("############### MODEL PARAMETERS ###############")
    # print(list(model.named_parameters()))
    # for param_group in list(model.parameters()):
    #     print(param_group.size())
    # print("############### //////////////// ###############")


    observation, target, train_labels, observation_lens, target_lens = next(iter(train_dl))
    observation = {k: v.to(device) for k, v in observation.items()}
    target = {k: v.to(device) for k, v in target.items()}
    print(target["frame"].shape)
    query_times = target["frame"][:,:,-1,0,0]

    print(query_times)

    print(observation["frame"].type())
    print(observation["frame"].shape)
    print(observation["joint"].type())
    print(observation["joint"].shape)
    
    print("##############################")

    y_hat = next(iter(model(observation, observation_lens, torch.as_tensor(query_times, dtype=torch.float32, device=device))))
    
    os.makedirs("graph_renders", exist_ok=True)
    make_dot(y_hat["frame"], params=dict(list(model.named_parameters()))).render("graph_renders/frame_torchviz", format="png")
    make_dot(y_hat["joint"], params=dict(list(model.named_parameters()))).render("graph_renders/joint_torchviz", format="png")

    print(y_hat["frame"].shape)
    print(y_hat["joint"].shape)
    ####
    optimizer.zero_grad()
    loss = criterion(y_hat["frame"][:,:3,:,:], target["frame"][:,0,:3,:,:], torch.exp(y_hat["frame"][:,3:,:,:])) # NOTE: couldn't I use directly the logvar?
    loss.backward()
    optimizer.step()

    print(f"Loss: {loss}")
    ####

    # TODO: plot target and generated images and joints

if __name__=="__main__":
    main()