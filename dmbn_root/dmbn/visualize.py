__all__ = ["plot_frames_observed_target_generated", "save_joints_target_generated", "plot_joints_observed_target_generated"]

import torch
import os
import matplotlib.pyplot as plt
import numpy as np
import csv
import matplotlib.colors as mcolors
from torch import Tensor as T

from dmbn.typing import modalities as DTM
from dmbn.typing import frames as DTF
from dmbn.typing import joints as DTJ

def  plot_frames_observed_target_generated(
        observed_frames: T, generated_frames: DTF.IFrames, target_frames: T, 
        obs_times, tgt_times, 
        title_prefix=None, savepath=None, save_name=None, 
        close_on_exit=True):
    """
    One figure for each batch, one column for each queried time, row0 -> target, row1 -> generated
    """

    format = {}

    if title_prefix is None:
        format["num_fontsize"] = 14
        format["label_fontsize"] = 24
        format["subplots_adjust"] = dict(wspace=0.1, hspace=0.1, left=0.1, right=0.98, top=0.98, bottom=0.02)
    else:
        format["num_fontsize"] = 8
        format["label_fontsize"] = 12
        format["subplots_adjust"] = dict(wspace=0.1, hspace=0.1, left=0.1, right=0.98, top=0.9, bottom=0.02)


    target_frames = target_frames[:generated_frames.shape[0]]
    assert generated_frames.shape[-2:] == target_frames.shape[-2:], f"Generated and Target images should have the sime size\nGot {generated_frames.shape[-2:]} {target_frames.shape[-2:]}"

    has_var = isinstance(generated_frames, DTF.IStochasticFrames)

    #f_types = {"O":"Observation", "T":"Target", "G_m":"Generated $\mu$"}
    f_types = {"O":"Obs", "T":"Tgt", "G_m":"Gen $\mu$"}
    if has_var: f_types.update({"G_v":"Gen $\sigma^2$"})

    n_rows = 4 if has_var else 3
    n_cols = target_frames.shape[1]

    n_chan = generated_frames.mean_len(generated_frames.shape)[generated_frames.c]

    def _normalize_(t: torch.Tensor):
        t_ = t[:, :n_chan].reshape([t.shape[0], 3,-1]).detach().cpu().clone()
        m_ = t_.min(dim=2, keepdim=True)[0]
        M_ = t_.max(dim=2, keepdim=True)[0]
        r_ = M_-m_
        r_[r_==0] = 1.0
        return (t_-m_).div(r_).reshape(t.shape)

    def plot_frames(axs, frames, time, frame_name=""):
        for ax, frame, t in zip(axs, frames, time):
            frame = frame[:3].to(device="cpu").permute((1,2,0))
            #ax.set_title(f"{frame_name}_{t.item():.2f}", fontsize=8)
            ax.annotate(f"{t.item():.2f}", 
                        xy=(0.99,0.99), xycoords='axes fraction',
                        xytext=(0,0), textcoords='offset points',
                        ha='right', va='top', 
                        fontsize=format['num_fontsize'], color='r', 
                        fontfamily='monospace', 
                        fontweight='bold',
                        bbox=dict(color=mcolors.CSS4_COLORS['lightgray'], boxstyle='square,pad=0.1')
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.imshow(frame)
        for i in range(len(frames), len(axs)):
            axs[i].remove()

    for b, (observed_frame_seq, target_frame_seq, generated_frame_seq, o_time_seq, t_time_seq) in enumerate(zip(observed_frames, target_frames, generated_frames, obs_times, tgt_times)):
        generated_frame_seq: DTF.IFrames

        fig, axes = plt.subplots(n_rows, n_cols) if title_prefix==None else plt.subplots(n_rows, n_cols)

        if title_prefix is not None: 
            fig.suptitle(f"{title_prefix} - batch {b}")
        
        fig.subplots_adjust(**format['subplots_adjust'])

        axes = np.asarray(axes).reshape((n_rows, n_cols))
        # Var won't be plotted if not present
        for axs, frames, frame_name in zip(axes, (observed_frame_seq, target_frame_seq, generated_frame_seq.mean, generated_frame_seq.var), f_types.keys()):
            x0, y0, w, h = axs[0].get_position().bounds

            if frame_name=="O":
                t_ = o_time_seq
            else:
                t_ = t_time_seq
                
            if frame_name=='G_v':
                frames = _normalize_(frames)

            plot_frames(axs, frames, t_, frame_name)
            plt.annotate(f_types[frame_name], 
                        xy=(x0, y0+h/2), xytext=(-0.1, 0), 
                        xycoords='figure fraction', textcoords='offset points', 
                        rotation='vertical',
                        fontsize=format['label_fontsize'], color='k',
                        ha='right', va='center',
                        fontfamily='STIXGeneral',
                        fontweight='bold',
            )

        # get the coordinate of the first axes in the figure frame

        
        # annotate the figure with the "observations" above first set of axes
        
        fig.tight_layout(pad=0.1)
        if savepath:
            if save_name:
                fig.savefig(os.path.join(savepath,save_name+".png"))
            else:
                os.makedirs(os.path.join(savepath,title_prefix), exist_ok=True)
                fig.savefig(os.path.join(savepath,title_prefix,str(b)))
        if close_on_exit:
            plt.close('all')

############################################################################################################

def plot_joints_observed_target_generated(
        observed_joints: T, generated_joints: DTJ.IJoints, target_joints: T, 
        obs_times, tgt_times, obs_len, tgt_len,
        title_prefix='joints', savepath=None, save_name=None, dirname=None, 
        close_on_exit=True, batch=0,
        continuous=False, target_times=None):
    
    
    obs_len, tgt_len = obs_len[batch], tgt_len[batch]
    observed_joints, generated_joints, target_joints = observed_joints[batch, :obs_len], generated_joints[batch, :tgt_len], target_joints[batch, :tgt_len]
    obs_times, tgt_times = obs_times[batch, :obs_len], tgt_times[batch, :tgt_len]

    if target_times is None: target_times = tgt_times

    fig, axes = plt.subplots(2, 4)

    axes = axes.flatten()
    t_supp = target_times.detach().squeeze().numpy()
    o_supp = tgt_times.detach().squeeze().numpy()


    if save_name is None: save_name = title_prefix

    joint_enc = DTJ.DeterministicAngleJoints if isinstance(generated_joints, DTJ.IAngleJoints) else DTJ.DeterministicSinCosJoints
    n_chan = generated_joints.mean_len(generated_joints.shape)[generated_joints.c]
    observation = observed_joints[:, :n_chan].as_subclass(joint_enc).angle.t().numpy()
    target      = target_joints[:,  :n_chan].as_subclass(joint_enc).angle.t().numpy()

    # if sin-cos revert to angles
    mu = generated_joints.angle.t().numpy()
    std = generated_joints.anglestd.t().numpy() \
        if isinstance(generated_joints, DTJ.IStochasticJoints) \
        else np.zeros_like(mu)
    
    PS = plot_joints_observed_target_generated.plot_style[continuous]

    # transpose in order to create separate time serieses for each joint
    for i, (ax, obs, out_mu, out_std, tgt) in enumerate(zip(axes, observation, mu, std, target)):
        
        ax.plot(t_supp, tgt, **PS['tgt'])
        ymin, ymax = -np.pi, np.pi
        yext = max((ymax-ymin)*0.1, 1e-1)
        eps = (ymax-ymin)*1e-4
        out_std = np.maximum(out_std, eps)
        if not continuous:
            ax.errorbar(o_supp, out_mu, yerr=out_std, **PS['gen_mu'], **PS['gen_std'])
        else:
            ax.fill_between(o_supp, out_mu+out_std,out_mu-out_std, **PS['gen_std'])
            ax.plot(o_supp, out_mu, **PS['gen_mu'])

        ax.plot(obs_times, obs, **PS['obs'])

        ax.set_title(f"{title_prefix} {i}",
                        fontfamily='STIXGeneral',
                        fontweight='bold',fontsize=14)
        ax.set_xlabel("time", fontsize=12)
        ax.set_ylim(ymin-yext, ymax+yext)
        ax.set_xlim(-0.1, 1.1)

    handles = [
        plt.plot([],[],c='k',        marker='.', label="$y_o$")[0],
        plt.plot([],[],c='tab:red',  marker='+', label="$\~ y_t$")[0],
        plt.plot([],[],c='tab:blue', marker='*', label="$y_t$")[0]
        ]
    
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.885, 0.3), fontsize=16)
    
    for j in range(i+1,len(axes)):
        # delete unused axes
        fig.delaxes(axes[j])
    if not continuous:
        fig.suptitle(f'{save_name} - batch {batch}', fontsize=18)
    fig.tight_layout()


    if savepath:
        fig.savefig(os.path.join(savepath,dirname,save_name+".png"))

    if close_on_exit:
        plt.close('all')

plot_joints_observed_target_generated.plot_style = {
    True: {
        'tgt':      {'ls': '-', 'marker': '', 'alpha': 1.0, 'c': 'tab:blue'}, 
        'obs':      {'ls': '', 'marker': '.', 'alpha': 0.4, 'c': 'k'}, 
        'gen_mu':   {'ls': '-', 'marker': '', 'alpha': 0.8, 'c': 'tab:red'},
        'gen_std':  {'alpha': 0.4, 'color': 'tab:orange'}
    }, 
    False: {
        'tgt':      {'ls': '', 'marker': '*', 'alpha': 1.0, 'c': 'tab:blue'}, 
        'obs':      {'ls': '', 'marker': '.', 'alpha': 1.0, 'c': 'k'}, 
        'gen_mu':   {'ls': '', 'marker': '+', 'alpha': 1.0, 'c': 'tab:red'},
        'gen_std':  {'elinewidth': 1, 'ecolor': 'tab:orange'}
    },     
}

############################################################################################################

def save_joints_target_generated(generated_joints, target_joints, times, savepath, dirname="tmp", has_var=True):
    target_joints = target_joints[:generated_joints.shape[0]]
    n_chan = int(generated_joints.shape[-1]//2) if has_var else int(generated_joints.shape[-1])
    target_joints = target_joints[:,:,:n_chan]
    mean_generated_joints = generated_joints[:,:,:n_chan]
    var_generated_joints = torch.exp(generated_joints[:,:,n_chan:]) if has_var else torch.as_tensor(())
    
    mat = torch.cat((times.cpu().unsqueeze(2), target_joints.cpu(), mean_generated_joints.cpu(), var_generated_joints.cpu()), dim=2).numpy()

    header = ["time", 
              *[f"tgt_j_{i}"        for i in range(n_chan)], 
              *[f"gen_j_{i}"        for i in range(n_chan)]]
    if has_var:
        header += [f"var_gen_j_{i}"    for i in range(n_chan)]

    assert mean_generated_joints.shape[-2:] == target_joints.shape[-2:], f"Generated and Target joints should have the sime size\nGot {generated_joints.shape[-2:]} {target_joints.shape[-2:]}"
    os.makedirs(os.path.join(savepath,dirname), exist_ok=True)

    with open(os.path.join(savepath, dirname, "joints.csv"), 'w') as f:
        wrtr = csv.writer(f)
        wrtr.writerow(header)
        for jnt_seq in mat:
            wrtr.writerows(jnt_seq)