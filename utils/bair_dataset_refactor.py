import tensorflow as tf
import numpy as np
import os
import argparse
import csv
# import re
from PIL import Image
import matplotlib.pyplot as plt
plt.ion()


TOP_VIEW=False

ACTION_NAME_ = "push"
LEN_IT_ = 256
SEQ_LEN_ = 30
PLOT_ = False
SAVE_ = True




# Dimension of the state and action.
STATE_DIM = 3
ACION_DIM = 4

VERBOSE_ = False

def get_images_from_dataset(raw_dataset, seq_len):
    load_idx = range(seq_len)
    if VERBOSE_:    print("Loading images from dataset")

    for raw_record in raw_dataset:
        image_seq   = []
        eef_seq     = []
        
        for i in load_idx:
            image_main_name         = f'{i}/image_main/encoded'
            image_aux1_name         = f'{i}/image_aux1/encoded'
            action_name             = f'{i}/action'
            endeffector_pos_name    = f'{i}/endeffector_pos'

            image_feature_description = {
                image_aux1_name: tf.io.FixedLenFeature([1], tf.string),
                action_name: tf.io.FixedLenFeature([ACION_DIM], tf.float32),
                endeffector_pos_name: tf.io.FixedLenFeature([STATE_DIM], tf.float32),
                image_main_name: tf.io.FixedLenFeature([1], tf.string)
            }
            # state_name = 'move/' +str(i) + '/state'

            f = tf.io.parse_single_example(raw_record, features=image_feature_description)

            COLOR_CHAN = 3
            ORIGINAL_WIDTH = 64
            ORIGINAL_HEIGHT = 64
            IMG_WIDTH = 128
            IMG_HEIGHT = 128

            image_type = image_main_name if TOP_VIEW else image_aux1_name

            image = tf.io.decode_raw(f[image_type], tf.uint8)
            image = tf.reshape(image, shape=[1,ORIGINAL_HEIGHT*ORIGINAL_WIDTH*COLOR_CHAN])
            image = tf.reshape(image, shape=[ORIGINAL_HEIGHT, ORIGINAL_WIDTH, COLOR_CHAN])
            crop_size = min(ORIGINAL_HEIGHT, ORIGINAL_WIDTH)
            image = tf.image.crop_to_bounding_box(image, 0,0, crop_size, crop_size) 
            image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH], tf.image.ResizeMethod.BICUBIC)
            image = tf.cast(image, tf.float32) / 255.0
    # 
            image_seq.append(image.numpy())
            eef_seq.append(f[endeffector_pos_name].numpy())
        
        yield image_seq, eef_seq

def plot_images(filename):
    raw_dataset = tf.data.TFRecordDataset([filename.path,])
    vid_seq, _ = [image_seq for image_seq in get_images_from_dataset(raw_dataset, SEQ_LEN_)]

     # n_cols = 5
    # n_rows = ceil(seq_len/n_cols)
    n_cols = 5
    n_rows = 2
    fig, axs = plt.subplots(n_rows, n_cols)

    axs = axs.flatten()
    image_seq = vid_seq[0]
    for ax, img in zip(axs, image_seq):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
            

def save_images(files, data_dir, counter=0):

    raw_dataset = tf.data.TFRecordDataset([f.path for f in files])
    batch_image_seq, batch_eef_seq = [], []

    for image_seq, eef_seq in get_images_from_dataset(raw_dataset, SEQ_LEN_):
        batch_image_seq.append(image_seq)
        batch_eef_seq.append(eef_seq)

    action_name = os.path.join(data_dir,ACTION_NAME_)
    os.makedirs(action_name, exist_ok=True)

    # NOTE: no real need to maintain the 
    # for f in files:
        # m = re.match(r'traj_(?P<start>\d+)_to_(?P<end>\d+).tfrecords', f.name)
        # ...
        # dir_name = os.path.join(action_name, str(i+int(m.group('start'))))

    for i, (image_seq, eef_seq) in enumerate(zip(batch_image_seq,batch_eef_seq)):
        dir_name = os.path.join(action_name, str(counter))
        counter += 1
        os.makedirs(dir_name, exist_ok=True)
        
        with open(f"eef_{counter}.csv") as csv_f:
            if VERBOSE_:
                print(f"Writing file eef_{counter}.csv", flush=True)
            #writer = csv.DictWriter(csv_f, delimiter=' ')
            #writer.writerows(eef_seq)

        for j, img in enumerate(image_seq):
            file_name = os.path.join(dir_name,f"{j}.jpg")
            img = Image.fromarray((np.clip(img,0,1)*255).astype(np.uint8))
            img.save(file_name)

        if i%10 == 0 and VERBOSE_: 
            print(f"Saving at {data_dir} [{i}/{len(batch_image_seq)}]")

    return counter

def get_all_files(root):
    file_list = []
    for d in filter(lambda d: d.is_dir(), os.scandir(root)):
        for f in filter(lambda f: f.is_file() and f.name.split(os.extsep)[-1]=="tfrecords", os.scandir(d.path)):
            file_list.append(f)

    return file_list


def main():
    global VERBOSE_, SAVE_, PLOT_
    out_data_dir = os.path.join("data", "data_bair")

    parser = argparse.ArgumentParser(description="Refactor the BAIR dataset to be used with DMBN code")
    parser.add_argument('datapath', help="path to the BAIR dataset location in the system")
    parser.add_argument('-v',   '--verbose', action='store_true',   help="print the status of the running code")
    parser.add_argument('-p',   '--plot',   action='store_true',    help="plot the first images")
    parser.add_argument('-s',   '--save',   nargs='?', const=out_data_dir, default=None,
                        help=f"save the converted images to a new location (default: <{out_data_dir}>)")

    args = parser.parse_args()
    VERBOSE_ = args.verbose
    SAVE_ = args.save is not None
    PLOT_ = args.plot

    
    #ttv_count = {"train": 7, "test": 2, "valid": 1}
    ttv_count = {"train": 1, "test": 1, "valid": 1}

    out_data_dir = args.save

    PATHS = {
        "root":         args.datapath,
        "out":          out_data_dir,
        "out_train":    os.path.join(out_data_dir,"train"),
        "out_test":     os.path.join(out_data_dir,"test"),
        "out_valid":    os.path.join(out_data_dir,"valid"),
    }

    # Sort ignoring original folder name
    file_list = sorted(get_all_files(PATHS["root"]), key=lambda f: f.name)

    start = 0
    c = 0

    if VERBOSE_:
        print("Starting process")

    if SAVE_:
        os.makedirs(out_data_dir, exist_ok=True)
        print(out_data_dir)
        for k,v in ttv_count.items():
            c = save_images(file_list[start:start+v], PATHS[f"out_{k}"], counter=c)
            start += v
    
    if PLOT_:
        if VERBOSE_:
            print(f"Plotting first entry of sequence {file_list[0].name}")
        plot_images(file_list[0])
        input("Press any key to close the figures...")
    

if __name__=="__main__":
    main()

# feature{
#   key: <name>
#   value {
#       bytes_list {
#           value: <img_as_str>    
#       }  
#   }
# }