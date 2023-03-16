import tensorflow as tf
import numpy as np
import os
import argparse


TOP_VIEW=False

DATAPATH = "train"
LEN_IT_ = 256
PLOT_ = False
SAVE_ = True

if SAVE_:
    from PIL import Image
if PLOT_:
    import matplotlib.pyplot as plt
    plt.ion()


# Dimension of the state and action.
STATE_DIM = 3
ACION_DIM = 4


def get_images_from_dataset(raw_dataset, seq_len, num_taken):
    for raw_record in raw_dataset.take(num_taken):

        load_idx = range(seq_len)

        image_seq = []
        
        for i in load_idx:
            image_main_name = str(i) + '/image_main/encoded'
            image_aux1_name = str(i) + '/image_aux1/encoded'
            action_name = str(i) + '/action'
            endeffector_pos_name = str(i) + '/endeffector_pos'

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
        
        yield image_seq

def plot_images(image_seq):
     # n_cols = 5
    # n_rows = ceil(seq_len/n_cols)
    n_cols = 5
    n_rows = 2
    fig, axs = plt.subplots(n_rows, n_cols)

    axs = axs.flatten()

    for ax, img in zip(axs, image_seq):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
            

def save_images(batch_id, data_dir):
    start_it_ = 256*(batch_id)

    FILENAME = f"traj_{start_it_}_to_{start_it_+LEN_IT_-1}.tfrecords"

    filenames = [os.path.join(DATAPATH,FILENAME)]
    raw_dataset = tf.data.TFRecordDataset(filenames)

    seq_len = 30
    video_seq = [image_seq for image_seq in get_images_from_dataset(raw_dataset, seq_len, 256)]

    action_name = os.path.join(data_dir,"push")
    os.makedirs(action_name, exist_ok=True)
    for i, vid in enumerate(video_seq):
        dir_name = os.path.join(action_name, str(i+start_it_))
        os.makedirs(dir_name, exist_ok=True)

        for j, img in enumerate(vid):
            file_name = os.path.join(dir_name,f"{j}.jpeg")
            img = Image.fromarray((img*255).astype(np.uint8))
            img.save(file_name)

def main():

    num_train_batch = 70
    num_test_batch = 15
    num_valid_batch = 15

    out_data_dir = "data"
    os.makedirs(out_data_dir, exist_ok=True)

    for i in range(num_train_batch):
        save_images(i, os.path.join(out_data_dir,"train"))
    
    for i in range(num_train_batch, num_test_batch):
        save_images(i, os.path.join(out_data_dir,"test"))

    for i in range(num_test_batch, num_valid_batch):
        save_images(i, os.path.join(out_data_dir,"valid"))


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