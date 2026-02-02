import os
import time
import datetime
import random
import numpy as np
import torch
import cv2
import torch.nn as nn
from models.builder import EncoderDecoder as segmodel
from utils.logger import get_logger
import argparse
from easydict import EasyDict as edict
from medpy.metric.binary import hd95
from tqdm import tqdm

parser = argparse.ArgumentParser()
logger = get_logger()
C = edict()
config = C
C.backbone = 'sigma_tiny' # sigma_tiny / sigma_small / sigma_base
C.pretrained_model = None # do not need to change
C.decoder = 'MambaDecoder' # 'MLPDecoder'
C.decoder_embed_dim = 512
C.image_height=512
C.image_width =512
C.bn_eps = 1e-3
C.bn_momentum = 0.1
C.num_classes = 1

def processImage(pet_path, ct_path, mask_path, model, outPath, image_id, total_tp, total_fp, total_fn, total_tn, hd95_list):
    model.eval()
    pet_img = cv2.imread(pet_path, cv2.IMREAD_GRAYSCALE)  #pet
    ct_img = cv2.imread(ct_path, cv2.IMREAD_GRAYSCALE)  #ct
    # print(image_id)
    # print(ct_img.shape)
    ct_img = np.expand_dims(ct_img, axis=2)
    pet_img = np.expand_dims(pet_img, axis=2)
    # print(ct_img.shape)
    ct_img = np.array(ct_img, np.float32).transpose(2, 0, 1) / 255.0 * 3.2 - 1.6
    pet_img = np.array(pet_img, np.float32).transpose(2, 0, 1) / 255.0 * 3.2 - 1.6
    pet_img = pet_img[np.newaxis, :, :, :]
    ct_img = ct_img[np.newaxis, :, :, :]
    pet_img = torch.tensor(pet_img).cuda().repeat(1, 3, 1, 1)
    ct_img = torch.tensor(ct_img).cuda().repeat(1, 3, 1, 1)
    model.cuda()
    with torch.no_grad():
        pred =  torch.sigmoid(model.forward(ct_img,pet_img))
    pred = pred.cpu().numpy()
    pred = np.squeeze(pred, axis=0).transpose(1, 2, 0)*255.0
    mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(outPath + image_id+'.png', pred)

    gt_bin = (mask_img > 255*0.5).astype(np.uint8)
    pred_bin = (pred[:,:,0] > 255*0.5).astype(np.uint8)

    tp = np.sum((gt_bin == 1) & (pred_bin == 1))
    fp = np.sum((gt_bin == 0) & (pred_bin == 1))
    fn = np.sum((gt_bin == 1) & (pred_bin == 0))
    tn = np.sum((gt_bin == 0) & (pred_bin == 0))

    total_tp += tp
    total_fp += fp
    total_fn += fn
    total_tn += tn

    # print("pred_bin shape:", pred_bin.shape)
    if gt_bin.sum() == 0 and pred_bin.sum() == 0:
        hd = 0.0
    elif gt_bin.sum() == 0 or pred_bin.sum() == 0:
        pred_bin[256, 256]=1
        hd = hd95(pred_bin, gt_bin)
    else:
        try:
            hd = hd95(pred_bin, gt_bin)
        except:
            hd = np.sqrt(gt_bin.shape[0]**2 + gt_bin.shape[1]**2)
    hd95_list.append(hd)

    return total_tp, total_fp, total_fn, total_tn, hd95_list

def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = segmodel(cfg=config, norm_layer=nn.BatchNorm2d)
    # checkpoint = torch.load('save_model/2025-12-26_18_13_37/best_model.pth', map_location=torch.device('cuda'))#原始
    # checkpoint = torch.load('save_model/2025-12-29_16_57_21/best_model.pth', map_location=torch.device('cuda'))#+FB
    # checkpoint = torch.load('save_model/2025-12-29_22_05_42/best_model.pth', map_location=torch.device('cuda'))#FB、AB串联
    # checkpoint = torch.load('save_model/2025-12-30_09_24_18/best_model.pth', map_location=torch.device('cuda'))#FB、ABbing联
    # checkpoint = torch.load('save_model/2025-12-30_13_07_35/best_model.pth', map_location=torch.device('cuda'))#FB、+IBS
    # checkpoint = torch.load('save_model/2025-12-30_16_23_44/best_model.pth', map_location=torch.device('cuda'))#pet FB
    # checkpoint = torch.load('save_model/2025-12-30_19_16_57/best_model.pth', map_location=torch.device('cuda'))#ct FB

    # checkpoint = torch.load('save_model/2026-01-04_21_18_08/best_model.pth', map_location=torch.device('cuda'))
    # checkpoint = torch.load('save_model/2026-01-04_14_11_01/best_model.pth', map_location=torch.device('cuda'))  # +FB,FFT
    # checkpoint = torch.load('save_model/2026-01-04_17_21_47/best_model.pth', map_location=torch.device('cuda'))  # +FB,DCT
    # checkpoint = torch.load('save_model/2026-01-04_20_01_42/best_model.pth', map_location=torch.device('cuda'))  # +FB,DWT

    # checkpoint = torch.load('save_model/2026-01-07_14_09_33/best_model.pth', map_location=torch.device('cuda'))  #baseline
    # checkpoint = torch.load('save_model/2026-01-08_00_35_37/best_model.pth', map_location=torch.device('cuda'))  #FFT
    # checkpoint = torch.load('save_model/2026-01-08_15_59_45/best_model.pth', map_location=torch.device('cuda'))  # DWT
    # checkpoint = torch.load('save_model/2026-01-08_23_22_45/best_model.pth', map_location=torch.device('cuda'))  # DCT
    # checkpoint = torch.load('save_model/2026-01-09_12_22_06/best_model.pth', map_location=torch.device('cuda'))  # baseline+FA_CRM
    # checkpoint = torch.load('save_model/2026-01-12_17_39_03/best_model.pth', map_location=torch.device('cuda'))  # RVDloss,0.5
    # checkpoint = torch.load('save_model/2026-01-12_21_56_30/best_model.pth', map_location=torch.device('cuda'))  # RVDloss,0.1
    # checkpoint = torch.load('save_model/2026-01-14_01_28_59/best_model.pth', map_location=torch.device('cuda'))  # RVDloss,0.3

    # checkpoint = torch.load('save_model/2026-01-13_22_14_46/best_model.pth', map_location=torch.device('cuda'))  # AdaWAT-V2
    # checkpoint = torch.load('save_model/2026-01-14_19_03_09/best_model.pth', map_location=torch.device('cuda'))  # AdaWAT-V2 second

    # checkpoint = torch.load('save_model/2026-01-15_15_24_36/best_model.pth', map_location=torch.device('cuda'))  # baseline second
    # checkpoint = torch.load('save_model/2026-01-15_18_24_00/best_model.pth', map_location=torch.device('cuda'))  # RVDloss,0.1 second
    # checkpoint = torch.load('save_model/2026-01-15_21_06_56/best_model.pth', map_location=torch.device('cuda'))  # RVDloss,0.2 second
    # checkpoint = torch.load('save_model/2026-01-15_23_52_05/best_model.pth', map_location=torch.device('cuda'))  # RVDloss,0.3 second
    # checkpoint = torch.load('save_model/2026-01-16_10_09_25/best_model.pth', map_location=torch.device('cuda'))  # RVDloss,0.3 second
    # checkpoint = torch.load('save_model/2026-01-16_13_35_02/best_model.pth', map_location=torch.device('cuda'))  # RVDloss,0.3 second

    # checkpoint = torch.load('save_model/2026-01-19_16_22_57/best_model.pth', map_location=torch.device('cuda'))  # buchang
    # checkpoint = torch.load('save_model/2026-01-21_16_48_05/best_model.pth', map_location=torch.device('cuda'))  # buchang
    checkpoint = torch.load('save_model/2026-01-28_15_54_36/best_model.pth', map_location=torch.device('cuda'))  # buchang



    model.load_state_dict(checkpoint['model'])
    model.to(device)
    with open(os.path.join(args.split_train_val_test, 'test.txt'), 'r') as f:
        test_list = [x[:-1] for x in f]
    outPath = "./results/"
    if not os.path.exists(outPath):
        os.makedirs(outPath)
    total_tp, total_fp, total_fn, total_tn = 0, 0, 0, 0
    hd95_list = []
    for image_id in tqdm(test_list):
        pet_path = os.path.join(args.img_dir, "{0}/{1}{2}").format(image_id.split("_")[0], image_id, "_PET.png")
        ct_path = os.path.join(args.img_dir, "{0}/{1}{2}").format(image_id.split("_")[0], image_id, "_CT.png")
        mask_path = os.path.join(args.img_dir, "{0}/{1}{2}").format(image_id.split("_")[0], image_id, "_mask.png")
        total_tp, total_fp, total_fn, total_tn, hd95_list = processImage(pet_path, ct_path, mask_path, model, outPath,
                                                                         image_id, total_tp, total_fp, total_fn,
                                                                         total_tn, hd95_list)

    total_pixels = total_tp + total_fp + total_fn + total_tn
    # IoU
    denominator_iou = total_tp + total_fp + total_fn
    iou = 1.0 if denominator_iou == 0 else total_tp / denominator_iou
    # Dice/F1
    denominator_dice = 2 * total_tp + total_fp + total_fn
    dice = 1.0 if denominator_dice == 0 else (2 * total_tp) / denominator_dice

    # Recall (Sensitivity)0128
    denominator_recall = total_tp + total_fn
    recall = 1.0 if denominator_recall == 0 else total_tp / denominator_recall

    # Accuracy
    acc = np.mean([total_tp / (total_tp + total_fn), total_tn / (total_tn + total_fp)])
    # HD95
    mean_hd95 = np.mean(hd95_list)
    print(f"IoU: {iou:.6f}")
    print(f"Dice: {dice:.6f}")
    print(f"Recall: {recall:.6f}")
    print(f"Acc: {acc:.6f}")
    print(f"HD95: {mean_hd95:.3f}")

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="")

    parser.add_argument("--device", default="cuda", help="training device")
    parser.add_argument('--img_dir', type=str, default="data/ECPC-IDS/")
    parser.add_argument('--split_train_val_test', type=str, default='data/ECPC-IDS/')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    return args


if __name__ == '__main__':
    args = parse_args()
    main(args)
