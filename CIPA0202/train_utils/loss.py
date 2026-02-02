import torch
import torch.nn as nn
import cv2
import numpy as np
from torch.nn import functional as F


class dice_bce_loss(nn.Module):
    def __init__(self, batch=False):
        super(dice_bce_loss, self).__init__()
        self.batch = batch
        self.bce_loss = nn.BCELoss()
        self.w_dice = 1.0
        self.w_bce = 1.0
        self.w_edge = 0#0128 edgeloss


    def soft_dice_coeff(self, y_true, y_pred):
        smooth = 1.0
        if self.batch:
            i = torch.sum(y_true)
            j = torch.sum(y_pred)
            intersection = torch.sum(y_true * y_pred)
        else:
            i = y_true.sum(1).sum(1).sum(1)
            j = y_pred.sum(1).sum(1).sum(1)
            intersection = (y_true * y_pred).sum(1).sum(1).sum(1)
        score = (2. * intersection + smooth) / (i + j + smooth)
        return score.mean()

    def soft_dice_loss(self, y_true, y_pred):
        loss = 1 - self.soft_dice_coeff(y_true, y_pred)
        return loss

    def _edge_loss(self, pred, target):
        k_size = 3
        pad = 1
        avg_pred = F.avg_pool2d(pred, k_size, stride=1, padding=pad)
        avg_target = F.avg_pool2d(target, k_size, stride=1, padding=pad)
        pred_edge = torch.abs(pred - avg_pred)
        target_edge = torch.abs(target - avg_target)
        # return F.mse_loss(pred_edge, target_edge)#0128 edgeloss
        return F.l1_loss(pred_edge, target_edge)

    def dice_metric(self, y_true, y_pred):
        dice = self.soft_dice_coeff(y_true, y_pred)
        return dice
    def resize(self, y_true, h, w):
        b = y_true.shape[0]
        y = np.zeros((b, h,w ,y_true.shape[1]))

        y_true = np.array(y_true.cpu())
        for id in range(b):
            y1 = y_true[id,:,:,:].transpose(1,2,0)
            a = cv2.resize(y1, (h, w))
            if a.ndim == 2:
                a=np.expand_dims(a,axis=-1)
            y[id, :, :, :]=a
        y=y.transpose(0,3,1,2)
        return torch.Tensor(y)

    def __call__(self, y_true, y_pred):
        # the ground_truth map is resized to the resolution of the predicted map during training
        if y_true.shape[2] != y_pred.shape[2] or y_true.shape[3] != y_pred.shape[3]:
            y_true = self.resize(y_true, y_pred.shape[2], y_pred.shape[3]).cuda()

        # loss1=F.binary_cross_entropy_with_logits(y_pred, y_true, reduce='none')
        # y_pred = torch.sigmoid(y_pred)
        # loss2 = self.soft_dice_loss(y_true, y_pred)
        # # print(loss2.item())
        # return loss1+loss2

        loss1 = F.binary_cross_entropy_with_logits(y_pred, y_true, reduction='mean')
        y_pred = torch.sigmoid(y_pred)
        loss2 = self.soft_dice_loss(y_true, y_pred)
        loss3 = self._edge_loss(y_pred, y_true)
        # print("l_bce", loss1*self.w_bce)
        # print("l_dice", loss2*self.w_dice)
        # print("l_edge", loss3*self.w_edge )
        return self.w_dice * loss2 + self.w_bce * loss1 + self.w_edge * loss3#0128 edgeloss

        # loss1 = F.binary_cross_entropy_with_logits(y_pred, y_true)
        # loss2 = self.soft_dice_loss(y_true, torch.sigmoid(y_pred))
        # print(loss2.item())
        # return loss1 + loss2

    def per_sample(self, y_true, y_pred):
        if y_true.shape[2] != y_pred.shape[2] or y_true.shape[3] != y_pred.shape[3]:
            y_true = self.resize(y_true, y_pred.shape[2], y_pred.shape[3]).cuda()
        loss1 = F.binary_cross_entropy_with_logits(y_pred, y_true, reduction='none').mean(dim=(1, 2, 3))
        y_pred = torch.sigmoid(y_pred)
        smooth = 1.0
        i = y_true.sum(1).sum(1).sum(1)
        j = y_pred.sum(1).sum(1).sum(1)
        intersection = (y_true * y_pred).sum(1).sum(1).sum(1)
        dice_score = (2. * intersection + smooth) / (i + j + smooth)
        loss2 = 1 - dice_score
        return loss1 + loss2#single loss0128


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2):
        super(BinaryFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma


    def forward(self, preds, labels):
        eps = 1e-7
        loss_y1 = -1 * self.alpha * \
                  torch.pow((1 - preds) , self.gamma) * \
                  torch.log(preds + eps) * labels
        loss_y0 = -1 * (1 - self.alpha) * torch.pow(preds,
                                                    self.gamma) * torch.log(1 - preds + eps) * (1 - labels)
        loss = loss_y0 + loss_y1
        return torch.mean(loss)

# class RVDLoss(nn.Module):
#     """
#     RVD (Relative Volume Difference) Regularization Loss
#     适用于全病灶切片场景，直接约束预测体积与真实体积的相对误差。
#     """
#     def __init__(self, weight=0.1, epsilon=1e-6):
#         super(RVDLoss, self).__init__()
#         self.weight = weight
#         self.epsilon = epsilon
#
#     def forward(self, pred, target):
#         """
#         Args:
#            pred (torch.Tensor): 网络输出的概率图 (经过 Sigmoid 或 Softmax), Shape [B, 1, H, W]
#            target (torch.Tensor): 真实标签 (Binary Mask), Shape [B, 1, H, W]
#         """
#         pred_flat = pred.view(pred.size(0), -1)
#         target_flat = target.view(target.size(0), -1)
#
#         pred_vol = pred_flat.sum(dim=1)
#         gt_vol = target_flat.sum(dim=1)
#
#         rvd_error = torch.abs(pred_vol - gt_vol) / (gt_vol + self.epsilon)
#         return self.weight * rvd_error.mean()
#
#
# class HybridLoss(nn.Module):
#     def __init__(self, w_dice=1.0, w_bce=1.0, w_bound=1.0, boundary_mm=5.0, pixel_spacing_mm=0.976562):
#         super().__init__()
#         self.w_dice = float(w_dice)
#         self.w_bce = float(w_bce)
#         self.w_bound = float(w_bound)
#         self.boundary_mm = float(boundary_mm)
#         self.pixel_spacing_mm = float(pixel_spacing_mm)
#
#     def _dice_loss(self, pred, target):
#         smooth = 1e-5
#         intersection = (pred * target).sum(dim=(2, 3))
#         union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
#         dice = (2. * intersection + smooth) / (union + smooth)
#         return 1 - dice.mean()
#
#     def _make_boundary_mask(self, target):
#         target_np = target.detach().cpu().numpy()
#         batch_masks = []
#         radius_px = max(int(round(self.boundary_mm / self.pixel_spacing_mm)), 1)
#         for b in range(target_np.shape[0]):
#             gt = target_np[b, 0]
#             gt_bin = (gt > 0.5).astype(np.uint8)
#             if gt_bin.max() == 0:
#                 batch_masks.append(np.zeros_like(gt_bin, dtype=np.float32))
#                 continue
#             kernel = np.ones((3, 3), np.uint8)
#             edge = cv2.morphologyEx(gt_bin, cv2.MORPH_GRADIENT, kernel)
#             dist = cv2.distanceTransform((1 - edge).astype(np.uint8), cv2.DIST_L2, 3)
#             boundary = (dist <= radius_px).astype(np.float32)
#             batch_masks.append(boundary)
#         boundary_mask = np.stack(batch_masks, axis=0)
#         return torch.from_numpy(boundary_mask).unsqueeze(1).to(target.device)
#
#     def _boundary_loss(self, pred, target):
#         boundary_mask = self._make_boundary_mask(target)
#         pred_b = pred * boundary_mask
#         target_b = target * boundary_mask
#         return self._dice_loss(pred_b, target_b)
#
#     def forward(self, logits, target):
#         probs = torch.sigmoid(logits)
#         l_dice = self._dice_loss(probs, target)
#         l_bce = F.binary_cross_entropy_with_logits(logits, target)
#         l_bound = self._boundary_loss(probs, target)
#         # print("l_dice", l_dice)
#         # print("l_bce", l_bce)
#         # print("l_bound", l_bound)
#         return self.w_dice * l_dice + self.w_bce * l_bce + self.w_bound * l_bound

class EdgeConsistencyLoss(nn.Module):
    def __init__(self, w_dice=1.0, w_bce=0.8, w_edge=0.2, edge_pool_kernel=5):
        super().__init__()
        self.w_dice = float(w_dice)
        self.w_bce = float(w_bce)
        self.w_edge = float(w_edge)
        self.edge_pool_kernel = int(edge_pool_kernel)

    def _dice_loss(self, pred, target):
        smooth = 1e-5
        intersection = (pred * target).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2. * intersection + smooth) / (union + smooth)
        return 1 - dice.mean()

    def _edge_residual(self, x):
        return x - F.avg_pool2d(x, kernel_size=self.edge_pool_kernel, stride=1, padding=self.edge_pool_kernel // 2)

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        l_dice = self._dice_loss(probs, target)
        l_bce = F.binary_cross_entropy_with_logits(logits, target)
        pred_edge = self._edge_residual(probs)
        target_edge = self._edge_residual(target)
        l_edge = F.mse_loss(pred_edge, target_edge)
        return self.w_dice * l_dice + self.w_bce * l_bce + self.w_edge * l_edge#0128