#!/usr/bin/env python3
"""
URetinex-Net++ inference script for LOLv2-Rea test set.
Uses ORIGINAL pretrained models (trained on LOL dataset).
"""
import sys
sys.path.insert(0, '/home/yannayanna/projects/URetinex-Net-PLUS')

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import glob
import os
import argparse
from tqdm import tqdm
import numpy as np
import torchvision

from network.decom import Decom
from network import Math_Module
from network.Math_Module import P, Q
from utils import load_AdjustFusion, load_unfolding


class URetinexInferenceOriginal(nn.Module):
    """
    URetinex-Net++ inference using original pretrained models.
    """
    def __init__(self, opts):
        super().__init__()
        self.opts = opts
        
        # Load unfolding model (R, L)
        self.unfolding_model_opts, self.model_R, self.model_L = load_unfolding(opts)
        self.model_R = self.model_R.cuda()
        self.model_L = self.model_L.cuda()
        
        # Load adjustment and fusion models
        self.fusion_opts, self.adjust_model, self.fusion_model = load_AdjustFusion(opts)
        self.adjust_model = self.adjust_model.cuda()
        if self.fusion_model is not None:
            self.fusion_model = self.fusion_model.cuda()
        
        # Load decomposition models
        self.model_Decom_low = Decom()
        ckpt_low = torch.load(opts.decom_low_path, weights_only=False)
        self.model_Decom_low.load_state_dict(ckpt_low['state_dict']['model_R'])
        self.model_Decom_low = self.model_Decom_low.cuda().eval()
        print(f"Loaded decom_low from: {opts.decom_low_path}")
        
        self.model_Decom_high = None
        if opts.decom_high_path and os.path.exists(opts.decom_high_path):
            self.model_Decom_high = Decom()
            ckpt_high = torch.load(opts.decom_high_path, weights_only=False)
            self.model_Decom_high.load_state_dict(ckpt_high['state_dict']['model_R'])
            self.model_Decom_high = self.model_Decom_high.cuda().eval()
            print(f"Loaded decom_high from: {opts.decom_high_path}")
        
        self.P = P()
        self.Q = Q()
        self.transform = transforms.Compose([transforms.ToTensor()])
        
        print("Models loaded successfully")

    def get_ratio(self, high_l, low_l):
        bs, c, w, h = low_l.shape
        ratio_maps = []
        for i in range(bs):
            ratio_mean = (high_l[i, :, :, :] / (low_l[i, :, :, :]+0.0001)).mean()
            if hasattr(self.fusion_opts, 'min_ratio'):
                ratio_mean = max(ratio_mean, self.fusion_opts.min_ratio)
            ratio_maps.append(torch.ones((1, c, w, h)).cuda() * ratio_mean)
        return torch.cat(ratio_maps, dim=0)

    def make_high_L(self, input_high_img):
        if self.model_Decom_high is not None:
            R_high, Q_high = self.model_Decom_high(input_high_img)
        else:
            Q_high, _ = torch.max(input_high_img, dim=1)
            Q_high = Q_high.unsqueeze(1)
        return None, Q_high

    def ratio_maker(self, L, input_high_img):
        if input_high_img is None:
            ratio = torch.ones_like(L) * self.opts.ratio
        else:
            _, Q_high = self.make_high_L(input_high_img)
            ratio = self.get_ratio(high_l=Q_high, low_l=L)
        return ratio

    def unfolding(self, input_low_img, return_component=False):
        P_results, Q_results, R_results, L_results = [[], [], [], []]
        for t in range(self.unfolding_model_opts.round):
            if t == 0:  # init P, Q
                P_t, Q_t = self.model_Decom_low(input_low_img)
            else:  # update P, Q
                w_p = (self.unfolding_model_opts.gamma + self.unfolding_model_opts.Roffset * t)
                w_q = (self.unfolding_model_opts.lamda + self.unfolding_model_opts.Loffset * t)
                P_t = self.P(I=input_low_img, Q=Q_t, R=R_t, gamma=w_p)
                Q_t = self.Q(I=input_low_img, P=P_t, L=L_t, lamda=w_q)
            # update R, L
            R_t = self.model_R(r=P_t, l=Q_t)
            L_t = self.model_L(l=Q_t)
            P_results.append(P_t)
            Q_results.append(Q_t)
            R_results.append(R_t)
            L_results.append(L_t)
        if not return_component:
            return R_results, L_results
        else:
            return P_results, Q_results, R_results, L_results

    def unfolding_inference(self, input_low_img):
        R_results, L_results = self.unfolding(input_low_img, return_component=False)
        results = []
        for t in range(len(R_results)):
            if (t+1) in self.fusion_opts.fusion_layers:
                results.append(R_results[t])
        assert len(results) == len(self.fusion_opts.fusion_layers)
        return results, L_results[-1]

    def adjust_and_fusion(self, inter_R_list, L, ratio):
        High_L = self.adjust_model(l=L, alpha=ratio)
        R_enhance = None
        if self.fusion_model is not None:
            I_enhance, R_enhance = self.fusion_model(inter_R_list, High_L)
        else:
            assert len(inter_R_list) == 1
            I_enhance = inter_R_list[-1] * High_L
        return High_L, I_enhance, R_enhance

    def forward(self, input_low_img, input_high_img=None):
        if torch.cuda.is_available():
            input_low_img = input_low_img.cuda()
            if input_high_img is not None:
                input_high_img = input_high_img.cuda()
        with torch.no_grad():
            R_results, L = self.unfolding_inference(input_low_img=input_low_img)
            ratio = self.ratio_maker(L, input_high_img)
            High_L, I_enhance, R_enhance = self.adjust_and_fusion(inter_R_list=R_results, L=L, ratio=ratio)
        return I_enhance

    def process_images(self, low_dir, output_dir, high_dir=None):
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all low-light images
        low_images = sorted(glob.glob(os.path.join(low_dir, '*.png')))
        print(f"Found {len(low_images)} images to process")
        
        for low_path in tqdm(low_images, desc="Processing"):
            low_img = self.transform(Image.open(low_path).convert('RGB')).unsqueeze(0)
            
            # Get corresponding high image if available
            high_img = None
            if high_dir:
                file_name = os.path.basename(low_path)
                # Convert low*.png to normal*.png
                high_name = file_name.replace('low', 'normal')
                high_path = os.path.join(high_dir, high_name)
                if os.path.exists(high_path):
                    high_img = self.transform(Image.open(high_path).convert('RGB')).unsqueeze(0)
            
            # Inference
            with torch.no_grad():
                enhanced = self.forward(low_img, high_img)
            
            # Save output - keep original name with 'low' prefix for metric evaluation
            out_name = os.path.basename(low_path)
            out_path = os.path.join(output_dir, out_name)
            torchvision.utils.save_image(enhanced, out_path)


def main():
    parser = argparse.ArgumentParser(description='URetinex-Net++ inference using original pretrained models')
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--low_dir', type=str, required=True)
    parser.add_argument('--high_dir', type=str, default=None)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--ratio', type=float, default=5.0)
    
    # Model paths - default to original pretrained models
    base_path = '/home/yannayanna/projects/URetinex-Net-PLUS/pretrained_model'
    parser.add_argument('--decom_low_path', type=str, 
                       default=f'{base_path}/decom/decom_low_light.pth')
    parser.add_argument('--decom_high_path', type=str, 
                       default=f'{base_path}/decom/decom_high_light.pth')
    parser.add_argument('--pretrain_unfolding_model_path', type=str, 
                       default=f'{base_path}/unfolding/unfolding_model.pth')
    parser.add_argument('--fusion_model_A_path', type=str, 
                       default=f'{base_path}/fusion_enhance/fusion.pth')
    
    opts = parser.parse_args()
    
    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id
    
    print("=" * 60)
    print("URetinex-Net++ Inference (Original Pretrained Models)")
    print("=" * 60)
    print(f"Decom Low: {opts.decom_low_path}")
    print(f"Decom High: {opts.decom_high_path}")
    print(f"Unfolding: {opts.pretrain_unfolding_model_path}")
    print(f"Fusion: {opts.fusion_model_A_path}")
    print("=" * 60)
    
    model = URetinexInferenceOriginal(opts).cuda()
    model.eval()
    
    model.process_images(
        low_dir=opts.low_dir,
        output_dir=opts.output_dir,
        high_dir=opts.high_dir
    )
    
    print(f"\nDone! Results saved to: {opts.output_dir}")


if __name__ == "__main__":
    main()
