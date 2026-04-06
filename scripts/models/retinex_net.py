#!/usr/bin/env python3
"""
Retinex-Net (URetinex-Net++) Wrapper for LLIE Benchmark

URetinex-Net++ is a deep learning method based on Retinex theory.
Reference: Wu et al., "URetinex-Net: Retinex-based Deep Unfolding Network 
           for Low-light Image Enhancement", CVPR 2022

This wrapper allows using URetinex-Net++ as a baseline in the benchmark.
"""

import os
import sys
import argparse
import torch
import torchvision.transforms as transforms
from PIL import Image
import glob
from pathlib import Path

# Add URetinex-Net-PLUS to path
URETINEX_PATH = Path('/home/yannayanna/projects/URetinex-Net-PLUS')
sys.path.insert(0, str(URETINEX_PATH))

from utils import load_decom, load_AdjustFusion, load_unfolding
from network.Math_Module import P, Q


class RetinexNetInference:
    """
    Wrapper for URetinex-Net++ inference.
    """
    def __init__(self, ratio=5.0, device='cuda'):
        self.device = device
        self.ratio = ratio
        
        # Model paths
        self.decom_low_path = URETINEX_PATH / 'pretrained_model/decom/decom_low_light.pth'
        self.decom_high_path = URETINEX_PATH / 'pretrained_model/decom/decom_high_light.pth'
        self.unfolding_path = URETINEX_PATH / 'pretrained_model/unfolding/unfolding_model.pth'
        self.fusion_path = URETINEX_PATH / 'pretrained_model/fusion_enhance/fusion.pth'
        
        # Build opts object for loading
        class Opts:
            pass
        
        self.opts = Opts()
        self.opts.Decom_model_low_path = str(self.decom_low_path)
        self.opts.Decom_model_high_path = str(self.decom_high_path)
        self.opts.pretrain_unfolding_model_path = str(self.unfolding_path)
        self.opts.fusion_model_A_path = str(self.fusion_path)
        self.opts.ratio = ratio
        
        # Load models
        self._load_models()
        
        self.transform = transforms.Compose([transforms.ToTensor()])
        
    def _load_models(self):
        """Load all sub-models."""
        # Initialize P and Q first
        self.P = P()
        self.Q = Q()
        
        # Load unfolding model
        self.unfolding_opts, self.model_R, self.model_L = load_unfolding(self.opts)
        
        # Load adjustment and fusion model
        self.fusion_opts, self.adjust_model, self.fusion_model = load_AdjustFusion(self.opts)
        
        # Override decom paths in fusion_opts with correct paths
        self.fusion_opts.Decom_model_low_path = str(self.decom_low_path)
        self.fusion_opts.Decom_model_high_path = str(self.decom_high_path)
        
        # Load decomposition model
        self.model_Decom_low, self.model_Decom_high = load_decom(self.fusion_opts)
        
        # Move to device
        if torch.cuda.is_available():
            self.model_R = self.model_R.cuda()
            self.model_L = self.model_L.cuda()
            self.adjust_model = self.adjust_model.cuda()
            if self.fusion_model is not None:
                self.fusion_model = self.fusion_model.cuda()
            self.model_Decom_low = self.model_Decom_low.cuda()
            if self.model_Decom_high is not None:
                self.model_Decom_high = self.model_Decom_high.cuda()
            self.P = self.P.cuda()
            self.Q = self.Q.cuda()
    
    def unfolding_inference(self, input_low_img):
        """Run unfolding to get R and L."""
        P_out, Q_out = None, None
        R_results, L_results = [], []
        
        for t in range(self.unfolding_opts.round):
            if t == 0:
                P_out, Q_out = self.model_Decom_low(input_low_img)
            else:
                w_p = self.unfolding_opts.gamma + self.unfolding_opts.Roffset * t
                w_q = self.unfolding_opts.lamda + self.unfolding_opts.Loffset * t
                P_out = self.P(I=input_low_img, Q=Q_out, R=R_out, gamma=w_p)
                Q_out = self.Q(I=input_low_img, P=P_out, L=L_out, lamda=w_q)
            
            R_out = self.model_R(r=P_out, l=Q_out)
            L_out = self.model_L(l=Q_out)
            R_results.append(R_out)
            L_results.append(L_out)
        
        # Get fusion layers
        results = []
        for t in range(len(R_results)):
            if (t+1) in self.fusion_opts.fusion_layers:
                results.append(R_results[t])
        
        return results, L_results[-1]
    
    def adjust_and_fusion(self, inter_R_list, L, ratio):
        """Adjust illumination and fuse."""
        High_L = self.adjust_model(l=L, alpha=ratio)
        
        if self.fusion_model is not None:
            I_enhance, R_enhance = self.fusion_model(inter_R_list, High_L)
        else:
            I_enhance = inter_R_list[-1] * High_L
        
        return I_enhance
    
    @torch.no_grad()
    def enhance(self, img_tensor):
        """
        Enhance a single image.
        
        Args:
            img_tensor: [1, 3, H, W] tensor, values in [0, 1]
            
        Returns:
            Enhanced image tensor [1, 3, H, W]
        """
        if torch.cuda.is_available():
            img_tensor = img_tensor.cuda()
        
        # Unfolding
        R_results, L = self.unfolding_inference(img_tensor)
        
        # Make ratio map
        ratio = torch.ones(L.shape).cuda() * self.ratio
        
        # Adjust and fusion
        enhanced = self.adjust_and_fusion(R_results, L, ratio)
        
        return enhanced.clamp(0, 1)
    
    def process_image(self, img_path, output_path):
        """Process a single image file."""
        # Load image
        img = Image.open(img_path).convert('RGB')
        img_tensor = self.transform(img).unsqueeze(0)
        
        # Enhance
        enhanced = self.enhance(img_tensor)
        
        # Save
        import torchvision
        torchvision.utils.save_image(enhanced, output_path)


def main():
    parser = argparse.ArgumentParser(description='Retinex-Net (URetinex-Net++) Inference')
    parser.add_argument('--list', type=str, required=True, help='Path to test image list')
    parser.add_argument('--out', type=str, required=True, help='Output directory')
    parser.add_argument('--ratio', type=float, default=5.0, help='Enhancement ratio (default: 5.0)')
    parser.add_argument('--gpu', type=str, default='0', help='GPU id')
    args = parser.parse_args()
    
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    
    # Create output dir
    os.makedirs(args.out, exist_ok=True)
    
    # Load model
    print(f"Loading Retinex-Net (URetinex-Net++) with ratio={args.ratio}...")
    model = RetinexNetInference(ratio=args.ratio)
    
    # Read image list
    with open(args.list, 'r') as f:
        lines = f.readlines()
    
    # Process images
    print(f"Processing {len(lines)} images...")
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 1:
            img_path = parts[0]
            img_name = os.path.basename(img_path)
            out_path = os.path.join(args.out, img_name)
            
            try:
                model.process_image(img_path, out_path)
                print(f"  {img_name} -> {out_path}")
            except Exception as e:
                print(f"  [ERROR] {img_name}: {e}")
    
    print(f"\nDone! Results saved to {args.out}")


if __name__ == '__main__':
    main()
