import torch
import torch.nn as nn
import torch.nn.functional as F


class CFEModule(nn.Module):
    def __init__(self, in_channels=256):
        """
        Context-Aware Feature Enrichment module
        :param in_channels: The number of channels D of the input Mid-level features (mid-level features) is 256 by default
        """
        super(CFEModule, self).__init__()
        self.in_channels = in_channels

        # Input channels: D (F^q) + D (F^P) + 3 (3 scales prior masks) = 2D + 3
        self.conv_q = nn.Sequential(
            nn.Conv2d(in_channels * 2 + 3, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        # Input channel: D (F^s) + D (F^P) = 2D
        self.conv_s = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, F_s, F_q, prior_masks, M_s):
        """
        :param F_s: Support Mid-level feature [B, C, H, W]
        :param F_q: Query Mid-level feature [B, C, H, W]
        :param prior_masks: A list of Query prior masks with 3 scales (from HPG)
        :param M_s: Support mask Original image [B, 1, H0, W0]
        :return: F_s_tilde, F_q_tilde (enriched features)
        """
        B, C, H, W = F_s.shape

        # Interpolate the Support Mask to the same size as the Mid-level feature
        M_s_resized = F.interpolate(M_s, size=(H, W), mode='nearest')

        # Calculate the prototype P of the Support class (Masked Average Pooling)
        masked_F_s = F_s * M_s_resized
        # Sum up in the spatial dimensions (H, W), and then divide by the area of the mask in space
        sum_features = masked_F_s.sum(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]
        sum_mask = M_s_resized.sum(dim=(2, 3), keepdim=True) + 1e-8  # [B, 1, 1, 1]
        P = sum_features / sum_mask  # [B, C, 1, 1]

        # Expand the spatial dimension of P to be the same as F_s and F_q to obtain F^P
        F_P = P.expand_as(F_s)  # [B, C, H, W]

        # Prepare multi-scale Prior Masks (upsampling/downsampling to the current H, W is required)
        resized_prior_masks = []
        for mask in prior_masks:
            if mask.shape[2:] != (H, W):
                resized_mask = F.interpolate(mask, size=(H, W), mode='bilinear', align_corners=False)
            else:
                resized_mask = mask
            resized_prior_masks.append(resized_mask)

        # Concatenate three [B, 1, H, W] masks in the channel dimension to form [B, 3, H, W]
        multi_scale_masks_cat = torch.cat(resized_prior_masks, dim=1)

        # Enrich the Query feature F^q_tilde
        cat_q = torch.cat([F_q, F_P, multi_scale_masks_cat], dim=1)
        F_q_tilde = self.conv_q(cat_q)  # [B, C, H, W]

        # Enrich the Support feature F^s_tilde
        cat_s = torch.cat([F_s, F_P], dim=1)
        F_s_tilde = self.conv_s(cat_s)  # [B, C, H, W]

        return F_s_tilde, F_q_tilde


