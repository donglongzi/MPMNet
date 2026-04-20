import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedAttention(nn.Module):
    def __init__(self, channels):
        """
        Mask Attention Mechanism
        """
        super(MaskedAttention, self).__init__()

        self.phi = nn.Linear(channels, channels, bias=False)

    def forward(self, F_feat, P_proxy, mask):
        """
        :param F_feat:  [B, C, H, W]
        :param P_proxy:  [B, 1, C]
        :param mask: [B, 1, H, W]
        :return: [B, 1, C]
        """
        B, C, H, W = F_feat.shape
        N = H * W

        #  [B, C, H, W] -> [B, N, C]
        F_flat = F_feat.view(B, C, -1).transpose(1, 2)

        F_proj = self.phi(F_flat)  # [B, N, C]

        F_norm = F.normalize(F_flat, p=2, dim=-1)  # [B, N, C]
        P_norm = F.normalize(P_proxy, p=2, dim=-1)  # [B, 1, C]

        A = torch.bmm(F_norm, P_norm.transpose(1, 2))

        mask_flat = mask.view(B, N, 1)
        attention_mask = torch.where(
            mask_flat >= 0.5,
            torch.zeros_like(mask_flat),
            torch.full_like(mask_flat, -1e9)  # 用 -1e9 模拟 -\infty 防止 softmax 出现 NaN
        )

        masked_A = A + attention_mask

        attn_weights = F.softmax(masked_A, dim=1)  # [B, N, 1]

        output = torch.bmm(attn_weights.transpose(1, 2), F_proj)

        return output


class ProxyMiningBlock(nn.Module):
    def __init__(self, channels):
        """
        Proxy Mining Block (PMB)
        """
        super(ProxyMiningBlock, self).__init__()

        self.attn_s = MaskedAttention(channels)
        self.attn_q = MaskedAttention(channels)

        self.mlp = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels)
        )

    def forward(self, F_s, F_q, P_prev, M_s, M_q_prior):

        H_s = self.attn_s(F_s, P_prev, M_s)
        H_q = self.attn_q(F_q, P_prev, M_q_prior)

        # Integration and Update
        P_fused = P_prev + H_s + H_q
        P_new = P_fused + self.mlp(P_fused)

        return P_new


class MPMModule(nn.Module):
    def __init__(self, channels=256, scales=3):

        super(MPMModule, self).__init__()
        self.channels = channels
        self.scales = scales

        self.P0 = nn.Parameter(torch.randn(1, 1, channels))

        # PMB
        self.pmb_blocks = nn.ModuleList([ProxyMiningBlock(channels) for _ in range(scales)])

    def forward(self, F_s_tilde, F_q_tilde, prior_masks, M_s):

        B, C, H, W = F_s_tilde.shape

        multi_scale_F_s = [F_s_tilde]
        multi_scale_F_q = [F_q_tilde]
        multi_scale_M_s = [F.interpolate(M_s, size=(H, W), mode='nearest')]

        for i in range(1, self.scales):
            scale_factor = 2 ** i
            size = (H // scale_factor, W // scale_factor)

            multi_scale_F_s.append(F.adaptive_avg_pool2d(F_s_tilde, size))
            multi_scale_F_q.append(F.adaptive_avg_pool2d(F_q_tilde, size))
            multi_scale_M_s.append(F.interpolate(M_s, size=size, mode='nearest'))

        proxies = []

        curr_P = self.P0.expand(B, 1, self.channels)

        # Update Proxy
        for i in range(self.scales):
            target_size = multi_scale_F_q[i].shape[2:]
            curr_prior_mask = prior_masks[i]

            if curr_prior_mask.shape[2:] != target_size:
                curr_prior_mask = F.interpolate(
                    curr_prior_mask,
                    size=target_size,
                    mode='bilinear',
                    align_corners=False
                )
            # ========================================

            curr_P = self.pmb_blocks[i](
                multi_scale_F_s[i],
                multi_scale_F_q[i],
                curr_P,
                multi_scale_M_s[i],
                curr_prior_mask
            )
            proxies.append(curr_P)

        return proxies

