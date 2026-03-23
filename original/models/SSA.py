# -*- coding: utf-8 -*-
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _hann_window(F_len: int, device, dtype):
    w = torch.hann_window(F_len, periodic=True, dtype=dtype, device=device)
    w = w / torch.linalg.vector_norm(w)
    return w


def _segment_indices(L: int, F_len: int, hop: Optional[int] = None) -> Tuple[torch.Tensor, int]:
    if hop is None:
        hop = max(1, F_len // 2)
    if L < F_len:
        return torch.tensor([0]), 1
    num = 1 + (L - F_len) // hop
    starts = torch.arange(0, num * hop, hop)
    return starts, hop

"""
1. 加载外部几何中心。
2. 计算每个样本与中心的距离，找到最近的中心。
3. 将样本特征对齐（投影）到该中心。
4. 训练时随机触发自检，打印中文日志确认逻辑正确。
"""
class SpectralStructureAlignment1d(nn.Module):
    def __init__(self, num_channels: int, F_len: int = 5,
                 momentum: float = 1e-2, eps: float = 1e-8,
                 hop: Optional[int] = None,
                 external_centers: Optional[torch.Tensor] = None):
        super().__init__()
        assert F_len >= 1, "F_len 必须 >= 1"
        self.C = num_channels
        self.F_len = int(F_len)
        self.eps = float(eps)
        self.hop = hop

        self._cached_window = None
        self._cached_window_key = (None, None)

        if external_centers is not None:
            # 注册外部中心 (K, D) 或 (K, C, Fr)
            self.register_buffer("cluster_centers", external_centers.clone().detach())
            self.use_external = True
            print(f"[SSAM] 已初始化外部几何中心，数量: {len(self.cluster_centers)}")
        else:
            # 回退模式
            self.register_buffer("running_spectral_consensus", torch.ones(self.C, (self.F_len // 2) + 1))
            self.use_external = False
            self.momentum = float(momentum)

    def _get_window(self, device, dtype):
        key = (device, dtype)
        if self._cached_window is None or self._cached_window_key != key:
            self._cached_window = _hann_window(self.F_len, device, dtype)
            self._cached_window_key = key
        return self._cached_window

    def _encode_spectral_structure(self, x: torch.Tensor) -> torch.Tensor:
        N, C, L = x.shape
        device, dtype = x.device, x.dtype
        F_len = self.F_len
        w = self._get_window(device, dtype)
        starts, hop = _segment_indices(L, F_len, self.hop)

        if starts.numel() == 1 and L < F_len:
            pad = F_len - L
            x_pad = F.pad(x, (0, pad))
        else:
            x_pad = x

        seg_list = []
        for s in starts.tolist():
            seg = x_pad[..., s:s + F_len]
            if seg.shape[-1] < F_len:
                seg = F.pad(seg, (0, F_len - seg.shape[-1]))
            seg = seg * w
            Xf = torch.fft.rfft(seg, n=F_len, dim=-1)
            P = (Xf.abs() ** 2)
            seg_list.append(P)

        P_stack = torch.stack(seg_list, dim=0)
        spectral_repr = P_stack.mean(dim=0)
        return spectral_repr

    def _build_consensus_spectrum(self, P_batch: torch.Tensor) -> torch.Tensor:
        return (P_batch.clamp_min(self.eps).sqrt().mean(dim=0)) ** 2

    @torch.no_grad()
    def _update_running_consensus(self, P_consensus: torch.Tensor):
        alpha = self.momentum
        run_s = self.running_spectral_consensus.clamp_min(self.eps).sqrt()
        cur_s = P_consensus.clamp_min(self.eps).sqrt()
        new_run = ((1.0 - alpha) * run_s + alpha * cur_s) ** 2
        self.running_spectral_consensus.copy_(new_run)

    def _transport_to_consensus(self, x_centered: torch.Tensor,
                                P_hat: torch.Tensor,
                                P_ref: torch.Tensor) -> torch.Tensor:
        N, C, L = x_centered.shape
        L_r = (L // 2) + 1

        # 维度自动适配 (广播)
        if P_ref.ndim == P_hat.ndim - 1:
            P_ref = P_ref.unsqueeze(0)

        H_welch = torch.sqrt(
            (P_ref.expand_as(P_hat).clamp_min(self.eps)) /
            P_hat.clamp_min(self.eps)
        )

        H = F.interpolate(
            H_welch,
            size=L_r,
            mode='linear',
            align_corners=True
        )

        Xf_full = torch.fft.rfft(x_centered, n=L, dim=-1)
        Yf = Xf_full * H
        y = torch.fft.irfft(Yf, n=L, dim=-1)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 3 and x.shape[1] == self.C, f"Input must be (N, {self.C}, L)"
        N, C, L = x.shape

        mu = x.mean(dim=-1, keepdim=True)
        x_centered = x - mu

        # 1. 计算当前样本的 PSD
        P_hat = self._encode_spectral_structure(x_centered)  # (N, C, Fr)

        P_ref = None

        if self.use_external:
            # === [核心逻辑] 寻找最近几何中心 ===
            centers = self.cluster_centers

            # 1. 维度还原: (K, 192) -> (K, 64, 3)
            if centers.dim() == 2:
                K, D = centers.shape
                Fr_expected = P_hat.shape[-1]
                if D == self.C * Fr_expected:
                    centers = centers.view(K, self.C, Fr_expected)
                else:
                    pass

            # 2. 计算距离: 样本 vs 中心
            flat_P = P_hat.view(N, -1)  # (N, D)
            flat_C = centers.view(centers.shape[0], -1)  # (K, D)

            # 欧氏距离矩阵 (N, K)
            dists = torch.cdist(flat_P, flat_C, p=2)

            # 3. 找到最近中心的索引
            closest_indices = torch.argmin(dists, dim=1)  # (N,)

            # 4. 取出对应的中心数据 -> (N, C, Fr)
            P_ref = centers[closest_indices]

            # =======================================================
            # [新增] 中文运行时自检：确认投影正确性 (1%概率触发)
            # =======================================================
            if self.training and torch.rand(1).item() < 0.01:
                with torch.no_grad():
                    print(f"\n>>> [SSAM 自检] 批次大小={N}")

                    # 1. 维度检查
                    if P_ref.shape == (N, self.C, P_hat.shape[-1]):
                        print(f">>> [通过] 投影目标维度正常: {P_ref.shape}")
                    else:
                        print(f"!!! [失败] 维度不匹配! 期望 {(N, self.C, P_hat.shape[-1])}, 实际 {P_ref.shape}")

                    # 2. 分配多样性检查 (是否“坍缩”到了某一个中心?)
                    u_ids, u_counts = torch.unique(closest_indices, return_counts=True)
                    print(f">>> [信息] 当前批次样本被分配到了 {len(u_ids)} 个不同的几何中心。")
                    print(
                        f"    具体分布 (中心ID: 样本数): {list(zip(u_ids[:5].cpu().numpy(), u_counts[:5].cpu().numpy()))} ...")

                    # 3. 数值一致性检查 (抽查第0个样本)
                    idx0 = 0
                    center_idx = closest_indices[idx0].item()
                    target_val = centers[center_idx]  # 从原始中心库里取
                    ref_val = P_ref[idx0]  # 从对齐目标里取

                    diff = (target_val - ref_val).abs().max().item()
                    if diff < 1e-6:
                        print(f">>> [通过] 数值验证成功 (样本0 正确指向了 中心{center_idx})。")
                    else:
                        print(f"!!! [失败] 数值不一致! 差异={diff}")
            # =======================================================

        elif self.training:
            # 无外部中心 -> 沿用 Batch 均值
            P_consensus = self._build_consensus_spectrum(P_hat)
            if self.running_spectral_consensus.shape[-1] != P_consensus.shape[-1]:
                self.running_spectral_consensus = torch.ones_like(P_consensus)
            self._update_running_consensus(P_consensus)
            P_ref = P_consensus

        else:
            # 测试时
            P_ref = self.running_spectral_consensus

        # 5. 执行对齐
        y = self._transport_to_consensus(x_centered, P_hat, P_ref)

        return y