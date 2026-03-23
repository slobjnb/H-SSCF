#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Cluster-Builder v4

/root/
    cluster_0/
        subjectA/
            a-0001.npy
            a-0002.npy
        subjectB/
    cluster_1/
    ...

每个 npy 文件形状为 (20,2,L)

功能：
1) 扫描每个 cluster_x 内所有 subject 的所有 npy
2) 直接计算 PSD
3) 连接所有特征后做 KMeans
4) 输出 ours-K_centers.npy + ours-K_map.json




python 计算几何中心.py \
    --data_root /fdata/lijinyang/D11_K_08 \
    --datasets cluster_0 cluster_1 cluster_2 cluster_3 cluster_4 cluster_5 cluster_6 cluster_7 \
    --n_clusters 8 \
    --output_dir ./clusters_D11_K8 \
    --prefix ours-8 \
    --num_cores 64




python cluster_builder_v3.py \
    --data_root /data/lijinyang/PSG_ALL_DATA/D11_K_08 \
    --datasets cluster_0 cluster_1 cluster_2 cluster_3 cluster_4 cluster_5 cluster_6 cluster_7 \
    --n_clusters 8 \
    --output_dir ./clusters_D11_K8 \
    --prefix ours-8



"""
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Cluster-Builder v4 
-----------------------------------
支持如下结构：

/root/
    cluster_0/
        subjectA/
            a-0001.npy
            a-0002.npy
        subjectB/
    cluster_1/
    ...

每个 .npy 文件为 (20,2,L)

功能：
1) 扫描所有 cluster_X 内 subject/ 文件
2) 读取每个 npy → 计算 PSD
3) 聚类 → 生成几何中心
4) 输出 ours-K_centers.npy + ours-K_map.json
"""

import os
import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans


# ================================================================
# PSD 计算
# ================================================================
def compute_psd(x, F_len=256, device="cuda"):
    """
    x: torch tensor, shape (20,2,L)
    return: PSD feature, shape (C * F,)
    """
    x = x.to(device)
    x = x - x.mean(dim=-1, keepdim=True)

    w = torch.hann_window(F_len, periodic=True, device=device).reshape(1, 1, -1)

    T, C, L = x.shape
    if L < F_len:
        x = F.pad(x, (0, F_len - L))
        L = F_len

    hop = F_len // 2
    starts = torch.arange(0, L - F_len + 1, hop, device=device)

    segs = []
    for s in starts:
        seg = x[..., s:s+F_len] * w
        P = torch.fft.rfft(seg, dim=-1).abs() ** 2
        segs.append(P)

    P = torch.stack(segs).mean(dim=0)   # (20,2,F)
    P = P.mean(dim=0)                    # (2,F)

    return P.reshape(-1).detach().cpu().numpy().astype(np.float32)


# ================================================================
# 扫描 cluster_X 提取 PSD
# ================================================================
def extract_cluster_psd(cluster_dir):
    """
    cluster_dir: /data/.../D11_K_08/cluster_0
    """
    features = []

    subjects = sorted(os.listdir(cluster_dir))
    subjects = [s for s in subjects if os.path.isdir(os.path.join(cluster_dir, s))]

    print(f"\n[Info] Scan cluster: {cluster_dir}")
    print(f"[Info] Subjects = {len(subjects)}")

    for sub in subjects:
        sub_dir = os.path.join(cluster_dir, sub)
        npys = sorted([f for f in os.listdir(sub_dir) if f.endswith(".npy")])

        for nf in npys:
            path = os.path.join(sub_dir, nf)
            try:
                arr = np.load(path)  # (20,2,L)
                x = torch.from_numpy(arr).float()
                feat = compute_psd(x)
                features.append(feat)
            except Exception as e:
                print(f"[WARN] Skip {path}, error={e}")

    return np.array(features, dtype=np.float32)


# ================================================================
# 主程序
# ================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True,
                        help="例如: /data/.../D11_K_08")
    parser.add_argument("--datasets", type=str, nargs="+", required=True,
                        help="例如: cluster_0 cluster_1 ...")
    parser.add_argument("--n_clusters", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default="./cluster_output")
    parser.add_argument("--prefix", type=str, default="ours-8")
    parser.add_argument("--num_cores", type=int, default=180,
                        help="CPU 核心数量（推荐总核数的 2/3）")
    args = parser.parse_args()

    # 设置 CPU 多线程
    os.environ["OMP_NUM_THREADS"] = str(args.num_cores)
    os.environ["MKL_NUM_THREADS"] = str(args.num_cores)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.num_cores)
    os.environ["NUMEXPR_NUM_THREADS"] = str(args.num_cores)

    print(f"[Info] CPU Threads = {args.num_cores}")

    # ================================================================
    # 扫描所有 cluster_X
    # ================================================================
    all_features = []

    for ds in args.datasets:
        cluster_path = os.path.join(args.data_root, ds)
        feats = extract_cluster_psd(cluster_path)

        if feats.shape[0] == 0:
            print(f"[ERROR] No samples found in {cluster_path}")

        all_features.append(feats)

    X = np.concatenate(all_features, axis=0).astype(np.float32)

    print(f"\n[Info] Total samples = {X.shape[0]}")
    print(f"[Info] Feature dim   = {X.shape[1]}")

    # ================================================================
    # 聚类
    # ================================================================
    print(f"[Info] Run MiniBatchKMeans (K={args.n_clusters}) ...")
    kmeans = MiniBatchKMeans(
        n_clusters=args.n_clusters,
        batch_size=4096,
        n_init=10,
        max_iter=300,
        random_state=42
    )
    kmeans.fit(X)

    centers = kmeans.cluster_centers_.astype(np.float32)

    # ================================================================
    # 保存输出格式
    # ================================================================
    os.makedirs(args.output_dir, exist_ok=True)

    centers_path = os.path.join(args.output_dir, f"{args.prefix}_centers.npy")
    np.save(centers_path, centers)

    meta = {
        "datasets": args.datasets,
        "n_clusters": args.n_clusters,
        "feature_dim": int(X.shape[1]),
        "center_shape": list(centers.shape),
        "description": "Cluster centers computed from cluster_X datasets"
    }

    json_path = os.path.join(args.output_dir, f"{args.prefix}_map.json")
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("\n===================== DONE =====================")
    print(f"[Saved] {centers_path}")
    print(f"[Saved] {json_path}")
    print("================================================")


if __name__ == "__main__":
    main()
