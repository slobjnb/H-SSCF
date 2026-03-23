import torch
from torch.utils.data import Dataset, DataLoader
import torch.utils.data.distributed as dist_utils
import torch.distributed as dist
import numpy as np
import os
import random
from types import SimpleNamespace
from pathlib import Path
from collections import OrderedDict

# 尝试导入工具函数
try:
    from utils.util import to_tensor
except ImportError:
    def to_tensor(array):
        return torch.from_numpy(np.array(array)).float()


class LRUFileCache:
    """简单的 LRU 缓存"""

    def __init__(self, capacity=128):
        self.cache = OrderedDict()
        self.capacity = capacity

    def get(self, path):
        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path]
        return None

    def put(self, path, item):
        if path in self.cache:
            self.cache.move_to_end(path)
        self.cache[path] = item
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)


class CustomDataset(Dataset):
    def __init__(self, seqs_labels_path_pair):
        super(CustomDataset, self).__init__()
        # 注意：这里的 file_list 必须在所有 Rank 上顺序一致，依赖于 LoadDataset 中的 sort
        self.file_list = seqs_labels_path_pair
        self.samples_map = []
        self.file_cache = LRUFileCache(capacity=64)

        # 默认形状，用于 Dummy Data (防止死锁)
        self.default_seq_shape = (20, 2, 3000)

        # === DDP 同步机制 ===
        # 1. 仅 Rank 0 扫描文件构建索引
        # 2. 将索引广播给所有 Rank
        is_master = (not dist.is_initialized()) or (dist.get_rank() == 0)
        broadcast_data = [None, None]  # [samples_map, default_seq_shape]

        if is_master:
            print(f"[信息] (主进程) 正在扫描 {len(self.file_list)} 个文件以构建索引...")
            local_map = []
            local_shape = self.default_seq_shape
            valid_count = 0

            for file_idx, (seq_path, label_path, _) in enumerate(self.file_list):
                try:
                    # 使用 mmap_mode='r' 快速读取头信息
                    data_ref = np.load(seq_path, mmap_mode='r')
                    label_ref = np.load(label_path, mmap_mode='r')

                    # 更新默认形状 (取第一个成功的)
                    if valid_count == 0 and data_ref.ndim >= 2:
                        if data_ref.ndim == 3:
                            local_shape = data_ref.shape
                        elif data_ref.ndim == 4:
                            local_shape = data_ref.shape[1:]

                    if data_ref.ndim == 3:
                        # 过滤 label=5 (未知/伪影)
                        if not np.any(label_ref == 5):
                            local_map.append((file_idx, -1))
                            valid_count += 1
                    else:
                        num_samples = data_ref.shape[0]
                        for inner_idx in range(num_samples):
                            if not np.any(label_ref[inner_idx] == 5):
                                local_map.append((file_idx, inner_idx))
                                valid_count += 1
                except Exception as e:
                    print(f"[警告] 文件扫描失败 (将被跳过): {seq_path}, 错误: {e}")

            print(f"[信息] 索引构建完成。有效样本数: {len(local_map)}")
            broadcast_data = [local_map, local_shape]

        # === 广播索引 ===
        if dist.is_initialized():
            # 这里可能会花费几秒钟
            dist.broadcast_object_list(broadcast_data, src=0)

        self.samples_map = broadcast_data[0]
        self.default_seq_shape = broadcast_data[1]

    def __len__(self):
        return len(self.samples_map)

    def _get_mmap(self, path):
        memmap = self.file_cache.get(path)
        if memmap is None:
            try:
                memmap = np.load(path, mmap_mode='r')
                self.file_cache.put(path, memmap)
            except Exception as e:
                return None
        return memmap

    def __getitem__(self, idx):
        file_idx, inner_idx = self.samples_map[idx]
        seq_path, label_path, subject_id = self.file_list[file_idx]

        try:
            data_mmap = self._get_mmap(seq_path)
            label_mmap = self._get_mmap(label_path)

            if data_mmap is None or label_mmap is None:
                raise IOError(f"Failed to load mmap for {seq_path}")

            if inner_idx == -1:
                seq = data_mmap.copy()
                label = label_mmap.copy()
            else:
                seq = data_mmap[inner_idx].copy()
                label = label_mmap[inner_idx].copy()

            seq = seq.astype(np.float32)
            label = label.astype(np.int64)

            return seq, label, subject_id

        except Exception as e:
            # === DDP 兜底机制 ===
            if dist.is_initialized() and dist.get_rank() == 0:
                print(f"[DDP 异常] Rank {dist.get_rank()} 无法读取样本 {idx}。返回 Dummy Data。错误: {e}")

            dummy_seq = np.zeros(self.default_seq_shape, dtype=np.float32)
            dummy_label = np.zeros((self.default_seq_shape[0],), dtype=np.int64)
            return dummy_seq, dummy_label, subject_id

    def collate(self, batch):
        batch = [item for item in batch if item[0] is not None]
        if not batch: return None, None, None
        x_tensor = torch.stack([torch.from_numpy(x[0]) for x in batch]).float()
        y_tensor = torch.stack([torch.from_numpy(x[1]) for x in batch]).long()
        z_tensor = torch.tensor([x[2] for x in batch]).long()
        return x_tensor, y_tensor, z_tensor


class LoadDataset(object):
    def __init__(self, params: SimpleNamespace):
        self.params = params
        # 扩展的数据集映射表
        self.datasets_map = {
            'sleep-edfx': 0, 'ISRUC': 1, 'SHHS1': 2, 'P2018': 3, 'HMC': 4,
            'ABC': 5, 'CCSHS': 6, 'CFS': 7, 'MROS1': 8, 'MROS2': 9
        }

        # 限制参数
        self.max_subjects_per_dataset = getattr(params, 'max_subjects_per_dataset', {})
        self.prefetch_factor = getattr(params, 'prefetch_factor', 2)
        self.persistent_workers = True
        self.datasets_dir = getattr(params, 'datasets_dir', './data')

        # === 核心配置 ===
        # 1. 独立测试集 (Independent Test)
        self.independent_test_dir = getattr(params, 'independent_test_dir', self.datasets_dir)
        self.independent_test_names = getattr(params, 'independent_test_names', [])

        # 2. 目标域 (LODO用)
        self.target_domains = getattr(params, 'target_domains', 'sleep-edfx')
        target_domains_list = self.target_domains.split(',') if isinstance(self.target_domains, str) else [
            self.target_domains]

        # 3. 【新增】辅助数据集配置 (Auxiliary Datasets)
        # 这些数据集将只用于训练，不参与 Source 的 Val 划分，也不参与 Test
        self.aux_dataset_names = getattr(params, 'aux_dataset_names', [])

        # 过滤掉不在 datasets_map 里的数据集，防止报错 (作为基础验证)
        valid_domains = [d for d in self.datasets_map.keys()]

        # === 构建路径 ===

        # A. Target (LODO 测试目标)
        self.targets_dirs = [f'{self.datasets_dir}/{item}' for item in valid_domains if item in target_domains_list]

        self.source_dirs = [f'{self.datasets_dir}/{item}' for item in valid_domains
                            if item not in target_domains_list
                            and item not in self.independent_test_names
                            and item not in self.aux_dataset_names]

        # C. Aux (辅助数据集)
        self.aux_dirs = []
        for name in self.aux_dataset_names:
            # 优先查找 dataset_dir 下的路径
            path = Path(self.datasets_dir) / name
            if path.exists():
                self.aux_dirs.append(str(path))

        # D. 独立测试集路径
        self.indep_test_paths = []
        for name in self.independent_test_names:
            path = Path(self.independent_test_dir) / name
            if path.exists():
                self.indep_test_paths.append(str(path))
            else:
                # 尝试在 datasets_dir 找
                path2 = Path(self.datasets_dir) / name
                if path2.exists():
                    self.indep_test_paths.append(str(path2))

        self.extra_test_ratio = getattr(params, 'extra_test_ratio', 0.0)

    def _make_loader(self, dataset, shuffle, loader_args):
        if dataset is None or len(dataset) == 0:
            return None
        if dist.is_initialized():
            sampler = dist_utils.DistributedSampler(dataset, shuffle=shuffle)
            return DataLoader(dataset, collate_fn=dataset.collate, shuffle=False,
                              sampler=sampler, **loader_args)
        else:
            return DataLoader(dataset, collate_fn=dataset.collate, shuffle=shuffle, **loader_args)

    def get_data_loader(self):
        default_workers = max(4, os.cpu_count() // 4)
        num_workers = getattr(self.params, 'num_workers', default_workers)

        if dist.is_initialized():
            num_workers = min(num_workers, 8)

        batch_size = getattr(self.params, 'batch_size', 32)
        loader_args = {
            'batch_size': batch_size,
            'num_workers': num_workers,
            'pin_memory': True,
            'prefetch_factor': self.prefetch_factor if num_workers > 0 else None,
            'persistent_workers': self.persistent_workers if num_workers > 0 else False,
        }

        is_master = (not dist.is_initialized()) or (dist.get_rank() == 0)

        # === 1. 加载数据 ===

        # A. 源域数据 (Source) -> 将用于 Train/Val 切分
        source_pairs, next_sid = self.load_path(self.source_dirs, 0)

        # B. 目标域数据 (Target) -> 用于测试
        target_pairs, next_sid = self.load_path(self.targets_dirs, next_sid)

        # C. 【新增】辅助数据集 (Aux) -> 仅用于训练
        aux_pairs, next_sid = self.load_path(self.aux_dirs, next_sid)

        # D. 独立测试集数据 (Indep)
        indep_pairs, next_sid = self.load_path(self.indep_test_paths, next_sid)

        if is_master:
            print(f"[数据集统计] 源域: {len(source_pairs)}, {len(aux_pairs)}, "
                  f" {len(target_pairs)},{len(indep_pairs)}")

        # === 2. 分配数据池 ===

        # 待切分的训练池 (Source)
        train_pool_source = list(source_pairs)
        # 最终测试集
        final_test_pairs = list(target_pairs)

        # 处理独立测试集的混合
        if indep_pairs:
            if self.extra_test_ratio > 0.0:
                # 按照比例混合到训练集
                random.seed(443)  # 固定种子保证一致性
                random.shuffle(indep_pairs)

                num_mix = int(len(indep_pairs) * self.extra_test_ratio)
                mix_part = indep_pairs[:num_mix]
                test_part = indep_pairs[num_mix:]

                if is_master:
                    print(f"{self.extra_test_ratio}"
                          f"{len(mix_part)}, {len(test_part)}")

                train_pool_source.extend(mix_part)
                # 剩余部分加入到最终测试集
                final_test_pairs.extend(test_part)
            else:
                # 如果 ratio=0，则全部作为测试集
                final_test_pairs.extend(indep_pairs)

        # 检查是否有数据
        if not train_pool_source and not aux_pairs:
            return {}, -1

        # === 3. 划分训练/验证 ===

        # 仅对 (Source + Mixed Indep) 进行划分，产生 Val
        # 注意：我们不希望 aux_pairs 进入 Val
        train_pairs_from_source, val_pairs = self.split_dataset(train_pool_source)

        # === 4. 合并最终训练集 ===
        # Final Train = Source的部分 + Aux的全量
        final_train_pairs = train_pairs_from_source + aux_pairs

        if is_master:
            print(f"[Split结果] 最终训练集: {len(final_train_pairs)} "
                  f"({len(train_pairs_from_source)} + {len(aux_pairs)}) | "
                  f"验证集: {len(val_pairs)}")

        return {
            'train': self._make_loader(CustomDataset(final_train_pairs), True, loader_args),
            'val': self._make_loader(CustomDataset(val_pairs), False, loader_args),
            'test': self._make_loader(CustomDataset(final_test_pairs), False, loader_args),
        }, -1

    def load_path(self, domains_dirs, start_subject_id):
        all_pairs = []
        current_subject_id = start_subject_id

        for dataset_dir in domains_dirs:
            dataset_name = Path(dataset_dir).name
            dataset_pairs = []

            # 分配 Domain ID
            if dataset_name in self.datasets_map:
                subject_id = self.datasets_map[dataset_name]
                # 确保 next ID 不会冲突
                current_subject_id = max(current_subject_id, max(self.datasets_map.values()) + 1)
            else:
                # 如果是 map 里没有的新数据集，自动分配 ID
                subject_id = current_subject_id
                current_subject_id += 1

            if not os.path.exists(dataset_dir): continue

            # 递归扫描
            for root, dirs, _ in os.walk(dataset_dir):
                if 'seq' in dirs and 'labels' in dirs:
                    seq_base = os.path.join(root, 'seq')
                    label_base = os.path.join(root, 'labels')
                    for sub_root, _, files in os.walk(seq_base):
                        for f in sorted(files):
                            if f.endswith('.npy'):
                                seq_path = os.path.join(sub_root, f)
                                rel_path = os.path.relpath(seq_path, seq_base)
                                label_path = os.path.join(label_base, rel_path)
                                if os.path.exists(label_path):
                                    dataset_pairs.append((seq_path, label_path, subject_id))

            # 【核心修复】：必须对文件列表进行排序！
            dataset_pairs.sort(key=lambda x: x[0])

            # === 核心逻辑: 按数据集名称限制数量 ===
            limit = None
            if self.max_subjects_per_dataset:
                # 优先匹配全名
                if dataset_name in self.max_subjects_per_dataset:
                    limit = self.max_subjects_per_dataset[dataset_name]
                else:
                    # 模糊匹配 (例如 'SHHS1' 匹配 '/path/to/SHHS1')
                    for k, v in self.max_subjects_per_dataset.items():
                        if k in dataset_name:
                            limit = v
                            break

            if limit is not None and len(dataset_pairs) > limit:
                # 这里假设 1个文件 = 1个Subject
                dataset_pairs = dataset_pairs[:limit]

            all_pairs.extend(dataset_pairs)

        return all_pairs, current_subject_id

    def split_dataset(self, source_domain_pairs, val_ratio=0.2, seed=443):
        if seed is not None: random.seed(seed)
        shuffled = source_domain_pairs[:]
        random.shuffle(shuffled)
        split = int(len(shuffled) * (1 - val_ratio))
        return shuffled[:split], shuffled[split:]