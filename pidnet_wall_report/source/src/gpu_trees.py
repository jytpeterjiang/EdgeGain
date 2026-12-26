"""在 GPU 上用 PyTorch 批量遍历 sklearn HistGradientBoostingRegressor 的树结构。

sklearn 原生 predict 只跑在 CPU。本模块直接读取已拟合模型的 _predictors 节点数组，
按层同步推进所有样本在 60 棵树中的节点位置，无需重训模型、无需安装新依赖。
dtype 默认 float64 以匹配 sklearn 的比较阈值（误差在 1e-15 量级，选点结果一致）。
"""
import numpy as np
import torch


class TorchTreeEnsemble:
    def __init__(self, models_dict, cols_map, device="cuda", dtype=torch.float64):
        self.device = device
        self.dtype = dtype
        self.models = {}
        for name, reg in models_dict.items():
            trees = [it[0].nodes for it in reg._predictors]
            max_nodes = max(len(n) for n in trees)
            max_depth = max(int(n["depth"].max()) for n in trees)
            shape = (len(trees), max_nodes)

            def pack(field, dtype_np, fill=0):
                out = np.full(shape, fill, dtype=dtype_np)
                for t, nodes in enumerate(trees):
                    m = len(nodes)
                    out[t, :m] = nodes[field][:m]
                return torch.tensor(out, device=device)

            self.models[name] = dict(
                cols=torch.tensor(cols_map[name], dtype=torch.long, device=device),
                feature=pack("feature_idx", np.int64),
                thresh=pack("num_threshold", np.float64).to(dtype),
                left=pack("left", np.int64),
                right=pack("right", np.int64),
                value=pack("value", np.float64).to(dtype),
                is_leaf=pack("is_leaf", np.uint8).bool(),
                max_depth=max_depth,
                t_count=len(trees),
                baseline=float(np.asarray(reg._baseline_prediction).ravel()[0]),
            )

    def predict_tensor(self, name, x_gpu):
        """返回 GPU 上的预测张量（函数内不做 D2H 同步）。"""
        m = self.models[name]
        xin = x_gpu[:, m["cols"]].to(self.dtype).contiguous()
        n = xin.shape[0]
        t_count = m["t_count"]
        row_idx = torch.arange(n, device=self.device)[:, None]
        t_idx = torch.arange(t_count, device=self.device)[None, :]
        pos = torch.zeros((n, t_count), dtype=torch.long, device=self.device)
        for _ in range(m["max_depth"]):
            leaf = m["is_leaf"][t_idx, pos]
            feat = m["feature"][t_idx, pos]
            thr = m["thresh"][t_idx, pos]
            val = xin[row_idx, feat]
            go_left = val <= thr
            nxt = torch.where(go_left, m["left"][t_idx, pos], m["right"][t_idx, pos])
            pos = torch.where(leaf, pos, nxt)
        return m["baseline"] + m["value"][t_idx, pos].sum(dim=1)

    def predict(self, name, x_gpu):
        return self.predict_tensor(name, x_gpu).cpu().numpy()
