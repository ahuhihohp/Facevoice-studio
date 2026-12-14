"""Bộ chạy ONNX tối giản bằng PyTorch (không cần torchvision/onnx2torch).

Minimal ONNX interpreter on PyTorch, enough for inswapper_128, so the model can run on the
Apple GPU (MPS). Supported ops: Cast Mul Add Sub Div Sqrt Constant Unsqueeze Slice ReduceMean
Conv Pad Gemm LeakyRelu Relu Resize Tanh.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

_DT = {1: torch.float32, 10: torch.float16, 6: torch.int32, 7: torch.int64, 11: torch.float64}


def _attrs(node):
    from onnx import helper
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


class OnnxTorch:
    def __init__(self, model_path: str, device: str = "cpu"):
        import onnx
        from onnx import numpy_helper
        m = onnx.load(str(model_path))
        self.device = torch.device(device)
        self.consts: dict[str, torch.Tensor] = {}
        self.host: dict[str, np.ndarray] = {}   # giá trị nhỏ cần trên CPU (shape, slice…) / small host-side values
        for init in m.graph.initializer:
            arr = numpy_helper.to_array(init)
            self.host[init.name] = arr
            self.consts[init.name] = torch.from_numpy(arr.copy()).to(self.device)
        self.nodes = []
        np_dt = {1: np.float32, 10: np.float16, 6: np.int32, 7: np.int64, 11: np.float64}
        for n in m.graph.node:
            a = _attrs(n)
            if n.op_type == "Constant":
                arr = numpy_helper.to_array(a["value"])
                self.host[n.output[0]] = arr
                self.consts[n.output[0]] = torch.from_numpy(np.array(arr)).to(self.device)
                continue
            if n.op_type == "Cast" and n.input[0] in self.host:  # hằng số qua Cast / constant folded through Cast
                arr = np.asarray(self.host[n.input[0]]).astype(np_dt[a["to"]])
                self.host[n.output[0]] = arr
                self.consts[n.output[0]] = torch.from_numpy(np.array(arr)).to(self.device)
                continue
            self.nodes.append((n.op_type, list(n.input), list(n.output), a))
        self.inputs = [i.name for i in m.graph.input if i.name not in self.consts]
        self.output = m.graph.output[0].name

    def _h(self, name):
        """Giá trị nhỏ dạng numpy (trục, chỉ số…). / small host value."""
        if name in self.host:
            return self.host[name]
        return None

    @torch.inference_mode()
    def __call__(self, *arrays):
        env = dict(self.consts)
        for name, arr in zip(self.inputs, arrays):
            env[name] = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)
        for op, ins, outs, a in self.nodes:
            x = [env[i] if i else None for i in ins]
            if op == "Cast":
                y = x[0].to(_DT[a["to"]])
            elif op == "Mul":
                y = x[0] * x[1]
            elif op == "Add":
                y = x[0] + x[1]
            elif op == "Sub":
                y = x[0] - x[1]
            elif op == "Div":
                y = x[0] / x[1]
            elif op == "Sqrt":
                y = torch.sqrt(x[0])
            elif op == "Relu":
                y = F.relu(x[0])
            elif op == "Tanh":
                y = torch.tanh(x[0])
            elif op == "LeakyRelu":
                y = F.leaky_relu(x[0], a.get("alpha", 0.01))
            elif op == "Unsqueeze":
                y = x[0]
                axes = sorted(int(v) for v in np.atleast_1d(self._h(ins[1])))
                for ax in axes:
                    y = y.unsqueeze(ax if ax >= 0 else ax + y.dim() + 1)
            elif op == "Slice":
                starts = np.atleast_1d(self._h(ins[1]))
                ends = np.atleast_1d(self._h(ins[2]))
                axes = np.atleast_1d(self._h(ins[3])) if len(ins) > 3 and ins[3] else range(len(starts))
                steps = np.atleast_1d(self._h(ins[4])) if len(ins) > 4 and ins[4] else [1] * len(starts)
                idx = [slice(None)] * x[0].dim()
                for s, e, ax, st in zip(starts, ends, axes, steps):
                    dim = x[0].shape[int(ax)]
                    s, e = int(max(min(s, dim), -dim)), int(max(min(e, dim), -dim - 1))
                    idx[int(ax)] = slice(s, e, int(st))
                y = x[0][tuple(idx)]
            elif op == "ReduceMean":
                y = x[0].mean(dim=tuple(a["axes"]), keepdim=bool(a.get("keepdims", 1)))
            elif op == "Gemm":
                A, B = x[0], x[1]
                if a.get("transA", 0):
                    A = A.t()
                if a.get("transB", 0):
                    B = B.t()
                y = a.get("alpha", 1.0) * (A @ B)
                if len(x) > 2 and x[2] is not None:
                    y = y + a.get("beta", 1.0) * x[2]
            elif op == "Conv":
                p = a.get("pads", [0, 0, 0, 0])
                inp = x[0]
                if p[0] != p[2] or p[1] != p[3]:
                    inp = F.pad(inp, (p[1], p[3], p[0], p[2]))
                    p = [0, 0, 0, 0]
                y = F.conv2d(inp, x[1], x[2] if len(x) > 2 else None, stride=tuple(a.get("strides", [1, 1])),
                             padding=(p[0], p[1]), dilation=tuple(a.get("dilations", [1, 1])), groups=a.get("group", 1))
            elif op == "Pad":
                pads = [int(v) for v in self._h(ins[1])]
                n = len(pads) // 2
                tp = []
                for d in reversed(range(n)):  # ONNX: [b1..bn, e1..en] → torch: last dim first
                    tp += [pads[d], pads[d + n]]
                while tp and tp[-1] == 0 and tp[-2] == 0 and len(tp) > 4:
                    tp = tp[:-2]
                mode = a.get("mode", b"constant").decode() if isinstance(a.get("mode"), bytes) else a.get("mode", "constant")
                if mode == "constant":
                    val = float(self._h(ins[2])) if len(ins) > 2 and ins[2] else 0.0
                    y = F.pad(x[0], tp, mode="constant", value=val)
                else:
                    y = F.pad(x[0], tp, mode=mode)
            elif op == "Resize":
                scales = self._h(ins[2]) if len(ins) > 2 and ins[2] else None
                sizes = self._h(ins[3]) if len(ins) > 3 and ins[3] else None
                mode = a.get("mode", b"nearest")
                mode = mode.decode() if isinstance(mode, bytes) else mode
                ctm = a.get("coordinate_transformation_mode", b"half_pixel")
                ctm = ctm.decode() if isinstance(ctm, bytes) else ctm
                tmode = {"linear": "bilinear", "nearest": "nearest", "cubic": "bicubic"}[mode]
                kw = {}
                if tmode != "nearest":
                    kw["align_corners"] = ctm == "align_corners"
                if sizes is not None and len(sizes):
                    y = F.interpolate(x[0], size=tuple(int(s) for s in sizes[2:]), mode=tmode, **kw)
                else:
                    y = F.interpolate(x[0], scale_factor=tuple(float(s) for s in scales[2:]), mode=tmode, **kw)
            else:
                raise NotImplementedError(f"ONNX op {op}")
            env[outs[0]] = y
        return env[self.output].float().cpu().numpy()
