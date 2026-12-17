"""Jetson AGX Orin native PyTorch FP32 baseline for E & C (zero torchvision dependency).

Implements standard ResNet-18 directly in PyTorch so edge environments without a
matching aarch64 torchvision wheel can reproduce exact PyTorch baseline latency
and plr_check numerical parity against the C++17 TensorRT 10.3 pipeline.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from _env import DEFAULT_ARTIFACTS_DIR, DEFAULT_BENCHMARKS_DIR, stats_ms

ROI = (252, 204, 256, 192)
IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module | None = None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet18(nn.Module):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


class EyeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = ResNet18()
        self.bb.fc = nn.Identity()
        self.head = nn.Sequential(nn.Linear(514, 256), nn.ReLU(), nn.Linear(256, 2))

    def forward(self, img: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.bb(img), st], 1))


def preprocess_roi_prod(img_rgb: np.ndarray, mean_t: torch.Tensor, std_t: torch.Tensor) -> torch.Tensor:
    x0, y0, w, h = ROI
    crop = np.ascontiguousarray(img_rgb[y0 : y0 + h, x0 : x0 + w])
    x = torch.from_numpy(crop).to("cuda").permute(2, 0, 1).float() / 255.0
    return ((x - mean_t) / std_t)[None]


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description="Benchmark native PyTorch FP32 baseline for E & C on Jetson Orin.")
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    ap.add_argument("--ckpt-e", type=Path, default=None, help="Path to eye_img_state.pt (default: <artifacts>/ec_pt/eye_img_state.pt)")
    ap.add_argument("--ckpt-c", type=Path, default=None, help="Path to confirm_full.pt (default: <artifacts>/ec_pt/confirm_full.pt)")
    ap.add_argument("--plr-check", type=Path, default=None, help="Path to plr_check.npz (default: <artifacts>/ec_pt/plr_check.npz)")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()

    pt_dir = args.artifacts_dir / "ec_pt"
    ckpt_e = args.ckpt_e or (pt_dir / "eye_img_state.pt")
    ckpt_c = args.ckpt_c or (pt_dir / "confirm_full.pt")
    plr_check = args.plr_check or (pt_dir / "plr_check.npz")

    val = np.load(args.artifacts_dir / "val10_frames.npz")
    chk = np.load(plr_check)
    wrist = val["wrist_right_rgb"]
    state14 = val["state14"]
    n_frames = len(wrist)
    mean_t = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std_t = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]

    # Model E
    ck = torch.load(ckpt_e, map_location="cpu", weights_only=False)
    net_e = EyeNet().cuda().eval()
    net_e.load_state_dict(ck["state_dict"], strict=True)
    mu_e = np.asarray(ck["smu"][2:], dtype=np.float32)
    sd_e = np.asarray(ck["ssd"][2:], dtype=np.float32)

    e_errs = []
    for crop, sz, sg, ex, ey in zip(chk["eye_crops"], chk["eye_sz"], chk["eye_sg"], chk["eye_ex"], chk["eye_ey"]):
        hwc = np.transpose(crop, (1, 2, 0)) if crop.shape[0] == 3 else crop
        x = (hwc.astype(np.float32) / 255.0 - IMNET_MEAN) / IMNET_STD
        im_t = torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).cuda()
        st_t = torch.tensor([[(sz - mu_e[0]) / sd_e[0], (sg - mu_e[1]) / sd_e[1]]], dtype=torch.float32, device="cuda")
        out = net_e(im_t, st_t)[0].cpu().numpy()
        e_errs.append(max(abs(float(out[0]) - float(ex)), abs(float(out[1]) - float(ey))))
    e_chk_err = float(max(e_errs))
    assert e_chk_err < 1e-3, f"E check failed: {e_chk_err}"

    pre_ms, gpu_ms, e2e_ms = [], [], []
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for it in range(args.warmup + args.iters):
        idx = it % n_frames
        img = wrist[idx]
        raw_st = np.array([state14[idx, 9] * 1e-3, state14[idx, 13]], dtype=np.float32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        im_t = preprocess_roi_prod(img, mean_t, std_t)
        st_t = torch.from_numpy(((raw_st - mu_e) / sd_e)[None]).cuda()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        ev0.record()
        out = net_e(im_t, st_t)
        ev1.record()
        _ = out.cpu().numpy()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if it >= args.warmup:
            pre_ms.append((t1 - t0) * 1000.0)
            gpu_ms.append(ev0.elapsed_time(ev1))
            e2e_ms.append((t2 - t0) * 1000.0)
    res_e = {
        "plr_check_max_abs_err_mm": round(e_chk_err, 6),
        "preprocess_h2d_ms": stats_ms(pre_ms),
        "gpu_forward_ms": stats_ms(gpu_ms),
        "e2e_ms": stats_ms(e2e_ms),
    }
    del net_e
    torch.cuda.empty_cache()

    # Model C
    sd = torch.load(ckpt_c, map_location="cpu", weights_only=False)
    net_c = ResNet18(num_classes=1)
    net_c.load_state_dict(sd, strict=True)
    net_c = net_c.cuda().eval()

    c_errs = []
    for crop, ref_p in zip(chk["c_crops"], chk["c_p"]):
        hwc = np.transpose(crop, (1, 2, 0)) if crop.shape[0] == 3 else crop
        x = (hwc.astype(np.float32) / 255.0 - IMNET_MEAN) / IMNET_STD
        im_t = torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).cuda()
        p = float(torch.sigmoid(net_c(im_t)).item())
        c_errs.append(abs(p - float(ref_p)))
    c_chk_err = float(max(c_errs))
    assert c_chk_err < 1e-3, f"C check failed: {c_chk_err}"

    pre_ms, gpu_ms, e2e_ms = [], [], []
    for it in range(args.warmup + args.iters):
        idx = it % n_frames
        img = wrist[idx]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        im_t = preprocess_roi_prod(img, mean_t, std_t)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        ev0.record()
        p = torch.sigmoid(net_c(im_t))
        ev1.record()
        _ = float(p.item())
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if it >= args.warmup:
            pre_ms.append((t1 - t0) * 1000.0)
            gpu_ms.append(ev0.elapsed_time(ev1))
            e2e_ms.append((t2 - t0) * 1000.0)
    res_c = {
        "plr_check_max_abs_err_prob": round(c_chk_err, 6),
        "preprocess_h2d_ms": stats_ms(pre_ms),
        "gpu_forward_ms": stats_ms(gpu_ms),
        "e2e_ms": stats_ms(e2e_ms),
    }

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "E_pytorch": res_e,
        "C_pytorch": res_c,
    }
    out_p = args.benchmarks_dir / "orin_phase0_ec_pytorch.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[Orin PyTorch E] plr_err={e_chk_err:.6f} | pre P50={res_e['preprocess_h2d_ms']['p50']:.3f}ms | gpu P50={res_e['gpu_forward_ms']['p50']:.3f}ms | E2E P50={res_e['e2e_ms']['p50']:.3f}ms P99={res_e['e2e_ms']['p99']:.3f}ms")
    print(f"[Orin PyTorch C] plr_err={c_chk_err:.6f} | pre P50={res_c['preprocess_h2d_ms']['p50']:.3f}ms | gpu P50={res_c['gpu_forward_ms']['p50']:.3f}ms | E2E P50={res_c['e2e_ms']['p50']:.3f}ms P99={res_c['e2e_ms']['p99']:.3f}ms")
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
