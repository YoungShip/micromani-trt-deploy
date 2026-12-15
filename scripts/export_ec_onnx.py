"""Export E (eye_img_state) and C (confirm_full) to static ONNX (opset 17, IR 9),
verify numerical equivalence with ONNX Runtime CUDA EP against PyTorch FP32, and pack
flat binary datasets for the pure C++17 TensorRT 10.7 + CUDA benchmark & INT8 calibrator.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torchvision.models as tvm

from _env import DEFAULT_ARTIFACTS_DIR, register_cuda_and_trt_libs

ROI = (252, 204, 256, 192)  # x0, y0, w, h
IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class EyeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = tvm.resnet18(weights=None)
        self.bb.fc = nn.Identity()
        self.head = nn.Sequential(nn.Linear(514, 256), nn.ReLU(), nn.Linear(256, 2))

    def forward(self, img, state):
        return self.head(torch.cat([self.bb(img), state], dim=1))


class ConfirmNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = tvm.resnet18(weights=None)
        self.bb.fc = nn.Linear(512, 1)

    def forward(self, img):
        return torch.sigmoid(self.bb(img))


def norm_crop_nchw(crop_hwc_or_chw: np.ndarray) -> np.ndarray:
    hwc = np.transpose(crop_hwc_or_chw, (1, 2, 0)) if crop_hwc_or_chw.shape[0] == 3 else crop_hwc_or_chw
    x = (hwc.astype(np.float32) / 255.0 - IMNET_MEAN) / IMNET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def export_onnx_legacy(model: nn.Module, dummy_inputs, out_path: Path, input_names, output_names):
    torch.onnx.export(
        model,
        dummy_inputs,
        str(out_path),
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    m = onnx.load(str(out_path))
    if m.ir_version > 9:
        m.ir_version = 9
        onnx.save(m, str(out_path))
    onnx.checker.check_model(m)
    print(f"Exported & verified ONNX: {out_path.name} (opset={m.opset_import[0].version}, ir={m.ir_version}, {out_path.stat().st_size/1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser(description="Export E & C to ONNX and pack C++ binary evaluation/calibration sets.")
    ap.add_argument("--ckpt-e", type=Path, required=True)
    ap.add_argument("--ckpt-c", type=Path, required=True)
    ap.add_argument("--plr-check", type=Path, required=True)
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--trt-root", type=str, default=None)
    args = ap.parse_args()

    register_cuda_and_trt_libs(args.trt_root)
    import onnxruntime as ort

    art_dir = args.artifacts_dir
    art_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load PyTorch E and C
    ck_e = torch.load(args.ckpt_e, map_location="cpu", weights_only=False)
    net_e = EyeNet().eval()
    net_e.load_state_dict(ck_e["state_dict"], strict=True)
    mu_e = np.asarray(ck_e["smu"][2:], dtype=np.float32)
    sd_e = np.asarray(ck_e["ssd"][2:], dtype=np.float32)

    sd_c = torch.load(args.ckpt_c, map_location="cpu", weights_only=False)
    net_c = ConfirmNet().eval()
    net_c.bb.load_state_dict(sd_c, strict=True)

    # 2. Export static batch=1 ONNX (opset 17, IR 9)
    onnx_e = art_dir / "eye_img_state.onnx"
    onnx_c = art_dir / "confirm_full.onnx"
    dummy_img = torch.randn(1, 3, 192, 256, dtype=torch.float32)
    dummy_st = torch.randn(1, 2, dtype=torch.float32)
    export_onnx_legacy(net_e, (dummy_img, dummy_st), onnx_e, ["img", "state"], ["dx_dy"])
    export_onnx_legacy(net_c, (dummy_img,), onnx_c, ["img"], ["prob"])

    # 3. Verify ONNX Runtime CUDA EP vs PyTorch
    sess_e = ort.InferenceSession(str(onnx_e), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    sess_c = ort.InferenceSession(str(onnx_c), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print("ORT E providers:", sess_e.get_providers(), "| ORT C providers:", sess_c.get_providers())

    chk = np.load(args.plr_check)
    e_ort_errs = []
    for crop, sz, sg, ex, ey in zip(chk["eye_crops"], chk["eye_sz"], chk["eye_sg"], chk["eye_ex"], chk["eye_ey"]):
        inp_im = norm_crop_nchw(crop)
        inp_st = np.array([[(sz - mu_e[0]) / sd_e[0], (sg - mu_e[1]) / sd_e[1]]], dtype=np.float32)
        out = sess_e.run(None, {"img": inp_im, "state": inp_st})[0][0]
        e_ort_errs.append(max(abs(float(out[0]) - float(ex)), abs(float(out[1]) - float(ey))))
    c_ort_errs = []
    for crop, ref_p in zip(chk["c_crops"], chk["c_p"]):
        inp_im = norm_crop_nchw(crop)
        out = float(sess_c.run(None, {"img": inp_im})[0][0, 0])
        c_ort_errs.append(abs(out - float(ref_p)))
    print(f"ORT vs plr_check max err: E={max(e_ort_errs):.3e} mm | C={max(c_ort_errs):.3e}")
    assert max(e_ort_errs) < 1e-3 and max(c_ort_errs) < 1e-4

    val = np.load(art_dir / "val10_frames.npz")
    ref = np.load(art_dir / "phase0_ref_outputs.npz")
    wrist_val = val["wrist_right_rgb"]
    st14_val = val["state14"]
    x0, y0, cw, ch = ROI

    e_val_ort_errs, c_val_ort_errs = [], []
    for i in range(len(wrist_val)):
        crop = wrist_val[i, y0 : y0 + ch, x0 : x0 + cw]
        inp_im = norm_crop_nchw(crop)
        raw_st = np.array([st14_val[i, 9] * 1e-3, st14_val[i, 13]], dtype=np.float32)
        inp_st = ((raw_st - mu_e) / sd_e)[None].astype(np.float32)
        oe = sess_e.run(None, {"img": inp_im, "state": inp_st})[0][0]
        oc = float(sess_c.run(None, {"img": inp_im})[0][0, 0])
        e_val_ort_errs.append(float(np.max(np.abs(oe - ref["e_val10"][i]))))
        c_val_ort_errs.append(abs(oc - float(ref["c_val10"][i])))
    print(f"ORT vs PyTorch val10(50) max err: E={max(e_val_ort_errs):.3e} mm | C={max(c_val_ort_errs):.3e}")
    assert max(e_val_ort_errs) < 2e-3 and max(c_val_ort_errs) < 2e-3

    # 4. Pack flat binary datasets for pure C++17 executable
    meta = {
        "roi": list(ROI),
        "img_h": 480,
        "img_w": 640,
        "eye_state_mean": mu_e.tolist(),
        "eye_state_std": sd_e.tolist(),
        "imnet_mean": IMNET_MEAN.tolist(),
        "imnet_std": IMNET_STD.tolist(),
        "ort_plr_check_max_err_e_mm": float(max(e_ort_errs)),
        "ort_plr_check_max_err_c": float(max(c_ort_errs)),
        "ort_val10_max_err_e_mm": float(max(e_val_ort_errs)),
        "ort_val10_max_err_c": float(max(c_val_ort_errs)),
    }
    (art_dir / "ec_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    cal = np.load(art_dir / "calib_wrist_200.npz")
    cal_rgb = np.ascontiguousarray(cal["wrist_right_rgb"], dtype=np.uint8)
    cal_st14 = cal["state14"]
    cal_raw_zg = np.stack([cal_st14[:, 9] * 1e-3, cal_st14[:, 13]], axis=1).astype(np.float32)
    cal_norm_zg = np.ascontiguousarray((cal_raw_zg - mu_e[None, :]) / sd_e[None, :], dtype=np.float32)
    with open(art_dir / "ec_calib_200.bin", "wb") as f:
        f.write(struct.pack("<i", len(cal_rgb)))
        f.write(cal_rgb.tobytes())
        f.write(cal_norm_zg.tobytes())

    val_rgb = np.ascontiguousarray(wrist_val, dtype=np.uint8)
    val_raw_zg = np.stack([st14_val[:, 9] * 1e-3, st14_val[:, 13]], axis=1).astype(np.float32)
    val_norm_zg = np.ascontiguousarray((val_raw_zg - mu_e[None, :]) / sd_e[None, :], dtype=np.float32)
    with open(art_dir / "ec_val10_50.bin", "wb") as f:
        f.write(struct.pack("<i", len(val_rgb)))
        f.write(val_rgb.tobytes())
        f.write(val_norm_zg.tobytes())
        f.write(np.ascontiguousarray(ref["e_val10"], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(ref["c_val10"], dtype=np.float32).tobytes())

    ne, nc = len(chk["eye_crops"]), len(chk["c_crops"])
    e_frames = np.zeros((ne, 480, 640, 3), dtype=np.uint8)
    for i, c in enumerate(chk["eye_crops"]):
        e_frames[i, y0 : y0 + ch, x0 : x0 + cw] = np.transpose(c, (1, 2, 0)) if c.shape[0] == 3 else c
    e_raw_zg = np.stack([chk["eye_sz"], chk["eye_sg"]], axis=1).astype(np.float32)
    e_norm_zg = np.ascontiguousarray((e_raw_zg - mu_e[None, :]) / sd_e[None, :], dtype=np.float32)
    e_chk_ref = np.ascontiguousarray(np.stack([chk["eye_ex"], chk["eye_ey"]], axis=1), dtype=np.float32)

    c_frames = np.zeros((nc, 480, 640, 3), dtype=np.uint8)
    for i, c in enumerate(chk["c_crops"]):
        c_frames[i, y0 : y0 + ch, x0 : x0 + cw] = np.transpose(c, (1, 2, 0)) if c.shape[0] == 3 else c
    c_chk_ref = np.ascontiguousarray(chk["c_p"], dtype=np.float32)

    with open(art_dir / "ec_plr_check.bin", "wb") as f:
        f.write(struct.pack("<i", ne))
        f.write(e_frames.tobytes())
        f.write(e_norm_zg.tobytes())
        f.write(e_chk_ref.tobytes())
        f.write(struct.pack("<i", nc))
        f.write(c_frames.tobytes())
        f.write(c_chk_ref.tobytes())

    print(f"Packed C++ binary datasets: calib={len(cal_rgb)}, val10={len(val_rgb)}, plr_check=(E:{ne}, C:{nc})")


if __name__ == "__main__":
    main()
