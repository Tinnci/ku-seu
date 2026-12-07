#!/usr/bin/env python3
"""
ku-seu ONNX -> Apple Neural Engine MIL 1.3 Compiler for DiffSinger Acoustic Denoiser (LynxNet2).

Extracts the 6-layer LynxNet2 velocity_fn denoiser inside Chiaki's acoustic.onnx
(Loop:/diffusion/Loop.body: 6x [LayerNorm -> DWConv1D(768,k=31) -> Conv1x1(768->1536) ->
GatedAtan -> Conv1x1(768->1536) -> GatedAtan -> Conv1x1(768->768) + Res] -> LayerNorm ->
Conv1x1(768->128)) and compiles it into a single fused ANE MIL 1.3 program + packed FP16 weight.bin.
"""

import argparse
import json
import struct
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper


class WeightPacker:
    def __init__(self):
        hdr = bytearray(64)
        hdr[0] = 0x01
        hdr[4] = 0x02
        self.buf = bytearray(hdr)

    def add(self, arr: np.ndarray) -> int:
        while len(self.buf) % 64 != 0:
            self.buf.append(0)
        chunk_offset = len(self.buf)
        fp16 = np.ascontiguousarray(arr.astype(np.float16)).tobytes()
        data_offset = chunk_offset + 64
        ch = bytearray(64)
        ch[0:4] = bytes([0xEF, 0xBE, 0xAD, 0xDE])
        ch[4] = 0x01
        ch[10] = 0x08
        struct.pack_into("<I", ch, 8, len(fp16))
        struct.pack_into("<I", ch, 16, data_offset)
        self.buf.extend(ch)
        self.buf.extend(fp16)
        return chunk_offset

    def to_bytes(self) -> bytes:
        return bytes(self.buf)


def find_loop_body(graph):
    for n in graph.node:
        if n.op_type == "Loop":
            return [a.g for a in n.attribute if a.name == "body"][0]
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH and a.g is not None:
                res = find_loop_body(a.g)
                if res is not None:
                    return res
    return None


def compile_acoustic_denoiser(onnx_path: Path, out_dir: Path, frames: int):
    if frames % 16 != 0:
        raise ValueError(f"frames ({frames}) must be a multiple of 16 for ANE 64-byte row alignment")

    model = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    body = find_loop_body(model.graph)
    if body is None:
        raise RuntimeError("Could not find /diffusion/Loop body in acoustic.onnx")

    # Collect MatMul weight names from the Loop body in execution order
    # Layout:
    #   input_projection: MatMul(128, 768) + bias(768)
    #   For layer in 0..5:
    #     LN: residual_layers.{l}.net.0.{weight,bias} (768)
    #     DWConv: residual_layers.{l}.net.2.{weight(768,1,31), bias(768)}
    #     FC1: MatMul(768, 1536) + net.4.bias(1536) -> Split -> a * atan(b)
    #     FC2: MatMul(768, 1536) + net.6.bias(1536) -> Split -> a * atan(b)
    #     FC3: MatMul(768, 768)  + net.8.bias(768)  + residual
    #   Final LN: diffusion.velocity_fn.norm.{weight,bias} (768)
    #   output_projection: MatMul(768, 128) + bias(128)
    matmuls = {}
    for n in body.node:
        if n.op_type == "MatMul":
            matmuls[n.name] = inits[n.input[1]]

    weights_dir = out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    packer = WeightPacker()
    wpath = "@model_path/weights/weight.bin"
    blob_count = 0

    def pack(arr: np.ndarray) -> int:
        nonlocal blob_count
        blob_count += 1
        return packer.add(arr)

    lines = []
    lines.append("program(1.3)")
    lines.append(
        '[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, '
        '{"coremlc-version", "3505.4.1"}, {"coremltools-component-milinternal", ""}, '
        '{"coremltools-version", "9.0"}})]'
    )
    lines.append("{")
    lines.append(
        f"    func main<ios18>(tensor<fp32, [1, 128, 1, {frames}]> in0_x, "
        f"tensor<fp32, [1, 768, 1, {frames}]> in1_cond) {{"
    )
    lines.append('        string to_fp16 = const()[name = string("to_fp16"), val = string("fp16")];')
    lines.append('        string to_fp32 = const()[name = string("to_fp32"), val = string("fp32")];')
    lines.append('        string pad_valid = const()[name = string("pad_valid"), val = string("valid")];')
    lines.append('        string pad_custom = const()[name = string("pad_custom"), val = string("custom")];')
    lines.append('        int32 g1 = const()[name = string("g1"), val = int32(1)];')
    lines.append('        int32 g768 = const()[name = string("g768"), val = int32(768)];')
    lines.append('        tensor<int32, [2]> st1 = const()[name = string("st1"), val = tensor<int32, [2]>([1, 1])];')
    lines.append('        tensor<int32, [2]> dl1 = const()[name = string("dl1"), val = tensor<int32, [2]>([1, 1])];')
    lines.append('        tensor<int32, [4]> pd0 = const()[name = string("pd0"), val = tensor<int32, [4]>([0, 0, 0, 0])];')
    lines.append('        string pad_const = const()[name = string("pad_const"), val = string("constant")];')
    lines.append('        fp16 zero16 = const()[name = string("zero16"), val = fp16(0.0)];')
    lines.append('        tensor<int32, [8]> pp15 = const()[name = string("pp15"), val = tensor<int32, [8]>([0, 0, 0, 0, 0, 0, 15, 15])];')
    lines.append(f'        tensor<int32, [4]> dw_b0 = const()[name = string("dw_b0"), val = tensor<int32, [4]>([0, 0, 0, 0])];')
    lines.append(f'        tensor<int32, [4]> dw_e0 = const()[name = string("dw_e0"), val = tensor<int32, [4]>([1, 768, 1, {frames + 10}])];')
    lines.append(f'        tensor<int32, [4]> dw_b1 = const()[name = string("dw_b1"), val = tensor<int32, [4]>([0, 0, 0, 11])];')
    lines.append(f'        tensor<int32, [4]> dw_e1 = const()[name = string("dw_e1"), val = tensor<int32, [4]>([1, 768, 1, {frames + 19}])];')
    lines.append(f'        tensor<int32, [4]> dw_b2 = const()[name = string("dw_b2"), val = tensor<int32, [4]>([0, 0, 0, 20])];')
    lines.append(f'        tensor<int32, [4]> dw_e2 = const()[name = string("dw_e2"), val = tensor<int32, [4]>([1, 768, 1, {frames + 30}])];')
    lines.append('        tensor<int32, [1]> ax1 = const()[name = string("ax1"), val = tensor<int32, [1]>([1])];')
    lines.append('        bool kd_true = const()[name = string("kd_true"), val = bool(true)];')
    lines.append('        fp16 eps16 = const()[name = string("eps16"), val = fp16(0.00001)];')
    lines.append('        fp16 neg_half = const()[name = string("neg_half"), val = fp16(-0.5)];')
    lines.append(f'        tensor<int32, [4]> sl_a0 = const()[name = string("sl_a0"), val = tensor<int32, [4]>([0, 0, 0, 0])];')
    lines.append(f'        tensor<int32, [4]> sl_a1 = const()[name = string("sl_a1"), val = tensor<int32, [4]>([1, 768, 1, {frames}])];')
    lines.append(f'        tensor<int32, [4]> sl_b0 = const()[name = string("sl_b0"), val = tensor<int32, [4]>([0, 768, 0, 0])];')
    lines.append(f'        tensor<int32, [4]> sl_b1 = const()[name = string("sl_b1"), val = tensor<int32, [4]>([1, 1536, 1, {frames}])];')
    lines.append(f'        tensor<fp16, [1, 128, 1, {frames}]> x16 = cast(dtype = to_fp16, x = in0_x)[name = string("cx")];')
    lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> cond16 = cast(dtype = to_fp16, x = in1_cond)[name = string("cc")];')

    def emit_conv1x1(tag: str, x_var: str, w_mat: np.ndarray, b_vec: np.ndarray, c_in: int, c_out: int):
        # ONNX MatMul weight is (c_in, c_out) -> Conv1x1 weight is (c_out, c_in, 1, 1)
        w4 = w_mat.T[:, :, None, None]
        wo = pack(w4)
        bo = pack(b_vec)
        lines.append(f'        tensor<fp16, [{c_out}, {c_in}, 1, 1]> {tag}_W = const()[name = string("{tag}_W"), val = tensor<fp16, [{c_out}, {c_in}, 1, 1]>(BLOBFILE(path = string("{wpath}"), offset = uint64({wo})))];')
        lines.append(f'        tensor<fp16, [{c_out}]> {tag}_B = const()[name = string("{tag}_B"), val = tensor<fp16, [{c_out}]>(BLOBFILE(path = string("{wpath}"), offset = uint64({bo})))];')
        lines.append(f'        tensor<fp16, [1, {c_out}, 1, {frames}]> {tag} = conv(bias = {tag}_B, dilations = dl1, groups = g1, pad = pd0, pad_type = pad_valid, strides = st1, weight = {tag}_W, x = {x_var})[name = string("{tag}")];')
        return tag

    def emit_layernorm(tag: str, x_var: str, gamma: np.ndarray, beta: np.ndarray, ch: int):
        go = pack(gamma.reshape(1, ch, 1, 1))
        bo = pack(beta.reshape(1, ch, 1, 1))
        lines.append(f'        tensor<fp16, [1, {ch}, 1, 1]> {tag}_G = const()[name = string("{tag}_G"), val = tensor<fp16, [1, {ch}, 1, 1]>(BLOBFILE(path = string("{wpath}"), offset = uint64({go})))];')
        lines.append(f'        tensor<fp16, [1, {ch}, 1, 1]> {tag}_B = const()[name = string("{tag}_B"), val = tensor<fp16, [1, {ch}, 1, 1]>(BLOBFILE(path = string("{wpath}"), offset = uint64({bo})))];')
        lines.append(f'        tensor<fp16, [1, 1, 1, {frames}]> {tag}_mu = reduce_mean(axes = ax1, keep_dims = kd_true, x = {x_var})[name = string("{tag}_mu")];')
        lines.append(f'        tensor<fp16, [1, {ch}, 1, {frames}]> {tag}_xc = sub(x = {x_var}, y = {tag}_mu)[name = string("{tag}_xc")];')
        lines.append(f'        tensor<fp16, [1, {ch}, 1, {frames}]> {tag}_sq = mul(x = {tag}_xc, y = {tag}_xc)[name = string("{tag}_sq")];')
        lines.append(f'        tensor<fp16, [1, 1, 1, {frames}]> {tag}_var = reduce_mean(axes = ax1, keep_dims = kd_true, x = {tag}_sq)[name = string("{tag}_var")];')
        lines.append(f'        tensor<fp16, [1, 1, 1, {frames}]> {tag}_ve = add(x = {tag}_var, y = eps16)[name = string("{tag}_ve")];')
        lines.append(f'        tensor<fp16, [1, 1, 1, {frames}]> {tag}_inv = pow(x = {tag}_ve, y = neg_half)[name = string("{tag}_inv")];')
        lines.append(f'        tensor<fp16, [1, {ch}, 1, {frames}]> {tag}_n = mul(x = {tag}_xc, y = {tag}_inv)[name = string("{tag}_n")];')
        lines.append(f'        tensor<fp16, [1, {ch}, 1, {frames}]> {tag}_ng = mul(x = {tag}_n, y = {tag}_G)[name = string("{tag}_ng")];')
        lines.append(f'        tensor<fp16, [1, {ch}, 1, {frames}]> {tag} = add(x = {tag}_ng, y = {tag}_B)[name = string("{tag}")];')
        return tag

    # 1. Input projection: [1, 128, 1, T] -> [1, 768, 1, T] + cond16
    w_in = matmuls["/diffusion/velocity_fn/input_projection/MatMul"]
    b_in = inits["diffusion.velocity_fn.input_projection.bias"]
    h_in = emit_conv1x1("in_proj", "x16", w_in, b_in, 128, 768)
    lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> h_0 = add(x = {h_in}, y = cond16)[name = string("h_0")];')
    cur = "h_0"

    # 2. 6x LynxNet2 Residual Blocks
    for l in range(6):
        pref = f"diffusion.velocity_fn.residual_layers.{l}.net"
        mpref = f"/diffusion/velocity_fn/residual_layers.{l}/net"
        ln = emit_layernorm(f"l{l}_ln", cur, inits[f"{pref}.0.weight"], inits[f"{pref}.0.bias"], 768)

        # Depthwise Conv1D(768, groups=768, K=31, pad=15) -> exact 3-way split (K=11 + K=9 + K=11) for ANE K<=15 limit!
        dw_w = inits[f"{pref}.2.weight"][:, :, None, :]  # (768, 1, 1, 31)
        dw_b = inits[f"{pref}.2.bias"]
        dwo0 = pack(dw_w[:, :, :, 0:11])
        dwo1 = pack(dw_w[:, :, :, 11:20])
        dwo2 = pack(dw_w[:, :, :, 20:31])
        dbo = pack(dw_b)
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames + 30}]> l{l}_dwp = pad(constant_val = zero16, mode = pad_const, pad = pp15, x = {ln})[name = string("l{l}_dwp")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames + 10}]> l{l}_x0 = slice_by_index(begin = dw_b0, end = dw_e0, x = l{l}_dwp)[name = string("l{l}_x0")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames + 8}]> l{l}_x1 = slice_by_index(begin = dw_b1, end = dw_e1, x = l{l}_dwp)[name = string("l{l}_x1")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames + 10}]> l{l}_x2 = slice_by_index(begin = dw_b2, end = dw_e2, x = l{l}_dwp)[name = string("l{l}_x2")];')
        lines.append(f'        tensor<fp16, [768, 1, 1, 11]> l{l}_dwW0 = const()[name = string("l{l}_dwW0"), val = tensor<fp16, [768, 1, 1, 11]>(BLOBFILE(path = string("{wpath}"), offset = uint64({dwo0})))];')
        lines.append(f'        tensor<fp16, [768, 1, 1, 9]> l{l}_dwW1 = const()[name = string("l{l}_dwW1"), val = tensor<fp16, [768, 1, 1, 9]>(BLOBFILE(path = string("{wpath}"), offset = uint64({dwo1})))];')
        lines.append(f'        tensor<fp16, [768, 1, 1, 11]> l{l}_dwW2 = const()[name = string("l{l}_dwW2"), val = tensor<fp16, [768, 1, 1, 11]>(BLOBFILE(path = string("{wpath}"), offset = uint64({dwo2})))];')
        lines.append(f'        tensor<fp16, [768]> l{l}_dwB = const()[name = string("l{l}_dwB"), val = tensor<fp16, [768]>(BLOBFILE(path = string("{wpath}"), offset = uint64({dbo})))];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_dw0 = conv(bias = l{l}_dwB, dilations = dl1, groups = g768, pad = pd0, pad_type = pad_valid, strides = st1, weight = l{l}_dwW0, x = l{l}_x0)[name = string("l{l}_dw0")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_dw1 = conv(dilations = dl1, groups = g768, pad = pd0, pad_type = pad_valid, strides = st1, weight = l{l}_dwW1, x = l{l}_x1)[name = string("l{l}_dw1")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_dw2 = conv(dilations = dl1, groups = g768, pad = pd0, pad_type = pad_valid, strides = st1, weight = l{l}_dwW2, x = l{l}_x2)[name = string("l{l}_dw2")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_dws = add(x = l{l}_dw0, y = l{l}_dw1)[name = string("l{l}_dws")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_dw = add(x = l{l}_dws, y = l{l}_dw2)[name = string("l{l}_dw")];')

        # FC1 (768 -> 1536) + Slice + Gated Atan
        fc1 = emit_conv1x1(f"l{l}_fc1", f"l{l}_dw", matmuls[f"{mpref}/4/MatMul"], inits[f"{pref}.4.bias"], 768, 1536)
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_s1a = slice_by_index(begin = sl_a0, end = sl_a1, x = {fc1})[name = string("l{l}_s1a")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_s1b = slice_by_index(begin = sl_b0, end = sl_b1, x = {fc1})[name = string("l{l}_s1b")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_at1 = atan(x = l{l}_s1b)[name = string("l{l}_at1")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_g1 = mul(x = l{l}_s1a, y = l{l}_at1)[name = string("l{l}_g1")];')

        # FC2 (768 -> 1536) + Slice + Gated Atan
        fc2 = emit_conv1x1(f"l{l}_fc2", f"l{l}_g1", matmuls[f"{mpref}/6/MatMul"], inits[f"{pref}.6.bias"], 768, 1536)
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_s2a = slice_by_index(begin = sl_a0, end = sl_a1, x = {fc2})[name = string("l{l}_s2a")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_s2b = slice_by_index(begin = sl_b0, end = sl_b1, x = {fc2})[name = string("l{l}_s2b")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_at2 = atan(x = l{l}_s2b)[name = string("l{l}_at2")];')
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> l{l}_g2 = mul(x = l{l}_s2a, y = l{l}_at2)[name = string("l{l}_g2")];')

        # FC3 (768 -> 768) + Residual Add
        fc3 = emit_conv1x1(f"l{l}_fc3", f"l{l}_g2", matmuls[f"{mpref}/8/MatMul"], inits[f"{pref}.8.bias"], 768, 768)
        nxt = f"h_{l + 1}"
        lines.append(f'        tensor<fp16, [1, 768, 1, {frames}]> {nxt} = add(x = {cur}, y = {fc3})[name = string("{nxt}")];')
        cur = nxt

    # 3. Final LayerNorm + Output Projection (768 -> 128)
    fln = emit_layernorm("final_ln", cur, inits["diffusion.velocity_fn.norm.weight"], inits["diffusion.velocity_fn.norm.bias"], 768)
    vel = emit_conv1x1("out_proj", fln, matmuls["/diffusion/velocity_fn/output_projection/MatMul"], inits["diffusion.velocity_fn.output_projection.bias"], 768, 128)
    lines.append(f'        tensor<fp32, [1, 128, 1, {frames}]> velocity = cast(dtype = to_fp32, x = {vel})[name = string("cast_out")];')
    lines.append("    } -> (velocity);")
    lines.append("}")

    (weights_dir / "weight.bin").write_bytes(packer.to_bytes())
    mil_path = out_dir / "model.mil"
    mil_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "source_onnx": str(onnx_path),
        "arch": "LynxNet2-6L-768ch",
        "frames": frames,
        "weights": [{"mil_path": wpath, "file": "weights/weight.bin"}],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Compiled 6-layer LynxNet2 acoustic denoiser -> {mil_path} "
        f"(packed {blob_count} FP16 tensors into {len(packer.buf)/1e6:.2f} MB weight.bin, frames={frames})"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--frames", type=int, default=256)
    args = p.parse_args()
    compile_acoustic_denoiser(args.onnx, args.out, args.frames)


if __name__ == "__main__":
    main()
