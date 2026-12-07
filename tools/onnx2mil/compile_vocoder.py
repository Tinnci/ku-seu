#!/usr/bin/env python3
"""
ku-seu ONNX -> Apple Neural Engine MIL 1.3 Compiler for NSF-HiFiGAN Vocoders.

Compiles the entire convolutional generator of an OpenUtau DiffSinger NSF-HiFiGAN
vocoder (e.g. chiaki_vocoder_2026.11.1.onnx: 97 Conv + 5 ConvTranspose + 86 LeakyRelu
+ 66 Add + 5 Div + 1 Tanh) into a single fused MIL 1.3 program + a single packed
64-byte-aligned ANE FP16 weight.bin blob.
"""

import argparse
import json
import struct
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper


class WeightPacker:
    """Packs multiple FP16 weight tensors into one CoreML/ANE-compatible weight.bin."""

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


def sanitize(name: str) -> str:
    out = [ch if (ch.isalnum() or ch == "_") else "_" for ch in name]
    s = "".join(out).lstrip("_")
    return "v_" + s if (not s or s[0].isdigit()) else s


def get_attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            if a.type == onnx.AttributeProto.INTS:
                return list(a.ints)
            if a.type == onnx.AttributeProto.INT:
                return int(a.i)
            if a.type == onnx.AttributeProto.FLOAT:
                return float(a.f)
    return default


def strided_conv_to_polyphase(w_c: np.ndarray, stride: int, pad_l: int):
    """
    Convert strided 1D Conv weight (C_out, 1, K) with K = 2*S, stride = S, pad = [S/2, S/2]
    on input [1, 1, 1, L*S] into an exact equivalent stride=1 Conv weight (C_out, S, 1, 3)
    on reshaped/transposed input [1, S, 1, L] with pad = [1, 1].
    """
    c_out, c_in, k = w_c.shape
    assert c_in == 1
    w_poly = np.zeros((c_out, stride, 1, 3), dtype=np.float32)
    # y[t] = sum_{u in 0..2} sum_{r in 0..S-1} x[(t + u - 1)*S + r] * w_c[:, 0, (u-1)*S + r + pad_l]
    for u in range(3):
        for r in range(stride):
            k_idx = (u - 1) * stride + r + pad_l
            if 0 <= k_idx < k:
                w_poly[:, r, 0, u] = w_c[:, 0, k_idx]
    return w_poly


def conv_transpose_to_polyphase(w_ct: np.ndarray, stride: int, pad_l: int, pad_r: int):
    """
    Convert 1D ConvTranspose weight (C_in, C_out, K) with K = 2*S, pad = [S/2, S/2]
    into an exact equivalent 1D Conv weight (C_out * S, C_in, 3) with stride=1, pad=[1, 1].

    For each output sub-phase r in [0, S-1] at frame t (global output pos y = t*S + r):
      y(t*S + r) = sum_{j} x(j) * W[:, :, y + pad_l - j*S]
    With K = 2*S and pad_l = S//2, valid offsets d = t - j in {-1, 0, +1} -> kernel size 3!
    """
    c_in, c_out, k = w_ct.shape
    w_poly = np.zeros((c_out, stride, c_in, 3), dtype=np.float32)
    for r in range(stride):
        for di, d in enumerate([-1, 0, 1]):  # d = t - j => j = t - d; conv tap index = 1 - d
            # Wait: standard conv(x, W)[t] = sum_{u in 0..2} x[t + u - 1] * W[:, :, u]
            # So j = t + (u - 1), meaning d = t - j = 1 - u => u = 1 - d
            u = 1 - d
            k_idx = d * stride + r + pad_l
            if 0 <= k_idx < k:
                # w_ct has shape (C_in, C_out, K) -> transpose to (C_out, C_in)
                w_poly[:, r, :, u] = w_ct[:, :, k_idx].T
    return w_poly.reshape(c_out * stride, c_in, 1, 3)


def compile_vocoder(onnx_path: Path, out_dir: Path, frames: int, hop_size: int = 512):
    if frames % 16 != 0:
        raise ValueError(f"frames ({frames}) must be a multiple of 16 so FP32 rows align to ANE 64-byte IOSurface stride")
    model = onnx.load(str(onnx_path))
    g = model.graph
    inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}

    start_idx = None
    end_idx = None
    for idx, n in enumerate(g.node):
        if n.op_type == "Conv" and "conv_pre" in n.name:
            start_idx = idx
        if n.op_type == "Tanh" and "/generator/Tanh" in n.name:
            end_idx = idx
    if start_idx is None or end_idx is None:
        raise RuntimeError(f"Could not locate generator conv_pre..Tanh in {onnx_path}")

    weights_dir = out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    packer = WeightPacker()
    wpath = "@model_path/weights/weight.bin"

    mel_in_name = g.node[start_idx].input[0]
    har_in_name = None
    for n in g.node[start_idx : end_idx + 1]:
        if n.op_type == "Conv" and "noise_convs.0" in n.name:
            har_in_name = n.input[0]
            break
    if har_in_name is None:
        raise RuntimeError("Could not find noise_convs.0 harmonic source input")

    samples = frames * hop_size
    shapes = {
        mel_in_name: [1, 128, 1, frames],
        har_in_name: [1, 1, 1, samples],
    }
    var_names = {
        mel_in_name: "mel16",
        har_in_name: "har16",
    }

    const_scalars = {}
    for n in g.node[start_idx : end_idx + 1]:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    arr = numpy_helper.to_array(a.t)
                    const_scalars[n.output[0]] = float(arr.reshape(-1)[0])

    lines = []
    lines.append("program(1.3)")
    lines.append(
        '[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, '
        '{"coremlc-version", "3505.4.1"}, {"coremltools-component-milinternal", ""}, '
        '{"coremltools-version", "9.0"}})]'
    )
    lines.append("{")
    # Alphabetical parameter names in0_mel, in1_har ensure ANE input index 0=mel, 1=har!
    lines.append(
        f"    func main<ios18>(tensor<fp32, [1, 128, 1, {frames}]> in0_mel, "
        f"tensor<fp32, [1, 1, 1, {samples}]> in1_har) {{"
    )
    lines.append('        string to_fp16 = const()[name = string("to_fp16"), val = string("fp16")];')
    lines.append('        string to_fp32 = const()[name = string("to_fp32"), val = string("fp32")];')
    lines.append('        string pad_custom = const()[name = string("pad_custom"), val = string("custom")];')
    lines.append('        int32 g1 = const()[name = string("g1"), val = int32(1)];')
    lines.append('        fp16 lrelu_alpha = const()[name = string("lrelu_alpha"), val = fp16(0.1)];')
    lines.append('        tensor<int32, [4]> perm_poly = const()[name = string("perm_poly"), val = tensor<int32, [4]>([0, 1, 3, 2])];')
    lines.append('        tensor<int32, [4]> perm_down = const()[name = string("perm_down"), val = tensor<int32, [4]>([0, 3, 1, 2])];')
    lines.append('        string pad_const = const()[name = string("pad_const"), val = string("constant")];')
    lines.append('        string pad_valid = const()[name = string("pad_valid"), val = string("valid")];')
    lines.append('        fp16 zero16 = const()[name = string("zero16"), val = fp16(0.0)];')
    lines.append('        tensor<int32, [4]> pd_0 = const()[name = string("pd_0"), val = tensor<int32, [4]>([0, 0, 0, 0])];')
    lines.append('        tensor<int32, [2]> st_1 = const()[name = string("st_1"), val = tensor<int32, [2]>([1, 1])];')
    lines.append('        tensor<int32, [2]> dl_1 = const()[name = string("dl_1"), val = tensor<int32, [2]>([1, 1])];')
    lines.append('        tensor<int32, [4]> pd_1 = const()[name = string("pd_1"), val = tensor<int32, [4]>([0, 0, 1, 1])];')
    lines.append(f'        tensor<fp16, [1, 128, 1, {frames}]> mel16 = cast(dtype = to_fp16, x = in0_mel)[name = string("cast_mel")];')
    lines.append(f'        tensor<fp16, [1, 1, 1, {samples}]> har16 = cast(dtype = to_fp16, x = in1_har)[name = string("cast_har")];')

    op_counter = 0
    blob_count = 0

    for n in g.node[start_idx : end_idx + 1]:
        op = n.op_type
        if op == "Constant":
            continue
        op_counter += 1
        tag = f"n{op_counter:03d}_{sanitize(n.name)}"

        if op == "Conv":
            x_name = n.input[0]
            x_var = var_names[x_name]
            x_shape = shapes[x_name]
            w_arr = inits[n.input[1]]
            b_arr = inits[n.input[2]] if len(n.input) > 2 and n.input[2] in inits else None

            s = get_attr(n, "strides", [1])[0]
            p_l, p_r = get_attr(n, "pads", [0, 0])[:2]
            d = get_attr(n, "dilations", [1])[0]

            if s > 1 and w_arr.shape[1] == 1 and w_arr.shape[2] == 2 * s:
                # Exact polyphase downsampling conv (handles noise_convs.0..3 with K up to 128, S up to 64!)
                c_out = w_arr.shape[0]
                l_out = x_shape[3] // s
                w4 = strided_conv_to_polyphase(w_arr, s, p_l)
                w_off = packer.add(w4)
                blob_count += 1
                lines.append(f'        tensor<int32, [4]> {tag}_sh = const()[name = string("{tag}_sh"), val = tensor<int32, [4]>([1, 1, {l_out}, {s}])];')
                lines.append(f'        tensor<fp16, [1, 1, {l_out}, {s}]> {tag}_r0 = reshape(shape = {tag}_sh, x = {x_var})[name = string("{tag}_r0")];')
                lines.append(f'        tensor<fp16, [1, {s}, 1, {l_out}]> {tag}_r1 = transpose(perm = perm_down, x = {tag}_r0)[name = string("{tag}_r1")];')
                lines.append(
                    f'        tensor<fp16, [{c_out}, {s}, 1, 3]> {tag}_W = const()[name = string("{tag}_W"), '
                    f'val = tensor<fp16, [{c_out}, {s}, 1, 3]>(BLOBFILE(path = string("{wpath}"), offset = uint64({w_off})))];'
                )
                b_arg = ""
                if b_arr is not None:
                    b_off = packer.add(b_arr)
                    blob_count += 1
                    lines.append(
                        f'        tensor<fp16, [{b_arr.shape[0]}]> {tag}_B = const()[name = string("{tag}_B"), '
                        f'val = tensor<fp16, [{b_arr.shape[0]}]>(BLOBFILE(path = string("{wpath}"), offset = uint64({b_off})))];'
                    )
                    b_arg = f"bias = {tag}_B, "
                lines.append(
                    f'        tensor<fp16, [1, {c_out}, 1, {l_out}]> {tag} = conv('
                    f'{b_arg}dilations = dl_1, groups = g1, pad = pd_1, pad_type = pad_custom, '
                    f'strides = st_1, weight = {tag}_W, x = {tag}_r1)[name = string("{tag}")];'
                )
                shapes[n.output[0]] = [1, c_out, 1, l_out]
                var_names[n.output[0]] = tag
                continue

            w4 = w_arr[:, :, None, :]
            c_out, c_in, _, k = w4.shape
            w_off = packer.add(w4)
            blob_count += 1
            lines.append(
                f'        tensor<fp16, [{c_out}, {c_in}, 1, {k}]> {tag}_W = const()[name = string("{tag}_W"), '
                f'val = tensor<fp16, [{c_out}, {c_in}, 1, {k}]>(BLOBFILE(path = string("{wpath}"), offset = uint64({w_off})))];'
            )

            b_arg = ""
            if b_arr is not None:
                b_off = packer.add(b_arr)
                blob_count += 1
                lines.append(
                    f'        tensor<fp16, [{b_arr.shape[0]}]> {tag}_B = const()[name = string("{tag}_B"), '
                    f'val = tensor<fp16, [{b_arr.shape[0]}]>(BLOBFILE(path = string("{wpath}"), offset = uint64({b_off})))];'
                )
                b_arg = f"bias = {tag}_B, "

            if d > 1 and s == 1:
                # Space-to-batch (dilation -> H dimension) so ANE runs dense dilation=1 conv!
                # Pad left by p_l, right by p_r + extra_r so L_out_pad is divisible by d.
                l_in = x_shape[3]
                l_out = (l_in + p_l + p_r - d * (k - 1) - 1) + 1  # == l_in
                rem = (d - (l_out % d)) % d
                l_out_pad = l_out + rem
                l_in_pad = l_in + p_l + p_r + rem
                # l_in_pad == d * (l_out_pad // d + k - 1)
                h_groups = d
                w_in_grp = l_in_pad // d
                w_out_grp = l_out_pad // d
                lines.append(f'        tensor<int32, [8]> {tag}_pp = const()[name = string("{tag}_pp"), val = tensor<int32, [8]>([0, 0, 0, 0, 0, 0, {p_l}, {p_r + rem}])];')
                lines.append(f'        tensor<fp16, [1, {c_in}, 1, {l_in_pad}]> {tag}_d0 = pad(constant_val = zero16, mode = pad_const, pad = {tag}_pp, x = {x_var})[name = string("{tag}_d0")];')
                lines.append(f'        tensor<int32, [4]> {tag}_sh0 = const()[name = string("{tag}_sh0"), val = tensor<int32, [4]>([1, {c_in}, {w_in_grp}, {h_groups}])];')
                lines.append(f'        tensor<fp16, [1, {c_in}, {w_in_grp}, {h_groups}]> {tag}_d1 = reshape(shape = {tag}_sh0, x = {tag}_d0)[name = string("{tag}_d1")];')
                lines.append(f'        tensor<fp16, [1, {c_in}, {h_groups}, {w_in_grp}]> {tag}_d2 = transpose(perm = perm_poly, x = {tag}_d1)[name = string("{tag}_d2")];')
                lines.append(
                    f'        tensor<fp16, [1, {c_out}, {h_groups}, {w_out_grp}]> {tag}_d3 = conv('
                    f'{b_arg}dilations = dl_1, groups = g1, pad = pd_0, pad_type = pad_valid, '
                    f'strides = st_1, weight = {tag}_W, x = {tag}_d2)[name = string("{tag}_d3")];'
                )
                lines.append(f'        tensor<fp16, [1, {c_out}, {w_out_grp}, {h_groups}]> {tag}_d4 = transpose(perm = perm_poly, x = {tag}_d3)[name = string("{tag}_d4")];')
                lines.append(f'        tensor<int32, [4]> {tag}_sh1 = const()[name = string("{tag}_sh1"), val = tensor<int32, [4]>([1, {c_out}, 1, {l_out_pad}])];')
                if rem == 0:
                    lines.append(f'        tensor<fp16, [1, {c_out}, 1, {l_out}]> {tag} = reshape(shape = {tag}_sh1, x = {tag}_d4)[name = string("{tag}")];')
                else:
                    lines.append(f'        tensor<fp16, [1, {c_out}, 1, {l_out_pad}]> {tag}_d5 = reshape(shape = {tag}_sh1, x = {tag}_d4)[name = string("{tag}_d5")];')
                    lines.append(f'        tensor<int32, [4]> {tag}_beg = const()[name = string("{tag}_beg"), val = tensor<int32, [4]>([0, 0, 0, 0])];')
                    lines.append(f'        tensor<int32, [4]> {tag}_end = const()[name = string("{tag}_end"), val = tensor<int32, [4]>([1, {c_out}, 1, {l_out}])];')
                    lines.append(f'        tensor<fp16, [1, {c_out}, 1, {l_out}]> {tag} = slice_by_index(begin = {tag}_beg, end = {tag}_end, x = {tag}_d5)[name = string("{tag}")];')
                shapes[n.output[0]] = [1, c_out, 1, l_out]
                var_names[n.output[0]] = tag
                continue

            lines.append(f'        tensor<int32, [2]> {tag}_st = const()[name = string("{tag}_st"), val = tensor<int32, [2]>([1, {s}])];')
            lines.append(f'        tensor<int32, [4]> {tag}_pd = const()[name = string("{tag}_pd"), val = tensor<int32, [4]>([0, 0, {p_l}, {p_r}])];')
            lines.append(f'        tensor<int32, [2]> {tag}_dl = const()[name = string("{tag}_dl"), val = tensor<int32, [2]>([1, {d}])];')

            l_out = (x_shape[3] + p_l + p_r - d * (k - 1) - 1) // s + 1
            out_shape = [1, c_out, 1, l_out]
            lines.append(
                f'        tensor<fp16, [1, {c_out}, 1, {l_out}]> {tag} = conv('
                f'{b_arg}dilations = {tag}_dl, groups = g1, pad = {tag}_pd, pad_type = pad_custom, '
                f'strides = {tag}_st, weight = {tag}_W, x = {x_var})[name = string("{tag}")];'
            )
            shapes[n.output[0]] = out_shape
            var_names[n.output[0]] = tag

        elif op == "ConvTranspose":
            # Exact polyphase decomposition: ConvTranspose1D(C_in, C_out, K=2S, S, pad=S/2)
            # -> dense ANE Conv1D(C_in, C_out*S, K=3, stride=1, pad=1) + reshape + transpose + reshape
            x_name = n.input[0]
            x_var = var_names[x_name]
            x_shape = shapes[x_name]
            w_arr = inits[n.input[1]]  # (C_in, C_out, K)
            b_arr = inits[n.input[2]] if len(n.input) > 2 and n.input[2] in inits else None

            s = get_attr(n, "strides", [1])[0]
            p_l, p_r = get_attr(n, "pads", [0, 0])[:2]
            c_in, c_out, _ = w_arr.shape
            l_in = x_shape[3]
            l_out = l_in * s

            w_poly = conv_transpose_to_polyphase(w_arr, s, p_l, p_r)
            w_off = packer.add(w_poly)
            blob_count += 1
            lines.append(
                f'        tensor<fp16, [{c_out * s}, {c_in}, 1, 3]> {tag}_W = const()[name = string("{tag}_W"), '
                f'val = tensor<fp16, [{c_out * s}, {c_in}, 1, 3]>(BLOBFILE(path = string("{wpath}"), offset = uint64({w_off})))];'
            )

            b_arg = ""
            if b_arr is not None:
                b_rep = np.repeat(b_arr, s)  # broadcast bias across all S sub-phases
                b_off = packer.add(b_rep)
                blob_count += 1
                lines.append(
                    f'        tensor<fp16, [{c_out * s}]> {tag}_B = const()[name = string("{tag}_B"), '
                    f'val = tensor<fp16, [{c_out * s}]>(BLOBFILE(path = string("{wpath}"), offset = uint64({b_off})))];'
                )
                b_arg = f"bias = {tag}_B, "

            lines.append(
                f'        tensor<fp16, [1, {c_out * s}, 1, {l_in}]> {tag}_p0 = conv('
                f'{b_arg}dilations = dl_1, groups = g1, pad = pd_1, pad_type = pad_custom, '
                f'strides = st_1, weight = {tag}_W, x = {x_var})[name = string("{tag}_p0")];'
            )
            lines.append(f'        tensor<int32, [4]> {tag}_sh1 = const()[name = string("{tag}_sh1"), val = tensor<int32, [4]>([1, {c_out}, {s}, {l_in}])];')
            lines.append(f'        tensor<fp16, [1, {c_out}, {s}, {l_in}]> {tag}_p1 = reshape(shape = {tag}_sh1, x = {tag}_p0)[name = string("{tag}_p1")];')
            lines.append(f'        tensor<fp16, [1, {c_out}, {l_in}, {s}]> {tag}_p2 = transpose(perm = perm_poly, x = {tag}_p1)[name = string("{tag}_p2")];')
            lines.append(f'        tensor<int32, [4]> {tag}_sh2 = const()[name = string("{tag}_sh2"), val = tensor<int32, [4]>([1, {c_out}, 1, {l_out}])];')
            lines.append(f'        tensor<fp16, [1, {c_out}, 1, {l_out}]> {tag} = reshape(shape = {tag}_sh2, x = {tag}_p2)[name = string("{tag}")];')

            shapes[n.output[0]] = [1, c_out, 1, l_out]
            var_names[n.output[0]] = tag

        elif op == "LeakyRelu":
            x_var = var_names[n.input[0]]
            sh = shapes[n.input[0]]
            lines.append(
                f'        tensor<fp16, {sh}> {tag} = leaky_relu(alpha = lrelu_alpha, x = {x_var})[name = string("{tag}")];'
            )
            shapes[n.output[0]] = sh
            var_names[n.output[0]] = tag

        elif op == "Add":
            a_var = var_names[n.input[0]]
            b_var = var_names[n.input[1]]
            sh = shapes[n.input[0]]
            lines.append(
                f'        tensor<fp16, {sh}> {tag} = add(x = {a_var}, y = {b_var})[name = string("{tag}")];'
            )
            shapes[n.output[0]] = sh
            var_names[n.output[0]] = tag

        elif op == "Div":
            x_var = var_names[n.input[0]]
            sh = shapes[n.input[0]]
            denom = const_scalars[n.input[1]]
            inv = 1.0 / denom
            lines.append(f'        fp16 {tag}_c = const()[name = string("{tag}_c"), val = fp16({inv:.6f})];')
            lines.append(
                f'        tensor<fp16, {sh}> {tag} = mul(x = {x_var}, y = {tag}_c)[name = string("{tag}")];'
            )
            shapes[n.output[0]] = sh
            var_names[n.output[0]] = tag

        elif op == "Tanh":
            x_var = var_names[n.input[0]]
            sh = shapes[n.input[0]]
            lines.append(
                f'        tensor<fp16, {sh}> {tag} = tanh(x = {x_var})[name = string("{tag}")];'
            )
            shapes[n.output[0]] = sh
            var_names[n.output[0]] = tag

        else:
            raise RuntimeError(f"Unsupported op inside generator subgraph: {op} ({n.name})")

    final_tensor = g.node[end_idx].output[0]
    final_var = var_names[final_tensor]
    final_shape = shapes[final_tensor]
    lines.append(
        f'        tensor<fp32, {final_shape}> waveform = cast(dtype = to_fp32, x = {final_var})[name = string("cast_out")];'
    )
    lines.append("    } -> (waveform);")
    lines.append("}")

    (weights_dir / "weight.bin").write_bytes(packer.to_bytes())
    mil_path = out_dir / "model.mil"
    mil_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Extract exact m_source.l_linear weight & bias for C++ Accelerate/vDSP NSF source
    src_w = None
    src_b = 0.0
    for k, arr in inits.items():
        if "m_source.l_linear.bias" in k:
            src_b = float(arr.reshape(-1)[0])
        elif k.endswith("MatMul_655") or "m_source.l_linear.weight" in k:
            src_w = [float(x) for x in arr.reshape(-1)]

    manifest = {
        "source_onnx": str(onnx_path),
        "frames": frames,
        "samples": samples,
        "op_count": op_counter,
        "nsf_linear_weight": src_w or [],
        "nsf_linear_bias": src_b,
        "weights": [{"mil_path": wpath, "file": "weights/weight.bin"}],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Compiled {op_counter} generator ops -> {mil_path} "
        f"(packed {blob_count} FP16 tensors into {len(packer.buf)/1e6:.2f} MB weight.bin, "
        f"frames={frames}, samples={samples})"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--frames", type=int, default=32)
    args = p.parse_args()
    compile_vocoder(args.onnx, args.out, args.frames)


if __name__ == "__main__":
    main()
