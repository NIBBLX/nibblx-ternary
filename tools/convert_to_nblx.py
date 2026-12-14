#!/usr/bin/env python3
"""
NIBBLX-Ternary v1.1 Model & Tokenizer Converter
Converts HuggingFace BitNet b1.58 safetensors + tokenizer.json -> .nblx v1 + .ntok v1

Packing Modes:
  - Mode 0 (TL2_ALIGNED, 1.667 bpw): 32-row tiled symmetric 14-entry LUT
  - Mode 1 (SHERRY_125,  1.250 bpw): 32-row tiled fixed-width 4-weight 16-entry symmetric LUT
  - Mode 2 (COL_MAJOR_RELU2_SKIP, 2.000 bpw): 64-row tiled column-major layout for down_proj ReLU^2 skipping
  - Mode 4 (FP32_RAW): Raw little-endian float32 (LayerNorm / SubLN / final norm)
  - Mode 5 (Q4_0_EMBED): Tied 4-bit block-quantized embed_tokens / LM Head (2B bf16 scale + 16B nibbles per 32 weights)
"""

import argparse
import glob
import json
import os
import struct
import sys
import numpy as np

NBLX_MAGIC = 0x584C424E
NBLX_VERSION = 1
NBLX_ALIGN = 64

NTOK_MAGIC = 0x4B4F544E
NTOK_VERSION = 1

MODE_TL2_ALIGNED = 0
MODE_SHERRY_125 = 1
MODE_COL_MAJOR_RELU2_SKIP = 2
MODE_FP32_RAW = 4
MODE_Q4_0_EMBED = 5

SHERRY_PATTERNS = np.array([
    [ 0,  0,  0,  0],
    [ 1,  0,  0,  0],
    [ 0,  1,  0,  0],
    [ 0,  0,  1,  0],
    [ 0,  0,  0,  1],
    [ 1,  1,  0,  0],
    [ 1,  0,  1,  0],
    [ 1,  0,  0,  1],
    [ 0,  1,  1,  0],
    [ 0,  1,  0,  1],
    [ 0,  0,  1,  1],
    [ 1, -1,  0,  0],
    [ 1,  0, -1,  0],
    [ 1,  0,  0, -1],
    [ 0,  1, -1,  0],
    [ 0,  0,  1, -1],
], dtype=np.int8)


def align_up(v: int, a: int = NBLX_ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def quantize_absmean_ternary(w_fp: np.ndarray):
    w = w_fp.astype(np.float32)
    gamma = float(np.mean(np.abs(w)))
    if gamma < 1e-12:
        return np.zeros_like(w, dtype=np.int8), 0.0
    wq = np.clip(np.round(w / gamma), -1.0, 1.0).astype(np.int8)
    return wq, gamma


def unpack_hf_bitnet_uint8(packed_u8: np.ndarray) -> np.ndarray:
    """Unpack HuggingFace bitnet-b1.58-2B-4T 2-bit packed uint8 tensor (4 rows per byte, values {0,1,2} -> {-1,0,+1})."""
    r_pack, cols = packed_u8.shape
    out = np.empty((r_pack * 4, cols), dtype=np.int8)
    for k in range(4):
        vals = ((packed_u8 >> (2 * k)) & 0x03).astype(np.int8) - 1
        out[k * r_pack:(k + 1) * r_pack, :] = vals
    return out


def pack_tl2_aligned(w: np.ndarray):
    rows, cols = w.shape
    padded_rows = ((rows + 31) // 32) * 32
    padded_cols = ((cols + 2) // 3) * 3
    wp = np.zeros((padded_rows, padded_cols), dtype=np.int8)
    wp[:rows, :cols] = w

    num_tiles = padded_rows // 32
    num_groups = padded_cols // 3
    tile_bytes = align_up(num_groups * 20, NBLX_ALIGN)
    out = bytearray(num_tiles * tile_bytes)

    wt = wp.reshape(num_tiles, 32, num_groups, 3).astype(np.int16)
    raw = wt[:, :, :, 0] * 9 + wt[:, :, :, 1] * 3 + wt[:, :, :, 2]
    signs = (raw < 0).astype(np.uint32)
    idx = np.abs(raw).astype(np.uint8)

    nibbles = (idx[:, :16, :] & 0x0F) | ((idx[:, 16:, :] & 0x0F) << 4)
    bit_weights = (np.uint32(1) << np.arange(32, dtype=np.uint32)).reshape(1, 32, 1)
    sign_masks = np.sum(signs * bit_weights, axis=1, dtype=np.uint32)

    for t in range(num_tiles):
        base = t * tile_bytes
        nib_t = np.ascontiguousarray(nibbles[t].T)
        sm_t = sign_masks[t]
        for g in range(num_groups):
            off = base + g * 20
            out[off:off + 16] = nib_t[g].tobytes()
            struct.pack_into("<I", out, off + 16, int(sm_t[g]))

    return bytes(out), padded_rows, padded_cols


def pack_sherry_125(w: np.ndarray):
    rows, cols = w.shape
    padded_rows = ((rows + 31) // 32) * 32
    padded_cols = ((cols + 3) // 4) * 4
    wp = np.zeros((padded_rows, padded_cols), dtype=np.int8)
    wp[:rows, :cols] = w

    num_tiles = padded_rows // 32
    num_groups = padded_cols // 4
    tile_bytes = align_up(num_groups * 20, NBLX_ALIGN)
    out = bytearray(num_tiles * tile_bytes)

    signed_pats = np.vstack([SHERRY_PATTERNS, -SHERRY_PATTERNS[1:]])
    pat_idx = np.concatenate([np.arange(16, dtype=np.uint8), np.arange(1, 16, dtype=np.uint8)])
    pat_sgn = np.concatenate([np.zeros(16, dtype=np.uint32), np.ones(15, dtype=np.uint32)])

    wt = wp.reshape(num_tiles, 32, num_groups, 4)
    bit_weights = (np.uint32(1) << np.arange(32, dtype=np.uint32)).reshape(32, 1)
    for t in range(num_tiles):
        dists = np.sum(
            np.abs(wt[t, :, :, None, :].astype(np.int16) - signed_pats[None, None, :, :].astype(np.int16)),
            axis=-1,
        )
        best = np.argmin(dists, axis=-1)
        idx = pat_idx[best]
        sgn = pat_sgn[best]

        nibbles = (idx[:16, :] & 0x0F) | ((idx[16:, :] & 0x0F) << 4)
        sm = np.sum(sgn * bit_weights, axis=0, dtype=np.uint32)

        base = t * tile_bytes
        nib_t = np.ascontiguousarray(nibbles.T)
        for g in range(num_groups):
            off = base + g * 20
            out[off:off + 16] = nib_t[g].tobytes()
            struct.pack_into("<I", out, off + 16, int(sm[g]))

    return bytes(out), padded_rows, padded_cols


def pack_col_major_relu2(w: np.ndarray):
    rows, cols = w.shape
    padded_rows = ((rows + 63) // 64) * 64
    wp = np.zeros((padded_rows, cols), dtype=np.int8)
    wp[:rows, :cols] = w

    codes = np.zeros_like(wp, dtype=np.uint8)
    codes[wp > 0] = 1
    codes[wp < 0] = 2

    num_tiles = padded_rows // 64
    tile_bytes = align_up(cols * 16, NBLX_ALIGN)
    out = bytearray(num_tiles * tile_bytes)

    ct = codes.reshape(num_tiles, 4, 16, cols)
    packed = (ct[:, 0, :, :] | (ct[:, 1, :, :] << 2) | (ct[:, 2, :, :] << 4) | (ct[:, 3, :, :] << 6)).astype(np.uint8)
    for t in range(num_tiles):
        raw = np.ascontiguousarray(packed[t].T).tobytes()
        off = t * tile_bytes
        out[off:off + len(raw)] = raw

    return bytes(out), padded_rows, cols


def pack_fp32_raw(arr: np.ndarray):
    a = np.ascontiguousarray(arr.astype(np.float32), dtype="<f4")
    if a.ndim == 1:
        r, c = a.shape[0], 1
    else:
        r, c = a.shape[0], a.shape[1]
    return a.tobytes(), r, c


def pack_q4_0_embed(w_fp: np.ndarray):
    """Quantize [vocab_size, hidden_size] to ShortlistLMHead Q4_0 layout (2B bf16 scale + 16B packed nibbles per 32 weights)."""
    rows, cols = w_fp.shape
    if cols % 64 != 0:
        raise ValueError(f"Q4_0_EMBED requires hidden_size divisible by 64, got {cols}")
    blocks_per_row = cols // 32
    out = bytearray(rows * blocks_per_row * 18)
    chunk_rows = 4096

    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        blk = w_fp[r0:r1].astype(np.float32).reshape(r1 - r0, blocks_per_row, 32)
        max_a = np.max(np.abs(blk), axis=-1)
        scale = np.where(max_a > 1e-12, max_a / 7.0, 0.0).astype(np.float32)
        inv_s = np.where(scale > 0.0, 1.0 / scale, 0.0).astype(np.float32)

        # Upper 16 bits of IEEE-754 float32 = bf16 scale (matches C++ fp32_to_bf16)
        s_u32 = np.ascontiguousarray(scale, dtype="<f4").view("<u4")
        s_bf16 = (s_u32 >> 16).astype("<u2")

        q = np.clip(np.rint(blk * inv_s[:, :, None]).astype(np.int32) + 8, 0, 15).astype(np.uint8)
        nib = (q[:, :, :16] | (q[:, :, 16:] << 4)).astype(np.uint8)  # [B, blocks, 16]

        # Interleave 2-byte bf16 scale + 16-byte nibbles per block
        blk_bytes = np.empty((r1 - r0, blocks_per_row, 18), dtype=np.uint8)
        blk_bytes[:, :, 0:2] = s_bf16.view(np.uint8).reshape(r1 - r0, blocks_per_row, 2)
        blk_bytes[:, :, 2:18] = nib

        dst_off = r0 * blocks_per_row * 18
        raw = blk_bytes.tobytes()
        out[dst_off:dst_off + len(raw)] = raw

    return bytes(out), rows, cols


def write_nblx(path: str, records: list):
    num_tensors = len(records)
    header_size = 16
    record_size = 144  # Matches C++ sizeof(NblxTensorRecord) including 4B pad before uint64_t data_offset
    assert struct.calcsize("<64siiiiB3sffIQQQQQQ") == record_size
    cur_offset = align_up(header_size + num_tensors * record_size, NBLX_ALIGN)

    with open(path, "wb") as f:
        f.write(struct.pack("<IIII", NBLX_MAGIC, NBLX_VERSION, num_tensors, 0))
        offsets = []
        for rec in records:
            offsets.append(cur_offset)
            name_b = rec["name"].encode("utf-8")[:63].ljust(64, b"\x00")
            f.write(struct.pack(
                "<64siiiiB3sffIQQQQQQ",
                name_b,
                rec["rows"], rec["cols"], rec["padded_rows"], rec["padded_cols"],
                rec["mode"], b"\x00\x00\x00",
                float(rec["scale"]), float(rec["sparsity"]),
                0,
                cur_offset, len(rec["data"]),
                0, 0, 0, 0,
            ))
            cur_offset = align_up(cur_offset + len(rec["data"]), NBLX_ALIGN)

        pos = header_size + num_tensors * record_size
        for rec, off in zip(records, offsets):
            if off > pos:
                f.write(b"\x00" * (off - pos))
                pos = off
            f.write(rec["data"])
            pos += len(rec["data"])


def pack_tensor_auto(name: str, w_tern: np.ndarray, scale: float, sherry_threshold: float):
    sparsity = float(np.mean(w_tern == 0))
    is_down = name.endswith("down_proj.weight") or name.endswith("down_proj")
    if is_down:
        mode = MODE_COL_MAJOR_RELU2_SKIP
        data, pr, pc = pack_col_major_relu2(w_tern)
    elif sparsity >= sherry_threshold:
        mode = MODE_SHERRY_125
        data, pr, pc = pack_sherry_125(w_tern)
    else:
        mode = MODE_TL2_ALIGNED
        data, pr, pc = pack_tl2_aligned(w_tern)

    return {
        "name": name, "rows": w_tern.shape[0], "cols": w_tern.shape[1],
        "padded_rows": pr, "padded_cols": pc, "mode": mode,
        "scale": scale, "sparsity": sparsity, "data": data,
    }


def gpt2_unicode_to_bytes():
    """Inverse of OpenAI/HF ByteLevel BPE bytes_to_unicode()."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def decode_bpe_piece(piece: str, u2b: dict) -> bytes:
    out = bytearray()
    for ch in piece:
        if ch in u2b:
            out.append(u2b[ch])
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def write_ntok(path: str, id_to_bytes: list, merges: list, bos_id: int, eos_id: int, eot_id: int):
    with open(path, "wb") as f:
        f.write(struct.pack("<IIIIiii", NTOK_MAGIC, NTOK_VERSION, len(id_to_bytes), len(merges), bos_id, eos_id, eot_id))
        for b in id_to_bytes:
            if len(b) > 65535:
                b = b[:65535]
            f.write(struct.pack("<H", len(b)))
            f.write(b)
        for a, b_id, merged in merges:
            f.write(struct.pack("<iii", a, b_id, merged))


def export_ntok_from_hf(tokenizer_json: str, out_ntok: str):
    with open(tokenizer_json, "r", encoding="utf-8") as f:
        tj = json.load(f)

    vocab = tj.get("model", {}).get("vocab", {})
    added = tj.get("added_tokens", [])
    max_id = max(vocab.values()) if vocab else 0
    for tok in added:
        if tok.get("id", -1) > max_id:
            max_id = tok["id"]
    vocab_size = max_id + 1

    u2b = gpt2_unicode_to_bytes()
    id_to_bytes = [b""] * vocab_size
    str_to_id = {}

    for piece, tid in vocab.items():
        id_to_bytes[tid] = decode_bpe_piece(piece, u2b)
        str_to_id[piece] = tid

    bos_id, eos_id, eot_id = 128000, 128001, 128009
    for tok in added:
        tid = tok["id"]
        content = tok.get("content", "")
        id_to_bytes[tid] = content.encode("utf-8")
        str_to_id[content] = tid
        if content in ("<|begin_of_text|>", "<s>"):
            bos_id = tid
        elif content in ("<|end_of_text|>", "</s>"):
            eos_id = tid
        elif content == "<|eot_id|>":
            eot_id = tid

    merges_raw = tj.get("model", {}).get("merges", [])
    merges = []
    for m in merges_raw:
        if isinstance(m, list) and len(m) == 2:
            s_a, s_b = m[0], m[1]
        elif isinstance(m, str):
            parts = m.split(" ")
            if len(parts) != 2:
                continue
            s_a, s_b = parts[0], parts[1]
        else:
            continue
        ab = s_a + s_b
        if s_a in str_to_id and s_b in str_to_id and ab in str_to_id:
            merges.append((str_to_id[s_a], str_to_id[s_b], str_to_id[ab]))

    write_ntok(out_ntok, id_to_bytes, merges, bos_id, eos_id, eot_id)
    print(f"Exported .ntok v1 tokenizer (vocab={vocab_size}, merges={len(merges)}, bos={bos_id}, eos={eos_id}, eot={eot_id}) -> {out_ntok}")


def load_safetensor_array(f_handle, key: str, use_torch: bool) -> np.ndarray:
    t = f_handle.get_tensor(key)
    if use_torch:
        import torch
        if t.dtype == torch.bfloat16:
            return t.float().cpu().numpy()
        return t.cpu().numpy()
    return t


def convert_safetensors(input_path: str, output_path: str, tokenizer_out: str, sherry_threshold: float):
    try:
        from safetensors import safe_open
    except ImportError:
        sys.exit("ERROR: `safetensors` package required (`pip install safetensors`).")

    if os.path.isdir(input_path):
        st_files = sorted(glob.glob(os.path.join(input_path, "*.safetensors")))
        if not st_files:
            sys.exit(f"ERROR: No .safetensors files found in {input_path}")
        tok_json = os.path.join(input_path, "tokenizer.json")
        if os.path.isfile(tok_json):
            ntok_path = tokenizer_out or (os.path.splitext(output_path)[0] + ".ntok")
            export_ntok_from_hf(tok_json, ntok_path)
    else:
        st_files = [input_path]

    ternary_suffixes = (
        "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    )
    norm_suffixes = (
        "input_layernorm.weight",
        "attn_sub_norm.weight", "self_attn.inner_attn_ln.weight",
        "post_attention_layernorm.weight",
        "ffn_sub_norm.weight", "mlp.ffn_layernorm.weight",
        "model.norm.weight",
    )

    use_torch = False
    try:
        import torch  # noqa: F401
        use_torch = True
    except ImportError:
        use_torch = False

    records = []
    seen_embed = False
    for st_file in st_files:
        fw = "pt" if use_torch else "numpy"
        with safe_open(st_file, framework=fw) as f:
            keys = list(f.keys())
            key_set = set(keys)
            for k in keys:
                if k.endswith(ternary_suffixes):
                    arr = load_safetensor_array(f, k, use_torch)
                    if arr.ndim != 2:
                        continue
                    if arr.dtype == np.uint8:
                        wq = unpack_hf_bitnet_uint8(arr)
                        scale_key = k + "_scale"
                        if scale_key in key_set:
                            sc_arr = load_safetensor_array(f, scale_key, use_torch)
                            gamma = float(np.mean(sc_arr.astype(np.float32)))
                        else:
                            gamma = 1.0
                    else:
                        wq, gamma = quantize_absmean_ternary(arr)
                    rec = pack_tensor_auto(k, wq, gamma, sherry_threshold)
                    records.append(rec)
                    bpw = (len(rec["data"]) * 8.0) / (rec["rows"] * rec["cols"])
                    print(f"  [ternary] {k:46s} [{rec['rows']}x{rec['cols']}] p={rec['sparsity']:.2f} mode={rec['mode']} ({bpw:.2f} bpw)")
                elif k.endswith(norm_suffixes):
                    arr = load_safetensor_array(f, k, use_torch)
                    data, r, c = pack_fp32_raw(arr)
                    records.append({
                        "name": k, "rows": r, "cols": c,
                        "padded_rows": r, "padded_cols": c,
                        "mode": MODE_FP32_RAW, "scale": 1.0, "sparsity": 0.0, "data": data,
                    })
                    print(f"  [fp32]    {k:46s} [{r}x{c}]")
                elif (k == "model.embed_tokens.weight" or k == "lm_head.weight") and not seen_embed:
                    arr = load_safetensor_array(f, k, use_torch)
                    data, r, c = pack_q4_0_embed(arr)
                    records.append({
                        "name": k, "rows": r, "cols": c,
                        "padded_rows": r, "padded_cols": c,
                        "mode": MODE_Q4_0_EMBED, "scale": 1.0, "sparsity": 0.0, "data": data,
                    })
                    seen_embed = True
                    print(f"  [q4_0]    {k:46s} [{r}x{c}] ({len(data)/(1024*1024):.2f} MB)")

    write_nblx(output_path, records)
    print(f"Saved {len(records)} tensors -> {output_path} ({os.path.getsize(output_path)/(1024*1024):.2f} MB)")


def generate_synthetic(output_path: str, tokenizer_out: str, num_layers: int, hidden: int, intermediate: int, vocab: int, sherry_threshold: float, seed: int):
    rng = np.random.default_rng(seed)

    def rand_tern(r, c, p):
        u = rng.random((r, c), dtype=np.float32)
        w = np.zeros((r, c), dtype=np.int8)
        nz = u >= p
        w[nz] = np.where(rng.random(np.sum(nz)) < 0.5, 1, -1).astype(np.int8)
        return w

    kv_dim = max(64, hidden // 4)
    records = []

    for l in range(num_layers):
        prefix = f"model.layers.{l}"
        specs = [
            (f"{prefix}.self_attn.q_proj.weight", hidden, hidden, 0.42),
            (f"{prefix}.self_attn.k_proj.weight", kv_dim, hidden, 0.65),
            (f"{prefix}.self_attn.v_proj.weight", kv_dim, hidden, 0.42),
            (f"{prefix}.self_attn.o_proj.weight", hidden, hidden, 0.62),
            (f"{prefix}.mlp.gate_proj.weight",    intermediate, hidden, 0.42),
            (f"{prefix}.mlp.up_proj.weight",      intermediate, hidden, 0.42),
            (f"{prefix}.mlp.down_proj.weight",    hidden, intermediate, 0.45),
        ]
        for name, r, c, p in specs:
            wt = rand_tern(r, c, p)
            rec = pack_tensor_auto(name, wt, 0.05, sherry_threshold)
            records.append(rec)

        for n_name, n_len in [
            (f"{prefix}.input_layernorm.weight", hidden),
            (f"{prefix}.attn_sub_norm.weight", hidden),
            (f"{prefix}.post_attention_layernorm.weight", hidden),
            (f"{prefix}.ffn_sub_norm.weight", intermediate),
        ]:
            data, r, c = pack_fp32_raw(np.ones(n_len, dtype=np.float32))
            records.append({
                "name": n_name, "rows": r, "cols": c,
                "padded_rows": r, "padded_cols": c,
                "mode": MODE_FP32_RAW, "scale": 1.0, "sparsity": 0.0, "data": data,
            })

    # Final norm + tied Q4_0 embed_tokens/LM head
    data, r, c = pack_fp32_raw(np.ones(hidden, dtype=np.float32))
    records.append({
        "name": "model.norm.weight", "rows": r, "cols": c,
        "padded_rows": r, "padded_cols": c,
        "mode": MODE_FP32_RAW, "scale": 1.0, "sparsity": 0.0, "data": data,
    })

    embed_fp = rng.normal(0.0, 0.15, size=(vocab, hidden)).astype(np.float32)
    q4_data, er, ec = pack_q4_0_embed(embed_fp)
    records.append({
        "name": "model.embed_tokens.weight", "rows": er, "cols": ec,
        "padded_rows": er, "padded_cols": ec,
        "mode": MODE_Q4_0_EMBED, "scale": 1.0, "sparsity": 0.0, "data": q4_data,
    })

    write_nblx(output_path, records)
    print(f"Generated synthetic v1.1 .nblx ({num_layers} layers, hidden={hidden}, vocab={vocab}, {len(records)} tensors) -> {output_path}")

    # Generate matching .ntok v1 synthetic BPE tokenizer
    ntok_path = tokenizer_out or (os.path.splitext(output_path)[0] + ".ntok")
    id_to_bytes = [bytes([i]) for i in range(256)]
    merges = []
    # Add printable word tokens for IDs 256..vocab-1
    words = [b"Hello", b" NIBBLX", b" BitNet", b" Ternary", b" AVX2", b" fast", b" CPU", b" AI"]
    for i in range(256, vocab):
        if i - 256 < len(words):
            id_to_bytes.append(words[i - 256])
        else:
            id_to_bytes.append(f" w{i}".encode("ascii"))
    # Add a valid BPE merge for "He" -> 260 (if vocab > 265)
    if vocab > 265:
        id_to_bytes[264] = b"He"
        merges.append((ord("H"), ord("e"), 264))
    write_ntok(ntok_path, id_to_bytes, merges, bos_id=1, eos_id=2, eot_id=-1)
    print(f"Generated synthetic v1.1 .ntok (vocab={vocab}, merges={len(merges)}) -> {ntok_path}")


def main():
    ap = argparse.ArgumentParser(description="NIBBLX-Ternary v1.1 .nblx + .ntok Converter")
    ap.add_argument("--input", type=str, help="Input HuggingFace model directory or .safetensors file")
    ap.add_argument("--tokenizer-json", type=str, help="Optional standalone HuggingFace tokenizer.json to export to .ntok")
    ap.add_argument("--output", type=str, required=True, help="Output .nblx file path")
    ap.add_argument("--tokenizer-out", type=str, default="", help="Output .ntok file path (default: <output_stem>.ntok)")
    ap.add_argument("--synthetic", action="store_true", help="Generate offline runnable multi-layer synthetic .nblx + .ntok")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--intermediate", type=int, default=640)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--sherry-threshold", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.synthetic:
        generate_synthetic(args.output, args.tokenizer_out, args.layers, args.hidden, args.intermediate, args.vocab, args.sherry_threshold, args.seed)
    elif args.input:
        convert_safetensors(args.input, args.output, args.tokenizer_out, args.sherry_threshold)
        if args.tokenizer_json:
            ntok_path = args.tokenizer_out or (os.path.splitext(args.output)[0] + ".ntok")
            export_ntok_from_hf(args.tokenizer_json, ntok_path)
    else:
        ap.error("Specify either --input <hf_dir_or_safetensors> or --synthetic")


if __name__ == "__main__":
    main()
