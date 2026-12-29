#!/usr/bin/env python3
"""Bit-exact conversion of hy_v4_next_dfly GGUF to maya-hy4's hy_v4_flash_dfly layout.

- Rename general.architecture/type and hy_v4_next_dfly.* keys -> hy_v4_flash_dfly.*
- Rename blk.<i>.* -> model.dfly_layers.<i>.* and global dfly_* -> model.dfly_layers.<old>*
- Merge per-layer attn_k_b [192,512,32] + attn_v_b [512,256,32] (both Q8_0) into
  self_attn.kv_b_proj [512,14336] with the exact head-major layout maya-hy4 reads
  (dfly_kvb_k_row/dfly_kvb_v_row in src/hy4/hy4_plan.hpp):
    * attn_k_b flattens as [H=32][KL=512][nope=192]; each head's (512,192) matrix is
      transposed to (192,512) and Q8_0 requantized per 32-value row block
    * attn_v_b flattens as [H=32][v=256][KL=512]; each head's 256 rows of 16 Q8_0
      blocks are copied verbatim
    * for each head: 192 k rows then 256 v rows, 448 rows x 512 values total
All other tensor bytes are copied verbatim.
"""
import array, importlib.util, pathlib, struct, sys

PACK = '/mnt/data_ssd/LLM/project-maya-main-v1243/tools/hy4/pack_gguf.py'
spec = importlib.util.spec_from_file_location('pack_gguf', PACK)
pkg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pkg)

SRC = pathlib.Path('/mnt/data_ssd/LLM/models/Hy4.1-flash-GSQ-RCO-IQ2_S/dfly-Hy4.1-flash-Q8_0.gguf')
DST = pathlib.Path('/mnt/data_ssd/LLM/project-maya-run/hy41-gsq-rco-iq2s-pack/dfly-maya.gguf')

LAYER_MAP = {
    'attn_norm.weight': 'input_layernorm.weight',
    'ffn_down.weight': 'mlp.down_proj.weight',
    'ffn_gate.weight': 'mlp.gate_proj.weight',
    'ffn_up.weight': 'mlp.up_proj.weight',
    'ffn_norm.weight': 'post_attention_layernorm.weight',
    'attn_kv_a_norm.weight': 'self_attn.kv_a_layernorm.weight',
    'attn_kv_a_mqa.weight': 'self_attn.kv_a_proj_with_mqa.weight',
    'attn_sinks.weight': 'self_attn.learnable_sink_param',
    'attn_gate.weight': 'self_attn.linear_gate.weight',
    'attn_output.weight': 'self_attn.o_proj.weight',
    'post_attention_norm.weight': 'self_attn.post_proj_norm.weight',
    'attn_q_a_norm.weight': 'self_attn.q_a_layernorm.weight',
    'attn_q_a.weight': 'self_attn.q_a_proj.weight',
    'attn_q_b.weight': 'self_attn.q_b_proj.weight',
}
GLOBAL_MAP = {
    'dfly_confidence.bias': 'confidence_head.proj.bias',
    'dfly_confidence.weight': 'confidence_head.proj.weight',
    'output_norm.weight': 'final_norm.weight',
    'dfly_correction_down.weight': 'logit_correction.down_proj.weight',
    'dfly_correction_enorm.weight': 'logit_correction.embed_norm.weight',
    'dfly_correction_gate.weight': 'logit_correction.gate_proj.weight',
    'dfly_correction_hnorm.weight': 'logit_correction.hidden_norm.weight',
    'dfly_correction_out.weight': 'logit_correction.out_proj.weight',
    'dfly_correction_scale.weight': 'logit_correction.slot_scale',
    'dfly_correction_up.weight': 'logit_correction.up_proj.weight',
    'dfly_fusion_eh.weight': 'mtp_fusion.eh_proj.weight',
    'dfly_fusion_enorm.weight': 'mtp_fusion.enorm.weight',
    'dfly_fusion_gate.weight': 'mtp_fusion.gate',
    'dfly_fusion_gate1.weight': 'mtp_fusion.gate1',
    'dfly_fusion_gate2.weight': 'mtp_fusion.gate2',
    'dfly_fusion_hnorm.weight': 'mtp_fusion.hnorm.weight',
}
PREFIX = 'model.dfly_layers.'

g = pkg.Gguf(SRC)
align = int(g.kv.get('general.alignment', 32))
by_name = {n: (t, d, o) for n, t, d, o in g.tensors}
assert set(LAYER_MAP) | {'attn_k_b.weight', 'attn_v_b.weight'} == \
       {n[6:] for n in by_name if n.startswith('blk.0.')}
assert set(GLOBAL_MAP) == {n for n in by_name if not n.startswith('blk.')}

newkv = {}
for k, v in g.kv.items():
    if k == 'general.architecture': v = 'hy_v4_flash_dfly'
    elif k == 'general.type': v = 'drafter'
    elif k.startswith('hy_v4_next_dfly.'): k = 'hy_v4_flash_dfly.' + k[len('hy_v4_next_dfly.'):]
    if k == 'hy_v4_flash_dfly.has_confidence_head': k = 'hy_v4_flash_dfly.confidence_head'
    newkv[k] = v
# The engine's hy_v4_flash_dfly geometry flags (matching the release's dfly2.1 layout)
newkv.update({'hy_v4_flash_dfly.hidden_correction': False,
              'hy_v4_flash_dfly.logit_correction': True,
              'hy_v4_flash_dfly.confidence_head_with_lc': True,
              'hy_v4_flash_dfly.sample_from_anchor': True,
              'hy_v4_flash_dfly.mask_token_id': 120009,
              'hy_v4_flash_dfly.num_speculative_tokens': 7})

def bytes_of(t, d, off):
    nel = 1
    for x in d: nel *= x
    _, per, bpb = pkg.TYPES[t]
    assert nel % per == 0
    b = nel // per * bpb
    with SRC.open('rb') as f:
        f.seek(g.data_start + off)
        raw = f.read(b)
    assert len(raw) == b
    return raw

H, KL, NOPE, VM = 32, 512, 192, 256
Q8B = 34          # Q8_0: fp16 d (2 B) + int8 qs[32] (32 B)
ROW = KL // 32 * Q8B   # 544 B per 512-value row

def q8_dequant(raw, nval):
    out = array.array('f')
    for b in range(nval // 32):
        d = struct.unpack_from('<e', raw, b * Q8B)[0]
        out.extend(d * q for q in struct.unpack_from('<32b', raw, b * Q8B + 2))
    return out

def q8_quant_row(vals):
    out = bytearray()
    for b in range(KL // 32):
        chunk = vals[b * 32:(b + 1) * 32]
        amax = max(abs(x) for x in chunk)
        dh = struct.pack('<e', amax / 127.0 if amax > 0 else 1e-6)
        d = struct.unpack('<e', dh)[0]
        qs = [max(-127, min(127, int(round(x / d)))) for x in chunk]
        out += dh + struct.pack('<32b', *qs)
    return bytes(out)

def merge_kv_b(kb, vb):
    # source attn_k_b: [H][KL][NOPE] (32 * 512 * 192 values), Q8_0
    # source attn_v_b: [H][VM][KL]   (32 * 256 * 512 values), Q8_0
    assert len(kb) == H * KL * NOPE // 32 * Q8B and len(vb) == H * VM * KL // 32 * Q8B
    out = bytearray()
    k_head = KL * NOPE // 32 * Q8B
    v_head = VM * ROW
    for h in range(H):
        kf = q8_dequant(kb[h * k_head:(h + 1) * k_head], KL * NOPE)
        # transpose (KL, NOPE) -> (NOPE, KL); engine's dfly_k_b() transposes these back
        for r in range(NOPE):
            out += q8_quant_row(kf[r::NOPE])
        out += vb[h * v_head:(h + 1) * v_head]
    assert len(out) == H * (NOPE + VM) * ROW
    return bytes(out)

items = []   # (name, type, dims, bytes)
for il in range(5):
    for old, new in LAYER_MAP.items():
        t, d, o = by_name['blk.%d.%s' % (il, old)]
        items.append((PREFIX + '%d.%s' % (il, new), t, d, bytes_of(t, d, o)))
    tk, dk, ok = by_name['blk.%d.attn_k_b.weight' % il]
    tv, dv, ov = by_name['blk.%d.attn_v_b.weight' % il]
    assert tk == tv == 8 and dk == [192, 512, 32] and dv == [512, 256, 32]
    merged = merge_kv_b(bytes_of(tk, dk, ok), bytes_of(tv, dv, ov))
    items.append((PREFIX + '%d.self_attn.kv_b_proj.weight' % il, 8, [512, 14336], merged))
for old, new in GLOBAL_MAP.items():
    t, d, o = by_name[old]
    items.append((PREFIX + new, t, d, bytes_of(t, d, o)))
assert len(items) == 91

# Write GGUF (kv types: 8=str, 9=array, 4=u32, 5=i32, 6=f32, 7=bool, 10=u64, 11=i64, 12=f64)
KV_SCALAR = {str: (8, lambda f, v: f.write(struct.pack('<Q', len(v.encode())) + v.encode())),
             bool: (7, lambda f, v: f.write(struct.pack('<?', v))),
             int: (5, lambda f, v: f.write(struct.pack('<i', v))),
             float: (6, lambda f, v: f.write(struct.pack('<f', v)))}

def write_val(f, v):
    if isinstance(v, str): f.write(struct.pack('<IQ', 8, len(v.encode())) + v.encode())
    elif isinstance(v, bool): f.write(struct.pack('<I?', 7, v))
    elif isinstance(v, int): f.write(struct.pack('<Ii', 5, v))
    elif isinstance(v, float): f.write(struct.pack('<If', 6, v))
    elif isinstance(v, list):
        if not v: f.write(struct.pack('<IIQ', 9, 6, 0))
        elif isinstance(v[0], str):
            f.write(struct.pack('<IIQ', 9, 8, len(v)))
            for x in v: f.write(struct.pack('<Q', len(x.encode())) + x.encode())
        elif isinstance(v[0], int):
            f.write(struct.pack('<IIQ', 9, 5, len(v)))
            for x in v: f.write(struct.pack('<i', x))
        elif isinstance(v[0], float):
            f.write(struct.pack('<IIQ', 9, 6, len(v)))
            for x in v: f.write(struct.pack('<f', x))
        else: raise SystemExit('bad kv list %r' % (v[:2],))
    else: raise SystemExit('bad kv type %r' % type(v))

DST.parent.mkdir(parents=True, exist_ok=True)
with DST.open('wb') as f:
    f.write(b'GGUF' + struct.pack('<IQQ', 3, len(items), len(newkv)))
    for k, v in newkv.items():
        f.write(struct.pack('<Q', len(k.encode())) + k.encode())
        write_val(f, v)
    # GGUF v3: tensor infos follow the KV section directly; alignment padding goes before tensor data only
    data_len = 0
    for name, typ, dims, raw in items:
        f.write(struct.pack('<Q', len(name.encode())) + name.encode())
        f.write(struct.pack('<I', len(dims)) + struct.pack('<%dQ' % len(dims), *dims))
        f.write(struct.pack('<IQ', typ, data_len))
        data_len += len(raw)
        data_len += (-data_len) % align
    pad = (-f.tell()) % align
    if pad: f.write(b'\0' * pad)
    for name, typ, dims, raw in items:
        f.write(raw)
        pad = (-len(raw)) % align
        if pad: f.write(b'\0' * pad)

v = pkg.Gguf(DST)
print('WROTE', DST, DST.stat().st_size, 'bytes;', len(v.tensors), 'tensors; arch=', v.kv.get('general.architecture'), 'type=', v.kv.get('general.type'))
