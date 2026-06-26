#!/usr/bin/env python3
"""Generate numpy reference fixtures for crucible-model parity tests (CLAUDE.md §2.5).

Dev-only oracle (numpy is NOT a shipped dependency; it lives here in reference/ per
§2.1). Independently implements §6 RoPE and grouped-query causal attention, then emits
the inputs + expected outputs as Rust `const` data. The Rust kernels in
crates/crucible-model/src/{rope,attention}.rs must match these to 1e-3.

Run:  python3 reference/gen_model_fixtures.py
Output (committed):  crates/crucible-model/tests/fixtures/parity_data.rs
"""

import os
import numpy as np

OUT = os.path.join(
    os.path.dirname(__file__),
    "..",
    "crates",
    "crucible-model",
    "tests",
    "fixtures",
    "parity_data.rs",
)


def apply_rope(x, pos, n_heads, head_dim, rope_dims, theta):
    """§6 RoPE: rotate consecutive pairs (x[2i], x[2i+1]) by pos * theta^(-2i/rope_dims)."""
    x = x.astype(np.float32).copy()
    half = rope_dims // 2
    for h in range(n_heads):
        base = h * head_dim
        for i in range(half):
            freq = np.float32(theta) ** np.float32(-2.0 * i / rope_dims)
            angle = np.float32(pos) * freq
            c, s = np.cos(angle), np.sin(angle)
            a = base + 2 * i
            x0, x1 = x[a], x[a + 1]
            x[a] = x0 * c - x1 * s
            x[a + 1] = x0 * s + x1 * c
    return x


def attention(q, k, v, n_heads, n_kv_heads, head_dim, seq_len):
    """Causal GQA scaled-dot-product attention over a full KV cache of seq_len rows."""
    kv_dim = n_kv_heads * head_dim
    group = n_heads // n_kv_heads
    scale = np.float32(1.0 / np.sqrt(head_dim))
    out = np.zeros(n_heads * head_dim, dtype=np.float32)
    for h in range(n_heads):
        kv = h // group
        qh = q[h * head_dim : (h + 1) * head_dim]
        scores = np.zeros(seq_len, dtype=np.float32)
        for j in range(seq_len):
            off = j * kv_dim + kv * head_dim
            scores[j] = np.dot(qh, k[off : off + head_dim]) * scale
        m = scores.max()
        e = np.exp(scores - m)
        scores = (e / e.sum()).astype(np.float32)
        for j in range(seq_len):
            off = j * kv_dim + kv * head_dim
            out[h * head_dim : (h + 1) * head_dim] += scores[j] * v[off : off + head_dim]
    return out


def matmul_bt(a, w, k, n):
    """out[o] = dot(a, w[o*k:(o+1)*k]); w is row-major [n, k]."""
    out = np.zeros(n, dtype=np.float32)
    for o in range(n):
        out[o] = np.dot(a.astype(np.float32), w[o * k : (o + 1) * k].astype(np.float32))
    return out.astype(np.float32)


def rmsnorm(x, g, eps):
    x = x.astype(np.float32)
    ms = np.float32(np.mean(x * x))
    scale = np.float32(1.0 / np.sqrt(ms + np.float32(eps)))
    return (x * scale * g.astype(np.float32)).astype(np.float32)


def swiglu(h, wg, wu, wd, d, ffn):
    gate = matmul_bt(h, wg, d, ffn)
    up = matmul_bt(h, wu, d, ffn)
    act = (gate / (np.float32(1.0) + np.exp(-gate))).astype(np.float32) * up
    return matmul_bt(act.astype(np.float32), wd, ffn, d)


def forward(tokens, w, c):
    """Full Llama forward; returns next-token logits after the last token."""
    d, nl, nh, nkv, hd, ffn, vocab, eps, theta = (
        c["d"], c["nl"], c["nh"], c["nkv"], c["hd"], c["ffn"], c["vocab"], c["eps"], c["theta"],
    )
    q_dim, kv_dim = nh * hd, nkv * hd
    kc = [np.zeros(0, np.float32) for _ in range(nl)]
    vc = [np.zeros(0, np.float32) for _ in range(nl)]
    logits = None
    for pos, tok in enumerate(tokens):
        x = w["token_embd"][tok * d : (tok + 1) * d].astype(np.float32).copy()
        for l in range(nl):
            h = rmsnorm(x, w["attn_norm"][l], eps)
            q = apply_rope(matmul_bt(h, w["wq"][l], d, q_dim), pos, nh, hd, hd, theta)
            k = apply_rope(matmul_bt(h, w["wk"][l], d, kv_dim), pos, nkv, hd, hd, theta)
            v = matmul_bt(h, w["wv"][l], d, kv_dim)
            kc[l] = np.concatenate([kc[l], k])
            vc[l] = np.concatenate([vc[l], v])
            seq = len(kc[l]) // kv_dim
            attn = attention(q, kc[l], vc[l], nh, nkv, hd, seq)
            x = (x + matmul_bt(attn, w["wo"][l], q_dim, d)).astype(np.float32)
            h2 = rmsnorm(x, w["ffn_norm"][l], eps)
            x = (
                x + swiglu(h2, w["w_gate"][l], w["w_up"][l], w["w_down"][l], d, ffn)
            ).astype(np.float32)
        xf = rmsnorm(x, w["output_norm"], eps)
        logits = matmul_bt(xf, w["output"], d, vocab)
    return logits


def arr(a):
    return ", ".join(f"{float(x):.9e}" for x in np.asarray(a, dtype=np.float32))


def main():
    # --- RoPE fixture ---
    r_heads, r_hd, r_dims, r_theta, r_pos = 2, 4, 4, 10000.0, 3
    r_in = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8], dtype=np.float32)
    r_out = apply_rope(r_in, r_pos, r_heads, r_hd, r_dims, r_theta)

    # --- Attention fixture (GQA: 2 query heads, 1 kv head) ---
    a_heads, a_kv, a_hd, a_seq = 2, 1, 4, 3
    a_q = np.array([0.2, -0.5, 0.1, 0.4, -0.3, 0.6, 0.2, -0.1], dtype=np.float32)
    a_k = np.array(
        [0.1, 0.2, -0.1, 0.0, 0.3, -0.2, 0.4, 0.1, -0.2, 0.5, 0.0, 0.3], dtype=np.float32
    )
    a_v = np.array(
        [1.0, 0.0, -1.0, 2.0, 0.5, 0.5, 0.0, 1.0, -0.5, 1.5, 2.0, -1.0], dtype=np.float32
    )
    a_out = attention(a_q, a_k, a_v, a_heads, a_kv, a_hd, a_seq)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("// @generated by reference/gen_model_fixtures.py — DO NOT EDIT.\n")
        f.write("// numpy reference for CLAUDE.md §6 RoPE + GQA attention; the Rust\n")
        f.write("// implementations are checked against these to 1e-3 (§2.5).\n\n")
        f.write(f"const ROPE_N_HEADS: usize = {r_heads};\n")
        f.write(f"const ROPE_HEAD_DIM: usize = {r_hd};\n")
        f.write(f"const ROPE_DIMS: usize = {r_dims};\n")
        f.write(f"const ROPE_THETA: f32 = {r_theta};\n")
        f.write(f"const ROPE_POS: usize = {r_pos};\n")
        f.write(f"const ROPE_INPUT: &[f32] = &[{arr(r_in)}];\n")
        f.write(f"const ROPE_EXPECTED: &[f32] = &[{arr(r_out)}];\n\n")
        f.write(f"const ATTN_N_HEADS: usize = {a_heads};\n")
        f.write(f"const ATTN_N_KV_HEADS: usize = {a_kv};\n")
        f.write(f"const ATTN_HEAD_DIM: usize = {a_hd};\n")
        f.write(f"const ATTN_SEQ_LEN: usize = {a_seq};\n")
        f.write(f"const ATTN_Q: &[f32] = &[{arr(a_q)}];\n")
        f.write(f"const ATTN_K: &[f32] = &[{arr(a_k)}];\n")
        f.write(f"const ATTN_V: &[f32] = &[{arr(a_v)}];\n")
        f.write(f"const ATTN_EXPECTED: &[f32] = &[{arr(a_out)}];\n")
    print(f"wrote {OUT}")

    # --- end-to-end forward fixture (toy 2-layer model) ---
    rng = np.random.default_rng(0)
    cfg = dict(d=4, nl=2, nh=2, nkv=1, hd=2, ffn=8, vocab=5, eps=1e-5, theta=10000.0)
    d, nl, nh, nkv, hd, ffn, vocab = (
        cfg["d"], cfg["nl"], cfg["nh"], cfg["nkv"], cfg["hd"], cfg["ffn"], cfg["vocab"],
    )
    q_dim, kv_dim = nh * hd, nkv * hd

    def rnd(n):
        return rng.uniform(-0.2, 0.2, n).astype(np.float32)

    w = dict(
        token_embd=rnd(vocab * d),
        attn_norm=[rnd(d) for _ in range(nl)],
        wq=[rnd(q_dim * d) for _ in range(nl)],
        wk=[rnd(kv_dim * d) for _ in range(nl)],
        wv=[rnd(kv_dim * d) for _ in range(nl)],
        wo=[rnd(d * q_dim) for _ in range(nl)],
        ffn_norm=[rnd(d) for _ in range(nl)],
        w_gate=[rnd(ffn * d) for _ in range(nl)],
        w_up=[rnd(ffn * d) for _ in range(nl)],
        w_down=[rnd(d * ffn) for _ in range(nl)],
        output_norm=rnd(d),
        output=rnd(vocab * d),
    )
    tokens = [1, 3]
    logits = forward(tokens, w, cfg)

    def cat(lst):
        return np.concatenate(lst).astype(np.float32)

    fw_out = os.path.join(os.path.dirname(OUT), "forward_data.rs")
    with open(fw_out, "w") as f:
        f.write("// @generated by reference/gen_model_fixtures.py — DO NOT EDIT.\n")
        f.write("// numpy reference for the full Llama forward pass on a toy model (§2.5).\n\n")
        f.write(f"const FW_N_LAYERS: usize = {nl};\n")
        f.write(f"const FW_D_MODEL: usize = {d};\n")
        f.write(f"const FW_N_HEADS: usize = {nh};\n")
        f.write(f"const FW_N_KV_HEADS: usize = {nkv};\n")
        f.write(f"const FW_FFN_DIM: usize = {ffn};\n")
        f.write(f"const FW_N_VOCAB: usize = {vocab};\n")
        f.write(f"const FW_EPS: f32 = {cfg['eps']};\n")
        f.write(f"const FW_THETA: f32 = {cfg['theta']};\n")
        f.write(f"const FW_TOKENS: &[usize] = &[{', '.join(map(str, tokens))}];\n")
        f.write(f"const FW_TOKEN_EMBD: &[f32] = &[{arr(w['token_embd'])}];\n")
        f.write(f"const FW_ATTN_NORM: &[f32] = &[{arr(cat(w['attn_norm']))}];\n")
        f.write(f"const FW_WQ: &[f32] = &[{arr(cat(w['wq']))}];\n")
        f.write(f"const FW_WK: &[f32] = &[{arr(cat(w['wk']))}];\n")
        f.write(f"const FW_WV: &[f32] = &[{arr(cat(w['wv']))}];\n")
        f.write(f"const FW_WO: &[f32] = &[{arr(cat(w['wo']))}];\n")
        f.write(f"const FW_FFN_NORM: &[f32] = &[{arr(cat(w['ffn_norm']))}];\n")
        f.write(f"const FW_W_GATE: &[f32] = &[{arr(cat(w['w_gate']))}];\n")
        f.write(f"const FW_W_UP: &[f32] = &[{arr(cat(w['w_up']))}];\n")
        f.write(f"const FW_W_DOWN: &[f32] = &[{arr(cat(w['w_down']))}];\n")
        f.write(f"const FW_OUTPUT_NORM: &[f32] = &[{arr(w['output_norm'])}];\n")
        f.write(f"const FW_OUTPUT: &[f32] = &[{arr(w['output'])}];\n")
        f.write(f"const FW_EXPECTED: &[f32] = &[{arr(logits)}];\n")
    print(f"wrote {fw_out}")


if __name__ == "__main__":
    main()
