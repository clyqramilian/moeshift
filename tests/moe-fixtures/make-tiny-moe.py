#!/usr/bin/env python3
"""Write a tiny synthetic MoE GGUF for end-to-end expert streaming tests.

    python tests/moe-fixtures/make-tiny-moe.py ARCH OUT.gguf [--seed N] [--expert-type T]

ARCH is one of qwen35moe, qwen4exp or inkling2_loop. The weights are seeded random numbers, so a
file is identical for the same arguments; it exercises execution, not model quality. Write it to a
temporary directory at test time; never commit a generated model.

The vocabulary is a byte-fallback SPM vocabulary with single letters. The output projection
scores control and byte tokens 0, so greedy text is in practice letters and spaces, one character
per token. The router and the expert weights are scaled so that routing changes from token to
token and a wrong expert changes the generated text (the test checks this with
LLAMA_MOE_SKIP_READ). The default seed keeps the test prompt's greedy continuation from settling
into a repeated letter, which would freeze the routing.

--expert-type: f32, q8_0 or mixed (default: q8_0 on odd layers, f32 on even layers, which exercises
expert groups of different strides sharing one prefill bank).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gguf-py"))
from gguf import GGMLQuantizationType, GGUFWriter  # noqa: E402
from gguf.quants import quantize  # noqa: E402

ARCHS = ("qwen35moe", "qwen4exp", "inkling2_loop")
TOKENS = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)] + ["▁"] + list("abcdefghijklmnopqrstuvwxyz")
N_SPECIAL = 3 + 256  # control and byte tokens: zero output rows


class Builder:
    def __init__(self, path: Path, arch: str, seed: int, expert_type: str):
        self.arch = arch
        self.rng = np.random.default_rng(seed)
        self.expert_type = expert_type
        self.writer = GGUFWriter(str(path), arch)
        self.key = lambda name: f"{arch}.{name}"

    def tokenizer(self) -> None:
        w = self.writer
        w.add_tokenizer_model("llama")
        w.add_token_list(TOKENS)
        w.add_token_types([2, 3, 3] + [6] * 256 + [1] * 27)
        w.add_token_scores([0.0] * len(TOKENS))
        w.add_bos_token_id(1)
        w.add_eos_token_id(2)
        w.add_unk_token_id(0)
        w.add_add_bos_token(True)
        w.add_chat_template("{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}")

    # ne is the ggml shape (fastest dimension first); numpy wants it reversed.
    def tensor(self, name: str, ne: tuple[int, ...], scale: float = 0.05, value: float | None = None,
               dtype: str = "f32") -> None:
        shape = tuple(reversed(ne))
        if value is not None:
            data = np.full(shape, value, dtype=np.float32)
        else:
            data = (self.rng.standard_normal(shape) * scale).astype(np.float32)
        if name == "output.weight":
            data[:N_SPECIAL] = 0
        if dtype == "q8_0":
            self.writer.add_tensor(name, quantize(data, GGMLQuantizationType.Q8_0), raw_dtype=GGMLQuantizationType.Q8_0)
        else:
            self.writer.add_tensor(name, data)

    def norm(self, name: str, n: int) -> None:
        self.tensor(name, (n,), value=1.0)

    def layer_expert_type(self, il: int) -> str:
        if self.expert_type == "mixed":
            return "q8_0" if il % 2 else "f32"
        return self.expert_type

    def finish(self) -> None:
        self.writer.write_header_to_file()
        self.writer.write_kv_data_to_file()
        self.writer.write_tensors_to_file()
        self.writer.close()


def qwen_common(b: Builder, n_layer: int, n_embd: int, n_expert: int, n_used: int, n_ff_exp: int) -> dict:
    """Hyperparameters shared by qwen35moe and qwen4exp: gated delta net with full attention every 4th layer."""
    w, k = b.writer, b.key
    hp = dict(n_head=4, n_head_kv=2, head_dim=16, n_rot=16, d_conv=4, d_state=16, dt_rank=4, n_group=2)
    w.add_context_length(4096)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layer)
    w.add_feed_forward_length(2 * n_ff_exp)
    w.add_head_count(hp["n_head"])
    w.add_head_count_kv(hp["n_head_kv"])
    w.add_key_length(hp["head_dim"])
    w.add_value_length(hp["head_dim"])
    w.add_rope_dimension_count(hp["n_rot"])
    w.add_array(k("rope.dimension_sections"), [3, 3, 2, 0])
    w.add_rope_freq_base(1e6)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_expert_count(n_expert)
    w.add_expert_used_count(n_used)
    w.add_uint32(k("expert_feed_forward_length"), n_ff_exp)
    w.add_uint32(k("expert_shared_feed_forward_length"), n_ff_exp)
    w.add_uint32(k("ssm.conv_kernel"), hp["d_conv"])
    w.add_uint32(k("ssm.inner_size"), hp["d_state"] * hp["dt_rank"])
    w.add_uint32(k("ssm.state_size"), hp["d_state"])
    w.add_uint32(k("ssm.time_step_rank"), hp["dt_rank"])
    w.add_uint32(k("ssm.group_count"), hp["n_group"])
    w.add_uint32(k("full_attention_interval"), 4)
    return hp


def qwen_mixer(b: Builder, il: int, n_embd: int, hp: dict) -> bool:
    """Token mixer of one qwen35moe/qwen4exp layer: gated full attention every 4th layer, otherwise a
    gated delta net. Returns True for a delta net layer."""
    t = b.tensor
    hd, nh, nkv = hp["head_dim"], hp["n_head"], hp["n_head_kv"]
    if (il + 1) % 4 == 0:
        t(f"blk.{il}.attn_q.weight", (n_embd, hd * nh * 2), 0.1)  # query and gate
        t(f"blk.{il}.attn_k.weight", (n_embd, hd * nkv), 0.1)
        t(f"blk.{il}.attn_v.weight", (n_embd, hd * nkv), 0.1)
        t(f"blk.{il}.attn_output.weight", (hd * nh, n_embd), 0.1)
        b.norm(f"blk.{il}.attn_q_norm.weight", hd)
        b.norm(f"blk.{il}.attn_k_norm.weight", hd)
        return False
    key_dim = hp["d_state"] * hp["n_group"]
    value_dim = hp["d_state"] * hp["dt_rank"]
    t(f"blk.{il}.attn_qkv.weight", (n_embd, 2 * key_dim + value_dim), 0.1)
    t(f"blk.{il}.attn_gate.weight", (n_embd, value_dim), 0.1)
    t(f"blk.{il}.ssm_conv1d.weight", (hp["d_conv"], 2 * key_dim + value_dim), 0.3)
    t(f"blk.{il}.ssm_dt.bias", (hp["dt_rank"],), 0.1)
    # A = -exp(A_log): negative, so the recurrent state decays.
    b.writer.add_tensor(f"blk.{il}.ssm_a", -np.exp(b.rng.uniform(-1.0, 0.5, hp["dt_rank"])).astype(np.float32))
    t(f"blk.{il}.ssm_beta.weight", (n_embd, hp["dt_rank"]), 0.1)
    t(f"blk.{il}.ssm_alpha.weight", (n_embd, hp["dt_rank"]), 0.1)
    b.norm(f"blk.{il}.ssm_norm.weight", hp["d_state"])
    t(f"blk.{il}.ssm_out.weight", (value_dim, n_embd), 0.1)
    return True


def qwen_moe(b: Builder, il: int, n_embd: int, n_expert: int, n_ff_exp: int) -> None:
    t, et = b.tensor, b.layer_expert_type(il)
    t(f"blk.{il}.ffn_gate_inp.weight", (n_embd, n_expert), 0.5)
    t(f"blk.{il}.ffn_gate_exps.weight", (n_embd, n_ff_exp, n_expert), 0.25, dtype=et)
    t(f"blk.{il}.ffn_up_exps.weight", (n_embd, n_ff_exp, n_expert), 0.25, dtype=et)
    t(f"blk.{il}.ffn_down_exps.weight", (n_ff_exp, n_embd, n_expert), 0.25, dtype=et)
    t(f"blk.{il}.ffn_gate_inp_shexp.weight", (n_embd,), 0.1)
    t(f"blk.{il}.ffn_gate_shexp.weight", (n_embd, n_ff_exp), 0.1)
    t(f"blk.{il}.ffn_up_shexp.weight", (n_embd, n_ff_exp), 0.1)
    t(f"blk.{il}.ffn_down_shexp.weight", (n_ff_exp, n_embd), 0.1)


def make_qwen35moe(b: Builder) -> dict:
    n_layer, n_embd, n_expert, n_used, n_ff_exp = 4, 64, 32, 4, 32
    hp = qwen_common(b, n_layer, n_embd, n_expert, n_used, n_ff_exp)
    b.tensor("token_embd.weight", (n_embd, len(TOKENS)), 1.0)
    b.norm("output_norm.weight", n_embd)
    b.tensor("output.weight", (n_embd, len(TOKENS)), 0.3)
    for il in range(n_layer):
        b.norm(f"blk.{il}.attn_norm.weight", n_embd)
        b.norm(f"blk.{il}.post_attention_norm.weight", n_embd)
        qwen_mixer(b, il, n_embd, hp)
        qwen_moe(b, il, n_embd, n_expert, n_ff_exp)
    return dict(n_expert=n_expert, n_used=n_used, visits=n_layer, layers=n_layer)


def make_qwen4exp(b: Builder) -> dict:
    """Flash Next: qwen35moe layers with two hyper-connection streams and an indexer on attention layers."""
    n_layer, n_embd, n_expert, n_used, n_ff_exp = 4, 64, 32, 4, 32
    hc, low_rank = 2, 8
    w, k = b.writer, b.key
    hp = qwen_common(b, n_layer, n_embd, n_expert, n_used, n_ff_exp)
    w.add_uint32(k("hyper_connection.count"), hc)
    w.add_uint32(k("hyper_connection.low_rank"), low_rank)
    w.add_uint32(k("attention.indexer.head_count"), 2)
    w.add_uint32(k("attention.indexer.key_length"), 16)
    w.add_uint32(k("attention.indexer.top_k"), 8)
    b.tensor("token_embd.weight", (n_embd, len(TOKENS)), 1.0)
    b.tensor("output.weight", (n_embd, len(TOKENS)), 0.3)

    def hc_mixer(prefix: str, inject: bool) -> None:
        b.norm(f"{prefix}_norm.weight", hc * n_embd)
        b.tensor(f"{prefix}_down.weight", (hc * n_embd, low_rank), 0.1)
        b.tensor(f"{prefix}_up.weight", (low_rank, hc * n_embd), 0.1)
        if inject:
            b.tensor(f"{prefix}_inject.weight", (hc * n_embd, hc), 0.1)

    hc_mixer("output_hc", False)
    for il in range(n_layer):
        hc_mixer(f"blk.{il}.hc_attn", True)
        hc_mixer(f"blk.{il}.hc_ffn", True)
        if not qwen_mixer(b, il, n_embd, hp):
            b.tensor(f"blk.{il}.indexer.q_proj.weight", (n_embd, 2 * 16), 0.1)
            b.tensor(f"blk.{il}.indexer.k_proj.weight", (n_embd, 16), 0.1)
            b.norm(f"blk.{il}.indexer.q_norm.weight", 16)
            b.norm(f"blk.{il}.indexer.k_norm.weight", 16)
        qwen_moe(b, il, n_embd, n_expert, n_ff_exp)
    return dict(n_expert=n_expert, n_used=n_used, visits=n_layer, layers=n_layer)


def make_inkling2_loop(b: Builder) -> dict:
    """Inkling 2: 6 physical layers, blocks 2..3 visited twice (8 MoE evaluations per token), fused
    gate_up experts. 64 experts, so shared loop windows (15 slots per visit) stay below the expert count."""
    n_phys, n_embd, n_expert, n_used, n_ff_exp = 6, 64, 64, 4, 32
    n_head, n_head_kv, head_dim, n_rel, n_conv, extent, n_swa, rank = 4, 2, 16, 4, 3, 16, 16, 8
    core_start, core_end, passes = 2, 4, 2
    swa = [True, False, True, False, True, False]
    w, k, t = b.writer, b.key, b.tensor
    w.add_context_length(4096)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_phys)
    w.add_feed_forward_length(2 * n_ff_exp)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head_kv)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_expert_count(n_expert)
    w.add_expert_used_count(n_used)
    w.add_array(k("expert_feed_forward_length"), [n_ff_exp] * n_phys)
    w.add_float32(k("expert_weights_scale"), 1.0)
    w.add_float32(k("final_logit_softcapping"), 30.0)
    w.add_array(k("attention.sliding_window_pattern"), swa)
    w.add_uint32(k("attention.sliding_window"), n_swa)
    w.add_float32(k("attention.qk_clip"), 22.0)
    w.add_uint32(k("attention.relative_length"), n_rel)
    w.add_uint32(k("attention.relative_extent"), extent)
    w.add_float32(k("attention.relative_clip"), 8.0)
    w.add_uint32(k("attention.log_scale_floor"), 16)
    w.add_float32(k("attention.log_scale_alpha"), 0.1)
    w.add_uint32(k("attn_res.block_size"), 2)
    w.add_uint32(k("shortconv.l_cache"), n_conv)
    w.add_float32(k("activation.situ_beta"), 4.0)
    w.add_float32(k("activation.situ_linear_beta"), 25.0)
    w.add_uint32(k("vocab_size"), len(TOKENS))
    w.add_uint32(k("vocab_size_unpadded"), len(TOKENS))
    w.add_uint32(k("loop.start"), core_start)
    w.add_uint32(k("loop.end"), core_end)
    w.add_uint32(k("loop.count"), passes)
    w.add_uint32(k("loop.gate_rank"), rank)

    t("token_embd.weight", (n_embd, len(TOKENS)), 1.0)
    b.norm("token_embd_norm.weight", n_embd)
    t("output.weight", (n_embd, len(TOKENS)), 0.3)
    b.norm("output_norm.weight", n_embd)
    t("output_res_query.weight", (n_embd,), 0.1)
    for i in range(n_phys):
        p = f"blk.{i}."
        t(p + "attn_q.weight", (n_embd, head_dim * n_head), 0.1)
        t(p + "attn_k.weight", (n_embd, head_dim * n_head_kv), 0.1)
        t(p + "attn_v.weight", (n_embd, head_dim * n_head_kv), 0.1)
        t(p + "attn_output.weight", (head_dim * n_head, n_embd), 0.1)
        t(p + "attn_gate.weight", (n_embd, head_dim * n_head), 0.1)
        t(p + "attn_q_clip.weight", (head_dim, n_head), value=1.0)
        t(p + "attn_sink_proj.weight", (n_embd, n_head), 0.1)
        t(p + "attn_rel.weight", (n_embd, n_rel * n_head), 0.1)
        t(p + "attn_rel_bias.weight", (n_rel, n_swa if swa[i] else extent), 0.1)
        t(p + "attn_rel_clip.weight", (n_rel, n_head), value=1.0)
        t(p + "attn_k_conv.weight", (n_conv, head_dim * n_head_kv), 0.3)
        t(p + "attn_v_conv.weight", (n_conv, head_dim * n_head_kv), 0.3)
        t(p + "attn_post_conv.weight", (n_conv, n_embd), 0.3)
        t(p + "ffn_post_conv.weight", (n_conv, n_embd), 0.3)
        if swa[i]:
            b.norm(p + "attn_norm.weight", n_embd)
        else:
            for name in ("attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"):
                b.norm(p + name + ".weight", n_embd)
            t(p + "attn_k_conv_proj.weight", (n_embd, n_conv * n_head_kv), 0.1)
            t(p + "attn_v_conv_proj.weight", (n_embd, n_conv * n_head_kv), 0.1)
        if i > 0:
            t(p + "attn_res_query.weight", (n_embd, 1 if swa[i] else 3), 0.1)
        t(p + "ffn_res_query.weight", (n_embd,), 0.1)
        b.norm(p + "ffn_norm.weight", n_embd)
        t(p + "ffn_gate_inp.weight", (n_embd, n_expert), 0.5)
        et = b.layer_expert_type(i)
        t(p + "ffn_gate_up_exps.weight", (n_embd, 2 * n_ff_exp, n_expert), 0.25, dtype=et)
        t(p + "ffn_down_exps.weight", (n_ff_exp, n_embd, n_expert), 0.25, dtype=et)
    for il in range(core_start, core_end):
        p = f"blk.{il}."
        t(p + "loop_msg_query.weight", (n_embd, 4), 0.1)
        for c in ("q", "k", "v", "ffn"):
            t(p + f"loop_{c}_ctrl_down.weight", (2 * n_embd, rank), 0.1)
            t(p + f"loop_{c}_ctrl_gain.weight", (rank, n_embd), 0.1)
            t(p + f"loop_{c}_ctrl_forget.weight", (rank, n_embd), 0.1)
    visits = n_phys + (passes - 1) * (core_end - core_start)
    return dict(n_expert=n_expert, n_used=n_used, visits=visits, layers=n_phys)


def build(arch: str, path: Path, seed: int = 4, expert_type: str = "mixed") -> dict:
    """Writes the model and returns its MoE shape: experts, experts per token, MoE layer
    evaluations per token (Inkling counts every loop visit) and physical MoE layers."""
    builder = Builder(path, arch, seed, expert_type)
    builder.tokenizer()
    info = {"qwen35moe": make_qwen35moe, "qwen4exp": make_qwen4exp, "inkling2_loop": make_inkling2_loop}[arch](builder)
    builder.finish()
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("arch", choices=ARCHS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--expert-type", choices=("f32", "q8_0", "mixed"), default="mixed")
    args = parser.parse_args()
    print(build(args.arch, args.out, args.seed, args.expert_type))
    return 0


if __name__ == "__main__":
    sys.exit(main())
