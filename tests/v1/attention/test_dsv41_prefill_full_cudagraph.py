# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DeepSeek V4.1 static prefill FULL CUDA graph metadata and FlashMLA."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("Requires CUDA platform.", allow_module_level=True)

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import set_current_vllm_config
from vllm.models.deepseek_v41.common.ops import quantize_and_insert_k_cache
from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLAMetadata
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWAMetadata,
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec
from vllm.v1.worker.workspace import init_workspace_manager


def _local_tiny_model_dir(tmp_path: Path) -> str:
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 1024,
        "max_position_embeddings": 4096,
        "torch_dtype": "bfloat16",
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return str(tmp_path)


def test_swa_prefill_gather_lens_uses_persistent_buffer(tmp_path):
    """Consecutive prefill builds must reuse `prefill_gather_lens_buffer` so a
    captured FULL graph never reads a freed per-step tensor."""
    vllm_config = create_vllm_config(
        model_name=_local_tiny_model_dir(tmp_path),
        max_model_len=2048,
        max_num_seqs=16,
    )
    vllm_config.model_config.hf_config.sliding_window = 128
    device = torch.device("cuda")
    spec = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=128,
        cache_dtype_str="fp8_ds_mla",
        state_content_bytes=584,
        alignment=576,
        model_version="deepseek_v4",
    )
    with set_current_vllm_config(vllm_config):
        builder = DeepseekSparseSWAMetadataBuilder(
            spec, ["model.layers.0.attn.swa_cache"], vllm_config, device
        )

    kept_refs = []
    for query_lens in ([64, 96, 32], [128, 48, 80]):
        cm = create_common_attn_metadata(
            BatchSpec(seq_lens=query_lens, query_lens=query_lens),
            block_size=64,
            device=device,
        )
        cm.prefill_static_max_seq_len = 512
        meta = builder.build(0, cm)
        assert meta.prefill_gather_lens is not None
        assert meta.prefill_static_max_seq_len == 512
        kept_refs.append(meta.prefill_gather_lens)

    assert kept_refs[0].data_ptr() == kept_refs[1].data_ptr()
    assert kept_refs[1].tolist() == [128, 48, 80]


def test_indexer_static_prefill_full_cg_uses_persistent_buffers(tmp_path):
    """Static prefill FULL CG mode builds a single chunk backed by persistent
    builder tensors across changing request lengths."""
    vllm_config = create_vllm_config(
        model_name=_local_tiny_model_dir(tmp_path),
        max_model_len=2048,
        max_num_seqs=16,
        max_num_batched_tokens=512,
    )
    vllm_config.compilation_config.enable_prefill_full_cudagraph = True
    device = torch.device("cuda")
    spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        tokens_per_state=2,
    )
    with set_current_vllm_config(vllm_config):
        builder = DeepseekV32IndexerMetadataBuilder(
            spec,
            ["model.layers.2.attn.indexer.k_cache"],
            vllm_config,
            device,
            block_table_width=32,
        )

    ptrs = []
    for query_lens in ([200, 100, 12, 0], [150, 150, 100, 50]):
        total_q = sum(query_lens)
        cm = create_common_attn_metadata(
            BatchSpec(
                seq_lens=[max(q, 1) for q in query_lens],
                query_lens=[max(q, 1) for q in query_lens],
            ),
            block_size=64,
            device=device,
        )
        # Override to 512 padded tokens over 4 padded requests.
        qsl = torch.tensor(
            [0, query_lens[0], sum(query_lens[:2]), sum(query_lens[:3]), total_q],
            dtype=torch.int32,
            device=device,
        )
        cm.query_start_loc = qsl
        cm.query_start_loc_cpu = qsl.cpu()
        cm.seq_lens = torch.tensor(query_lens, dtype=torch.int32, device=device)
        cm.num_reqs = 4
        cm.num_actual_tokens = 512
        cm.slot_mapping = torch.full((512,), -1, dtype=torch.int64, device=device)
        cm.prefill_static_max_seq_len = 512
        cm.prefill_static_total_kv = 512

        meta = builder.build(0, cm)
        assert meta.static_prefill_full_cg
        assert meta.prefill is not None and len(meta.prefill.chunks) == 1
        chunk = meta.prefill.chunks[0]
        ptrs.append(
            (
                chunk.cu_seqlen_ks.data_ptr(),
                chunk.cu_seqlen_ke.data_ptr(),
                chunk.cu_seq_lens.data_ptr(),
                chunk.token_to_seq.data_ptr(),
            )
        )

    assert ptrs[0] == ptrs[1]


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(90),
    reason="FlashMLA SM90 sparse prefill kernel requires Hopper.",
)
def test_flashmla_static_prefill_cudagraph_matches_chunked_eager():
    """Capturing `_forward_prefill` (static path) in a CUDA Graph and replaying
    on ragged/padded batches matches the chunked eager `_forward_prefill` path."""
    device = torch.device("cuda")
    init_workspace_manager(device)

    t_padded, r_padded = 256, 4
    block_size, compress_ratio, window_size, top_k = 64, 2, 128, 512
    n_heads, head_dim = 8, 512
    num_blocks = 32
    # V4 SM90 packed KV cache: [num_blocks, kernel_block_size, 584] uint8
    comp_k_cache = torch.zeros(
        (num_blocks, block_size // compress_ratio, 584),
        dtype=torch.uint8,
        device=device,
    )
    swa_k_cache = torch.zeros(
        (num_blocks, block_size, 584), dtype=torch.uint8, device=device
    )

    q_buf = torch.randn((t_padded, 64, head_dim), dtype=torch.bfloat16, device=device)
    pos_buf = torch.zeros((t_padded,), dtype=torch.int64, device=device)
    out_cg = torch.zeros_like(q_buf)
    out_ref = torch.zeros_like(q_buf)
    topk_buf = torch.full((t_padded, top_k), -1, dtype=torch.int32, device=device)
    seq_lens_buf = torch.zeros((r_padded,), dtype=torch.int32, device=device)
    gather_lens_buf = torch.zeros((r_padded,), dtype=torch.int32, device=device)
    qsl_buf = torch.zeros((r_padded + 1,), dtype=torch.int32, device=device)
    comp_bt = torch.arange(1, 1 + r_padded * 4, dtype=torch.int32, device=device).view(
        r_padded, 4
    )
    swa_bt = torch.arange(1, 1 + r_padded * 4, dtype=torch.int32, device=device).view(
        r_padded, 4
    )

    fake_attn = SimpleNamespace(
        compress_ratio=compress_ratio,
        window_size=window_size,
        max_model_len=2048,
        max_num_batched_tokens=t_padded,
        PREFILL_CHUNK_SIZE=2,
        topk_indices_buffer=topk_buf,
        _prefill_num_heads=n_heads,
        scale=head_dim**-0.5,
        attn_sink=torch.full((64,), -float("inf"), dtype=torch.float32, device=device),
    )
    fake_attn._static_prefill_dims = (
        DeepseekV4FlashMLAAttention._static_prefill_dims.__get__(fake_attn)
    )
    fake_attn._forward_prefill_static = (
        DeepseekV4FlashMLAAttention._forward_prefill_static.__get__(fake_attn)
    )
    run_prefill = DeepseekV4FlashMLAAttention._forward_prefill.__get__(fake_attn)

    def stage_batch(lens: list[int], seed: int):
        g = torch.Generator(device=device).manual_seed(seed)
        tot = sum(lens)
        q_buf.normal_(generator=g)
        qsl_cpu = [0]
        for L in lens:
            qsl_cpu.append(qsl_cpu[-1] + L)
        while len(qsl_cpu) < r_padded + 1:
            qsl_cpu.append(tot)
        qsl_t = torch.tensor(qsl_cpu, dtype=torch.int32)
        qsl_buf.copy_(qsl_t.to(device))
        sl_cpu = lens + [0] * (r_padded - len(lens))
        sl_t = torch.tensor(sl_cpu, dtype=torch.int32)
        seq_lens_buf.copy_(sl_t.to(device))
        gather_lens_buf.copy_(sl_t.to(device))

        swa_slots = []
        comp_slots = []
        topk_buf.fill_(-1)
        row = 0
        for r_idx, L in enumerate(lens):
            for p in range(L):
                pos_buf[row] = p
                blk = int(swa_bt[r_idx, p // block_size].item())
                swa_slots.append(blk * block_size + (p % block_size))
                if (p + 1) % compress_ratio == 0:
                    cp = p // compress_ratio
                    c_blk = int(
                        comp_bt[r_idx, cp // (block_size // compress_ratio)].item()
                    )
                    comp_slots.append(
                        c_blk * (block_size // compress_ratio)
                        + (cp % (block_size // compress_ratio))
                    )
                else:
                    comp_slots.append(-1)
                n_comp = (p + 1) // compress_ratio
                if n_comp > 0:
                    topk_buf[row, :n_comp] = torch.arange(n_comp, device=device)
                row += 1
        while len(swa_slots) < t_padded:
            swa_slots.append(-1)
            comp_slots.append(-1)

        k_raw = torch.randn((t_padded, head_dim), dtype=torch.bfloat16, device=device)
        quantize_and_insert_k_cache(
            k_raw,
            swa_k_cache.view(num_blocks, -1),
            torch.tensor(swa_slots, dtype=torch.int64, device=device),
            block_size=block_size,
        )
        quantize_and_insert_k_cache(
            k_raw,
            comp_k_cache.view(num_blocks, -1),
            torch.tensor(comp_slots, dtype=torch.int64, device=device),
            block_size=block_size // compress_ratio,
        )
        return qsl_t, sl_t, tot

    qsl_cpu, sl_cpu, _ = stage_batch([64, 64, 64, 64], seed=11)
    mla_meta = DeepseekV4FlashMLAMetadata(
        num_reqs=r_padded,
        max_query_len=256,
        max_seq_len=256,
        num_actual_tokens=t_padded,
        query_start_loc=qsl_buf,
        slot_mapping=pos_buf,
        block_table=comp_bt,
        req_id_per_token=torch.zeros(t_padded, dtype=torch.int32, device=device),
        block_size=block_size,
        topk_tokens=top_k,
    )
    swa_meta_static = DeepseekSparseSWAMetadata(
        seq_lens=seq_lens_buf,
        query_start_loc=qsl_buf,
        query_start_loc_cpu=qsl_cpu,
        block_table=swa_bt,
        slot_mapping=pos_buf,
        is_valid_token=torch.ones(t_padded, dtype=torch.bool, device=device),
        token_to_req_indices=torch.zeros(t_padded, dtype=torch.int32, device=device),
        decode_swa_indices=torch.zeros(
            (0, 1, window_size), dtype=torch.int32, device=device
        ),
        decode_swa_lens=torch.zeros((0,), dtype=torch.int32, device=device),
        decode_swa_width=window_size,
        prefill_swa_indices=None,
        prefill_swa_lens=None,
        prefill_left_visible=None,
        prefill_right_visible=None,
        replay_start=torch.zeros(r_padded, dtype=torch.int32, device=device),
        block_size=block_size,
        num_decodes=0,
        num_prefills=r_padded,
        num_decode_tokens=0,
        num_prefill_tokens=t_padded,
        max_decode_query_len=1,
        prefill_seq_lens=seq_lens_buf,
        prefill_seq_lens_cpu=sl_cpu,
        prefill_gather_lens=gather_lens_buf,
        prefill_query_lens_cpu=sl_cpu,
        prefill_window_size=window_size,
        prefill_max_model_len=2048,
        prefill_max_num_batched_tokens=t_padded,
        prefill_static_max_seq_len=cdiv(256, 1),
    )

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        run_prefill(
            q_buf, pos_buf, comp_k_cache, swa_k_cache, out_cg, mla_meta, swa_meta_static
        )
    torch.cuda.current_stream(device).wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        run_prefill(
            q_buf, pos_buf, comp_k_cache, swa_k_cache, out_cg, mla_meta, swa_meta_static
        )

    for lens, seed in (([95, 53, 41], 22), ([140, 77], 33)):
        qsl_c, sl_c, tot = stage_batch(lens, seed=seed)
        out_cg.zero_()
        graph.replay()
        torch.accelerator.synchronize(device)

        n_real = len(lens)
        swa_meta_eager = DeepseekSparseSWAMetadata(
            seq_lens=seq_lens_buf[:n_real],
            query_start_loc=qsl_buf[: n_real + 1],
            query_start_loc_cpu=qsl_c[: n_real + 1],
            block_table=swa_bt[:n_real],
            slot_mapping=pos_buf[:tot],
            is_valid_token=torch.ones(tot, dtype=torch.bool, device=device),
            token_to_req_indices=torch.zeros(tot, dtype=torch.int32, device=device),
            decode_swa_indices=torch.zeros(
                (0, 1, window_size), dtype=torch.int32, device=device
            ),
            decode_swa_lens=torch.zeros((0,), dtype=torch.int32, device=device),
            decode_swa_width=window_size,
            prefill_swa_indices=None,
            prefill_swa_lens=None,
            prefill_left_visible=None,
            prefill_right_visible=None,
            replay_start=torch.zeros(n_real, dtype=torch.int32, device=device),
            block_size=block_size,
            num_decodes=0,
            num_prefills=n_real,
            num_decode_tokens=0,
            num_prefill_tokens=tot,
            max_decode_query_len=1,
            prefill_seq_lens=seq_lens_buf[:n_real],
            prefill_seq_lens_cpu=sl_c[:n_real],
            prefill_gather_lens=gather_lens_buf[:n_real],
            prefill_query_lens_cpu=sl_c[:n_real],
            prefill_window_size=window_size,
            prefill_max_model_len=2048,
            prefill_max_num_batched_tokens=t_padded,
            prefill_static_max_seq_len=None,
        )
        out_ref.zero_()
        run_prefill(
            q_buf[:tot],
            pos_buf[:tot],
            comp_k_cache,
            swa_k_cache,
            out_ref[:tot],
            mla_meta,
            swa_meta_eager,
        )
        torch.testing.assert_close(
            out_cg[:tot, :n_heads], out_ref[:tot, :n_heads], rtol=1e-3, atol=1e-3
        )
