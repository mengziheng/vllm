# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the DP batch-descriptor sync, in particular the AND-reduced
allow_skip_drafts flag that lets speculators skip their draft phase
uniformly across DP ranks."""

from unittest import mock

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor


def _run_sync(local_allow_skip: bool, other_allow_skip: bool) -> bool:
    """Run sync_cudagraph_and_dp_padding as dp rank 0 of 2, with rank 1's
    all_reduce contribution simulated."""

    def fake_all_reduce(tensor):
        tensor[0][1] = 8  # rank 1 num_tokens
        tensor[1][1] = CUDAGraphMode.NONE.value
        tensor[2][1] = 0  # uniform_token_count (0 means None)
        tensor[3][1] = -1  # max_query_len (-1 means None)
        tensor[4][1] = 0  # allow_ubatching
        tensor[5][1] = 2  # rank 1 num_reqs
        tensor[6][1] = int(other_allow_skip)

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=4, num_reqs=2
    )
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        _, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
            desired_batch_desc=desc,
            num_tokens=4,
            num_reqs=2,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            allow_skip_drafts=local_allow_skip,
        )
    assert sync is not None
    return sync.skip_drafts


def test_skip_drafts_requires_all_ranks():
    assert _run_sync(True, True)
    assert not _run_sync(True, False)
    assert not _run_sync(False, True)
    assert not _run_sync(False, False)


def test_dispatch_dp1_returns_no_sync():
    # With a single rank there is no agreement to make; callers fall back to
    # their local allow_skip_drafts value.
    _, sync = dp_utils.dispatch_cg_and_sync_dp(
        cudagraph_manager=None,
        num_reqs=2,
        num_tokens=4,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
        allow_skip_drafts=True,
    )
    assert sync is None


def test_prefill_full_cudagraph_dispatch_and_padding_gate():
    """Pure-prefill FULL buckets match only `pure_prefill=True` batches, never
    shadow decode graphs, and fall back to PIECEWISE above max_padding_ratio."""
    from types import SimpleNamespace

    from vllm.config.compilation import CompilationConfig
    from vllm.v1.worker.gpu import cudagraph_utils as cgu

    comp = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        use_breakable_cudagraph=False,
        max_cudagraph_capture_size=2048,
        prefill_cudagraph_capture_token_sizes=[256, 512, 1024, 2048],
        decode_cudagraph_capture_request_sizes=[1, 8, 32],
        enable_prefill_full_cudagraph=True,
        prefill_full_cudagraph_token_sizes=[512, 1024, 2048],
        prefill_full_cudagraph_request_buckets=[1, 8, 32],
        prefill_full_cudagraph_max_padding_ratio=1.35,
        prefill_full_cudagraph_padding_gate_min_tokens=1025,
    )
    vllm_cfg = SimpleNamespace(
        compilation_config=comp,
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=2048),
        parallel_config=SimpleNamespace(tensor_parallel_size=4, data_parallel_size=1),
        cache_config=SimpleNamespace(use_kda_recoverssm=False),
        uniform_decode_query_len=1,
    )
    with (
        mock.patch.object(cgu, "get_pp_group") as pp_mock,
        mock.patch.object(cgu, "current_platform") as plat_mock,
    ):
        pp_mock.return_value = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        plat_mock.get_global_graph_pool.return_value = "pool"
        mgr = cgu.CudaGraphManager(
            vllm_cfg,
            device=None,  # type: ignore[arg-type]
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            decode_query_lens={1: 64},
            enable_prefill_full_cg=True,
        )
    mgr._graphs_captured = True

    # 1. Uniform decode still dispatches to uniform decode FULL graph.
    dec = mgr.dispatch(
        num_reqs=4, num_tokens=4, uniform_token_count=1, num_active_loras=0
    )
    assert dec.cg_mode == CUDAGraphMode.FULL
    assert dec.uniform_token_count == 1 and not dec.pure_prefill

    # 2. Sub-1025 pure prefill ignores padding gate (520 -> 1024, 1.97x).
    pf_mid = mgr.dispatch(
        num_reqs=3,
        num_tokens=520,
        uniform_token_count=None,
        num_active_loras=0,
        max_query_len=300,
        pure_prefill=True,
    )
    assert pf_mid.cg_mode == CUDAGraphMode.FULL and pf_mid.pure_prefill
    assert (pf_mid.num_tokens, pf_mid.num_reqs) == (1024, 8)

    # 3. Above 1025 tokens, excessive padding (1056 -> 2048) falls back to PIECEWISE.
    pf_cliff = mgr.dispatch(
        num_reqs=1,
        num_tokens=1056,
        uniform_token_count=None,
        num_active_loras=0,
        max_query_len=1056,
        pure_prefill=True,
    )
    assert pf_cliff.cg_mode == CUDAGraphMode.PIECEWISE and not pf_cliff.pure_prefill

    # 4. Above 1025 tokens, bounded padding (1600 -> 2048) uses FULL graph.
    pf_near = mgr.dispatch(
        num_reqs=1,
        num_tokens=1600,
        uniform_token_count=None,
        num_active_loras=0,
        max_query_len=1600,
        pure_prefill=True,
    )
    assert pf_near.cg_mode == CUDAGraphMode.FULL and pf_near.pure_prefill
    assert (pf_near.num_tokens, pf_near.num_reqs) == (2048, 1)
