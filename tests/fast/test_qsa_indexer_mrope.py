"""With mRoPE (multimodal) the trainer's QSA indexer must rotate as sglang's does: each query by its own
T/H/W position, each compressed key by the position of its block's first token."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import (  # noqa: E402
    PackedBlockLayout,
    Qwen38NextQSAIndexer,
    apply_indexer_rope,
    mrope_token_table,
)

BASE = 1e7
ROTARY_DIM = 64  # head_dim 256 * partial_rotary_factor 0.25
HALF = ROTARY_DIM // 2
HEAD_DIM = 256
MAX_POS = 4096
SECTION = [11, 11, 10]
CONFIG = SimpleNamespace(mrope_section=SECTION, mrope_interleaved=True)


def _positions(tokens: int, seed: int = 0) -> torch.Tensor:
    """[3, tokens] T/H/W positions: text (all axes equal), then an image grid, then text again."""
    g = torch.Generator().manual_seed(seed)
    text = torch.arange(tokens // 3).expand(3, -1)
    grid = tokens - 2 * (tokens // 3)
    image = torch.stack(
        [
            torch.full((grid,), tokens // 3),
            tokens // 3 + torch.randint(0, 40, (grid,), generator=g),
            tokens // 3 + torch.randint(0, 40, (grid,), generator=g),
        ]
    )
    tail = (tokens // 3 + 40 + torch.arange(tokens // 3)).expand(3, -1)
    return torch.cat([text, image, tail], dim=1)


def _raw_freqs(positions: torch.Tensor) -> torch.Tensor:
    """Megatron ``MultimodalRotaryEmbedding(return_raw_freqs=True)``: [3, 1, T, rotary_dim / 2]."""
    inv_freq = 1.0 / (BASE ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float32) / ROTARY_DIM))
    seq = positions[:, None, :].to(inv_freq.dtype)
    inv_freq_expanded = inv_freq[None, None, :, None].expand(3, 1, -1, 1)
    return (inv_freq_expanded @ seq[:, :, None, :]).transpose(2, 3).contiguous()


def _megatron_mrope_emb(positions: torch.Tensor) -> torch.Tensor:
    """Megatron ``MultimodalRotaryEmbedding`` (interleaved mRoPE, rotary_interleaved=False): [T, 1, 1, rotary_dim]."""
    freqs = _raw_freqs(positions)
    out = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        idx = slice(offset, SECTION[axis] * 3, 3)
        out[..., idx] = freqs[axis, ..., idx]
    return torch.cat((out, out), dim=-1)[..., None, :].transpose(0, 1).contiguous()


def _sglang_reference(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """sglang's cos/sin cache read through ``QSAIndexer._rope_axis_map``, then the eager neox rotation."""
    inv_freq = 1.0 / (BASE ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float) / ROTARY_DIM))
    freqs = torch.einsum("i,j -> ij", torch.arange(MAX_POS, dtype=torch.float), inv_freq)
    cos_cache, sin_cache = freqs.cos(), freqs.sin()

    pair = torch.arange(HALF)
    axis_map = torch.zeros(HALF, dtype=torch.long)
    axis_map[((pair % 3) == 1) & (pair < SECTION[1] * 3)] = 1
    axis_map[((pair % 3) == 2) & (pair < SECTION[2] * 3)] = 2
    rows = positions[axis_map].T  # [T, HALF]: the position each rotary pair reads
    cos = cos_cache[rows, pair].unsqueeze(-2).to(x.dtype)
    sin = sin_cache[rows, pair].unsqueeze(-2).to(x.dtype)

    x1, x2 = x[..., :HALF], x[..., HALF:ROTARY_DIM]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., ROTARY_DIM:]], dim=-1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_indexer_mrope_matches_sglang(dtype):
    tokens = 300
    positions = _positions(tokens)
    x = torch.randn(tokens, 4, HEAD_DIM, generator=torch.Generator().manual_seed(1)).to(dtype)

    table = mrope_token_table(_megatron_mrope_emb(positions), CONFIG)
    got = apply_indexer_rope(x, table, torch.arange(tokens))

    torch.testing.assert_close(got, _sglang_reference(x, positions), rtol=0, atol=0)


def test_raw_fused_freqs_give_the_same_table():
    megatron = pytest.importorskip("megatron.core.fusions.fused_mrope")
    assert megatron.mrope_freqs_to_rotary_emb is not None
    positions = _positions(120)

    torch.testing.assert_close(
        mrope_token_table(_raw_freqs(positions), CONFIG), _megatron_mrope_emb(positions), rtol=0, atol=0
    )


def test_text_only_mrope_equals_rope():
    tokens = 64
    positions = torch.arange(tokens).expand(3, -1)
    x = torch.randn(tokens, 2, HEAD_DIM, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    inv_freq = 1.0 / (BASE ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float32) / ROTARY_DIM))
    freqs = torch.outer(torch.arange(tokens, dtype=inv_freq.dtype), inv_freq)
    rope_table = torch.cat((freqs, freqs), dim=-1)[:, None, None, :]

    got = apply_indexer_rope(x, _megatron_mrope_emb(positions), torch.arange(tokens))

    torch.testing.assert_close(got, apply_indexer_rope(x, rope_table, torch.arange(tokens)), rtol=0, atol=0)


def test_compressed_keys_rotate_at_their_blocks_first_token():
    """Two packed sequences: each block key takes the mRoPE row of its first token, each query its own row."""
    ratio, lengths = 4, (10, 7)
    tokens = sum(lengths)
    cu = torch.tensor([0, lengths[0], tokens])
    in_seq = torch.cat([torch.arange(n) for n in lengths])
    layout = PackedBlockLayout(cu, in_seq, ratio)
    table = _megatron_mrope_emb(torch.cat([_positions(n, seed=n) for n in lengths], dim=1))

    indexer = SimpleNamespace(
        n_heads=2,
        head_dim=HEAD_DIM,
        compress_ratio=ratio,
        norm_eps=1e-6,
        q_layernorm=torch.zeros(HEAD_DIM),
        k_layernorm=torch.zeros(HEAD_DIM),
        index_qk_proj=lambda h: (h, None),
    )
    qk = torch.randn(tokens, 3 * HEAD_DIM, generator=torch.Generator().manual_seed(3))
    q, block_k = Qwen38NextQSAIndexer.project_qk(indexer, qk, in_seq, table, layout=layout, per_token_rope=True)
    q_plain, block_plain = Qwen38NextQSAIndexer.project_qk(
        indexer, qk, in_seq, torch.zeros_like(table), layout=layout, per_token_rope=True
    )

    torch.testing.assert_close(q, apply_indexer_rope(q_plain, table, torch.arange(tokens)), rtol=0, atol=0)
    assert layout.block_first_token.tolist() == [0, 4, 8, 10, 14]
    torch.testing.assert_close(
        block_k, apply_indexer_rope(block_plain.unsqueeze(1), table, layout.block_first_token).squeeze(1), rtol=0, atol=0
    )


def test_mrope_table_rejects_a_batch_of_rows():
    with pytest.raises(NotImplementedError, match="packed"):
        mrope_token_table(torch.zeros(5, 2, 1, ROTARY_DIM), CONFIG)
