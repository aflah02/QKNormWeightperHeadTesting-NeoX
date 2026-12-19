"""Check that learned, head-specific Q/K gains and biases survive cached decoding."""
import pytest
import torch

from tests.unit.test_v_norm import HIDDEN_SIZE, SEQ_LENGTH, _causal_mask, _make_attention


@pytest.mark.parametrize("kv_heads", [None, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize("norm", ["layernorm", "rmsnorm"])
def test_per_head_cached_decode(monkeypatch, kv_heads, norm):
    attention = _make_attention(
        monkeypatch, use_cache=True, num_kv_heads=kv_heads, use_qk_norm=True,
        qk_norm=norm, qk_norm_separate=True, qk_norm_weight_per_head=True,
    )
    with torch.no_grad():
        for module in (attention.q_layernorm, attention.k_layernorm):
            for param in module.parameters():
                param.normal_()
        x = torch.randn(SEQ_LENGTH, 2, HIDDEN_SIZE)
        mask = _causal_mask(SEQ_LENGTH)
        (full, full_cache), _ = attention(x, mask)
        (prefix, cache), _ = attention(x[:3], mask[:3, :3])
        outputs = [prefix]
        for i in range(3, SEQ_LENGTH):
            previous = cache.clone()
            (output, cache), _ = attention(x[i:i + 1], mask[i:i + 1, :i + 1], layer_past=cache)
            torch.testing.assert_close(cache[:, :i], previous, atol=0, rtol=0)
            outputs.append(output)
        torch.testing.assert_close(torch.cat(outputs), full, rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(cache, full_cache, rtol=1e-5, atol=2e-6)
