"""Qwen4's replicated GDN (plain nn.Linear projections in HF row order) through native LoRA: each projection's
output equals the host with the adapter merged into its weight, and the export carries the head-sharded Qwen3.5
spec's canonical names, so serving is unchanged — no GPU."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from tests.fast.backends.megatron_utils.lora.native.naming_stub import named

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.hf_adapter import export_lora_hf_named
from miles.backends.megatron_utils.lora.native.modules.linear import iter_adapters
from miles.backends.megatron_utils.lora.native.naming import ConverterNaming
from miles.backends.megatron_utils.lora.native.registry import MODEL_SPECS, resolve_adapter_targets
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets

HIDDEN, KEY_HEADS, VALUE_HEADS, HEAD_DIM, RANK, ALPHA = 16, 2, 4, 4, 2, 4
LAYER = "model.language_model.layers.0."
QWEN4 = MODEL_SPECS["qwen4_moe"]
HOSTS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
COMPONENTS = ("in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")


def _gdn():
    gdn = nn.Module()
    gdn.key_dim, gdn.value_dim, gdn.num_v_heads = KEY_HEADS * HEAD_DIM, VALUE_HEADS * HEAD_DIM, VALUE_HEADS
    gdn.in_proj_qkv = nn.Linear(HIDDEN, 2 * gdn.key_dim + gdn.value_dim, bias=False)
    gdn.in_proj_z = nn.Linear(HIDDEN, gdn.value_dim, bias=False)
    gdn.in_proj_b = nn.Linear(HIDDEN, VALUE_HEADS, bias=False)
    gdn.in_proj_a = nn.Linear(HIDDEN, VALUE_HEADS, bias=False)
    gdn.out_proj = nn.Linear(gdn.value_dim, HIDDEN, bias=False)
    return gdn


def _attach(targets, *, tp_size=1):
    torch.manual_seed(0)
    block = nn.Module()
    block.linear_attn = _gdn()
    reference = {host: getattr(block.linear_attn, host).weight.detach().clone() for host in HOSTS}
    context = AttachContext(
        lora=LoRAConfig(rank=RANK, alpha=ALPHA, dropout=0.0, target_modules=tuple(f"{LAYER}linear_attn.{t}" for t in targets)),
        transformer_config=SimpleNamespace(hidden_size=HIDDEN, sequence_parallel=False),
        tp_size=tp_size,
        tp_rank=0,
        naming=None,
    )
    attached = QWEN4.linear_attention.attach(block, None, named(context, f"{LAYER}linear_attn."))
    with torch.no_grad():
        for name, parameter in block.named_parameters():
            if "lora" in name:
                parameter.normal_()
    return block, reference, attached


def test_each_projection_equals_its_merged_weight():
    block, reference, attached = _attach(HOSTS)
    gdn = block.linear_attn
    assert attached == len(HOSTS)
    deltas = {id(weight): delta() for adapter in iter_adapters([block]) for weight, delta in adapter.weight_deltas()}
    for host in HOSTS:
        linear = getattr(gdn, host)
        x = torch.randn(3, linear.in_features)
        merged = reference[host] + deltas[id(linear.weight)]
        torch.testing.assert_close(linear(x), F.linear(x, merged), rtol=1e-5, atol=1e-5)
        assert not torch.equal(merged, reference[host])


def test_export_carries_the_canonical_component_names():
    block, _, _ = _attach(HOSTS)
    exported = dict(export_lora_hf_named(iter_adapters([block])))
    prefix = f"{LAYER}linear_attn."
    assert set(exported) == {f"{prefix}{c}.lora_{side}.weight" for c in COMPONENTS for side in "AB"}
    assert exported[f"{prefix}in_proj_q.lora_B.weight"].shape == (KEY_HEADS * HEAD_DIM, RANK)
    assert exported[f"{prefix}in_proj_v.lora_B.weight"].shape == (VALUE_HEADS * HEAD_DIM, RANK)
    assert exported[f"{prefix}in_proj_b.lora_A.weight"].shape == (RANK, HIDDEN)
    assert exported[f"{prefix}out_proj.lora_A.weight"].shape == (RANK, VALUE_HEADS * HEAD_DIM)


def test_unselected_hosts_take_no_adapter():
    block, _, attached = _attach(("in_proj_qkv", "in_proj_z"))
    assert attached == 2
    assert {name.rsplit(".", 3)[-3] for name, _ in export_lora_hf_named(iter_adapters([block]))} == {
        "in_proj_q",
        "in_proj_k",
        "in_proj_v",
        "in_proj_z",
    }


def test_tensor_parallel_is_refused():
    with pytest.raises(AssertionError, match="tensor parallel size 1"):
        _attach(HOSTS, tp_size=2)


def _qwen4_config(model_type):
    text = dict(
        model_type=f"{model_type}_text",
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_experts=2,
        shared_expert_intermediate_size=16,
        linear_num_key_heads=KEY_HEADS,
        linear_key_head_dim=HEAD_DIM,
        linear_num_value_heads=VALUE_HEADS,
        linear_value_head_dim=HEAD_DIM,
    )
    return {"model_type": model_type, "text_config": text}


def test_qwen4_targets_are_qwen3_5_moe_targets_without_the_routed_experts():
    qwen4 = get_hf_lora_targets(_qwen4_config("qwen4_moe"))
    qwen3_5 = get_hf_lora_targets(_qwen4_config("qwen3_5_moe"))
    assert qwen4.attention == qwen3_5.attention
    assert set(qwen4.mlp) == {t for t in qwen3_5.mlp if ".experts." not in t} and qwen4.mlp
    assert QWEN4.experts is None


def test_qwen4_serves_the_targets_qwen3_5_moe_serves():
    modules = [f"{LAYER}linear_attn.{host}" for host in HOSTS] + [f"{LAYER}self_attn.q_proj"]
    targets = [f"model.language_model.layers.*.linear_attn.{host}" for host in HOSTS]

    def served(model_type):
        return resolve_adapter_targets(
            {"model_type": model_type},
            targets,
            hf_modules=modules,
            lora_type="canonical_lora",
            experts_shared_outer_loras=True,
        )

    assert served("qwen4_moe") == served("qwen3_5_moe")


def test_converter_naming_takes_a_plain_linear_host_unsharded():
    weight = _gdn().in_proj_qkv.weight
    assert ConverterNaming(None, "qwen4_exp", 2, lambda name: True)._global_shape(weight) == list(weight.shape)


def test_qwen4_indexed_attention_layers_take_the_qkvo_targets():
    config = _qwen4_config("qwen4_moe")
    config["text_config"]["layer_types"] = ["linear_attention", "indexed_attention"]
    assert "model.language_model.layers.*.self_attn.q_proj" in get_hf_lora_targets(config).attention
