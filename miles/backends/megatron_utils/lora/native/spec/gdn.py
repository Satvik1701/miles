"""Native-LoRA spec for the Qwen3.5 GatedDeltaNet mixer layers (``linear_attn``)."""

from __future__ import annotations

import dataclasses

import torch.nn as nn

from miles.backends.megatron_utils.lora.native.modules.gdn import LoRAGDNInProj, attach_projection_delta
from miles.backends.megatron_utils.lora.native.modules.linear import (
    LoRAReplicatedPlainLinear,
    LoRASplitAdapter,
    LoRAUnreducedRowLinear,
    attach_adapter_forward,
    build_adapter,
)
from miles.backends.megatron_utils.lora.native.spec import layout as L
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext, ProjectionSpec, ShardLayout
from miles.backends.megatron_utils.lora.native.spec.layout import ModuleLayout, ProjectionBinding, attach_layout
from miles.utils.lora.hf_lora_targets import GDN_IN_PROJ_COMPONENTS_BY_MODULE, gdn_in_proj_served_targets

# (HF module a target selects, exported component, parameter prefix)
GDN_IN_PROJ_COMPONENTS = tuple(
    (module, component, component.removeprefix("in_proj_"))
    for module, components in GDN_IN_PROJ_COMPONENTS_BY_MODULE.items()
    for component in components
)


class Qwen35GDNSpec:
    """Canonical per-component adapters on the GDN input projections, and a row adapter on ``out_proj``.

    The layer gathers the sequence-parallel input itself and reduces ``out_proj``'s partial sums, so the
    adapters follow the full-sequence TP semantics.
    """

    name = "qwen3_5_gdn"
    hf_block = "linear_attn"
    supported_targets = frozenset(host for host, _component, _prefix in GDN_IN_PROJ_COMPONENTS) | {"out_proj"}
    out_proj_layout = ModuleLayout(
        name="qwen3_5_gdn_out_proj",
        full_sequence=True,
        singles=(
            ProjectionBinding(
                projection=ProjectionSpec("out_proj", "o", ShardLayout.ROW),
                module_attr="out_proj",
                in_dim=L.host_in_local("out_proj"),
                out_dim=L.hidden_size,
                adapter_attr="lora_o_adapter",
                adapter_class=LoRAUnreducedRowLinear,
            ),
        ),
    )

    def attach(self, block: nn.Module, layer: nn.Module, context: AttachContext) -> int:
        if not hasattr(block, "linear_attn"):  # config-access-exempt: only GDN mixer layers carry linear_attn
            return 0
        gdn = block.linear_attn
        hosts = (gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a)
        assert all(
            section is host.weight for section, host in zip(gdn.in_proj_sections(), hosts, strict=True)
        ), f"{type(gdn).__name__}'s in_proj GEMM is not the Qwen3.5 [in_proj_qkv, z, b, a] the adapter packs into"
        context = dataclasses.replace(context, full_sequence=True)
        hf_prefix = context.naming.block_prefix(layer, gdn.in_proj_qkv.weight, ["in_proj_qkv"])
        active = tuple(
            ProjectionSpec(component, param_prefix, ShardLayout.COLUMN)
            for host, component, param_prefix in GDN_IN_PROJ_COMPONENTS
            if context.lora.selects(f"{hf_prefix}{host}")
        )
        count = 0
        if active:
            L.assert_no_slots_under_cp_relayout(context)
            adapter = build_adapter(
                lambda slot_context: LoRAGDNInProj(
                    hf_prefix=hf_prefix, gdn=gdn, context=slot_context, projections=active
                ),
                context,
            )
            gdn.lora_in_proj_adapter = adapter
            attach_projection_delta(gdn, adapter)
            count += 1
        return count + attach_layout(gdn, self.out_proj_layout, layer, context)

    def served_targets(self, modules: list[str], hf_targets: list[str]) -> list[str]:
        return gdn_in_proj_served_targets(modules, hf_targets, self.hf_block)


class LoRAReplicatedGDNInProj(LoRASplitAdapter):
    """Independent component adapters over one plain ``nn.Linear`` input projection of a replicated GDN.

    The replicated layer keeps HF's own row order (q, k, v for ``in_proj_qkv``), so the delta needs no regrouping.
    """

    host_returns_bias = False


class ReplicatedQwen35GDNSpec(Qwen35GDNSpec):
    """Qwen3.5 GDN run replicated on every TP rank (``miles_plugins.models.qwen3_8_next.gdn.ReplicatedGatedDeltaNet``,
    Qwen4 / Qwen3.8-Next): plain ``nn.Linear`` ``in_proj_qkv`` / ``z`` / ``b`` / ``a`` and ``out_proj`` in HF layout.

    The adapters and their export names are the head-sharded spec's (canonical q / k / v / z / b / a components and
    ``out_proj``), so serving is unchanged. The layer sees the full sequence; only TP 1 is supported, since a
    replicated layer under TP > 1 would need its adapter gradients kept identical across ranks.
    """

    name = "qwen3_5_gdn_replicated"
    out_proj_layout = ModuleLayout(
        name="qwen3_5_gdn_replicated_out_proj",
        full_sequence=True,
        singles=(
            ProjectionBinding(
                projection=ProjectionSpec("out_proj", "o", ShardLayout.REPLICATED),
                module_attr="out_proj",
                in_dim=L.host_in_local("out_proj"),
                out_dim=L.hidden_size,
                adapter_attr="lora_o_adapter",
                adapter_class=LoRAReplicatedPlainLinear,
            ),
        ),
    )

    def attach(self, block: nn.Module, layer: nn.Module, context: AttachContext) -> int:
        if not hasattr(block, "linear_attn"):  # config-access-exempt: only GDN mixer layers carry linear_attn
            return 0
        assert context.tp_size == 1, "native LoRA on the replicated GDN supports tensor parallel size 1 only"
        gdn = block.linear_attn
        context = dataclasses.replace(context, full_sequence=True)
        hf_prefix = context.naming.block_prefix(layer, gdn.in_proj_qkv.weight, ["in_proj_qkv"])
        rows_by_host = {
            "in_proj_qkv": {"q": gdn.key_dim, "k": gdn.key_dim, "v": gdn.value_dim},
            "in_proj_z": {"z": gdn.value_dim},
            "in_proj_b": {"b": gdn.num_v_heads},
            "in_proj_a": {"a": gdn.num_v_heads},
        }
        count = 0
        for host, rows in rows_by_host.items():
            if not context.lora.selects(f"{hf_prefix}{host}"):
                continue
            active = tuple(
                ProjectionSpec(component, param_prefix, ShardLayout.COLUMN)
                for module, component, param_prefix in GDN_IN_PROJ_COMPONENTS
                if module == host
            )
            linear = getattr(gdn, host)  # config-access-exempt: the GDN names its input projection hosts
            adapter = build_adapter(
                lambda slot_context, linear=linear, active=active, rows=rows: LoRAReplicatedGDNInProj(
                    hf_prefix=hf_prefix,
                    reference=linear.weight,
                    context=slot_context,
                    projections=active,
                    rows_by_param_prefix=rows,
                ),
                context,
            )
            setattr(gdn, f"lora_{host}_adapter", adapter)
            attach_adapter_forward(linear, adapter)
            count += 1
        return count + attach_layout(gdn, self.out_proj_layout, layer, context)
