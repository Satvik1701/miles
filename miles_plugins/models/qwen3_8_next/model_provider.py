"""Custom providers: miles' default model + forward hooks publishing the PLE
n-gram side channel (input token ids never reach a transformer layer), and the
multimodal one, which adds mRoPE and the frozen vision tower.
"""

import logging
from typing import TYPE_CHECKING

from megatron.core.models.gpt import GPTModel

from miles_plugins.models.qwen3_8_next.ops.ple import (
    Qwen38NextFrozenNGramEmbedding,
    build_ngram_contexts_packed,
    clear_ple_batch,
    publish_ple_batch,
)

if TYPE_CHECKING:
    from miles.utils.args.runtime import TrainerConfig

logger = logging.getLogger(__name__)


def _find_ple_embedding(model):
    for _, module in model.named_modules():
        if isinstance(module, Qwen38NextFrozenNGramEmbedding):
            return module
    return None


def _install_ple_context_hooks(model: GPTModel) -> None:
    ple_embedding = _find_ple_embedding(model)
    if ple_embedding is None:
        return

    def pre_hook(_module, args, kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids is None:
            return
        packed = kwargs.get("packed_seq_params")
        cu_seqlens = (
            getattr(packed, "cu_seqlens_q", None) if packed is not None else None
        )  # config-access-exempt: packed-sequence implementations may omit cumulative lengths
        flat = input_ids.reshape(-1)
        contexts = build_ngram_contexts_packed(flat, cu_seqlens, ple_embedding.ngram_size, ple_embedding.eos_token_id)
        ngram_ids = ple_embedding.compute_ngram_ids(contexts)
        publish_ple_batch(ngram_ids, cu_seqlens)

    def post_hook(_module, _args, _output):
        clear_ple_batch()

    model.register_forward_pre_hook(pre_hook, with_kwargs=True)
    model.register_forward_hook(post_hook)
    logger.info("PLE n-gram context hooks installed on the stage hosting the PLE layer")


def _release_mlp_norm_manager(module, _args, _output):
    module.mlp_norm_manager = None


def _install_mlp_norm_manager_release(model: GPTModel) -> None:
    """Megatron's mHC MLP path leaves each layer's ``mlp_norm_manager`` set after the forward. It holds the layer's
    normed hidden state; under layer recompute that keeps the recomputed graph, with the layer's input and its
    gradient, alive until the layer runs again (about 1.4 GiB per 1k tokens over the 40 layers)."""
    for module in model.modules():
        if hasattr(module, "mlp_norm_manager"):
            module.register_forward_hook(_release_mlp_norm_manager)


def get_qwen3_8_next_model_provider(
    pre_process: bool = True, post_process: bool = True, vp_stage=None, *, args: "TrainerConfig"
):
    from miles.backends.megatron_utils.model_provider import get_model_provider_func

    base_provider = get_model_provider_func(
        type(args).model_validate(dict(args) | {"custom_model_provider_path": None})
    )

    model = base_provider(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
    _install_ple_context_hooks(model)
    _install_mlp_norm_manager_release(model)
    return model


def get_qwen3_8_next_mm_model_provider(
    pre_process: bool = True, post_process: bool = True, vp_stage=None, *, args: "TrainerConfig"
):
    """Multimodal provider (Qwen4): the text model with mRoPE plus the frozen vision tower.

    Launch with ``--custom-model-provider-path`` set to this function, ``--position-embedding-type mrope`` and
    ``--multimodal-token-space-processing``. Qwen4 ships the Qwen3.5 vision tower, so ``qwen3_5.mm_towers``
    loads it from the HF checkpoint and writes its rows into the embedding; it is never trained, and the text
    parameters keep their names, so checkpoints, conversion and weight sync are the text model's.
    """
    from miles_plugins.models.qwen3_5.mm_towers import check_multimodal_setup, wire_mm_towers

    backend = args.backend
    if backend.position_embedding_type != "mrope":
        raise ValueError("the Qwen3.8-Next multimodal model rotates media by mRoPE; set --position-embedding-type mrope")
    if not args.multimodal_token_space_processing:
        raise ValueError(
            "the Qwen3.8-Next multimodal model takes its mRoPE positions from SGLang's token-space processor; "
            "set --multimodal-token-space-processing"
        )
    if args.qkv_format != "thd" or args.allgather_cp:
        raise ValueError(
            "the Qwen3.8-Next multimodal model packs its mRoPE positions per sample; "
            "use --qkv-format thd without --allgather-cp"
        )
    if args.megatron_to_hf_mode != "raw":
        raise ValueError(
            "the Qwen3.8-Next multimodal model takes its media row placement and mRoPE positions from the "
            "trainer, which builds them under --megatron-to-hf-mode raw only"
        )
    if backend.mtp_num_layers:
        raise ValueError("the Qwen3.8-Next multimodal model is built without MTP layers")
    if backend.overlap_moe_expert_parallel_comm:
        raise ValueError(
            "the Qwen3.8-Next multimodal model merges media in forward, which the 1F1B schedule plan skips"
        )

    model = get_qwen3_8_next_model_provider(pre_process, post_process, vp_stage, args=args)
    check_multimodal_setup(model.config, args.sglang)
    wire_mm_towers(model, args.hf_checkpoint)
    return model
