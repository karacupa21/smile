import re
import torch
from megatron.core import parallel_state as mpu


def convert_qwen3vl_to_hf(args, name, param):
    if name.startswith("module.module.language_model."):
        name = "module.module." + name[len("module.module.language_model.") :]

    if args.num_layers == 36 and args.hidden_size == 2560:
        # 4B
        hf_dir = "/mnt/shared-storage-user/ailab-sys/shipengcheng/CKPT/Qwen/Qwen3-VL-4B-Instruct/"
    else:
        # 8B
        hf_dir = "/mnt/shared-storage-user/ailab-sys/shipengcheng/CKPT/Qwen/Qwen3-VL-8B-Instruct/"

    if name.startswith("module.module.vision_model."):
        hf_name = "model.visual." + name[len("module.module.vision_model.") :]
        return [(hf_name, param)]

    for key, megatron_param in mcore_name_param:

        weight_path = os.path.join(hf_dir, weight_mapping[key])

        with safe_open(weight_path, framework="pt", device="cpu") as f:
            # 获取所有键名
            hf_param = f.get_tensor(key)

            if megatron_param.shape == hf_param.shape:
                if abs(megatron_param.cpu() - hf_param).sum() > 0:
                    print(
                        "[Debug] uncompatible",
                        key,
                        megatron_param.shape,
                        hf_param.shape,
                        abs(megatron_param.cpu() - hf_param).sum(),
                    )
            else:
                print("[Debug] uncompatible shape", key, megatron_param.shape, hf_param.shape)


def convert_qwen3vl_to_hf(args, name, param):
    """
    Convert Megatron-style Qwen3-VL parameter names to HF-style names.
    Supports both language model and vision model parameters.

    Args:
        args: megatron model args (num_attention_heads, kv_channels, etc.)
        name: str, Megatron parameter name
        param: torch.Tensor, parameter value

    Returns:
        List of tuples [(hf_name, hf_param), ...]
    """

    hf_name_param = None

    # ----------------------------
    # 1. language model & vision model parameters
    # ----------------------------

    try:
        head_dim = args.kv_channels if args.kv_channels is not None else args.hidden_size // args.num_attention_heads
    except (ZeroDivisionError, TypeError):
        head_dim = args.hidden_size // args.num_attention_heads
    value_num_per_group = args.num_attention_heads // args.num_query_groups

    decoder_layers_pattern = r"module\.module\.decoder\.layers\.(\d+)\.(.+)"
    match = re.match(decoder_layers_pattern, name)
    if match:
        layer_idx, rest = match.groups()
        # Everything goes under model.language_model.layers.{i}.*
        base = f"model.language_model.layers.{layer_idx}"

        if rest == "self_attention.linear_proj.weight":
            return [(f"{base}.self_attn.o_proj.weight", param)]

        elif rest == "self_attention.linear_qkv.weight":
            # Keep your original split logic -> q_proj/k_proj/v_proj
            param = param.view(args.num_query_groups, -1, head_dim, args.hidden_size)
            q_param, k_param, v_param = torch.split(param, split_size_or_sections=[value_num_per_group, 1, 1], dim=1)
            q_param = q_param.reshape(-1, args.hidden_size)
            k_param = k_param.reshape(-1, args.hidden_size)
            v_param = v_param.reshape(-1, args.hidden_size)
            return [
                (f"{base}.self_attn.q_proj.weight", q_param),
                (f"{base}.self_attn.k_proj.weight", k_param),
                (f"{base}.self_attn.v_proj.weight", v_param),
            ]

        elif rest == "self_attention.linear_qkv.bias":
            # Keep your original split logic -> q_proj/k_proj/v_proj bias
            param = param.view(args.num_query_groups, -1)
            q_bias, k_bias, v_bias = torch.split(
                param,
                split_size_or_sections=[value_num_per_group * head_dim, head_dim, head_dim],
                dim=1,
            )
            q_bias = q_bias.contiguous().flatten()
            k_bias = k_bias.contiguous().flatten()
            v_bias = v_bias.contiguous().flatten()
            return [
                (f"{base}.self_attn.q_proj.bias", q_bias),
                (f"{base}.self_attn.k_proj.bias", k_bias),
                (f"{base}.self_attn.v_proj.bias", v_bias),
            ]

        elif rest == "mlp.linear_fc1.weight":
            # Keep your original split logic -> gate_proj/up_proj
            gate_weight, up_weight = param.chunk(2, dim=0)
            return [
                (f"{base}.mlp.gate_proj.weight", gate_weight),
                (f"{base}.mlp.up_proj.weight", up_weight),
            ]

        elif rest == "mlp.linear_fc2.weight":
            return [(f"{base}.mlp.down_proj.weight", param)]

        elif rest == "self_attention.linear_qkv.layer_norm_weight":
            return [(f"{base}.input_layernorm.weight", param)]

        elif rest == "mlp.linear_fc1.layer_norm_weight":
            return [(f"{base}.post_attention_layernorm.weight", param)]

        # qk norm
        elif rest == "self_attention.q_layernorm.weight":
            return [(f"{base}.self_attn.q_norm.weight", param)]
        elif rest == "self_attention.k_layernorm.weight":
            return [(f"{base}.self_attn.k_norm.weight", param)]

    raise ValueError(f"Unknown parameter name: {name}")
