import ast
from pathlib import Path
from typing import Tuple

import torch
from diffusers.models.embeddings import get_1d_rotary_pos_embed


def _load_rotary_symbols():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "core/finetune/models/wan_i2v/demb_samerope_trainer_act_pmcond.py"
    )
    module_ast = ast.parse(module_path.read_text())
    wanted = {
        "_apply_wan_rotary_complex",
        "_apply_wan_rotary_real_adjacent_pairs",
        "WanRotaryPosEmbed",
    }
    selected_nodes = [
        node
        for node in module_ast.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
    ]
    namespace = {
        "Tuple": Tuple,
        "get_1d_rotary_pos_embed": get_1d_rotary_pos_embed,
        "nn": torch.nn,
        "torch": torch,
    }
    exec(compile(ast.Module(body=selected_nodes, type_ignores=[]), str(module_path), "exec"), namespace)
    return (
        namespace["WanRotaryPosEmbed"],
        namespace["_apply_wan_rotary_complex"],
        namespace["_apply_wan_rotary_real_adjacent_pairs"],
    )


def test_real_rotary_matches_complex_adjacent_pair_convention() -> None:
    torch.manual_seed(0)

    wan_rotary_pos_embed, apply_wan_rotary_complex, apply_wan_rotary_real_adjacent_pairs = _load_rotary_symbols()

    attention_head_dim = 128
    latent_shape = (1, 16, 13, 60, 180)
    rope = wan_rotary_pos_embed(attention_head_dim=attention_head_dim, patch_size=(1, 2, 2), max_seq_len=192)
    rotary_emb = rope(torch.zeros(latent_shape, dtype=torch.float32))

    hidden_states = torch.randn(
        1,
        2,
        rotary_emb.shape[2],
        attention_head_dim,
        dtype=torch.float32,
    )

    expected = apply_wan_rotary_complex(hidden_states, rotary_emb)
    actual = apply_wan_rotary_real_adjacent_pairs(hidden_states, rotary_emb)

    max_abs_diff = (expected - actual).abs().max().item()
    assert actual.is_contiguous()
    assert max_abs_diff < 1e-4
