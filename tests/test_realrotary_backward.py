import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import Optional, Tuple

import pytest
import torch
import torch.nn.functional as F


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "core/finetune/models/wan_i2v/demb_samerope_trainer_act_pmcond.py"
)
TRAIN_LATENT_SHAPE = (1, 16, 13, 60, 180)
NUM_HEADS = 40
HEAD_DIM = 128
REFERENCE_SEQ = 1024


def _get_1d_rotary_pos_embed(
    dim: int,
    max_seq_len: int,
    theta: float,
    use_real: bool,
    repeat_interleave_real: bool,
    freqs_dtype: torch.dtype,
) -> torch.Tensor:
    assert not use_real
    assert not repeat_interleave_real
    assert dim % 2 == 0

    positions = torch.arange(max_seq_len, dtype=freqs_dtype)
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=freqs_dtype) / dim))
    phase = torch.outer(positions, inv_freq)
    return torch.polar(torch.ones_like(phase), phase)


def _load_rotary_symbols():
    module_ast = ast.parse(MODULE_PATH.read_text())
    wanted = {
        "_apply_wan_rotary",
        "_apply_wan_rotary_complex",
        "_apply_wan_rotary_real_adjacent_pairs",
        "_scaled_dot_product_attention_realrotary",
        "WanRotaryPosEmbed",
    }
    selected_nodes = [
        node
        for node in module_ast.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
    ]
    namespace = {
        "F": F,
        "Optional": Optional,
        "Tuple": Tuple,
        "get_1d_rotary_pos_embed": _get_1d_rotary_pos_embed,
        "nn": torch.nn,
        "os": os,
        "torch": torch,
    }
    exec(compile(ast.Module(body=selected_nodes, type_ignores=[]), str(MODULE_PATH), "exec"), namespace)
    return namespace


def _build_rotary_embedding(wan_rotary_pos_embed: type[torch.nn.Module]) -> torch.Tensor:
    rope = wan_rotary_pos_embed(attention_head_dim=HEAD_DIM, patch_size=(1, 2, 2), max_seq_len=192)
    rotary_emb = rope(torch.zeros(TRAIN_LATENT_SHAPE, dtype=torch.float32))
    assert rotary_emb.shape[2] == 35100
    return rotary_emb


def _run_sdpa_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    backend: torch.nn.attention.SDPBackend,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q = query.detach().clone().requires_grad_(True)
    k = key.detach().clone().requires_grad_(True)
    v = value.detach().clone().requires_grad_(True)
    with torch.nn.attention.sdpa_kernel([backend]):
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
    loss = output.float().square().mean()
    loss.backward()
    return (
        output.detach().float(),
        q.grad.detach().float(),
        k.grad.detach().float(),
        v.grad.detach().float(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_rotary_backward_matches_math_reference() -> None:
    torch.manual_seed(0)

    namespace = _load_rotary_symbols()
    wan_rotary_pos_embed = namespace["WanRotaryPosEmbed"]
    apply_wan_rotary_real_adjacent_pairs = namespace["_apply_wan_rotary_real_adjacent_pairs"]

    rotary_emb = _build_rotary_embedding(wan_rotary_pos_embed)[:, :, :REFERENCE_SEQ].to("cuda")
    query = torch.randn(1, NUM_HEADS, REFERENCE_SEQ, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)

    rotated_query = apply_wan_rotary_real_adjacent_pairs(query, rotary_emb).contiguous()
    rotated_key = apply_wan_rotary_real_adjacent_pairs(key, rotary_emb).contiguous()

    flash_output, flash_dq, flash_dk, flash_dv = _run_sdpa_backward(
        rotated_query,
        rotated_key,
        value,
        torch.nn.attention.SDPBackend.FLASH_ATTENTION,
    )
    math_output, math_dq, math_dk, math_dv = _run_sdpa_backward(
        rotated_query,
        rotated_key,
        value,
        torch.nn.attention.SDPBackend.MATH,
    )

    for grad in (flash_dq, flash_dk, flash_dv, math_dq, math_dk, math_dv):
        assert torch.isfinite(grad).all()

    assert (flash_output - math_output).abs().max().item() < 6e-2
    assert (flash_dq - math_dq).abs().max().item() < 8e-2
    assert (flash_dk - math_dk).abs().max().item() < 8e-2
    assert (flash_dv - math_dv).abs().max().item() < 8e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_rotary_backward_training_shape_no_crash() -> None:
    script = dedent(
        f"""
        import ast
        import json
        import os
        from pathlib import Path
        from typing import Optional, Tuple

        import torch
        import torch.nn.functional as F
        module_path = Path({str(MODULE_PATH)!r})
        module_ast = ast.parse(module_path.read_text())
        def get_1d_rotary_pos_embed(dim, max_seq_len, theta, use_real, repeat_interleave_real, freqs_dtype):
            assert not use_real
            assert not repeat_interleave_real
            assert dim % 2 == 0
            positions = torch.arange(max_seq_len, dtype=freqs_dtype)
            inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=freqs_dtype) / dim))
            phase = torch.outer(positions, inv_freq)
            return torch.polar(torch.ones_like(phase), phase)

        wanted = {{
            "_apply_wan_rotary",
            "_apply_wan_rotary_complex",
            "_apply_wan_rotary_real_adjacent_pairs",
            "_scaled_dot_product_attention_realrotary",
            "WanRotaryPosEmbed",
        }}
        selected_nodes = [
            node
            for node in module_ast.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
        ]
        namespace = {{
            "F": F,
            "Optional": Optional,
            "Tuple": Tuple,
            "get_1d_rotary_pos_embed": get_1d_rotary_pos_embed,
            "nn": torch.nn,
            "os": os,
            "torch": torch,
        }}
        exec(compile(ast.Module(body=selected_nodes, type_ignores=[]), str(module_path), "exec"), namespace)

        torch.manual_seed(0)
        torch.cuda.set_device(0)
        torch.backends.cuda.enable_cudnn_sdp(os.environ.get("PATH_B_ENABLE_CUDNN_SDP") == "1")
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(False)

        wan_rotary_pos_embed = namespace["WanRotaryPosEmbed"]
        apply_wan_rotary_real_adjacent_pairs = namespace["_apply_wan_rotary_real_adjacent_pairs"]
        sdpa_impl = namespace.get("_scaled_dot_product_attention_realrotary")

        rope = wan_rotary_pos_embed(attention_head_dim={HEAD_DIM}, patch_size=(1, 2, 2), max_seq_len=192)
        rotary_emb = rope(torch.zeros({TRAIN_LATENT_SHAPE!r}, dtype=torch.float32, device="cuda"))

        query = torch.randn(1, {NUM_HEADS}, rotary_emb.shape[2], {HEAD_DIM}, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        key = torch.randn_like(query, requires_grad=True)
        value = torch.randn_like(query, requires_grad=True)

        rotated_query = apply_wan_rotary_real_adjacent_pairs(query, rotary_emb).contiguous()
        rotated_key = apply_wan_rotary_real_adjacent_pairs(key, rotary_emb).contiguous()

        if sdpa_impl is None:
            cudnn_backend = getattr(torch.nn.attention.SDPBackend, "CUDNN_ATTENTION")
            with torch.nn.attention.sdpa_kernel([cudnn_backend]):
                output = F.scaled_dot_product_attention(
                    rotated_query,
                    rotated_key,
                    value,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                )
        else:
            output = sdpa_impl(rotated_query, rotated_key, value, attention_mask=None)

        loss = output.float().square().mean()
        loss.backward()
        torch.cuda.synchronize()

        payload = {{
            "grads_finite": bool(
                torch.isfinite(query.grad).all()
                and torch.isfinite(key.grad).all()
                and torch.isfinite(value.grad).all()
            ),
            "output_finite": bool(torch.isfinite(output).all()),
            "seq": int(rotary_emb.shape[2]),
        }}
        print(json.dumps(payload))
        """
    )
    env = os.environ.copy()
    env.setdefault("PATH_B_REAL_ROTARY", "1")
    env.setdefault("PATH_B_ENABLE_CUDNN_SDP", "1")

    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=MODULE_PATH.parents[4],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )

    assert completed.returncode == 0, (
        f"subprocess failed with return code {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )

    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["seq"] == 35100
    assert payload["output_finite"]
    assert payload["grads_finite"]
