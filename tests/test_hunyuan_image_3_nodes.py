"""The node pack's structure: model detection, the separate text head, prompt rewriting, and the
multi-image and negative sequences the encoders build."""
import os
from types import SimpleNamespace

import pytest
import torch

from comfy.ldm.hunyuan_image_3.loader import FINGERPRINT_KEY, MODEL_FINGERPRINTS, detect_model_type, weight_fingerprint
from comfy.ldm.hunyuan_image_3.system_prompt import SYSTEM_PROMPTS, UNIFIED_SYSTEM_PROMPT_EN
from comfy.ldm.hunyuan_image_3.tokenizer import build_sequence, build_text_sequence

TOKENIZER_PATH = os.environ.get("HUNYUAN_IMAGE_3_TOKENIZER", "")
MULTI_CAPTURE_PATH = os.environ.get("HUNYUAN_IMAGE_3_MULTI_CAPTURE", "")
MODELS_DIR = os.environ.get("HUNYUAN_IMAGE_3_MODELS", os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(os.path.dirname(os.path.abspath(__file__)))))),
    "models", "diffusion_models"))
needs_tokenizer = pytest.mark.skipif(
    not os.path.exists(TOKENIZER_PATH), reason="set HUNYUAN_IMAGE_3_TOKENIZER to the repo's tokenizer.json")
needs_multi_capture = pytest.mark.skipif(
    not os.path.exists(MULTI_CAPTURE_PATH),
    reason="set HUNYUAN_IMAGE_3_MULTI_CAPTURE to dev/step12_multi_image_sequence.py's capture")

PLAIN = {"cfg_distilled": False, "use_meanflow": False}
DISTIL = {"cfg_distilled": True, "use_meanflow": True}


@pytest.fixture(scope="module")
def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(TOKENIZER_PATH)


# ------------------------------------------------------------------------------------ model detection

def test_undistilled_weights_fall_back_to_the_file_name_then_to_instruct():
    unknown = {FINGERPRINT_KEY: torch.ones(8, dtype=torch.bfloat16)}
    assert detect_model_type(unknown, "/x/my_base_finetune.safetensors") == "base"
    assert detect_model_type(unknown, "/x/hunyuan_image_3_instruct_w4a8.safetensors") == "instruct"
    assert detect_model_type(unknown, "/x/something.safetensors") == "instruct"


def test_the_distilled_embedders_decide_the_instruct_distil_whatever_the_name():
    # running the distilled contract without its embedders, or the plain one with them, is a broken
    # render rather than a choice, so the structure outranks the file name
    distilled = {FINGERPRINT_KEY: torch.ones(8, dtype=torch.bfloat16), "guidance_emb.mlp.0.weight": torch.zeros(1)}
    assert detect_model_type(distilled, "/x/hunyuan_image_3_base_w4a8.safetensors") == "instruct_distil"


def test_a_known_fingerprint_outranks_a_misleading_name():
    tensor = torch.arange(16, dtype=torch.bfloat16)
    fingerprint = weight_fingerprint(tensor)
    MODEL_FINGERPRINTS[fingerprint] = "base"
    try:
        assert detect_model_type({FINGERPRINT_KEY: tensor}, "/x/instruct.safetensors") == "base"
    finally:
        del MODEL_FINGERPRINTS[fingerprint]


@pytest.mark.parametrize("model_type,stem", [("instruct_distil", "instruct_distil"), ("instruct", "instruct"), ("base", "base")])
def test_the_published_checkpoints_are_recognised_by_their_weights(model_type, stem):
    path = os.path.join(MODELS_DIR, f"hunyuan_image_3_{stem}_w4a8.safetensors")
    if not os.path.exists(path):
        pytest.skip(f"{os.path.basename(path)} not present")
    from safetensors import safe_open
    with safe_open(path, "pt") as handle:
        state_dict = {FINGERPRINT_KEY: handle.get_tensor(FINGERPRINT_KEY)}
        if "guidance_emb.mlp.0.weight" in handle.keys():
            state_dict["guidance_emb.mlp.0.weight"] = torch.zeros(1)
    # a misleading name, so only the weights can be what answers
    assert detect_model_type(state_dict, "/x/renamed.safetensors") == model_type


def test_each_checkpoint_gets_its_own_system_prompt():
    assert SYSTEM_PROMPTS["instruct_distil"] == SYSTEM_PROMPTS["instruct"] == UNIFIED_SYSTEM_PROMPT_EN
    # the base's generation_config.json selects `use_system_prompt: "None"`
    assert SYSTEM_PROMPTS["base"] == ""


# ------------------------------------------------------------------------------------ text head

def test_the_head_loads_as_its_own_module(tmp_path):
    from safetensors.torch import save_file

    from comfy.ldm.hunyuan_image_3.rewrite import load_head

    config = SimpleNamespace(hidden_size=8, vocab_size=32, rms_norm_eps=1e-6)
    weights = {"lm_head.weight": torch.randn(32, 8).to(torch.bfloat16),
               "model.ln_f.weight": torch.rand(8).to(torch.bfloat16)}
    path = str(tmp_path / "head.safetensors")
    save_file(weights, path)
    head = load_head(path, "instruct", config).model

    hidden = torch.randn(2, 8).to(torch.bfloat16)
    normed = hidden.float() * torch.rsqrt(hidden.float().pow(2).mean(-1, keepdim=True) + 1e-6)
    expected = (normed * weights["model.ln_f.weight"].float()) @ weights["lm_head.weight"].float().t()
    torch.testing.assert_close(head(hidden).float(), expected, atol=0.1, rtol=0.05)

    bad = str(tmp_path / "bad.safetensors")
    save_file({"model.layers.0.weight": torch.zeros(1)}, bad)
    with pytest.raises(ValueError, match="not a text head"):
        load_head(bad, "instruct", config)


def test_auto_picks_the_head_matching_the_model(monkeypatch):
    import folder_paths

    from comfy.ldm.hunyuan_image_3 import rewrite

    files = ["hunyuan_image_3_instruct_cot_head.safetensors", "hunyuan_image_3_base_cot_head.safetensors"]
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda folder: files)
    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", lambda folder, name: f"/models/{name}")
    assert rewrite.resolve_head("auto", "base").endswith("base_cot_head.safetensors")
    assert rewrite.resolve_head("auto", "instruct").endswith("instruct_cot_head.safetensors")
    # the Instruct-Distil's head is byte-identical to the Instruct's, so that file serves it too
    assert rewrite.resolve_head("auto", "instruct_distil").endswith("instruct_cot_head.safetensors")
    assert rewrite.resolve_head(files[1], "instruct").endswith(files[1])
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda folder: [])
    with pytest.raises(FileNotFoundError, match="hunyuan_image_3_base_cot_head"):
        rewrite.resolve_head("auto", "base")


# ------------------------------------------------------------------------------------ text generation

class _ScriptedTransformer:
    """Records which tokens were fed after the prefill; the scripted head decides what comes next."""

    def __init__(self):
        self.fed = []

    def wte(self, ids):
        if ids.shape[-1] == 1:
            self.fed.append(int(ids.flatten()[0]))
        return torch.zeros(1, ids.shape[-1], 4)

    def __call__(self, embeds, freqs, mask=None, cache=None):
        return embeds


def test_a_transition_feeds_the_stop_token_before_the_forced_tokens():
    """The reference's `_StageTransitionLogitsProcessor` lets `</think>` into the context and then forces
    `<recaption>`; the rewrite is conditioned on both, so dropping the first changes it."""
    from comfy.ldm.hunyuan_image_3.rewrite import generate_text

    end_of_think, recaption, end_of_recaption = 7, 6, 8
    script = iter([5, end_of_think, 0, 9, end_of_recaption])

    def head(hidden):
        logits = torch.full((1, 16), -1e4)
        logits[0, next(script)] = 0
        return logits

    transformer = _ScriptedTransformer()
    model = SimpleNamespace(model=transformer, dtype=torch.float32,
                            config=SimpleNamespace(num_hidden_layers=1, attention_head_dim=8, rope_theta=10000.0))
    result = generate_text(model, head, {"ids": torch.tensor([1, 2, 3])}, stop_tokens=[end_of_recaption],
                           transitions={end_of_think: [recaption]}, max_new_tokens=16, device="cpu",
                           dtype=torch.float32)
    assert result["tokens"] == [5, end_of_think, recaption, 9, end_of_recaption]
    assert transformer.fed == [5, end_of_think, recaption, 9]


# ------------------------------------------------------------------------------------ sequences

@needs_tokenizer
@needs_multi_capture
def test_multi_image_and_negative_sequences_match_the_reference(tokenizer):
    """1-3 images, the rewriting stage over images, and CFG's negative, id for id against the reference's
    own image processor and tokenizer (`dev/step12_multi_image_sequence.py`)."""
    capture = torch.load(MULTI_CAPTURE_PATH, weights_only=False)
    prompt = capture["prompt"]
    cot = {"image_2_cot": "<recaption>a cat on a sofa</recaption>",
           "t2i_cfg_instruct_cot": "<think>plan it</think><recaption>a cat on a sofa</recaption>",
           "image_1_cfg_instruct_cot": "<recaption>a cat on a sofa</recaption>"}
    checked = 0
    for name, case in capture.items():
        if not isinstance(case, dict):
            continue
        # the reference sizes each image to its table row; the tower always gives 1024 patches here
        cond_images = [(tuple(size), (32, 32)) for size in case["cond_vae_sizes"]]
        template = "pretrain" if "base" in name else "instruct"
        contract = PLAIN if "cfg" in name else DISTIL
        for row in range(case["tokens"].shape[0]):
            if name.startswith("text_"):
                ids = build_text_sequence(tokenizer, prompt, case["system_prompt"], name.split("_")[1],
                                          cond_images=cond_images, sequence_template=template)["ids"]
            else:
                ids = build_sequence(tokenizer, prompt, "1024x1024", case["system_prompt"], cot_text=cot.get(name),
                                     cond_images=cond_images, sequence_template=template, uncond=row == 1,
                                     **contract)["ids"]
            assert ids.tolist() == case["tokens"][row].tolist(), f"{name}[{row}]"
            checked += 1
    assert checked == 20


@needs_tokenizer
def test_the_negative_blanks_only_the_text(tokenizer):
    kwargs = dict(cond_images=[((832, 1216), (32, 32))], cot_text="<recaption>a cat</recaption>", **PLAIN)
    positive = build_sequence(tokenizer, "a cat on a sofa", "1024x1024", UNIFIED_SYSTEM_PROMPT_EN, **kwargs)
    negative = build_sequence(tokenizer, "a cat on a sofa", "1024x1024", UNIFIED_SYSTEM_PROMPT_EN, uncond=True, **kwargs)
    cfg = tokenizer.token_to_id("<cfg>")
    changed = (positive["ids"] != negative["ids"]).nonzero().flatten()
    assert positive["ids"].shape == negative["ids"].shape
    assert (negative["ids"][changed] == cfg).all()
    prompt_tokens = len(tokenizer.encode("a cat on a sofa", add_special_tokens=False).ids)
    assert len(changed) == prompt_tokens + len(tokenizer.encode("a cat", add_special_tokens=False).ids)
    assert positive["cond_blocks"] == negative["cond_blocks"]


@needs_tokenizer
def test_the_model_derives_every_image_block_from_the_ids(tokenizer):
    """Two conditioning images plus the generated block: the geometry the model reads off the ids is the
    one the builder wrote, so each embedder lands where the sequence says it is."""
    from comfy.ldm.hunyuan_image_3.model import _sequence_from_ids

    config = SimpleNamespace(image_token_id=tokenizer.token_to_id("<img>"), **DISTIL)
    built = build_sequence(tokenizer, "combine them", "768x1024", UNIFIED_SYSTEM_PROMPT_EN,
                           cond_images=[((832, 1216), (26, 38)), ((1024, 1024), (32, 32))], **DISTIL)
    latents = torch.zeros(1, 32, built["token_height"], built["token_width"])
    cond_latents = [torch.zeros(1, 32, block["token_height"], block["token_width"]) for block in built["cond_blocks"]]
    grids = [torch.tensor([block["patch_height"], block["patch_width"]]) for block in built["cond_blocks"]]
    derived = _sequence_from_ids(built["ids"], latents, config, cond_latent=cond_latents, cond_patch_grid=grids)

    for key in ("image_slice", "timestep_position", "guidance_position", "timestep_r_position"):
        assert derived[key] == built[key], key
    for derived_block, built_block in zip(derived["cond_blocks"], built["cond_blocks"]):
        for key in ("vae_slice", "vit_slice", "timestep_position"):
            assert derived_block[key] == built_block[key], key
    assert derived["full_attention_slices"] == [block["joint_slice"] for block in built["cond_blocks"]] + [built["image_slice"]]
    with pytest.raises(ValueError, match="did not arrive"):
        _sequence_from_ids(built["ids"], latents, config, cond_latent=cond_latents[:1], cond_patch_grid=grids[:1])


@needs_tokenizer
def test_the_base_uses_its_own_ratio_table(tokenizer):
    """The base's table and vocabulary stop at `<img_ratio_32>`; the four extra rows (1024x768 and kin)
    arrived with the Instruct. The base's tokenizer does not have `<img_ratio_33>` at all."""
    instruct = build_sequence(tokenizer, "a cat", "768x1024", "", **PLAIN)
    base = build_sequence(tokenizer, "a cat", "768x1024", "", sequence_template="pretrain", extra_rows=False, **PLAIN)
    assert instruct["ratio_index"] == 33          # the extra 1024-high, 768-wide row
    assert base["ratio_index"] <= 32
    assert (base["token_height"], base["token_width"]) == (instruct["token_height"], instruct["token_width"])
    square = build_sequence(tokenizer, "a cat", "1024x1024", "", extra_rows=False, **PLAIN)
    assert square["ratio_index"] == 16


def test_the_tencent_files_ship_with_the_pack():
    from comfy.ldm.hunyuan_image_3.loader import CONFIG_PATH, TOKENIZER_PATH
    assert os.path.getsize(TOKENIZER_PATH) == 25028750
    assert os.path.exists(CONFIG_PATH)


# ------------------------------------------------------------------------------------ nodes

def _inputs(node):
    return {entry.id: entry for entry in node.define_schema().inputs}


def test_the_node_layout():
    from comfy_extras.nodes_hunyuan_image_3 import (HunyuanImage3ImageEncode, HunyuanImage3ModelLoader,
                                                    HunyuanImage3PromptRewriting, HunyuanImage3TextEncode)

    assert list(_inputs(HunyuanImage3ModelLoader)) == ["model"]
    text = _inputs(HunyuanImage3TextEncode)
    assert not {"image", "vae", "clip_vision", "system_prompt", "rewrite_prompt"} & set(text)
    for node in (HunyuanImage3TextEncode, HunyuanImage3ImageEncode):
        inputs = _inputs(node)
        assert inputs["prompt_rewriting"].optional and inputs["custom_system_prompt"].optional
        assert [output.display_name for output in node.define_schema().outputs] == \
            ["positive", "negative", "rewritten_prompt"]
    images = _inputs(HunyuanImage3ImageEncode)["images"]
    assert images.template.names == ["image_1", "image_2", "image_3"] and images.template.min == 1
    assert "cot_head" in _inputs(HunyuanImage3PromptRewriting)


def test_conditioning_images_are_sized_like_the_reference():
    from comfy_extras.nodes_hunyuan_image_3 import _resize_and_crop

    # 1200x800 -> the 1216x832 row (the reference's own processor, captured); 640x960 is scaled up
    assert tuple(_resize_and_crop(torch.rand(1, 800, 1200, 3), 1216, 832).shape) == (1, 832, 1216, 3)
    assert tuple(_resize_and_crop(torch.rand(1, 960, 640, 3), 832, 1216).shape) == (1, 1216, 832, 3)


def test_reference_vit_padding_input_is_last_and_on_by_default():
    from comfy_extras.nodes_hunyuan_image_3 import HunyuanImage3ImageEncode
    inputs = _inputs(HunyuanImage3ImageEncode)
    assert list(inputs)[-1] == "reference_vit_padding"
    assert getattr(inputs["reference_vit_padding"], "default", None) is True


GEN_IMAGE_CAPTURE_PATH = os.environ.get(
    "HUNYUAN_IMAGE_3_GEN_IMAGE_CAPTURE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dev",
                 "gen_image_cond_sequences.pt"))
needs_gen_image_capture = pytest.mark.skipif(
    not os.path.exists(GEN_IMAGE_CAPTURE_PATH),
    reason="set HUNYUAN_IMAGE_3_GEN_IMAGE_CAPTURE to the reference capture (dev/gen_image_cond_sequences.pt)")


@needs_tokenizer
@needs_gen_image_capture
def test_padded_image_stage_sequences_match_the_reference(tokenizer):
    """1-3 non-square conditioning images, image stage, id for id against the reference.

    The capture (`dev/gen_image_cond_sequences.pt`, taken the way `dev/step12_multi_image_sequence.py`
    takes its own) holds the reference's own `preprocess_inputs` ids for the image stage; the padded
    builder must reproduce them exactly.
    """
    from comfy.ldm.hunyuan_image_3.tokenizer import build_sequence
    capture = torch.load(GEN_IMAGE_CAPTURE_PATH, weights_only=False, map_location="cpu")
    checked = 0
    for name, case in capture["cases"].items():
        cond_images = [(tuple(size), tuple(grid))
                       for size, grid in zip(case["cond_vae_sizes"], case["cond_vit_grids"])]
        ids = build_sequence(tokenizer, capture["prompt"], capture["image_size"],
                             capture["system_prompt"], cond_images=cond_images,
                             cfg_distilled=False, use_meanflow=False,
                             reference_vit_padding=True)["ids"]
        assert ids.tolist() == case["ids"], name
        checked += 1
    assert checked == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the quantized kernels need CUDA")
@pytest.mark.parametrize("fmt", ["w4a8", "int8_convrot"])
def test_a_published_bank_loads_and_runs_on_this_comfyui(fmt):
    """Layer 0's expert bank from a published file, through the installed ComfyUI's quantized ops: the
    core's expert path and the pack's one-expert decode path must agree, and match the dequantized
    weight. A ComfyUI that changes its bank layout breaks this before it breaks a render."""
    import comfy.ops
    from safetensors import safe_open

    from comfy.ldm.hunyuan_image_3.loader import shared_codebooks
    from comfy.ldm.hunyuan_image_3.ops import expert_linear_sliced

    path = os.path.join(MODELS_DIR, f"hunyuan_image_3_instruct_distil_{fmt}.safetensors")
    if not os.path.exists(path):
        pytest.skip(f"{os.path.basename(path)} not present")
    prefix = "model.layers.0.mlp.experts_down_proj."
    with safe_open(path, "pt") as handle:
        state_dict = {key[len(prefix):]: handle.get_tensor(key) for key in handle.keys() if key.startswith(prefix)}
    shared_codebooks(state_dict)
    host = torch.nn.Module()
    host.bank = comfy.ops.mixed_precision_ops({}, torch.bfloat16).MoEExperts(64, 3072, 4096, bias=False, device="cpu")
    host.load_state_dict({f"bank.{key}": value for key, value in state_dict.items()}, strict=False)

    x = torch.randn(5, 3072, device="cuda", dtype=torch.bfloat16)
    for expert in (0, 63):
        reference = x.float() @ host.bank.expert_weight(expert).dequantize().to("cuda").float().T
        core = host.bank.expert_linear(x, expert)
        assert torch.equal(core, expert_linear_sliced(host.bank, x, expert))
        assert ((core.float() - reference).norm() / reference.norm()).item() < 0.02


# ------------------------------------------------------------------------------------ rewrite speedups

def test_dynamic_vram_units_place_dense_layers_before_expert_banks_and_wte_last():
    from comfy.ldm.hunyuan_image_3.model_base import HunyuanImage3Model, HunyuanImage3ModelConfig
    from comfy.ldm.hunyuan_image_3.ops import QuantlessMoEOps
    from test_hunyuan_image_3 import make_params

    params = make_params(vocab_size=64, patch_embed_hidden_dim=64, num_hidden_layers=2)
    cfg = HunyuanImage3ModelConfig(params, None, {"shift": 3.0}, dtype=torch.bfloat16,
                                   custom_operations=QuantlessMoEOps)
    wrapper = HunyuanImage3Model(cfg, device="cpu")
    dm = wrapper.diffusion_model

    first, last = wrapper.get_dynamic_vram__units()
    first_ids = {id(m) for m in first}
    last_ids = {id(m) for m in last}

    for layer in dm.model.layers:
        for dense in (layer.input_layernorm, layer.self_attn, layer.post_attention_layernorm,
                      layer.mlp.shared_mlp, layer.mlp.gate):
            assert id(dense) in first_ids
        for bank in (layer.mlp.experts_gate_up_proj, layer.mlp.experts_down_proj):
            assert id(bank) in last_ids
    for dense in (dm.vision_aligner, dm.patch_embed, dm.final_layer,
                  dm.time_embed, dm.time_embed_2, dm.timestep_emb,
                  dm.guidance_emb, dm.timestep_r_emb):
        assert id(dense) in first_ids
    assert last[-1] is dm.model.wte
    assert first_ids.isdisjoint(last_ids)


def test_layer_kv_cache_matches_full_attention_and_grows():
    from comfy.ldm.hunyuan_image_3.model import HunyuanImage3Attention, LayerKVCache, build_rope_freqs
    from test_hunyuan_image_3 import init_op_modules, make_params, ops_for

    torch.manual_seed(0)
    config = make_params()
    dtype = torch.float32
    module = HunyuanImage3Attention(config, dtype=dtype, operations=ops_for(dtype))
    init_op_modules(module, dtype)

    seq_len = 10
    hidden_states = torch.randn(1, seq_len, config.hidden_size)
    freqs = build_rope_freqs(seq_len, config.attention_head_dim, [], config.rope_theta)
    mask = torch.zeros(1, 1, seq_len, seq_len).masked_fill(
        ~torch.ones(seq_len, seq_len, dtype=torch.bool).tril(), float("-inf"))

    whole = module(hidden_states, freqs, mask)

    # initial_cap=3 forces multiple doublings while staying inside max_len
    cache = LayerKVCache(max_len=seq_len, initial_cap=3)
    steps = [module(hidden_states[:, :2], freqs[:, :, :2], mask[:, :, :2, :2], cache)]
    for pos in range(2, seq_len):
        steps.append(module(hidden_states[:, pos:pos + 1], freqs[:, :, pos:pos + 1], None, cache))
    stepwise = torch.cat(steps, dim=1)

    assert torch.allclose(whole, stepwise, atol=1e-5, rtol=1e-4)
    assert cache.length == seq_len
    assert cache.k.shape[1] == config.num_key_value_heads
    assert cache.k.shape[2] >= seq_len


@pytest.mark.parametrize("capacity", [0, 2, 16])
def test_expert_decode_cache_matches_exact_moe_forward(capacity):
    from comfy.ldm.hunyuan_image_3.model import HunyuanImage3MoE
    from comfy.ldm.hunyuan_image_3.ops import (ExpertDecodeCache, QuantlessMoEOps,
                                               expert_decode_context)
    from test_hunyuan_image_3 import make_params

    torch.manual_seed(7)
    config = make_params(num_experts=8, moe_topk=2, moe_intermediate_size=16, hidden_size=32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    moe = HunyuanImage3MoE(config, dtype=dtype, device="cpu", operations=QuantlessMoEOps)
    with torch.no_grad():
        for p in moe.parameters():
            p.copy_(torch.randn(p.shape) * 0.05)

    # Move only dense modules to device; keep expert banks on CPU to exercise transfer + cache.
    for dense in (moe.shared_mlp, moe.gate):
        dense.to(device)

    xs = [torch.randn(1, 1, config.hidden_size, device=device, dtype=dtype) for _ in range(6)]
    expected = []
    with expert_decode_context(None, prefer_resident_bank=True):
        for x in xs:
            expected.append(moe(x))

    cache = ExpertDecodeCache(device=device, capacity=capacity, use_async=device.type == "cuda")
    try:
        with expert_decode_context(cache, prefer_resident_bank=False):
            got = [moe(x) for x in xs]
            # Repeat the same tokens to exercise cache hits.
            got_repeat = [moe(x) for x in xs]
    finally:
        hits, misses = cache.hits, cache.misses
        cache.close()

    for out_ref, out_got, out_rep in zip(expected, got, got_repeat):
        torch.testing.assert_close(out_got, out_ref, atol=0, rtol=0)
        torch.testing.assert_close(out_rep, out_ref, atol=0, rtol=0)
    assert hits + misses == len(xs) * 2 * config.moe_topk
    if capacity == 0:
        assert hits == 0 and misses == len(xs) * 2 * config.moe_topk
    elif capacity == 16:
        assert hits > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the quantized kernels need CUDA")
@pytest.mark.parametrize("fmt", ["w4a8", "int8_convrot"])
def test_expert_decode_cache_matches_published_quantized_bank(fmt):
    import comfy.ops
    from safetensors import safe_open

    from comfy.ldm.hunyuan_image_3.loader import shared_codebooks
    from comfy.ldm.hunyuan_image_3.model import _swiglu
    from comfy.ldm.hunyuan_image_3.ops import ExpertDecodeCache, expert_linear_sliced

    path = os.path.join(MODELS_DIR, f"hunyuan_image_3_instruct_distil_{fmt}.safetensors")
    if not os.path.exists(path):
        pytest.skip(f"{os.path.basename(path)} not present")

    ops_cls = comfy.ops.mixed_precision_ops({}, torch.bfloat16)
    moe = torch.nn.Module()
    moe.top_k = 2
    moe.shared_mlp = lambda h: torch.zeros_like(h)
    moe.experts_gate_up_proj = ops_cls.MoEExperts(64, 4096, 6144, bias=False, device="cpu")
    moe.experts_down_proj = ops_cls.MoEExperts(64, 3072, 4096, bias=False, device="cpu")
    with safe_open(path, "pt") as handle:
        gu_prefix = "model.layers.0.mlp.experts_gate_up_proj."
        dn_prefix = "model.layers.0.mlp.experts_down_proj."
        gu_sd = {k[len(gu_prefix):]: handle.get_tensor(k) for k in handle.keys() if k.startswith(gu_prefix)}
        dn_sd = {k[len(dn_prefix):]: handle.get_tensor(k) for k in handle.keys() if k.startswith(dn_prefix)}
    shared_codebooks(gu_sd)
    shared_codebooks(dn_sd)
    combined_sd = {f"experts_gate_up_proj.{k}": v for k, v in gu_sd.items()}
    combined_sd.update({f"experts_down_proj.{k}": v for k, v in dn_sd.items()})
    moe.load_state_dict(combined_sd, strict=False)

    torch.manual_seed(0)
    x = torch.randn(1, 1, 4096, device="cuda", dtype=torch.bfloat16)
    flat = x.reshape(1, 4096)
    expert_ids = [0, 63]
    weights = torch.tensor([0.6, 0.4], device="cuda", dtype=torch.bfloat16)

    ref = torch.zeros_like(flat)
    for pos, e in enumerate(expert_ids):
        gu = expert_linear_sliced(moe.experts_gate_up_proj, flat, e)
        dn = expert_linear_sliced(moe.experts_down_proj, _swiglu(gu), e)
        ref = ref + dn * weights[pos]
    ref = ref.view(1, 1, 4096)

    cache = ExpertDecodeCache(device="cuda", capacity=4, use_async=True)
    try:
        out1 = cache.run_moe_token(moe, x, flat, expert_ids, weights, _swiglu)
        out2 = cache.run_moe_token(moe, x, flat, expert_ids, weights, _swiglu)
    finally:
        hits, misses = cache.hits, cache.misses
        cache.close()

    assert torch.equal(out1, ref)
    assert torch.equal(out2, ref)
    assert misses == 2 and hits == 2


def test_next_token_sampling_filters():
    from comfy.ldm.hunyuan_image_3.rewrite import _next_token

    logits = torch.tensor([2.0, 5.0, -1.0, 4.0, 0.5])
    # Greedy with no penalty
    assert _next_token(logits, [], False, 1.0, 1.0, 0, 1.0) == 1
    # Repetition penalty matches between history list and seen_mask tensor
    seen_mask = torch.tensor([False, True, True, False, False])
    assert _next_token(logits, [1, 2], False, 1.0, 1.0, 0, 2.0) == 3
    assert _next_token(logits, [], False, 1.0, 1.0, 0, 2.0, seen_mask=seen_mask) == 3

    # top_k + top_p sampling only selects from allowed top candidates and is deterministic per seed
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    samples1 = [_next_token(logits, [], True, 0.8, 0.9, 2, 1.0, g1) for _ in range(32)]
    samples2 = [_next_token(logits, [], True, 0.8, 0.9, 2, 1.0, g2) for _ in range(32)]
    assert samples1 == samples2
    assert set(samples1).issubset({1, 3})

    # top_p without top_k also respects the probability nucleus
    sharp = torch.tensor([0.0, 10.0, 0.0, 0.0, 0.0])
    assert _next_token(sharp, [], True, 1.0, 0.5, 0, 1.0, torch.Generator().manual_seed(0)) == 1


# ------------------------------------------------------------------------------------ preview & diffusion speedups

def test_latent_preview_rgb_factors():
    from PIL import Image
    from latent_preview import Latent2RGBPreviewer
    from hy3pack.latent_formats import HunyuanImage3

    fmt = HunyuanImage3()
    assert fmt.latent_rgb_factors is not None
    assert len(fmt.latent_rgb_factors) == fmt.latent_channels
    assert all(len(row) == 3 for row in fmt.latent_rgb_factors)
    assert fmt.latent_rgb_factors_bias is not None and len(fmt.latent_rgb_factors_bias) == 3

    previewer = Latent2RGBPreviewer(fmt.latent_rgb_factors, fmt.latent_rgb_factors_bias)
    z = torch.randn(1, fmt.latent_channels, 1, 8, 8)
    img = previewer.decode_latent_to_preview(z)
    assert isinstance(img, Image.Image) and img.mode == "RGB" and img.size == (8, 8)


def test_vae_fused_silu_matches_swish():
    from comfy.ldm.hunyuan_image_3.vae import HunyuanImage3VAEResnetBlock, swish
    import comfy.ops

    torch.manual_seed(0)
    x = torch.randn(1, 32, 2, 8, 8)
    torch.testing.assert_close(swish(x), x * torch.sigmoid(x), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(swish(x.clone(), inplace=True), x * torch.sigmoid(x), atol=1e-6, rtol=1e-6)

    block = HunyuanImage3VAEResnetBlock(32, 32, operations=comfy.ops.disable_weight_init)
    with torch.no_grad():
        for p in block.parameters():
            p.copy_(torch.randn(p.shape) * 0.05)
        got = block(x)
        h = block.norm1(x)
        h = block.conv1(h * torch.sigmoid(h))
        h = block.norm2(h)
        h = block.conv2(h * torch.sigmoid(h))
        expected = x + h
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_condition_on_image_runs_vision_tower_once(monkeypatch):
    import comfy_extras.nodes_hunyuan_image_3 as nodes_mod
    import comfy.clip_model
    import comfy.model_management

    calls = {"model": 0, "padded": 0}

    class _FakeVAE:
        def encode(self, img):
            return torch.zeros(1, 32, 1, 64, 64)

    class _FakeClipVision:
        config = {"patch_size": 16}
        load_device = torch.device("cpu")
        image_mean = [0.5, 0.5, 0.5]
        image_std = [0.5, 0.5, 0.5]
        patcher = object()

        def model(self, pixel_values=None, intermediate_output=None):
            calls["model"] += 1
            return (torch.zeros(1, 512, 1152),)

    class _FakeModel:
        class model:
            class diffusion_model:
                @staticmethod
                def vision_aligner(x):
                    return torch.zeros(x.shape[0], x.shape[1], 64, dtype=x.dtype)

    monkeypatch.setattr(comfy.model_management, "load_model_gpu", lambda p: None)
    monkeypatch.setattr(comfy.model_management, "intermediate_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        comfy.clip_model, "siglip2_preprocess",
        lambda *a, **k: torch.zeros(1, 512, 16 * 16 * 3))
    # 512 < 1024 patches (non-square: pixels shaped (1, 3, 256, 512) -> 16x32 = 512)
    monkeypatch.setattr(
        comfy.clip_model, "siglip2_preprocess",
        lambda *a, **k: torch.zeros(1, 3, 256, 512))

    def _fake_padded(clip_vision, pixels, ph, pw):
        calls["padded"] += 1
        return torch.zeros(1, 1024, 1152)

    monkeypatch.setattr(nodes_mod, "_padded_tower_tokens", _fake_padded)
    cfg = SimpleNamespace(image_base_size=1024)
    image = torch.zeros(1, 800, 1600, 3)

    # With reference_vit_padding=True on non-square image: ONLY _padded_tower_tokens runs
    nodes_mod._condition_on_image(_FakeModel(), image, _FakeVAE(), _FakeClipVision(), cfg, 1.0, 1.0, True)
    assert calls == {"model": 0, "padded": 1}

    # With reference_vit_padding=False: ONLY clip_vision.model runs
    calls = {"model": 0, "padded": 0}
    nodes_mod._condition_on_image(_FakeModel(), image, _FakeVAE(), _FakeClipVision(), cfg, 1.0, 1.0, False)
    assert calls == {"model": 1, "padded": 0}


def test_diffusion_run_cache_prefix_kv_matches_full_forward():
    from comfy.ldm.hunyuan_image_3.model import DiffusionRunCache, HunyuanImage3
    from comfy.ldm.hunyuan_image_3.ops import QuantlessMoEOps
    from test_hunyuan_image_3 import make_params

    torch.manual_seed(0)
    params = make_params(vocab_size=64, patch_embed_hidden_dim=32, num_hidden_layers=2,
                         num_experts=4, moe_topk=2, moe_intermediate_size=16, hidden_size=32,
                         num_attention_heads=4, num_key_value_heads=2, attention_head_dim=8,
                         vae_latent_channels=32, image_token_id=10, cfg_distilled=True, use_meanflow=True)
    model = HunyuanImage3(params, dtype=torch.float32, device="cpu", operations=QuantlessMoEOps)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape) * 0.05)

    # Sequence: [text, cond_vae(4), sep, cond_vit(4), text, t, g, r, gen(4)]
    cond_latent = [torch.randn(1, 32, 2, 2)]
    cond_vit = [torch.randn(1, 4, 32)]
    cond_vit_grid = [torch.tensor([2, 2])]
    pos_ids = torch.tensor([1, 2, 10, 10, 10, 10, 3, 10, 10, 10, 10, 4, 5, 6, 7, 10, 10, 10, 10])
    neg_ids = torch.tensor([1, 9, 10, 10, 10, 10, 3, 10, 10, 10, 10, 4, 5, 6, 7, 10, 10, 10, 10])
    sample_sigmas = torch.tensor([1.0, 0.7, 0.3, 0.0])
    guidance = torch.tensor([2500.0])

    run_cache = DiffusionRunCache()
    with torch.no_grad():
        for step_idx in range(3):
            x = torch.randn(1, 32, 1, 2, 2)
            sigma = sample_sigmas[step_idx:step_idx + 1]
            t = sigma * 1000.0
            for uuid, ids in (("pos", pos_ids), ("neg", neg_ids)):
                ref = model(x, t, guidance=guidance, ids=ids, cond_latent=cond_latent,
                            cond_vit=cond_vit, cond_vit_grid=cond_vit_grid,
                            transformer_options={"sample_sigmas": sample_sigmas, "sigmas": sigma,
                                                 "uuids": [uuid]})
                got = model(x, t, guidance=guidance, ids=ids, cond_latent=cond_latent,
                            cond_vit=cond_vit, cond_vit_grid=cond_vit_grid,
                            transformer_options={"sample_sigmas": sample_sigmas, "sigmas": sigma,
                                                 "uuids": [uuid], "hy3_run_cache": run_cache})
                torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-3)
        assert len(run_cache._prefix_entries) == 2
        run_cache.clear()
        assert len(run_cache._prefix_entries) == 0
        assert run_cache._mask is None and run_cache._freqs is None and run_cache._suffix_mask is None


@pytest.mark.parametrize("capacity", [0, 4, 16])
def test_expert_decode_cache_batch_matches_exact_moe_forward(capacity):
    from comfy.ldm.hunyuan_image_3.model import HunyuanImage3MoE
    from comfy.ldm.hunyuan_image_3.ops import (ExpertDecodeCache, QuantlessMoEOps,
                                               expert_decode_context)
    from test_hunyuan_image_3 import make_params

    torch.manual_seed(11)
    config = make_params(num_experts=32, moe_topk=2, moe_intermediate_size=16, hidden_size=32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    moe = HunyuanImage3MoE(config, dtype=dtype, device="cpu", operations=QuantlessMoEOps)
    with torch.no_grad():
        for p in moe.parameters():
            p.copy_(torch.randn(p.shape) * 0.05)
    for dense in (moe.shared_mlp, moe.gate):
        dense.to(device)

    x = torch.randn(1, 5, config.hidden_size, device=device, dtype=dtype)
    with expert_decode_context(None, prefer_resident_bank=True):
        ref = moe(x)

    cache = ExpertDecodeCache(device=device, capacity=capacity, use_async=device.type == "cuda")
    try:
        with expert_decode_context(cache, prefer_resident_bank=False):
            got1 = moe(x)
            got2 = moe(x)
    finally:
        hits, misses = cache.hits, cache.misses
        cache.close()

    torch.testing.assert_close(got1, ref, atol=0, rtol=0)
    torch.testing.assert_close(got2, ref, atol=0, rtol=0)
    if capacity == 16:
        assert hits > 0 and misses > 0


def test_speculative_ngram_decode_matches_standard_greedy_and_handles_transitions(monkeypatch):
    from comfy.ldm.hunyuan_image_3.model import HunyuanImage3
    from comfy.ldm.hunyuan_image_3.ops import QuantlessMoEOps
    from comfy.ldm.hunyuan_image_3.rewrite import (_ngram_draft, _verify_draft_token,
                                                   generate_text)
    from test_hunyuan_image_3 import make_params

    # Drafter unit check
    assert _ngram_draft([1, 2, 3, 4, 5, 6, 7, 1, 2, 3], max_draft=3, min_ngram=3) == [4, 5, 6]
    assert _ngram_draft([1, 2, 3, 4, 5, 6, 7, 1, 2, 3], max_draft=3, min_ngram=3, stop_set={5}) == [4]

    # Exact rejection-sampling edge checks
    sharp_hit = torch.tensor([0.0, 20.0, 0.0, 0.0])
    assert _verify_draft_token(sharp_hit, 1, [], True, 1.0, 1.0, 0, 1.0) == (True, 1)
    accepted, repl = _verify_draft_token(sharp_hit, 0, [], True, 1.0, 1.0, 0, 1.0)
    assert (not accepted) and repl == 1

    # End-to-end greedy equivalence on a real HunyuanImage3 model with repetition penalty + transition
    torch.manual_seed(3)
    params = make_params(vocab_size=32, patch_embed_hidden_dim=32, num_hidden_layers=2,
                         num_experts=4, moe_topk=2, moe_intermediate_size=16, hidden_size=32,
                         num_attention_heads=4, num_key_value_heads=2, attention_head_dim=8)
    model = HunyuanImage3(params, dtype=torch.float32, device="cpu", operations=QuantlessMoEOps)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape) * 0.1)

    head_w = torch.randn(32, 32) * 0.1

    def head(h):
        # Return logits over the whole sequence (1, L, 32)
        return h @ head_w.t()

    # Prompt contains repeating trigrams to trigger n-gram drafts
    seq = {"ids": torch.tensor([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3])}
    for rep in (1.0, 1.15):
        monkeypatch.setenv("HUNYUAN_IMAGE_3_NO_SPECULATIVE", "1")
        plain = generate_text(model, head, seq, stop_tokens=[30], transitions={29: [28]},
                              max_new_tokens=20, do_sample=False, repetition_penalty=rep,
                              device="cpu", dtype=torch.float32)
        monkeypatch.delenv("HUNYUAN_IMAGE_3_NO_SPECULATIVE", raising=False)
        spec = generate_text(model, head, seq, stop_tokens=[30], transitions={29: [28]},
                             max_new_tokens=20, do_sample=False, repetition_penalty=rep,
                             device="cpu", dtype=torch.float32)
        assert spec["tokens"] == plain["tokens"], f"mismatch at repetition_penalty={rep}"


def test_fast_decode_linear_fallbacks_and_matches():
    from comfy.ldm.hunyuan_image_3.ops import expert_decode_context, fast_decode_linear

    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    lin = torch.nn.Linear(256, 128, bias=True).to(device=device, dtype=dtype)
    lin.weight_function = []
    lin.bias_function = []

    x1 = torch.randn(1, 2, 256, device=device, dtype=dtype)
    x_big = torch.randn(1, 16, 256, device=device, dtype=dtype)
    ref1 = lin(x1)
    ref_big = lin(x_big)

    # Outside decode context
    torch.testing.assert_close(fast_decode_linear(lin, x1), ref1, atol=0, rtol=0)
    with expert_decode_context(None, prefer_resident_bank=True):
        # Inside decode context, m=2
        torch.testing.assert_close(fast_decode_linear(lin, x1), ref1, atol=0, rtol=0)
        # m > 8 falls back cleanly
        torch.testing.assert_close(fast_decode_linear(lin, x_big), ref_big, atol=0, rtol=0)
        # Active weight_function falls back cleanly to module.forward
        calls = {"n": 0}
        orig_fwd = lin.forward

        def counted_fwd(inp):
            calls["n"] += 1
            return orig_fwd(inp)

        lin.forward = counted_fwd
        lin.weight_function = [lambda w: w * 2.0]
        torch.testing.assert_close(fast_decode_linear(lin, x1), ref1, atol=0, rtol=0)
        assert calls["n"] == 1
        lin.weight_function = []
        lin.forward = orig_fwd


def test_fast_w4a8_gemv_matches_quantized_linear():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for direct W4A8 GEMV")
    from comfy.ldm.hunyuan_image_3.ops import _fast_w4a8_gemv, clear_w4a8_scratch
    from comfy.quant_ops import AsymW4A8Int8Layout, QuantizedTensor

    torch.manual_seed(13)
    w_fp = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16) * 0.05
    qdata, params = AsymW4A8Int8Layout.quantize(w_fp, group_size=16, convrot_groupsize=256)
    qt = QuantizedTensor(qdata, "AsymW4A8Int8Layout", params)
    bias = torch.randn(64, device="cuda", dtype=torch.bfloat16) * 0.01

    try:
        for m in (1, 4, 8):
            x = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16)
            ref = torch.nn.functional.linear(x, qt, bias)
            got = _fast_w4a8_gemv(
                x, qt._qdata, qt._params.scale.view(torch.uint8), qt._params.s_channel,
                qt._params.codebook, bias, qt._params.group_size, qt._params.convrot_groupsize,
                torch.bfloat16)
            assert got is not None
            assert torch.equal(got, ref), f"mismatch at m={m}"
    finally:
        clear_w4a8_scratch()


def test_expert_decode_cache_host_pin_lru_matches_exact():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for pinned host LRU test")
    import comfy.ops
    from comfy.ldm.hunyuan_image_3.model import _swiglu
    from comfy.ldm.hunyuan_image_3.ops import ExpertDecodeCache, expert_linear_sliced
    from comfy.quant_ops import AsymW4A8Int8Layout

    torch.manual_seed(17)
    num_experts, hidden, inter = 4, 256, 256
    ops_cls = comfy.ops.mixed_precision_ops({}, torch.bfloat16)
    moe = torch.nn.Module()
    moe.top_k = 2
    moe.shared_mlp = lambda h: torch.zeros_like(h)
    moe.experts_gate_up_proj = ops_cls.MoEExperts(num_experts, hidden, 2 * inter, bias=False, device="cpu")
    moe.experts_down_proj = ops_cls.MoEExperts(num_experts, inter, hidden, bias=False, device="cpu")

    def build_bank(out_dim, in_dim):
        qs, s_rels, s_chans = [], [], []
        cb_ref = None
        for _ in range(num_experts):
            w = torch.randn(out_dim, in_dim, device="cuda", dtype=torch.bfloat16) * 0.05
            q, p = AsymW4A8Int8Layout.quantize(w, group_size=16, convrot_groupsize=256, codebook_tensor=cb_ref)
            if cb_ref is None:
                cb_ref = p.codebook
            qs.append(q.cpu())
            s_rels.append(p.scale.cpu())
            s_chans.append(p.s_channel.cpu())
        conf = torch.tensor(list(b'{"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256}'),
                            dtype=torch.uint8)
        return {
            "weight": torch.stack(qs, dim=0),
            "weight_s_rel": torch.stack(s_rels, dim=0),
            "weight_s_channel": torch.stack(s_chans, dim=0),
            "weight_codebook": cb_ref.cpu(),
            "comfy_quant": conf,
        }

    sd = {}
    for k, v in build_bank(2 * inter, hidden).items():
        sd[f"experts_gate_up_proj.{k}"] = v
    for k, v in build_bank(hidden, inter).items():
        sd[f"experts_down_proj.{k}"] = v
    moe.load_state_dict(sd, strict=False)

    x = torch.randn(1, 1, hidden, device="cuda", dtype=torch.bfloat16)
    flat = x.reshape(1, hidden)
    weights = torch.tensor([0.6, 0.4], device="cuda", dtype=torch.bfloat16)

    def ref_for(eids):
        out = torch.zeros_like(flat)
        for pos, e in enumerate(eids):
            gu = expert_linear_sliced(moe.experts_gate_up_proj, flat, e)
            dn = expert_linear_sliced(moe.experts_down_proj, _swiglu(gu), e)
            out = out + dn * weights[pos]
        return out.view(1, 1, hidden)

    # VRAM cap=1 forces eviction after every pair; host_pin_capacity=4 keeps all 4 in pinned host LRU.
    cache = ExpertDecodeCache(device="cuda", capacity=1, use_async=True, host_pin_capacity=4)
    try:
        out_a1 = cache.run_moe_token(moe, x, flat, [0, 1], weights, _swiglu)
        out_b1 = cache.run_moe_token(moe, x, flat, [2, 3], weights, _swiglu)
        out_a2 = cache.run_moe_token(moe, x, flat, [0, 1], weights, _swiglu)
        host_pin_hits = cache.host_pin_hits
        pageable_misses = cache.pageable_misses
        host_len = len(cache._host_entries)
    finally:
        cache.close()

    assert torch.equal(out_a1, ref_for([0, 1]))
    assert torch.equal(out_b1, ref_for([2, 3]))
    assert torch.equal(out_a2, ref_for([0, 1]))
    assert pageable_misses == 4 and host_pin_hits == 2 and host_len == 4
    assert len(cache._host_entries) == 0


def test_fast_moe_bank_w4a8_matches_bank_linear():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for direct chunked W4A8 MoE bank test")
    import comfy.ops
    from comfy.ldm.hunyuan_image_3.model import _bank_linear, _swiglu
    from comfy.ldm.hunyuan_image_3.ops import fast_moe_bank_w4a8
    from comfy.quant_ops import AsymW4A8Int8Layout

    torch.manual_seed(23)
    num_experts, hidden, inter = 5, 256, 256
    ops_cls = comfy.ops.mixed_precision_ops({}, torch.bfloat16)
    gu_mod = ops_cls.MoEExperts(num_experts, hidden, 2 * inter, bias=False, device="cpu")
    dn_mod = ops_cls.MoEExperts(num_experts, inter, hidden, bias=False, device="cpu")

    def build_bank(out_dim, in_dim):
        qs, s_rels, s_chans = [], [], []
        cb_ref = None
        for _ in range(num_experts):
            w = torch.randn(out_dim, in_dim, device="cuda", dtype=torch.bfloat16) * 0.05
            q, p = AsymW4A8Int8Layout.quantize(w, group_size=16, convrot_groupsize=256, codebook_tensor=cb_ref)
            if cb_ref is None:
                cb_ref = p.codebook
            qs.append(q.cpu())
            s_rels.append(p.scale.cpu())
            s_chans.append(p.s_channel.cpu())
        conf = torch.tensor(list(b'{"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256}'),
                            dtype=torch.uint8)
        return {
            "weight": torch.stack(qs, dim=0),
            "weight_s_rel": torch.stack(s_rels, dim=0),
            "weight_s_channel": torch.stack(s_chans, dim=0),
            "weight_codebook": cb_ref.cpu(),
            "comfy_quant": conf,
        }

    gu_mod.load_state_dict(build_bank(2 * inter, hidden), strict=False)
    dn_mod.load_state_dict(build_bank(hidden, inter), strict=False)

    # Counts cover: 0 (skip), 1 & 4 (GEMV), 16 (linear_chunked), 600 (convrot64 + gemm_chunked).
    counts = [0, 1, 4, 16, 600]
    total = sum(counts)
    sorted_flat = torch.randn(total, hidden, device="cuda", dtype=torch.bfloat16)
    weight_sorted = torch.rand(total, 1, device="cuda", dtype=torch.bfloat16)
    ref_out = torch.empty_like(sorted_flat)
    got_out = torch.empty_like(sorted_flat)

    with gu_mod.bank_resident(sorted_flat) as gu_e, dn_mod.bank_resident(sorted_flat) as dn_e:
        start = 0
        for e_idx, c in enumerate(counts):
            if not c:
                continue
            rows = slice(start, start + c)
            start += c
            gu_out = _bank_linear(gu_e, sorted_flat[rows], e_idx)
            dn_out = _bank_linear(dn_e, _swiglu(gu_out), e_idx)
            torch.mul(dn_out, weight_sorted[rows], out=ref_out[rows])
        ran = fast_moe_bank_w4a8(gu_e, dn_e, sorted_flat, weight_sorted, got_out, counts, _swiglu)

    assert ran is True
    assert torch.equal(got_out, ref_out)


def test_build_suffix_embeddings_matches_full_embeddings():
    from comfy.ldm.hunyuan_image_3.model import HunyuanImage3
    from comfy.ldm.hunyuan_image_3.ops import QuantlessMoEOps
    from comfy.ldm.hunyuan_image_3.pipeline import build_input_embeddings, build_suffix_embeddings
    from test_hunyuan_image_3 import make_params

    torch.manual_seed(29)
    params = make_params(vocab_size=64, patch_embed_hidden_dim=32, num_hidden_layers=1,
                         num_experts=2, moe_topk=1, moe_intermediate_size=16, hidden_size=32,
                         num_attention_heads=4, num_key_value_heads=2, attention_head_dim=8,
                         vae_latent_channels=32, image_token_id=10, cfg_distilled=True, use_meanflow=True)
    model = HunyuanImage3(params, dtype=torch.float32, device="cpu", operations=QuantlessMoEOps)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape) * 0.05)

    latents = torch.randn(1, 32, 2, 2)
    timestep = torch.tensor([500.0])
    guidance = torch.tensor([2500.0])
    timestep_r = torch.tensor([300.0])

    for trailing in ([], [12, 13]):
        ids = torch.tensor([1, 2, 3, 4, 5, 6, 10, 10, 10, 10] + trailing)
        prefix_len = 3
        seq = {
            "ids": ids,
            "image_slice": slice(6, 10),
            "token_height": 2,
            "token_width": 2,
            "timestep_position": 3,
            "guidance_position": 4,
            "timestep_r_position": 5,
            "cond_blocks": [],
        }
        full = build_input_embeddings(model, seq, latents, timestep, guidance, timestep_r)
        got = build_suffix_embeddings(model, seq, latents, timestep, guidance, timestep_r, prefix_len)
        torch.testing.assert_close(got, full[:, prefix_len:], atol=0, rtol=0)


def test_lookahead_wait_and_prefetch_order():
    from comfy.ldm.hunyuan_image_3.lookahead import LayerLookahead

    layers = [torch.nn.Identity() for _ in range(3)]
    la = LayerLookahead(layers, [0, 1, 2], torch.device("cpu"), enabled=False)
    la.enabled = True
    issued = []

    def fake_issue(index, position):
        if index not in la.pending:
            issued.append((index, position))
            la.pending[index] = (None, [])

    la._issue = fake_issue
    la.wait_current(0)
    assert issued == [(0, 0)]
    la.prefetch_next(0)
    assert issued == [(0, 0), (1, 1)]
    # Calling prefetch_next again for the same position is idempotent.
    la.prefetch_next(0)
    assert issued == [(0, 0), (1, 1)]
    la.pending.pop(0)
    la.wait_current(1)
    assert issued == [(0, 0), (1, 1)]
    la.prefetch_next(1)
    assert issued == [(0, 0), (1, 1), (2, 2)]


def test_vae_conv2d_and_last_frame_fast_paths_match_conv3d():
    import comfy.ops
    from comfy.ldm.hunyuan_image_3.vae import _conv3d_or_2d, _conv_out_last_frame

    torch.manual_seed(31)
    conv3 = comfy.ops.disable_weight_init.Conv3d(16, 12, kernel_size=3, stride=1, padding=1)
    conv1 = comfy.ops.disable_weight_init.Conv3d(16, 12, kernel_size=1, stride=1, padding=0)
    with torch.no_grad():
        for m in (conv3, conv1):
            for p in m.parameters():
                p.copy_(torch.randn(p.shape) * 0.05)

    x1 = torch.randn(1, 16, 1, 8, 8)
    x4 = torch.randn(1, 16, 4, 8, 8)
    with torch.no_grad():
        torch.testing.assert_close(_conv3d_or_2d(conv3, x1), conv3(x1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(_conv3d_or_2d(conv1, x1), conv1(x1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(_conv3d_or_2d(conv3, x4), conv3(x4), atol=0, rtol=0)
        torch.testing.assert_close(_conv_out_last_frame(conv3, x4), conv3(x4)[:, :, -1:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(_conv_out_last_frame(conv3, x1), conv3(x1)[:, :, -1:], atol=0, rtol=0)


def test_vae_conv_fast_paths_use_cast_context_for_vbar(monkeypatch):
    import comfy.ops
    from comfy.ldm.hunyuan_image_3.vae import _conv3d_or_2d, _conv_out_last_frame

    torch.manual_seed(32)
    conv3 = comfy.ops.disable_weight_init.Conv3d(16, 12, kernel_size=3, stride=1, padding=1)
    with torch.no_grad():
        for p in conv3.parameters():
            p.copy_(torch.randn(p.shape) * 0.05)

    # Simulate a VBAR-managed module with stale _v_weight/_v_signature that would abort if read directly.
    conv3._v = ("fake_vbar", 0, 1)
    conv3._v_weight = None
    conv3._v_signature = 123

    entered = []
    exited = []
    real_weight, real_bias = conv3.weight, conv3.bias

    class FakeCtx:
        def __init__(self, mod, x, offloadable=False):
            entered.append((mod, offloadable))

        def __enter__(self):
            return real_weight, real_bias

        def __exit__(self, *args):
            exited.append(True)

    monkeypatch.setattr(comfy.ops, "CastBiasWeightContext", FakeCtx)
    x1 = torch.randn(1, 16, 1, 8, 8)
    x4 = torch.randn(1, 16, 4, 8, 8)
    with torch.no_grad():
        out1 = _conv3d_or_2d(conv3, x1)
        out_last = _conv_out_last_frame(conv3, x4)
        torch.testing.assert_close(out1, conv3(x1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_last, conv3(x4)[:, :, -1:], atol=1e-5, rtol=1e-5)
    assert len(entered) == 2 and all(off for _, off in entered)
    assert len(exited) == 2


def test_expert_decode_cache_worker_staging_under_inference_mode():
    import concurrent.futures
    import types
    from comfy.ldm.hunyuan_image_3.ops import _HostPinnedExpert, _PinnedStage, _build_packed_layout

    class FakeQT:
        def __init__(self, qdata, scale, s_channel):
            self._qdata = qdata
            self._params = types.SimpleNamespace(
                scale=scale, s_channel=s_channel,
                group_size=16, convrot_groupsize=256, orig_dtype=torch.bfloat16)

    with torch.inference_mode():
        gu_src = FakeQT(
            torch.randint(-8, 7, (64, 32), dtype=torch.int8),
            torch.randint(0, 255, (64, 4), dtype=torch.uint8),
            torch.randn(64, dtype=torch.float32),
        )
        dn_src = FakeQT(
            torch.randint(-8, 7, (32, 32), dtype=torch.int8),
            torch.randint(0, 255, (32, 4), dtype=torch.uint8),
            torch.randn(32, dtype=torch.float32),
        )
        dense_gu = torch.randn(16, 16, dtype=torch.bfloat16)
        dense_dn = torch.randn(16, 16, dtype=torch.bfloat16)
        assert gu_src._qdata.is_inference()

        total_bytes, offsets, meta = _build_packed_layout(gu_src, dn_src)
        sig = (total_bytes, offsets, meta)
        host_slot = _HostPinnedExpert(total_bytes, offsets, meta, sig)
        pstage_w4a8 = _PinnedStage()
        pstage_dense = _PinnedStage()

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            ex.submit(host_slot.copy_from_src, gu_src, dn_src).result()
            ex.submit(pstage_w4a8.copy_from_w4a8, gu_src, dn_src, total_bytes, offsets, meta, sig).result()
            ex.submit(pstage_dense.copy_from, dense_gu, None, dense_dn, None).result()

        dst_host = torch.empty_like(host_slot.flat_buf)
        dst_host.copy_(host_slot.flat_buf)
        dst_w4a8 = torch.empty_like(pstage_w4a8.packed_buf)
        dst_w4a8.copy_(pstage_w4a8.packed_buf)
        assert torch.equal(host_slot.views[0], gu_src._qdata)
        assert torch.equal(pstage_w4a8.packed_views[0], gu_src._qdata)
        assert torch.equal(pstage_w4a8.packed_views[3], dn_src._qdata)
        assert torch.equal(pstage_dense.gate_up.qdata, dense_gu)
        assert torch.equal(pstage_dense.down.qdata, dense_dn)
        assert torch.equal(dst_host, host_slot.flat_buf)
        assert torch.equal(dst_w4a8, pstage_w4a8.packed_buf)
