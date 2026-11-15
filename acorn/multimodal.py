"""
acorn.multimodal — 多模态 checkpoint 转换器
=============================================
把 HF 多模态 checkpoint 的"视觉塔 + projector"转换成 .mm 旁挂文件,
主 LLM 仍走常规 .acorn(不重写大文件)。

命名映射用"预设"表达(不同模型命名差异大, 用规则而非硬编码):

  llava :  vision_tower.vision_tower.encoder.layers.{i}.self_attn.{q,k,v}_proj.*
          vision_tower.vision_tower.embeddings.patch_embedding.{weight,bias}
          multi_modal_projector.linear_{1,2}.*
  gemma3:  vision_tower.vision_model.encoder.layers.{i}.self_attn.{q,k,v}_proj.*
          vision_tower.vision_model.embeddings.patch_embedding.{weight,bias}
          multi_modal_projector.mm_input_projection_weight
          multi_modal_projector.mm_soft_emb_norm.{weight,bias}
  clip   :  vision_model.encoder.layers.{i}.self_attn.{q,k,v}_proj.*
          vision_model.embeddings.patch_embedding.{weight,bias}

  若你的模型命名不同, 传 name_map 覆盖:
      {"patch_embed.weight": "你的.patch_embedding.weight", ...}

诚实说明:
  - 转换器只搬运张量 + 改布局, 不做数值等价性验证(需真模型对照)。
  - 视觉塔权重默认 fp32(视觉塔很小, 0.4B -> 1.6GB; 可开 quantize=True 走 int4)。
  - 投影器输出维度必须等于 LLM hidden_size, 否则注入会维度不匹配(明确报错)。
"""
from __future__ import annotations

import os
import re

from . import _ops as ops

if ops.HAS_NUMPY:
    import numpy as _np

__all__ = ["PRESETS", "convert_vision", "guess_vision_config"]

# 每个预设: (视觉塔前缀, projector 前缀, patch_embed 名, 层内命名模板)
PRESETS = {
    "llava": {
        "vision_prefix": "vision_tower.vision_tower.",
        "projector_prefix": "multi_modal_projector.",
        "patch_embed": "vision_tower.vision_tower.embeddings.patch_embedding.",
        "blocks": "vision_tower.vision_tower.encoder.layers.",
        "projector_linear": ("linear_1", "linear_2"),
        "projector_kind": "mlp",
        "norm_prefix": "vision_tower.vision_tower.",
    },
    "gemma3": {
        "vision_prefix": "vision_tower.vision_model.",
        "projector_prefix": "multi_modal_projector.",
        "patch_embed": "vision_tower.vision_model.embeddings.patch_embedding.",
        "blocks": "vision_tower.vision_model.encoder.layers.",
        "projector_linear": ("mm_input_projection_weight", None),
        "projector_kind": "linear",
        "norm_prefix": "vision_tower.vision_model.",
    },
    "clip": {
        "vision_prefix": "vision_model.",
        "projector_prefix": "visual_projection.",
        "patch_embed": "vision_model.embeddings.patch_embedding.",
        "blocks": "vision_model.encoder.layers.",
        "projector_linear": ("weight", None),
        "projector_kind": "linear",
        "norm_prefix": "vision_model.",
    },
}


def _read_tensors(src):
    """读 safetensors 文件或目录(多分片)。返回 name -> ndarray。"""
    from .safetensors import read_all, list_tensors
    out = {}
    if os.path.isdir(src):
        files = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
        for f in files:
            out.update(read_all(os.path.join(src, f)))
    else:
        out.update(read_all(src))
    return out


def _get(raw, *names):
    for n in names:
        if n in raw:
            return raw[n]
    return None


def guess_vision_config(raw, preset="llava"):
    """从张量形状猜视觉塔配置(image_size/patch/hidden/heads/layers)。"""
    p = PRESETS[preset]
    pe = _get(raw, p["patch_embed"] + "weight")
    if pe is None:
        raise RuntimeError(f"找不到 patch embedding({p['patch_embed']}weight)")
    hidden, c_in = int(pe.shape[0]), int(pe.shape[1])
    patch = int(round((c_in / 3) ** 0.5))
    # 层数: 找 "layers.N."
    idx = set()
    for k in raw:
        m = re.search(re.escape(p["blocks"]) + r"(\d+)\.", k)
        if m:
            idx.add(int(m.group(1)))
    n_layers = (max(idx) + 1) if idx else 0
    # 头数: q_proj 输出维度 / head_dim, head_dim 默认 hidden/16
    q = _get(raw, p["blocks"] + "0.self_attn.q_proj.weight")
    if q is not None:
        q_out = int(q.shape[0])
        for hd in (128, 64, 32, 16, 8):
            if q_out % hd == 0:
                head_dim = hd
                break
        else:
            head_dim = q_out
        n_heads = max(1, q_out // head_dim)
    else:
        head_dim, n_heads = hidden // 16, 16
    # image_size: pos_embed 的长度 -> (S/p)^2
    pos = _get(raw, p["vision_prefix"] + "embeddings.position_embedding.weight",
               p["vision_prefix"] + "embeddings.position_ids")
    image_size = 0
    if pos is not None and getattr(pos, "ndim", 1) == 2:
        n_p = int(pos.shape[0])
        s = int(round(n_p ** 0.5)) * patch
        image_size = s
    return {"patch_size": patch, "image_size": image_size or 224,
            "hidden_size": hidden, "num_heads": n_heads,
            "num_layers": n_layers, "head_dim": head_dim}


def convert_vision(src, out_mm: str, preset: str = "llava",
                   vision_cfg: dict = None, projector_cfg: dict = None,
                   llm_hidden: int = None, image_token: str = "<image>",
                   select: str = "all", quantize: bool = False,
                   name_map: dict = None, verbose: bool = True):
    """HF 多模态 checkpoint 的视觉塔+projector -> .mm 旁挂。

    src: safetensors 文件或目录
    out_mm: 输出 .mm 路径
    preset: "llava" | "gemma3" | "clip"
    llm_hidden: LLM 的 hidden_size(校验 projector 输出维度)
    quantize: 视觉塔权重也走 int4(省内存, 数值略损)
    """
    if preset not in PRESETS:
        raise ValueError(f"未知预设 {preset}; 可选 {list(PRESETS)}")
    p = PRESETS[preset]
    raw = _read_tensors(src)
    if not raw:
        raise RuntimeError(f"{src} 里没读到张量")
    vcfg = dict(vision_cfg or guess_vision_config(raw, preset))
    hidden = int(vcfg["hidden_size"])
    n_layers = int(vcfg.get("num_layers", 0))

    # ---- 视觉塔 ----
    v_tensors = {}
    pe_w = _get(raw, p["patch_embed"] + "weight")
    v_tensors["patch_embed.weight"] = pe_w
    pe_b = _get(raw, p["patch_embed"] + "bias")
    if pe_b is not None:
        v_tensors["patch_embed.bias"] = pe_b
    pos = _get(raw, p["vision_prefix"] + "embeddings.position_embedding.weight")
    if pos is not None and getattr(pos, "ndim", 1) == 2:
        v_tensors["pos_embed"] = pos
    for i in range(n_layers):
        b = p["blocks"] + f"{i}."
        # LayerNorm: HF 命名 layer_norm1/layer_norm2 或 ln1/ln2
        for src_pref, dst_pref in (("layer_norm1", "ln1"), ("layer_norm2", "ln2"),
                                   ("ln1", "ln1"), ("ln2", "ln2")):
            w = _get(raw, b + src_pref + ".weight")
            if w is not None:
                v_tensors[f"blocks.{i}.{dst_pref}.weight"] = w
                bb = _get(raw, b + src_pref + ".bias")
                if bb is not None:
                    v_tensors[f"blocks.{i}.{dst_pref}.bias"] = bb
        # QKV 融合
        q = _get(raw, b + "self_attn.q_proj.weight")
        k = _get(raw, b + "self_attn.k_proj.weight")
        vv = _get(raw, b + "self_attn.v_proj.weight")
        if q is not None and k is not None and vv is not None:
            v_tensors[f"blocks.{i}.attn.qkv.weight"] = _np.concatenate(
                [q, k, vv], axis=0).astype("float32")
            qb = _get(raw, b + "self_attn.q_proj.bias")
            kb = _get(raw, b + "self_attn.k_proj.bias")
            vb = _get(raw, b + "self_attn.v_proj.bias")
            if qb is not None and kb is not None and vb is not None:
                v_tensors[f"blocks.{i}.attn.qkv.bias"] = _np.concatenate(
                    [qb, kb, vb], axis=0).astype("float32")
        o = _get(raw, b + "self_attn.out_proj.weight")
        if o is not None:
            v_tensors[f"blocks.{i}.attn.proj.weight"] = o
            ob = _get(raw, b + "self_attn.out_proj.bias")
            if ob is not None:
                v_tensors[f"blocks.{i}.attn.proj.bias"] = ob
        # MLP
        f1 = _get(raw, b + "mlp.fc1.weight")
        f2 = _get(raw, b + "mlp.fc2.weight")
        if f1 is not None:
            v_tensors[f"blocks.{i}.mlp.fc1.weight"] = f1
            b1 = _get(raw, b + "mlp.fc1.bias")
            if b1 is not None:
                v_tensors[f"blocks.{i}.mlp.fc1.bias"] = b1
        if f2 is not None:
            v_tensors[f"blocks.{i}.mlp.fc2.weight"] = f2
            b2 = _get(raw, b + "mlp.fc2.bias")
            if b2 is not None:
                v_tensors[f"blocks.{i}.mlp.fc2.bias"] = b2
    # 末端 norm
    nw = _get(raw, p["norm_prefix"] + "post_layernorm.weight",
              p["norm_prefix"] + "layernorm.weight")
    if nw is not None:
        v_tensors["norm.weight"] = nw
        nb = _get(raw, p["norm_prefix"] + "post_layernorm.bias",
                  p["norm_prefix"] + "layernorm.bias")
        if nb is not None:
            v_tensors["norm.bias"] = nb

    # ---- projector ----
    pcfg = dict(projector_cfg or {})
    l1, l2 = p["projector_linear"]
    pp = p["projector_prefix"]
    kind = pcfg.pop("kind", p["projector_kind"])
    proj_tensors = {}
    if kind == "mlp":
        w1 = _get(raw, pp + l1 + ".weight")
        w2 = _get(raw, pp + l2 + ".weight")
        if w1 is None or w2 is None:
            raise RuntimeError(f"projector 权重缺失({pp}{l1}*/{l2}*)")
        proj_tensors["fc1.weight"] = w1
        proj_tensors["fc2.weight"] = w2
        b1 = _get(raw, pp + l1 + ".bias")
        b2 = _get(raw, pp + l2 + ".bias")
        if b1 is not None:
            proj_tensors["fc1.bias"] = b1
        if b2 is not None:
            proj_tensors["fc2.bias"] = b2
    else:
        w = _get(raw, pp + l1 + ".weight", pp + l1)
        if w is None:
            raise RuntimeError(f"projector 权重缺失({pp}{l1})")
        proj_tensors["weight"] = w
        b = _get(raw, pp + l1 + ".bias", pp + l1)
        if b is not None:
            proj_tensors["bias"] = b
    # Gemma3 的 soft-emb norm
    for extra, dst in (("mm_soft_emb_norm.weight", "norm.weight"),
                       ("mm_soft_emb_norm.bias", "norm.bias")):
        w = _get(raw, pp + extra)
        if w is not None:
            proj_tensors[dst] = w
            if "norm.bias" in proj_tensors and dst == "norm.bias":
                pass
            elif "norm.weight" in proj_tensors and dst == "norm.weight":
                pass

    # ---- 维度校验 ----
    out_dim = int(proj_tensors.get("weight", proj_tensors.get("fc2.weight")
                                   ).shape[0])
    if llm_hidden and out_dim != int(llm_hidden):
        raise RuntimeError(
            f"projector 输出维度 {out_dim} != LLM hidden_size {llm_hidden}"
            f" —— 注入会维度不匹配(请检查 preset / 模型是否带额外投影)")

    # ---- 打包 ----
    from .vision import build_mm_config, save_mm_sidecar
    from .pack import quantize_int4_blocks
    specs = []
    all_t = dict(v_tensors)
    all_t.update(proj_tensors)
    for name, arr in all_t.items():
        a = _np.asarray(arr, dtype="float32")
        if name_map and name in name_map:
            name = name_map[name]
        if quantize and a.ndim == 2 and min(a.shape) >= 64:
            pk, sc = quantize_int4_blocks(a.T)          # 块布局 (in, out)
            specs.append({"name": name, "dtype": "int4",
                          "shape": [a.shape[1], a.shape[0]],
                          "data": pk, "scales": sc, "layout": "blocks"})
        else:
            specs.append({"name": name, "dtype": "fp32", "shape": list(a.shape),
                          "data": a.tobytes(), "scales": None})
    mm_cfg = build_mm_config(vcfg, dict(pcfg, kind=kind),
                             image_token=image_token)
    mm_cfg["select"] = select
    save_mm_sidecar(out_mm, mm_cfg, specs)
    if verbose:
        print(f"  [mm] 视觉塔 {n_layers} 层 hidden={hidden} "
              f"patch={vcfg.get('patch_size')} image={vcfg.get('image_size')}")
        print(f"  [mm] projector {kind} -> {out_dim} 维, 共 {len(specs)} 个张量")
        print(f"  [mm] 已写入 {out_mm}")
    return out_mm
