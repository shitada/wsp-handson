"""
Step 3A: オープンウェイト LLM（Qwen/Qwen3.5-0.8B）の重み構造を実機で完全解剖する。
- 実際の層数・ハイブリッド層構成（Linear Attention vs Full Attention）
- テンソル名・サイズ・dtype・総パラメータ数
- tie_word_embeddings（Weight Tying：入口 embed_tokens と出口 lm_head の重み共有）の確認
- Step 3B/3C/3D で使う対象単語（東京 / Tokyo / とうきょう / 大阪 等）のトークン ID 確認
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-0.8B"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.perf_counter()
    print(f"Loading config & tokenizer for {MODEL_ID} ...")
    config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
        use_kernels=False,
    )
    model.eval()
    load_sec = time.perf_counter() - t0

    # Check Weight Tying (data_ptr comparison between input embeddings and lm_head)
    in_emb = model.get_input_embeddings().weight
    out_emb = model.get_output_embeddings().weight
    is_tied_ptr = in_emb.data_ptr() == out_emb.data_ptr()

    # Parameter inventory
    total_params = 0
    unique_ptrs = set()
    unique_params = 0
    group_counts: Counter[str] = Counter()
    sample_tensors = []

    for name, p in model.named_parameters():
        n = p.numel()
        total_params += n
        if p.data_ptr() not in unique_ptrs:
            unique_ptrs.add(p.data_ptr())
            unique_params += n
        # Categorize
        if "embed_tokens" in name:
            group_counts["embed_tokens"] += n
        elif "lm_head" in name:
            group_counts["lm_head"] += n
        elif "visual" in name or "vision" in name:
            group_counts["vision_encoder"] += n
        elif "mlp" in name:
            group_counts["text_mlp"] += n
        elif "attn" in name or "linear_attn" in name:
            group_counts["text_attention"] += n
        elif "norm" in name:
            group_counts["layer_norm"] += n
        else:
            group_counts["other"] += n

        if len(sample_tensors) < 30 or "lm_head" in name or "embed_tokens" in name:
            sample_tensors.append({"name": name, "shape": list(p.shape), "dtype": str(p.dtype), "numel": n})

    # Inspect text_config if multimodal wrapper
    text_cfg = getattr(config, "text_config", config)
    layer_types = getattr(text_cfg, "layer_types", None)
    num_layers = getattr(text_cfg, "num_hidden_layers", None)
    hidden_size = getattr(text_cfg, "hidden_size", None)
    intermediate_size = getattr(text_cfg, "intermediate_size", None)
    vocab_size = getattr(text_cfg, "vocab_size", None)
    tie_cfg = getattr(config, "tie_word_embeddings", getattr(text_cfg, "tie_word_embeddings", None))

    # Inspect key words tokenization for Step 3B / 3C / 3D
    probe_words = ["東京", "東京都", "東", "京", "Tokyo", " Tokyo", "とうきょう", "大阪", "大阪府", "Osaka", "パリ", "Paris"]
    token_map = {}
    for w in probe_words:
        ids = tokenizer.encode(w, add_special_tokens=False)
        pieces = [tokenizer.decode([i]) for i in ids]
        token_map[w] = {"ids": ids, "pieces": pieces}

    summary = {
        "model_id": MODEL_ID,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "load_sec": round(load_sec, 2),
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "layer_types_counts": dict(Counter(layer_types)) if layer_types else None,
        "layer_types": layer_types,
        "tie_word_embeddings_config": tie_cfg,
        "weight_tying_same_memory_ptr": is_tied_ptr,
        "input_embed_shape": list(in_emb.shape),
        "lm_head_shape": list(out_emb.shape),
        "total_params_with_ties": total_params,
        "unique_params": unique_params,
        "group_param_counts": dict(group_counts),
        "probe_tokens": token_map,
        "sample_tensors": sample_tensors,
    }
    (OUT_DIR / "3a_inspect_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== Step 3A 完了 (ロード時間: {load_sec:.2f} 秒) ===")
    print(f"モデル: {MODEL_ID} | 層数: {num_layers} | 隠れ次元: {hidden_size} | MLP中間次元: {intermediate_size} | 語彙数: {vocab_size}")
    if layer_types:
        print(f"ハイブリッド層内訳: {dict(Counter(layer_types))}")
    print(f"ユニーク総パラメータ数: {unique_params:,} 個")
    print(f"Weight Tying (embed_tokens と lm_head が同一メモリ共有): config={tie_cfg}, same_ptr={is_tied_ptr}")
    print(f"  embed_tokens.shape = {list(in_emb.shape)}, lm_head.shape = {list(out_emb.shape)}")
    print("\n部位別パラメータ数:")
    for k, v in group_counts.most_common():
        print(f"  {k:<18}: {v:>13,}")
    print("\nStep 3B/3C/3D 用ターゲット単語のトークン ID:")
    for w, info in token_map.items():
        print(f"  {w:<10} -> ids={info['ids']} pieces={info['pieces']}")


if __name__ == "__main__":
    main()
