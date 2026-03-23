"""
Zero-shot evaluation of Qwen3-8B on VA prediction using prompt-based generation.
This serves as the baseline to prove W1's necessity.

No fine-tuning - just use the pretrained model with prompts.
"""
import sys
import yaml
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from tqdm import tqdm
import numpy as np

sys.path.insert(0, '.')
from src.data.dimabsa2026 import load_samples, expand_to_aspect_level
from src.eval.generative_va import parse_generated_va
from src.eval.metrics_va import rmse_v, rmse_a, rmse_va, pcc_v, pcc_a

# Prompt template
SYSTEM_PROMPT = """You are a sentiment analysis expert. Predict the valence and arousal of the identified aspect in the sentence on a scale from 1 to 9.

Valence: 1 = most negative, 9 = most positive
Arousal: 1 = calm/low intensity, 9 = excited/high intensity

Return ONLY one bracketed pair in the format [valence#arousal], for example: [6.5#7.2]"""

USER_PROMPT_TEMPLATE = """Text: {text}

Aspect Term: {aspect}

Answer:"""


def build_messages(text: str, aspect: str):
    """Build chat messages for Qwen3."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text, aspect=aspect)}
    ]


def main():
    # Load model
    print("[INFO] Loading Qwen3-8B-Base (pretrained, no fine-tuning)...")
    model_path = "outputs/cache/hf_models/Qwen__Qwen3-8B-Base"
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()
    
    # Load dev data
    print("[INFO] Loading dev data...")
    cfg = {
        'data_dir': 'data/DimABSA2026/task-dataset/track_a/subtask_1/jpn',
        'dev_file': 'jpn_hotel_dev_task1.jsonl',
        'track': 'A',
        'lang': 'jpn',
        'domain': 'hotel'
    }
    dev_samples = load_samples(cfg, 'dev')
    dev_aspects = expand_to_aspect_level(dev_samples)
    print(f"[INFO] Loaded {len(dev_aspects)} aspect-level samples")
    
    # Evaluate
    predictions = []
    unparsable_count = 0
    
    print("[INFO] Running zero-shot evaluation...")
    for sample in tqdm(dev_aspects):
        messages = build_messages(sample['text'], sample['aspect'])
        
        # Apply chat template
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Generate
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=32,
                temperature=0.3,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        # Parse
        parsed = parse_generated_va(generated_text)
        
        if parsed is None:
            unparsable_count += 1
            # Use middle value as fallback
            pred_v, pred_a = 5.0, 5.0
        else:
            pred_v, pred_a = parsed['v'], parsed['a']
        
        predictions.append({
            'id': sample['id'],
            'aspect': sample['aspect'],
            'text': sample['text'],
            'true_v': sample['v'],
            'true_a': sample['a'],
            'pred_v': pred_v,
            'pred_a': pred_a,
            'generated_text': generated_text,
            'parsable': parsed is not None
        })
    
    # Calculate metrics
    true_v = np.array([p['true_v'] for p in predictions])
    true_a = np.array([p['true_a'] for p in predictions])
    pred_v = np.array([p['pred_v'] for p in predictions])
    pred_a = np.array([p['pred_a'] for p in predictions])
    
    metrics = {
        'rmse_v': float(rmse_v(true_v, pred_v)),
        'rmse_a': float(rmse_a(true_a, pred_a)),
        'rmse_va': float(rmse_va(true_v, true_a, pred_v, pred_a)),
        'pcc_v': float(pcc_v(true_v, pred_v)),
        'pcc_a': float(pcc_a(true_a, pred_a)),
        'unparsable_rate': unparsable_count / len(predictions),
        'unparsable_count': unparsable_count,
        'total_samples': len(predictions)
    }
    
    # Save results
    output_dir = Path("outputs/prompt_baseline_zeroshot")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / "predictions.jsonl", "w") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
    
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Print results
    print("\n" + "="*60)
    print("PROMPT BASELINE (ZERO-SHOT) RESULTS")
    print("="*60)
    print(f"RMSE_VA: {metrics['rmse_va']:.4f}")
    print(f"RMSE_V:  {metrics['rmse_v']:.4f}")
    print(f"RMSE_A:  {metrics['rmse_a']:.4f}")
    print(f"PCC_V:   {metrics['pcc_v']:.4f}")
    print(f"PCC_A:   {metrics['pcc_a']:.4f}")
    print(f"Unparsable Rate: {metrics['unparsable_rate']*100:.2f}% ({unparsable_count}/{len(predictions)})")
    print("="*60)
    
    print(f"\n[INFO] Results saved to {output_dir}")


if __name__ == "__main__":
    main()
