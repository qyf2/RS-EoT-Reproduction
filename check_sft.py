"""用 RS-EoT-7B 做一次教师强制前向，独立核对响应词元的掩码交叉熵 与模型损失。"""
import argparse
import json
import math
from pathlib import Path

from PIL import Image

from evaluate import save
from socratic import masked_cross_entropy, training_dir, validate_record

ROOT = Path(__file__).resolve().parent


def verify(model_path, out):
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise SystemExit("前向核验需要 CUDA 版 PyTorch 和可用的显卡。")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    corpus = training_dir(ROOT / "data")
    sample = json.loads((corpus / "messages.json").read_text(encoding="utf8"))[0]
    final = validate_record(sample)
    user, assistant = sample["messages"]
    with Image.open(corpus / sample["images"][0]) as im:
        image = im.convert("RGB")
    msg = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": user["content"].replace("<image>", "")}]}]
    prefix = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    if not prefix.rstrip().endswith("<think>"):
        raise ValueError("请使用 RS-EoT-7B 的推理模板。")
    images, videos = process_vision_info(msg)
    prompt = processor(text=[prefix], images=images, videos=videos, return_tensors="pt")
    ids = processor.tokenizer(assistant["content"], add_special_tokens=False, return_tensors="pt").input_ids
    prefix_len = prompt.input_ids.shape[1]
    # 在回答词元边界拼接，避免分词器将前缀的换行符与首个回答词合并。
    inputs = dict(prompt)
    inputs["input_ids"] = torch.cat((prompt.input_ids, ids), dim=1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    labels = inputs["input_ids"].clone()
    labels[:, :prefix_len] = -100
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, torch_dtype=dtype, device_map="cuda:0", quantization_config=quant)
    model.eval()
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.inference_mode():
        result = model(**inputs, labels=labels.to(model.device), use_cache=False)
        # 第 t 个词的概率取自前一位置的 logits。按块计算以限制显存峰值。
        logits = result.logits[0, prefix_len-1:-1]
        losses = [torch.nn.functional.cross_entropy(chunk.float(), truth, reduction="none")
                  for chunk, truth in zip(logits.split(32), ids[0].to(model.device).split(32), strict=True)]
        nll = torch.cat(losses).tolist()
        manual = masked_cross_entropy([0.0] * prefix_len + [math.exp(-x) for x in nll],
                                      [0] * prefix_len + [1] * len(nll))
        native = result.loss.item()
    if len(nll) != ids.shape[1] or not math.isclose(manual, native, rel_tol=1e-5, abs_tol=1e-6):
        raise ArithmeticError(f"掩码损失不匹配 {manual} / {native}")
    stats = {"model": "ShaoRun/RS-EoT-7B", "operation": "teacher_forced_forward",
             "updates": 0, "image": sample["images"][0], "answer": final,
             "prompt_tokens_masked": prefix_len, "response_tokens": len(nll),
             "masked_ce": manual, "model_loss": native, "abs_error": abs(manual-native)}
    save(out, stats)
    print(f"飞机示范，屏蔽 {prefix_len} 个输入词元，监督 {len(nll)} 个响应词元。"
          f"交叉熵 {manual:.7f}，模型返回 {native:.7f}。两者一致，未更新参数。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/RS-EoT-7B")
    parser.add_argument("--out", type=Path, default=ROOT / "rerun/sft_forward.json")
    args = parser.parse_args()
    verify(args.model, args.out)
