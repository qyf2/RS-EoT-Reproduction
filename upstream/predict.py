"""按官方模板加载一次 RS-EoT-7B，逐图运行问答与目标定位。"""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import time


MODEL = "ShaoRun/RS-EoT-7B"
DEMO = Path(__file__).resolve().parents[1] / "data/demo/images/P2653_0029.png"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL, help="模型目录或模型库标识")
    parser.add_argument("--nf4", action="store_true", help="用 bitsandbytes 加载 4 位 NF4 权重")
    parser.add_argument("--device-map", default="auto", choices=["auto", "cuda:0", "cpu"])
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-pixels", type=int, help="可选上限，默认由模型图像处理器决定")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--tasks", type=Path, help="JSON 任务列表，图像路径相对于该文件")
    source.add_argument("--image", type=Path, help="单题输入图像")
    parser.add_argument("--task", choices=["vqa", "grounding"], default="vqa")
    parser.add_argument("--question", default="What type of area is shown in the image?")
    parser.add_argument("--out", type=Path, default=Path("rerun/custom.json"))
    parser.add_argument("--resume", action="store_true", help="从同一设置、同一题目清单的上次结果继续")
    parser.add_argument("--dry-run", action="store_true", help="仅核对题目和输入文件")
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or (args.max_pixels is not None and args.max_pixels < 28 * 28):
        parser.error("生成长度必须为正，图像像素上限至少为 784。")
    if args.nf4 and args.device_map == "cpu":
        parser.error("本程序的 NF4 推理需要 CUDA。")
    return args


def read_tasks(args):
    if args.tasks:
        rows = json.loads(args.tasks.read_text(encoding="utf-8-sig"))
        source = args.tasks.parent
    else:
        rows = [{"id": "1", "image": str(args.image or DEMO),
                 "task": args.task, "question": args.question}]
        source = Path.cwd()
    if not isinstance(rows, list) or not rows:
        raise ValueError("请提供非空任务数组。")
    seen = set()
    for index, row in enumerate(rows, 1):
        row["id"] = str(row.get("id", index))
        if row["id"] in seen:
            raise ValueError(f"重复的任务编号 {row['id']}")
        seen.add(row["id"])
        if row["task"] not in ("vqa", "grounding") or not row["question"].strip():
            raise ValueError(f"第 {index} 题任务类型或问题无效。")
        if "scale" in row and row["scale"] <= 0:
            raise ValueError("归一化坐标量程须为正。")
        image = source / row["image"]
        if not image.is_file():
            raise FileNotFoundError(image)
        row["path"] = image.resolve()
        row["sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
    return rows


def extract_answer(raw, truncated, prefixed=False):
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[-1].strip()
    if prefixed or truncated or "<think>" in raw:
        return ""
    return raw.strip()


def extract_boxes(answer):
    text = re.sub(r'\\([{}\[\]":,])', r'\1', answer)
    boxes = []
    for match in re.finditer(r"\[[^\[\]]+\]", text):
        try:
            box = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        if len(box) == 4 and all(type(x) in (int, float) for x in box):
            if box[0] < box[2] and box[1] < box[3]:
                boxes.append(box)
    return boxes


def predict(row, model, processor, args):
    import torch
    from PIL import Image
    from qwen_vl_utils import process_vision_info

    with Image.open(row["path"]) as original:
        image = original.convert("RGB")
    visual = {"type": "image", "image": image}
    if args.max_pixels:
        visual["max_pixels"] = args.max_pixels
    messages = [{"role": "user", "content": [visual, {"type": "text", "text": row["question"]}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = processor(text=[text], images=images, videos=videos,
                       padding=True, return_tensors="pt").to(model.device)
    device = model.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with torch.inference_mode():
        # 发布包沿用训练时关闭缓存的配置。逐词解码时显式复用前缀的键值。
        tokens = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                do_sample=False, use_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    count = inputs.input_ids.shape[1]
    completion = tokens[:, count:]
    raw = processor.batch_decode(completion, skip_special_tokens=True,
                                 clean_up_tokenization_spaces=False)[0]
    eos = model.generation_config.eos_token_id
    stop_tokens = eos if isinstance(eos, list) else [eos]
    truncated = completion.shape[1] >= args.max_new_tokens and completion[0, -1].item() not in stop_tokens
    prefixed = text.rstrip().endswith("<think>")
    answer = extract_answer(raw, truncated, prefixed)
    boxes = extract_boxes(answer) if row["task"] == "grounding" else []
    scale = row.get("scale")
    pixels = boxes
    if scale:
        pixels = [[x * image.size[i % 2] / scale for i, x in enumerate(box)] for box in boxes]

    result = {
        "id": row["id"], "task": row["task"], "image": row["path"].name,
        "image_sha256": row["sha256"],
        "image_size": list(image.size), "processed_size": list(images[0].size),
        "question": row["question"], "think_in_prompt": prefixed, "raw_output": raw, "answer": answer,
        "boxes": boxes, "scale": scale, "pixel_boxes": pixels,
        "input_tokens": count, "new_tokens": completion.shape[1], "truncated": truncated,
        "seconds": round(seconds, 3),
    }
    if device.type == "cuda":
        result["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
    return result


def resume_results(args, rows):
    if not args.resume or not args.out.is_file():
        return []
    previous = json.loads(args.out.read_text(encoding="utf-8"))
    for key in ["nf4", "device_map", "max_new_tokens", "max_pixels"]:
        if previous[key] != getattr(args, key):
            raise ValueError(f"续跑参数 {key} 与已有结果不同，请换用新输出文件。")
    if previous["model"] != (MODEL if Path(args.model).is_dir() else args.model):
        raise ValueError("上次使用了其他模型。")
    saved = previous["results"]
    if len(saved) > len(rows):
        raise ValueError("已有结果多于输入题目。")
    for row, result in zip(rows, saved):
        if (row["sha256"] != result["image_sha256"] or row["path"].name != result["image"]
                or any(row.get(key) != result.get(key) for key in ("id", "task", "question", "scale"))):
            raise ValueError(f"续跑输入与已有结果不匹配，检查任务 {row['id']}。")
    return saved


def main():
    args = arguments()
    rows = read_tasks(args)
    saved = resume_results(args, rows)
    print(f"RS-EoT-7B  |  {len(rows)} tasks  |  NF4={args.nf4}", flush=True)
    if len(saved) == len(rows):
        print("清单内所有任务均已完成。")
        return
    if args.dry_run:
        print("已核对任务与输入文件。")
        return

    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    cuda = torch.cuda.is_available() and args.device_map != "cpu"
    if args.nf4 and not cuda:
        raise SystemExit("NF4 运行需要 CUDA 版 PyTorch 和可用的 NVIDIA 设备。")
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    if not cuda:
        dtype = torch.float32
    config = {"torch_dtype": dtype, "device_map": args.device_map}
    if args.nf4:
        config["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        )
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, **config)
    model.eval()
    versions = ["torch", "transformers", "accelerate", "qwen-vl-utils"]
    if args.nf4:
        versions.append("bitsandbytes")
    report = {
        "model": MODEL if Path(args.model).is_dir() else args.model,
        "device": torch.cuda.get_device_name(0) if cuda else "CPU",
        "dtype": str(dtype), "nf4": args.nf4, "device_map": args.device_map,
        "versions": {name: version(name) for name in versions},
        "max_new_tokens": args.max_new_tokens, "max_pixels": args.max_pixels,
        "do_sample": False, "use_cache": True, "load_seconds": round(time.perf_counter() - start, 3),
        "results": saved,
    }
    print(f"Loaded {report['model']} on {report['device']} in {report['load_seconds']} s", flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    for index, row in enumerate(rows[len(saved):], len(saved) + 1):
        result = predict(row, model, processor, args)
        report["results"].append(result)
        temp = args.out.with_suffix(args.out.suffix + ".tmp")
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(args.out)
        print(f"[{index}/{len(rows)}] {result['id']}  {result['image']}  "
              f"{result['new_tokens']} tokens  {result['seconds']} s", flush=True)
        print(f"Q: {row['question']}\nA: {result['answer'] or '(no final answer)'}", flush=True)
        if result["truncated"]:
            print("Output reached the token limit.", flush=True)
    print(f"Saved {args.out.name}")


if __name__ == "__main__":
    main()
