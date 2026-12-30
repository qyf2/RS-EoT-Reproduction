"""EasyR1 两阶段训练数据准备。仅显式传入 --run 时启动训练。"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grpo import CONFIG, reconstruct
from upstream.reward import valid_box


PROMPT = {
    "grounding": (
        "{{ content | trim }}\n"
        "Use <think>...</think> for visual reasoning. After the closing tag, "
        "return one box [x1,y1,x2,y2] in the normalized range 0 to 1000."
    ),
    "vqa": (
        "{{ content | trim }}\n"
        "Use <think>...</think> for visual reasoning. After the closing tag, "
        "give the letters of all correct options separated by commas."
    ),
}


def convert(row, stage, images, seed=0):
    """支持既有的多选题与同图原始问答数组，输出 EasyR1 的多模态样本。"""
    if "image" in row:
        filename = row["image"]
    else:
        (filename,) = row["images"]
    if stage == "vqa" and "pairs" in row:
        row = reconstruct(filename, row["pairs"], seed=seed)
    problem = row["problem"].strip()
    if not problem or problem.count("<image>") > 1:
        raise ValueError("每道题须有有效题面且仅对应一张影像。")
    if "<image>" not in problem:
        problem = "<image>\n" + problem
    path = Path(filename.replace("\\", "/"))
    if images:
        # --train-images / --val-images 指向平铺的图像目录，覆盖原始绝对路径。
        path = images / path.name
    if not path.is_file():
        raise FileNotFoundError(path)
    target = row.get("answer", row)
    if stage == "grounding":
        box = target["bbox"]
        if not valid_box(box) or min(box) < 0 or max(box) > 1000:
            raise ValueError("标注框应为 0 至 1000 内的有效 xyxy 四元组。")
        answer = {"bbox": box}
    elif stage == "vqa":
        options, labels = list(target["options"]), list(target["labels"])
        if (not 10 < len(options) < 15 or len(set(options)) != len(options)
                or any(not re.fullmatch("[A-Z]", key) for key in options)
                or len(set(labels)) != len(labels) or not set(labels) <= set(options)
                or not 1 < len(options) - len(labels) < len(options)):
            raise ValueError("每题需 11 至 14 个选项、至少两个干扰项及一个正确项。")
        if any(not re.search(rf"(?m)^\s*{key}\s*[.:、)]\s*\S", problem) for key in options):
            raise ValueError("问答题面应列出全部选项及对应问答。")
        answer = {"options": options, "labels": labels}
    else:
        raise ValueError(f"未知阶段 {stage}")
    return {"images": [str(path.resolve())], "problem": problem, "answer": answer}


def prepare(path, output, stage, images):
    count = 0
    with path.open(encoding="utf-8-sig") as source, output.open("x", encoding="utf-8") as target:
        for index, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = convert(json.loads(line), stage, images, CONFIG["reconstruction_seed"] + count)
            except (ValueError, KeyError, IndexError, OSError, TypeError) as err:
                raise ValueError(f"{path} 第 {index} 行，{err}") from err
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    if count == 0:
        raise ValueError(f"{path} 没有样本。")
    return count


def build_command(args, out):
    reward = Path(__file__).with_name("reward.py").resolve()
    delta = CONFIG["clip_delta"]
    return [
        sys.executable, "-m", "verl.trainer.main", "config=examples/config.yaml",
        f"data.train_files={out / 'train.jsonl'}", f"data.val_files={out / 'val.jsonl'}",
        "data.prompt_key=problem", "data.answer_key=answer", "data.image_key=images",
        f"data.format_prompt={out / 'prompt.jinja'}", f"data.rollout_batch_size={args.batch}",
        f"data.val_batch_size={args.batch}", f"data.max_response_length={CONFIG['max_response_length']}",
        "algorithm.adv_estimator=grpo", "algorithm.disable_kl=false", "algorithm.use_kl_loss=true",
        "algorithm.kl_penalty=low_var_kl", f"algorithm.kl_coef={CONFIG['kl_coef']}",
        f"worker.actor.model.model_path={args.model.resolve()}",
        f"worker.actor.global_batch_size={args.batch}",
        f"worker.actor.clip_ratio_low={delta}", f"worker.actor.clip_ratio_high={delta}",
        f"worker.actor.optim.lr={CONFIG['learning_rate']:.1e}",
        f"worker.rollout.n={CONFIG['rollouts']}", f"worker.rollout.temperature={CONFIG['temperature']}",
        f"worker.rollout.tensor_parallel_size={args.tp}",
        f"worker.reward.reward_function={reward}:compute_score", "worker.reward.reward_type=batch",
        f"worker.reward.reward_function_kwargs.think_in_prompt={str(args.think_in_prompt).lower()}",
        f"trainer.n_gpus_per_node={args.gpus}", f"trainer.total_epochs={CONFIG['epochs']}",
        f"trainer.save_checkpoint_path={out / 'checkpoints'}",
        f"trainer.experiment_name=rs_eot_{args.stage}", "trainer.save_freq=20",
        "trainer.save_limit=3", "trainer.logger=[console]",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=list(PROMPT))
    parser.add_argument("--easy", type=Path, required=True, help="EasyR1 根目录")
    parser.add_argument("--model", type=Path, required=True, help="前一阶段的完整 Hugging Face 模型")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--train-images", type=Path)
    parser.add_argument("--val-images", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--batch", type=int, default=CONFIG["batch"])
    parser.add_argument("--think-in-prompt", action="store_true",
                        help="当模型聊天模板的生成前缀已含 <think> 时启用。")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if min(args.gpus, args.tp, args.batch) < 1 or args.gpus % args.tp or args.batch % args.gpus:
        parser.error("卡数应为张量并行度的正整数倍，批量大小应为卡数的正整数倍。")
    if args.train.resolve() == args.val.resolve():
        parser.error("训练与验证需提供独立文件。")
    if not (args.model / "config.json").is_file():
        parser.error("模型目录中缺少 config.json。")
    if not (args.easy / "examples/config.yaml").is_file():
        parser.error("请检查 EasyR1 目录。")
    out = args.out.resolve()
    out.mkdir(parents=True)
    train = prepare(args.train, out / "train.jsonl", args.stage, args.train_images)
    val = prepare(args.val, out / "val.jsonl", args.stage, args.val_images)
    if train < args.batch:
        parser.error(f"训练样本数 {train} 小于批量大小 {args.batch}。")
    (out / "prompt.jinja").write_text(PROMPT[args.stage], encoding="utf-8")
    command = build_command(args, out)
    launch = {"cwd": str(args.easy.resolve()), "command": command}
    (out / "launch.json").write_text(json.dumps(launch, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.stage} 训练 {train} 题，验证 {val} 题，配置见 {out / 'launch.json'}", flush=True)
    if args.run:
        subprocess.run(command, cwd=args.easy, check=True)


if __name__ == "__main__":
    main()
