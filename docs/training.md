# 从苏格拉底式提问到两阶段 GRPO

如果只想查看预测、重算指标或在单卡上运行公开的 RS-EoT-7B，请先看 [运行说明](../README.md)。这里介绍从 Qwen2.5-VL-7B-Instruct 开始的训练流程。

| 环节 | 需要准备 | 输出 | 验证范围 |
| --- | --- | --- | --- |
| 追问与筛选 | 已保存的问答和影像 | 通过验证的思维链示范 | 离线重放 10 条交互，保留 5 条 |
| SFT 数据准备 | RS-EoT-4K 或自有示范 | 训练样本、数据注册表、训练配置 | 校验 4,333 条图文记录及样例导出 |
| 全参数 SFT | 基座模型、定制 LLaMA-Factory | 完整 SFT 模型 | 提供多卡训练命令，未在本机训练 |
| 定位 → 问答 | 两套独立标注、EasyR1、上一阶段模型 | 两次训练各自的模型分片和合并权重 | 检查数据转换、奖励函数和启动参数，未执行多卡训练和合并 |

以下命令在 **Linux 的 Bash** 中从本仓库根目录执行。工作文件放在 `work/`。数据导出时会解析当前机器的路径，换机或换挂载点后请重新导出。SFT 和 GRPO 每次导出均需新的 `--out` 目录。

## 1. 获取框架与数据

使用 [GeoX-Lab 的定制框架][geox]，其中包含 `qwen2_vl_thinking` 模板和 EasyR1 的多模态数据接口。建议将离线数据准备、SFT、GRPO 和单卡推理放在独立环境中。例如，SFT 对 NumPy、Accelerate 和 safetensors 的版本限制与单卡推理依赖不同。

~~~bash
mkdir -p work
git clone https://github.com/GeoX-Lab/Asking_like_Socrates.git work/als
git -C work/als checkout --detach 43b46ee89fb5e28537ca486fd9855033abdfdc70

conda create -n eot-data python=3.12 -y
conda activate eot-data
python -m pip install -r requirements-data.txt
~~~

### 重放多轮追问

从已下载的上游仓库提取 10 张演示影像，校验后重放随本项目提供的对话。

~~~bash
python prepare_demo.py --source work/als
python upstream/traces.py --out work/traces
python upstream/sft.py --records work/traces/accepted.json --out work/sft_demo
~~~

[追问与筛选逻辑](../socratic.py) 将每轮提问理由、视觉子问题和观察按顺序连接。交互须成功结束，末轮须由验证者判定为 `ACCEPT`，且最终答案非空。`work/traces/trajectory_audit.json` 保存筛选结果，`accepted.json` 只保存通过筛选的示范。上述过程不调用在线模型。

如果已有 [SocraticAgent][agent] 的输出，可执行 `python upstream/traces.py --input work/new/vqa.jsonl --images work/new/images --out work/imported`。如需自行生成，先运行 `python upstream/generate_traces.py --repo work/als --out work/new --limit 2` 检查输入。在线生成另需安装上游脚本依赖（包括 `datasets`、`tqdm`、`python-dotenv`、`openai`、`volcengine-python-sdk[ark]`），按上游说明在本机配置模型服务。添加 `--run` 会将图像和问题发给所配置的服务，可能产生费用。使用下方的公开数据可跳过在线生成。

### 获取完整 SFT 数据

~~~bash
python prepare_sft.py
~~~

[数据准备脚本](../prepare_sft.py) 从 [RS-EoT-4K 固定版本][data] 获取 Parquet，核对 SHA-256 后导出 `data/training/messages.json` 和 `data/training/images/`。如已有同版本数据，可将上条命令替换为 `python prepare_sft.py --parquet work/train.parquet`。已有输出时用 `--output work/other_data` 指定新目录，并在 SFT 导出时加 `--records work/other_data/messages.json`。

每条记录的 `images` 只含一张图，`messages` 依次为 `user` 与 `assistant`。问题中包含一个 `<image>`。助手内容为推理文本、`</think>` 和最终答案，起始 `<think>` 由 [模板][template] 写入助手前缀。

## 2. 全参数监督微调

[上游示例][geox] 使用 4 张 A100 80 GB。下面以支持 BF16 的多卡 Linux 主机及 [PyTorch CUDA 12.6 发行包][torch] 为例。准备兼容的 NVIDIA 驱动和 CUDA 开发工具，先通过 `nvidia-smi` 和 `nvcc --version` 检查。安装时使用上游的 [依赖约束][sft-deps] 和额外的 DeepSpeed 依赖。

~~~bash
conda create -n eot-sft python=3.12 -y
conda activate eot-sft
python -m pip install setuptools wheel packaging ninja
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e "work/als/LLaMA-Factory[torch,metrics,deepspeed]" --no-build-isolation
python -m pip check
python -c "import torch, deepspeed, llamafactory; print(torch.cuda.device_count(), torch.cuda.is_bf16_supported())"

python upstream/sft.py --out work/sft \
  --deepspeed work/als/LLaMA-Factory/examples/deepspeed/ds_z3_config.json
~~~

[导出脚本](../upstream/sft.py) 解码影像，生成 `samples.json`、`dataset_info.json` 和 `train.json`。默认下载基座 [Qwen2.5-VL-7B-Instruct][base] 的步骤发生在训练时。若已有本地模型，在导出时增加 `--base models/Qwen2.5-VL-7B-Instruct`。

确认 `work/sft/train.json` 的模型与数据目录后，启动训练。

~~~bash
CUDA_VISIBLE_DEVICES=0,1,2,3 FORCE_TORCHRUN=1 NPROC_PER_NODE=4 \
  llamafactory-cli train work/sft/train.json
~~~

[本项目配置](../configs/sft.json) 使用全参数训练、BF16、AdamW 和余弦调度。每卡 4 条，累积 4 次，4 卡的有效批量为 64。显存紧张时可以减小 `per_device_train_batch_size`，等比例增大 `gradient_accumulation_steps`。

| 参数 | 本项目 | [论文附录 7][paper] | [上游 YAML][sft-yaml] |
| --- | ---: | ---: | ---: |
| 轮数 | 5 | 5 | 3 |
| 学习率 | 3e-5 | 3e-5 | 5e-5 |
| 截断长度 | 12,800 | 4,096 | 12,800 |

若按论文附录比较，可在训练命令末尾加 `cutoff_len=4096`。训练结束后，请确认 `work/sft/checkpoint/` 包含配置、权重、分词器及图像处理器，供第一阶段加载。

## 3. 准备两阶段 GRPO 数据

两阶段分别读取 UTF-8 JSONL，每行一个对象。每个阶段都要准备训练集和验证集，建议按原数据集划分并核查图像是否重叠。完整的定位和问答训练集需另行获取，RS-EoT-4K 仅供 SFT 使用。

### 阶段一 · 指代定位

使用 [DIOR-RSVG][dior] 和 [VRSBench][vrs] 的指代描述与边界框。简化输入示例如下。

~~~json
{"image":"work/images/scene.png","problem":"Locate the largest tank on the right.","bbox":[634,365,785,503]}
~~~

`bbox` 为 `[x1,y1,x2,y2]`，范围 0–1000，宽高均须为正。若原始坐标为像素，分别将横坐标乘 `1000/图宽`、纵坐标乘 `1000/图高`。训练提示和答案均使用归一化坐标，使用原图像素评测时需按宽高反向换算。

若原始数据符合上游脚本的结构，可在同一训练机运行 [RSVG2json.py][dior-script] 与 [VRSBench2json.py][vrs-script]。示例约定 `work/raw/dior/` 下有 `images/`、XML 标注目录 `annos/` 和包含 `train.txt`、`val.txt`、`test.txt` 的 `splits/`。`work/raw/vrs/` 下分别放置 `Annotations_train`、`Annotations_val`、`Images_train`、`Images_val`。请核对转换后每个分区的题数与影像路径，尤其是 DIOR-RSVG 的目标索引顺序。

~~~bash
EASY=work/als/EasyR1
python -m pip install tqdm
python "$EASY/scripts/RSVG2json.py" --images work/raw/dior/images \
  --annos work/raw/dior/annos --splits work/raw/dior/splits \
  --sample-ratio 1.0 --out work/dior
python "$EASY/scripts/VRSBench2json.py" --root work/raw/vrs --out work/vrs
mkdir -p work/loc
cat work/dior/train.jsonl work/vrs/train.jsonl > work/loc/train.jsonl
cat work/dior/val.jsonl work/vrs/val.jsonl > work/loc/val.jsonl
~~~

上游定位脚本将图像写为 `images` 单元素数组，将框写入 `answer.bbox`。[训练入口](../upstream/rl.py) 同时支持这种格式和上面的简化格式。若只保留相对图像路径，路径从本仓库根目录解析。若各分区的图片均平放在独立目录，可用 `--train-images` 与 `--val-images` 指定目录，脚本会按文件名查找。不同来源有重名图片时应保留完整路径。

### 阶段二 · 同图多选问答

从 [RSVQA][rsvqa] 和 [FIT-RS][fit] 按图像汇总问答，分别写成 `work/qa/train.jsonl` 和 `work/qa/val.jsonl`。支持两种输入方式。

- **同图原始问答**。每条包含 `image` 和 `pairs`，完整结构见 [12 个问答对示例](../data/grpo/same_image.json)。每张图分为含 11–14 个问答对的组。`question` 为非空文本，`answer` 为 `yes`、`no` 或非负整数。每组随机选出 2 至 K−1 个干扰项，翻转是非答案或将计数增减 1–3。随机种子从 42 开始，按记录顺序递增。示例只用于重构演算，训练时须提供对应原图。
- **已经重构的多选题**。每条包含 `image`、`problem`、`options` 和 `labels`。题面逐行列出 `A. …`、`B. …` 等选项。`options` 给出全部 11–14 个大写字母，`labels` 给出正确字母的子集，至少有一个正确项和两个干扰项。若沿用 [上游 RSVQA 转换脚本][qa-script]，须先将从零开始的索引映射为字母，补全题面的逐行选项，并筛选符合数量要求的记录。

## 4. 安装 EasyR1

[上游环境说明][easy] 建议使用预构建镜像。示例采用 [Dockerfile][docker] 对应的 PyTorch 2.7.1、CUDA 12.6、vLLM 0.10.0 组合，主机需配置支持 GPU 的 Docker。以下命令保留项目挂载路径。若数据在仓库外，请将对应目录以相同路径挂载到容器。

~~~bash
docker run --rm -it --ipc=host --gpus all -v "$PWD:$PWD" -w "$PWD" \
  hiyouga/verl:ngc-th2.7.1-cu12.6-vllm0.10.0 bash
~~~

此后直到两次权重合并完成，均在该容器内从仓库根目录运行。

~~~bash
EASY=work/als/EasyR1
python -m pip install -e "$EASY"
python -m pip check
python -c "import torch, flash_attn, vllm, verl; print(verl.__file__, torch.cuda.device_count(), vllm.__version__)"
~~~

确认 `verl` 来自 `work/als/EasyR1`。若自行配置环境，可参考上游 [依赖文件][rl-deps] 和 [安装说明][easy]。本项目使用 Python 3.10 及以上，EasyR1 文档要求 Transformers ≥ 4.51.0、FlashAttention ≥ 2.4.3、vLLM ≥ 0.8.3，须同时匹配 PyTorch 和 CUDA 版本。

## 5. 先训练定位，再训练问答

[GRPO 配置](../configs/grpo.json) 默认每阶段 2 轮，每批 512 题，每题采样 4 次，温度 1.0，最大响应长度 4,096，学习率 1e-6，KL 系数 0.01，裁剪范围 0.8–1.2。[论文附录 8][paper] 报告单机 8 张 A100、每阶段 240 步。本项目按数据量和轮数计算步数，缩小数据集后步数会改变。使用 8 卡和 4 路张量并行时，训练集至少应有 512 题。调整时须满足卡数是并行度的整数倍、批量是卡数的整数倍。

先检查模型的实际生成前缀。上游 SFT 模板在训练时写入 `<think>`，导出后的处理器可能沿用基座模板。以下函数检查多模态处理器的输出，仅在前缀已含起始标记时把 `--think-in-prompt` 传给奖励函数。该选项只影响评分。

~~~bash
prepare_stage() {
  local stage="$1" model="$2" split="$3" out="$4" prefix
  shift 4
  local -a flags=()
  prefix=$(python - "$model" <<'PY'
import sys
from transformers import AutoProcessor
processor = AutoProcessor.from_pretrained(sys.argv[1], use_fast=True)
content = [{"type": "image"}, {"type": "text", "text": "Locate the bridge."}]
prompt = processor.apply_chat_template(
    [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
)
print(prompt.rstrip().endswith("<think>"))
PY
  ) || return 1
  if [[ "$prefix" == True ]]; then
    flags+=(--think-in-prompt)
  fi
  python upstream/rl.py "$stage" --easy "$EASY" --model "$model" \
    --train "$split/train.jsonl" --val "$split/val.jsonl" --out "$out" \
    --gpus 8 --tp 4 --batch 512 "${flags[@]}" "$@"
}

merge_latest() {
  local actor
  actor=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["last_actor_path"])' \
    "$1/checkpoints/checkpoint_tracker.json") || return 1
  python "$EASY/scripts/model_merger.py" --local_dir "$actor" >&2 || return 1
  printf '%s\n' "$actor/huggingface"
}
~~~

先执行不带 `--run` 的命令。脚本会生成 `train.jsonl`、`val.jsonl`、`prompt.jinja` 和 `launch.json`。请先核对训练条数、归一化坐标和模型路径。`--run` 会另建目录并实际启动 `verl.trainer.main`。每阶段完成后，再执行下一条命令。

~~~bash
prepare_stage grounding work/sft/checkpoint work/loc work/check_loc
prepare_stage grounding work/sft/checkpoint work/loc work/grounding --run
LOC_MODEL=$(merge_latest work/grounding)

prepare_stage vqa "$LOC_MODEL" work/qa work/check_qa
prepare_stage vqa "$LOC_MODEL" work/qa work/vqa --run
FINAL_MODEL=$(merge_latest work/vqa)
printf '%s\n' "$FINAL_MODEL"
~~~

[奖励函数](../upstream/reward.py) 以 0.9 的权重计入任务准确度，另加 0.1 倍格式分。定位使用框的交并比，问答使用逐选项准确率。若分数持续为零，可检查响应中是否能恢复完整的 `<think>…</think>`，以及后面的框或字母是否可解析。

[权重合并脚本][merge] 读取指定步 `global_step_N/actor/` 下的分片，将完整模型写入该目录的 `huggingface/` 子目录。上面的函数使用最后一个保存步。手选其他步时，传给 `--local_dir` 的路径要止于 `actor`。合并仅用于本次训练生成的可信分片。再次切换环境前，记录 `FINAL_MODEL` 的路径。

## 6. 验证训练产物

回到 [单卡推理环境](../README.md)，把上一步输出的目录赋给 `FINAL_MODEL`。用一张已准备的图检查处理器、权重加载和文本生成。

~~~bash
python upstream/predict.py --model "$FINAL_MODEL" --nf4 --device-map cuda:0 \
  --image data/demo/images/03635_0000.png \
  --question "How many baseball fields are depicted in this image?" \
  --out rerun/trained_model.json
~~~

保存每次运行的配置、依赖版本、数据划分和合并步数，便于比较不同阶段。若仅下载 [公开模型][model] 进行推理，请将其结果与自行训练的模型分开记录。

[geox]: https://github.com/GeoX-Lab/Asking_like_Socrates/tree/43b46ee89fb5e28537ca486fd9855033abdfdc70
[agent]: https://github.com/GeoX-Lab/Asking_like_Socrates/blob/43b46ee89fb5e28537ca486fd9855033abdfdc70/SocraticAgent/README.md
[data]: https://huggingface.co/datasets/ShaoRun/RS-EoT-4K/tree/e2b016e75bda2921a3ed546a24d89b6a64af0ef9
[template]: https://github.com/GeoX-Lab/Asking_like_Socrates/blob/43b46ee89fb5e28537ca486fd9855033abdfdc70/LLaMA-Factory/src/llamafactory/data/template.py
[torch]: https://pytorch.org/get-started/previous-versions/#v271
[sft-deps]: https://github.com/GeoX-Lab/Asking_like_Socrates/blob/43b46ee89fb5e28537ca486fd9855033abdfdc70/LLaMA-Factory/requirements.txt
[base]: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct
[paper]: https://arxiv.org/html/2511.22396v2
[sft-yaml]: https://github.com/GeoX-Lab/Asking_like_Socrates/blob/43b46ee89fb5e28537ca486fd9855033abdfdc70/LLaMA-Factory/als_run/config/Qwen2.5_VL_7B-RS_EoT_4K.yaml
[dior]: https://github.com/ZhanYang-nwpu/RSVG-pytorch
[vrs]: https://vrsbench.github.io/
[dior-script]: https://github.com/GeoX-Lab/Asking_like_Socrates/blob/43b46ee89fb5e28537ca486fd9855033abdfdc70/EasyR1/scripts/RSVG2json.py
[vrs-script]: https://github.com/GeoX-Lab/Asking_like_Socrates/blob/43b46ee89fb5e28537ca486fd9855033abdfdc70/EasyR1/scripts/VRSBench2json.py
[rsvqa]: https://rsvqa.sylvainlobry.com/
[fit]: https://huggingface.co/datasets/ll-13/FIT-RS
[qa-script]: https://github.com/GeoX-Lab/Asking_like_Socrates/blob/43b46ee89fb5e28537ca486fd9855033abdfdc70/EasyR1/scripts/RSVQA2json.py
[easy]: https://github.com/GeoX-Lab/Asking_like_Socrates/blob/43b46ee89fb5e28537ca486fd9855033abdfdc70/EasyR1/README.md
[docker]: https://github.com/GeoX-Lab/Asking_like_Socrates/blob/43b46ee89fb5e28537ca486fd9855033abdfdc70/EasyR1/Dockerfile
[rl-deps]: https://github.com/GeoX-Lab/Asking_like_Socrates/blob/43b46ee89fb5e28537ca486fd9855033abdfdc70/EasyR1/requirements.txt
[merge]: https://github.com/GeoX-Lab/Asking_like_Socrates/blob/43b46ee89fb5e28537ca486fd9855033abdfdc70/EasyR1/scripts/model_merger.py
[model]: https://huggingface.co/ShaoRun/RS-EoT-7B/tree/533a0eb7bc1976a16f1cd6f77f77d648db85dab8
