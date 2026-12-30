"""将方法算例、公开消融与模型实测写成可独立打开的本地网页。"""
from base64 import b64encode
from html import escape
from pathlib import Path
from string import Template


def table(headings, rows):
    title = "".join(f"<th>{escape(h)}</th>" for h in headings)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>"
                   for row in rows)
    return (f'<div class="tablebox"><table><thead><tr>{title}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def img(path, alt):
    mime = "image/png" if path.suffix == ".png" else "image/jpeg"
    encoded = b64encode(path.read_bytes()).decode("ascii")
    return f'<img src="data:{mime};base64,{encoded}" alt="{escape(alt)}">'


def sample(path, caption):
    return f'<figure>{img(path, caption)}<figcaption>{escape(caption)}</figcaption></figure>'


def box(coords, name, width=512, height=512):
    if not coords:
        return ""
    x, y, r, b = coords
    style = (f"left:{100*x/width}%;top:{100*y/height}%;"
             f"width:{100*(r-x)/width}%;height:{100*(b-y)/height}%")
    return f'<span class="box {name}" style="{style}"></span>'


def figure(data, row):
    pic = img(data / "demo/images" / row["image"], row["label"])
    cap = f'<figcaption>{escape(row["label"])}</figcaption>'
    if "matched" in row:
        ref = box(row["reference_px"], "truth")
        pred = box(row["prediction_px"], "estimate")
        pic = f'<div class="scene">{pic}{ref}{pred}</div>'
        detail = f'IoU = {row["matched"]:.4f}' if pred else "无有效框，IoU = 0"
    else:
        answer = "无有效回答" if row["truncated"] else escape(row["answer"] or "未答")
        detail = f'模型预测 <b>{answer}</b> 个　　参考数量 <b>{escape(row["reference"])}</b> 个'
    return f'<figure>{pic}{cap}<p>{detail}</p></figure>'


def render(data, out, stats, loc, count):
    method, grpo, papers, measured = (stats[k] for k in ("socratic", "grpo", "literature", "model"))
    g, v = grpo["grounding"], grpo["vqa"]
    results = measured["grounding"]
    answers = {x["id"]: x for x in loc}
    demo = sample(data / method["road"]["image"],
                  f'场区由哪种地物分隔？经过 {method["road"]["rounds"]} 轮对话，'
                  f'模型给出答案“{method["road"]["answer"]}”。')
    demo += sample(data / method["airplane"]["image"],
                   f'这架飞机有多大？示范依次考察停机坪、发动机和机身轮廓，最后回答“{method["airplane"]["answer"]}”。')
    examples = [(name, answer, f"{r:.3f}", f"{adv:+.3f}")
                for name, s in (("定位", g), ("问答", v))
                for answer, r, adv in zip(s["candidates"], s["rewards"], s["advantages"], strict=True)]
    bench = [(r["dataset"], r["metric"], f'{r["base"]:.2f}', f'{r["eot"]:.2f}', f'{r["delta_pp"]:+.2f}')
             for r in papers["benchmarks"]]
    cols = ("Avg@5", "Conv@5", "Pass@5", "IoU@50", "mIoU")
    stages = [[r["stage"], *(f"{r[k]:.2f}" for k in cols)] for r in papers["stages"]]
    groups = [(label, r["n"], f'{r["matched"]:.4f}', f'{r["within_scene"]:.4f}', r["center_hit"], r["gt50"])
              for label, r in [*measured["groups"].items(), ("总体", results)]]
    coords = [(r["id"], r["label"], r["prediction_px"] or "无有效框", f'{r["matched"]:.4f}',
               f'{r["within_scene"]:.4f}', "是" if r["center_hit"] else "否") for r in loc]
    tpl = Template((Path(__file__).parent / "ui/report.html").read_text(encoding="utf-8"))
    html = tpl.substitute(
        rounds=method["max_rounds"], accepted=method["accepted"], samples=demo,
        sft_records=method["sft_records"],
        sft_mode="完整数据" if method["sft_mode"] == "full" else "内置示例", epochs=method["epochs"], group_size=grpo["group_size"],
        ground_example=f'立交桥参考框宽 80，候选框向右平移 20。交并比为 {g["iou"]:.2f}，格式完整，总奖励为 {g["reward"]:.2f}。',
        vqa_example=f'道路与建筑题选择 {", ".join(v["selected"])}，参考选项为 {", ".join(v["correct"])}。'
                    f'逐项准确率为 {v["accuracy"]:.2f}，总奖励为 {v["reward"]:.3f}。',
        groups=table(["阶段", "候选回答", "奖励", "组内优势"], examples), url=escape(papers["url"]),
        benchmarks=table(["数据集", "指标", "基座模型", "RS-EoT-7B", "差值"], bench),
        stages=table(["训练阶段", *cols], stages), scenes=results["scenes"], n=results["n"],
        legend='<div class="legend"><span><i class="truth"></i>真值框</span>'
               '<span><i class="estimate"></i>预测框</span></div>',
        tanks="".join(figure(data, answers[k]) for k in ("G03", "G04", "G05")),
        localize="".join(figure(data, answers[k]) for k in ("G01", "G09")),
        by_category=table(["地物类别", "描述数", "目标 mIoU", "错配 mIoU", "中心命中", "IoU > 0.5"], groups),
        all_boxes=table(["编号", "目标描述", "预测框（像素）", "目标 IoU", "错配均值", "中心命中"], coords),
        counts="".join(figure(data, r) for r in count), hits=measured["counting"]["correct"],
        matched=f'{results["matched"]:.4f}', other=f'{results["within_scene"]:.4f}',
        preferred=results["preferred"], center=results["center_hit"], above=results["gt50"])
    (out / "index.html").write_text(html, encoding="utf-8")


def render_demo(data, out, loc, counts):
    """用两题实际预测生成独立演示页，复用完整报告的样式与标注。"""
    style = (Path(__file__).parent / "ui/report.html").read_text(encoding="utf-8")
    style = style.split("<style>", 1)[1].split("</style>", 1)[0]
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>RS-EoT-7B 现场演示</title><style>{style}</style><main>
    <header><p>RS-EoT-7B　现场演示</p><h1>棒球场计数与储罐定位</h1></header>
    <section class="panel"><div class="legend"><span><i class="truth"></i>真值框</span>
    <span><i class="estimate"></i>预测框</span></div><div class="grid">
    {figure(data, counts[0])}{figure(data, loc[0])}</div></section></main></html>"""
    (out / "index.html").write_text(html, encoding="utf-8")
