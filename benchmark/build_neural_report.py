"""Build the six-pose comparison without substituting unavailable predictions."""
from html import escape
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "artifacts_archive"
PAGE = ROOT / "dist/benchmark"
ASSETS = PAGE / "neural-inputs"
BLIND = ARCHIVE / "datasets/blind_test_6"
EVAL = ARCHIVE / "evaluations/static_6pose_quads"
CASES = {"front":"正面","side":"侧身","arm":"抬手横胸",
         "contrast":"亮色撞色领袖","turn40":"约 40° 侧身","crossed":"双臂交叉"}


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def picture(file, label, note):
    exists = file.is_file()
    if exists:
        path = f"neural-inputs/{file.name}"
        destination = ASSETS / file.name
        if file.resolve() != destination.resolve():
            shutil.copy2(file, destination)
        media = f'<a href="{path}"><img src="{path}" alt="{escape(label)}"></a>'
    else:
        media = f'<div class="pending">{escape(note)}</div>'
    return f'<figure><figcaption>{escape(label)}</figcaption>{media}</figure>'


def build():
    ASSETS.mkdir(parents=True,exist_ok=True)
    old_times = read(ARCHIVE/"evaluations/mirror-timings.json").get("rows",{})
    new_times = read(ARCHIVE/"evaluations/mirror_stress_timings.json").get("rows",{})
    baseline = {**old_times, **new_times}
    teacher = read(ARCHIVE/"evaluations/fashn-timings.json").get("rows",{})
    student = read(EVAL/"metrics.json")
    latency = read(ARCHIVE/"evaluations/m5_latency_profile.json")
    val = read(ARCHIVE/"training_logs/best_validation.json")
    rows = []
    for pose, name in CASES.items():
        if (PAGE/"results"/f"mirror-{pose}.png").is_file():
            stable_mirror = PAGE/"results"/f"mirror-{pose}.png"
        else:
            stable_mirror = EVAL/f"mirror-{pose}.png"
        base_caption = "旧版 2D 网格"
        if pose in baseline:
            base_caption += f" · {baseline[pose]['ms']:.1f} ms"
        teacher_caption = "FASHN Teacher"
        if pose in teacher:
            teacher_caption += f" · {teacher[pose]['seconds']:.2f} s"
        student_caption = "PF-WarpTryOn-Lite"
        if pose in student:
            student_caption += f" · {student[pose]['model_ms']:.1f} ms"
        images = (
            picture(BLIND/f"{pose}.png","原图","待导入"),
            picture(stable_mirror,base_caption,"待测"),
            picture(EVAL/f"student-{pose}.png",student_caption,"待训练权重"),
            picture(BLIND/f"fashn-{pose}.png",teacher_caption,"待生成教师参考"),
        )
        rows.append(f'<section><h2>{name}</h2><div class="row">{"".join(images)}</div></section>')
    status = "等待 H100 / A100 训练" if not student else "已生成学生结果，查看实测记录"
    payload = {"status":status,"teacher":teacher,"baseline":baseline,"student":student,
               "teacher_validation":val,"release_latency":latency,
               "architecture_only":read(ARCHIVE/"evaluations/m5_architecture_profile.json"),
               "untrained_loopback_only":read(ARCHIVE/"evaluations/loopback_optimized_smoke.json")}
    (PAGE/"neural-metrics.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
    css = (PAGE/"compare.css").read_text()
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>神经试衣 · 六姿态盲测</title>
<style>{css}
header {{ display:block }}
.row {{ grid-template-columns:repeat(4,minmax(0,1fr)) }}
.pending {{ display:grid; place-items:center; min-height:100px; aspect-ratio:2/3; border:1px dashed var(--line);
 color:var(--muted); text-align:center; border-radius:8px; font-size:13px; padding:5px }}
@media(max-width:600px) {{ .row {{ grid-template-columns:repeat(2,minmax(0,1fr)) }} }}
</style></head>
<body><main><header><nav><a href="../">实时试衣镜</a><a href="./">初版 FASHN 对照</a><a href="neural-metrics.json">实测指标 JSON</a></nav>
<h1>神经试衣盲测</h1><p>{escape(status)}。六张原图预先留出，按同一姿态逐行查看。</p></header>
{"".join(rows)}
<footer><p>Chrome 数字包含对单张静态图重新识别姿态、分割和合成。FASHN 旧结果是 L4 上 30 步单图推理。未训练架构测速单列在指标 JSON。</p></footer></main></body></html>"""
    (PAGE/"neural.html").write_text(html)


if __name__=="__main__":
    build()
