"""Archive authorized V7.0-B assets and gate promotion on a visual review."""

import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import subprocess

from training.archive import read_lines, sha256, write_json
from training.archive_m5_tops_v60 import package_pairs
from training.complete_m5_v70b import ARCHIVE, FAST_SHA, LABELS, LOGS, PUBLISH_PATHS, load
from training.run_m5_v70b import restore


NOTE = (Path("/Users/zhouwei5/Obsidian/obsidian-notes/4-Projects/实时虚拟试穿")
        / "从一件山峰 T 恤到任意上衣：M5 实时试穿训练复盘.md")
POINTER = Path("engine/default_fast_adapter.json")


def read_if(path, default):
    return load(path) if path.is_file() else default


def section(path, body):
    opening = "<!-- v70b-overnight:start -->"
    closing = "<!-- v70b-overnight:end -->"
    text = path.read_text()
    new = opening + "\n" + body.rstrip() + "\n" + closing
    if opening in text:
        before, _, rest = text.partition(opening)
        _, _, after = rest.partition(closing)
        text = before + new + after
    else:
        text = text.rstrip() + "\n\n" + new + "\n"
    path.write_text(text)


def package_labels():
    candidates = read_lines(LABELS/"candidates.jsonl")
    if sha256(LABELS/"candidates.jsonl") != load(LABELS/"candidate-summary.json")["candidates_sha256"]:
        raise ValueError("The training-only input manifest changed")
    files, rows = [], []
    packed = ARCHIVE/"teacher-pairs"
    packed.mkdir(exist_ok=True)
    for start in range(0,len(candidates),12):
        subset = candidates[start:start+12]
        part, records = package_pairs(LABELS, subset, packed/f"teacher-{start+1:03d}-{start+len(subset):03d}.tar.zst",
                                      name_pattern=r"v70b-\d{3}")
        if part:
            files.append({"path":str(part.relative_to(ARCHIVE)),"sha256":sha256(part),"size_bytes":part.stat().st_size})
            rows.extend(records)
    write_json(packed/"MANIFEST.json", {"shards":files,"teacher_receipts":rows})


def docs(quality, approval, result, comparison, disposition):
    candidates = load(LABELS/"candidate-summary.json")
    desk = quality["desk"]
    lines = [
        "## V7.0-B 夜间扩量与快速画布专精",
        "",
        f"桌面领口复验保留 {desk['retained_pale_neck_pixels']:,} 个源图亮色像素，"
        f"原始生成图对应区域为 {desk['raw_pale_neck_pixels']:,} 个，脸部 alpha 为 {desk['face_alpha']:g}。",
        "",
        f"从 {candidates['training_catalog_size']} 个训练服饰中编排了 {candidates['count']} 对独立来源候选。"
        f"Teacher 完成 {approval.get('new_attempted',0)} 对，新增合格 {approval.get('new_accepted',0)} 对，"
        f"连同 {approval.get('reclaimed',36)} 对旧轨迹共 {approval.get('accepted',36)} 对。"
        f"本轮实际完成 {result.get('continuation_updates',0)} 个续训更新。",
        "",
    ]
    if comparison.get("checkpoints"):
        lines += ["| 检查点 | dev-18 中位 LPIPS | 衣料 ΔE00 | 脸部覆盖例数 |",
                  "| --- | ---: | ---: | ---: |"]
        for name, metrics in [("Update-400", comparison["baseline"])] + [
            (f'Update-{entry["update"]}',entry["metrics"]) for entry in comparison["checkpoints"]]:
            delta = metrics["garment_delta_e"]
            lines.append(f'| {name} | {metrics["lpips"]:.5f} | {delta:.3f} | {metrics["face_alpha_nonzero"]} |'
                         if delta is not None else
                         f'| {name} | {metrics["lpips"]:.5f} | — | {metrics["face_alpha_nonzero"]} |')
        lines.append("")
    operative = disposition["serving"]
    lines.extend([f"本机试衣镜当前使用 {operative}。24 件封存服饰访问量为 0，夜间全程使用本机 M5 和 CPU。",
                  "", "[发布回执](artifacts_archive/v70/m5-v70b-overnight/release.json)"])
    body = "\n".join(lines)
    section(Path("README.md"), body)
    section(Path("ALGORITHM_SPEC_V7_0_EXPERIENCE.md"), body + "\n\n"
            "Teacher 使用原生 864×576 的 20 步无灰遮罩条件和复制场景补边。"
            "学生沿用冻结轨迹速度监督、MLX 可微 LPIPS 与衣料边缘损失，"
            "全部续训更新使用 576×384、RoPE 1.5、BF16 和 0.995 EMA。")
    note_body = body.replace("[发布回执](artifacts_archive/v70/m5-v70b-overnight/release.json)",
                             f"本机回执位于 `{(ARCHIVE/'release.json').resolve()}`。")
    section(NOTE, note_body)


def manifest():
    items = {}
    for path in sorted(ARCHIVE.rglob("*")):
        if (not path.is_file() or path.is_symlink() or path.name in {"pipeline-status.json","MANIFEST.json","hd-source-layers.npz"}
                or LABELS in path.parents and any(parent.name.startswith("v70b-") for parent in path.parents)):
            continue
        if ".pending" in path.name:
            continue
        items[str(path.relative_to(ARCHIVE))] = sha256(path)
    write_json(ARCHIVE/"MANIFEST.json",{"files":items})


def checked_git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()


def save_and_push(message):
    branch = checked_git("branch", "--show-current")
    if not branch or branch == "main":
        raise RuntimeError("The release requires the existing run branch and main")
    paths = [*PUBLISH_PATHS,"training/publish_m5_v70b.py"]
    if POINTER.is_file():
        paths.append(str(POINTER))
    subprocess.run(["git","add","--",*paths],check=True)
    subprocess.run(["git", "diff", "--cached", "--check", "--", *paths], check=True)
    staged = checked_git("diff", "--cached", "--name-only", "--", *paths)
    if staged:
        subprocess.run(["git", "commit", "--only", "-m", message, "--", *paths], check=True)
    commit=checked_git("rev-parse","HEAD")
    lfs_files=checked_git("lfs","ls-files","--name-only",commit).splitlines()
    checked=0
    for name in lfs_files:
        if not name.startswith(str(ARCHIVE)+"/"):
            continue
        pointer=subprocess.check_output(["git","show",f"{commit}:{name}"])
        subprocess.run(["git","lfs","pointer","--check","--strict","--stdin"],input=pointer,check=True)
        checked+=1
    refs = [f"refs/heads/{branch}", "refs/heads/main"]
    subprocess.run(["git","push","--atomic","origin",*(f"HEAD:{ref}" for ref in refs)],check=True)
    sent=checked_git("ls-remote","--heads","origin",*refs)
    actual={ref:sha for sha,ref in (line.split() for line in sent.splitlines())}
    if any(actual.get(ref) != commit for ref in refs):
        raise RuntimeError("The remote branches do not point to the same verified commit")
    result={"commit":commit,"verified_refs":actual,"lfs_pointers_checked":checked}
    write_json(LOGS/"git-release.json",result)
    print(result,flush=True)


def update_release(disposition):
    quality=load(ARCHIVE/"evaluations/alpha-gate/model-quality.json")
    approval=read_if(ARCHIVE/"acceptance.json", {})
    result=read_if(ARCHIVE/"training-result.json", {})
    comparison=read_if(ARCHIVE/"dev-comparison.json", {})
    receipt={"updated_at":datetime.now().astimezone().isoformat(),"labels":approval,"training":result,"quality":quality,
             "dev18":comparison,"disposition":disposition,"service":load(ARCHIVE/"service-restored.json"),
             "heldout_garment_reads":0,"cloud_gpu_requests":0}
    write_json(ARCHIVE/"release.json",receipt)
    docs(quality,approval,result,comparison,disposition)
    manifest()


def publish():
    package_labels()
    health=load(ARCHIVE/"service-restored.json")["health"]
    if health["lora_sha256"] != FAST_SHA:
        raise ValueError("Update-400 recovery was not verified")
    update_release({"serving":"Update-400","reason":"Retained until a complete visual review passes"})
    save_and_push("Archive V7.0-B M5 overnight training and restore local service")


def promote(update):
    review=load(ARCHIVE/"visual-release-review.json")
    comparison=load(ARCHIVE/"dev-comparison.json")
    candidate=next((row for row in comparison["checkpoints"] if row["update"]==update),None)
    if not candidate or not candidate["passes_numeric_gate"] or review["update"] != update:
        raise ValueError("Checkpoint has not passed both release gates")
    cases=review["dev18"]
    if set(cases) != {f"dev-{i:02d}" for i in range(1,19)} or set(cases.values())-{"win","tie"}:
        raise ValueError("Visual review contains an unreviewed or regressed dev garment")
    if sum(value=="win" for value in cases.values())<10 or not review.get("hd_and_desktop_pass"):
        raise ValueError("Visual review has not verified broad improvement")
    adapter=ARCHIVE/"checkpoints"/f"update-{update:04d}"/"ema.safetensors"
    digest=sha256(adapter)
    if digest != candidate["adapter_sha256"] or review["adapter_sha256"] != digest:
        raise ValueError("The visual review does not match these weights")
    write_json(POINTER,{"adapter":str(adapter),"sha256":digest})
    try:
        restore()
        if load(ARCHIVE/"service-restored.json")["health"]["lora_sha256"] != digest:
            raise RuntimeError("The promoted adapter was not loaded")
    except BaseException:
        POINTER.unlink(missing_ok=True)
        restore()
        raise
    update_release({"serving":f"Update-{update}", "reason":"Passed dev-18 metrics, image review and HD replay",
                    "adapter_sha256":digest})
    save_and_push(f"Promote the reviewed V7.0-B Update-{update} fast adapter")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--promote",type=int,required=True)
    with (LOGS / "exclusive-m5.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        promote(cli.parse_args().promote)
