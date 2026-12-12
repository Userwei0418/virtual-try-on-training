# 试衣数据与训练环境 · 500 对冻结版

该独立分支不继承开发分支文件树。500 对来自 244 张人像和 198 件服饰。48 条 FASHN 轨迹，452 对端点 RGB。签核包含委托视觉复核，并非全部由人类复核。没有新训练产物。

## 只恢复训练

在可访问私有仓库的新机器上安装 Git LFS 和 Python 3.9+。预留足够磁盘，建议 50 GB 以上。大文件需要 Git LFS，GitHub 的网页 ZIP 不足以恢复。

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch codex/v72-studio-500 https://github.com/Userwei0418/virtual-try-on-training.git v72-archive
cd v72-archive
git lfs pull --include='parts/studio-*'
python3 restore.py studio --output ../v72-restore
cd ../v72-restore/studio
tar -xf v72-studio-500-offline.tar
cd v72-studio-500
shasum -a 256 -c SHA256SUMS
```

在匹配的 Apple M5 Max、至少 36 GiB 统一内存的 Mac 上，执行 `bash v72-kit/studio.sh --check-only` 检查系统与离线依赖。确认后才执行 `bash v72-kit/studio.sh --train`。以 v72-kit 入口为准，旧版 146 对安装脚本仅供溯源。其他硬件能解包，启动器有机型检查。开发评测使用 dev-18，封存服饰不含在内。基础 FASHN、DWpose、AlexNet、Step-1250、Update-400 和运行依赖均在离线包中。training/ 提供便于查阅的源码，完整运行以包内代码和覆盖层为准。

## 恢复过程档案

回到 v72-archive 根目录。下列操作独立于开训，包含未通过的候选，严禁直接把过程图当训练数据。

```bash
git lfs pull --include='parts/records-*'
python3 restore.py records --output ../v72-restore
```

查看 ../v72-restore/records/artifacts_archive/v71/v71_ext2/growth500/index.html。通过 receipts/paths-500.json 按样本查找原始图、服饰、生成与签核结果。历史 JSON 中的绝对路径只作来源记录。不同原始路径的相同内容只存一份，恢复后重建。收录生成及审核所需素材、决策、修复记录、抽检图、训练数据与筛选脚本。排除凭据、本机授权与调度环境、浏览器会话、私有视频、封存影像及重复的中间打包文件。重现既有结果无需调用生图 API。

## 校验

`python3 restore.py all` 只校验已下载的两组内容，不写出数据。指定 --output 时请用尚未生成过该组的目录。studio.json 与 records.json 按顺序列出分片名、SHA-256 和字节数。file-index.json 记录过程文件与内容寻址偏移。receipts/ 下为数据清单、加载回执与归档核验记录。请保持私有，遵守原数据与模型的授权范围。
