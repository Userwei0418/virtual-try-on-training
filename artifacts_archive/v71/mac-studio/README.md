# V7.1 Mac Studio 双尺度训练包

此包用于签核后的 3 步 LoRA 训练。尺寸按高 × 宽记录，原生画布为 864×576，服务画布为 576×384。训练样本、监督类型、原始素材授权与归因见 [training-manifest.jsonl](training-manifest.jsonl)。每个分片的 SHA-256 和训练样本计数见 [MANIFEST.json](MANIFEST.json)。

| 监督类型 | 分片 | 训练数据 |
| --- | --- | --- |
| FASHN 轨迹 | `fashn-*.tar.zst` | `trajectory.npz` 含四个时间点的原生状态及画布条件。`fast-condition.npz` 提供同对样本的服务画布条件。低分辨率轨迹沿用 `training.train_m5_v60.projected_states` 的方差归一化投影。 |
| U1 Pro 终点监督 | `u1pro-seeds-*.tar.zst`、`u1pro-batch-*.tar.zst` | 两个画布预编码各有 scene、pose、garment、garment_pose、padding_ltrb、target_rgb 和 masks。U1 Pro 行使用三步输出与 target_rgb 的终点损失。 |

终点监督的 `target_rgb` 是 uint8 HWC。四张掩码依次为新衣区域、印花细节、替换旧袖后露出的皮肤、有效可编辑 ROI。虚拟延拓、填充与身份保护像素的损失权重为零。原图、平铺上衣、对齐输出、原始生成图及双模型回执都保留在分片内。人像使用训练素材记录里的 CC 授权和归因，目标服饰的来源和授权随行提供。

在 Mac Studio 的仓库根目录完成 Git LFS 拉取后，可以校验并解包。

```sh
git lfs pull -I 'artifacts_archive/v71/**,artifacts_archive/v60/checkpoints/*'
python -m training.archive_sense_v71 verify
v71_dataset_dir="$PWD/.cache/v71/mac-studio"
mkdir -p "$v71_dataset_dir"
for shard in artifacts_archive/v71/mac-studio/shards/*.tar.zst; do
  zstd -dc "$shard" | tar -xf - -C "$v71_dataset_dir"
done
```

`training.archive_sense_v71.load_sample(root, row, shape)` 可读取解包样本。先按 manifest 的 `supervision` 标签选择损失，再按画布选择条件与 RoPE。原生画布为 1.0，服务画布为 1.5。基座哈希、当前快速画布热启动权重路径和数据状态记录在 manifest。交接材料无需 TokenPlan 密钥，视觉签核后才启动训练。
