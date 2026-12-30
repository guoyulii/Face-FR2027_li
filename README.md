# Face FR2027_li

使用 [DivTrackee](https://github.com/fiora6/divtrackee) 生成保护图，评估人脸识别模型在静态图库、动态回填和模型切换下的累计暴露。仅用于获授权的离线研究。

**已完成 LFW 五人试验。FaceScrub 复现尚未运行。** [实验报告](results/LFW.md) · [数据来源与版本核对](DATA.md) · [从图像到评测的复现步骤](REPRODUCE.md) · [指标定义](afr/README.md)

## LFW 结果

五人共 72 张查询、5 张干净初始参考、9,206 张背景。表内为命中张数，分母均为 72。

| 模型 | 干净首轮 | 干净收敛 | 保护首轮 | 保护收敛 |
|---|---:|---:|---:|---:|
| MagFace100 | 72 | 72 | 2 | 41 |
| MagFace18 | 65 | 71 | 0 | 0 |
| MobileFace | 63 | 71 | 0 | 0 |
| WebFace | 42 | 68 | 0 | 0 |
| VGGFace | 60 | 72 | 0 | 0 |

MagFace100 在保护图上逐轮新增 2、6、17、15、1 张，全部来自一人。因此按图计算为 56.94%，五人等权为 20%。20 个有向跨模型组合均未观察到额外暴露。其他四人没有提供可继承的正确记录，且 VGGFace 与生成阶段的 FaceNet 使用相同权重。本结果无法证明模型切换普遍安全。

## 快速验证

Python 3.12。仅运行回填算法需要 NumPy。以下测试使用合成输入，无需下载人脸或模型权重。

```bash
python -m pip install -r requirements.txt
python afr/test.py
python test_split.py
python smoke.py
python check_pair.py
python verify_replay.py synthetic_only clean protected
```

## 已有特征时

将每个模型的同名 NPZ 分别置于本地 `experiment/clean/` 和 `experiment/protected/`，至少两个模型。字段及顺序见[输入格式](afr/README.md)。

```bash
python paired.py experiment
python verify_replay.py experiment clean protected
```

`paired.py` 校验两组输入的图片 ID、标签、图库一致性、重复特征及每人一张种子，执行 100 次随机对照。输出目录为 `experiment/results`。模型切换使用新模型重新表示已确认图像，额外暴露以两个模型独立收敛集合的并集为对照。

公开内容仅含研究脚本、配置、说明和汇总表。照片、逐图身份映射、特征、潜变量、权重与第三方仓库均需在本地独立管理。研究设计参考 [Fan 等，CCS 2025](https://arxiv.org/abs/2501.06533)。
