# 复现路径

以下为 Linux、Python 3.12、PyTorch 2.7.1 和 CUDA 环境下的实验记录。上游未包含全部模型依赖。本仓库只发布本地适配脚本，训练数据和模型需另行取得。完整生成需要 GPU、匹配的 CUDA 编译器和足量存储空间。

## 准备依赖

```bash
python -m pip install -r requirements-generation.txt
git clone https://github.com/fiora6/divtrackee.git upstream
git -C upstream checkout f88880ddb24cdd0810744d671161e609e1682b1a
git clone https://github.com/omertov/encoder4editing.git e4e
git -C e4e checkout 99ea50578695d2e8a1cf7259d8ee89b23eea942b
git clone https://github.com/IrvingMeng/MagFace.git MagFace
git -C MagFace checkout 99bae614ac2643b9694bf18e0c5645272ff6acfa
python patch_runtime.py
```

在空工作区只执行一次适配。脚本新建 runtime，分开运行上游两个阶段，按序保存生成器 state_dict 和噪声，处理 CUDA 设备、检测框越界、图像保存参数与文本缓存。原上游保持不变。每张图的模型状态与噪声约占 138 MiB。使用 facenet-pytorch 2.5.2 配合 NumPy 1.26 时，批量 MTCNN 可能因每张图检测框数量不同报错。可在隔离环境中将 detect_face.py 最终返回的 batch_boxes、batch_points 和 mtcnn.py 的 detect 最终返回的 boxes、probs、points 由 np.array 改为 list，保留不等长批次。

| 本地相对位置 | 内容与来源 |
|---|---|
| runtime/models | [上游 README](https://github.com/fiora6/divtrackee) 所引 assets/models 中的模型源码和权重，保留适配脚本建立的 stylegan2 链接 |
| runtime/pretrained_models/stylegan2-ffhq-config-f.pt | [StyleGAN2 权重](https://huggingface.co/akhaliq/jojogan-stylegan2-ffhq-config-f) |
| downloads/e4e_ffhq_encode.pt | [e4e 权重](https://huggingface.co/akhaliq/JoJoGAN_e4e_ffhq_encode) |
| downloads/magface_r100.pth 和 magface_r18.pth | [MagFace 权重](https://huggingface.co/Vathys00/magface) |
| downloads/20180402-114759-vggface2.pt 和 20180408-102900-casia-webface.pt | [Inception-ResNet-v1 权重](https://huggingface.co/BiscuitsLayer/FacenetPytorch) |
| extended/mobile.py | [MobileFaceNet 的 model.py](https://github.com/TreB1eN/InsightFace_Pytorch/blob/master/model.py)，在本地准备 |

另需 CLIP ViT-B/32、LPIPS 与 VGG16 缓存。仅使用可信文件。建议在本地记录各模型 SHA-256。

## 划分与生成

输入目录采用 ImageFolder 格式。下面复现 LFW 五人设置。使用 FaceScrub 时改为授权输入路径，按目标协议选择最低张数。均衡试验可在独立工作区用 `--targets 10 --queries 20`。这会创建新划分，不能当作沿用旧背景的结果。

```bash
python split.py dataset/lfw_funneled lfw_run --minimum 5 --seed 25
python align.py clean
PYTHONPATH="$PWD/e4e" python invert.py aligned
```

将授权 LFW 引导池放在 dataset/lfw，排除本次目标身份。测试中使用五点对齐，生成输入 1024 像素，识别输入 112 像素。手工核对对齐失败记录。确认输入清单与潜变量顺序一致后执行如下步骤。

```bash
(cd runtime && python tune.py && python protect.py)
python align.py protected
```

默认每图微调 450 步，保护优化 60 步，固定种子 25。按顺序连续微调，保留保护阶段队列。仅在全新目录运行，已有同名裁剪会被跳过。保护图命名依赖最后一步的编号 00059。原论文中的具体身份清单与训练环境无法完全确认。

## 五模型复核

```bash
for condition in clean protected; do
  for depth in 100 18; do
    python real_export.py aligned "$condition" "$depth"
  done
done
for model in MobileFace WebFace VGGFace; do
  python hetero.py aligned aligned "$model"
done
python paired.py aligned
python verify_replay.py aligned clean protected
```

原试验的五模型特征重新通过本仓库的 paired.py 运行后，两种条件下的汇总与逐图回填记录逐字节一致。没有在全新主机上再次运行整批生成。已生成保护图时只运行特征与评测阶段即可。
