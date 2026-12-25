# SoulX-Singer-SVC 微调指南

把多位歌手的独立干声放进不同目录，使用 `--multi-singer` 训练一个共享 LoRA。推理时用 Prompt 参考音频指定音色，用 Target 音频提供歌词、旋律和节奏。训练和推理都无需歌词标注或 MIDI。

## 1. 准备环境和模型

在项目根目录执行以下命令。已有可运行的 SVC 推理环境时，直接使用该环境。首次安装请参考 [README 环境配置](README.md#2-set-up-environment)，确认 PyTorch 和 torchaudio 版本匹配。

```powershell
python -c "import torch, torchaudio; print(torch.__version__, torchaudio.__version__, torch.cuda.is_available())"
python -m cli.finetune_svc --help
```

第一条命令最后输出 `True` 表示训练默认使用 CUDA。输出 `False` 时训练默认使用 CPU，命令行推理需显式加 `--device cpu`。

| 资源 | 用途 |
|---|---|
| `pretrained_models/SoulX-Singer/model-svc.pt` | 训练和推理使用的 SVC 底模 |
| `pretrained_models/SoulX-Singer-Preprocess/rmvpe/rmvpe.pt` | 为缺少 F0 的音频提取基频 |
| `openai/whisper-base` | 提取内容特征，首次加载需要联网或已有 Hugging Face 缓存 |

缺少权重时可执行以下命令。SVC 只需 RMVPE 预处理权重，输入请使用干声。

```powershell
hf download Soul-AILab/SoulX-Singer model-svc.pt --local-dir pretrained_models/SoulX-Singer
hf download Soul-AILab/SoulX-Singer-Preprocess rmvpe/rmvpe.pt --local-dir pretrained_models/SoulX-Singer-Preprocess
```

## 2. 按歌手整理干声

```text
data/
├── vocals/                   # 训练目录
│   ├── singer_A/
│   │   ├── song_01.wav
│   │   └── song_01_f0.npy    # 可选
│   └── singer_B/
│       ├── session_1/
│       │   └── song_02.wav
│       └── song_03.wav
└── listen/                   # 留出试听素材
    ├── prompt.wav
    └── target.wav
```

- 每个一级子目录代表一位歌手，内部可按歌曲或录音日期继续分目录。多歌手模式会拒绝直接放在 `vocals/` 根目录的 WAV。
- 预处理递归读取 WAV，自动转为 24 kHz 单声道。请提前分离伴奏、和声及其他歌手的人声。切片只检测停顿，无法识别歌曲里谁在唱。
- 每位歌手切片后至少需要两个可用片段。一首长干声也可以满足条件。建议每位歌手留出一首歌放到训练目录之外，用于试听。
- **多歌手训练必须加 `--multi-singer`**。省略时，所有子目录的片段会合并为同一位歌手的数据，可能把不同歌手配成一对。

### 切片与特征

| WAV 时长 | 处理方式 |
|---|---|
| 小于 2 秒 | 预处理直接跳过，连同名 F0 文件也不会读取 |
| 2～16 秒，含边界 | 整段使用 |
| 超过 16 秒 | 按 20 ms 帧检测低于 −42 dBFS、持续至少 400 ms 的停顿，在满足时长要求时切开。连续长句优先在 12～16 秒范围内寻找低能量帧，并给尾段留出至少 2 秒 |

若存在同目录的 `song_01_f0.npy`，预处理程序会按原始 WAV 的时间轴同步切片。文件应为一维 NumPy 数组，每秒 50 帧，数值单位为 Hz，清音用 0 表示。缺少文件时自动运行 RMVPE。剪辑过 WAV 后应同步更新 F0，或移走旧文件让预处理程序重新提取。

### 单独执行预处理

```powershell
python -m cli.finetune_svc --data data/vocals --multi-singer --prepare-only
```

检查每位歌手的 `prepared ... vocal clips` 计数。出现 `Saved features` 后，归一化 Mel、Whisper + F0 条件特征和歌手分组已写入 `data/vocals/.svc_features.pt`，程序随即退出。预处理期间需要足够的系统内存容纳全部特征。

训练通过内存映射读取缓存，缺少缓存时会报错。修改 WAV、F0、歌手目录或底模后，请用相同的 `--data`、`--multi-singer` 和 `--model_path` 重新预处理。原始音频变动不会自动触发更新。预处理失败时旧缓存仍在，请确认本次成功后再训练。

## 3. 训练共享 LoRA

首次试跑可为每位歌手各选两个短片段，按上述目录结构放入 `data/smoke/`，执行一次参数更新并保存到独立文件。

```powershell
python -m cli.finetune_svc --data data/smoke --multi-singer --prepare-only
python -m cli.finetune_svc --data data/smoke --multi-singer --steps 1 --accumulate 1 --output checkpoints/smoke.pt
```

正式训练示例使用默认的 500 次更新，每 1000 步及训练结束时保存，文件名带步数，例如 `checkpoints/lora_step500.pt`。

```powershell
python -m cli.finetune_svc --data data/vocals --multi-singer --rank 16 --alpha 32 --lr 1e-4 --steps 500 --accumulate 4
```

训练启动后检查加载的片段总数及 `Trainable parameters`。每次采样先等概率选歌手，再从该歌手抽两个不同片段作为参考和目标。片段可以来自同一首歌。默认每次更新累计 4 对，500 步共采样 2000 对，允许重复抽样。歌手数据量差异较大时，留意小数据集歌手的泛化表现。

只训练一位歌手时，把 `--data` 指向该歌手目录。

```powershell
python -m cli.finetune_svc --data data/vocals/singer_A --prepare-only
python -m cli.finetune_svc --data data/vocals/singer_A --output checkpoints/singer_A.pt
```

### 断点续训

再次运行训练命令时，若 `--output` 已有带步数的权重，程序会自动从最新一步继续。数据、`--multi-singer` 和底模应与原训练一致。`--steps` 是包含已完成部分的总步数。

```powershell
python -m cli.finetune_svc --data data/vocals --multi-singer --steps 1000 --output checkpoints/lora.pt
```

想从头训练，或换了歌手和数据，请改用另一个 `--output`。也可指定文件，例如 `--resume checkpoints/lora_step500.pt`。rank、alpha、FFN 开关自动取自检查点，学习率默认沿用，可用 `--lr` 修改。旧版权重没有优化器状态，仍可续训，但优化器会重新开始累积。

用 `--resume` 指定较早的文件时，若 `--output` 已有步数更高的权重，程序会报错退出，避免混入或误删另一次训练的权重。请改用另一个 `--output`。

### 参数与保存

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--data` | 必填 | 训练数据根目录 |
| `--prepare-only` | 关闭 | 提取特征并保存缓存后退出 |
| `--multi-singer` | 关闭 | 按一级目录分组并均衡采样 |
| `--model_path` | 第 1 节的 SVC 底模 | 加载完整模型权重 |
| `--rank` | 16 | LoRA 低秩矩阵的秩 |
| `--alpha` | 2 × rank | 实际缩放系数为 alpha / rank |
| `--ffn` | 关闭 | 额外训练 FFN 的 gate、up、down 投影 |
| `--lr` | 1e-4 | LoRA 的 AdamW 学习率 |
| `--steps` | 500 | 优化器更新总次数，续训时包含已完成的步数 |
| `--resume` | 自动 | 默认从 `--output` 的最新步数继续，没有则从头训练。可指定其他 LoRA 文件 |
| `--accumulate` | 4 | 每次更新累计的样本对数 |
| `--gradient-checkpointing` | 关闭 | 用重算换显存，训练结果不变，但速度更慢。显存不足时开启 |
| `--save_every` | 1000 | 保存间隔，结束时也会保存。LoRA 只保留步数最大的 10 个文件 |
| `--output` | `checkpoints/lora.pt` | 指定权重文件名或已有目录，LoRA 保存时自动加上 `_step步数`，默认自动创建 checkpoints/ |
| `--device` | 优先 CUDA | 可指定 `cuda:0` 或 `cpu` |
| `--seed` | 42 | Python 和 PyTorch 随机种子 |

训练权重路径不能与底模或特征缓存相同，也不能以 .wav 或 .npy 结尾。比较不同实验时分别指定 `--output`。每个文件包含 LoRA 参数、秩、缩放配置、FFN 开关、步数、优化器状态和随机数状态，可直接用于推理。默认间隔下 10 个文件覆盖最近约 1 万步。训练中断会丢失上次保存之后的进度，短训练可调小 `--save_every`。想长期保留的权重请复制并改名，例如 `lora_best.pt`。请记录训练使用的底模版本。

兼容模式下，指定 `--layers 2` 会更新最后两个 DiT 块、最终归一化层和 Mel 输出头。该模式与 `--rank`、`--alpha`、`--ffn` 互斥，默认学习率为 1e-5，输出完整权重 `checkpoints/finetuned.pt`，每次保存覆盖同一文件，不支持 `--resume`。命令行推理通过 `--model_path` 加载完整权重。

## 4. 加载 LoRA 和试听

使用默认底模时启动 WebUI，打开 [本地页面](http://localhost:7861)。

```powershell
python webui_svc.py --lora checkpoints/lora_step500.pt
```

在 Prompt 中上传想要的歌手音色，在 Target 中上传待转换的演唱。更换歌手时替换 Prompt 即可。WebUI 最多读取前 30 秒参考音频和前 600 秒目标音频。CUDA 推理可追加 `--fp16`。

使用自定义底模时，通过命令行指定训练时的同一份底模。以下示例要求提前准备两段试听 WAV 和对应的 50 Hz F0 文件。

```powershell
python -m cli.inference_svc --model_path pretrained_models/SoulX-Singer/model-svc.pt --lora checkpoints/lora_step500.pt --prompt_wav_path data/listen/prompt.wav --prompt_f0_path data/listen/prompt_f0.npy --target_wav_path data/listen/target.wav --target_f0_path data/listen/target_f0.npy --save_dir outputs/listen/lora
```

结果保存在 `outputs/listen/lora/generated.wav`。推理时 LoRA 在内存中合并，底模文件保持原样。对照试听时去掉 `--lora checkpoints/lora_step500.pt`，将保存目录改为 `outputs/listen/base`。固定参考音频、目标歌曲、移调和推理参数，逐位比较音色相似度、咬字、高音稳定性及换气处的杂音。

## 5. 常见问题

| 现象 | 处理方法 |
|---|---|
| `No Python at ...` | 虚拟环境引用的解释器路径已失效。按 README 在当前机器创建环境，激活后重新运行第 1 节检查命令。 |
| `need at least two usable clips` | 查看报错里的歌手目录，补充有效干声。检查是否有大量静音、声音过轻或不足 2 秒的录音。 |
| `expected full-length 50 Hz F0` | 检查同名 F0 是否覆盖整段 WAV，长度约等于音频秒数乘 50。 |
| `invalid audio or no voiced frames` | 检查短片段是否全静音、F0 是否全为零，移走无效文件或重新提取。 |
| CUDA 显存不足 | 先用 `nvidia-smi` 检查其他程序是否占用显存，再加 `--gradient-checkpointing`。仍不足时尝试较短的预切片，关闭 `--ffn` 或减小 `--rank`。每次前向只处理一对片段，降低梯度累积次数通常无法降低单对峰值显存。 |
| 系统内存不足 | 预处理时缩小输入数据集，检查目录中是否包含重复音频。 |
| `Expected a SoulX SVC LoRA checkpoint` | 检查 `--lora` 指向适配器，`--model_path` 指向对应的完整底模。 |

## 实现依据

短片段训练参考 [SoulX-Singer 论文第 2.2.2 节](https://arxiv.org/abs/2602.07803)。本仓库根据 SVC 推理条件实现了随机配对与 Flow Matching 训练。默认冻结底模，在全部 22 层 DiT 的 Q、K、V 和输出投影上训练 LoRA。上述超参数是本实现的实验起点。

相关代码见 [训练入口](cli/finetune_svc.py)、[自动切片](preprocess/svc_slicing.py)、[LoRA 注入与合并](soulxsinger/models/modules/svc_lora.py) 和 [SVC 推理](cli/inference_svc.py)。
