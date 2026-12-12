# SoulX-Singer 商用许可核查

2026-12-12 · 本地 HEAD `1e0ec584796c26c81653080ed350ad7eaa4aeba5` 及当前工作区改动

**按内部微调、只发布生成音频的用途，已核验的 SVC 核心模型许可允许商业使用。** 发行前仍需确认歌手声音、表演、录音、词曲和伴奏授权覆盖训练、合成及商业发行。尚未核验具体素材授权或部署法域。

## 当前运行路径

本地两份 requirements 和项目虚拟环境已移除 FunASR、kaldiio、pytorch-wpe。原有 becruily 分离权重和分离代码已移除。SVC WebUI 直接使用干声，自动提取 F0。已使用本地 RMVPE 在 CPU 验证。LoRA 训练读取预处理缓存。

仅发行普通生成音频，通常无需公开源码或交付 LoRA。若将来分发软件或权重，需另核对许可、声明和源码义务。[Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) · [GPLv3 第 2 条](https://opensource.org/license/gpl-3.0)

## 模型清单

本地两个权重的 SHA-256 均与发布页一致，见 [AI_BOM.csv](AI_BOM.csv)。

| 模型 | 来源及判断 |
|---|---|
| SoulX-Singer SVC，含声码器参数 | [权重](https://huggingface.co/Soul-AILab/SoulX-Singer/blob/main/model-svc.pt) 与 [模型卡](https://huggingface.co/Soul-AILab/SoulX-Singer) 明示 Apache-2.0。SVS 底模同仓发布，本地缺少该文件，未核验其哈希。 |
| Whisper Base | [模型卡](https://huggingface.co/openai/whisper-base) 标注 Apache-2.0。[编码器](soulxsinger/models/modules/whisper_encoder.py) 动态加载，未固定修订号，实际缓存版本待确认。 |
| RMVPE | [发布文件](https://huggingface.co/Soul-AILab/SoulX-Singer-Preprocess/blob/main/rmvpe/rmvpe.pt) 和 [上游代码](https://github.com/Dream-High/RMVPE) 标注 Apache-2.0。 |
| 可选 SVS 歌词转录 | [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) 与 [ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) 标注 Apache-2.0。未安装独立环境，未核验实际下载权重及全部转录依赖。 |
| 可选 SVS 音符转录 | [ROSVOT](https://github.com/RickyL-2000/ROSVOT) 代码 MIT。ROSVOT、RWBD 权重本地缺失，授权待核。 |

## 发行范围

分发还需评估 [praat-parselmouth](https://pypi.org/project/praat-parselmouth/0.4.7/) 和 Distance 的 GPL 条款、soxr 的 LGPL 条款及打包方式。GPL 允许收费，分发受覆盖作品时需评估相应源码、许可证和修改说明等要求。[GPLv3 正文](https://opensource.org/license/gpl-3-0)

逐首登记干声、提示音频、原唱、词曲、伴奏和表演的来源及许可范围，覆盖实际训练、生成、发行与交付用途。未提供部署法域。涉及中国大陆时可参考 [民法典第 1023 条](https://www.cac.gov.cn/2020-06/01/c_15925617772683193.htm) 和 [著作权法](https://ipc.court.gov.cn/zh-cn/news/view-6244.html)。

## 核查边界

CSV 记录 149 项本地 Python 分发包、305 项 MIDI 编辑器 npm 锁文件记录和 2 个模型文件。包清单含未被 SVC 调用的组件。未逐项核实原生库、动态下载资源、训练语料权利链和样例音频。
