# DRN · 连续学习实验

DRN 在 Apple Silicon 上用 Metal 模拟 40,000 个神经元、400,000 条分支和 1,000 万个突触候选。它研究一个问题：同一张网络能否仅凭局部活动学会新的感觉运动关联，同时保留先前学到的能力？

网络接收可打印的 ASCII 字符，通过运动区放电产生输出。突触通过局部粒子迁移改变连接，不使用外部梯度。这里的英文指令是实验刺激，不是通用语言模型的对话接口。

## 快速开始

需要 Apple Silicon Mac、Xcode Command Line Tools 和 Python 3.12。在仓库根目录执行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make smoke
```

测试会编译本地桥接库，在临时网络上输入一个字符，检查输出形状、时钟和网络状态。看到 `OK` 表示 Metal 路径可用，不代表网络已经学会回答问题。

## 选择运行方式

| 目标 | 命令 | 前提 |
| --- | --- | --- |
| 检查运行环境 | `make smoke` | 无需模型或语料 |
| 准备正文 | `python -m drn.corpus` | 需要联网；仅在缺少语料时运行 |
| 查看封存状态 | `make stats` | 已有本地主线 |
| 运行示例或交互 | `make demo`、`make instruct` | 已有本地主线，只读 |

**仓库不分发训练权重。** 正式运行只接受经校验的 `evolution/live`，不会在缺失时自动初始化。下载正文不会创建模型。新克隆可运行冒烟测试，不能直接复现已有模型的回答或续训。

正文来自 [WikiText-103 raw v1](https://huggingface.co/datasets/Salesforce/wikitext)。下载器校验原始分片，并在 `corpus/` 生成训练、验证和测试文本。不要在训练期间重建语料。

## 阅读路线

- [网络结构与内核](docs/architecture.md)：从 Python 到 Metal 的调用路径、局部学习机制与可选检查。
- [交互与评测](docs/evaluation.md)：英文输入、迁移测验、指标和消融。
- [课程与训练](docs/training.md)：示范格式、课程生成、单模型续训。
- [后台控制](research/README.md)：暂停、互斥和中断恢复，仅适用于已部署的训练环境。
- [研究原型](experiments/README.md)：缩尺实验与主线脚本的使用边界。
