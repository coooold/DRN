# 研究原型

本目录用于研究网络规模、局部竞争和迁移，不是日常回归套件。部分脚本依赖特定版本的源码布局或封存阶段。

| 入口 | 用途 |
| --- | --- |
| [fifth.py](fifth.py) | 在临时目录构建缩尺运行时，复用正式内核 |
| [screen.py](screen.py)、[peer_probe.py](peer_probe.py) | 筛查候选机制并观察群间活动 |
| [generations.py](generations.py)、[cost.py](cost.py) | 研究连续教学和学习成本 |
| [inhibit.py](inhibit.py)、[content_probe.py](content_probe.py) | 比较局部抑制、表征和感觉运动迁移 |

在根目录用 `.venv/bin/python experiments/screen.py --help` 查看参数。正文实验另需本地 WikiText 语料。

缩尺比例指主体细胞数量，不代表参数、显存或吞吐按相同比例变化。比较结果时需注明网络规模、随机种子、材料顺序及评测期间是否允许学习。

## 主线脚本例外

`live_ceiling.py` 和 `scale_mix.py` 涉及正式主线，不能当作临时网络示例。不要为运行历史课程而重建或回退模型。写入前先核对[后台状态](../research/README.md)和[训练边界](../docs/training.md)。
