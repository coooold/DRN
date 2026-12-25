# WikiText-103 raw v1

来源：[Salesforce / WikiText](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-103-raw-v1)，由 Stephen Merity、Caiming Xiong、James Bradbury 和 Richard Socher 整理，原文作者为英语维基百科贡献者。参见[论文](https://arxiv.org/abs/1609.07843)和[上游数据卡及许可说明](https://huggingface.co/datasets/Salesforce/wikitext)。数据卡元数据列出 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 和 [GFDL](https://www.gnu.org/licenses/fdl-1.3.html)，正文另列 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。这些说明针对上游数据，不是项目代码的许可证。

原始 Parquet 文件仅按字节切分，每块最多 40 MiB，编号从 000 开始。完整克隆无需 Git LFS。安装依赖后，从仓库根目录运行：

```bash
python -m drn.corpus
```

程序优先复用校验通过的本地原件，否则按编号拼接分块并检查 SHA-256。分块损坏时停止；某个原件完全没有随附分块时才从上游下载。随后统一标点、规范化为 ASCII 并合并空白，在 `corpus/` 下生成三份正文和校验清单。原件与正文合计另需约 814 MiB。

扩展课程的部分短串来自训练正文，提取方法见[课程生成器](../../examples/source/expand.py)。
