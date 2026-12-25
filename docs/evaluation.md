# 交互与评测

以下命令在仓库根目录执行，需要激活虚拟环境和已有的本地模型。正文探针另需语料。

## 只读使用

在项目根目录运行 `make instruct`进入英文指令试玩，无需激活虚拟环境。每次启动自动加载 `evolution/live` 对应的最新封存模型，在同一份内存副本上逐行应答，不保存、不训练。可输入 `Please repeat: gri`、`Complete: gri` 或 `What color is grass?`，按 Ctrl-D 或 Ctrl-C 退出。用 `make stats` 查看当前阶段，或用 `make play` 进入实时逐字发声模式。实时模式不显示空白读出，可见字符之间最多保留一个普通空格。

```bash
python -m drn stats
python -m drn.instruct 'Please repeat: gri' 'Complete: gri' 'What color is grass?'
python -m drn.instruct --probe-noise .2 --seed 197 'In chapter one, complete: sta'
python -m drn.instruct 'Give its past form: walk' 'Can you name the last rain or sun?'
python -m drn.validation        # 顺序打乱，分别测未见材料、问法与反转关系
python -m drn.validation --spatial   # 单个事实、两个事实、换问法、未教过的变换
python -m drn.validation --spatial --lesion arbors # 同权重阻断普通树突电流
python -m drn.microscopy 'Look at the lake.' 'Look at the rain.' # A/B/A
python -m drn.validation --descriptions # 相同事实换位置、问法、实体和延迟
python -m drn.validation --descriptions --lesion coherence
python -m drn.validation --pairs examples/held/switches.jsonl --exclude examples/instruct.jsonl --separation
python -m drn.microscopy 'The music was slow' 'The music was fast' --tail ' and after that' --tail ' nothing else happened.'
python -m drn.validation --pairs examples/held/visitors.jsonl --exclude examples/studio.jsonl --lesion persistent
python -m drn.validation --contrast  # 同一材料问相反的问题，须同时答对
python -m drn.development --micro   # 同题反转、跨材料、未教关系与活动差异
python -m drn.development --ablate slow  # 只阻断慢活动群的输出
python -m drn.development --ablate habituation # 慢群接收未衰减的传入电流
python -m drn.development --noise .04    # 不修改答案或输入判分
python -m drn.stability     # 从语料重建保留测验；按规则、精确复现分别计分
python -m drn.transfer      # 迁移、负对照、未见材料；只输出本次指标
python -m drn eval          # 自然文本和延迟复述
python -m drn play          # 也可用 make play；Ctrl-D 或 Ctrl-C 退出，不保存
```

指令与材料原样进入视觉通路，末尾只有一个公共边界。读出逐拍观察运动区同步放电；遇结束信号、连续静默或达到安全预算（默认 128 个输出符号）停止，不提供答案长度。旧词汇测验仅在判分时转换为 18 槽，溢出判错。补全正确指保留整个词首、严格延长、连续无漏位且组成合法词。判分用训练文本前 9 MiB 的词和该课程允许的词；词表不进入网络。另列是否命中指定词形，不把任意合法续写当成学会指定变化。

### 用自己的材料测迁移

无需改代码。用下述示范格式准备独立的测验文件 `held.jsonl`。相邻两行组成一对，要求答案不同，例如保持问题不变，仅交换前提中的两个人名。所有题目先按种子打乱，模型只收到自然语言输入；计分端再恢复配对，逐字比较答案。例如 `examples/held/switches.jsonl` 是保留的开关规则测验，改变控制条件而保持事实和问题不变。`identical_pairs` 是给出相同响应的对数（包括两次为空），`empty` 是空响应条数。测验文件不用于训练，通用精确判分不代替允许多解的补全测验。

`--pairs` 拒绝重复指令，并排除内置发育课程和固定对照中的相同指令。用可重复的 `--exclude` 列出额外训练文件。这只能排查文本完全相同的题，无法证明同义内容未出现过，需另行隔离实体、措辞和规则。结果包含快照、内核和材料摘要。

`--separation` 在同一权重的另一份只读内存状态中，交替使用 A/B/B/A 与 B/A/A/B。重复刺激和不同刺激都比较相邻试次，不复位神经活动。分别报告树突电位符号变化率（`repeat_sign`、`contrast_sign`）和神经集合变化率（`repeat`、`contrast`）。另按每个靶细胞收到的成熟触点数计算两次分布之差（绝对差之和除以总触点数，均无触点时为 0），并列出没有成熟靶点和存在多个成熟靶点的活跃群占比。该值不等于实际运动电流。重复漂移下降也可能只是对所有输入都变得迟钝，要一起检查异刺激差异、成对正确数和旧能力留存。

`drn.microscopy` 的 `development` 在刺激前统计封存结构。`both_mature` 表示两支都已成熟的位点；比较多靶比例时，母位点的分母为该值，子分支的分母为它的两倍。`different_winners` 只在两支都有唯一最强靶的 `both_unique` 中统计。方向性统计中的 `busiest_target_mass / stable` 表示最活跃靶占用的稳定粒子份额，不是实际放电率。

`drn.microscopy --tail` 按顺序接入相同后文，使用 A/B/B/A 和 B/A/A/B 两种顺序。在原句结束、每段后文结束和公共输入边界后各测一次。分段观察不插入额外刺激。能区分较早输入不代表网络会用它作答；须同时做同权重只读消融。

`examples/studio.jsonl` 是普通的进出状态示范。`examples/held/` 下的 `visitors`、`paraphrase`、`occupancy` 和 `multifigure` 分别检验新人物、换说法、插入无关事件和双人物指代。它们只用于测验，不能加入训练。测验时显式传入 `--exclude examples/studio.jsonl`。混合旧示范得到的是复习后留存，不能代替完全不复习的遗忘对照。

## 指标与消融

- 训练样本构造及评分与网络分离。相反前提配同一问句，两项都答对才记一对。新问法、未教关系、未见实体与复习题分别计分。已用于多轮评测的题是固定对照，不代替新留出集。出现群体差异不表示已经学会推理。
- `drn.validation` 的 `hits` 是整条响应正确数，`ended_correct` 还要求有自主结束信号。每两道相反题构成一对，`paired` 的分母是 `trials / 2`。默认打乱后逐条提交，不把分组、配对、参考答案传给网络。`--contrast` 使用独立数字区间；已教对照来自 `examples/numbers.jsonl` 和 `examples/odd.jsonl`。
- `drn.development --ablate` 可指定 `tonic`、`slow`、`inhibition`、`saturation`、`stable` 或 `all`，分别关闭持续电流适应、阻断慢群输出、关闭活动反馈抑制、取消单突触电流饱和、释放活动场的稳定粒子或释放活动场的全部结合粒子。其他消融：`plateau` 关闭成熟触点的协同增益，`arbors` 阻断普通树突对胞体的电流，`cortical` 仅移除皮层群体的输出，`coherence` 固定各区传入增益，`habituation` 关闭短时习惯化对慢群的调节。`persistent` 阻断持续群的输出；`scaling` 关闭负荷对电流的缩放，不抹去既有的巩固，因此只能测量即时读出效应。只改内存，不另存模型。自由读出时的后续神经活动会随消融而变化。

## 旁听：只输入原文，不示范发声

旁听与跟读共用唯一正文游标和同一套神经状态。使用已校验的 WikiText‑103 raw 训练正文，保持原顺序，只有既有的 ASCII 和空白规整，不拆成任务或问答。每字符为静默一拍、感觉刺激一拍，不发奖励、不模仿。CPU 在当前 Metal 批次执行时准备下一个事件块；同一网络始终只有一个提交者。旧的跟读和指令模式不改为旁听。

```bash
.venv/bin/python -B -m drn.wiki                        # 仅校验原始分片和三份正文
.venv/bin/python -B -m drn.listening --probe 4096     # 只读：在验证正文测预测
.venv/bin/python -B -m drn.listening --probe 4096 --clear  # 只读：在 Clear 测迁移
```

`python -m drn.listening --probe 8192 --forecast` 用三种等时暴露测感觉联想的在线预测。在静默拍后、下一个感觉刺激前取唯一非零最大值，并单列排除空格与相邻重复的结果。只读表示不回写；在线测验允许活动及粒子改变。若只测已巩固的感觉末梢，用 `Network(checkpoint=path, lesion="frozen")` 配合 `drn.listening.predict`，勿与 PM 自主发声成绩混用。

只在没有训练或其他评测时运行探针。按同一封存权重依次测等时静默、相同字符乱序、自然顺序；各自再静默 128 拍。Clear 另有不经过这一时段的起点对照，使用两个相同出题顺序作逐题比较。正文预测和 Clear 独立加载，不将验证正文先喂给能力测验。测验过程中允许局部活动自然变化，用后即销毁内存状态；不保存权重或报告。单段即时增益不代表长期能力增长。
