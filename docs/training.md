# 课程与训练

在仓库根目录执行。课程文件不是模型；下列测验和续训需要已有主线。只读评测见[评测指南](evaluation.md)。

## 示范格式

每行示范仅含 `instruction` 和 `response` 两个非空、可打印的 ASCII 字符串。例如：

```json
{"instruction":"What should the gate display when the road is closed","response":"Stop!"}
```

不需要任务名或特殊句式，不要求冒号、问号、词数或固定答案长度。输入可有大小写、数字、空格和标点。训练和测试可分别设置 0–1 的噪声率；时间扰动和干扰符号只出现在输入。训练示范通过运动受体给出，感知查询不含示范；指令批末静默 96 拍。read、ask、feedback 也会写入，feedback 只能紧接对应 ask 阶段。

## 基础课：Clear

基础指令课改用 [clear.jsonl](../examples/training/clear.jsonl) 和同名顺序文件，从索引 0 起。旧 `basics` 留作已提交课程的语料依据，不再继续其未完成的排程。重建不触碰 `corpus/` 正文、模型或服务。以下命令只生成语料、检查数据或只读测验：

```bash
.venv/bin/python -B -m examples.source.build
.venv/bin/python -B -m drn.transfer --suite clear --shuffle-seed 90277
```

- 5,718 条不同自然语言指令：短复述 2,118、带线索的补全 1,680、简单问答 1,920。保留旧基础课 696 条复述和 120 条问答，不再用 480 条开放词首补全。新增问答只需从一句话中读出物品的颜色或放置位置，同一物品搭配不同事实。顺序文件预排四轮，每轮将全量示范独立打乱两遍，尽量错开相同答案。示范数、不同答案数和呈现次数不是同一指标。
- [线索源表](../examples/source/clues.txt) 每行是单词和两条人工编写的释义。相邻两个词只差最后一个字母。例：`Write the whole word. Clue: a pet that meows. Fill in ca_.` → `cat`；同样的 `ca_` 配 `a vehicle such as a sedan or coupe` → `car`。不提供选项，回答完整单词。80 对进入训练，另 20 对留出。训练对内两个答案出现次数相同。新版按线索指定的整词精确判分，同时报告一对两题都答对的组数。重复同一个词不能通过成对测验。旧开放补全仍按合法延长计分，两种分数不可直接拼接。
- [测验集](../examples/evaluation/clear.jsonl) 720 题中 300 题为复习对照，420 题未在本课程出现。补全分为复习、只换指令、只换线索、换词组；复述另测换措辞和未教单词；情境问答按物品与属性的完整组合留出。留出指相对本课程，不表示从未在正文或过往经历中出现。对照组标签描述语料归属，不表示已经训练。只向网络提供自然语言，题组与答案仅用于外部评测。

## 旧版语料与判分边界

基础课只练短复述、词首补全和简单问答。`examples/training/basics.jsonl` 是示范，`basics.json` 的前五份顺序分别包含 6,324、6,992、7,200、8,712 和 9,120 次呈现，不是这么多道不同的题。第三份把同一材料的不同问法间隔开，并暂时不复习 10 组旧词首和 4 个旧问题，第四份恢复复习。第五份仍用第四份的 792 条示范，按示范响应的字符数分配呈现次数，每字符对应四次呈现；训练只读取按顺序排列的普通示范，推理不接收长度。不同阶段的累计训练量也有差异，不能用阶段间的差值单独证明间隔或采样频次的作用。

```bash
python -m drn.transfer --suite basics
python -m drn.transfer --suite basics --shuffle-seed 90277
python -m drn.transfer --suite basics --shuffle-seed 31807
python -m drn.transfer --suite basics --shuffle-seed 90277 --noise .04 --noise-seed 1311
python -m drn.transfer --suite practice --shuffle-seed 90277
python -m drn.transfer --suite exchange --shuffle-seed 90277
```

`basics` 的 `core` 和 `extension` 分别从第一份和第二份开始教学。`phrasing` 使用未教过的指令说法，问答考察同一事实的不同问法；`unseen` 换掉词首材料，`both` 同时换说法和词首。补全按合法延长计分，不要求复现唯一示范。

`practice` 单独测量新增的 24 个词首。`practised` 是已教指令，`new_pairing` 和 `alternative` 把已见词首与已见指令重新组合，但不教这些组合。`facts` 与 `new_question` 对比同一批事实的原问法和未教说法。测验只读；`--shuffle-seed` 将各组问题混排，作答结束再按原始分组计分，和 `--noise-seed` 相互独立。比较训练前后需固定这两个种子。不要把复习后的成绩当成未见迁移或无复习留存。

- `examples/training/*.jsonl` 存放自然语言示范。配套 JSON 是按行号排列的复习顺序，行号从 0 开始；直接训练 JSONL 只会按文件顺序读取，不会自动套用复习顺序。
- `examples/evaluation/*.jsonl` 和 `examples/held/` 只用于测验。`drn.instruct --train` 拒绝直接读取这两个目录。测验 JSON 的分组、呈现顺序、配对、允许的词首与备选参考均只供外部测验使用。复习对照可能与训练材料重复，不能视作未见题。
- `python -m drn.validation --suite spatial --separation` 加载独立材料。也可直接使用 `--pairs`，无需注册新任务。微观观察比较完整刺激或显式给出的共同后文，不从标点推断语义边界。
- `drn.scoring` 在网络读出结束后判分，不能改写输出。延迟测验改用完整的自然语言请求和自主发声，在各个静默间隔分别统计整条答对数，不与旧版四槽读出分数直接比较。`drn.completion` 的位置参数现需传完整指令，不再代写提示词。

### 相同材料换指令

基础课的第六、七份顺序分别含 9,576、10,368 次示范。用 `exchange` 区分三种情况：

- `repeat_first` 与 `complete_first` 各 24 个词首。第六份只教前者复述、后者补全。此时分别测另一项才是跨指令迁移。第七份把两种指令都教过，之后这两组只能检验练习效果。
- `untaught` 的 24 个词首始终不进入这两份示范。三组都使用简单英文单词，按词长分层打乱后分组。
- `grid_rehearsed` 与 `grid_new` 对比练过和未练过的双字母组合。每个字母在相应位置都以相同数量参与其他组合。`_wording` 另换未训练的自然说法。组合编号和分组信息不传入模型。

第八份顺序只复习第四份的 792 条基础示范，各呈现 14 次，共 11,088 次。第六、七份新增的示范不再出现。用相同出题顺序比较本次复习前后：基础题衡量复习效果，之前练过的新增题衡量无复习留存，始终没教过的题才用于检验迁移。

第九份仍用已有材料，基础示范按响应字符数各呈现其长度的 5 倍，共 11,400 次。穿插第六、七份新增的 504 条示范，每条 2 次，合计 12,408 次。这轮新增材料的成绩属于复习后留存。可用 `--shuffle-seed` 分别取 90277、31807、68109、7079，对比每种顺序的得分和四次都答对的题数；重复测验不是独立的新题。

### 固定材料的训练规模实验

`basics` 索引 9–18 是预排顺序，不表示已全部提交；实际进度以 `drn stats` 为准。每轮把第七份的全部 1,296 条示范独立洗牌 8 遍，共 10,368 次，10 轮合计 103,680 次。洗牌种子为 67200 加索引，感觉噪声 4%，噪声种子为 4920 加索引。不改变题型、题目权重或模型机制。实验衡量固定材料多次训练的效果，不是扩大独立语料的效果。

以阶段 98 为起点，每轮用相同的两种顺序（90277、31807）测 `basics`，分开计算基础和扩展题（92）、新问法（68）、新材料含换问法（80）；另用 90277 测 `exchange`、4% 噪声（种子 1311）的 `basics` 和关闭 scaling 的只读对照。比较连续多轮的平均与波动，不用单次最高分推断上限。两种顺序是同一批题，不是独立样本。

## 扩容混训

[扩展课程](../examples/training/expanded.jsonl) 已随仓库提供。如需重新生成，请在独立目录准备正文并运行 `python -m examples.source.expand`，生成器不会覆盖已有文件。

[离线编制器](../examples/source/expand.py) 保留 Clear 的 5,718 条示范，增加 39,042 条短串复述、33,600 条带线索补全、36,000 条情境问答，生成 114,360 条不同的自然语言指令。新增复述来自训练正文早期部分，补全沿用训练线索并变化表达，问答使用新物品与属性组合。20 倍是不同指令数，不是 20 倍独立概念。训练不读取编制器、题型或参考测验。运行和断点约束见 [后台控制](../research/README.md)。

[能力观测](../drn/growth.py) 对同一静默拍的感觉预测和运动尖峰计数，在刺激进入之前记录，并排除空格及相邻重复。两者同时命中不等于因果传递，需结合关闭各方向的同权重消融。复习题按相同题目、相同顺序配对统计丢失和新增；固定验证段不代替独立测试。

## 手动写入（不可撤销）

先按[后台控制](../research/README.md)暂停并等待阶段提交。以下命令都会替换唯一模型，只有获得授权后才能执行：

```bash
python -m drn.instruct --train examples/instruct.jsonl --epochs 6 --noise .2 --commit
python -m drn.instruct --train examples/numbers.jsonl --epochs 6 --commit
python -m drn train --stages 1 --chars 32768
```

如要按自定义顺序交错示范，把两字段语料放在 `examples/training/mycourse.jsonl`，将从零开始的行号列表放在同名 `mycourse.json`。例如 `[[0,1,0],[1,0,1]]` 是两轮，每轮三条。先用 `python -m drn stats` 确认当前阶段和权重摘要。下列命令每次只推进一轮，`LIVE_SHA256` 必须是本次核对的完整摘要：

```bash
python -m drn.development --course mycourse --interval 0 --seed 17 --noise .04 --expect "$LIVE_SHA256" --commit
```

默认不写入。同一课程连续提交时只能使用紧接当前轮次的编号，不能重新提交刚消费的顺序。输入噪声、训练和读出仍走统一接口，调度记录仅用于课程组织及发布校验。

**写入不可撤销**：只有主线空闲、没有未完成课程且另获授权时，核对当前阶段、摘要及后台暂停状态后，才可执行 `.venv/bin/python -B -m drn.wiki --chars 32768 --expect "$LIVE_SHA256" --commit`。一次只发布一个阶段，不在 Clear 各轮中间插入。正文耗尽不回绕，指令示范不消费正文，后续跟读或旁听从本次实际提交的位置继续。
