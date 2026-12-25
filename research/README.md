# 单模型后台控制

在项目根目录使用已有的 Python 环境。后台是用户级 LaunchAgent `local.drn.development`，配置在 `~/Library/LaunchAgents/local.drn.development.plist`，运行日志位于 `~/Library/Logs/DRN/`。launchd 每 180 秒检查一次，不改变电源策略。

```bash
.venv/bin/python -m drn.service status
.venv/bin/python -m drn.service pause
# 等 status.json 为 paused，且阶段与 drn stats 一致，方可进行已授权的手动写入。
.venv/bin/python -m drn.service resume  # 仅在明确要求恢复时执行
```

- 本目录仅含本说明、互斥锁、暂停标记 PAUSE、最近状态 status.json 和最新高水位 watermark.json。不按阶段写研究日志或实验报告。不要手改链接、锁或水位。
- 状态 training 中的 stage 是已提交编号，cursor 为内存进度，committed 为已落盘字符数。请求暂停后等待当前小批封存；遇低电量（电池 ≤25%）、低磁盘空间（不足 12 GiB）或待评价的 ask 不会继续输入。每阶段最多 131,072 字符或约 300 秒，语料耗尽即停止。
- 最新状态只在 evolution/live 指向的一个阶段目录内。发布前验证语料、摘要、时钟与游标，发布后重新加载审计并更新水位，再回收上一阶段。旧模型和实验报告不会保留。若中断造成已发布的前一阶段残留，暂停后用 `.venv/bin/python -m drn cleanup` 校验并回收。若指针或摘要不一致，停止排查，禁止自动回退或重新初始化。

## 混训

`drn.mixed` 独占 research 写锁，各阶段独占模型写锁，后台正文服务保持 PAUSE。每旁听 2,048 个连续训练字符，接入 64 条自然示范、4% 输入噪声。每遍示范无放回独立乱序，正文不回绕。以墙钟 10 小时为限，每约 120 秒或 16 个小批封存一次，SIGTERM 在小批边界封存；断电会丢失未封存部分。最新模型的 details 保存课程摘要、起点、截止时间、累计示范数和正文增量。只保留这一份模型。

中断后先核对进程确实退出、暂停标志、状态、最新摘要和水位一致；必要时按上文校验清理。原截止时间前、经授权续跑时，使用 `.venv/bin/python -B -m drn.mixed --resume --observe --expect "$LIVE_SHA256" --materials "$COURSE_SHA256" --commit`。保留原截止时间。不带 --commit 仅在内存试验一个小批。勿重复提交任务。系统重启或注销不会自动续训。
