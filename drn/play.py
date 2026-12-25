"""Launch a live session from the latest sealed snapshot."""

import curses
import sys

from .core import DEFAULT_ENGINE, Network
from .lineage import HOME, load_head
from .live import interact


def main():
    try:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            print("请在项目根目录的交互终端运行 make play 或 .venv/bin/python -m drn play。")
            return 1
        head = load_head(HOME)
        if head is None:
            print("没有可体验的封存快照；本命令不会初始化或训练主线。")
            return 1
        stage = head["stage"]
        path = HOME / f"stage-{stage:08d}" / "model.npz"
        print(f"DRN 试玩｜封存阶段 {stage}｜执行引擎 {DEFAULT_ENGINE}")
        print("加载单一会话副本；输出可能静默或只有零散字符。", flush=True)
        with Network(checkpoint=path, engine=DEFAULT_ENGINE) as network:
            interact(network)
    except KeyboardInterrupt:
        print("\n已退出。")
        return 130
    except curses.error as exc:
        print(f"无法启动或绘制实时终端：{exc}。")
        return 1
    except (OSError, RuntimeError, ValueError, KeyError, AssertionError) as exc:
        print(f"无法继续试玩：{exc}")
        print("若后台刚提交新阶段，可重新启动试玩；不会自动回退到旧快照。")
        return 1
    return 0
