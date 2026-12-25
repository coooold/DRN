"""Full-duplex terminal frontend for a single in-memory DRN session."""

import curses
from collections import deque
from math import ceil
from time import monotonic
from unicodedata import east_asian_width

from .atlas import END, PAUSE
from .core import symbol
from .english import REST, read

TICK_RATE = 30
MAX_PENDING = 512
HISTORY = 4096


class Dialogue:
    def __init__(self, network):
        self.network = network
        self.pending = deque()
        self.previous = None

    def push(self, char):
        """Queue visual input immediately; newline is only a speaking cue."""
        if char == "\n":
            events = [(END, False, False)]
        else:
            token = symbol(char)
            events = []
            if self.previous is None:
                events.append(REST)
            elif self.previous == token:
                events.append((PAUSE, False, False))
            events.append((token, False, False))
        if len(self.pending) + len(events) > MAX_PENDING:
            return False
        self.pending.extend(events)
        self.previous = None if char == "\n" else token
        return True

    def tick(self):
        event = self.pending.popleft() if self.pending else REST
        result = read(self.network.pulses([event])[0])
        return chr(result + 32) if result is not None and 0 <= result < 95 else None


def draw(screen, user, output, status):
    rows, cols = screen.getmaxyx()
    screen.erase()

    def line(y, text):
        if y < rows and cols > 1:
            used = 0
            for i, char in enumerate(text):
                used += 2 if east_asian_width(char) in ("W", "F") else 1
                if used >= cols:
                    text = text[:i]
                    break
            if text:
                screen.addstr(y, 0, text)

    # Keep the most recent input/output visible, regardless of transcript length.
    width = max(1, cols - 1)
    line(0, "DRN 实时对话 | 回车发声 | Ctrl-D/Ctrl-C 退出")
    line(1, "输入（ASCII，逐字发送，不可撤回）：")
    if rows < 8:
        line(2, "".join(user)[-width:])
        line(3, "模型：" + ("".join(output)[-max(1, width - 6):] or "（暂无读出）"))
        line(4, status)
    else:
        model_row = max(4, rows // 3)
        # Newlines preserve phrase boundaries. Long lines, including unfinished
        # ones, wrap predictably within the transcript pane.
        history = "".join(user).split("\n")
        wrapped = [
            part
            for phrase in history
            for part in ([phrase[i:i + width] for i in range(0, len(phrase), width)] or [""])
        ]
        for y, text in enumerate(wrapped[-(model_row - 2):], 2):
            line(y, text)
        line(model_row, "模型读出：")
        count = rows - model_row - 2
        tail = "".join(output)[-count * width:]
        for i in range(0, len(tail), width):
            line(model_row + 1 + i // width, tail[i:i + width])
        if not tail:
            line(model_row + 1, "（暂无读出）")
        line(rows - 1, status)
    screen.refresh()


def run(screen, dialogue):
    curses.set_escdelay(25)
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    user, output = deque(maxlen=HISTORY), deque(maxlen=HISTORY)
    notice = ""
    dirty = True
    space_pending = False
    ticks = 0
    deadline = monotonic()
    while True:
        now = monotonic()
        if now >= deadline:
            char = dialogue.tick()
            ticks += 1
            if char == " ":
                # A space only belongs in the transcript between visible reads.
                space_pending = bool(output)
            elif char is not None:
                if space_pending:
                    output.append(" ")
                    space_pending = False
                output.append(char)
                dirty = True
            dirty |= ticks % TICK_RATE == 0
            # If dispatch was slow, don't run a catch-up burst ahead of input.
            deadline = max(now + 1 / TICK_RATE, monotonic())
        if dirty:
            status = f"已运行 {ticks} 拍 | 待输入 {len(dialogue.pending)} 拍 {notice}"
            draw(screen, user, output, status)
            dirty = False

        screen.timeout(max(0, ceil((deadline - monotonic()) * 1000)))
        try:
            key = screen.get_wch()
        except curses.error:  # timed out; advance the next model tick
            continue
        if key == "\x04":
            return
        if key == curses.KEY_RESIZE:
            dirty = True
            continue
        if key in ("\n", "\r", curses.KEY_ENTER):
            key = "\n"
        if not isinstance(key, str):
            continue
        if key != "\n" and not (" " <= key <= "~"):
            notice = "仅接收可打印 ASCII；已发送字符不能撤回。"
        elif dialogue.push(key):
            user.append(key)
            notice = ""
        else:
            notice = "输入队列已满，此键未发送。"
        dirty = True


def interact(network):
    curses.wrapper(run, Dialogue(network))
