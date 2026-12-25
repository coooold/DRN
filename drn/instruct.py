"""Natural English demonstrations and autonomous responses on the sole live lineage."""

import argparse
import random
import sys
from pathlib import Path


from .atlas import END, PAUSE, START
from .core import MOTOR_ONLY, symbol
from .core import Network
from .lineage import commit_instruction
from .english import REST, speech
from .monitor import current
from .materials import validate, EVAL, parse_examples


class Noise:
    """A private RNG. Perturb sensory timing and distractors, never demonstrations of the answer."""

    def __init__(self, rate, seed):
        if not 0 <= rate <= 1:
            raise ValueError("Noise must be in [0, 1]")
        self.rate = rate
        self.rng = random.Random(seed)

    def perturb(self, events):
        if not self.rate:
            return events
        noisy = []
        # A brief unrelated visual burst before the attention boundary.
        if self.rng.random() < min(1, 3 * self.rate):
            noisy.extend(
                speech("".join(self.rng.choices("abcdefghijklmnopqrstuvwxyz", k=3)))
            )
        for e in events:
            if e[0] < START and self.rng.random() < self.rate:
                noisy.extend([(PAUSE, False, False)] * self.rng.randint(1, 2))
                # Punctuation distractors only at existing word boundaries.
                if e[0] == 0:
                    noisy.extend(speech(self.rng.choice("!.-")))
            noisy.append(e)
        return noisy


def stimulus(instruction, *, noise=None):
    """Text as-is, followed by one common peripheral boundary."""
    events = speech(validate(instruction))
    if noise:
        events = noise.perturb(events)
    return [REST] * 8 + events + [(END, False, False)]


def demonstration(instruction, response, *, noise=None):
    events = stimulus(instruction, noise=noise)
    for token in [*map(symbol, validate(response)), END]:
        events.extend([(token, MOTOR_ONLY, False), (PAUSE, False, False)])
    return events


def train(net, lessons, *, noise=None, progress=None):
    if getattr(net, "lesion", None) is not None and isinstance(net, Network):
        raise RuntimeError("Read-only ablation")
    count = 0
    for lesson in lessons:
        if not isinstance(lesson, dict) or lesson.keys() != {"instruction", "response"}:
            raise ValueError("Each lesson needs only instruction and response")
        net.pulses(demonstration(**lesson, noise=noise), readout=False)
        count += 1
        if progress is not None:
            progress(count, net.time)
    if not count:
        raise ValueError("No demonstrations")
    net.audit()
    return count


def respond(net, instruction, *, noise=None, budget=128):
    """No reference, prefix, verb, slot count or length provided to retrieval."""
    if budget < 1:
        raise ValueError("Positive output budget required")
    net.pulses(stimulus(instruction, noise=noise), readout=False)
    return observe_response(net, budget)


def observe_response(net, budget=128):
    """Follow actual PM activity, independent of the stimulus or reference."""
    out = []
    ended = False
    # Observe actual synchronous PM volleys on every tick, not fixed slots.
    # A short quiet interval ends observation; it never triggers a correction.
    silent = 0
    while len(out) < budget and not ended:
        activity = net.pulses([REST] * 8)
        for row in activity:
            winner = int(row.argmax())
            if row[winner] < 15 or (row == row[winner]).sum() != 1:
                silent += 1
                if silent >= 4:
                    break
                continue
            silent = 0
            if winner == END:
                ended = True
                break
            out.append(winner)
            if len(out) == budget:
                break
        if silent >= 4:
            break
    return ended, out


def render(row):
    return "".join(
        "·" if x is None else chr(x + 32) if x < 95 else f"<{x}>" for x in row
    ).rstrip("·")


def _print_response(net, instruction, noise):
    _, row = respond(net, instruction, noise=noise)
    print(f"{instruction} → {render(row) or '（无读出）'}")


def _interactive(noise):
    try:
        checkpoint, head = current()
        with Network(checkpoint=checkpoint) as net:
            print(f"DRN 指令试玩｜封存阶段 {head['stage']}｜仅使用内存副本", flush=True)
            prompt = ""
            if sys.stdin.isatty():
                print("每行一条英文指令，Ctrl-D / Ctrl-C 退出。")
                prompt = "DRN> "
            while True:
                try:
                    instruction = input(prompt).strip()
                except EOFError:
                    break
                if not instruction:
                    continue
                try:
                    validate(instruction)
                except ValueError as exc:
                    print(f"指令格式无效：{exc}", file=sys.stderr)
                    continue
                _print_response(net, instruction, noise)
            net.audit()
    except KeyboardInterrupt:
        print("\n已退出。")
        return 130
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="只读测试最新模型，或显式提交一批自然语言示范"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", type=Path, help="JSONL：每行 instruction、response")
    mode.add_argument(
        "--interactive", action="store_true", help="逐行输入英文指令，只读"
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--noise", type=float, default=0.0, help="训练输入噪声率 0–1")
    parser.add_argument(
        "--probe-noise", type=float, default=0.0, help="测验输入噪声率 0–1"
    )
    parser.add_argument(
        "--seed", type=int, default=17, help="噪声种子；不改网络时钟随机键"
    )
    parser.add_argument(
        "--commit", action="store_true", help="推进唯一主线并回收旧权重"
    )
    parser.add_argument("instructions", nargs="*", help="完整的自然语言指令")
    args = parser.parse_args()
    if args.interactive and args.instructions:
        parser.error("--interactive 不接受位置参数，请在会话中输入指令")
    if args.epochs < 1 or (
        not args.train
        and (
            args.epochs != 1
            or args.commit
            or not (args.instructions or args.interactive)
        )
    ):
        parser.error(
            "需要指令、--interactive 或 --train；--epochs 和 --commit 仅用于训练"
        )
    try:
        if args.noise and not args.train:
            parser.error("--noise 仅用于训练，测验请用 --probe-noise")
        train_noise = Noise(args.noise, args.seed)
        probe_noise = Noise(args.probe_noise, args.seed + 1)
        if args.interactive:
            return _interactive(probe_noise)
        if args.train:
            if not args.commit:
                parser.error(
                    "--train 必须显式指定 --commit（将替换 live，不保留旧模型）"
                )
            import hashlib

            path = args.train.resolve()
            if any(
                path.is_relative_to(folder.resolve())
                for folder in (EVAL, EVAL.parent / "held")
            ):
                parser.error("测验目录只读，不能作为示范来源")
            raw = path.read_bytes()
            lessons = [
                dict(instruction=q, response=a)
                for q, a in parse_examples(raw.splitlines(), path)
            ]
            if not lessons:
                parser.error("示范文件为空")

            def action(net, last):
                count = sum(
                    train(net, lessons, noise=train_noise) for _ in range(args.epochs)
                )
                net.pulses([REST] * 96, readout=False)
                return dict(
                    lessons=count,
                    noise=args.noise,
                    seed=args.seed,
                    sha256=hashlib.sha256(raw).hexdigest(),
                    epochs=args.epochs,
                )

            commit_instruction(action)
            if not args.instructions:
                return
        with Network(checkpoint=current()[0]) as net:
            for instruction in args.instructions:
                _print_response(net, instruction, probe_noise)
            net.audit()
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
