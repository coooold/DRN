"""All training commands advance one lineage; no checkpoint selector."""

import argparse
import json

from .core import Network
from .temporal import score, sequence_probe
from .corpus import DATA
from .english import REST, ask, speech
from .lineage import HOME, advance, load_head
from .stream import feed, probe_stream


def main():
    p = argparse.ArgumentParser()
    cmd = p.add_subparsers(dest="op", required=True)
    train = cmd.add_parser("train", help="advance the live English corpus cursor")
    train.add_argument("--stages", type=int, default=1)
    train.add_argument(
        "--chars",
        type=int,
        default=32768,
        help="per stage after the fixed initial base",
    )
    for name in ("read", "ask"):
        cmd.add_parser(name).add_argument("text")
    feedback = cmd.add_parser("feedback")
    feedback.add_argument("stage", type=int)
    feedback.add_argument("signal", type=int, choices=(0, 1))
    cmd.add_parser("stats")
    cmd.add_parser("cleanup", help="校验 live 并清理旧权重，仅在暂停时执行")
    cmd.add_parser("eval")
    cmd.add_parser("play", help="用最新封存快照体验双向实时对话")
    args = p.parse_args()
    if args.op == "play":
        from .play import main as play

        return play()
    elif args.op == "cleanup":
        from .lineage import cleanup
        print(json.dumps(cleanup()))
    elif args.op == "train":
        advance(args.stages, args.chars)
    elif args.op in ("ask", "read", "feedback"):
        if args.op != "feedback":
            speech(args.text)

        def action(n, last):
            if args.op == "read":
                feed(n, args.text.encode("ascii"))
            elif args.op == "ask":
                response, done = ask(n, args.text)
                print(repr(response), "END" if done else "[incomplete]")
            else:
                if last["mode"] != "ask" or last["stage"] != args.stage:
                    raise ValueError(
                        "Feedback must refer to the latest unanswered ask stage"
                    )
                n.pulses([REST, REST])
                n.step(reward=bool(args.signal))

        advance(extra=(args.op, action))
    else:
        head = load_head(HOME)
        if not head:
            p.error("No foundation yet; run train")
        if args.op == "stats":
            print(json.dumps(head, indent=2))
        else:
            from .recall import current_score
            path = HOME / f"stage-{head['stage']:08d}" / "model.npz"
            data = (DATA / "validation.txt").read_bytes()
            with Network(checkpoint=path) as copy:
                result = score(sequence_probe(copy, data[79000:79000+13*256]))
            with Network(checkpoint=path) as copy:
                result["historical_probe"] = probe_stream(copy, data[:2048], measure=True)
            result["delayed_recall"] = current_score(path)
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
