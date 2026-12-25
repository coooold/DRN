"""External multi-answer evaluation; inputs are always complete instructions."""

import argparse
from .materials import panel
from .transfer import probe, report
from .scoring import (
    rule_score as rule_score,
    valid_completion as valid_completion,
    score_window as score_window,
)


def main():
    parser = argparse.ArgumentParser(
        description="提供完整自然语言指令，或不带参数运行多解语料测验"
    )
    parser.add_argument("instructions", nargs="*")
    args = parser.parse_args()
    if args.instructions:
        from .instruct import respond, render
        from .monitor import current
        from .core import Network

        with Network(checkpoint=current()[0]) as net:
            for q in args.instructions:
                print(render(respond(net, q)[1]))
            net.audit()
    else:
        report("completion", probe(panel("completion"), rest=8192))


if __name__ == "__main__":
    main()
