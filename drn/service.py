"""Install or control the current user's DRN background service on macOS."""

import os
import plistlib
import subprocess
import sys
from pathlib import Path

from .corpus import ROOT
from .monitor import LOG

LABEL = "local.drn.development"
DOMAIN = f"gui/{os.getuid()}"
JOB = DOMAIN + "/" + LABEL
PLIST = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
LOGS = Path.home() / "Library/Logs/DRN"


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    LOG.mkdir(exist_ok=True)
    pause = LOG / "PAUSE"
    if cmd == "install":
        if PLIST.exists():
            raise SystemExit(f"Already installed: {PLIST}")
        PLIST.parent.mkdir(parents=True, exist_ok=True)
        LOGS.mkdir(parents=True, exist_ok=True)
        cfg = {
            "Label": LABEL,
            "WorkingDirectory": str(ROOT),
            "ProgramArguments": [sys.executable, "-u", "-m", "drn.background"],
            "StartInterval": 180,
            "RunAtLoad": True,
            "ExitTimeOut": 45,
            "ThrottleInterval": 60,
            "StandardOutPath": str(LOGS / "train.log"),
            "StandardErrorPath": str(LOGS / "error.log"),
        }
        PLIST.write_bytes(plistlib.dumps(cfg))
        subprocess.run(["launchctl", "bootstrap", DOMAIN, PLIST], check=True)
    elif cmd == "pause":
        pause.touch()
    elif cmd == "resume":
        pause.unlink(missing_ok=True)
        subprocess.run(["launchctl", "kickstart", JOB], check=True)
    elif cmd == "remove":
        pause.touch()
        subprocess.run(["launchctl", "bootout", JOB], check=True)
        PLIST.unlink()
    elif cmd == "status":
        print((LOG / "status.json").read_text())
        subprocess.run(["launchctl", "print", JOB], check=True)
    else:
        raise SystemExit("install | status | pause | resume | remove")


if __name__ == "__main__":
    main()
