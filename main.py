"""Runner entrypoint for the Lab Ops Triage Desk.

Usage::

    python main.py                                   # interactive chat
    python main.py --message "What is INC-1001?"     # one message, then exit
    python main.py --session-id demo-1 --approve     # resume and approve pending calls

The same interface is installed as the ``lab-ops-triage`` console script.
"""

from lab_ops_triage_agent.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
