"""Lab Ops Triage Agent: a synthetic IT incident and refund triage desk.

Everything in this package is demonstration code operating on invented
fixture data. It is not connected to any real ticketing, paging, or billing
system.
"""

import importlib
from types import ModuleType

__version__ = "0.1.0"


def __getattr__(name: str) -> ModuleType:
    """Load the ``agent`` submodule on first access.

    ADK tooling looks for ``<package>.agent.root_agent``. Loading it lazily
    keeps ``import lab_ops_triage_agent.tools`` and similar imports free of
    the logging and tracing setup that the agent module performs.

    Args:
        name: Attribute being looked up on the package.

    Returns:
        The ``agent`` submodule.

    Raises:
        AttributeError: If ``name`` is anything other than ``agent``.
    """
    if name == "agent":
        return importlib.import_module(f"{__name__}.agent")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
