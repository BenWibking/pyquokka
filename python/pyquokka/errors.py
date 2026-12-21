class PyQuokkaError(RuntimeError):
    """Base class for deterministic, user-facing PyQuokka failures."""


class ComponentError(PyQuokkaError):
    pass


class ContractError(PyQuokkaError):
    pass


class GraphValidationError(PyQuokkaError):
    pass


class CheckpointMismatchError(PyQuokkaError):
    pass


class LeaseExpiredError(PyQuokkaError):
    pass


class FatalRuntimeError(PyQuokkaError):
    """A fatal error ended native execution of a single-rank run.

    The run's hierarchy and session are torn down before this propagates, so
    the run cannot be resumed; start a new one or restart from a checkpoint.
    When a Python callback caused the failure, its exception is ``__cause__``.
    Multi-rank jobs never raise this: they abort the MPI job instead.
    """
