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
