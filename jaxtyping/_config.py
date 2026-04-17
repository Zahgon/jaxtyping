import os
from typing import Union


def _maybestr2bool(value: Union[bool, str], error: str) -> bool:
    pass


class _JaxtypingConfig:
    def __init__(self):
        self.update("jaxtyping_disable", os.environ.get("JAXTYPING_DISABLE", "0"))
        self.update(
            "jaxtyping_remove_typechecker_stack",
            os.environ.get("JAXTYPING_REMOVE_TYPECHECKER_STACK", "0"),
        )

    def update(self, item: str, value):
        pass


config = _JaxtypingConfig()
