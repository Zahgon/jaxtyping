# Copyright (c) 2022 Google LLC
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import threading
from typing import Any, Optional

from ._errors import AnnotationError


_shape_storage = threading.local()


def _has_shape_memo():
    pass


def get_shape_memo():
    pass


def set_shape_memo(single_memo, variadic_memo, pytree_memo, arg_memo) -> None:
    pass


def push_shape_memo(arguments: dict[str, Any]):
    pass


def pop_shape_memo() -> None:
    pass


def shape_str(memos) -> str:
    """Gives debug information on the current state of jaxtyping's internal memos.
    Used in type-checking error messages.

    **Arguments:**

    - `memos`: as returned by `get_shape_memo` or `push_shape_memo`.
    """
    pass


def print_bindings():
    """Prints the values of the current jaxtyping axis bindings. Intended for debugging.

    For example, this can be used to find the values bound to `foo` and `bar` in

    ```python
    @jaxtyped(typechecker=...)
    def f(x: Float[jax.Array, "foo bar"]):
        print_bindings()
        ...
    ```

    noting that these values are bound during runtime typechecking, so that the
    [`jaxtyping.jaxtyped`][] decorator is required.

    **Arguments:**

    Nothing.

    **Returns:**

    Nothing.
    """
    pass


_treepath_storage = threading.local()


def clear_treepath_memo() -> None:
    pass


def set_treepath_memo(index: Optional[int], structure: str) -> None:
    pass


def get_treepath_memo() -> str:
    pass


_treeflatten_storage = threading.local()


def clear_treeflatten_memo() -> None:
    pass


def set_treeflatten_memo():
    pass


def get_treeflatten_memo():
    pass
