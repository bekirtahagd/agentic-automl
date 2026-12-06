"""Agent-written model code (`build_model(params)` and/or `prepare(X)`), kept picklable.

The source is executed as a module registered in `sys.modules` under a name derived from its
hash, so estimators defined in it can be pickled by reference; unpickling re-executes it.
No sandbox (explicit non-goal): the code is only run in try/except and validated by the caller.
"""

from __future__ import annotations

import hashlib
import sys
import types
from typing import Any


class CustomCode:
    def __init__(self, source: str):
        self.source = source
        self.module_name = "agentic_automl_custom_" + hashlib.sha1(source.encode()).hexdigest()[:12]
        self._load()

    def _load(self) -> None:
        mod = sys.modules.get(self.module_name)
        if mod is None:
            mod = types.ModuleType(self.module_name)
            sys.modules[self.module_name] = mod
            try:
                exec(compile(self.source, f"<{self.module_name}>", "exec"), mod.__dict__)
            except Exception:
                del sys.modules[self.module_name]
                raise
        self.module = mod

    @property
    def build_model(self) -> Any:
        return getattr(self.module, "build_model", None)

    @property
    def has_prepare(self) -> bool:
        return callable(getattr(self.module, "prepare", None))

    def __call__(self, X: Any) -> Any:  # acts as prepare(X)
        fn = getattr(self.module, "prepare", None)
        return fn(X.copy()) if fn else X

    def __getstate__(self) -> dict[str, Any]:
        return {"source": self.source, "module_name": self.module_name}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.source, self.module_name = state["source"], state["module_name"]
        self._load()
