"""Minimal registry: group = element, name = variant, Annotated hints link parameters to groups. No Hydra ConfigStore, no hydra_zen."""
from __future__ import annotations
import inspect
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Iterable, get_type_hints
from omegaconf import DictConfig, OmegaConf

@dataclass(frozen=True)
class Group:
    name: str
    default: str | None = None

def link_group(group: str, default: str | None = None, base: Any = Callable):
    """Type hint saying: this parameter is a variant of `group`."""
    return Annotated[base, Group(group, default)]

_PROTOCOLS: dict[type, Group] = {}

def link(group: str, default: str | None = None):
    """Class decorator: parameters hinted with this class are filled by a variant of `group`. Returns the class unchanged."""
    def deco(cls):
        _PROTOCOLS[cls] = Group(group, default)
        return cls
    return deco

@dataclass(frozen=True)
class BaseConfig:
    target: Callable
    partial: bool
    runtime: tuple[str, ...]          # parameters supplied in code, not in YAML

_REG: dict[tuple[str, str], BaseConfig] = {}
_VAR = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)

def _fn(target): return target.__init__ if inspect.isclass(target) else target

def links_of(target: Callable) -> dict[str, Group]:
    return {p: m for p, h in get_type_hints(_fn(target), include_extras=True).items()
            for m in getattr(h, "__metadata__", ()) if isinstance(m, Group)}

def register_config(group: str, name: str | None = None, *, partial: bool = True, exclude: Iterable[str] = ()):
    def deco(target):
        name_ = name or target.__name__
        if (group, name_) in _REG: raise ValueError(f"config '{group}/{name_}' is already registered")
        _REG[(group, name_)] = BaseConfig(target, partial, tuple(exclude))
        return target
    return deco

def expand(spec, group: str, path: str = "") -> dict:
    """{type: x, ...params} -> Hydra {_target_, _partial_, ...}. Unknown / missing keys fail here, not at call time."""
    spec = OmegaConf.to_container(spec, resolve=True) if isinstance(spec, DictConfig) else dict(spec)
    path = f"{path}/{group}"
    if "type" not in spec: raise KeyError(f"{path}: no 'type' given (options: {sorted(n for g, n in _REG if g == group)})")
    name = spec.pop("type")
    if (group, name) not in _REG: raise KeyError(f"{path}: unknown type '{name}' (options: {sorted(n for g, n in _REG if g == group)})")
    e = _REG[(group, name)]; links = links_of(e.target)
    for p, g in links.items():
        if p not in spec and g.default: spec[p] = {"type": g.default}
    params = {p: v for p, v in inspect.signature(e.target).parameters.items() if v.kind not in _VAR and p not in e.runtime}
    unknown = set(spec) - set(params)
    if unknown: raise TypeError(f"{path}={name}: unexpected {sorted(unknown)}; allowed {sorted(params)}")
    missing = [p for p, v in params.items() if v.default is inspect.Parameter.empty and p not in spec]
    if missing: raise TypeError(f"{path}={name}: missing {missing}")
    out = {"_target_": f"{e.target.__module__}.{e.target.__qualname__}", "_partial_": e.partial}
    out.update({k: expand(v, links[k].name, f"{path}={name}") if k in links else v for k, v in spec.items()})
    return out