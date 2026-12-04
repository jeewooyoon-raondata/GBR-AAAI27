"""Tiny retriever registry so new retrievers plug in by name.

Usage:
    from src.common.registry import register, build_retriever

    @register("proprag")
    class PropRAGRetriever(BaseRetriever):
        ...

    retriever = build_retriever("proprag", config, ...)
"""
from __future__ import annotations

_REGISTRY: dict[str, type] = {}


def register(name: str):
    def deco(cls):
        _REGISTRY[name] = cls
        return cls
    return deco


def build_retriever(name: str, *args, **kwargs):
    if name not in _REGISTRY:
        raise KeyError(f"retriever {name!r} not registered; have {list(_REGISTRY)}")
    return _REGISTRY[name](*args, **kwargs)


def available() -> list[str]:
    return list(_REGISTRY)
