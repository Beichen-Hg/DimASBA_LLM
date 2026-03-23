"""Simple registry for methods and models."""
_REGISTRY: dict[str, dict] = {}


def register(category: str, name: str):
    def decorator(cls):
        _REGISTRY.setdefault(category, {})[name] = cls
        return cls
    return decorator


def get(category: str, name: str):
    return _REGISTRY[category][name]


def list_registered(category: str) -> list[str]:
    return list(_REGISTRY.get(category, {}).keys())
