"""Physical keys are deployment settings, independent of learned actions."""

from dataclasses import asdict, dataclass, fields

from .win32_backend import virtual_key


@dataclass(frozen=True, slots=True)
class CombatBindings:
    left: str = "LEFT"
    right: str = "RIGHT"
    up: str = "UP"
    down: str = "DOWN"
    jump: str = "Z"
    attack: str = "X"
    dash: str = "C"
    focus: str = "A"
    reserved: tuple[str, ...] = ("F8", "F9", "F10", "ESC")

    def __post_init__(self):
        def normalize(key):
            if not isinstance(key, str) or not key.strip():
                raise ValueError("invalid key")
            return key.strip().upper()

        if not isinstance(self.reserved, (list, tuple, set, frozenset)):
            raise TypeError("invalid reserved keys")
        object.__setattr__(
            self, "reserved", tuple(sorted({normalize(k) for k in self.reserved}))
        )
        for f in fields(self):
            if f.name != "reserved":
                object.__setattr__(self, f.name, normalize(getattr(self, f.name)))
        self.allowed_keys()

    def active_mapping(self, *, enable_dash=False, enable_focus=False):
        names = ["left", "right", "up", "down", "jump", "attack"]
        if enable_dash:
            names.append("dash")
        if enable_focus:
            names.append("focus")
        mapping = {name.upper(): getattr(self, name) for name in names}
        used = {virtual_key(k) for k in self.reserved}
        for key in mapping.values():
            code = virtual_key(key)
            if code in used:
                raise ValueError(f"duplicate or reserved key {key}")
            used.add(code)
        return mapping

    def allowed_keys(self, **abilities):
        return tuple(self.active_mapping(**abilities).values())

    def mutex_key_groups(self):
        return ((self.left, self.right), (self.up, self.down))

    def resolve_logical_to_physical(self, key, **abilities):
        return self.active_mapping(**abilities)[key.upper()]

    def resolve_physical_to_logical(self, key, **abilities):
        return {v: k for k, v in self.active_mapping(**abilities).items()}[key.upper()]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) - {f.name for f in fields(cls)}:
            raise ValueError("invalid bindings")
        return cls(**data)


DEFAULT_BINDINGS = CombatBindings()
