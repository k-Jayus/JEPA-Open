"""Locked study definitions. The custom CLI parses a separate list of policies."""

from dataclasses import dataclass

from .common import require

TASKS = ("position", "angle")
ENCODERS = ("raw", "mean", "D", "M", "M+", "V")
METHODS = ("published", "static", "action", "roll", "real3", "plus", "last", "image", "joint")
SHARED = ("static", "action", "published")


@dataclass(frozen=True)
class Policy:
    name: str
    observation: str = "M"
    goal: str = "M"
    readout: str = "roll"
    task: str = "position"
    repeat: bool = False
    second: bool = False

    def __post_init__(self):
        require(self.observation in ENCODERS and self.goal in ENCODERS, "Unknown visual input")
        require(self.readout in METHODS and self.task in TASKS, "Unknown task or readout")
        require(
            isinstance(self.name, str)
            and self.name.isascii()
            and 0 < len(self.name) <= 48
            and all(c.isalnum() or c in "_.+-" for c in self.name),
            "Invalid policy name",
        )
        require(type(self.repeat) is bool and type(self.second) is bool, "Flags must be boolean")


def both(name, obs="M", goal="M", method="roll", second=False):
    if method in SHARED:
        return [Policy(name + ".shared", obs, goal, method, second=second)]
    return [
        Policy(name + "." + tag, obs, goal, method, task, second=second)
        for task, tag in zip(TASKS, ("pos", "ang"))
    ]


def arms(study):
    if study == "matching":
        return [
            Policy(k + ".pos", a, a, h)
            for k, a, h in [
                ("C", "M", "roll"),
                ("F", "M+", "roll"),
                ("X", "M", "plus"),
                ("Y", "M+", "plus"),
            ]
        ]
    if study in ("single", "closed"):
        out = []
        for code, h in zip(
            "ABCDEFGKR",
            ("static", "real3", "roll", "static", "real3", "roll", "action", "last", "joint"),
        ):
            a = "M+" if code in "DEF" else "M"
            out.extend(both(code, a, a, h))
        if study == "closed":
            out += both("P0", "M", "M", "published") + both("P+", "M+", "M+", "published")
        else:
            out += both("O", "M+", "M") + both("T", "M", "M+")
        return out
    if study == "feedback":
        pairs = [
            ("raw", "raw"),
            ("M", "M"),
            ("M+", "M"),
            ("M", "M+"),
            ("M+", "M+"),
            ("V", "M"),
            ("V", "M+"),
            ("D", "D"),
            ("M", "V"),
            ("M+", "V"),
            ("raw", "raw"),
            ("M", "M"),
        ]
        return [
            Policy("R" + str(i + 18), a, b, "published", repeat=i >= 10)
            for i, (a, b) in enumerate(pairs)
        ]
    if study == "retarget":
        return [
            p
            for h in ("roll", "joint")
            for i in (0, 1)
            for p in both(h + str(i), method=h, second=bool(i))
        ]
    if study == "transfer":
        return [
            p
            for a in "DMV"
            for b in "DMV"
            for h in ("roll", "real3", "static")
            for p in both(a + b + "_" + h, a, b, h)
        ]
    if study in ("response", "vit"):
        k = "M" if study == "response" else "V"
        return [
            p
            for h in ("roll", "real3", "static", "action", "joint", "image", "last")
            for p in both(h, k, k, h)
        ]
    if study == "refinement":
        return [
            Policy(name, a, b, "published")
            for name, a, b in [
                ("MM", "M", "M"),
                ("M__real_3", "M", "M+"),
                ("real_3__M", "M+", "M"),
                ("real_3__real_3", "M+", "M+"),
                ("raw", "raw", "raw"),
                ("DD", "D", "D"),
                ("MV", "M", "V"),
                ("VM", "V", "M"),
                ("VV", "V", "V"),
            ]
        ]
    if study == "search":
        return [
            Policy(tag, a, b, "published")
            for tag, a, b in [
                ("raw", "raw", "raw"),
                ("DD", "D", "D"),
                ("MM", "M", "M"),
                ("VV", "V", "V"),
                ("VM", "V", "M"),
                ("MV", "M", "V"),
                ("MEAN", "mean", "mean"),
                ("XV", "M", "V"),
                ("MY", "M", "V"),
                ("obs_swap", "V", "M"),
                ("goal_swap", "V", "M"),
            ]
        ]
    raise ValueError(study)
