"""Environment factory."""
from rl.fake_env import FakeSignalEnv


def make_env(name: str, variant: str = "traffic", **kwargs):
    if name == "fake":
        return FakeSignalEnv(**kwargs)
    if name == "sumo":
        from rl.sumo_env import SumoSignalEnv      # needs SUMO / TraCI
        return SumoSignalEnv(variant=variant, **kwargs)
    raise ValueError(f"unknown env {name!r}")
