"""LesionAgent in napari: the visits side by side, the agent's log, the lesion table, the RECIST report and the
agent's questions to you. Start it with `lesionagent napari --images bl.nii.gz fu1.nii.gz --days 0 63`, or open
"LesionAgent" in napari's Plugins menu.
"""

__all__ = ["LesionAgentApp", "launch"]


def __getattr__(name: str):  # on first use: the tool process (remote.py) is part of this package and needs no window
    if name in __all__:
        from . import app

        return getattr(app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
