"""Small helpers shared by the Gazebo launch files (no ROS imports)."""
from __future__ import annotations

import ctypes.util
import os
import tempfile


def abs_path(path: str) -> str:
    """User path -> absolute ('' stays ''), so gz-sim finds it from any cwd."""
    return os.path.abspath(os.path.expanduser(path)) if path else ""


def option_elements(text: str, defaults: dict[str, str] | None = None) -> str:
    """'a=1 b=x' (+ defaults, which the text overrides) -> '<a>1</a><b>x</b>'.
    gs_sensors_gz validates the names and values at load."""
    options = dict(defaults or {})
    for pair in text.split():
        name, sep, value = pair.partition("=")
        if not sep or not name.isidentifier():
            raise RuntimeError(f"options: expected name=value, got '{pair}'")
        options[name] = value
    return "".join(f"<{name}>{value}</{name}>" for name, value in options.items())


def fill_template(template: str, fields: dict[str, str], out_name: str) -> str:
    """Replace each '@KEY@' of `fields` in the template file, write the result to
    the temp dir as `out_name` (rewritten each launch), return its path."""
    with open(template) as f:
        text = f.read()
    for key, value in fields.items():
        text = text.replace(f"@{key}@", value)
    path = os.path.join(tempfile.gettempdir(), out_name)
    with open(path, "w") as f:
        f.write(text)
    return path


def gz_env() -> dict[str, str]:
    """Environment for every gz process (gz sim, ros_gz_bridge, create):
    GZ_IP=127.0.0.1 unless already set. Otherwise gz-transport may advertise
    on whichever interface it picks (on a machine with down Docker bridges,
    one of those): /clock then reached `gz topic` but not ros_gz_bridge for
    30 s to minutes (3 of 4 launches; 127.0.0.1: 10 of 11 fine). Set GZ_IP
    yourself for a simulation spread over several machines."""
    return {} if os.environ.get("GZ_IP") else {"GZ_IP": "127.0.0.1"}


def gui_env() -> dict[str, str]:
    """For the Gazebo GUI on a hybrid-graphics laptop: render on the NVIDIA
    GPU (PRIME render offload), not the integrated one. Only when NVIDIA's
    GLX library is installed (the variables break GLX without it) and the
    user hasn't set them."""
    if not ctypes.util.find_library("GLX_nvidia"):
        return {}
    env = {"__NV_PRIME_RENDER_OFFLOAD": "1", "__GLX_VENDOR_LIBRARY_NAME": "nvidia"}
    return {} if any(k in os.environ for k in env) else env
