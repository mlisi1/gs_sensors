"""Small helpers shared by the Gazebo launch files (no ROS imports)."""
from __future__ import annotations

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
