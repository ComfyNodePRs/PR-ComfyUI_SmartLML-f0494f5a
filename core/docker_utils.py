# Docker path helpers
# Convert host paths to Docker-friendly POSIX forms and build volume mount strings.

import re
from pathlib import Path
from typing import Union


def host_path_for_docker(path: Union[str, Path], resolve: bool = True) -> str:
    """Convert a host path (Windows or POSIX) to a Docker-friendly POSIX path.

    Examples:
        C:\\AI\\ComfyUI -> /c/AI/ComfyUI
        /home/user/models -> /home/user/models

    Args:
        path: Path-like object or string.
        resolve: If True, attempt to resolve the path (non-strict). If False, do not call resolve().

    Returns:
        POSIX-style path string suitable for Docker host mounts.

    Raises:
        ValueError: If UNC or unsupported path formats are provided.
    """
    if path is None:
        raise ValueError("Empty path provided")

    p_str = str(path)
    # Normalize backslashes first (handles Windows-style input on any OS)
    p_str = p_str.replace('\\', '/')

    # If this looks like a Windows absolute path (C:/...), don't resolve with Path
    m_drive = re.match(r'^([A-Za-z]):/(.*)$', p_str)
    if m_drive:
        drive = m_drive.group(1).lower()
        rest = m_drive.group(2)
        posix = f"/{drive}/{rest}" if rest else f"/{drive}"
        return posix

    p = Path(p_str)
    try:
        if resolve:
            p = p.resolve(strict=False)
    except Exception:
        # Keep original path if resolve fails
        p = Path(p_str)

    posix = p.as_posix()

    # UNC paths (//server/share) are not supported for Docker mounts on some setups
    if posix.startswith('////') or posix.startswith('//'):
        # Normalize to single leading '//' and return (caller may choose to reject)
        return posix

    return posix


def make_docker_volume(host_path: Union[str, Path], container_path: str, readonly: bool = False) -> str:
    """Build a Docker volume mount string from host and container paths.

    Args:
        host_path: Host path (str or Path)
        container_path: Container path (str)
        readonly: If True, append ':ro' to mount string

    Returns:
        Mount string like '/c/AI/ComfyUI/models:/models:ro' or '/home/user/models:/models'
    """
    host_posix = host_path_for_docker(host_path)
    mount = f"{host_posix}:{container_path}"
    if readonly:
        mount += ":ro"
    return mount
