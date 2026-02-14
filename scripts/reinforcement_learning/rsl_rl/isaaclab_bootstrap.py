# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bootstrap module to set up isaaclab paths for pip-installed isaaclab 2.1.0.

This module should be imported BEFORE any other isaaclab imports.
It adds the bundled isaaclab source directories to sys.path.

Usage:
    import isaaclab_bootstrap  # noqa: F401 - must be first isaaclab-related import
    from isaaclab.app import AppLauncher
    ...
"""

import os
import sys


def _setup_isaaclab_paths():
    """Set up Python paths for bundled isaaclab subpackages.

    The pip-installed isaaclab 2.1.0 package bundles source code in:
        site-packages/isaaclab/source/
            isaaclab/
            isaaclab_tasks/
            isaaclab_assets/
            isaaclab_rl/
            isaaclab_mimic/

    These need to be added to sys.path for imports to work.
    """
    # Find isaaclab package location without fully importing it
    # This avoids triggering the bootstrap prematurely
    for path in sys.path:
        isaaclab_init = os.path.join(path, "isaaclab", "__init__.py")
        if os.path.exists(isaaclab_init):
            isaaclab_pkg_path = os.path.join(path, "isaaclab")
            break
    else:
        # Fall back to importing to find the path
        import isaaclab as _isaaclab_module
        isaaclab_pkg_path = os.path.dirname(_isaaclab_module.__file__)

    # Add source subdirectories to path
    source_path = os.path.join(isaaclab_pkg_path, "source")
    if os.path.isdir(source_path):
        subpackages = ["isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl", "isaaclab_mimic"]
        for subpkg in subpackages:
            subpkg_path = os.path.join(source_path, subpkg)
            if os.path.isdir(subpkg_path) and subpkg_path not in sys.path:
                sys.path.insert(0, subpkg_path)


# Run setup on import
_setup_isaaclab_paths()
