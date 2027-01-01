# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


def register() -> None:
    """Load task modules for their configuration and environment decorators."""
    from dmcontrol_mxlab.tasks import (  # noqa: F401
        cheetah,
        finger,
        hopper,
        humanoid,
        lqr,
        manipulator,
        point_mass,
        quadruped,
        reacher,
        walker,
    )
