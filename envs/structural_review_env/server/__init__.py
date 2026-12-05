# SPDX-License-Identifier: BSD-3-Clause

"""Server-side components for the structural review environment."""


def __getattr__(name):
    if name == "StructuralReviewEnvironment":
        from .structural_review_environment import StructuralReviewEnvironment

        return StructuralReviewEnvironment
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["StructuralReviewEnvironment"]
