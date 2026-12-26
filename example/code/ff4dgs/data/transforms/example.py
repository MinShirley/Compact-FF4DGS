"""Replace transformed views while retaining the example's scene and time metadata."""

from ff4dgs.data.types import AnyViews, UnbatchedExample


def replace_example_views(
    example: UnbatchedExample, *, context: AnyViews, target: AnyViews,
) -> UnbatchedExample:
    """Copy metadata unchanged; only the context and target view dictionaries are replaced."""
    return {**example, "context": context, "target": target}
