"""Theory application and theory extension on an ordinal scale."""

__version__ = "2.0.0"
__all__ = ["TheoryScorer"]


def __getattr__(name):
    if name == "TheoryScorer":
        from .inference.scorer import TheoryScorer

        return TheoryScorer
    raise AttributeError(name)
