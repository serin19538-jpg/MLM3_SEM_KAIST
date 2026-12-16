import pytest

from sem3d import colab


def test_main_is_refused():
    with pytest.raises(ValueError):
        colab.start_branch("main")


def test_reload_keeps_package_importable():
    colab.reload()
    import sem3d.focus  # noqa: F401
