from pathlib import Path


def test_package_skeleton_exists():
    root = Path(__file__).resolve().parents[1]
    assert (root / "src" / "rl_gadget_search").is_dir()
    assert (root / "tests").is_dir()
    assert (root / "scripts").is_dir()
