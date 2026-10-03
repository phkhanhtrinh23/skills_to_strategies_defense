from pathlib import Path


def test_publishable_files_do_not_contain_private_absolute_paths():
    root = Path(__file__).parents[1]
    needles = ("/" + "Users/", "\\" + "Users\\", "Dropbox" + "/thesis")
    suffixes = {".py", ".md", ".yaml", ".toml", ".txt"}
    for path in root.rglob("*"):
        excluded = {".git", ".venv", "build", "dist"}
        if path.is_file() and path.suffix in suffixes and not excluded.intersection(path.parts):
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert not any(needle in text for needle in needles), f"private path in {path}"
