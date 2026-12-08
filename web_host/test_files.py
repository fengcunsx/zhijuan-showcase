"""Exercise the file tree against a disposable author workspace."""

import pytest

from web_host.files import WorkspaceFiles


def test_workspace_files_list_and_read_supported_author_files(tmp_path):
    (tmp_path / "chapters" / "vol001").mkdir(parents=True)
    (tmp_path / "chapters" / "vol001" / "0001.md").write_text("# 第一章\n正文", encoding="utf-8")
    (tmp_path / "outline.md").write_text("# 大纲", encoding="utf-8")
    for directory in (".git", ".novelagi", "extracts", "corrections"):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "secret.md").write_text("private", encoding="utf-8")
    (tmp_path / ".env").write_text("FAKE_KEY=test", encoding="utf-8")

    browser = WorkspaceFiles(tmp_path)
    assert [item["name"] for item in browser.entries()["entries"]] == ["chapters", "outline.md"]
    assert [item["path"] for item in browser.entries(query="0001")["entries"]] == ["chapters/vol001/0001.md"]
    assert browser.entries("chapters")["entries"][0]["kind"] == "directory"
    assert browser.read("chapters/vol001/0001.md")["text"] == "# 第一章\n正文"
    for path in (".env", ".git/secret.md", ".novelagi/secret.md", "extracts/secret.md",
                 "../outline.md", "chapters/../outline.md", "chapters//vol001/0001.md", "C:/outline.md"):
        with pytest.raises(FileNotFoundError):
            browser.read(path)
