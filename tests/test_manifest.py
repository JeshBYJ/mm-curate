import json

from mmcurate.io.manifest import read_jsonl, write_jsonl, count_lines


def test_roundtrip(tmp_path):
    rows = [{"id": i, "text": f"row {i}"} for i in range(10)]
    path = tmp_path / "m.jsonl"
    n = write_jsonl(path, rows)
    assert n == 10
    assert count_lines(path) == 10
    loaded = list(read_jsonl(path))
    assert loaded == rows


def test_reader_skips_blank(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text(
        json.dumps({"id": 1}) + "\n"
        + "\n"
        + json.dumps({"id": 2}) + "\n"
    )
    rows = list(read_jsonl(path))
    assert len(rows) == 2
