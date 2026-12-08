"""Reading a case and writing a result as JSON files on this machine."""

from underwriting import storage

CASE = {"case_id": "APP-1003", "intake": {"age": 21}, "enrichment": {"record_found": True}}


def test_local_json_round_trips(tmp_path):
    path = str(tmp_path / "APP-1003.json")

    storage.write_json(path, CASE)

    assert storage.read_json(path) == CASE


def test_write_json_creates_missing_local_folders(tmp_path):
    path = tmp_path / "output" / "APP-1003.json"

    storage.write_json(str(path), CASE)

    assert path.exists()
