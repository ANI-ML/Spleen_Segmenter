import zipfile
from pathlib import Path

import pytest

from spleen_segmenter.orthanc import safe_case_id, safe_extract_zip, update_case_groups


def test_safe_case_id_normalizes_and_rejects_empty_values() -> None:
    assert safe_case_id(" dog 01 / venous ") == "dog_01_venous"
    with pytest.raises(ValueError):
        safe_case_id("../")


def test_find_ct_series_skips_patient_level_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    from spleen_segmenter.orthanc import OrthancClient

    client = OrthancClient("https://orthanc.example.org", username="user", password="secret")
    captured: list[dict] = []

    class FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return [
                {
                    "ID": "series-1",
                    "MainDicomTags": {
                        "Modality": "CT",
                        "SeriesDescription": "ABD",
                        "SeriesNumber": "3",
                    },
                    "CountInstances": 12,
                }
            ]

    def fake_request(method, url, **kwargs):
        captured.append(kwargs.get("json") or {})
        return FakeResponse()

    monkeypatch.setattr(client.session, "request", fake_request)
    records = client.find_ct_series({"SpeciesDescription": "CANINE"}, limit=10)

    assert records[0].orthanc_series_id == "series-1"
    assert captured[0]["Query"] == {"Modality": "CT"}


def test_system_info_explains_http_401(monkeypatch: pytest.MonkeyPatch) -> None:
    from spleen_segmenter.orthanc import OrthancClient

    client = OrthancClient("https://orthanc.example.org", username="user", password="secret")

    class FakeResponse:
        status_code = 401
        url = "https://orthanc.example.org/system"

        def raise_for_status(self):
            import requests

            raise requests.HTTPError("401 Unauthorized", response=self)

    monkeypatch.setattr(
        client.session,
        "request",
        lambda *args, **kwargs: FakeResponse(),
    )

    with pytest.raises(PermissionError, match="HTTP 401"):
        client.system_info()


def test_safe_extract_zip_rejects_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../../outside.dcm", b"not dicom")

    with pytest.raises(ValueError, match="Unsafe ZIP"):
        safe_extract_zip(archive_path, tmp_path / "output")

    assert not (tmp_path / "outside.dcm").exists()


def test_case_groups_keep_existing_entries(tmp_path: Path) -> None:
    groups = tmp_path / "case_groups.csv"
    update_case_groups({"case-a": "animal-1"}, groups)
    update_case_groups({"case-a": "animal-9", "case-b": "animal-1"}, groups)
    assert groups.read_text().split() == [
        "case_id,animal_id",
        "case-a,animal-1",
        "case-b,animal-1",
    ]
