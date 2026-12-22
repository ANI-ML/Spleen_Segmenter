from dataclasses import replace

from spleen_segmenter.config import Settings


def test_printing_settings_never_shows_the_login(tmp_path) -> None:
    settings = replace(
        Settings.from_env(tmp_path), orthanc_username="vet-user", orthanc_password="hunter2"
    )
    assert "hunter2" not in repr(settings) and "vet-user" not in repr(settings)


def test_folders_come_from_the_environment(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CT_NIFTI_DIR", "elsewhere/ct")
    monkeypatch.setenv("RADIOLOGIST_SOURCE_DIR", "")
    settings = Settings.from_env(tmp_path)
    assert settings.ct_dir == tmp_path.resolve() / "elsewhere/ct"
    assert settings.radiologist_source_dir is None
