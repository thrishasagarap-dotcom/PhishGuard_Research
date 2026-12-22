import zipfile

import cv2

from src.data.qr_dataset import _extract_url, _read_archive, _read_directory


def _encoded_qr(value):
    qr = cv2.QRCodeEncoder_create().encode(value)
    encoded, image = cv2.imencode(".png", qr)
    assert encoded
    return image.tobytes()


def test_read_archive_extracts_only_http_urls(tmp_path):
    archive_path = tmp_path / "benign.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("benign/site.png", _encoded_qr("https://example.com/"))
        archive.writestr("benign/text.png", _encoded_qr("not a URL"))
        archive.writestr("benign/readme.txt", "not an image")

    rows, image_count, decoded_urls = _read_archive(archive_path, label=1)

    assert rows == [{"URL": "https://example.com/", "label": 1}]
    assert image_count == 2
    assert decoded_urls == 1


def test_read_directory_extracts_http_urls_recursively(tmp_path):
    image_dir = tmp_path / "benign"
    nested_dir = image_dir / "nested"
    nested_dir.mkdir(parents=True)
    (nested_dir / "site.png").write_bytes(_encoded_qr("https://example.com/"))
    (nested_dir / "text.png").write_bytes(_encoded_qr("not a URL"))
    (nested_dir / "readme.txt").write_text("not an image")

    rows, image_count, decoded_urls = _read_directory(image_dir, label=1)

    assert rows == [{"URL": "https://example.com/", "label": 1}]
    assert image_count == 2
    assert decoded_urls == 1


def test_extract_url_from_series_formatted_qr_payload():
    payload = "316254    http://example.com/path\nName: url, dtype: object"

    assert _extract_url(payload) == "http://example.com/path"
