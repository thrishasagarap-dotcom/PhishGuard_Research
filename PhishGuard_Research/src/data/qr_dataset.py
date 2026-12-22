from pathlib import Path
import re
from urllib.parse import urlparse
import zipfile

import cv2
import numpy as np
import pandas as pd
import zxingcpp

from src.config import ROOT
from src.models.train import train_all

_HTTP_URL = re.compile(r"https?://[^\s]+", re.IGNORECASE)


def _extract_url(payload: str) -> str | None:
    match = _HTTP_URL.search(payload)
    if not match:
        return None
    value = match.group(0)
    parsed = urlparse(value)
    return value if parsed.hostname else None


def _read_images(
    image_entries,
    read_image,
    label: int,
    source_name: str,
) -> tuple[list[dict], int, int]:
    rows = []
    image_count = 0
    decoded_urls = 0

    if not image_entries:
        raise ValueError(f"No supported QR images found in {source_name}")

    for index, (name, image_data) in enumerate(image_entries, start=1):
        image_count += 1
        image_bytes = np.frombuffer(read_image(name), dtype=np.uint8)
        image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        if image is None:
            continue

        for barcode in zxingcpp.read_barcodes(
            image, formats=zxingcpp.BarcodeFormat.QRCode
        ):
            value = _extract_url(barcode.text)
            if value is None:
                continue
            decoded_urls += 1
            rows.append({"URL": value, "label": label})

        if index % 10000 == 0:
            print(f"{source_name}: scanned {index}/{len(image_entries)} images")

    return rows, image_count, decoded_urls


def _read_archive(archive_path: Path, label: int) -> tuple[list[dict], int, int]:
    with zipfile.ZipFile(archive_path) as archive:
        image_entries = [
            (entry.filename, None)
            for entry in archive.infolist()
            if not entry.is_dir() and entry.filename.lower().endswith(
                (".png", ".jpg", ".jpeg", ".webp", ".bmp")
            )
        ]
        return _read_images(
            image_entries,
            lambda name: archive.read(name),
            label,
            archive_path.name,
        )


def _read_directory(directory: Path, label: int) -> tuple[list[dict], int, int]:
    image_entries = [
        (path, None) for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".webp", ".bmp"
        }
    ]
    return _read_images(
        [(str(path), None) for path, _ in image_entries],
        lambda name: Path(name).read_bytes(),
        label,
        directory.name,
    )


def _read_source(source_path: Path, label: int) -> tuple[list[dict], int, int]:
    if source_path.is_dir():
        return _read_directory(source_path, label)
    if source_path.is_file():
        return _read_archive(source_path, label)
    raise FileNotFoundError(f"QR dataset source not found: {source_path}")


def train_qr_dataset(
    benign_source: Path | str,
    malicious_source: Path | str,
) -> None:
    benign_path = Path(benign_source).expanduser().resolve()
    malicious_path = Path(malicious_source).expanduser().resolve()

    benign_rows, benign_images, benign_decoded = _read_source(benign_path, label=1)
    malicious_rows, malicious_images, malicious_decoded = _read_source(
        malicious_path, label=0
    )
    df = pd.DataFrame(benign_rows + malicious_rows, columns=["URL", "label"])
    if df.empty:
        raise ValueError("No HTTP(S) URLs could be decoded from the QR archives.")

    conflicting_urls = df.groupby("URL")["label"].nunique()
    conflicting_urls = conflicting_urls[conflicting_urls > 1].index
    if len(conflicting_urls):
        df = df[~df["URL"].isin(conflicting_urls)]
    df = df.drop_duplicates(subset=["URL"]).reset_index(drop=True)
    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(
            "Both benign and malicious QR archives must yield decodable HTTP(S) URLs."
        )

    output_path = ROOT / "data" / "processed" / "qr_codes.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(
        f"Found {benign_decoded} benign and {malicious_decoded} malicious "
        f"HTTP(S) QR payloads across {benign_images + malicious_images} images; "
        f"training on {len(df)} unique URLs ({len(conflicting_urls)} "
        f"cross-label conflicts removed)."
    )
    train_all(processed_path=output_path)


if __name__ == "__main__":
    downloads = Path.home() / "Downloads"
    train_qr_dataset(downloads / "benign", downloads / "malicious")
