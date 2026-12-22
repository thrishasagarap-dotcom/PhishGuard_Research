import argparse
from pathlib import Path

from src.logging_config import setup_logging

COMMANDS = {
    "audit":       ("src.data.audit", "audit"),
    "validate":    ("src.data.validate", "load_and_validate"),
    "train":       ("src.models.train", "train_all"),
    "train-qr":    ("src.data.qr_dataset", "train_qr_dataset"),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=COMMANDS.keys())
    parser.add_argument(
        "--benign-data",
        "--benign-zip",
        dest="benign_data",
        default=str(Path.home() / "Downloads" / "benign"),
        help="Folder of QR images or a ZIP archive",
    )
    parser.add_argument(
        "--malicious-data",
        "--malicious-zip",
        dest="malicious_data",
        default=str(Path.home() / "Downloads" / "malicious"),
        help="Folder of QR images or a ZIP archive",
    )
    args = parser.parse_args()
    setup_logging()
    mod, fn = COMMANDS[args.stage]
    import importlib
    command = getattr(importlib.import_module(mod), fn)
    if args.stage == "train-qr":
        command(args.benign_data, args.malicious_data)
    else:
        command()