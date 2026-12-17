"""Download the Hotel Booking Demand dataset via Kaggle CLI or verify local presence."""

from pathlib import Path
import subprocess
import sys

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "hotel_bookings.csv"
KAGGLE_DATASET = "jessemostipak/hotel-booking-demand"


def main() -> int:
    """Ensure hotel_bookings.csv exists in data/raw/."""
    if RAW_PATH.exists():
        print(f"Dataset already exists at {RAW_PATH} ({RAW_PATH.stat().st_size / 1e6:.2f} MB)")
        return 0

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {KAGGLE_DATASET} into {RAW_PATH.parent}...")
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(RAW_PATH.parent), "--unzip"],
            check=True,
        )
    except FileNotFoundError:
        print("Error: Kaggle CLI not found. Install with `pip install kaggle` and configure ~/.kaggle/kaggle.json.")
        return 1
    except subprocess.CalledProcessError as exc:
        print(f"Kaggle download failed: {exc}")
        return 1

    if not RAW_PATH.exists():
        print(f"Download completed, but {RAW_PATH.name} was not found in {RAW_PATH.parent}.")
        return 1

    print(f"Successfully downloaded {RAW_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

