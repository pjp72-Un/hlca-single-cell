"""Download the HLCA core h5ad (5.9 GB) into data/hlca/.

Run with `uv run python scripts/download_data.py`. An interrupted download
resumes where it stopped.
"""

import sys
import urllib.request

from tqdm import tqdm

from hlca_sc.data import H5AD_BYTES, H5AD_PATH, H5AD_URL

CHUNK_BYTES = 1 << 20


def download() -> None:
    """Download to a .part file and rename it once the size is right."""
    if H5AD_PATH.exists() and H5AD_PATH.stat().st_size == H5AD_BYTES:
        print(f"Already downloaded: {H5AD_PATH}")
        return

    H5AD_PATH.parent.mkdir(parents=True, exist_ok=True)
    part_path = H5AD_PATH.with_name(H5AD_PATH.name + ".part")
    done = part_path.stat().st_size if part_path.exists() else 0

    if done < H5AD_BYTES:
        request = urllib.request.Request(H5AD_URL, headers={"Range": f"bytes={done}-"})
        with urllib.request.urlopen(request) as response:
            if done and response.status != 206:
                done = 0  # server ignored the Range header, start over
            mode = "ab" if done else "wb"
            with (
                open(part_path, mode) as file,
                tqdm(
                    total=H5AD_BYTES,
                    initial=done,
                    unit="B",
                    unit_scale=True,
                    mininterval=5,
                ) as bar,
            ):
                while chunk := response.read(CHUNK_BYTES):
                    file.write(chunk)
                    bar.update(len(chunk))

    size = part_path.stat().st_size
    if size != H5AD_BYTES:
        sys.exit(f"Got {size:,} bytes, expected {H5AD_BYTES:,}. Run again to resume.")
    part_path.replace(H5AD_PATH)
    print(f"Saved {H5AD_PATH}")


if __name__ == "__main__":
    download()
