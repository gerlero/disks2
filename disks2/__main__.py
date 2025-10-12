import warnings
from pathlib import Path

import cv2
import cyclopts
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from . import find_disks, perspective_crop

app = cyclopts.App()


@app.command
async def detect(imgs: list[Path], /) -> None:
    for path in imgs:
        img = cv2.imread(str(path))
        if img is None:
            if not path.exists():
                raise FileNotFoundError(path)
            msg = f"Could not read image: {path}"
            raise ValueError(msg)

        plt.figure()

        try:
            img = perspective_crop(img)
            disks = find_disks(img)
        except ValueError as e:
            msg = f"Error processing {path}: {e}"
            warnings.warn(msg, UserWarning, stacklevel=2)
            continue

        for i, (x, y, r) in enumerate(disks, start=1):
            cv2.circle(img, (round(x), round(y)), round(r), (0, 255, 0), 2)
            cv2.circle(img, (round(x), round(y)), 2, (0, 0, 255), 2)
            cv2.putText(
                img,
                str(i),
                (round(x + r + 10), round(y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.imshow(img)
        plt.title(path.name)
        plt.axis("off")

    plt.show()


@app.command
async def process(imgs: list[Path], /, *, output: Path = Path("output.xlsx")) -> None:
    rows = []
    for path in imgs:
        img = cv2.imread(str(path))
        if img is None:
            if not path.exists():
                raise FileNotFoundError(path)
            msg = f"Could not read image: {path}"
            raise ValueError(msg)

        try:
            img = perspective_crop(img)
            disks = find_disks(img)
        except ValueError as e:
            msg = f"Error processing {path}: {e}"
            warnings.warn(msg, UserWarning, stacklevel=2)
            continue

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for i, (x, y, r) in enumerate(disks, start=1):
            disk_img = img[round(y - r) : round(y + r), round(x - r) : round(x + r)]
            mask = cv2.circle(
                np.zeros(disk_img.shape[:2], dtype=np.uint8),
                (round(r), round(r)),
                round(r),
                1,
                -1,
            )
            disk_img = np.where(mask[:, :, None] == 1, disk_img, np.nan)

            means = np.nanmean(disk_img, axis=(0, 1))
            stds = np.nanstd(disk_img, axis=(0, 1))
            medians = np.nanmedian(disk_img, axis=(0, 1))

            disk_hsv = hsv[round(y - r) : round(y + r), round(x - r) : round(x + r)]
            disk_hsv = np.where(mask[:, :, None] == 1, disk_hsv, np.nan)

            means_hsv = np.nanmean(disk_hsv, axis=(0, 1))
            stds_hsv = np.nanstd(disk_hsv, axis=(0, 1))
            medians_hsv = np.nanmedian(disk_hsv, axis=(0, 1))

            rows.append(
                {
                    "File": path.name,
                    "Disk": i,
                    "R (mean)": means[2],
                    "G (mean)": means[1],
                    "B (mean)": means[0],
                    "R (median)": medians[2],
                    "G (median)": medians[1],
                    "B (median)": medians[0],
                    "R (std)": stds[2],
                    "G (std)": stds[1],
                    "B (std)": stds[0],
                    "H (mean)": means_hsv[0],
                    "S (mean)": means_hsv[1],
                    "V (mean)": means_hsv[2],
                    "H (median)": medians_hsv[0],
                    "S (median)": medians_hsv[1],
                    "V (median)": medians_hsv[2],
                    "H (std)": stds_hsv[0],
                    "S (std)": stds_hsv[1],
                    "V (std)": stds_hsv[2],
                }
            )

    df = pl.DataFrame(rows)
    if output.suffix != ".xlsx":
        msg = "Output file must have .xlsx extension."
        raise ValueError(msg)
    df.write_excel(output)
    print(f"Wrote results to {output}")


if __name__ == "__main__":
    app()
