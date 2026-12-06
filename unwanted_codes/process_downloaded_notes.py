"""
Processor for Downloaded Dual-Sided Currency Images.
Automatically splits combined Front + Back images into individual,
cleanly cropped banknote images and integrates them into the project dataset and test suite.
"""

import os
import shutil
import cv2
import numpy as np

def clean_crop(sub_img, bg_is_white):
    """Crops background padding around the note."""
    gray = cv2.cvtColor(sub_img, cv2.COLOR_BGR2GRAY)
    if bg_is_white:
        mask = (gray < 240).astype(np.uint8) * 255
    else:
        mask = (gray > 25).astype(np.uint8) * 255

    pts = np.argwhere(mask > 0)
    if len(pts) == 0:
        return sub_img

    y_min, x_min = pts.min(axis=0)
    y_max, x_max = pts.max(axis=0)

    # Add 4px border margin if within bounds
    h, w = sub_img.shape[:2]
    y1 = max(0, y_min - 2)
    y2 = min(h, y_max + 3)
    x1 = max(0, x_min - 2)
    x2 = min(w, x_max + 3)

    return sub_img[y1:y2, x1:x2]


def process_downloaded_currency(input_dir="downloaded_raw", output_dir="dataset/downloaded_processed"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("test_images", exist_ok=True)

    denominations = ["10", "20", "50", "100", "200", "500"]
    processed_records = []

    print("\n" + "=" * 70)
    print("      PROCESSING DOWNLOADED DUAL-SIDED CURRENCY IMAGES")
    print("=" * 70)

    for denom in denominations:
        file_candidates = [
            os.path.join(input_dir, f"{denom}.jpg"),
            os.path.join(input_dir, f"{denom}.jpeg"),
            os.path.join(input_dir, f"{denom}.png"),
        ]

        src_path = None
        for cand in file_candidates:
            if os.path.exists(cand):
                src_path = cand
                break

        if not src_path:
            print(f"[SKIP] No downloaded image found for Rs.{denom}")
            continue

        img = cv2.imread(src_path)
        if img is None:
            print(f"[ERROR] Could not decode image at {src_path}")
            continue

        h, w = img.shape[:2]
        # Detect background color using corner pixels
        corners = np.concatenate([img[0:8, 0:8].flatten(), img[0:8, -8:].flatten(),
                                  img[-8:, 0:8].flatten(), img[-8:, -8:].flatten()])
        is_white = bool(np.mean(corners) > 128)

        # Split into Top (Front) and Bottom (Back)
        mid_y = h // 2
        top_raw = img[0:mid_y, :]
        bot_raw = img[mid_y:, :]

        front_img = clean_crop(top_raw, is_white)
        back_img = clean_crop(bot_raw, is_white)

        # Save to output_dir
        front_filename = f"{denom}_front.jpg"
        back_filename = f"{denom}_back.jpg"

        front_path = os.path.join(output_dir, front_filename)
        back_path = os.path.join(output_dir, back_filename)

        cv2.imwrite(front_path, front_img)
        cv2.imwrite(back_path, back_img)

        # Copy to dataset/genuine/<denom>/
        target_genuine_dir = os.path.join("dataset", "genuine", denom)
        os.makedirs(target_genuine_dir, exist_ok=True)
        shutil.copy2(front_path, os.path.join(target_genuine_dir, f"downloaded_{denom}_front.jpg"))
        shutil.copy2(back_path, os.path.join(target_genuine_dir, f"downloaded_{denom}_back.jpg"))

        # Copy to test_images/
        shutil.copy2(front_path, os.path.join("test_images", f"downloaded_{denom}_front.jpg"))
        shutil.copy2(back_path, os.path.join("test_images", f"downloaded_{denom}_back.jpg"))

        fh, fw = front_img.shape[:2]
        bh, bw = back_img.shape[:2]

        print(f"[OK] Rs.{denom:<3}: Split successfully!")
        print(f"      - Front: {fw}x{fh} (aspect {fw/fh:.2f}) -> Saved to dataset/genuine/{denom}/ and test_images/")
        print(f"      - Back:  {bw}x{bh} (aspect {bw/bh:.2f}) -> Saved to dataset/genuine/{denom}/ and test_images/")

        processed_records.append((denom, front_path, back_path))

    print("=" * 70)
    print(f"[COMPLETE] Successfully processed {len(processed_records)} currency denominations (12 note images total)!\n")
    return processed_records


if __name__ == "__main__":
    process_downloaded_currency()
