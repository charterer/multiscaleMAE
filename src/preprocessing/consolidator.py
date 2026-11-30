"""Optional conversion of the documented 21-channel images to 24 channels.

This format is distinct from the archived 37-channel manuscript inputs.
Source mappings below are ONE based. Unknown image names and wrong channel
counts are errors; existing outputs are never silently reused or overwritten.
"""
from pathlib import Path
import argparse
import numpy as np
import tifffile

# Define the target channel structure
target_channels = [
    'CD117', 'CD11c', 'CD14', 'CD163', 'CD16', 'CD20', 'CD31', 'CD3', 'CD4', 'CD68', 'CD8a', 'CD94',
    'DNA1', 'FoxP3', 'GFAP', 'HLA-DR', 'MPO', 'Olig2', 'P2PY12', 'Sox2', 'Sox9', 'MeLanA', 'PMEL', 'PanCK'
]

# Define the channel mapping for Glioma and BrM images
glioma_channels = {
    'CD117': 1, 'CD11c': 2, 'CD14': 3, 'CD163': 4, 'CD16': 5, 'CD20': 6, 'CD31': 7, 'CD3': 8, 'CD4': 9,
    'CD68': 10, 'CD8a': 11, 'CD94': 12, 'DNA1': 13, 'FoxP3': 14, 'GFAP': 15, 'HLA-DR': 16, 'MPO': 17,
    'Olig2': 18, 'P2PY12': 19, 'Sox2': 20, 'Sox9': 21
}

brm_channels = {
    'CD117': 1, 'CD11c': 2, 'CD14': 3, 'CD163': 4, 'CD16': 5, 'CD20': 6, 'CD31': 7, 'CD3': 8, 'CD4': 9,
    'CD68': 10, 'CD8a': 11, 'CD94': 12, 'DNA1': 13, 'FoxP3': 14, 'GFAP': 15, 'HLA-DR': 16, 'MPO': 17,
    'MeLanA': 18, 'P2PY12': 19, 'PMEL': 20, 'PanCK': 21
}


def consolidate(image, image_type):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[0] != 21:
        raise ValueError("Expected a 21-channel C,H,W image")
    if image_type not in {"Glioma", "BrM"}:
        raise ValueError("image_type must be Glioma or BrM")
    mapping = glioma_channels if image_type == "Glioma" else brm_channels
    result = np.zeros((len(target_channels), *image.shape[1:]), dtype=image.dtype)
    for index, marker in enumerate(target_channels):
        if marker in mapping:
            result[index] = image[mapping[marker] - 1]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    files = sorted(p for p in args.input_directory.iterdir()
                   if p.suffix.lower() in {".tif", ".tiff"})
    if not files:
        raise ValueError("No TIFF images found")
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for source in files:
        target = args.output_directory / source.name
        if target.exists():
            raise FileExistsError(target)
        kind = next((k for k in ("Glioma", "BrM") if source.name.startswith(k)), None)
        image = consolidate(tifffile.imread(source), kind)
        tifffile.imwrite(target, image, photometric="minisblack", metadata={"axes": "CYX"})
        print(target)


if __name__ == "__main__":
    main()
