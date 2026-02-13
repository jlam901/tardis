import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms


def load_output_with_scores(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    pixels = data[:, :-2]
    scores = data[:, -2]
    return pixels, scores


def build_label_lookup(data_dir, download):
    dataset = datasets.FashionMNIST(
        root=data_dir, download=download, train=True, transform=transforms.ToTensor()
    )
    images = dataset.data.numpy()
    labels = dataset.targets.numpy()

    lookup = {}
    for img, label in zip(images, labels):
        key = img.tobytes()
        if key not in lookup:
            lookup[key] = int(label)
    return lookup


def labels_for_pixels(pixels, lookup):
    img_uint8 = np.rint(pixels * 255.0).astype(np.uint8).reshape(-1, 28, 28)
    labels = []
    for img in img_uint8:
        labels.append(lookup.get(img.tobytes(), -1))
    return np.array(labels)


def plot_per_class_extremes(pixels, scores, labels, n_ext, out_path):
    classes = np.arange(10)
    cols = n_ext * 2
    fig, ax = plt.subplots(len(classes), cols, figsize=(0.8 * cols, 0.8 * len(classes)))
    if len(classes) == 1:
        ax = np.array([ax])

    for row, cls in enumerate(classes):
        inds = np.where(labels == cls)[0]
        if inds.size == 0:
            for col in range(cols):
                ax[row, col].axis("off")
            ax[row, 0].set_ylabel(str(cls), rotation=0, labelpad=20, fontsize=10)
            continue

        cls_scores = scores[inds]
        order = np.argsort(cls_scores)
        low_inds = inds[order[:n_ext]]
        high_inds = inds[order[-n_ext:]]

        for j, idx in enumerate(low_inds):
            img = pixels[idx].reshape(28, 28)
            ax[row, j].imshow(img, cmap="gray")
            ax[row, j].set_title(f"{scores[idx]:.3f}", fontsize=6)
            ax[row, j].axis("off")

        for j, idx in enumerate(high_inds):
            img = pixels[idx].reshape(28, 28)
            ax[row, j + n_ext].imshow(img, cmap="gray")
            ax[row, j + n_ext].set_title(f"{scores[idx]:.3f}", fontsize=6)
            ax[row, j + n_ext].axis("off")

        ax[row, 0].set_ylabel(str(cls), rotation=0, labelpad=20, fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot FashionMNIST extremes per class.")
    parser.add_argument(
        "--input",
        default="FashionMNIST.txt",
        help="Input FashionMNIST CSV from TARDIS.",
    )
    parser.add_argument("--n-ext", type=int, default=5, help="Extremes per class.")
    parser.add_argument("--data-dir", default="../data", help="Torchvision data dir.")
    parser.add_argument("--download", action="store_true", help="Download FashionMNIST if needed.")
    parser.add_argument("--out", default="results/FashionMNIST_result_hades.png")
    args = parser.parse_args()

    pixels, scores = load_output_with_scores(args.input)
    lookup = build_label_lookup(args.data_dir, args.download)
    labels = labels_for_pixels(pixels, lookup)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plot_per_class_extremes(pixels, scores, labels, args.n_ext, args.out)


if __name__ == "__main__":
    main()
