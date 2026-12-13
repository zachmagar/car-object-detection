import hydra
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from omegaconf import DictConfig, OmegaConf
import os
import random

from detector.preprocessing import DetectorDataset

@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:

    print("Config:\n" + OmegaConf.to_yaml(cfg))

    dataset = DetectorDataset(
        image_dir=cfg.dataset.train_image_dir,
        label_json=os.path.join(cfg.dataset.labels_dir, "bdd100k_labels_images_train.json"),
        return_grid=False
    )

    value = random.randrange(len(dataset))
    image, target = dataset[value]

    print("image:", image.size)
    print("target", target)

    fig, ax = plt.subplots(1)
    ax.imshow(image)

    for box in target["boxes"]:
        x1, y1, x2, y2 = box
        rect = patches.Rectangle(
            (x1, y1), # tl corner
            x2 - x1, # width
            y2 - y1, # height
            linewidth = 2,
            edgecolor = 'r',
            facecolor = 'none'
        )
        ax.add_patch(rect)

    plt.show()

if __name__ == "__main__":
    main()