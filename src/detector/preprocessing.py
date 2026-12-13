import json
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

CLASS_MAP = {
    "car": 0,
    "traffic sign": 1,
    "person": 2,
    "traffic light": 3,
}

def convert_to_grid(target, S, num_classes, image_size):
    grid = torch.zeros(S, S, num_classes + 5)

    H, W = image_size

    #cell_height = H / S
    #cell_width = W / S

    for box, label in zip(target["boxes"], target["labels"]):
        x1, y1, x2, y2 = box

        # compute center of box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        # compute box size
        h = y2 - y1
        w = x2 - x1

        # normalize vals
        cx /= W
        cy /= H
        w /= W
        h /= H

        # 0    0.2   0.4   0.6   0.8   1.0
        # |-----|-----|-----|-----|-----|
        #   c0    c1    c2    c3    c4
        # map mormalized values to grid column and row indices
        cell_x = int(cx * S)
        cell_y = int(cy * S)

        if not (0 <= cell_x < S and 0 <= cell_y < S): # skip boxes w center outside grid
            continue
        if (grid[cell_y, cell_x, 4] == 1): # skip if cell already has object in it
            continue

        grid[cell_y, cell_x, 0:4] = torch.tensor([cx, cy, w, h], dtype=grid.dtype) # store bounding boxes
        grid[cell_y, cell_x, 4] = 1 # flag for oject exists in this cell
        grid[cell_y, cell_x, 5 + int(label)] = 1 # one-hot class label to mark which it belongs to

    return grid

class DetectorDataset(Dataset):

    def __init__(self, image_dir: str, label_json: str, S=10, return_grid=True) -> None:
        self.image_dir = Path(image_dir)

        self.paths = sorted(self.image_dir.glob("*.jpg"))

        self.S = S
        self.return_grid = return_grid

        if (len(self.paths) == 0):
            raise FileNotFoundError(f"No files found in {self.image_dir} ending with .jpg")
        
        with open(label_json) as f:
            data = json.load(f)

        self.annotations = {}
        for item in data:
            self.annotations[item["name"]] = item.get("labels", [])

        self.class_map = CLASS_MAP
        
        # transforms:

    def __len__(self) -> int:
        return len(self.paths)
    
    def __getitem__(self, idx: int):
        img_path = self.paths[idx]
        img_name = img_path.name

        image = Image.open(img_path).convert("RGB")

        labels = self.annotations.get(img_name, [])

        boxes = []
        classes = []

        for obj in labels:
            if "box2d" not in obj:
                continue

            category = obj["category"]

            # skip some categories
            if category not in self.class_map:
                continue

            box = obj["box2d"]

            boxes.append([box["x1"], box["y1"], box["x2"], box["y2"]])

            classes.append(self.class_map[category])

        if len(boxes) == 0:
            boxes = torch.zeros((0,4), dtype=torch.float32)
            classes = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            classes = torch.tensor(classes, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": classes
        }

        if not self.return_grid:
            return image, target

        grid = convert_to_grid(
            target,
            S=self.S,
            num_classes=len(self.class_map),
            image_size=image.size[::-1] # convert (W,H) to (H,W)
        )

        return image, grid