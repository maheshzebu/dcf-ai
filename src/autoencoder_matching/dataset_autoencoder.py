import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class SegDataset(Dataset):

    def __init__(self, root_dir, search_pad=40):

        self.search_pad = search_pad

        self.image_dir = os.path.join(root_dir, "images")
        self.label_dir = os.path.join(root_dir, "labels")
        self.target_dir = os.path.join(root_dir, "targets")

        self.transform_patch = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.transform_label = transforms.Resize((112, 112))

        def numeric_key(x):
            return int(os.path.splitext(x)[0].split("_")[-1])

        self.image_paths = sorted(
            [os.path.join(self.image_dir, f) for f in os.listdir(self.image_dir)],
            key=lambda x: numeric_key(os.path.basename(x))
        )

        label_files = sorted(os.listdir(self.label_dir), key=numeric_key)

        self.bboxes = []
        for lf in label_files:
            with open(os.path.join(self.label_dir, lf), "r") as f:
                text = f.readline().strip()
                _, x, y, w, h = map(float, text.split())
                self.bboxes.append([int(x), int(y), int(w), int(h)])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):

        image_path = self.image_paths[idx]
        image_name = os.path.basename(image_path)

        target_path = os.path.join(self.target_dir, image_name)

        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(target_path, cv2.IMREAD_GRAYSCALE)

        x, y, w, h = self.bboxes[idx]
        H, W = image.shape[:2]

        # template
        gt_patch = image[y:y+h, x:x+w]

        # search region
        pad = self.search_pad

        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(W, x + w + pad)
        y2 = min(H, y + h + pad)

        search_patch = image[y1:y2, x1:x2]

        # mask already corresponds to search region
        target_patch = mask

        gt_patch = torch.from_numpy(gt_patch).permute(2, 0, 1).float() / 255.0
        search_patch = torch.from_numpy(search_patch).permute(2, 0, 1).float() / 255.0
        target_patch = torch.from_numpy(target_patch).unsqueeze(0).float() / 255.0

        gt_patch = self.transform_patch(gt_patch)
        search_patch = self.transform_patch(search_patch)
        target_patch = self.transform_label(target_patch)

        return gt_patch, search_patch, target_patch


if __name__ == "__main__":

    dataset = SegDataset(
        "/media/system/ZERBUIS_EXT_STOR/dcf-ai/datasets/segment_dataset/test"
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=4
    )

    for batch in loader:

        gt_patch, search_patch, mask = batch

        print("template:", gt_patch.shape)
        print("search:", search_patch.shape)
        print("mask:", mask.shape)

        break