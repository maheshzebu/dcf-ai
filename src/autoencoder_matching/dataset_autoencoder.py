import os
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation


class SegDataset(Dataset):
    def __init__(self, root_dir, search_pad=20, device="cuda"):
        """
        root_dir/
            images/
                image_0.png
                image_1.png
            labels/
                label_0.txt   # 0 x y w h
        """

        super().__init__()

        self.device = device
        self.search_pad = search_pad

        self.image_dir = os.path.join(root_dir, "images")
        self.label_dir = os.path.join(root_dir, "labels")

        # ensure consistent sizes for batching
        self.transform_patch = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.transform_label = transforms.Resize((112, 112))

        self.image_paths = sorted([
            os.path.join(self.image_dir, f)
            for f in os.listdir(self.image_dir)
        ])

        label_files = sorted(os.listdir(self.label_dir))

        self.bboxes = []
        for lf in label_files:
            with open(os.path.join(self.label_dir, lf), "r") as f:
                text = f.readline().strip()
                _, x, y, w, h = map(float, text.split())
                self.bboxes.append([int(x), int(y), int(w), int(h)])

        # CLIPSeg
        self.processor = CLIPSegProcessor.from_pretrained(
            "CIDAS/clipseg-rd64-refined"
        )

        self.model = CLIPSegForImageSegmentation.from_pretrained(
            "CIDAS/clipseg-rd64-refined"
        ).to(device)

        self.prompts = ["segment the aircraft/drone"]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):

        image_path = self.image_paths[idx]

        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        x, y, w, h = self.bboxes[idx]

        H, W = image.shape[:2]

        # template patch
        gt_patch = image[y:y+h, x:x+w]

        # search region
        pad = self.search_pad

        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(W, x + w + pad)
        y2 = min(H, y + h + pad)

        search_patch = image[y1:y2, x1:x2]

        # run CLIPSeg
        inputs = self.processor(
            text=self.prompts,
            images=[image],
            padding="max_length",
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        preds = outputs.logits.detach().cpu().unsqueeze(1)
        mask = torch.sigmoid(preds)

        sh, sw = search_patch.shape[:2]

        resized_mask = F.interpolate(
            mask,
            size=(sh, sw),
            mode="bilinear",
            align_corners=False
        )

        target_patch = resized_mask.squeeze(0)  # keep channel

        # convert patches to tensor
        gt_patch = torch.from_numpy(gt_patch).permute(2, 0, 1).float() / 255.0
        search_patch = torch.from_numpy(search_patch).permute(2, 0, 1).float() / 255.0

        # apply transforms
        gt_patch = self.transform_patch(gt_patch)
        search_patch = self.transform_patch(search_patch)

        target_patch = self.transform_label(target_patch)

        return gt_patch, search_patch, target_patch


if __name__ == "__main__":

    dataset = SegDataset(
        "/media/system/ZERBUIS_EXT_STOR/dcf-ai/segment_dataset/test"
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0
    )

    for batch in loader:

        gt_patch, search_patch, mask = batch

        print("template:", gt_patch.shape)
        print("search:", search_patch.shape)
        print("mask:", mask.shape)

        break