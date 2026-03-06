import torch
import torch.nn.functional as F
import os
import cv2
import numpy as np
from torchvision import transforms
from autoencoder import AutoEncoder

x, y, w, h = 1800, 430, 80, 80
cx, cy = (2*x + w)//2, (2*y + h)//2

root_dir = "/media/system/ZERBUIS_EXT_STOR/dcf-ai/datasets/drone_detection_seq/ashut"

image_paths = sorted(
    [os.path.join(root_dir, p) for p in os.listdir(root_dir)],
    key=lambda x: int(os.path.splitext(os.path.basename(x))[0].split("_")[-1])
)

print("Total frames:", len(image_paths))

save_dir = "tracking_debug"
os.makedirs(save_dir, exist_ok=True)

device = "cpu"

model = AutoEncoder().to(device)
model.eval()

def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

load_checkpoint(
"/media/system/ZERBUIS_EXT_STOR/dcf-ai/src/autoencoder_matching/experiments/best_weights/model_epoch_20.pth"
)

transform_patch = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((112,112)),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

def get_bbox_from_mask(mask):

    mask = mask.astype(np.uint8)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None

    cnt = max(contours, key=cv2.contourArea)
    x,y,w,h = cv2.boundingRect(cnt)

    return x,y,w,h

img0 = cv2.imread(image_paths[0])
img0 = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)

template_patch_np = img0[y:y+h, x:x+w].copy()
template_tensor = transform_patch(template_patch_np).unsqueeze(0).to(device)

cv2.namedWindow("tracking", cv2.WINDOW_NORMAL)
cv2.resizeWindow("tracking", 1280, 720)

search_pad = 60

for i, path in enumerate(image_paths):

    frame = cv2.imread(path)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    H, W = frame.shape[:2]

    x1 = max(0, cx - w//2 - search_pad)
    y1 = max(0, cy - h//2 - search_pad)

    x2 = min(W, cx + w//2 + search_pad)
    y2 = min(H, cy + h//2 + search_pad)

    search = frame[y1:y2, x1:x2]

    if search.size == 0:
        continue

    search_tensor = transform_patch(search).unsqueeze(0).to(device)

    model_input = torch.cat([template_tensor, search_tensor], dim=1)

    with torch.no_grad():

        output = model(model_input)
        prob = torch.sigmoid(output)
        mask = (prob > 0.5).float()


    mask = F.interpolate(
        mask,
        size=(search.shape[0], search.shape[1]),
        mode="bilinear",
        align_corners=False
    )

    prob_np = prob[0,0].cpu().numpy()
    mask_np = mask[0,0].cpu().numpy()

    bbox = get_bbox_from_mask(mask_np)

    if bbox is None:
        continue

    bx,by,bw,bh = bbox

    gx = x1 + bx
    gy = y1 + by

    cx = gx + bw//2
    cy = gy + bh//2

    vis = frame.copy()

    cv2.rectangle(
        vis,
        (gx,gy),
        (gx+bw, gy+bh),
        (0,255,0),
        2
    )

    prob_vis = (prob_np * 255).astype(np.uint8)
    prob_vis = cv2.cvtColor(prob_vis, cv2.COLOR_GRAY2RGB)

    mask_vis = (mask_np * 255).astype(np.uint8)
    mask_vis = cv2.cvtColor(mask_vis, cv2.COLOR_GRAY2RGB)

    vis_size = (224,224)

    search_vis = cv2.resize(search, vis_size)
    # prob_vis = cv2.resize(prob_vis, vis_size)
    mask_vis = cv2.resize(mask_vis, vis_size)
    template_vis = cv2.resize(template_patch_np, vis_size)

    panel = np.concatenate(
        [search_vis, mask_vis, template_vis],
        axis=1
    )

    panel_bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)

    cv2.imwrite(
        os.path.join(save_dir, f"frame_{i:05d}.png"),
        panel_bgr
    )

    cv2.imshow(
        "tracking",
        cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    )

    key = cv2.waitKey(1)

    if key == 27:
        break

cv2.destroyAllWindows()