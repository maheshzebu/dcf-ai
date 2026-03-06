import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import os
from datetime import datetime

class DiceLoss(nn.Module):

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        probs = torch.sigmoid(logits)

        probs = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()

        dice = (2.0 * intersection + self.smooth) / (
            probs.sum() + targets.sum() + self.smooth
        )

        return 1.0 - dice

class BCEDiceLoss(nn.Module):

    def __init__(self, w_bce=0.2, w_dice=0.7):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

        self.w_bce = w_bce
        self.w_dice = w_dice

    def forward(self, logits, targets):

        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)

        return self.w_bce * bce_loss + self.w_dice * dice_loss

class Optimisation():

    def __init__(self, model, device, epochs, learning_rate,
                train_dataloader, test_dataloader,
                loss=None, weight_decay=1e-4):

        self.device = device
        self.model = model.to(self.device)

        self.epochs = epochs
        self.lr = learning_rate

        self.train_dataloader = train_dataloader
        self.test_dataloader = test_dataloader

        self.loss_list = []

        if loss is None:
            self.criterion = BCEDiceLoss()
        else:
            self.criterion = loss

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=weight_decay
        )

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=50,
            eta_min=1e-6
        )

        self.scaler = GradScaler()

        current_date = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

        self.checkpoint_dir = os.path.join(
            "/media/system/ZERBUIS_EXT_STOR/dcf-ai/src/autoencoder_matching/experiments",
            current_date
        )

        os.makedirs(self.checkpoint_dir, exist_ok=True)


    def save_checkpoint(self, epoch):

        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            f"model_epoch_{epoch}.pth"
        )

        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "loss_list": self.loss_list
        }, checkpoint_path)

        print(f"Checkpoint saved at: {checkpoint_path}")


    def load_checkpoint(self, checkpoint_path):

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.loss_list = checkpoint["loss_list"]

        print(
            f"Checkpoint loaded from: {checkpoint_path}, "
            f"epoch: {checkpoint['epoch']}"
        )


    def evaluation(self):

        self.model.eval()

        total_loss = 0

        with torch.no_grad():

            with tqdm(self.test_dataloader, unit="batch") as tepoch:

                for gt_patch, search_patch, target_patch in tepoch:

                    gt_patch = gt_patch.to(self.device, non_blocking=True)
                    search_patch = search_patch.to(self.device, non_blocking=True)

                    target_patch = target_patch.to(
                        self.device, non_blocking=True
                    ).float()

                    total_patch = torch.cat([gt_patch, search_patch], dim=1)

                    with autocast():

                        output = self.model(total_patch)

                        loss = self.criterion(output, target_patch)

                    total_loss += loss.item()

                    prob = torch.sigmoid(output)
                    pred_mask = (prob > 0.5).float()

                    tepoch.set_postfix(batch_loss=loss.item())

        avg_loss = total_loss / len(self.test_dataloader)

        print("Evaluation Loss:", avg_loss)


    def train(self):

        for epoch in range(1, self.epochs + 1):

            self.model.train()

            batch_losses = []

            print(f"\nEpoch {epoch}/{self.epochs}")

            with tqdm(self.train_dataloader, unit="batch") as tepoch:

                for gt_patch, search_patch, target_patch in tepoch:

                    tepoch.set_description(f"Epoch {epoch}")

                    gt_patch = gt_patch.to(self.device, non_blocking=True)
                    search_patch = search_patch.to(self.device, non_blocking=True)

                    target_patch = target_patch.to(
                        self.device, non_blocking=True
                    ).float()

                    total_patch = torch.cat([gt_patch, search_patch], dim=1)

                    self.optimizer.zero_grad()

                    with autocast():

                        output = self.model(total_patch)

                        if output.shape != target_patch.shape:

                            raise ValueError(
                                f"Output shape {output.shape} "
                                f"does not match target shape {target_patch.shape}"
                            )

                        loss = self.criterion(output, target_patch)

                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                    batch_losses.append(loss.item())

                    tepoch.set_postfix(batch_loss=loss.item())

            epoch_loss = sum(batch_losses) / len(batch_losses)

            self.loss_list.append(epoch_loss)

            print(f"Epoch {epoch}, Average Loss: {epoch_loss:.6f}")

            self.scheduler.step()

            if epoch % 10 == 0 or epoch < 10:

                self.save_checkpoint(epoch)
                self.evaluation()

        self.save_checkpoint(self.epochs)

        return self.model
