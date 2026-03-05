from autoencoder import AutoEncoder
from optimisation import Optimisation
from dataset_autoencoder import SegDataset
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def main():
    device = 'cuda'
    train_dataset = SegDataset("/media/system/ZERBUIS_EXT_STOR/dcf-ai/datasets/segment_dataset/train")
    test_dataset = SegDataset("/media/system/ZERBUIS_EXT_STOR/dcf-ai/datasets/segment_dataset/test")
    train_dataloader = DataLoader(train_dataset, batch_size = 32, shuffle=True, num_workers=4)
    test_dataloader = DataLoader(test_dataset, batch_size = 32, shuffle=True, num_workers=4)
    torch.save(test_dataloader, "test_dataloader.pth")

    model = AutoEncoder()
    epochs = 100
    optimiser = Optimisation(model, device, epochs, 1e-2, train_dataloader, test_dataloader)
    optimiser.train()


if __name__ == "__main__":
    main()