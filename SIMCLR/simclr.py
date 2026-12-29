import torch.nn as nn
import torch
import torch.nn.functional as F 
import torchvision
from torchvision import transforms
import torch.utils.data as data 
from torch.utils.data import Dataset
from torch.utils.data import DataLoader 
import lightly
import copy
from lightly.data import LightlyDataset
from dataclasses import dataclass
from lightly.models import ResNetGenerator
from lightly.models.modules.heads import SimCLRProjectionHead
from lightly.transforms import SimCLRTransform, utils
from  pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize 
from lightly.loss import NTXentLoss
from lightly.models.modules.heads import SimCLRProjectionHead

from lightly.models.utils import (
    deactivate_requires_grad,
    batch_shuffle,
    batch_unshuffle,
    update_momentum
)
from lightly.loss import NTXentLoss
import pytorch_lightning as pl 



@dataclass 
class SIMCONFIG:
    """
    comfiguration for initiating simclr constrastive-learning
    """
    batch_size : int = 32
    shuffle : str = True
    num_workers : int = 0
    memory_bank_size : int = 256
    seed : int = 42
    input_size : int = 32
    num_features :int = 32
    max_Epochs : int = 100


pl.seed_everything(SIMCONFIG.seed)

dataset = Path.home() / "Downloads" / "cifar10" / "cifar10"



transform = SimCLRTransform(input_size = SIMCONFIG.input_size, vf_prob = 0.5, hf_prob = 0.5, gaussian_blur = False)

test_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p = 0.5),
    transforms.RandomVerticalFlip(p = 0.5),
    transforms.RandomGrayscale(p = 0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean = [0.4914, 0.4822, 0.4465],
                         std = [0.2023, 0.1994, 0.2010])
])

datasets = LightlyDataset(input_dir = dataset, transform = transform)

test_datasets = LightlyDataset(input_dir = dataset, transform = test_transform)

train_loader = DataLoader(datasets,
                          batch_size = SIMCONFIG.batch_size,
                          shuffle = SIMCONFIG.shuffle,
                          num_workers = SIMCONFIG.num_workers,
                          drop_last = True)
test_loader = DataLoader(test_datasets,
                         batch_size = SIMCONFIG.batch_size,
                         shuffle = SIMCONFIG.shuffle,
                         num_workers = SIMCONFIG.num_workers,
                         drop_last = True)


class SIMCLR(pl.LightningModule):
    def __init__(self, config:SIMCONFIG):
        super().__init__()
        self.config = config
        resnet = torchvision.models.resnet18(pretrained = False)
        self.backbone  = nn.Sequential(*list(resnet.children())[:-1])
        self.projection_head = SimCLRProjectionHead(
            input_dim = 512,
            hidden_dim = 512,
            output_dim = 128
        )

        self.criterion = NTXentLoss(temperature = 0.5)


    def forward(self, x):
        features = self.backbone(x)
        features = torch.flatten(features, start_dim=1)
        projection = self.projection_head(features)
        return projection 

    


    def training_step(self, batch, batch_idx):
        (x0, x1), _, _ = batch
        z0 = self.forward(x0)
        z1 = self.forward(x1)
        loss = self.criterion(z0, z1)
        self.log("train_loss", loss, on_step = True, on_epoch = True, prog_bar = True, logger = True)
        return loss


    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr = 0.06, momentum = 0.9, weight_decay = 5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = self.config.max_Epochs, eta_min = 0.0001, last_epoch = -1)
        return [optimizer], [scheduler]

    



if __name__ == "__main__":
 model = SIMCLR(SIMCONFIG())
 trainer = pl.Trainer(max_epochs = SIMCONFIG.max_Epochs, accelerator = "auto")
 trainer.fit(model, train_loader, test_loader)