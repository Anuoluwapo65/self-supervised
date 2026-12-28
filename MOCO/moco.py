import copy
from pathlib import Path

import torch 
import torch.nn as nn 
import torch.nn.functional as F 
import torchvision
from torchvision import transforms
import pytorch_lightning as pl
import torch.utils.data as data 
from torch.utils.data import DataLoader 
from torch.utils.data import Dataset
from lightly.data import LightlyDataset
from lightly.loss import NTXentLoss
from lightly.models import ResNetGenerator 
from lightly.models.modules.heads import MoCoProjectionHead
from lightly.models.utils import (
deactivate_requires_grad,
batch_shuffle,
batch_unshuffle,
update_momentum
)
from lightly.transforms import MoCoV2Transform 
from dataclasses import dataclass 

@dataclass 
class MocoConfig:
    """
    Configuration for the Moco model
    """
    
    batch_size : int = 64
    num_workers : int = 0
    max_epochs: int = 100
    momentum: float = 0.999
    seed : int = 42 
    memory_bank_size : int = 256 
    
    
    
    
    
    
cifar10_folder = Path.home() / "Downloads" / "cifar10" / "cifar10"
train_folder = str(cifar10_folder / "train")
test_folder = str(cifar10_folder / "test")


pl.seed_everything(MocoConfig.seed)

transform = MoCoV2Transform(input_size = 32,
                           gaussian_blur = False,
)


train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p = 0.5),
    transforms.RandomVerticalFlip(p = 0.5),
    transforms.RandomGrayscale(p = 0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean = [0.4914, 0.4822, 0.4465],
                         std = [0.2023, 0.1994, 0.2010])
])

test_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(mean = [0.4914, 0.4832, 0.4465],
                         std = [0.2023, 0.1994, 0.2010])
])


train_datasets = LightlyDataset(
    input_dir=train_folder,
    transform=transform
)


test_datasets = LightlyDataset(
    input_dir=test_folder,
    transform=test_transform
)


train_loader = DataLoader(
    train_datasets,
    batch_size = MocoConfig.batch_size,
    shuffle = True,
    num_workers = MocoConfig.num_workers,
    pin_memory = True,
    drop_last = True
)  

test_loader = DataLoader(
    test_datasets,
    batch_size = MocoConfig.batch_size,
    shuffle = False,
    num_workers = MocoConfig.num_workers,
    pin_memory = True,
    drop_last = False
)



class Moco(pl.LightningModule):
    def __init__(self, config:MocoConfig):
        super().__init__()
        self.config = config
        
        generator = ResNetGenerator('resnet-18', num_classes = 512)
        self.backbone = nn.Sequential(*list(generator.children())[:-1],
                                      nn.AdaptiveAvgPool2d((1, 1)))
        self.projection_head = MoCoProjectionHead(512, 128, 32)
        self.backbone_momentum = copy.deepcopy(self.backbone)
        self.projection_head_momentums = copy.deepcopy(self.projection_head)
        deactivate_requires_grad(self.backbone_momentum)
        deactivate_requires_grad(self.projection_head_momentums)
        
        
        self.criterion = NTXentLoss(temperature = 0.1, memory_bank_size = (self.config.memory_bank_size, 32))
        
    def training_step(self, batch, batch_idx):
        (x_q, x_k), _, _ = batch

        # update momentum
        update_momentum(self.backbone, self.backbone_momentum, 0.99)
        update_momentum(self.projection_head, self.projection_head_momentums, 0.99)

        # get queries
        q = self.backbone(x_q).flatten(start_dim=1)
        q = self.projection_head(q)

        # get keys
        k, shuffle = batch_shuffle(x_k)
        k = self.backbone_momentum(k).flatten(start_dim=1)
        k = self.projection_head_momentums(k)
        k = batch_unshuffle(k, shuffle)

        loss = self.criterion(q, k)
        self.log("train_loss_ssl", loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        (x0, x1), _, _ = batch

        update_momentum(self.backbone, self.backbone_momentum, 0.99)
        update_momentum(self.projection_head, self.projection_head_momentums, 0.99)
        
        q = self.projection_head(self.backbone(x0)).flatten(start_dim = 1)
        q = F.normalize(q, dim = 1)
        
        k, shuffle = batch_shuffle(x1)
        k = self.projection_head_momentums(self.backbone_momentum(x1)).flatten(start_dim = 1)
        k = F.normalize(k, dim = 1)
        k = batch_unshuffle(k, shuffle)
        
        loss = self.criterion(q, k)
        self.log("train_loss", loss, on_step = True, on_epoch = True, progress_bar = True, logger = True)
        
        return loss
        
    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr = 6e-2, momentum = 0.9, weight_decay = 1e-4)
    
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = self.config.max_epochs, eta_min = 0, last_epoch = -1)
        
        return [optimizer], [scheduler]
    
    
    
    
class Classifer(pl.LightningModule):
    def __init__(self, config:MocoConfig, backbone):
        super().__init__()
        
        self.config = config
        self.backbone = backbone
        
        deactivate_requires_grad(self.backbone)
        self.fc = nn.Linear(512, 10)
        
        self.criterion = nn.CrossEntropLoss()
        
        self.validation_step_outputs = []
        
        
    def forward(self, x):
        x = self.backbone(x)
        x = torch.flatten(x, start_dim = 1)
        x = self.fc(x)
        return x
        
        
    def training_step(self, batch, batch_idx):
        x, y = batch 
        y_hat = self.forward(x)
        loss = self.criterion(y_hat, y)
        self.log("train_loss", loss, on_step = True, on_epoch = True, progress_bar = True, logger = True)
        
        return loss
    
    
    def validation_step(self, batch, batch_idx):
        x, y = batch 
        y_hat = self.forward(x)
        y_hat = torch.nn.functional.softmax(y_hat, dim=1)
        _, pred = torch.max(y_hat, 1)
        num = pred.shape[0]
        correct = (pred == y).float().sum().item()
        self.training_step_outputs.append({"num":num, "correct":correct})
        return {"metrics" : {"num":num, "correct":correct}}
    
     
    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr = 6e-2, momentum = 0.9, weight_decay = 1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = self.config.max_epochs, eta_min = 0, last_epoch = -1)
        return [optimizer], [scheduler]
    
    
    
    
if __name__ == "__main__":
    model = Moco(MocoConfig())
    trainer = pl.Trainer(max_epochs=MocoConfig.max_epochs, accelerator="auto")
    trainer.fit(model, train_dataloaders=train_loader)

         