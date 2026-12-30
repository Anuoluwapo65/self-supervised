import torch 
import torch.nn as nn 
import torch.nn.functional as F 
import torchvision 
import copy
import torch.utils.data as data 
from torchvision import transforms 
from torch.utils.data import DataLoader 
from torch.utils.data import Dataset 
from lightly.data import LightlyDataset
from lightly.models.modules import DINOProjectionHead
from lightly.models.utils import(
    deactivate_requires_grad,
    update_momentum,

)
from lightly.loss import DINOLoss  
from lightly.transforms.dino_transform import DINOTransform
from lightly.utils.scheduler import cosine_schedule 



class DINO(nn.Module):
    def __init__(self, backbone, input_dim):
        super().__init__()
        self.student_backbone = backbone
        self.student_projection_head = DINOProjectionHead(input_dim, 512, 25, 2048,freeze_last_layer = 1)

        self.teacher_backbone = copy.deepcopy(backbone)
        self.teacher_projection_head = DINOProjectionHead(input_dim, 512, 25, 2048, freeze_last_layer = 1)

        deactivate_requires_grad(self.teacher_backbone)
        deactivate_requires_grad(self.teacher_projection_head) 




    def forward_student(self, x):
        student_features = self.student_backbone(x)
        student_output = self.student_projection_head(student_features)
        return student_output
    

    def forward_teacher(self, x):
        teacher_features = self.teacher_backbone(x)
        teacher_output = self.teacher_projection_head(teacher_features)
        return teacher_output



def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    resnet = torchvision.models.resnet50()
    backbone = nn.Sequential(
        *list(resnet.children())[:-1], nn.Flatten(start_dim=1)
    )
    input_dim = 2048
    backbone = backbone.to(device)

    model = DINO(backbone, input_dim).to(device)
    transform = DINOTransform(global_crop_size=96, local_crop_size=32)
    dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=1)
    criterion = DINOLoss(output_dim=2048, warmup_teacher_temp_epochs=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    epochs = 10

    print("Training DINO model ...")
    for epoch in range(epochs):
        total_loss = 0.0
        momentum = cosine_schedule(epoch, epochs, 0.996, 1.0)
        for batch in dataloader:
            views = [view.to(device) for view in batch[0]]
            global_views = views[:2]
            update_momentum(model.student_backbone, model.teacher_backbone, momentum)
            update_momentum(
                model.student_projection_head, model.teacher_projection_head, momentum
            )
            student_output = [model.forward_student(view) for view in views]
            teacher_output = [model.forward_teacher(view) for view in global_views]
            loss = criterion(teacher_output, student_output, epoch=epoch)
            total_loss += loss.item()
            loss.backward()
            model.student_projection_head.cancel_last_layer_gradients(current_epoch=epoch)
            optimizer.step()
            optimizer.zero_grad()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")


if __name__ == "__main__":
    main()
