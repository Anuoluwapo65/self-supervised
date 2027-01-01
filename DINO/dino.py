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


def evaluate_linear_probe(backbone, device):
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad = False

    transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2023, 0.1994, 0.2010),
        ),
    ])
    train_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=False, transform=transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=False, transform=transform
    )
    train_loader = DataLoader(
        train_dataset, batch_size=128, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=128, shuffle=False, num_workers=0
    )

    classifier = nn.Linear(2048, 10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)

    print("Training linear probe ...")
    for epoch in range(5):
        classifier.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                features = backbone(images).flatten(start_dim=1)

            logits = classifier(features)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(
            f"Probe epoch {epoch + 1}/5, "
            f"Loss: {total_loss / len(train_loader):.4f}"
        )

    classifier.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            features = backbone(images).flatten(start_dim=1)
            predictions = classifier(features).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100.0 * correct / total
    print(f"CIFAR-10 linear probe accuracy: {accuracy:.2f}%")
    return accuracy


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
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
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

    checkpoint_path = "DINO/dino_student_backbone.pth"
    torch.save(model.student_backbone.state_dict(), checkpoint_path)
    print(f"Saved checkpoint: {checkpoint_path}")

    evaluate_linear_probe(model.student_backbone, device)


if __name__ == "__main__":
    main()
