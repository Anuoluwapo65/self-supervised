import torch
import copy
import torch.nn as nn
import torchvision
import torch.utils.data as data
from torchvision import transforms 
import lightly 
from lightly.data import LightlyDataset
from lightly.models.modules import DINOv2ProjectionHead, MaskedVisionTransformer
from lightly.loss import DINOLoss, IBOTPatchLoss, KoLeoLoss
from lightly.models.utils import(
    deactivate_requires_grad,
    update_momentum, 
    random_block_mask,
    update_drop_path_rate
)
from functools import partial
from lightly.transforms.dino_transform import DINOTransform, DINOV2Transform
from lightly.utils.scheduler import cosine_schedule, linear_warmup_schedule
from torch.optim import AdamW
from timm.models.vision_transformer import vit_small_patch16_224
from torch import Tensor 



def freeze_model_evaluation(model: nn.Module) -> None:
    """Freeze a model and switch it to evaluation mode."""
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False



class DINOv2HEAD(nn.Module):
    """
    DINOV2 Head for self-supervised Learning"""

    def __init__(
        self,
        dino_head: DINOv2ProjectionHead,
        ibot_head: DINOv2ProjectionHead,
    ):
        super().__init__()
        self.dino_head = dino_head
        self.ibot_head = ibot_head

class DINOv2(nn.Module):
    """DINOv2 model for self-supervised learning."""

    def __init__(self, ibot_seperate_head: bool = False) -> None:
        super().__init__()
        self.ibot_seperate_head = ibot_seperate_head

        vit_teacher = vit_small_patch16_224(
            pos_embed="learnable",
            dynamic_img_size=True,
            init_value=0.02,
        )
        teacher_backbone = MaskedVisionTransformer(
            vit=vit_teacher,
            antialiased=True,
            pos_embed_initialization="skip",
        )

        self.student_backbone = copy.deepcopy(teacher_backbone)
        self.teacher_backbone = teacher_backbone
        update_drop_path_rate(
            self.student_backbone,
            drop_path_rate=0.1,
            mode="uniform",
        )
        freeze_model_evaluation(self.teacher_backbone)

        dino_head = partial(DINOv2ProjectionHead, input_dim=384)
        student_dino_head = dino_head()
        teacher_dino_head = dino_head()

        if ibot_seperate_head:
            student_ibot_head = dino_head()
            teacher_ibot_head = dino_head()
        else:
            student_ibot_head = student_dino_head
            teacher_ibot_head = teacher_dino_head

        self.teacher_head = DINOv2HEAD(
            dino_head=teacher_dino_head,
            ibot_head=teacher_ibot_head,
        )
        self.student_head = DINOv2HEAD(
            dino_head=student_dino_head,
            ibot_head=student_ibot_head,
        )

        freeze_model_evaluation(self.teacher_head)


    def forward(self, x) -> Tensor :
        return self.teacher_backbone(x)


    def forward_teacher(self, x) -> Tensor:
        features = self.teacher_backbone.encode(x)
        cls_token = features[:, 0]
        return cls_token, features


    def forward_student(self, x: Tensor, mask: Tensor) -> Tensor:
        features = self.student_backbone.encode(x, mask)
        cls_token = features[:, 0]
        mask_features = None if mask is None else features[mask]
        return cls_token, features, mask_features

    

model = DINOv2()
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
transform = DINOTransform(
    global_crop_scale= (0.2, 0.6),
    global_crop_size = (32, 32),
    local_crop_scale = (0.05, 0.4),
    n_local_views = (6)

)

def target_transform(t):
    return 0


model.to(device)


train_dataset = torchvision.datasets.CIFAR10(root = "./data", train = True, download = True, transform = transform, target_transform= target_transform)
train_loader = data.DataLoader(train_dataset, batch_size = 32, shuffle = True, num_workers = 0, pin_memory = True, drop_last = True)


dino_criterion = DINOLoss()
ibot_criterion = IBOTPatchLoss()
koleo_criterion = KoLeoLoss()

dino_criterion = dino_criterion.to(device)
ibot_criterion = ibot_criterion.to(device)
koleo_criterion = koleo_criterion.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr = 0.0001)
epochs = 50
num_batches = len(train_loader)
total_steps = epochs * num_batches

print("starting printing")
for epoch in range(epochs):
    total_loss = 0
    for batch_idx, batch in enumerate(train_loader):
        views = batch[0]
        views = [view.to(device)for view in views]
        global_views = torch.cat(views[:2])
        local_views = torch.cat(views[2:])

        B = len(global_views)
        sequence_length = model.teacher_backbone.sequence_length
        mask = global_views.new_zeros((B, sequence_length), dtype = torch.bool)

        with torch.no_grad():
            teacher_token, teacher_features = model.forward_teacher(global_views)
            teacher_token_out = model.teacher_head.dino_head.forward(teacher_token)
            teachers_token_outs = model.teacher_head.ibot_head.forward(teacher_features[mask])

            student_token, student_features = model.forward_student(global_views, mask = mask)
            student_token_out = model.student_head.dino_head.forward(student_token)
            student_tokens_outs = model.student_head.ibot_head.forward(student_features[mask])



            student_tokened, student_featured = model.forward_student(local_views, mask = None)
            student_tokened_out = model.student_head.dino_head.forward(student_tokened)
            student_tokened_outs = model.student_head.ibot_head.forward(student_featured[mask])


            student_out = torch.cat([student_token_out, student_tokened_out])
            student_outs = torch.cat([student_tokens_outs, student_tokened_outs])

            global_steps = epoch * num_batches + batch_idx

            teacher_temperature = linear_warmup_schedule(global_steps, warmup_steps = 1000, start_value = 0.004, end_value = 0.004)
            student_temperature = linear_warmup_schedule(global_steps, warmup_steps = 1000, start_value = 0.004, end_value = 0.004)

            dino_loss = dino_criterion(teacher_token_out, student_out, teacher_temperature, student_temperature)
            ibot_loss = ibot_criterion(teachers_token_outs, student_outs, teacher_temperature, student_temperature)
            koleo_loss = koleo_criterion(teachers_token_outs, student_outs, teacher_temperature, student_temperature)

            loss = dino_loss + ibot_loss + koleo_loss
            total_loss += loss.detach().item()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            momentum = cosine_schedule(global_steps, total_steps, 0.996, 1.0)
            update_momentum(model.student_backbone, model.teacher_backbone, momentum )
            update_momentum(model.student_head.dino_head, model.teacher_head.dino_head, momentum)
            update_momentum(model.student_head.ibot_head, model.teacher_head.ibot_head, momentum)


        average_loss = total_loss / len(train_loader)
        print(f"Epoch[{epoch + 1} / {epochs}], step[{batch_idx + 1} / {num_batches}], Average Loss: {average_loss:.4f}")



