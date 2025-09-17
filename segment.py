import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision as tv
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import InterpolationMode
from torchvision.models import ResNet50_Weights
import numpy as np

# Check device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Define transforms for image and mask
tf_img = tv.transforms.Compose([
    tv.transforms.Resize((256, 256), interpolation=InterpolationMode.BILINEAR),
    tv.transforms.ToTensor(),
    tv.transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
])

tf_mask = tv.transforms.Compose([
    tv.transforms.Resize((256,256), interpolation=InterpolationMode.NEAREST)
    # We didn't use ToTensor in order to not corrupt the id's
])

# Define dataset class
class PetSegDataset(torch.utils.data.Dataset):
    def __init__(self, root):
        super().__init__()
        # target_types='segmentation' => maske ver
        self.ds = OxfordIIITPet(root=root, target_types='segmentation', download=True)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        img, mask = self.ds[index]      # img: PIL, mask: PIL (values {1,2,3})
        img = tf_img(img)               # Resize -> ToTensor -> Normalize
        # mask: 1(bg),2(pet),3(border)  => 0,1,2 yapmak için -1
        mask = tv.transforms.functional.resize(mask, (256,256), interpolation=InterpolationMode.NEAREST)
        mask = torch.as_tensor(np.array(mask), dtype=torch.long) - 1  # {0,1,2}
        return img, mask

# Define train and validation datasets and dataloaders
full_ds = PetSegDataset(root='data')
N = len(full_ds)
n_train = int(0.9 * N)
n_val = N - n_train
train_ds, val_ds = torch.utils.data.random_split(full_ds, [n_train, n_val],
                                                 generator=torch.Generator().manual_seed(42))

train_dl = DataLoader(dataset=train_ds, batch_size=16, shuffle=True, num_workers=2)
val_dl = DataLoader(dataset=val_ds, batch_size=16, shuffle=False, num_workers=2)

# Define model
num_classes = 2
model = tv.models.segmentation.deeplabv3_resnet50(
    weights=None,  # head random init, num_classes=21
    weights_backbone=ResNet50_Weights.IMAGENET1K_V2,
    num_classes=num_classes
).to(device=device)

# Freeze backbone
for p in model.backbone.parameters():
    p.requires_grad = False

# Fixtate BN running stats
def _bn_eval(m):
    if isinstance(m, nn.modules.batchnorm._BatchNorm):
        m.eval()
model.backbone.apply(_bn_eval)

# Define loss and optimizer
criterion = nn.CrossEntropyLoss(ignore_index=2)
optimizer = torch.optim.SGD(
    params=list(model.classifier.parameters()) + (list(model.aux_classifier.parameters()) if hasattr(model,'aux_classifier') and model.aux_classifier is not None else []),
    lr=0.01, momentum=0.9, weight_decay=5e-4
)

# Define train and eval functions
def train_one_epoch():
    model.train()
    total = 0
    for imgs, masks in train_dl:
        imgs, masks = imgs.to(device), masks.to(device)
        out = model(imgs)['out']      # [B, C, H, W]
        loss = criterion(out, masks)  # CE expects [B,C,H,W] vs [B,H,W]
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total += loss.item()*imgs.size(0)
    return total/len(train_dl.dataset)

@torch.no_grad()
def eval_miou():
    model.eval()
    inter = np.zeros(num_classes, dtype=np.float64)
    union = np.zeros(num_classes, dtype=np.float64)

    for imgs, masks in val_dl:
        imgs = imgs.to(device)
        logits = model(imgs)['out']          # [B,C,H,W]
        pred = logits.argmax(1).cpu().numpy()  # [B,H,W]
        gt = masks.numpy()                     # [B,H,W]

        for p, g in zip(pred, gt):
            valid = (g != 255)   # discard voids
            p = p[valid]; g = g[valid]
            if g.size == 0:
                continue
            for cls in range(num_classes):
                p_c = (p == cls)
                g_c = (g == cls)
                i = np.logical_and(p_c, g_c).sum()
                u = np.logical_or (p_c, g_c).sum()
                inter[cls] += i
                union[cls] += u

    valid_classes = union > 0
    iou = np.zeros(num_classes, dtype=np.float64)
    iou[valid_classes] = inter[valid_classes] / (union[valid_classes] + 1e-9)
    miou = iou[valid_classes].mean() if valid_classes.any() else 0.0
    return float(miou)

# Train model
epochs = 25
for epoch in range(epochs):
    tr_loss = train_one_epoch()
    miou = eval_miou()
    print(f"Epoch {epoch+1}: loss={tr_loss:.4f}, mIoU={miou:.3f}")
print("Done!")

# Save model
torch.save(model.state_dict(), 'model.pth')
print("Model saved to model.pth")