import torch, torchvision as tv
from torchvision.transforms import InterpolationMode
from PIL import Image
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Architecture
num_classes = 2
model = tv.models.segmentation.deeplabv3_resnet50(
    weights=None,            # inference'ta backbone weights şart değil
    weights_backbone=None,   # internet istemesin
    num_classes=num_classes
).to(device)

# Load the weights
state = torch.load('model.pth', map_location=device)  # ya da 'model.pth'
model.load_state_dict(state, strict=True)
model.eval()

tf = tv.transforms.Compose([
    tv.transforms.Resize((256,256), interpolation=InterpolationMode.BILINEAR),
    tv.transforms.ToTensor(),
    tv.transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
])

@torch.no_grad()
def infer_image(path):
    pil = Image.open(path).convert('RGB')
    H, W = pil.size[1], pil.size[0]
    x = tf(pil).unsqueeze(0).to(device)          # [1,3,256,256]
    logits = model(x)['out']                     # [1,2,256,256]
    pred = logits.argmax(1)[0].cpu().numpy()     # [256,256], {0,1}
    # orijinale NEAREST ile geri ölçekle
    pred = Image.fromarray(pred.astype(np.uint8), mode='L').resize((W,H), Image.NEAREST)
    return np.array(pred)                        # [H,W], {0,1}

PALETTE = np.array([[0,0,0],[0,255,0]], dtype=np.uint8)

def colorize(mask_hw):
    return PALETTE[mask_hw]                      # [H,W,3]

def overlay(img_pil, mask_rgb, alpha=0.5):
    img = np.array(img_pil.convert('RGB'))
    return Image.fromarray((alpha*img + (1-alpha)*mask_rgb).astype(np.uint8))

img_path = 'images/dog-7956828_1280.jpg'
pred = infer_image(img_path)
mask_rgb = colorize(pred)
over = overlay(Image.open(img_path), mask_rgb, 0.5)
Image.fromarray(mask_rgb).save('results/mask-dog.png')
over.save('results/overlay-dog.png')
