import os
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision import models

import cv2
import gradio as gr

# ==============================
# Konfiguracja
# ==============================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 512

CHECKPOINT_PATH = os.environ.get("CHECKPOINT_PATH", "./checkpoints/best.pt")
TEMPERATURE_PATH = os.environ.get("TEMPERATURE_PATH", "./checkpoints/temperature.txt")

if os.path.exists(TEMPERATURE_PATH):
    with open(TEMPERATURE_PATH, "r") as f:
        TEMPERATURE = float(f.read().strip() or "1.0")
else:
    TEMPERATURE = float(os.environ.get("TEMPERATURE", 1.0))

# ==============================
# Model
# ==============================
class SkinNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = models.efficientnet_b0(weights=None)
        in_feats = self.base.classifier[1].in_features
        self.base.classifier[1] = nn.Linear(in_feats, 1)

    def forward(self, x):
        # Zwracamy (logits, features) dla zgodności, ale features nie są tu potrzebne
        logits = self.base(x)
        return logits, None


model = SkinNet().to(DEVICE)

# Wczytanie checkpointu + mapowanie 'model.' -> 'base.'
state = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
if isinstance(state, dict) and "state_dict" in state:
    state = state["state_dict"]

if any(isinstance(k, str) and k.startswith("model.") for k in state.keys()):
    state = { (k.replace("model.", "base.", 1) if k.startswith("model.") else k): v
              for k, v in state.items() }

missing, unexpected = model.load_state_dict(state, strict=False)
print("Załadowano checkpoint:", CHECKPOINT_PATH)
print("Brakujące klucze:", missing)
print("Nieoczekiwane klucze:", unexpected)

model.eval()

# ==============================
# Transformy i pomocnicze
# ==============================
TRANSFORM = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def pil_to_cv(pil_img: Image.Image) -> np.ndarray:
    arr = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

# ==============================
# Grad-CAM (zabezpieczony przed no_grad)
# ==============================
class GradCAM:
    def __init__(self):
        self.gradients = None
        self.activations = None

    def save_gradient(self, grad):
        self.gradients = grad

    def forward_hook(self, _module, _inp, out):
        # Zapisujemy aktywacje zawsze, ale hook na gradient rejestrujemy
        # tylko gdy są włączone gradienty.
        self.activations = out
        if out.requires_grad:
            out.register_hook(self.save_gradient)

    def generate(self, logits_1d: torch.Tensor, _unused, original_bgr: np.ndarray) -> Image.Image:
        """
        logits_1d: tensor shape [1] (logit klasy pozytywnej) LUB [batch] wybierzemy element 0
        original_bgr: obraz wejściowy w BGR
        """
        if logits_1d.dim() > 0:
            scalar = logits_1d
        else:
            scalar = logits_1d
        if not scalar.requires_grad:
            raise RuntimeError("Grad-CAM: logit nie ma gradientów (uruchom z requires_grad=True).")

        # backprop do ostatnich aktywacji
        model.zero_grad()
        scalar.backward(torch.ones_like(scalar), retain_graph=True)

        grads = self.gradients
        acts = self.activations
        if grads is None or acts is None:
            raise RuntimeError("Grad-CAM: brak zarejestrowanych gradów/aktywacji.")

        # wagi kanałów = global average pooling po HxW
        weights = torch.mean(grads, dim=(2, 3))  # [B, C]
        cam = torch.sum(weights[:, :, None, None] * acts, dim=1)  # [B, H, W]
        cam = cam[0].detach().cpu().numpy()

        cam = np.maximum(cam, 0)
        cam = cam / (cam.max() + 1e-8)
        cam = cv2.resize(cam, (original_bgr.shape[1], original_bgr.shape[0]))
        cam = np.uint8(255 * cam)
        cam = cv2.applyColorMap(cam, cv2.COLORMAP_JET)

        overlay = cv2.addWeighted(original_bgr, 0.6, cam, 0.4, 0.0)
        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        return Image.fromarray(overlay)


gcam = GradCAM()
# Rejestrujemy hook na ostatnim bloku konwolucyjnym EfficientNet
model.base.features[-1].register_forward_hook(gcam.forward_hook)

# ==============================
# Predykcja (2 przebiegi: bez gradów i z gradami)
# ==============================
def predict_pytorch(pil_img: Image.Image):
    x = TRANSFORM(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)

    # 1) Predykcja szybka – BEZ gradientów (nie rejestrujemy hooka grad)
    with torch.no_grad():
        logits, _ = model(x)
        prob = torch.sigmoid(logits / float(TEMPERATURE))[0].item()

    # 2) Grad-CAM – OSOBNY przebieg Z gradientami
    x_g = x.clone().detach().requires_grad_(True)
    logits_g, _ = model(x_g)              # tutaj out.requires_grad == True → hook zadziała
    heat_img = gcam.generate(logits_g[0], None, pil_to_cv(pil_img))

    return float(prob), heat_img, {}

# ==============================
# UI (Gradio)
# ==============================
def predict_ui(pil_img, low_mid, mid_high):
    prob, heat, _ = predict_pytorch(pil_img)

    if prob < low_mid:
        label = f"Niskie ryzyko ({prob:.2f})"
    elif prob < mid_high:
        label = f"Średnie ryzyko ({prob:.2f})"
    else:
        label = f"Wysokie ryzyko ({prob:.2f})"

    return heat, label

iface = gr.Interface(
    fn=predict_ui,
    inputs=[
        gr.Image(type="pil", label="Zdjęcie zmiany (fotka lub dermatoskopia)"),
        gr.Slider(0, 1, value=0.15, step=0.01, label="Próg: granica niskie/średnie"),
        gr.Slider(0, 1, value=0.45, step=0.01, label="Próg: granica średnie/wysokie"),
    ],
    outputs=[
        gr.Image(type="pil", label="Mapa Grad-CAM"),
        gr.Textbox(label="Ocena"),
    ],
    title="Ocena ryzyka zmiany skórnej (demo)",
    description="To jest wersja edukacyjna – nie zastępuje diagnozy lekarskiej.",
)

if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860)
