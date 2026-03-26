from flask import Flask, render_template, request
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from scipy.spatial.distance import mahalanobis

from model import SwinTinyT

app = Flask(__name__)

# ======== Model & Device ========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ["Normal", "Batu"]

model = SwinTinyT(num_classes=len(class_names))
model.load_state_dict(torch.load('swin_transformer_best.pth', map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ======== Transformasi gambar ========
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# ======== Hook Grad-Feature untuk Mahalanobis ========
features = {}
def save_feature(name):
    def hook(module, input, output):
        features[name] = output.detach()
    return hook

model.stage4[-1].norm2.register_forward_hook(save_feature("feat"))

def extract_feature(img_tensor):
    with torch.no_grad():
        _ = model(img_tensor)
        return features["feat"].mean(dim=1).squeeze().cpu().numpy()

# ======== Fitur Referensi dari USG Valid ========
ref_dir = "tes/USG"
reference_features = []
for file in [ "negatif1.jpg", "negatif2.jpg", "positif.jpeg", "Normal_11.jpg", "Normal_12.jpg", "Normal_13.jpg", "Normal_14.jpg", "Normal_15.jpg", "Normal_16.jpg", "Normal_17.jpg", "Normal_18.jpg", "Normal_19.jpg", "Normal_20.jpg", "Normal_21.jpg", "Normal_22.jpg", "Normal_23.jpg", "Normal_24.jpg", "Normal_25.jpg", "Normal_26.jpg", "Normal_27.jpg", "Normal_28.jpg", "Stone_11.jpg", "Stone_12.jpg", "Stone_13.jpg", "Stone_14.jpg", "Stone_15.jpg", "Stone_16.jpg", "Stone_17.jpg", "Stone_18.jpg", "Stone_19.jpg", "Stone_20.jpg", "Stone_21.jpg", "Stone_22.jpg", "Stone_23.jpg", "Stone_24.jpg", "Stone_25.jpg", "Stone_26.jpg", "Stone_27.jpg", "Stone_28.jpg"]:
   
    try:
        img = Image.open(f"{ref_dir}/{file}").convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(DEVICE)
        reference_features.append(extract_feature(img_tensor))
    except Exception as e:
        print(f"[!] Gagal load {file}: {e}")

ref_matrix = np.stack(reference_features)
mean_feat = np.mean(ref_matrix, axis=0)
cov = np.cov(ref_matrix, rowvar=False)
cov += np.eye(cov.shape[0]) * 1e-6  # regularisasi
cov_inv = np.linalg.pinv(cov)

# ======== ROUTES ========
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    img = Image.open(file.stream).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = torch.max(probs).item()
        label = class_names[pred]

    # Mahalanobis Distance
    try:
        feat = extract_feature(img_tensor)
        dist = mahalanobis(feat, mean_feat, cov_inv)
        ood = dist > 10.0
    except:
        dist = float('nan')
        ood = True

    result = {
        "label": "Positif" if pred == 1 else "Negatif",
        "confidence": round(confidence * 100, 2),
        "distance": round(dist, 4),
        "ood": ood
    }

    return render_template('result.html', **result)

if __name__ == '__main__':
    app.run(debug=True)
