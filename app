import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights
import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile
from PIL import Image
import io

app = FastAPI(title="Cats vs. Dogs Classifier")

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
classes = ["cats", "dogs"]

model = resnet18(weights=ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load("resnet18_cats_dogs.pth", map_location=device))

model = model.to(device)
model.eval()

@app.get("/health")
def health():
    return {"status": "ok", "device": str(device)}

@app.get("/predict")
def predict():
    