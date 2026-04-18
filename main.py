from fastapi import FastAPI, UploadFile, File, HTTPException
import io
import uvicorn
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image


class CheckImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.second(x)
        return x
img_transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

check_image_app = FastAPI()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


model = CheckImage()
try:
    state_dict = torch.load('model.pth', map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print('Модель успешно загружена')
except Exception as e:
    print(f'Ошибка загрузки модели: {e}')


@check_image_app.post('/predict')
async def predict_image(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Разрешены только изображения JPG/PNG")

    try:
        image_data = await file.read()
        img = Image.open(io.BytesIO(image_data))
        img_tensor = img_transforms(img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_tensor)
            prediction = torch.argmax(output, dim=1).item()

        return {'Answer': int(prediction)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка обработки: {str(e)}")


if __name__ == '__main__':
    uvicorn.run(check_image_app, host='127.0.0.1', port=8000)
