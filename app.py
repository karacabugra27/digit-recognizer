import gradio as gr
import torch
import torch.nn as nn
from PIL import Image
import numpy as np

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 64 * 5 * 5)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = CNN()
model.load_state_dict(torch.load('mnist_model.pth'))
model.eval()

def tahmin_et(goruntu):
    # 1. numpy array → PIL görüntü → gri tonlaya çevir
    goruntu = Image.fromarray(goruntu).convert('L')
    
    # 2. 28x28 boyutuna getir
    goruntu = goruntu.resize((28, 28))
    
    # 3. numpy array'e çevir ve normalize et
    goruntu = np.array(goruntu) / 255.0
    goruntu = (goruntu - 0.5) / 0.5
    
    # 4. tensor yap ve boyut ekle: [1, 1, 28, 28]
    goruntu = torch.tensor(goruntu, dtype=torch.float32)
    goruntu = goruntu.unsqueeze(0).unsqueeze(0)
    
    # 5. tahmin et
    with torch.no_grad():
        cikti = model(goruntu)
        olasiliklar = torch.softmax(cikti, dim=1)[0]
    
    return {str(i): float(olasiliklar[i]) for i in range(10)}

demo = gr.Interface(
    fn=tahmin_et,
    inputs=gr.Sketchpad(),
    outputs=gr.Label(num_top_classes=3),
    title='El Yazısı Rakam Tanıyıcı'
)

demo.launch()