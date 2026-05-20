# El Yazısı Rakam Tanıyıcı

## Amaç
Kullanıcının canvas üzerine çizdiği el yazısı rakamı tanıyan 
bir uygulama. CNN modeli %99 doğrulukla çalışıyor.

## Teknolojiler
- Python
- PyTorch
- Torchvision
- Gradio
- Matplotlib
- NumPy

## Nasıl Çalıştırılır
1. Kütüphaneleri kur:
pip install torch torchvision gradio matplotlib numpy
2. Venv oluştur ve aktive et:
python -m venv venv
source venv/bin/activate
3. Jupyter'da `notebook.ipynb` dosyasını çalıştır — model kaydedilir
4. Uygulamayı başlat:
python app.py

## Öğrendiklerim
- CNN mimarisi: Conv, Pooling, ReLU, Dense katmanları
- Eğitim döngüsü: forward pass, backpropagation, optimizer
- Overfitting tespiti: validation kaybını takip etmek
- Model kaydetme ve yükleme
- Gradio ile model deployment