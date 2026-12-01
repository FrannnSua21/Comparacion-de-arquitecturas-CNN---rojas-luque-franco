# Laboratorio comparativo de arquitecturas CNN

Aplicación Streamlit para explorar resultados y comparar MobileNetV2, VGG11 y
ConvNeXt-Tiny en CIFAR-10. Incluye clasificación con imágenes propias o con
ejemplos de CIFAR-10.

## Requisitos

Python 3.10 o posterior. Instala PyTorch y torchvision para tu sistema desde
https://pytorch.org/get-started/locally/ y luego ejecuta:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run laboratorio.py
```

La primera ejecución de un entrenamiento descarga CIFAR-10. Los checkpoints y
los pesos preentrenados se guardan localmente y no forman parte del repositorio.
Las métricas y gráficas incluidas en `results/` son resultados de referencia.

## Repositorio

https://github.com/FrannnSua21/Comparacion-de-arquitecturas-CNN---rojas-luque-franco
