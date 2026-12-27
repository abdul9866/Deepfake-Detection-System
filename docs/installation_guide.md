# Installation Guide (Windows & Google Colab)

## 1. Windows Local Installation

### Prerequisites
- Python 3.10–3.14 (verify with `python --version`)
- Git (optional, for cloning private repo)
- Recommended: 8+ GB RAM; NVIDIA GPU with CUDA recommended for real training (CPU works for inference, tests, and smoke tests)

### Setup Steps (PowerShell)

```powershell
# Navigate into the project directory
cd Deepfake-Detection-System

# Create a clean virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Upgrade pip and install core dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# Optional: copy .env.example to .env if you want to customize paths/limits
Copy-Item .env.example .env

# Verify installation with pytest
python -m pytest -v
```

### Launching the Web Application

```powershell
python scripts/run_app.py
```

Or directly:

```powershell
python -m streamlit run app/app.py
```

---

## 2. Google Colab (GPU Training Route)

1. Upload the project ZIP (excluding datasets/secrets) or clone your private repository into Colab.
2. Enable GPU runtime: **Runtime → Change runtime type → T4 GPU**.
3. Run inside a notebook cell:

```python
%cd /content/Deepfake-Detection-System
!pip install -r requirements.txt
!python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

4. Mount Google Drive only for legally obtained datasets and saving checkpoints:

```python
from google.colab import drive
drive.mount('/content/drive')
```

5. Prepare split CSV and train:

```python
!python scripts/prepare_dataset.py --data-dir /content/drive/MyDrive/FaceForensics++ --compression c23
!python scripts/train.py --manifest data/splits/ffpp_splits.csv --epochs 18 --batch-size 16
!python scripts/evaluate.py --checkpoint models/checkpoints/xception_ffpp_best.pt
```

6. Download `models/checkpoints/xception_ffpp_best.pt` and `models/calibration/temperature_scaling.json` into your local project folders to run the Streamlit dashboard locally.
