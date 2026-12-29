# Kemet — Egyptian Monuments Recognition

Kemet is a team project that helps identify Egyptian monuments, architecture, and artifacts from images. It includes a web interface, a prediction API, and a searchable guide covering 38 classes.

> **My contribution:** I worked on the pretrained-model experimentation part of the project. I compared MaxViT Tiny and MobileViT Small using two training strategies: fine-tuning the full model and freezing the pretrained backbone while training the classifier. This repository is the team project's source code; it is not a claim of individual authorship of the entire application.

**Original team repository:** [Y0ussefSabri/Kemet](https://github.com/Y0ussefSabri/Kemet)

## My contribution: pretrained-model experiments

The experiments compared two pretrained image-classification architectures:

- **MaxViT Tiny** — `maxvit_tiny_tf_224.in1k`
- **MobileViT Small** — `mobilevit_s.cvnets_in1k`

Each architecture was evaluated in two modes:

- **Fine-tuned:** the model's pretrained weights were allowed to update during training.
- **Frozen:** the pretrained backbone was frozen and only the classification head was trained.

### Test results

| Model | Training mode | Test Accuracy | Test Macro-F1 |
|---|---|---:|---:|
| MaxViT Tiny | Fine-tuned | **96.83%** | **95.63%** |
| MaxViT Tiny | Frozen | 92.55% | 87.08% |
| MobileViT Small | Fine-tuned | 94.75% | 91.01% |
| MobileViT Small | Frozen | 88.40% | 82.74% |

### Model size and training time

| Model | Training mode | Model size | Training time |
|---|---|---:|---:|
| MaxViT Tiny | Fine-tuned | 121.69 MB | 8.13 min |
| MaxViT Tiny | Frozen | 121.69 MB | 3.11 min |
| MobileViT Small | Fine-tuned | 19.85 MB | 3.18 min |
| MobileViT Small | Frozen | 19.85 MB | 1.64 min |

*Model size is the parameter-memory estimate calculated in the experiment, not necessarily the size of the saved checkpoint file.*

### Experiment conclusion

MaxViT Tiny with fine-tuning achieved the strongest test performance, reaching **96.83% accuracy** and **95.63% Macro-F1**. MobileViT Small was considerably smaller and faster, making it a lighter alternative with a trade-off in predictive performance.

The complete experiment code is available in [`notebooks/egyptian-monuments-pretrained-training.ipynb`](notebooks/egyptian-monuments-pretrained-training.ipynb). A concise summary of the experiments is available in [`PRETRAINED_MODELS.md`](PRETRAINED_MODELS.md).

## Application features

- Upload JPEG, PNG, or WebP images for prediction.
- Display the three closest class matches and their scores.
- Preview the image crop used for inference.
- Browse a searchable guide containing 38 Egyptian monument classes.
- Run locally; uploaded images are not saved to the project or added to a gallery.

## Screenshots

### Identify

<p align="center">
  <img src="static/screenshots/home.png" alt="Kemet identify page" width="100%">
</p>

### Prediction

<p align="center">
  <img src="static/screenshots/prediction.png" alt="Kemet prediction page" width="100%">
</p>

### Collection

<p align="center">
  <img src="static/screenshots/collection.png" alt="Kemet collection page" width="100%">
</p>

## Run the application locally

### Requirements

- Python 3.12
- A model export containing `model.pth`, `classes.json`, and `config.json`

The trained model export is intentionally not included in this repository. Place the three export files in a local `deployment/` directory before starting the application. The `deployment/` directory is ignored by Git.

### 1. Clone the repository

```bash
git clone https://github.com/Y0ussefSabri/Kemet.git
cd Kemet
```

### 2. Create and activate a virtual environment

```bash
python3.12 -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Add the model export and start the server

Place `model.pth`, `classes.json`, and `config.json` inside `deployment/`, then run:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

Without the model export, the interface and collection can be viewed, but image prediction will not be available.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Model readiness, backend, device, and class count |
| `GET /collection` | Guide entries keyed by model label |
| `POST /predict` | Predict an uploaded image using multipart field `file` |
| `POST /predict?include_crop=true` | Include the 224 × 224 preprocessing crop in the response |
| `GET /docs` | Interactive API documentation |

Example:

```bash
curl -F 'file=@static/examples/temple.jpg' http://127.0.0.1:8000/predict
```

## Project structure

```text
app.py                 FastAPI routes and application lifecycle
inference.py           Checkpoint loading and image prediction
maxvit.py              Inference-only MaxViT implementation
labels/                Class order, preprocessing config, and guide data
static/                Web interface, artwork, examples, and screenshots
test_kemet.py           API and inference integration tests
PRETRAINED_MODELS.md   Summary of pretrained-model experiments
notebooks/             Pretrained-model training notebook
```

## Testing

Install the test dependency and run the test suite:

```bash
python -m pip install httpx
python -m unittest -v
```

The integration tests require the local model export.

## Acknowledgment

Kemet was developed as a team project. Please refer to the [original repository](https://github.com/Y0ussefSabri/Kemet) for the complete project history and team context.
