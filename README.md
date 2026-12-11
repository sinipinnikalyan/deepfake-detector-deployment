# Deepfake Video Detector

Streamlit inference application for the **Multi-Domain Feature Fusion Framework for Synthetic Media Detection**.

## Model pipeline

- **Spatial features:** EfficientNet-B0
- **Noise/artifact features:** fixed 3-kernel SRM high-pass filters followed by a CNN
- **Feature fusion:** 1536 → 512 dimensions
- **Temporal modeling:** 2-layer bidirectional LSTM with attention pooling
- **Output:** REAL / FAKE probability and temporal attention visualization

The app runs inference on CPU. It samples up to 20 frames, detects faces with MTCNN, resizes crops to 224×224, and passes the sequence to the trained model.

## Repository layout

```text
.
├── app.py
├── inference/
│   ├── __init__.py
│   └── predictor.py
├── models/
│   ├── __init__.py
│   └── deepfake_model.py
├── preprocessing/
│   ├── __init__.py
│   └── srm_filter.py
├── saved_models/
│   └── best_deepfake_model.pth
├── .streamlit/config.toml
├── .dockerignore
├── .gitattributes
├── Dockerfile
└── requirements.txt
```

## Run locally

Requires Python 3.11 and Git LFS.

```powershell
git lfs install
git clone https://github.com/sinipinnikalyan/deepfake-detector-deployment.git
cd deepfake-detector-deployment
git lfs pull

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Deploy to Hugging Face Spaces

This repository uses the **Docker Space SDK** because it gives explicit control over the Python runtime and system packages.

1. Create a new Hugging Face Space and select **Docker** as the SDK.
2. Add the Space as a Git remote or mirror this repository to the Space.
3. Ensure the actual model checkpoint is present in Git LFS storage and that `git lfs ls-files` lists it.
4. Push the repository to the Space. The Dockerfile starts Streamlit on port 7860.

Do not deploy until the model LFS object has been uploaded successfully. A Git LFS pointer alone is not the model weights.

## Model checkpoint

Expected path: `saved_models/best_deepfake_model.pth`

The checkpoint is tracked with Git LFS. The current source repository contains a pointer for a 33,683,442-byte object. The pointer has been included here, but the binary LFS object must still be uploaded to this deployment repository (for example, by running `git lfs pull` in the source clone and then `git lfs push origin main` from this deployment clone after copying the real checkpoint).

## Configuration and limits

- Streamlit upload limit is configured to 200 MB.
- CPU-only PyTorch wheels are used.
- Uploaded videos are written to a temporary file for inference and deleted after the run.
- This repository has not yet passed a full live inference/deployment test. Validate the checkpoint, install, and a sample-video prediction before sharing it publicly.

## Important

The reported evaluation figures in the app are the values recorded by the project; they are not a guarantee of performance on arbitrary videos or unseen manipulation methods. Treat predictions as model outputs, not definitive forensic proof.
