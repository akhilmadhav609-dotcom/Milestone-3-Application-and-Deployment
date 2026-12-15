# Milestone 3 — Music Genre Classification
Akhil Amaravadhi | A00096718

## 1. Export from Colab
Open `A00096718_Milestone3_Export.ipynb`. All existing Milestone 2 cells and outputs are retained. Run only the appended export code if the original runtime and `fma_milestone_outputs/` are available. If the runtime expired, restore the original `best_cnn.pt` and `training_normalisation.npz` into that folder first; the export cell can recover the three validation feature inputs from the pinned Hugging Face dataset if they are no longer in memory. If original weights were lost, a new complete training run is necessary; report its actual results rather than claiming it is the original checkpoint. Download `Milestone3_Model_Artifacts.zip` from Colab. Do not use the test set. The archive includes CPU model state, training-only normalisation, configuration, label order, three exact pooled validation track inputs, eight-class reference probabilities, hashes and available training evidence.

## 2. Windows / VS Code setup
Extract the application ZIP and open the `Milestone3` folder in VS Code. Put `Milestone3_Model_Artifacts.zip` in that folder. Use Python 3.11 or 3.12. Run these PowerShell commands from the folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe prepare_artifacts.py Milestone3_Model_Artifacts.zip
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000/ in a browser. Keep the first terminal running. In a second PowerShell terminal in the same folder:

```powershell
.\.venv\Scripts\python.exe run_evidence.py
```

The default `unseen_inputs/` contains three original procedurally composed 30-second WAV clips, not recordings from FMA. These demonstrate handling of new inputs, not accuracy on real music. For a stronger real-world demonstration use at least three own recordings or independently sourced, licensed audio files whose provenance confirms they are outside FMA. Put them in a separate directory and record creator/source, licence and why they are unseen in `docs/input_provenance.csv`; then use:

```powershell
.\.venv\Scripts\python.exe run_evidence.py --inputs real_unseen_inputs
```

No dataset or training notebook is needed for local inference after extracting the artifact archive. Model weights are not provided in the application ZIP because notebook output does not contain them.

## 3. Architecture
![Architecture](docs/architecture.svg)

| Component | Location | Function |
|---|---|---|
| Browser | `templates/index.html`, `static/style.css` | Upload clip or feature array; show predicted genre, confidence, all probabilities and CPU time. |
| Flask | `app.py` | GET `/`, POST `/predict` for HTML and `/api/predict` for JSON; validate upload and return errors. |
| Inference | `inference.py` | Audio decoding, resampling, overlapping log-mel windows, pooling, training normalisation, model execution, averaging probabilities. |
| CNN | `inference.py`, `artifacts/model_weights.pt` | Original three convolutional blocks, dense layer, eight output logits. |
| Configuration | `artifacts/config.json`, `labels.json`, `training_normalisation.npz`, `manifest.json` | Model settings, class order, training statistics and integrity checks. |

## 4. Testing and evidence
`run_evidence.py` sends real HTTP requests to the local Flask application. The `evidence/` folder is populated only when run, with:

| File | Evidence |
|---|---|
| `parity_check.csv` | Three track IDs, notebook/app predicted classes and confidence, maximum absolute probability difference, rounded 3-decimal comparison and status. |
| `parity_probabilities.csv` | All eight notebook and application probabilities for each input (24 comparisons). |
| `unseen_predictions.csv` | Each independent audio file, SHA-256, genre, confidence, eight probabilities, windows and CPU time. |
| `invalid_inputs.csv` | Wrong extension, empty file and corrupt file with HTTP status and error. |
| `cpu_timing.json` | Five CPU predictions after warm-up; first measured and median latency. |
| `01_input_interface.png` | Actual browser upload screen. |
| `01_parity_*.png` | Actual result screenshots for the three parity tracks. |
| `02_unseen_*.png` | Actual result screenshots for every unseen file. |
| `03_invalid_input.png` | Actual browser error response. |
| `test_summary.json` | Pass counts and timing summary. |

Parity compares the same complete pooled spectrogram tracks (NPY files) exported by Colab, not re-decoded MP3s. The notebook computes CPU reference probabilities from the original checkpoint independently; when the old GPU predictions remain in memory it also checks agreement. The app passes if the predicted class matches and all absolute probability differences are at most 0.0005. The table separately reports exact equality after rounding to three decimals (rounding boundaries can differ even within tolerance). Check that the table passes rather than assuming that it will. CPU timing includes decoding, feature preparation, inference and aggregation but excludes server startup and HTTP transfer. Run on the laptop itself for the required laptop timing; do not report a different machine's latency.

## 5. Limitations and provenance
Milestone 2 executed results: selected B_finetune_light, epoch 2, validation accuracy 0.512138 and macro F1 0.509374. These are historical validation metrics, not deployment test results. Test partition remains untouched. The raw-audio adapter follows the published FMA-small pipeline (32 kHz, 3-second windows, 1.5-second overlap, 1024 FFT, 320 hop, 128 mel bins, Slaney normalisation, natural log with 1e-9, 300 frames). It uses SoundFile decoding, torchaudio resampling, HTK mel scale and a minimum RMS of 0.0001; these latter implementation choices are not confirmed against the exact dataset generation code. The parity test validates the trained-model path on identical features, not exact reproduction of the original raw-audio extractor. Model confidence is not calibrated and unfamiliar or mixed genres may be misclassified. No ground-truth accuracy is claimed for the unseen clips. The application is local-only and uses Flask's development server for coursework demonstration, not production hosting.

Sources: https://huggingface.co/datasets/minhqng/fma-small ; https://github.com/minhqng/fma-small-audio-pipeline .
