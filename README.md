# Wheat Seeds Classification — End-to-End MLOps

**Author: Hasan Syed**

A three-class deep learning classifier that identifies Kama, Rosa and Canadian wheat from seven geometric kernel measurements. Includes the actual source data, executed Jupyter notebook, trained Keras model, three tracked tuning experiments, held-out evaluation and interactive Streamlit app.

## Results from included training run

- Source: supplied `train_seeds.csv`, containing 199 original UCI measurements (66 Kama, 68 Rosa, 65 Canadian); no rows removed. The other 11 original UCI rows are not used.
- Stratified split: 119 training / 40 validation / 40 test.
- Selected `compact`: dense layers of 16 and 8 units, dropout 0, Adam learning rate 0.003. All three candidates tied on validation macro F1, so the lowest validation log loss selected compact.
- Validation macro F1: 0.8745. Test accuracy: 38/40 = **95.00%**.
- Test macro precision: 0.9556; macro recall: 0.9524; macro F1: 0.9505; macro one-vs-rest ROC-AUC: 0.9981. AUC reflects ranking, not zero classification errors.
- Both test mistakes were Kama kernels classified as Canadian. Only 40 test rows; external generalization is not established.

## Architecture

```mermaid
flowchart LR
 A[UCI data] --> B[Validate and explore]
 B --> C[Stratified 60/20/20 split]
 C --> D[Train-only normalization]
 D --> E[Keras neural networks]
 E --> F[MLflow tracking]
 F --> G[Select by validation macro F1]
 G --> H[Held-out test evaluation]
 H --> I[Export model.keras]
 I --> J[Streamlit inference]
```

## Quick start — use the already trained model

The ZIP contains all model artifacts and data. Extract it and open a terminal inside `wheat_seeds_mlops` (where `app.py` lives). Use Python 3.12, the version used to train and test this project. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On macOS/Linux: `python3.12 -m venv .venv`, `source .venv/bin/activate`, then the same pip and Streamlit commands. TensorFlow CPU wheel availability depends on platform; Streamlit Community Cloud runs Linux. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` without altering machine security settings.

Open http://localhost:8501. Select a sample variety or type any seven measurements and click **Classify kernel**. The app shows all three scores, a training-range warning when appropriate, real test metrics, visualizations and methodology.

## Reproduce training, notebook and MLflow

Install training dependencies into the same virtual environment:

```bash
python -m pip install -r requirements-dev.txt
python relocate_mlflow.py
python -m notebook Wheat_Seeds_MLOps.ipynb
```

Select Kernel > Restart Kernel and Run All Cells. The notebook includes explanatory Markdown, actual saved outputs, code and plots. An equivalent command-line script is available:

```bash
python train.py
```

Re-running will overwrite the exported model and charts and add MLflow runs. The shipped executed notebook records the original run. `execute_notebook.py` is an optional in-process runner that captures cell outputs without requiring a kernel network socket; normal Jupyter works on a local machine. `make_notebook.py` regenerates the sources and clears notebook outputs, so do not run it unless editing the source. Numerical results may vary across platforms.

### MLflow UI

The included `mlruns/` folder contains the actual three completed training runs and separate held-out evaluation run, their parameters, epoch metrics and artifacts. Because MLflow stores absolute artifact paths, relocate the file-store metadata after cloning/extracting:

```bash
python relocate_mlflow.py
mlflow ui --backend-store-uri ./mlruns
```

Open http://localhost:5000, select **Wheat Seeds Classification**, and compare `compact`, `balanced` and `wide`. Open `held-out-evaluation` for test metrics and saved artifacts. The `selected_training_run` parameter links the evaluation to the winning candidate. The model file itself contains the training-fitted normalization layer; no separate scaler is needed.

## Verification

```bash
python -m unittest discover -s tests -v
```

The tests check data shape and labels, saved model reload and probability agreement against recorded test outputs, and Streamlit UI inference, sample selection and invalid compactness handling. `artifacts/` contains all original charts, predictions, model files and evaluation metrics.

## GitHub submission and cloud deployment

The assignment requires real GitHub and deployed app URLs. No remote account was connected or authorized in the execution environment, so these must be created through your account. **Already trained: do not retrain in the cloud.**

1. Create an empty repository at https://github.com/new named `wheat-seeds-mlops` (private until ready to share; ensure your instructor can access it).
2. From this project folder (not its parent), use Git:

   ```bash
   git init
   git add .
   git commit -m "Complete wheat seeds MLOps pipeline"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/wheat-seeds-mlops.git
   git push -u origin main
   ```

   Replace `YOUR_USERNAME` with your GitHub username. Alternatively, upload the extracted project files/folders using GitHub's web interface. Do not upload the ZIP itself or the virtual environment. Confirm the repository contains `app.py`, `schema.py`, `requirements.txt`, `data/`, `artifacts/model.keras`, all other artifacts, the executed notebook and `mlruns/`.
3. Sign in at https://share.streamlit.io/ with GitHub. Select **Create app**, choose your repo and `main`, and set the entry point to `app.py`.
4. In **Advanced settings**, select Python 3.12 and deploy. If your professor needs public access, configure sharing appropriately; keep the repository private if preferred and explicitly grant necessary access.
5. Test the actual deployed URL with an example and a new input. Submit that live URL and your GitHub repository URL, plus the executed notebook and source code.

Official documentation: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Files

| Path | Purpose |
| --- | --- |
| `Wheat_Seeds_MLOps.ipynb` | Executed notebook with explanatory Markdown |
| `train.py` | Equivalent CLI training and export script |
| `schema.py` | Shared feature ordering and class mapping |
| `app.py` | Interactive prediction and model performance dashboard |
| `data/train_seeds.csv` | Student-provided data (199 UCI rows) |
| `artifacts/` | Models, metrics, visualizations, sample predictions |
| `mlruns/` | Genuine MLflow experiment tracking history |
| `requirements.txt` | Deployment dependencies |
| `requirements-dev.txt` | Training and development dependencies |
| `relocate_mlflow.py` | Repairs local artifact URIs after moving the project |
| `tests/test_project.py` | Automated smoke and consistency tests |
| `DEMO.md` | Demo walkthrough and talking points |

## Data attribution and limitations

Source: Charytanowicz, M., Niewczas, J., Kulczycki, P., Kowalski, P., and Lukasik, S. (2010). *Seeds* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5H30K. CC BY 4.0. The supplied CSV is a 199-row subset of the original UCI data, the underlying dataset of the instructor's approved Kaggle listing; all supplied rows match the UCI data. See `data/README.md` for the exact URL and column mapping.

The model is limited to three varieties and a small sample measured under laboratory conditions. Probability scores are not calibrated guarantees. Real-world adoption would require representative new samples, external validation and monitoring/retraining. Input range warnings are rudimentary drift checks; a production system should monitor feature distributions and labeled performance over time. Do not mistake a high ROC-AUC for 100% accuracy.
