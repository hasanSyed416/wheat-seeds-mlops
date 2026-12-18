# Final project demonstration guide

**Hasan Syed — Wheat Seeds Classification**

## Before presenting
- Start `python -m streamlit run app.py` and open http://localhost:8501 (or the actual deployed URL).
- Run `python relocate_mlflow.py`, then `mlflow ui --backend-store-uri ./mlruns`; open http://localhost:5000.
- Open the executed notebook. Have the actual GitHub and Streamlit URLs ready once deployed.

## Suggested 5–7 minute speaking script

**1. Problem and data (~45 sec)**
"Our goal is to identify the variety of a wheat kernel from numerical measurements. We used the supplied train_seeds.csv, a 199-row subset of the original UCI dataset, with 66 Kama, 68 Rosa and 65 Canadian kernels. It measures area, perimeter, compactness, kernel length and width, asymmetry coefficient and groove length."

**2. Data preparation and visualization (~60 sec)**
"We checked for missing and duplicate rows and verified the labels. We split the data with stratification: 119 training, 40 validation and 40 held-out test samples. Our normalization layer learns only from the training subset to avoid leakage. The class count plot shows nearly balanced classes, and feature histograms, correlation and scatter plots show useful differences between varieties."

**3. Deep learning architecture (~60 sec)**
"We used a feedforward neural network rather than image models because the data is tabular. Our winning model uses a normalization layer, 16 ReLU units, no dropout, 8 ReLU units and a three-unit softmax output. Sparse categorical cross-entropy is the loss because there are three integer-coded classes. Adam updates the weights. Early stopping prevents unnecessary training."

**4. MLflow demonstration (~60 sec)**
"MLflow logs the training parameters, metrics at every epoch and the model files. We compared three combinations of hidden-layer widths, dropout and learning rate. All three candidates recorded validation macro F1 of 0.8745. Compact had the lowest validation log loss (0.2793), so we chose it using the predetermined tie-breaker. We evaluated it on the test set only after model selection."
Open MLflow experiment → select three training runs → compare parameters, accuracy/loss curves and `validation_macro_f1`. Open held-out-evaluation run to show evaluation metrics and selected run link.

**5. Results (~60 sec)**
"The held-out test accuracy was 95%, with 38 of 40 predictions correct. Macro F1 was 0.951. The confusion matrix shows both errors occurred when Kama was classified as Canadian. Macro one-vs-rest ROC-AUC is 0.9981, which describes score ranking and doesn't mean every discrete class prediction was correct. The dataset is small, so we cannot assume this result applies to all future samples."

**6. Live inference and deployment (~60 sec)**
"The `.keras` artifact contains the same normalization and learned weights used in training. In our app, seven measurements go directly to that model. I'll load a held-out example, classify it, then change the values to show a new inference. The app shows the predicted variety, scores for all three classes and warnings for measurements outside training ranges."
Demonstrate on the actual cloud app once deployed. Show performance tab and GitHub README/dependencies.

**7. Wrap-up (~30 sec)**
"We completed the whole lifecycle: validated source data, visualized patterns, trained and compared models, tracked experiments, evaluated a held-out set and exported the selected model for inference. Next steps would be to collect representative new measurements and monitor data drift and performance before retraining."

## Likely questions
- **Why not CNN?** These are seven numeric features, not raw images.
- **Why stratify?** Maintain equal proportions of the three classes in every split.
- **Why macro F1?** We care about each variety equally; macro F1 averages the per-class F1 scores.
- **What is MLflow?** An experiment tracker for hyperparameters, metrics, artifacts and run comparisons.
- **Where is the scaler?** The trained Keras Normalization layer is embedded inside the deployed model.
- **What does dropout do?** Randomly masks hidden activations during training to discourage overfitting; disabled for inference.
- **Why not use the test set for tuning?** That would bias the reported final performance estimate.
- **How was the model deployed?** The app loads the saved Keras model; GitHub and Streamlit Community Cloud are the documented deployment path. Only claim live deployment once the URL is actually created and tested.
