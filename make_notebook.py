"""Build the notebook and equivalent CLI script without third-party dependencies."""
import json
from pathlib import Path
cells=[]
def section(markdown, code):
    cells.extend([dict(cell_type='markdown',metadata={},source=markdown.splitlines(True)),dict(cell_type='code',metadata={},source=code.splitlines(True),execution_count=None,outputs=[])])
section('''# Wheat Seeds Classification | MLOps Final Project
**Hasan Syed**

**Objective:** build a reproducible multiclass deep learning pipeline for distinguishing Kama, Rosa and Canadian wheat kernels by seven geometrical measurements. The workflow covers acquisition, data preparation, visualization, training, hyperparameter comparison, MLflow tracking, evaluation, model export and inference.

Data: [UCI Seeds](https://archive.ics.uci.edu/dataset/236/seeds), the original source of the [approved Kaggle Wheat Seeds dataset](https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci). UCI citation: Charytanowicz et al. (2010), Seeds [Dataset], doi:10.24432/C5H30K, CC BY 4.0. The included training CSV was provided by the student; all 199 rows match the original UCI data. The 11 original rows absent from the CSV are not used.

## 1. Environment and reproducibility
We use Python 3.12, TensorFlow/Keras for the neural network, scikit-learn for stratified splitting and metrics, and MLflow for logging. The fixed random seed supports reproducibility; numerical results can still vary across platforms.''','''import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, classification_report,
                             ConfusionMatrixDisplay, log_loss, roc_auc_score, RocCurveDisplay)
from schema import FEATURES, CLASSES, DISPLAY_NAMES
from IPython.display import display, Image
SEED = 42
ROOT = Path.cwd()
OUT = ROOT / 'artifacts'
OUT.mkdir(exist_ok=True)
tf.keras.utils.set_random_seed(SEED)
print('Python:', sys.version.split()[0], '| TensorFlow:', tf.__version__, '| MLflow:', mlflow.__version__)
''')
section('''## 2. Data collection and preprocessing
The supplied CSV includes 199 rows, seven measured features and the Type column. Rename the source columns to the shared inference schema. Check shape, types, missing values, class IDs and duplicate feature vectors. Remove duplicates and any conflicting labels before splitting. Convert source labels 1–3 to internal labels 0–2 for the softmax output. The dataset fingerprint makes the training input traceable.''','''data_path = ROOT / 'data' / 'train_seeds.csv'
raw = pd.read_csv(data_path)
source_columns = ['Area','Perimeter','Compactness','Kernel.Length','Kernel.Width','Asymmetry.Coeff','Kernel.Groove','Type']
assert set(raw.columns) == set(source_columns), 'Unexpected CSV schema.'
raw = raw[source_columns].rename(columns=dict(zip(source_columns, FEATURES+['class_id'])))
print('Raw shape:', raw.shape)
print('Missing by column:'); display(raw.isna().sum().to_frame('missing'))
assert raw.shape == (199, 8), 'Unexpected source shape; check data provenance.'
assert set(raw.class_id) == {1,2,3}
assert np.isfinite(raw.to_numpy()).all(), 'Non-finite values detected.'
conflict = raw.groupby(FEATURES).class_id.transform('nunique').gt(1)
df = raw.loc[~conflict].drop_duplicates(subset=FEATURES).reset_index(drop=True).copy()
df['label'] = df.class_id - 1
df['variety'] = df.label.map(dict(enumerate(CLASSES)))
sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
print('Rows after cleaning:',len(df),'| Removed:',len(raw)-len(df))
print('Data SHA-256:', sha)
display(df.head()); display(df[FEATURES].describe().round(4))
''')
section('''## 3. Exploratory data analysis
Compare class frequencies, feature distributions and relationships. Area and perimeter may be correlated; compactness is dimensionless. The scatter plot illustrates whether classes separate on two measurements. EDA describes the source dataset, not a basis for manual model tuning on test labels.''','''plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
colors = ['#C68935','#427A62','#57799C']
def save_show(fig, name):
    fig.tight_layout(); fig.savefig(OUT/name, dpi=150, bbox_inches='tight'); display(Image(filename=str(OUT/name))); plt.close(fig)
fig, ax = plt.subplots(figsize=(6.5,3.6))
counts = df.variety.value_counts().reindex(CLASSES)
ax.bar(CLASSES, counts, color=colors); ax.bar_label(ax.containers[0]); ax.set(ylim=(0,82),ylabel='Kernels',title='Class balance')
save_show(fig,'class_balance.png')
fig, axes = plt.subplots(2,4,figsize=(13,6)); axes=axes.ravel()
for ax, feature, title in zip(axes, FEATURES, DISPLAY_NAMES):
    for name,c in zip(CLASSES,colors):
        ax.hist(df.loc[df.variety==name,feature],bins=12,alpha=.5,label=name,color=c)
    ax.set_title(title)
axes[-1].axis('off'); handles, labels = axes[0].get_legend_handles_labels(); axes[-1].legend(handles, labels, loc='center', frameon=False)
save_show(fig,'feature_distributions.png')
fig, ax = plt.subplots(figsize=(7.2,6)); corr=df[FEATURES].corr(); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r'); ax.set_xticks(range(7),DISPLAY_NAMES,rotation=45,ha='right'); ax.set_yticks(range(7),DISPLAY_NAMES)
for i in range(7):
    for j in range(7): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',color='white' if abs(corr.iloc[i,j])>.65 else 'black',fontsize=9)
fig.colorbar(im,ax=ax,shrink=.7); ax.set_title('Pearson feature correlations'); save_show(fig,'correlation.png')
fig, ax=plt.subplots(figsize=(6.5,4.2))
for name,c in zip(CLASSES,colors):
    g=df[df.variety==name]; ax.scatter(g.area,g.groove_length,label=name,color=c,alpha=.85,edgecolor='white',linewidth=.4)
ax.set(xlabel='Area',ylabel='Kernel groove length',title='Kernel geometry by variety'); ax.legend(); save_show(fig,'scatter.png')
''')
section('''## 4. Train, validation and held-out test split
Use a reproducible stratified 60/20/20 split. Class proportions stay balanced. The validation set selects the model; the test set is held aside until selection finishes. The Keras Normalization layer will learn mean and variance **only from training rows** and travel with the exported model, so live inputs receive the same transformations.''','''train, temporary = train_test_split(df, test_size=.4, stratify=df.label, random_state=SEED)
val, test = train_test_split(temporary, test_size=.5, stratify=temporary.label, random_state=SEED)
def arrays(frame):
    return frame[FEATURES].to_numpy(dtype=np.float32), frame.label.to_numpy(dtype=np.int32)
X_train,y_train=arrays(train); X_val,y_val=arrays(val); X_test,y_test=arrays(test)
assert not (set(train.index)&set(val.index) or set(train.index)&set(test.index) or set(val.index)&set(test.index))
split_counts = pd.DataFrame({k: v.variety.value_counts().reindex(CLASSES) for k,v in [('train',train),('validation',val),('test',test)]})
display(split_counts); split_counts.to_csv(OUT/'split_counts.csv')
# Only training ranges/statistics are used to configure live input defaults and range warnings.
feature_stats = {f:{'min':float(train[f].min()),'max':float(train[f].max()),'median':float(train[f].median())} for f in FEATURES}
(OUT/'feature_stats.json').write_text(json.dumps(feature_stats,indent=2))
def batch_ds(X,y,shuffle=False):
    ds=tf.data.Dataset.from_tensor_slices((X,y))
    if shuffle: ds=ds.shuffle(len(X),seed=SEED,reshuffle_each_iteration=True)
    options=tf.data.Options(); options.threading.private_threadpool_size=2; options.threading.max_intra_op_parallelism=1
    return ds.batch(16).with_options(options).prefetch(1)
''')
section('''## 5. Deep learning model and hyperparameter tuning
All candidates have two ReLU hidden layers, dropout and a three-unit softmax output. Sparse categorical cross-entropy compares integer labels with predicted class probabilities. Adam updates the weights. We test three configurations (hidden size, dropout and learning rate) and use early stopping on validation loss to reduce overfitting; validation macro F1 is the selection criterion, with lower validation log loss as a tie-breaker. Model choice does not access test labels.

MLflow records hyperparameters, seed, data fingerprint, epoch-by-epoch loss and accuracy, validation metrics, each candidate architecture/model and its training graph.''','''from sklearn.metrics import f1_score
mlflow.set_tracking_uri((ROOT/'mlruns').as_uri())
mlflow.set_experiment('Wheat Seeds Classification')
configs = [
    {'name':'compact', 'units1':16,'units2':8,'dropout':0.0,'learning_rate':0.003},
    {'name':'balanced', 'units1':32,'units2':16,'dropout':0.15,'learning_rate':0.002},
    {'name':'wide', 'units1':64,'units2':32,'dropout':0.25,'learning_rate':0.001},
]
def build_model(cfg):
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(SEED)
    norm=tf.keras.layers.Normalization(name='train_only_normalization'); norm.adapt(X_train)
    model=tf.keras.Sequential([
        tf.keras.Input(shape=(7,),name='kernel_measurements'),norm,
        tf.keras.layers.Dense(cfg['units1'],activation='relu'),
        tf.keras.layers.Dropout(cfg['dropout']),
        tf.keras.layers.Dense(cfg['units2'],activation='relu'),
        tf.keras.layers.Dense(3,activation='softmax',name='variety_probabilities')],name=cfg['name'])
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg['learning_rate']),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    return model
build_model(configs[1]).summary()
rows=[]; candidate_dir=OUT/'candidates'; candidate_dir.mkdir(exist_ok=True)
for cfg in configs:
    with mlflow.start_run(run_name=cfg['name']) as run:
        mlflow.log_params({**cfg,'seed':SEED,'max_epochs':120,'batch_size':16,'data_sha256':sha,'train_rows':len(train),'val_rows':len(val)})
        model=build_model(cfg)
        hist=model.fit(batch_ds(X_train,y_train,True),validation_data=batch_ds(X_val,y_val),epochs=120,verbose=0,
                       callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=15,restore_best_weights=True)])
        for epoch in range(len(hist.epoch)):
            mlflow.log_metrics({k:float(v[epoch]) for k,v in hist.history.items()},step=epoch)
        vp=model(X_val,training=False).numpy(); vf=f1_score(y_val,vp.argmax(1),average='macro'); vl=log_loss(y_val,vp,labels=[0,1,2])
        result={**cfg,'validation_accuracy':float(accuracy_score(y_val,vp.argmax(1))), 'validation_macro_f1':float(vf),'validation_log_loss':float(vl),'epochs_run':len(hist.epoch),'run_id':run.info.run_id}
        mlflow.log_metrics({k:result[k] for k in ['validation_accuracy','validation_macro_f1','validation_log_loss','epochs_run']})
        model.save(candidate_dir/f"{cfg['name']}.keras"); mlflow.log_artifact(str(candidate_dir/f"{cfg['name']}.keras"))
        pd.DataFrame(hist.history).to_csv(OUT/f"history_{cfg['name']}.csv",index_label='epoch')
        fig,axes=plt.subplots(1,2,figsize=(9,3.5))
        for ax,metric in zip(axes,['loss','accuracy']):
            ax.plot(hist.history[metric],label='train'); ax.plot(hist.history['val_'+metric],label='validation'); ax.set(xlabel='Epoch',title=metric.title()); ax.legend()
        fig.suptitle(cfg['name'].title()); save_show(fig,f"history_{cfg['name']}.png")
        mlflow.log_artifact(str(OUT/f"history_{cfg['name']}.png")); mlflow.log_artifact(str(OUT/f"history_{cfg['name']}.csv"))
        rows.append(result)
        print(cfg['name'],'validation macro F1:',round(vf,4))
comparison=pd.DataFrame(rows).sort_values(['validation_macro_f1','validation_log_loss'],ascending=[False,True]).reset_index(drop=True)
comparison.to_csv(OUT/'experiments.csv',index=False); display(comparison.drop(columns='run_id').round(4))
fig,ax=plt.subplots(figsize=(6.5,3.5)); ax.bar(comparison.name,comparison.validation_macro_f1,color=colors); ax.set(ylim=(0,1.06),ylabel='Macro F1',title='Validation performance by configuration'); ax.bar_label(ax.containers[0],fmt='%.3f'); save_show(fig,'experiment_comparison.png')
''')
section('''## 6. Final held-out evaluation
Load the best validation configuration and evaluate once against the untouched test set. Accuracy measures the fraction correctly classified; macro precision, recall and F1 weight each class equally. One-vs-rest ROC-AUC summarizes ranking performance. The confusion matrix shows actual versus predicted variety and identifies mistakes.''','''winner=comparison.iloc[0]
model=tf.keras.models.load_model(candidate_dir/f"{winner['name']}.keras")
probs=model(X_test,training=False).numpy(); pred=probs.argmax(1)
precision,recall,f1,_=precision_recall_fscore_support(y_test,pred,average='macro',zero_division=0)
metrics={'selected_model':str(winner['name']),'selected_run_id':str(winner.run_id),'seed':SEED,'test_rows':len(test),'accuracy':float(accuracy_score(y_test,pred)), 'macro_precision':float(precision),'macro_recall':float(recall),'macro_f1':float(f1),'macro_roc_auc_ovr':float(roc_auc_score(y_test,probs,multi_class='ovr',average='macro')),'test_log_loss':float(log_loss(y_test,probs,labels=[0,1,2])),'data_sha256':sha}
report=classification_report(y_test,pred,labels=[0,1,2],target_names=CLASSES,output_dict=True,zero_division=0)
print('Selected model:',winner['name']); display(pd.DataFrame(report).T.round(4)); display(pd.Series(metrics))
fig,ax=plt.subplots(figsize=(5.5,4.7)); ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=CLASSES,cmap='Greens',colorbar=False,ax=ax); ax.set_title('Held-out test confusion matrix'); save_show(fig,'confusion_matrix.png')
fig,ax=plt.subplots(figsize=(6,4.6))
for i,name in enumerate(CLASSES): RocCurveDisplay.from_predictions((y_test==i).astype(int),probs[:,i],name=name,ax=ax)
ax.plot([0,1],[0,1],ls='--',color='gray'); ax.set_title('One-vs-rest test ROC curves'); save_show(fig,'roc_curves.png')
results=test[FEATURES+['variety']].copy(); results['prediction']=[CLASSES[i] for i in pred]
for i,name in enumerate(CLASSES): results[f'p_{name}']=probs[:,i]
results.to_csv(OUT/'test_predictions.csv',index=False)
pd.DataFrame(report).T.to_csv(OUT/'classification_report.csv')
''')
section('''## 7. Export and track the selected model
The `.keras` file contains the network, learned weights and normalization. The deployment app loads that exact file and supplies measurements in the same order. Log actual held-out metrics in a separate evaluation run, referencing the selected training run. Record test predictions, feature statistics and plots as artifacts.''','''model.save(OUT/'model.keras')
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
with mlflow.start_run(run_name='held-out-evaluation') as run:
    mlflow.log_params({'selected_training_run':winner.run_id,'selected_model':winner['name'],'test_rows':len(test),'data_sha256':sha})
    mlflow.log_metrics({k:v for k,v in metrics.items() if isinstance(v,(float,int)) and k not in ['seed','test_rows']})
    for file in OUT.iterdir():
        if file.is_file(): mlflow.log_artifact(str(file))
    eval_run=run.info.run_id
print('Evaluation run ID:',eval_run)
print('Saved model:',OUT/'model.keras')
''')
section('''## 8. Inference smoke test and monitoring plan
Use the first held-out row as a reproducible demonstration. Compare the saved model output with the in-memory model; confirm probability scores sum to one. In production, monitor values outside training ranges, feature drift, missing values and performance on newly labeled kernels. Retrain and compare against the deployed model when performance worsens. This small laboratory dataset cannot establish accuracy for other wheat varieties or measurement techniques. The score is a model output, not a guarantee.''','''loaded=tf.keras.models.load_model(OUT/'model.keras')
example=X_test[:1]; scores=loaded(example,training=False).numpy()[0]
assert np.allclose(scores,probs[0],atol=1e-6)
assert np.isclose(scores.sum(),1.0,atol=1e-6)
print('Example measurements:',dict(zip(FEATURES,example[0].tolist())))
print('Actual:',CLASSES[y_test[0]],'| Predicted:',CLASSES[scores.argmax()])
display(pd.DataFrame({'variety':CLASSES,'model_score':scores}))
print('Reload/inference smoke test passed.')
''')
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}},'nbformat':4,'nbformat_minor':4}
Path('Wheat_Seeds_MLOps.ipynb').write_text(json.dumps(nb,indent=1))
parts=['# Auto-generated from Wheat_Seeds_MLOps.ipynb. Run from the repository root.']
for cell in cells:
    if cell['cell_type']=='markdown': parts.extend('# '+line for line in ''.join(cell['source']).splitlines())
    else: parts.append(''.join(cell['source']))
Path('train.py').write_text('\n\n'.join(parts))
