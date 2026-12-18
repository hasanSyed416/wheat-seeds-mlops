"""Interactive inference dashboard; loads the trained Keras model, never retrains it."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from schema import ROOT, FEATURES, CLASSES, DISPLAY_NAMES

OUT=ROOT/'artifacts'
st.set_page_config(page_title='Wheat Seed Classifier',page_icon='🌾',layout='wide')
st.title('Wheat seed classifier')
st.caption('Identify Kama, Rosa or Canadian wheat from seven kernel measurements.')
required=['model.keras','metrics.json','feature_stats.json','test_predictions.csv']
if any(not (OUT/f).exists() for f in required):
    st.error('The trained model artifacts are missing. Run the training notebook before starting this app.'); st.stop()
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(OUT/'model.keras',compile=False)
model=load_model()
metrics=json.loads((OUT/'metrics.json').read_text())
stats=json.loads((OUT/'feature_stats.json').read_text())
examples=pd.read_csv(OUT/'test_predictions.csv')

def predict(values):
    row=np.asarray(values,dtype=np.float32).reshape(1,7)
    if not np.isfinite(row).all() or (row<=0).any(): raise ValueError('All seven measurements must be finite and positive.')
    if row[0,2]>1: raise ValueError('Compactness must be at most 1.')
    return model(row,training=False).numpy()[0]

def set_example():
    chosen=st.session_state['sample']
    values={f:stats[f]['median'] for f in FEATURES} if chosen=='Training median' else examples.loc[examples.variety.eq(chosen)].iloc[0]
    for f in FEATURES: st.session_state['feature_'+f]=float(values[f])
    st.session_state.pop('last_prediction',None)

predict_tab, performance_tab, dataset_tab=st.tabs(['Classify a kernel','Model performance','Dataset & methodology'])
with predict_tab:
    left,right=st.columns([1.2,1],gap='large')
    with left:
        st.subheader('Kernel measurements')
        st.selectbox('Load example', ['Training median']+CLASSES, key='sample',on_change=set_example,help='The three named examples are individual held-out test rows; you can also enter new data manually.')
        with st.form('classify_form'):
            cols=st.columns(2)
            vals=[]
            for i,(f,label) in enumerate(zip(FEATURES,DISPLAY_NAMES)):
                key='feature_'+f
                if key not in st.session_state: st.session_state[key]=round(stats[f]['median'],4)
                vals.append(cols[i%2].number_input(label,min_value=0.0001,step=0.0001 if f=='compactness' else 0.01,format='%.4f',key=key,help=f"Training range: {stats[f]['min']:.4f}–{stats[f]['max']:.4f}"))
            submitted=st.form_submit_button('Classify kernel',type='primary',use_container_width=True)
        if submitted:
            try:
                p=predict(vals); st.session_state.last_prediction={'values':dict(zip(FEATURES,vals)),'scores':p.tolist()}
            except ValueError as exc:
                st.error(str(exc)); st.session_state.pop('last_prediction',None)
    with right:
        st.subheader('Prediction')
        prediction=st.session_state.get('last_prediction')
        if prediction is None:
            st.info('Enter the kernel measurements and select Classify kernel to see the result.')
        else:
            p=np.array(prediction['scores']); winner=int(p.argmax()); st.metric('Predicted wheat variety',CLASSES[winner]); st.metric('Top model score',f'{p[winner]:.1%}')
            for name,value in zip(CLASSES,p):
                st.write(f'{name} — {value:.1%}'); st.progress(float(value))
            outside=[DISPLAY_NAMES[i] for i,(f,v) in enumerate(prediction['values'].items()) if v<stats[f]['min'] or v>stats[f]['max']]
            if outside: st.warning('Outside the training range: '+', '.join(outside)+'. Interpret this prediction cautiously.')
            st.caption('Model scores are not calibrated guarantees. The classifier knows only the three supported varieties.')
            with st.expander('Measurements used for this prediction'):
                st.json(prediction['values'])
with performance_tab:
    st.subheader(f"Selected model: {metrics['selected_model'].title()}")
    st.caption(f"Held-out evaluation on {metrics['test_rows']} kernels. Selected using validation macro F1, not test metrics.")
    cols=st.columns(4)
    for col,label,key in zip(cols,['Accuracy','Macro F1','Macro precision','Macro recall'],['accuracy','macro_f1','macro_precision','macro_recall']): col.metric(label,f"{metrics[key]:.1%}")
    st.metric('Macro ROC-AUC (one-vs-rest)',f"{metrics['macro_roc_auc_ovr']:.3f}")
    a,b=st.columns(2)
    a.image(str(OUT/'confusion_matrix.png'),use_container_width=True); b.image(str(OUT/'roc_curves.png'),use_container_width=True)
    st.subheader('Validation experiment comparison')
    st.dataframe(pd.read_csv(OUT/'experiments.csv').drop(columns='run_id'),hide_index=True,use_container_width=True)
    st.image(str(OUT/'experiment_comparison.png'),use_container_width=True)
    with st.expander('Training curves'):
        st.image(str(OUT/f"history_{metrics['selected_model']}.png"),use_container_width=True)
    st.subheader('Per-class test metrics'); st.dataframe(pd.read_csv(OUT/'classification_report.csv',index_col=0).round(3),use_container_width=True)
with dataset_tab:
    st.markdown('The [UCI Seeds dataset](https://archive.ics.uci.edu/dataset/236/seeds) contains geometric kernel measurements from X-ray images. This project uses the supplied 199-row training CSV. It is the source of the approved [Kaggle dataset](https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci).')
    c1,c2=st.columns(2); c1.image(str(OUT/'class_balance.png'),use_container_width=True); c2.image(str(OUT/'scatter.png'),use_container_width=True)
    st.image(str(OUT/'feature_distributions.png'),use_container_width=True)
    st.image(str(OUT/'correlation.png'),use_container_width=True)
    st.markdown('**Lifecycle:** validate data → stratified train/validation/test split → training-only normalization → Keras dense network → three MLflow experiments → held-out evaluation → saved model → live inference.')
    st.dataframe(pd.read_csv(OUT/'split_counts.csv',index_col=0),use_container_width=True)
    st.caption('Dataset: Charytanowicz et al. (2010), Seeds [Dataset], UCI Machine Learning Repository. DOI: 10.24432/C5H30K. CC BY 4.0.')
    st.info('Limitations: small sample, only three varieties, laboratory measurement conditions and no external validation. Monitor input drift and performance on newly labeled kernels.')
