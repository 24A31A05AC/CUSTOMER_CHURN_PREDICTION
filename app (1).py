# ================================================================
# ChurnIQ - Universal Dataset Intelligence Platform
# Same ChurnIQ visual theme and eight-section navigation, dynamically
# driven by the uploaded CSV / Excel dataset.
# Run: streamlit run app_universal_churniq.py
# ================================================================
from pathlib import Path
import io, warnings, hashlib
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, mean_absolute_error, mean_squared_error, r2_score, confusion_matrix
from sklearn.inspection import permutation_importance

st.set_page_config(page_title="ChurnIQ | Dataset Intelligence", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
MAX_CATEGORIES=300

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--navy:#14263f;--blue:#315b86;--teal:#168f89;--ink:#243247;--muted:#718096;--line:#e6ebf1}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)} .stApp{background:#f5f7fa;color:#243247}
[data-testid="stAppViewContainer"] .stMarkdown,[data-testid="stAppViewContainer"] p,[data-testid="stAppViewContainer"] li,[data-testid="stAppViewContainer"] label{color:#344256}
[data-testid="stAppViewContainer"] h1,[data-testid="stAppViewContainer"] h2,[data-testid="stAppViewContainer"] h3{color:#14263f!important}
[data-testid="stSidebar"]{background:#14263f}[data-testid="stSidebar"] *{color:#f4f7fb!important}[data-testid="stSidebar"] .stRadio label{padding:7px 4px}
.block-container{padding-top:1.5rem;padding-bottom:2.5rem;max-width:1500px}h1,h2,h3{font-family:'Manrope',sans-serif!important;color:#14263f}h1{font-weight:800!important;letter-spacing:-.7px}
div[data-testid="stMetric"]{background:white;border:1px solid #e6ebf1;border-radius:12px;padding:16px 18px;box-shadow:0 2px 8px rgba(20,38,63,.035)}
div[data-testid="stMetricLabel"]{color:#718096;font-weight:600}div[data-testid="stMetricValue"]{color:#14263f;font-family:'Manrope',sans-serif}
div[data-testid="stDataFrame"]{border:1px solid #e6ebf1;border-radius:10px;overflow:hidden}.stButton button,.stDownloadButton button{border-radius:8px;font-weight:600}hr{border-color:#e6ebf1}
.section-kicker{color:#168f89;font-size:.76rem;font-weight:700;letter-spacing:1.3px;text-transform:uppercase}
</style>""",unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def read_dataset(file_bytes, filename):
    ext=Path(filename).suffix.lower()
    if ext=='.csv':
        err=None
        for enc in ('utf-8-sig','utf-8','latin1'):
            try: return pd.read_csv(io.BytesIO(file_bytes),encoding=enc,sep=None,engine='python')
            except Exception as e: err=e
        raise ValueError(f'Could not read CSV: {err}')
    if ext in ('.xlsx','.xls'): return pd.read_excel(io.BytesIO(file_bytes))
    raise ValueError('Upload CSV, XLSX, or XLS.')

def clean_data(df):
    d=df.copy();d.columns=[str(c).strip() for c in d.columns]
    if d.columns.duplicated().any(): raise ValueError('Duplicate column names found. Rename them and upload again.')
    d=d.dropna(how='all').dropna(axis=1,how='all').replace([np.inf,-np.inf],np.nan)
    for c in d.select_dtypes(include=['object','string']).columns:d[c]=d[c].replace(r'^\s*$',np.nan,regex=True)
    return d

def task_guess(s):
    x=s.dropna()
    if x.empty:return 'Classification'
    if pd.api.types.is_bool_dtype(x) or not pd.api.types.is_numeric_dtype(x):return 'Classification'
    return 'Classification' if x.nunique()<=15 else 'Regression'

def encoder():
    try:return OneHotEncoder(handle_unknown='ignore',sparse_output=True,max_categories=MAX_CATEGORIES)
    except TypeError:return OneHotEncoder(handle_unknown='ignore',sparse=True,max_categories=MAX_CATEGORIES)

def make_pipeline(X,task,model_name):
    nums=X.select_dtypes(include=['number','bool']).columns.tolist();cats=[c for c in X.columns if c not in nums];trs=[]
    if nums:trs.append(('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums))
    if cats:trs.append(('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',encoder())]),cats))
    prep=ColumnTransformer(trs,remainder='drop')
    if task=='Classification':
        models={'Random Forest':RandomForestClassifier(n_estimators=250,random_state=42,class_weight='balanced'), 'Extra Trees':ExtraTreesClassifier(n_estimators=250,random_state=42,class_weight='balanced'), 'Logistic Regression':LogisticRegression(max_iter=2000,class_weight='balanced')}
    else:models={'Random Forest':RandomForestRegressor(n_estimators=250,random_state=42),'Extra Trees':ExtraTreesRegressor(n_estimators=250,random_state=42),'Ridge Regression':Ridge()}
    return Pipeline([('preprocessor',prep),('model',models[model_name])])

def split(X,y,task,test_size):
    strat=None
    if task=='Classification':
        counts=y.value_counts()
        if len(counts)>1 and counts.min()>=2:strat=y
    return train_test_split(X,y,test_size=test_size,random_state=42,stratify=strat)

def chart(fig,height=360):
    fig.update_layout(height=height,paper_bgcolor='white',plot_bgcolor='white',font=dict(family='DM Sans',color='#344256'),margin=dict(l=20,r=20,t=45,b=20),legend_title_text='')
    fig.update_xaxes(showgrid=False,linecolor='#e6ebf1');fig.update_yaxes(gridcolor='#edf1f5',zeroline=False)
    return fig

def csv_bytes(df):return df.to_csv(index=False).encode('utf-8-sig')

def metric_pct(x):return f'{x*100:.1f}%'

# Sidebar and navigation retain the original ChurnIQ section names.
with st.sidebar:
    st.markdown('## ◈ ChurnIQ');st.caption('CUSTOMER INTELLIGENCE PLATFORM');st.markdown('---')
    st.markdown('### Dataset')
    uploaded=st.file_uploader('Upload dataset (CSV / Excel)',type=['csv','xlsx','xls'],key='main_upload',help='Upload any tabular dataset with a target column.')
    prediction_upload=st.file_uploader('New rows for prediction (optional)',type=['csv','xlsx','xls'],key='new_rows')
    st.markdown('---')
    page=st.radio('NAVIGATION',['Home','Customer Analysis','Customer Prediction','Risk Explorer','Explainability','Retention Recommendations','Model Performance','Project Information'])
    st.markdown('---');st.caption('Universal Dataset • Classification • Regression')

st.markdown('<div class="section-kicker">Customer intelligence platform</div>',unsafe_allow_html=True)
st.title('ChurnIQ')
st.write('Upload a dataset to explore its patterns, train a prediction model, assess risk, and understand model results. Dashboard values are calculated from the uploaded data.')
if uploaded is None:
    st.info('Upload a CSV or Excel dataset from the sidebar to begin.')
    st.markdown('**Workflow:** Upload dataset → select target → train model → explore predictions, risk, explanations and performance.')
    st.stop()
upload_signature = hashlib.sha256(uploaded.getvalue()).hexdigest()
if st.session_state.get('universal_upload_signature') != upload_signature:
    for key in ['universal_pipeline','universal_features','universal_metrics','universal_test_results','universal_X_test','universal_y_test','universal_importance','universal_train_filename','universal_target','universal_task','universal_model_choice']:
        st.session_state.pop(key, None)
    st.session_state['universal_upload_signature'] = upload_signature
try: raw=clean_data(read_dataset(uploaded.getvalue(),uploaded.name))
except Exception as e:st.error(str(e));st.stop()
if raw.empty or raw.shape[1]<2:st.error('The dataset needs at least two columns and at least one row.');st.stop()

# Persistent model configuration, shared by all dashboard pages.
with st.expander('Model setup — choose target and prediction type',expanded='universal_target' not in st.session_state):
    default_target=st.session_state.get('universal_target',raw.columns[-1])
    target=st.selectbox('Target column',list(raw.columns),index=list(raw.columns).index(default_target) if default_target in raw.columns else len(raw.columns)-1,key='target_picker')
    guessed=task_guess(raw[target])
    task=st.radio('Prediction type',['Classification','Regression'],index=0 if st.session_state.get('universal_task',guessed)=='Classification' else 1,horizontal=True,key='task_picker')
    choices=['Random Forest','Extra Trees','Logistic Regression'] if task=='Classification' else ['Random Forest','Extra Trees','Ridge Regression']
    prev=st.session_state.get('universal_model_choice',choices[0]);model_name=st.selectbox('Model algorithm',choices,index=choices.index(prev) if prev in choices else 0,key='model_picker')
    test_size=st.slider('Test data (%)',10,40,20,key='test_size')/100
    st.caption(f'Auto-detected suggestion: {guessed}. You can override it.')
    if st.button('Train / Update Model',type='primary',use_container_width=True):
        data=raw.dropna(subset=[target]).copy();X=data.drop(columns=[target]).copy();y=data[target].copy()
        X=X.dropna(axis=1,how='all');X=X.drop(columns=[c for c in X if X[c].nunique(dropna=False)<=1],errors='ignore')
        try:
            if X.empty:raise ValueError('No usable feature columns remain after selecting the target.')
            if task=='Classification':
                y=y.astype(str)
                if y.nunique()<2:raise ValueError('Classification requires at least two target classes.')
                if y.value_counts().min()<2:raise ValueError('Each target class needs at least two rows for a train/test split.')
            else:
                y=pd.to_numeric(y,errors='coerce');valid=y.notna();X,y=X.loc[valid],y.loc[valid]
                if y.nunique()<2:raise ValueError('Regression requires at least two different numeric target values.')
            if len(X)<5:raise ValueError('At least five usable rows are required.')
            Xtr,Xte,ytr,yte=split(X,y,task,test_size)
            pipe=make_pipeline(Xtr,task,model_name)
            with st.spinner('Training and evaluating model...'):pipe.fit(Xtr,ytr);pred=pipe.predict(Xte)
            metrics={}
            if task=='Classification':
                metrics={'Accuracy':accuracy_score(yte,pred),'Precision (weighted)':precision_score(yte,pred,average='weighted',zero_division=0),'Recall (weighted)':recall_score(yte,pred,average='weighted',zero_division=0),'F1 (weighted)':f1_score(yte,pred,average='weighted',zero_division=0)}
                try:
                    if len(pipe.classes_)==2:metrics['ROC-AUC']=roc_auc_score(yte,pipe.predict_proba(Xte)[:,1])
                except Exception:pass
            else:metrics={'MAE':mean_absolute_error(yte,pred),'RMSE':float(np.sqrt(mean_squared_error(yte,pred))),'R²':r2_score(yte,pred)}
            st.session_state.pop('universal_importance', None)
            st.session_state.update({'universal_pipeline':pipe,'universal_features':list(X.columns),'universal_target':target,'universal_task':task,'universal_model_choice':model_name,'universal_metrics':metrics,'universal_test_results':pd.DataFrame({'Actual':yte.reset_index(drop=True),'Predicted':pd.Series(pred).reset_index(drop=True)}),'universal_X_test':Xte,'universal_y_test':yte,'universal_train_filename':uploaded.name})
            st.success('Model trained successfully. All dashboard sections are now updated.')
        except Exception as e:st.error(f'Training failed: {e}')

# Dataset overview cards
nrows,ncols=raw.shape
if 'universal_target' not in st.session_state or st.session_state.get('universal_train_filename')!=uploaded.name:
    st.caption(f'Current upload: {uploaded.name} · {nrows:,} rows · {ncols:,} columns')
else:st.caption(f'Current upload: {uploaded.name} · Model trained for target: {st.session_state["universal_target"]}')

if page=='Home':
    st.title('Customer Churn Overview' if 'churn' in uploaded.name.lower() else 'Dataset Intelligence Overview')
    st.write('A company-level view of dataset size, target distribution, missing values and model readiness.')
    c1,c2,c3,c4=st.columns(4);c1.metric('Total records',f'{nrows:,}');c2.metric('Total columns',f'{ncols:,}');c3.metric('Missing cells',f'{int(raw.isna().sum().sum()):,}');c4.metric('Duplicate rows',f'{int(raw.duplicated().sum()):,}')
    st.markdown('### Dataset snapshot')
    left,right=st.columns([1.4,1])
    with left:st.dataframe(raw.head(10),use_container_width=True,hide_index=True)
    with right:
        dtypes=raw.dtypes.astype(str).value_counts().rename_axis('Data type').reset_index(name='Columns')
        st.plotly_chart(chart(px.pie(dtypes,names='Data type',values='Columns',hole=.58),310),use_container_width=True)
    st.markdown('### Target distribution')
    chosen=st.session_state.get('universal_target',target)
    if chosen in raw.columns:
        vc=raw[chosen].astype('string').fillna('(Missing)').value_counts().head(25).rename_axis('Target value').reset_index(name='Records')
        st.plotly_chart(chart(px.bar(vc,x='Target value',y='Records',color_discrete_sequence=['#168f89']),340),use_container_width=True)
    st.markdown('### Data quality');st.dataframe(pd.DataFrame({'Column':raw.columns,'Missing':raw.isna().sum().values,'Unique':raw.nunique(dropna=True).values,'Type':raw.dtypes.astype(str).values}),use_container_width=True,hide_index=True)

elif page=='Customer Analysis':
    st.title('Customer / Dataset Analysis');st.write('Explore every uploaded column, its distribution, data quality and relationships.')
    summary=pd.DataFrame({'Column':raw.columns,'Data type':raw.dtypes.astype(str).values,'Missing values':raw.isna().sum().values,'Unique values':raw.nunique(dropna=True).values,'Missing %':(raw.isna().mean()*100).round(2).values})
    st.dataframe(summary,use_container_width=True,hide_index=True)
    col=st.selectbox('Select a column to analyse',list(raw.columns),key='dist_col');s=raw[col]
    if pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True)>15:fig=px.histogram(raw,x=col,nbins=35,color_discrete_sequence=['#315b86'])
    else:
        counts=s.astype('string').fillna('(Missing)').value_counts().head(30).rename_axis('Value').reset_index(name='Records');fig=px.bar(counts,x='Value',y='Records',color_discrete_sequence=['#168f89'])
    st.plotly_chart(chart(fig,380),use_container_width=True)
    nums=raw.select_dtypes(include='number').columns.tolist()
    if len(nums)>=2:
        st.markdown('### Relationship explorer');x=st.selectbox('X axis',nums,key='relx');y=st.selectbox('Y axis',nums,index=1,key='rely');fig=px.scatter(raw,x=x,y=y,opacity=.7);st.plotly_chart(chart(fig,400),use_container_width=True)
    if len(nums)>=2:
        st.markdown('### Correlation matrix');corr=raw[nums].corr(numeric_only=True);st.plotly_chart(chart(px.imshow(corr,text_auto='.2f',aspect='auto',color_continuous_scale='Teal'),450),use_container_width=True)
    st.download_button('Download cleaned dataset',csv_bytes(raw),'cleaned_dataset.csv','text/csv')

elif page=='Customer Prediction':
    st.title('Customer Prediction');st.write('Generate predictions for new records using the trained model.')
    if 'universal_pipeline' not in st.session_state:st.warning('Choose a target and click Train / Update Model above before making predictions.')
    else:
        pipe=st.session_state['universal_pipeline'];features=st.session_state['universal_features'];targ=st.session_state['universal_target'];task_now=st.session_state['universal_task']
        st.info(f'Model: {st.session_state["universal_model_choice"]} · Target: {targ} · Task: {task_now}')
        if prediction_upload is not None:
            try:
                incoming=clean_data(read_dataset(prediction_upload.getvalue(),prediction_upload.name));missing=[c for c in features if c not in incoming.columns];extra=[c for c in incoming.columns if c not in features];aligned=incoming.reindex(columns=features);pred=pipe.predict(aligned);out=incoming.copy();out[f'Predicted_{targ}']=pred
                if missing: st.warning('Missing input columns were filled by the trained preprocessing pipeline: '+', '.join(map(str,missing)))
                if extra: st.caption('Unused columns in prediction file: '+', '.join(map(str,extra)))
                if task_now=='Classification' and hasattr(pipe,'predict_proba'):
                    probs=pipe.predict_proba(aligned);out['Prediction_Confidence']=probs.max(axis=1)
                    if probs.shape[1]==2:out[f'Probability_{pipe.classes_[1]}']=probs[:,1]
                else:
                    for j, label in enumerate(pipe.classes_): out[f'Probability_{label}']=probs[:,j]
                st.dataframe(out.head(100),use_container_width=True);st.download_button('Download prediction results',csv_bytes(out),'customer_predictions.csv','text/csv',type='primary')
            except Exception as e:st.error(f'Prediction failed: {e}')
        else:
            st.markdown('### Predict one record manually')
            with st.form('manual_prediction'):
                vals={}
                for f in features:
                    ser=raw[f] if f in raw else pd.Series(dtype='object')
                    if pd.api.types.is_numeric_dtype(ser):
                        default=float(ser.median()) if ser.notna().any() else 0.0;vals[f]=st.number_input(f,value=default,key=f'man_{f}')
                    else:
                        opts=ser.dropna().astype(str).value_counts().head(50).index.tolist();opts=opts or ['Unknown'];vals[f]=st.selectbox(f,opts,key=f'man_{f}')
                submitted=st.form_submit_button('Predict',type='primary')
            if submitted:
                row=pd.DataFrame([vals],columns=features);prediction=pipe.predict(row)[0];st.success(f'Predicted {targ}: {prediction}')
                if task_now=='Classification' and hasattr(pipe,'predict_proba'):
                    pr=pipe.predict_proba(row)[0];st.metric('Prediction confidence',metric_pct(float(max(pr))))

elif page=='Risk Explorer':
    st.title('Customer Risk Explorer');st.write('Review model-scored records and identify higher-risk cases.')
    if 'universal_pipeline' not in st.session_state:st.info('Train a model to generate risk scores for the uploaded records.')
    else:
        pipe=st.session_state['universal_pipeline'];features=st.session_state['universal_features'];targ=st.session_state['universal_target'];task_now=st.session_state['universal_task']
        data=raw.dropna(subset=[targ]).copy();X=data.reindex(columns=features);pred=pipe.predict(X);risk=data.copy();risk[f'Predicted_{targ}']=pred
        if task_now=='Classification' and hasattr(pipe,'predict_proba'):
            probs=pipe.predict_proba(X);risk['Prediction confidence']=probs.max(axis=1)
            if probs.shape[1]==2:
                risk['Positive-class probability']=probs[:,1]
                risk['Risk band']=pd.cut(probs[:,1],[-.001,.3,.6,1.001],labels=['Low','Medium','High'])
                counts=risk['Risk band'].value_counts().reindex(['Low','Medium','High'],fill_value=0).rename_axis('Risk band').reset_index(name='Records')
                a,b,c=st.columns(3);a.metric('Low risk',f'{counts.iloc[0,1]:,}');b.metric('Medium risk',f'{counts.iloc[1,1]:,}');c.metric('High risk',f'{counts.iloc[2,1]:,}')
                st.plotly_chart(chart(px.bar(counts,x='Risk band',y='Records',color='Risk band',color_discrete_map={'Low':'#168f89','Medium':'#e5a34b','High':'#d97757'}),340),use_container_width=True)
            else:
                st.info('This is a multi-class classification task. Per-class probabilities are available in the scored report; a single generic risk band is not assigned.')
                for j, label in enumerate(pipe.classes_): risk[f'Probability_{label}']=probs[:,j]
        else:
            residual=np.abs(pd.to_numeric(data[targ],errors='coerce')-pd.to_numeric(pred,errors='coerce'));risk['Absolute prediction error']=residual
            st.metric('Mean absolute prediction error',f'{residual.mean():.4f}')
        st.dataframe(risk.head(500),use_container_width=True,hide_index=True);st.download_button('Download risk / scored report',csv_bytes(risk),'risk_explorer_report.csv','text/csv')

elif page=='Explainability':
    st.title('Explainability');st.write('Understand which input features influence the trained model predictions.')
    if 'universal_pipeline' not in st.session_state:st.info('Train a model first to calculate feature importance.')
    else:
        st.caption('Permutation importance measures how much held-out model performance changes when one feature is shuffled. It is a diagnostic, not causation.')
        if st.button('Calculate feature importance',type='primary'):
            try:
                imp=permutation_importance(st.session_state['universal_pipeline'],st.session_state['universal_X_test'],st.session_state['universal_y_test'],n_repeats=5,random_state=42,n_jobs=-1,scoring='accuracy' if st.session_state['universal_task']=='Classification' else 'r2')
                impdf=pd.DataFrame({'Feature':st.session_state['universal_features'],'Importance':imp.importances_mean,'Std. deviation':imp.importances_std}).sort_values('Importance',ascending=False).head(20)
                st.session_state['universal_importance']=impdf
            except Exception as e:st.error(f'Could not calculate feature importance: {e}')
        if 'universal_importance' in st.session_state:
            impdf=st.session_state['universal_importance'];st.plotly_chart(chart(px.bar(impdf.sort_values('Importance'),x='Importance',y='Feature',orientation='h',color_discrete_sequence=['#168f89']),max(350,28*len(impdf))),use_container_width=True);st.dataframe(impdf,use_container_width=True,hide_index=True)

elif page=='Retention Recommendations':
    st.title('Retention Recommendations');st.write('Dataset-driven action ideas based on patterns in the uploaded data.')
    target_now=st.session_state.get('universal_target',target)
    if target_now not in raw.columns:st.info('Select a target column in Model setup.')
    else:
        s=raw[target_now];overall=s.value_counts(normalize=True,dropna=True).mul(100);st.metric('Most common target value',str(overall.index[0]) if len(overall) else 'N/A');st.metric('Share of most common value',f'{overall.iloc[0]:.1f}%' if len(overall) else 'N/A')
        st.warning('These are exploratory suggestions, not causal conclusions. Confirm business meaning before acting on a segment.')
        candidates=[c for c in raw.columns if c!=target_now and raw[c].nunique(dropna=True)>1 and raw[c].nunique(dropna=True)<=30]
        if candidates:
            group=st.selectbox('Compare target distribution by segment',candidates,key='segment_col')
            tab=pd.crosstab(raw[group].fillna('(Missing)'),raw[target_now].fillna('(Missing)'),normalize='index').mul(100).round(1)
            st.dataframe(tab,use_container_width=True);plotdf=tab.reset_index().melt(id_vars=group,var_name='Target value',value_name='Share (%)');st.plotly_chart(chart(px.bar(plotdf,x=group,y='Share (%)',color='Target value',barmode='stack'),380),use_container_width=True)
            st.markdown('### Suggested next steps')
            st.write(f'- Review the segments in **{group}** with unusually high shares of the target outcome of interest.')
            st.write(f'- Validate whether differences in **{group}** are meaningful and operationally actionable.')
            st.write('- Test any proposed intervention with a measured pilot before wider rollout.')
        else:st.info('No low-cardinality segment columns are available for this dataset.')

elif page=='Model Performance':
    st.title('Model Performance');st.write('Held-out evaluation metrics for the currently trained model.')
    if 'universal_metrics' not in st.session_state:st.info('Train / Update Model to view evaluation results.')
    else:
        met=st.session_state['universal_metrics'];a,b,c=st.columns(3);a.metric('Prediction task',st.session_state['universal_task']);b.metric('Algorithm',st.session_state['universal_model_choice']);c.metric('Target',st.session_state['universal_target'])
        cols=st.columns(min(5,len(met)))
        for i,(k,v) in enumerate(met.items()):cols[i%len(cols)].metric(k,f'{v:.4f}')
        st.markdown('### Metric details');st.dataframe(pd.DataFrame([{'Metric':k,'Value':v} for k,v in met.items()]),use_container_width=True,hide_index=True)
        res=st.session_state['universal_test_results'];st.markdown('### Actual vs predicted');st.dataframe(res.head(200),use_container_width=True,hide_index=True)
        if st.session_state['universal_task']=='Classification':
            labels=sorted(set(res['Actual'].astype(str))|set(res['Predicted'].astype(str)));cm=confusion_matrix(res['Actual'].astype(str),res['Predicted'].astype(str),labels=labels)
            fig=px.imshow(cm,x=labels,y=labels,text_auto=True,labels={'x':'Predicted','y':'Actual','color':'Records'},color_continuous_scale='Teal');st.plotly_chart(chart(fig,420),use_container_width=True)
        st.download_button('Download held-out predictions',csv_bytes(res),'model_test_predictions.csv','text/csv')

elif page=='Project Information':
    st.title('Project Information');st.write('ChurnIQ — Universal Dataset Intelligence Platform')
    st.markdown('### 1. Purpose');st.write('A reusable dashboard for exploring tabular datasets, training classification or regression models, generating predictions, examining risk and interpreting model performance.')
    st.markdown('### 2. Supported files');st.write('CSV, XLSX and XLS tabular datasets. Images, audio, documents and raw video are not supported by this tabular machine-learning workflow.')
    st.markdown('### 3. Workflow');
    for i,item in enumerate(['Upload dataset','Select target column','Choose classification or regression','Choose algorithm and train','Explore records and target patterns','Generate predictions for new rows','Review risk scores and feature importance','Evaluate model performance'],1):st.markdown(f'**Step {i}.** {item}')
    st.markdown('### 4. Algorithms');st.write('Classification: Random Forest, Extra Trees, Logistic Regression. Regression: Random Forest, Extra Trees, Ridge Regression.')
    st.markdown('### 5. Important limitations');st.write('The target must be present in the training dataset. New prediction files should contain the same input features. Metrics are estimates on a held-out sample and do not guarantee real-world performance. Risk bands are generic probability ranges and should be interpreted in context.')

st.markdown('---');st.markdown('<div style="text-align:center;color:#8793a3;font-size:.82rem;">ChurnIQ · Universal Dataset Intelligence · Academic project</div>',unsafe_allow_html=True)
