import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="BRFSS Dashboard", page_icon="🔬", layout="wide")
st.title("BRFSS Health Data Explorer (2020-2024)")

sns.set_theme(style="white", context="notebook")

st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload 'brfss_2020_2024_pooled_eda.parquet'", type=["parquet"])

if not uploaded_file:
    st.info(" Please upload the Parquet dataset in the sidebar.")
    st.stop()

df = pd.read_parquet(uploaded_file)
with st.spinner():
    df = process_data(uploaded_file)

binary_cols = ['CVDINFR4', 'EXERANY2', 'ASTHMA3']
for col in binary_cols:
    if col in df.columns:
        df[col] = df[col].replace({2: 0})
        
if '_AGEG5YR' in df.columns:
    df = df[df['_AGEG5YR'] != 14]

st.header(" Cardiovascular Risk")
col1, col2 = st.columns(2)

@st.cache_data
def process_data(file):
    needed_cols = [
        'CVDINFR4', 'EXERANY2', 'ASTHMA3', '_AGEG5YR', 
        '_EDUCAG', 'EVER_SMOKED', 'GOOD_HEALTH', '_BMI5', 'HAS_DIABETES'
    ]
    
    df = pd.read_parquet(file, columns=needed_cols)
    
    binary_cols = ['CVDINFR4', 'EXERANY2', 'ASTHMA3']
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].replace({2: 0})
            
    if '_AGEG5YR' in df.columns:
        df = df[df['_AGEG5YR'] != 14]
        
    return df


with col1:
    st.subheader("Heart Attack Risk by Age")
    df_c1 = df[['_AGEG5YR', 'CVDINFR4']].dropna()
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    trend = df_c1.groupby('_AGEG5YR')['CVDINFR4'].mean() * 100
    sns.lineplot(x=trend.index, y=trend.values, color='#b80000', linewidth=3, ax=ax1)
    ax1.fill_between(trend.index, trend.values, alpha=0.1, color='#b80000')
    ax1.set(xlabel="Age Bracket (1=18-24 ... 13=80+)", ylabel="Prevalence (%)")
    sns.despine()
    st.pyplot(fig1, transparent=True)

with col2:
    st.subheader("The Exercise Shield")
    df_c2 = df[['EXERANY2', 'CVDINFR4']].dropna()
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    shield = df_c2.groupby('EXERANY2')['CVDINFR4'].mean() * 100
    sns.barplot(x=shield.index, y=shield.values, hue=shield.index, palette=['#e66100', '#5d3a9b'], legend=False, ax=ax2)
    ax2.set(xlabel="Exercised in Past 30 Days (0=No, 1=Yes)", ylabel="Heart Attack Rate (%)")
    sns.despine()
    st.pyplot(fig2, transparent=True)

st.divider()

st.header("🏃 Lifestyle Impacts")
col3, col4 = st.columns(2)

with col3:
    st.subheader("Education vs. Smoking")
    df_c3 = df[['_EDUCAG', 'EVER_SMOKED']].dropna()
    df_c3 = df_c3[df_c3['_EDUCAG'] != 9]
    df_c3['Education'] = df_c3['_EDUCAG'].map({1: '< High School', 2: 'High School', 3: 'Some College', 4: 'College Grad'})
    
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    edu_smoke = df_c3.groupby('Education')['EVER_SMOKED'].mean().reindex(['< High School', 'High School', 'Some College', 'College Grad']) * 100
    sns.barplot(x=edu_smoke.index, y=edu_smoke.values, hue=edu_smoke.index, palette='crest', legend=False, ax=ax3)
    ax3.set(xlabel="", ylabel="Ever Smoked (%)")
    plt.xticks(rotation=15)
    sns.despine()
    st.pyplot(fig3, transparent=True)

with col4:
    st.subheader("Exercise vs. General Health")
    df_c4 = df[['EXERANY2', 'GOOD_HEALTH']].dropna()
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    ex_health = df_c4.groupby('EXERANY2')['GOOD_HEALTH'].mean() * 100
    sns.barplot(x=ex_health.index, y=ex_health.values, hue=ex_health.index, palette=['#95a5a6', '#2ecc71'], legend=False, ax=ax4)
    ax4.set(xlabel="Exercised in Past 30 Days (0=No, 1=Yes)", ylabel="Reporting Good Health (%)")
    sns.despine()
    st.pyplot(fig4, transparent=True)

st.divider()

st.header(" Chronic Risks &  Feature Strength")
col5, col6 = st.columns(2)

with col5:
    st.subheader("Asthma Prevalence by Smoking")
    df_c5 = df[['ASTHMA3', 'EVER_SMOKED']].dropna()
    fig5, ax5 = plt.subplots(figsize=(6, 4))
    asthma = df_c5.groupby('EVER_SMOKED')['ASTHMA3'].mean() * 100
    sns.barplot(x=asthma.index, y=asthma.values, hue=asthma.index, palette=['#4daf4a', '#e41a1c'], legend=False, ax=ax5)
    ax5.set(xlabel="Ever Smoked (0=No, 1=Yes)", ylabel="Asthma Prevalence (%)")
    sns.despine()
    st.pyplot(fig5, transparent=True)

with col6:
    st.subheader("Correlation with 'Good Health'")
    ml_cols = ['GOOD_HEALTH', '_BMI5', 'EVER_SMOKED', 'HAS_DIABETES', 'EXERANY2', 'CVDINFR4', '_AGEG5YR']
    df_c6 = df[ml_cols].dropna()
    
    fig6, ax6 = plt.subplots(figsize=(6, 4))
    corr = df_c6.corr()['GOOD_HEALTH'].drop('GOOD_HEALTH').sort_values()
    colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in corr.values]
    
    corr.plot(kind='barh', color=colors, ax=ax6)
    ax6.set_xlabel("Pearson Correlation")
    ax6.axvline(x=0, color='black', linewidth=1)
    sns.despine(left=True, bottom=True)
    st.pyplot(fig6, transparent=True)
