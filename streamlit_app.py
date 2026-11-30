import streamlit as st

st.set_page_config(page_title="Memphis Crime", layout="wide")

page = st.navigation(
    [
        st.Page("app_pages/data_loading.py", title="Data Loading"),
        st.Page("app_pages/eda.py", title="Exploratory Data Analysis (EDA)"),
        st.Page("app_pages/preprocessing.py", title="Preprocessing & Feature Engineering"),
        st.Page("app_pages/supervised.py", title="Supervised Learning: Crime Severity Classification"),
        st.Page("app_pages/unsupervised.py", title="Unsupervised Learning: Spatio-Temporal Clustering"),
        st.Page("app_pages/appendix.py", title="Appendix (Extra — Interactive Street-Level Comparison Maps)"),
    ],
    position="sidebar",
)
page.run()

st.divider()
st.caption("[github.com/KayT256/memphis-crime](https://github.com/KayT256/memphis-crime)")
