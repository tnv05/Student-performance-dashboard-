import streamlit as st
import pandas as pd
import statsmodels.formula.api as smf
import numpy as np

st.set_page_config(page_title="Student Performance Dashboard", layout="wide")

st.title("Academic Results")
st.markdown("Statistical Project")

# 1. DATABASE CONNECTION
try:
    conn = st.connection('mysql', type='sql')
    st.success("Connected to Database Successfully!")
except Exception as e:
    st.error(f"Error connecting to database: {e}")
    st.stop()

# 2. LOAD DATA & CLEANING
REQUIRED = ["G1", "G2", "G3", "studytime", "failures", "absences", "Medu", "Fedu", "sex", "school"]

@st.cache_data(ttl=600)
def load_data():
    df = conn.query("SELECT * FROM student_performance;")
    
    #Check
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in Database: {sorted(missing)}")
    
    #Delete _
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    df[text_cols] = df[text_cols].apply(lambda s: s.str.strip())
    
    return df

try:
    df = load_data()
except Exception as e:
    st.error(f"Data Error: {e}")
    st.stop()

# 3. TABS
tab1, tab2, tab3 = st.tabs(["Data", "Descriptive", "Inferential"])

# --- TAB 1: DATA ---
with tab1:
    st.subheader("Preview Data")
    st.dataframe(df.head(100), use_container_width=True)
    
    count_query = "SELECT COUNT(*) as total_students FROM student_performance;"
    total = conn.query(count_query).iloc[0]['total_students']
    st.info(f"Total Records in Database: **{total}**")

# --- TAB 2: DESCRIPTIVE ---
with tab2:
    st.subheader("Descriptive Statistics (SQL Query)")
    
    col1, col2 = st.columns(2)
    with col1:
        avg_query = "SELECT AVG(G3) as avg_G3 FROM student_performance;"
        avg_g3 = conn.query(avg_query).iloc[0]['avg_G3']
        st.metric(label="Average G3", value=f"{avg_g3:.2f} / 20")
        
    with col2:
        pass_query = "SELECT COUNT(*) as passed FROM student_performance WHERE G3 >= 10;"
        passed = conn.query(pass_query).iloc[0]['passed']
        st.metric(label="Passing G3 (G3 >= 10)", value=f"{passed} / {total}")

    st.write("---")
    st.subheader("Score Distribution Chart G3")
    st.bar_chart(df['G3'].value_counts().sort_index(), color="#FF4B4B")

# --- TAB 3: INFERENTIAL ---
with tab3:
    st.subheader("Inferential Statistics")
    
    
    data_model = df[df["G3"] > 0].copy()
    st.info(f"Excluded G3 = 0 records. Total samples for modeling: **{len(data_model)}**")

    #def 
    BASE = "studytime + failures + absences + Medu + Fedu + C(sex) + C(school)"
    
    def fit_models(data):
        # Model A
        a = smf.ols(f"G3 ~ G1 + G2 + {BASE}", data=data).fit()
        # Model B
        b = smf.ols(f"G3 ~ {BASE}", data=data).fit()
        return a, b

    def coef_table(model):
        ci = model.conf_int()
        return pd.DataFrame({
            "Coef": model.params, 
            "Std Err": model.bse,
            "p-value": model.pvalues,
            "CI 2.5%": ci[0], 
            "CI 97.5%": ci[1]
        })

    def render_model(model, title):
        st.markdown(f"### {title}")
        c1, c2, c3 = st.columns(3)
        c1.metric("R-squared", f"{model.rsquared:.4f}")
        c2.metric("Adj. R-squared", f"{model.rsquared_adj:.4f}")
        c3.metric("AIC", f"{model.aic:.2f}")
        st.write("**Coefficient:**")
        st.dataframe(coef_table(model).style.format("{:.4f}"), use_container_width=True)

    try:
        model_A, model_B = fit_models(data_model)
        
        tab3_A, tab3_B, tab3_Compare = st.tabs(["Model A (with G1/G2)", "Model B (No G1/G2)", "Compare"])

        with tab3_A:
            render_model(model_A, "Model A: Forecasting with G1, G2")

        with tab3_B:
            render_model(model_B, "Model B: Forecasting without G1, G2")

        with tab3_Compare:
            st.markdown("### Compare AIC / BIC between models")
            st.write("Model with **smaller** AIC/BIC is preferred.")
            
            compare_df = pd.DataFrame({
                'Requirements': ['R-squared', 'Adj. R-squared', 'AIC', 'BIC'],
                'Model A (G1/G2)': [f"{model_A.rsquared:.4f}", f"{model_A.rsquared_adj:.4f}", f"{model_A.aic:.2f}", f"{model_A.bic:.2f}"],
                'Model B (No G1/G2)': [f"{model_B.rsquared:.4f}", f"{model_B.rsquared_adj:.4f}", f"{model_B.aic:.2f}", f"{model_B.bic:.2f}"]
            })
            st.table(compare_df)
            
            # Nested F-test 
            st.markdown("#### Nested F-test (Model A vs Model B)")
            f_stat, p_val, _ = model_A.compare_f_test(model_B)
            st.write(f"F-statistic = **{f_stat:.2f}**, p-value = **{p_val:.4g}**")
            if p_val < 0.05:
                st.success("The p-value < 0.05 indicates that Model A (with G1/G2) is significantly better at explaining the variance in G3 than Model B.")
            else:
                st.info("The p-value >= 0.05 indicates no significant difference between the two models. Model B might be preferred due to its simplicity.")
            
            st.info("Discussion: Model A has a significantly higher R-squared value. Although Model B is less accurate in its predictions, it offers greater practical value by enabling early warnings for students right from the start of the term.")

    except Exception as e:
        st.error(f"Error fitting models: {e}")