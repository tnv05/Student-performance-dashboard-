import streamlit as st
import pandas as pd
import statsmodels.formula.api as smf
import numpy as np

# Cấu hình trang web
st.set_page_config(page_title="Student Performance Dashboard", layout="wide")

st.title("Academic Results")
st.markdown("Statistical Project")

# 1. KẾT NỐI DATABASE
try:
    conn = st.connection('mysql', type='sql')
    st.success("Connected to Database Successfully!")
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

# 2. TRUY VẤN DỮ LIỆU BẰNG SQL
query = "SELECT * FROM student_performance;"

@st.cache_data
def load_data():
    return conn.query(query)

df = load_data()

# 3. HIỂN THỊ GIAO DIỆN (Tabs)
tab1, tab2, tab3 = st.tabs(["Data", "Descriptive", "Inferential"])

# TAB 1: Hiển thị dữ liệu
with tab1:
    st.subheader("Preview Data")
    st.dataframe(df.head(100), use_container_width=True)
    
    count_query = "SELECT COUNT(*) as total_students FROM student_performance;"
    total = conn.query(count_query).iloc[0]['total_students']
    st.info(f"Total Records in Database: **{total}**")

# TAB 2: Thống kê mô tả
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

# TAB 3: Hồi quy
with tab3:
    st.subheader("Inferential Statistics")
    
    # 1. Tiền xử lý dữ liệu
    df_clean = df[df['G3'] > 0].copy()
    # Loại bỏ khoảng trắng thừa (đề phòng lỗi KeyError)
    df_clean = df_clean.apply(lambda x: x.str.strip() if x.dtype == "object" else x)
    
    # Tạo biến Dummy
    df_encoded = pd.get_dummies(df_clean, columns=['sex', 'school'], drop_first=True)
    
    st.info(f"Exclude G3 = 0. Total: **{len(df_encoded)}**")

    # 2. Định nghĩa 2 Mô hình
    formula_A = 'G3 ~ G1 + G2 + studytime + failures + absences + Medu + Fedu + sex_M + school_MS'
    formula_B = 'G3 ~ studytime + failures + absences + Medu + Fedu + sex_M + school_MS'

    # 3. Fit mô hình
    try:
        model_A = smf.ols(formula=formula_A, data=df_encoded).fit()
        model_B = smf.ols(formula=formula_B, data=df_encoded).fit()

        # 4. Giao diện hiển thị
        tab3_A, tab3_B, tab3_Compare = st.tabs(["Model A (G1/G2)", "Model B (No G1/G2)", "Compare"])

        # --- TAB MODEL A ---
        with tab3_A:
            st.markdown("### Model A: Forecasting with G1, G2")
            col1, col2, col3 = st.columns(3)
            col1.metric("R-squared", f"{model_A.rsquared:.4f}")
            col2.metric("Adj. R-squared", f"{model_A.rsquared_adj:.4f}")
            col3.metric("AIC", f"{model_A.aic:.2f}")
            
            st.write("**Coefficient:**")
            coef_df_A = pd.DataFrame({
                'Coef': model_A.params,
                'Std Err': model_A.bse,
                'p-value': model_A.pvalues,
                'CI 2.5%': model_A.conf_int()[0],
                'CI 97.5%': model_A.conf_int()[1]
            })
            st.dataframe(coef_df_A.style.format("{:.4f}"), use_container_width=True)

        # --- TAB MODEL B ---
        with tab3_B:
            st.markdown("### Model B: Forecasting without G1, G2")
            col1, col2, col3 = st.columns(3)
            col1.metric("R-squared", f"{model_B.rsquared:.4f}")
            col2.metric("Adj. R-squared", f"{model_B.rsquared_adj:.4f}")
            col3.metric("AIC", f"{model_B.aic:.2f}")
            
            st.write("**Coefficient:**")
            coef_df_B = pd.DataFrame({
                'Coef': model_B.params,
                'Std Err': model_B.bse,
                'p-value': model_B.pvalues,
                'CI 2.5%': model_B.conf_int()[0],
                'CI 97.5%': model_B.conf_int()[1]
            })
            st.dataframe(coef_df_B.style.format("{:.4f}"), use_container_width=True)

        # --- TAB SO SÁNH ---
        with tab3_Compare:
            st.markdown("### Compare AIC / BIC between model A and model B")
            st.write("Model with AIC/BIC **smallest**")
            
            compare_df = pd.DataFrame({
                'Requirements': ['R-squared', 'Adj. R-squared', 'AIC', 'BIC'],
                'Model A (G1/G2)': [f"{model_A.rsquared:.4f}", f"{model_A.rsquared_adj:.4f}", f"{model_A.aic:.2f}", f"{model_A.bic:.2f}"],
                'Model B (No G1/G2)': [f"{model_B.rsquared:.4f}", f"{model_B.rsquared_adj:.4f}", f"{model_B.aic:.2f}", f"{model_B.bic:.2f}"]
            })
            st.table(compare_df)
            
            st.info("Discussion: Model A has a significantly higher R-squared value. Although Model B is less accurate in its predictions, it offers greater practical value by enabling early warnings for students right from the start of the term.")

    except Exception as e:
        st.error(f"Error")