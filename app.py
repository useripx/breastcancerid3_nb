import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Prediksi Kanker Payudara",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# LOAD MODEL DAN FITUR
# ==============================================================================
@st.cache_resource
def load_models():
    """Load semua model dan aset yang diperlukan"""
    try:
        model_ID3 = joblib.load('model_ID3.pkl')
        model_NB = joblib.load('model_NB.pkl')
        feature_names = joblib.load('feature_names.pkl')
        return model_ID3, model_NB, feature_names
    except FileNotFoundError as e:
        st.error(f"Error: File model tidak ditemukan. Pastikan Anda sudah menjalankan notebook training terlebih dahulu!")
        st.stop()

@st.cache_data
def load_default_dataset():
    """Load dataset default dari breastCancer.csv"""
    try:
        df = pd.read_csv("breastCancer.csv")
        # Bersihkan nama kolom
        df.columns = df.columns.str.strip()
        # Drop kolom yang tidak diperlukan
        df = df.drop(['id', 'diagnosis', 'Unnamed: 32'], axis=1, errors='ignore')
        return df
    except FileNotFoundError:
        return None

model_ID3, model_NB, feature_names = load_models()
default_dataset = load_default_dataset()

# ==============================================================================
# HEADER APLIKASI
# ==============================================================================
st.title("Sistem Prediksi Kanker Payudara")
st.markdown("""
<div style='background-color: #000000; padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
    <h3 style='color: #1f77b4;'>KELOMPOK 1</h3>
    <p><b>Shandy P | 2313020069</b></p>
    <p><b>Yogi Ario Pratama | 2313020004</b></p>
    <p><b>Achmad Fardani | 232302008</b></p>
    <p><b>Algoritma yang digunakan: </b></p>
    <ul>
        <li>🌳 <b>Decision Tree (ID3)</b> - Menggunakan kriteria entropy</li>
        <li>📊 <b>Naive Bayes</b> - Menggunakan Gaussian NB</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# SIDEBAR - PILIH MODEL DAN INPUT METHOD
# ==============================================================================
st.sidebar.header("Pengaturan")
selected_model = st.sidebar.selectbox(
    "Pilih Model Prediksi:",
    ["Decision Tree (ID3)", "Naive Bayes"],
    help="Pilih algoritma yang akan digunakan untuk prediksi"
)

input_method = st.sidebar.radio(
    "Metode Input Data:",
    ["Dataset Default", "Manual Input", "Upload CSV"],
    help="Pilih cara memasukkan data untuk prediksi"
)

# ==============================================================================
# FUNGSI PREDIKSI
# ==============================================================================
def make_prediction(input_data, model_name):
    """Melakukan prediksi menggunakan model yang dipilih"""
    
    # Pilih model
    if model_name == "Decision Tree (ID3)":
        model = model_ID3
        model_icon = "🌳"
    else:
        model = model_NB
        model_icon = "📊"
    
    # Prediksi
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)
    
    return prediction, prediction_proba, model_icon

# ==============================================================================
# TAMPILAN HASIL PREDIKSI
# ==============================================================================
def display_prediction(prediction, proba, model_icon, model_name):
    """Menampilkan hasil prediksi dengan format yang menarik"""
    
    result = "GANAS (Malignant)" if prediction[0] == 1 else "JINAK (Benign)"
    color = "#ff4b4b" if prediction[0] == 1 else "#00cc00"
    
    st.markdown("---")
    st.subheader(f"{model_icon} Hasil Prediksi - {model_name}")
    
    # Tampilan hasil dengan warna
    st.markdown(f"""
    <div style='background-color: {color}; padding: 20px; border-radius: 10px; text-align: center;'>
        <h2 style='color: white; margin: 0;'>Diagnosis: {result}</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Tampilan probabilitas
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            label="Probabilitas JINAK",
            value=f"{proba[0][0]*100:.2f}%"
        )
    
    with col2:
        st.metric(
            label="Probabilitas GANAS",
            value=f"{proba[0][1]*100:.2f}%"
        )
    
    # Bar chart probabilitas
    prob_df = pd.DataFrame({
        'Diagnosis': ['Jinak', 'Ganas'],
        'Probabilitas': [proba[0][0]*100, proba[0][1]*100]
    })
    
    st.bar_chart(prob_df.set_index('Diagnosis'), use_container_width=True)
    
    # Peringatan
    if prediction[0] == 1:
        st.warning("**PERINGATAN**: Hasil prediksi menunjukkan tumor bersifat GANAS. Segera konsultasikan dengan dokter spesialis!")
    else:
        st.success("Hasil prediksi menunjukkan tumor bersifat JINAK. Namun tetap disarankan untuk konsultasi lebih lanjut dengan dokter.")

# ==============================================================================
# METODE 0: DATASET DEFAULT
# ==============================================================================
if input_method == "Dataset Default":
    st.header("Prediksi dengan Dataset Default")
    
    if default_dataset is None:
        st.error("Dataset default tidak ditemukan di 'breastCancer.csv'")
    else:
        st.success(f"Dataset default berhasil dimuat! Total {len(default_dataset)} baris data.")
        
        # Tampilkan info dataset
        with st.expander("Informasi Dataset"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Baris", len(default_dataset))
            with col2:
                st.metric("Total Kolom/Fitur", len(default_dataset.columns))
            with col3:
                st.metric("Missing Values", default_dataset.isnull().sum().sum())
        
        # Tampilkan preview data
        with st.expander("Preview Data (10 baris pertama)"):
            st.dataframe(default_dataset.head(10), use_container_width=True)
        
        # Pilihan: Prediksi semua atau pilih baris tertentu
        prediction_option = st.radio(
            "Pilih opsi prediksi:",
            ["Prediksi Semua Data", "Prediksi Baris Tertentu"],
            horizontal=True
        )
        
        if prediction_option == "Prediksi Semua Data":
            if st.button("Prediksi Seluruh Dataset", use_container_width=True):
                with st.spinner("Sedang melakukan prediksi..."):
                    # Pastikan urutan kolom sesuai
                    df_predict = default_dataset[feature_names].copy()
                    
                    # Konversi ke numerik
                    for col in df_predict.columns:
                        df_predict[col] = pd.to_numeric(df_predict[col], errors='coerce')
                    
                    # Isi missing values dengan mean
                    df_predict = df_predict.fillna(df_predict.mean())
                    
                    # Lakukan prediksi
                    prediction, proba, model_icon = make_prediction(df_predict, selected_model)
                    
                    # Tambahkan hasil ke DataFrame
                    result_df = default_dataset.copy()
                    result_df['Prediksi'] = ['Ganas' if p == 1 else 'Jinak' for p in prediction]
                    result_df['Prob_Jinak (%)'] = [f"{p[0]*100:.2f}" for p in proba]
                    result_df['Prob_Ganas (%)'] = [f"{p[1]*100:.2f}" for p in proba]
                    
                    st.subheader(f"{model_icon} Hasil Prediksi - {selected_model}")
                    
                    # Tampilkan hasil
                    st.dataframe(result_df, use_container_width=True)
                    
                    # Statistik
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Data", len(result_df))
                    
                    with col2:
                        jinak_count = (prediction == 0).sum()
                        jinak_pct = (jinak_count / len(prediction)) * 100
                        st.metric("Jinak", f"{jinak_count} ({jinak_pct:.1f}%)")
                    
                    with col3:
                        ganas_count = (prediction == 1).sum()
                        ganas_pct = (ganas_count / len(prediction)) * 100
                        st.metric("Ganas", f"{ganas_count} ({ganas_pct:.1f}%)")
                    
                    with col4:
                        avg_confidence = np.mean([max(p) for p in proba]) * 100
                        st.metric("Avg Confidence", f"{avg_confidence:.2f}%")
                    
                    # Visualisasi distribusi
                    st.subheader("Distribusi Hasil Prediksi")
                    dist_df = pd.DataFrame({
                        'Diagnosis': ['Jinak', 'Ganas'],
                        'Jumlah': [jinak_count, ganas_count]
                    })
                    st.bar_chart(dist_df.set_index('Diagnosis'), use_container_width=True)
                    
                    # Download hasil
                    csv_result = result_df.to_csv(index=False)
                    st.download_button(
                        label="Download Hasil Prediksi (CSV)",
                        data=csv_result,
                        file_name="hasil_prediksi_dataset_default.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
        
        else:  # Prediksi Baris Tertentu
            row_number = st.number_input(
                "Pilih nomor baris (0-indexed):",
                min_value=0,
                max_value=len(default_dataset)-1,
                value=0,
                step=1
            )
            
            # Tampilkan data baris yang dipilih
            st.subheader(f"Data Baris #{row_number}")
            selected_row = default_dataset.iloc[row_number:row_number+1]
            st.dataframe(selected_row, use_container_width=True)
            
            if st.button(f"🔍 Prediksi Baris #{row_number}", use_container_width=True):
                # Pastikan urutan kolom sesuai
                df_predict = selected_row[feature_names].copy()
                
                # Konversi ke numerik
                for col in df_predict.columns:
                    df_predict[col] = pd.to_numeric(df_predict[col], errors='coerce')
                
                # Isi missing values dengan mean dari seluruh dataset
                df_predict = df_predict.fillna(default_dataset[feature_names].mean())
                
                # Lakukan prediksi
                prediction, proba, model_icon = make_prediction(df_predict, selected_model)
                
                # Tampilkan hasil
                display_prediction(prediction, proba, model_icon, selected_model)

# ==============================================================================
# METODE 1: MANUAL INPUT
# ==============================================================================
elif input_method == "Manual Input":
    st.header("Input Data Manual")
    st.info("**Petunjuk**: Masukkan nilai untuk setiap fitur di bawah ini. Anda dapat menggunakan nilai rata-rata dataset atau nilai dari hasil pemeriksaan medis.")
    
    # Membuat form input
    with st.form("manual_input_form"):
        st.subheader("Fitur Utama (Mean)")
        
        # Membagi input menjadi 3 kolom
        col1, col2, col3 = st.columns(3)
        
        input_data = {}
        
        # Distribusikan input fields ke dalam kolom
        for idx, feature in enumerate(feature_names):
            col = [col1, col2, col3][idx % 3]
            
            with col:
                # Tentukan range dan default value berdasarkan nama fitur
                if "radius" in feature:
                    min_val, max_val, default = 0.0, 30.0, 14.0
                elif "texture" in feature:
                    min_val, max_val, default = 0.0, 40.0, 19.0
                elif "perimeter" in feature:
                    min_val, max_val, default = 0.0, 200.0, 92.0
                elif "area" in feature:
                    min_val, max_val, default = 0.0, 2500.0, 655.0
                elif "smoothness" in feature:
                    min_val, max_val, default = 0.0, 0.2, 0.1
                elif "compactness" in feature:
                    min_val, max_val, default = 0.0, 0.35, 0.1
                elif "concavity" in feature:
                    min_val, max_val, default = 0.0, 0.45, 0.09
                elif "concave" in feature:
                    min_val, max_val, default = 0.0, 0.3, 0.05
                elif "symmetry" in feature:
                    min_val, max_val, default = 0.0, 0.35, 0.18
                elif "fractal" in feature:
                    min_val, max_val, default = 0.0, 0.1, 0.06
                else:
                    min_val, max_val, default = 0.0, 100.0, 50.0
                
                input_data[feature] = st.number_input(
                    label=feature.replace("_", " ").title(),
                    min_value=float(min_val),
                    max_value=float(max_val),
                    value=float(default),
                    step=0.01,
                    format="%.4f",
                    help=f"Range: {min_val} - {max_val}"
                )
        
        # Tombol submit
        submitted = st.form_submit_button("Prediksi Sekarang", use_container_width=True)
        
        if submitted:
            # Konversi input menjadi DataFrame
            input_df = pd.DataFrame([input_data])
            
            # Pastikan urutan kolom sesuai dengan training
            input_df = input_df[feature_names]
            
            # Lakukan prediksi
            prediction, proba, model_icon = make_prediction(input_df, selected_model)
            
            # Tampilkan hasil
            display_prediction(prediction, proba, model_icon, selected_model)

# ==============================================================================
# METODE 2: UPLOAD CSV
# ==============================================================================
else:
    st.header("Upload File CSV")
    st.info("**Format CSV**: File harus memiliki kolom yang sesuai dengan fitur training (tanpa kolom 'id' dan 'diagnosis')")
    
    # Sample CSV download
    with st.expander("Download Template CSV"):
        sample_data = pd.DataFrame(columns=feature_names)
        sample_data.loc[0] = [14.0] * len(feature_names)  # Nilai default
        
        csv = sample_data.to_csv(index=False)
        st.download_button(
            label="Download Template CSV",
            data=csv,
            file_name="template_breast_cancer.csv",
            mime="text/csv"
        )
    
    uploaded_file = st.file_uploader(
        "Pilih file CSV",
        type=['csv'],
        help="Upload file CSV yang berisi data fitur untuk prediksi"
    )
    
    if uploaded_file is not None:
        try:
            # Baca CSV
            df = pd.read_csv(uploaded_file)
            
            st.success(f"File berhasil diupload! Total {len(df)} baris data.")
            
            # Tampilkan preview data
            with st.expander("Preview Data"):
                st.dataframe(df.head(10), use_container_width=True)
            
            # Validasi kolom
            missing_cols = set(feature_names) - set(df.columns)
            if missing_cols:
                st.error(f"Kolom yang hilang: {missing_cols}")
            else:
                # Pastikan urutan kolom sesuai
                df = df[feature_names]
                
                if st.button("Prediksi Semua Data", use_container_width=True):
                    # Lakukan prediksi batch
                    prediction, proba, model_icon = make_prediction(df, selected_model)
                    
                    # Tambahkan hasil ke DataFrame
                    df['Prediksi'] = ['Ganas' if p == 1 else 'Jinak' for p in prediction]
                    df['Prob_Jinak'] = [p[0]*100 for p in proba]
                    df['Prob_Ganas'] = [p[1]*100 for p in proba]
                    
                    st.subheader(f"{model_icon} Hasil Prediksi - {selected_model}")
                    
                    # Tampilkan hasil
                    st.dataframe(df, use_container_width=True)
                    
                    # Statistik
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Total Data", len(df))
                    
                    with col2:
                        jinak_count = (prediction == 0).sum()
                        st.metric("Jinak", jinak_count)
                    
                    with col3:
                        ganas_count = (prediction == 1).sum()
                        st.metric("Ganas", ganas_count)
                    
                    # Download hasil
                    csv_result = df.to_csv(index=False)
                    st.download_button(
                        label="⬇️ Download Hasil Prediksi",
                        data=csv_result,
                        file_name="hasil_prediksi.csv",
                        mime="text/csv"
                    )
        
        except Exception as e:
            st.error(f"❌ Error saat membaca file: {str(e)}")

# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 20px;'>
    <p><b></b></p>
    <p></p>
    <p></p>
    <hr>
    <p></p>
</div>
""", unsafe_allow_html=True)