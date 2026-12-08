"""Minimal AI AIR-JAK UI example. Run: streamlit run air_jak_ui_streamlit.py
Use the trained notebook ZIP/run-folder plus ORIGINAL hourly CSV. No retraining.
"""
from pathlib import Path
import pandas as pd
import streamlit as st
from air_jak_model import AirJakModel

st.set_page_config(page_title='AI AIR-JAK', layout='wide')
st.title('AI AIR-JAK | Prediksi Kualitas Udara & SHAP')
st.caption('GAT – BiLSTM – Temporal Attention | Satu model untuk setiap polutan')

with st.sidebar:
    st.subheader('Sumber model dan data')
    artifact_path = st.text_input('Path ZIP / folder model', value='results_GAT_BiLSTM_AT_Single.zip')
    csv_path = st.text_input('Path CSV Jakarta', value='AQI_Jakarta_2024_2025_No_Congestion.csv')

@st.cache_resource(show_spinner='Memuat model dan data...')
def get_service(artifact, data):
    return AirJakModel(artifact, data, device='cpu')

if not artifact_path or not csv_path or not Path(artifact_path).exists() or not Path(csv_path).exists():
    st.info('Isi path ZIP/folder hasil training dan path dataset CSV asli di sidebar.')
    st.stop()

try:
    service = get_service(artifact_path, csv_path)
except Exception as exc:
    st.error(f'Gagal memuat AI AIR-JAK: {exc}')
    st.stop()

c1, c2 = st.columns(2)
with c1:
    station = st.selectbox('Stasiun', service.stations,
                           format_func=lambda x: f'{x} — {service.station_names.get(x,x)}')
with c2:
    pollutant = st.selectbox('Polutan', service.pollutants)

st.caption(f'Forecast horizon: {service.horizon} jam | Lookback: {service.lookback} jam')
if st.button('Tampilkan prediksi dan SHAP', type='primary'):
    try:
        result = service.predict(station, pollutant)
        a, b = st.columns([1, 2])
        with a:
            st.metric(f'Prediksi {pollutant}', f'{result.prediction:,.3f}')
            st.caption(f'Waktu prediksi: {result.forecast_time}')
            st.caption('Satuan mengikuti dataset asli; cek metadata konsentrasi.')
        with b:
            try:
                metrics = service.historical_metrics(station, pollutant)
                st.subheader('Metrik evaluasi')
                st.dataframe(metrics, use_container_width=True, hide_index=True)
            except FileNotFoundError as exc:
                st.info(str(exc))
        st.subheader('Hasil perbandingan observasi dan prediksi')
        try:
            hist = service.historical_predictions(station, pollutant)
            if {'actual', 'predicted'}.issubset(hist.columns):
                hist = hist.reset_index(drop=True)
                st.line_chart(hist[['actual','predicted']].rename(
                    columns={'actual':'Observed','predicted':'Predicted'}))
        except FileNotFoundError as exc:
            st.info(str(exc))
        st.subheader('SHAP per stasiun & polutan')
        try:
            st.image(str(service.shap_png_path(station,pollutant)))
            st.dataframe(service.get_shap(station,pollutant),hide_index=True,use_container_width=True)
        except FileNotFoundError as exc:
            st.warning(f'SHAP dari notebook belum tersedia: {exc}')
        st.subheader('SHAP agregat seluruh stasiun')
        try:
            st.image(str(service.shap_png_path(station,pollutant,aggregate=True)))
        except FileNotFoundError as exc:
            st.info(str(exc))
    except Exception as exc:
        st.error(f'Gagal membuat prediksi: {exc}')
