import streamlit as st
import pandas as pd
import plotly.express as px
import re
from google import genai
from google.genai import errors

# -----------------------------------------------------------------------------
# 1. Configuración Global de la App
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="IMDb Analytics Dashboard",
    page_icon="🎬",
    layout="wide"
)

# -----------------------------------------------------------------------------
# 2. Pipeline de Carga y Limpieza de Datos (Robustez & Fail-safe)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Cargando y limpiando dataset...")
def load_and_clean_data(file_path: str = "Top_1000_IMDb_movies_New_version.csv") -> pd.DataFrame:
    try:
        # Carga inicial del CSV
        df = pd.read_csv(file_path)
        
        # 1. Limpieza de nombres de columnas para evitar KeyErrors por espacios invisibles
        df.columns = df.columns.str.strip()
        
        # 2. Transformación de la columna 'Gross' (Recaudación)
        if 'Gross' in df.columns:
            # Eliminamos comas, casteamos a string por seguridad y pasamos a numérico
            df['Gross'] = df['Gross'].astype(str).str.replace(',', '', regex=False)
            df['Gross'] = pd.to_numeric(df['Gross'], errors='coerce').fillna(0.0)
            
        # 3. Transformación de 'Released_Year'
        if 'Released_Year' in df.columns:
            # Convertimos a numérico, descartamos inválidos y casteamos a int
            df['Released_Year'] = pd.to_numeric(df['Released_Year'], errors='coerce')
            df.dropna(subset=['Released_Year'], inplace=True)
            df['Released_Year'] = df['Released_Year'].astype(int)
            
        # 4. Limpieza auxiliar: Meta_score (usado en KPIs)
        if 'Meta_score' in df.columns:
            df['Meta_score'] = pd.to_numeric(df['Meta_score'], errors='coerce')
            
        # 5. Limpieza auxiliar: IMDB_Rating (asegurar que es float)
        if 'IMDB_Rating' in df.columns:
             df['IMDB_Rating'] = pd.to_numeric(df['IMDB_Rating'], errors='coerce')
            
        return df

    except FileNotFoundError:
        st.error(f"🚨 Error: No se encontró el archivo '{file_path}'. Verifica que esté en la raíz del repositorio.")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"🚨 Error inesperado procesando los datos: {str(e)}")
        return pd.DataFrame()

# Cargar los datos
movies_df = load_and_clean_data()

# Validación Crítica: Fallback si el DF está vacío
if movies_df.empty:
    st.warning("⚠️ No se pudieron cargar los datos o el DataFrame quedó vacío tras la limpieza. Deteniendo ejecución.")
    st.stop() 

# -----------------------------------------------------------------------------
# 3. Sidebar: Autenticación y Filtros en Cascada
# -----------------------------------------------------------------------------
st.sidebar.title("Configuración ⚙️")

# Input seguro para la API Key de Google Gemini
gemini_api_key = st.sidebar.text_input("Gemini API Key", type="password", 
                                       help="Requerida para el análisis con Inteligencia Artificial.")

st.sidebar.markdown("---")
st.sidebar.header("Filtros de Datos")

# --- Filtro de Director ---
# Manejamos los valores nulos y ordenamos
directors_list = ["Todos"] + sorted(movies_df['Director'].dropna().unique().tolist())
selected_director = st.sidebar.selectbox("Selecciona un Director", directors_list)

# Aplicar lógica del filtro de Director y definir el título dinámico
if selected_director != "Todos":
    filtered_df = movies_df[movies_df['Director'] == selected_director].copy()
    dynamic_title = f"Análisis de Director: {selected_director}"
else:
    filtered_df = movies_df.copy()
    dynamic_title = "Análisis Global de Películas"

# --- Filtro Genérico (en cascada) ---
# Extraemos géneros únicos del dataset YA filtrado por director
raw_genres = filtered_df['Genre'].dropna().str.split(',').explode().str.strip()
unique_genres = sorted(raw_genres.unique().tolist())

selected_genres = st.sidebar.multiselect("Filtrar por Género(s)", unique_genres)

# Lógica de filtrado de Géneros (búsqueda de texto flexible)
if selected_genres:
    # Construimos un patrón regex (ej: "Action|Drama") ignorando mayúsculas/minúsculas
    pattern = '|'.join([re.escape(g) for g in selected_genres])
    filtered_df = filtered_df[filtered_df['Genre'].str.contains(pattern, case=False, na=False)]

# Detener si los filtros dejan el dataframe vacío
if filtered_df.empty:
    st.warning("⚠️ No hay películas que coincidan con esta combinación de filtros.")
    st.stop()

# -----------------------------------------------------------------------------
# 4. Visualización: KPIs y Gráficos (Plotly)
# -----------------------------------------------------------------------------
st.title(dynamic_title)
st.markdown("Explora métricas clave y la distribución de las películas en el dataset.")

# --- KPIs (4 columnas) ---
col1, col2, col3, col4 = st.columns(4)

total_gross = filtered_df['Gross'].sum()
avg_rating = filtered_df['IMDB_Rating'].mean()
avg_meta = filtered_df['Meta_score'].mean()
# Película Top (la de mayor recaudación, verificando que la suma de gross > 0)
top_movie = filtered_df.loc[filtered_df['Gross'].idxmax()]['Series_Title'] if total_gross > 0 else "N/A"

with col1:
    st.metric("Recaudación Total", f"${total_gross:,.0f}")
with col2:
    st.metric("Rating Promedio (IMDb)", f"{avg_rating:.2f}")
with col3:
    st.metric("Meta Score Promedio", f"{avg_meta:.1f}" if pd.notnull(avg_meta) else "N/A")
with col4:
    st.metric("Película Top (Recaudación)", top_movie)

st.markdown("---")

# --- Gráficos de Plotly Express ---
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Top 10 Películas por Recaudación")
    # Extraemos el Top 10 del dataset filtrado actual
    top10_df = filtered_df.nlargest(10, 'Gross').sort_values('Gross', ascending=True)
    fig_bar = px.bar(
        top10_df, 
        x='Gross', 
        y='Series_Title', 
        orientation='h',
        color='IMDB_Rating',
        color_continuous_scale='Viridis',
        labels={'Gross': 'Recaudación ($)', 'Series_Title': 'Película', 'IMDB_Rating': 'IMDb Rating'}
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with chart_col2:
    st.subheader("Rating IMDb vs Recaudación")
    fig_scatter = px.scatter(
        filtered_df, 
        x='IMDB_Rating', 
        y='Gross',
        hover_data=['Series_Title', 'Director', 'Released_Year'],
        color='Gross',
        color_continuous_scale='Plasma',
        labels={'IMDB_Rating': 'Rating IMDb', 'Gross': 'Recaudación ($)'},
        alpha=0.7
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# -----------------------------------------------------------------------------
# 5. Integración de IA: Google GenAI (Smart Context & Streaming)
# -----------------------------------------------------------------------------
st.markdown("---")
st.header("🧠 Insights Inteligentes (Gemini AI)")

if gemini_api_key:
    if st.button("Generar Análisis Automático", type="primary"):
        
        with st.status("Analizando...", expanded=True) as status:
            st.write("Preparando Smart Context...")
            
            # Filtramos solo las columnas requeridas para no saturar los tokens
            ai_cols = ['Series_Title', 'Released_Year', 'IMDB_Rating', 'Gross', 'Director']
            # Aseguramos que existan las columnas para evitar errores
            available_cols = [c for c in ai_cols if c in filtered_df.columns]
            context_df = filtered_df[available_cols].copy()
            
            # Regla de Límite (Max 60 filas)
            if len(context_df) > 60:
                top_gross = context_df.nlargest(30, 'Gross')
                top_rating = context_df.nlargest(30, 'IMDB_Rating')
                # Combinamos y eliminamos duplicados en caso de intersección
                ai_data = pd.concat([top_gross, top_rating]).drop_duplicates()
                st.write(f"⚠️ Dataset extenso ({len(context_df)} filas). Optimizando a las {len(ai_data)} filas más relevantes (Top Recaudación y Rating).")
            else:
                ai_data = context_df
                
            # Convertimos el DataFrame final a un formato digerible para el LLM (CSV)
            csv_context = ai_data.to_csv(index=False)
            
            prompt = f"""
            Actúa como un experto Analista de Datos y Crítico de Cine. 
            Te proporciono el siguiente conjunto de datos filtrado sobre películas (en formato CSV):
            
            {csv_context}
            
            Genera un análisis ejecutivo respondiendo a lo siguiente:
            1. Tendencias principales sobre la recaudación, años de lanzamiento y ratings.
            2. Hallazgos o anomalías interesantes.
            3. Una breve conclusión.
            
            El texto debe ser conciso, profesional y usar formato Markdown (negritas, viñetas).
            """
            
            st.write("Conectando con Google GenAI y transmitiendo respuesta...")
            
            try:
                # Inicialización del cliente con el nuevo SDK
                client = genai.Client(api_key=gemini_api_key)
                
                # Función generadora para habilitar el streaming de la respuesta
                def stream_generator():
                    response = client.models.generate_content_stream(
                        model='gemini-2.5-flash',
                        contents=prompt,
                    )
                    for chunk in response:
                        if chunk.text:
                            yield chunk.text

                # Contenedor para inyectar la respuesta
                response_container = st.empty()
                
                with response_container.container():
                    st.write_stream(stream_generator)
                    
                status.update(label="Análisis IA completado", state="complete", expanded=False)
                
            except errors.APIError as api_err:
                status.update(label="Error de API", state="error", expanded=True)
                st.error(f"Error de credenciales o de la API de Google: {api_err}")
            except Exception as e:
                status.update(label="Error inesperado", state="error", expanded=True)
                st.error(f"Se produjo un error al generar la respuesta: {str(e)}")

else:
    st.info("💡 Introduce tu **Gemini API Key** en la barra lateral para habilitar el análisis de los datos con Inteligencia Artificial.")
