import streamlit as st
import pandas as pd
import numpy as np
import pickle
import random
import string
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="Water Potability Analyzer",
    page_icon="💧",
    layout="wide"
)

st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stAlert {
        margin-top: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_scaler():
    try:
        model = pickle.load(open('model.pkl', 'rb'))
        try:
            scaler = pickle.load(open('scaler.pkl', 'rb'))
        except:
            scaler = None
        return model, scaler
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

@st.cache_data
def load_data():
    try:
        df = pd.read_csv('water_potability.csv')
        df['ph'] = df['ph'].fillna(df['ph'].mean())
        df['Trihalomethanes'] = df['Trihalomethanes'].fillna(df['Trihalomethanes'].mean())
        df['Sulfate'] = df['Sulfate'].fillna(df['Sulfate'].mean())
        return df
    except:
        return None

model, saved_scaler = load_model_and_scaler()
df = load_data()

feature_names = ['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 
                'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity']

st.markdown('<h1 class="main-header">💧 Water Potability Analyzer</h1>', unsafe_allow_html=True)
st.markdown("### Predict water safety using machine learning")

with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/water.png", width=100)
    st.title("Navigation")
    page = st.radio("Select Mode:", 
                    ["Manual Input", "Natural Language Input", "Batch Analysis", "Feature Analysis", "Data Insights"])
    
    st.markdown("---")
    st.markdown("### About")
    st.info("This application uses Random Forest classifier to predict water potability based on 9 key parameters.")
    
    if model:
        st.success("✅ Model loaded")
    else:
        st.error("❌ Model not found")

def get_scaler(X_train=None):
    if saved_scaler is not None:
        return saved_scaler
    elif df is not None:
        X = df.drop('Potability', axis=1)
        scaler = StandardScaler()
        scaler.fit(X)
        return scaler
    elif X_train is not None:
        scaler = StandardScaler()
        scaler.fit(X_train)
        return scaler
    else:
        return StandardScaler()

if page == "Manual Input":
    st.header("🔬 Manual Parameter Input")
    st.markdown("Enter water quality parameters below:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        ph = st.number_input("pH Value", min_value=0.0, max_value=14.0, value=7.0, step=0.1, 
                            help="Acidity/Alkalinity level (0-14)")
        Hardness = st.number_input("Hardness (mg/L)", min_value=0.0, max_value=400.0, value=200.0, step=1.0,
                                   help="Mineral content in water")
        Solids = st.number_input("Total Solids (ppm)", min_value=0.0, max_value=70000.0, value=20000.0, step=100.0,
                                help="Total dissolved solids")
    
    with col2:
        Chloramines = st.number_input("Chloramines (ppm)", min_value=0.0, max_value=15.0, value=7.0, step=0.1,
                                      help="Disinfectant level")
        Sulfate = st.number_input("Sulfate (mg/L)", min_value=0.0, max_value=500.0, value=330.0, step=1.0,
                                  help="Sulfate concentration")
        Conductivity = st.number_input("Conductivity (μS/cm)", min_value=0.0, max_value=800.0, value=400.0, step=1.0,
                                       help="Ability to conduct electricity")
    
    with col3:
        Organic_carbon = st.number_input("Organic Carbon (ppm)", min_value=0.0, max_value=30.0, value=14.0, step=0.1,
                                        help="Organic matter content")
        Trihalomethanes = st.number_input("Trihalomethanes (μg/L)", min_value=0.0, max_value=125.0, value=66.0, step=0.1,
                                         help="Disinfection byproducts")
        Turbidity = st.number_input("Turbidity (NTU)", min_value=0.0, max_value=8.0, value=3.9, step=0.1,
                                    help="Water cloudiness")
    
    if st.button("🔍 Analyze Water Quality", type="primary", use_container_width=True):
        if model is None:
            st.error("Model not loaded. Please ensure model.pkl is available.")
        else:
            input_data = np.array([[ph, Hardness, Solids, Chloramines, Sulfate, 
                                   Conductivity, Organic_carbon, Trihalomethanes, Turbidity]])
            
            scaler = get_scaler()
            input_scaled = scaler.transform(input_data)
            
            try:
                prediction_proba = model.predict_proba(input_scaled)
                safe_proba = prediction_proba[0][1]
                prediction = model.predict(input_scaled)[0]
                
                st.markdown("---")
                st.subheader("📊 Analysis Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Prediction", "✅ Safe" if prediction == 1 else "⚠️ Unsafe")
                with col2:
                    st.metric("Confidence", f"{safe_proba*100:.1f}%")
                with col3:
                    status = "Excellent" if safe_proba > 0.8 else "Good" if safe_proba > 0.6 else "Fair" if safe_proba > 0.4 else "Poor"
                    st.metric("Water Quality", status)
                
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=safe_proba * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Safety Probability", 'font': {'size': 24}},
                    delta={'reference': 80, 'increasing': {'color': "green"}},
                    gauge={
                        'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                        'bar': {'color': "darkblue"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 40], 'color': '#ffcdd2'},
                            {'range': [40, 60], 'color': '#fff9c4'},
                            {'range': [60, 80], 'color': '#c8e6c9'},
                            {'range': [80, 100], 'color': '#a5d6a7'}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                wqi_categories = {
                    "Excellent": (90, 100),
                    "Good": (70, 89),
                    "Fair": (50, 69),
                    "Poor": (0, 49)
                }
                
                wqi_score = safe_proba * 100
                wqi_category = "Poor"
                for category, (lower, upper) in wqi_categories.items():
                    if lower <= wqi_score <= upper:
                        wqi_category = category
                        break
                
                st.info(f"**Water Quality Index Category:** {wqi_category} (Range: {wqi_categories[wqi_category][0]}-{wqi_categories[wqi_category][1]})")
                
                st.markdown("### 💡 Recommendations")
                if safe_proba > 0.8:
                    st.success("✅ Water is likely safe for consumption. No immediate action needed.")
                elif safe_proba > 0.5:
                    st.warning("⚠️ Water quality is acceptable but consider additional testing for verification.")
                else:
                    st.error("❌ Water is likely unsafe for consumption. Immediate treatment or alternative source recommended.")
                    
            except Exception as e:
                st.error(f"Error during prediction: {str(e)}")

elif page == "Natural Language Input":
    st.header("💬 Natural Language Analysis")
    st.markdown("Describe water quality in natural language using keywords like 'high', 'moderate', 'average', or 'low'")
    
    with st.expander("📝 Example Descriptions"):
        st.markdown("""
        - "Water has high pH, moderate hardness, and low chloramines"
        - "There is average pH value, water has high hardness, contains moderate solids and low sulfate"
        - "High conductivity water with moderate organic carbon and low turbidity"
        - "Average pH, high solids, moderate trihalomethanes"
        """)
    
    sentence = st.text_area("Enter description:", height=100,
                           placeholder="Example: Water has average pH value, high hardness, moderate solids, and low chloramines...")
    
    if st.button("🔍 Analyze Description", type="primary", use_container_width=True):
        if not sentence:
            st.warning("Please enter a description.")
        elif model is None:
            st.error("Model not loaded. Please ensure model.pkl is available.")
        else:
            translator = str.maketrans('', '', string.punctuation)
            sentence_clean = sentence.translate(translator)
            ws = sentence_clean.lower().split()
            
            ranges = {
                'ph': {'high': (8.6, 14), 'moderate': (6, 9), 'average': (6, 9), 'low': (0, 7.4)},
                'hardness': {'high': (197, 324), 'moderate': (47.3, 197), 'average': (47.3, 197), 'low': (0, 47.3)},
                'solids': {'high': (20928, 61226), 'moderate': (320, 20929), 'average': (320, 20929), 'low': (0, 321)},
                'chloramines': {'high': (7.13, 14.13), 'moderate': (0.352, 7.13), 'average': (0.352, 7.13), 'low': (0, 0.353)},
                'sulfate': {'high': (334, 482), 'moderate': (129, 335), 'average': (129, 335), 'low': (0, 130)},
                'conductivity': {'high': (421.88, 754.34), 'moderate': (181.48, 422.88), 'average': (181.48, 422.88), 'low': (0, 182.48)},
                'organic_carbon': {'high': (14.21, 29.30), 'moderate': (2.20, 15.21), 'average': (2.20, 15.21), 'low': (0, 3.20)},
                'trihalomethanes': {'high': (66.39, 254), 'moderate': (0.738, 67.39), 'average': (0.738, 67.39), 'low': (0, 0.738)},
                'turbidity': {'high': (3.955, 7.739), 'moderate': (1.45, 4.955), 'average': (1.45, 4.955), 'low': (0, 2.45)}
            }
            
            param_values = {}
            param_found = {}
            
            for param in ranges.keys():
                param_found[param] = False
                for i, word in enumerate(ws):
                    if word == param or (param == 'organic_carbon' and word in ['organic', 'carbon']):
                        level = None
                        if i > 0 and ws[i-1] in ['high', 'moderate', 'average', 'low']:
                            level = ws[i-1]
                        elif i < len(ws) - 2 and ws[i+2] in ['high', 'moderate', 'average', 'low']:
                            level = ws[i+2]
                        elif i < len(ws) - 1 and ws[i+1] in ['high', 'moderate', 'average', 'low']:
                            level = ws[i+1]
                        
                        if level and level in ranges[param]:
                            param_values[param] = random.uniform(ranges[param][level][0], ranges[param][level][1])
                            param_found[param] = True
                            break
            
            default_ranges = {
                'ph': (6.5, 8.5),
                'hardness': (50, 250),
                'solids': (5000, 25000),
                'chloramines': (2, 10),
                'sulfate': (150, 350),
                'conductivity': (200, 600),
                'organic_carbon': (5, 20),
                'trihalomethanes': (20, 80),
                'turbidity': (1, 5)
            }
            
            for param in ranges.keys():
                if param not in param_values:
                    param_values[param] = random.uniform(default_ranges[param][0], default_ranges[param][1])
            
            input_list = [
                param_values['ph'],
                param_values['hardness'],
                param_values['solids'],
                param_values['chloramines'],
                param_values['sulfate'],
                param_values['conductivity'],
                param_values['organic_carbon'],
                param_values['trihalomethanes'],
                param_values['turbidity']
            ]
            
            input_data = np.array([input_list])
            
            scaler = get_scaler()
            input_scaled = scaler.transform(input_data)
            
            try:
                prediction_proba = model.predict_proba(input_scaled)
                safe_proba = prediction_proba[0][1]
                
                st.markdown("---")
                st.subheader("📊 Interpreted Parameters & Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### Generated Values:")
                    for i, name in enumerate(feature_names):
                        detected = "✓" if param_found.get(name.lower(), False) else "○"
                        st.write(f"{detected} **{name}:** {input_list[i]:.2f}")
                    
                    st.caption("✓ = Detected from description | ○ = Default value used")
                
                with col2:
                    st.markdown("#### Prediction:")
                    st.metric("Safety Probability", f"{safe_proba*100:.1f}%", 
                             delta=f"{(safe_proba-0.5)*100:.1f}% from threshold")
                    
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=safe_proba * 100,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        gauge={
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 50], 'color': '#ffcdd2'},
                                {'range': [50, 80], 'color': '#fff9c4'},
                                {'range': [80, 100], 'color': '#a5d6a7'}
                            ]
                        }
                    ))
                    fig.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=20))
                    st.plotly_chart(fig, use_container_width=True)
                    
                    if safe_proba > 0.8:
                        st.success("✅ Water is likely safe for consumption.")
                    elif safe_proba > 0.5:
                        st.warning("⚠️ Water might be safe, consider further testing.")
                    else:
                        st.error("❌ Water is likely unsafe for consumption.")
                
            except Exception as e:
                st.error(f"Error during prediction: {str(e)}")

elif page == "Batch Analysis":
    st.header("📁 Batch Water Analysis")
    st.markdown("Upload a CSV file with water quality parameters for batch prediction")
    
    with st.expander("📋 CSV Format Requirements"):
        st.markdown("""
        Your CSV file should contain the following columns:
        - `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, 
        - `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`
        
        Column names must match exactly (case-sensitive).
        """)
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.subheader("📋 Uploaded Data Preview")
            st.dataframe(batch_df.head(10), use_container_width=True)
            
            missing_cols = [col for col in feature_names if col not in batch_df.columns]
            if missing_cols:
                st.error(f"Missing required columns: {', '.join(missing_cols)}")
            else:
                if st.button("🔍 Analyze All Samples", type="primary"):
                    if model is None:
                        st.error("Model not loaded. Please ensure model.pkl is available.")
                    else:
                        X_batch = batch_df[feature_names].copy()
                        
                        scaler = get_scaler()
                        if hasattr(scaler, 'mean_'):
                            X_batch = X_batch.fillna(pd.Series(scaler.mean_, index=feature_names))
                        X_scaled = scaler.transform(X_batch.values)
                        
                        predictions = model.predict(X_scaled)
                        predictions_proba = model.predict_proba(X_scaled)
                        
                        batch_df['Prediction'] = predictions
                        batch_df['Safety_Probability'] = predictions_proba[:, 1] * 100
                        batch_df['Status'] = batch_df['Prediction'].apply(lambda x: '✅ Safe' if x == 1 else '⚠️ Unsafe')
                        
                        def get_wqi_category(prob):
                            if prob >= 90:
                                return "Excellent"
                            elif prob >= 70:
                                return "Good"
                            elif prob >= 50:
                                return "Fair"
                            else:
                                return "Poor"
                        
                        batch_df['WQI_Category'] = batch_df['Safety_Probability'].apply(get_wqi_category)
                        
                        st.subheader("📊 Results Summary")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Samples", len(batch_df))
                        with col2:
                            st.metric("Safe Samples", sum(predictions == 1))
                        with col3:
                            st.metric("Unsafe Samples", sum(predictions == 0))
                        with col4:
                            avg_prob = batch_df['Safety_Probability'].mean()
                            st.metric("Avg Safety", f"{avg_prob:.1f}%")
                        
                        fig = px.histogram(batch_df, x='Safety_Probability', 
                                         color='Status',
                                         title='Distribution of Safety Probabilities',
                                         labels={'Safety_Probability': 'Safety Probability (%)'},
                                         nbins=20)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        st.subheader("📋 Detailed Results")
                        st.dataframe(batch_df, use_container_width=True)
                        
                        csv = batch_df.to_csv(index=False)
                        st.download_button(
                            "📥 Download Results CSV", 
                            csv, 
                            "water_analysis_results.csv", 
                            "text/csv",
                            use_container_width=True
                        )
                
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

elif page == "Feature Analysis":
    st.header("🔬 Feature Importance & RFE Analysis")
    st.markdown("Analyze which water parameters have the most impact on potability prediction")
    
    if model is None:
        st.error("Model not loaded. Please ensure model.pkl is available.")
    elif df is None:
        st.error("Dataset not loaded. Please ensure water_potability.csv is available.")
    else:
        st.subheader("📊 Feature Importance")
        
        try:
            feature_importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            fig = px.bar(feature_importance, 
                        x='Importance', 
                        y='Feature',
                        orientation='h',
                        title='Feature Importance Ranking',
                        color='Importance',
                        color_continuous_scale='Blues')
            fig.update_layout(yaxis={'categoryorder': 'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(feature_importance, use_container_width=True)
            
        except Exception as e:
            st.warning(f"Feature importance not available: {str(e)}")
        
        st.markdown("---")
        st.subheader("🎯 Recursive Feature Elimination (RFE)")
        st.markdown("Identify the most critical features for prediction")
        
        n_features = st.slider("Number of features to select:", 
                              min_value=2, max_value=len(feature_names), value=5)
        
        if st.button("🔍 Run RFE Analysis", type="primary"):
            with st.spinner("Running RFE analysis..."):
                try:
                    raw_df = pd.read_csv('water_potability.csv')
                    X = raw_df[feature_names]
                    y = raw_df['Potability']
                    
                    from sklearn.model_selection import train_test_split
                    from sklearn.impute import SimpleImputer
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42, stratify=y
                    )
                    imputer = SimpleImputer(strategy='mean')
                    X_train_imp = imputer.fit_transform(X_train)
                    X_test_imp = imputer.transform(X_test)
                    rfe_scaler = StandardScaler()
                    X_train_scaled = rfe_scaler.fit_transform(X_train_imp)
                    X_test_scaled = rfe_scaler.transform(X_test_imp)
                    
                    rfe = RFE(model, n_features_to_select=n_features)
                    rfe.fit(X_train_scaled, y_train)
                    
                    rfe_results = pd.DataFrame({
                        'Feature': feature_names,
                        'Ranking': rfe.ranking_,
                        'Selected': rfe.support_
                    }).sort_values('Ranking')
                    
                    rfe_results['Status'] = rfe_results['Selected'].apply(
                        lambda x: '✅ Selected' if x else '❌ Not Selected'
                    )
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### RFE Results")
                        st.dataframe(rfe_results, use_container_width=True)
                    
                    with col2:
                        st.markdown("#### Selected Features")
                        selected_features = rfe_results[rfe_results['Selected']]['Feature'].tolist()
                        for feat in selected_features:
                            st.success(f"✅ {feat}")
                        
                        st.info(f"**RFE Score:** {rfe.score(X_test_scaled, y_test)*100:.2f}%")
                    
                    fig = px.bar(rfe_results, 
                               x='Ranking', 
                               y='Feature',
                               orientation='h',
                               title='RFE Feature Rankings (1 = Most Important)',
                               color='Selected',
                               color_discrete_map={True: '#4CAF50', False: '#F44336'})
                    fig.update_layout(yaxis={'categoryorder': 'total descending'})
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error during RFE analysis: {str(e)}")

elif page == "Data Insights":
    st.header("📈 Water Quality Data Insights")
    
    if df is not None:
        tab1, tab2, tab3, tab4 = st.tabs(["Statistics", "Distributions", "Correlations", "Class Balance"])
        
        with tab1:
            st.subheader("📊 Descriptive Statistics")
            st.dataframe(df.describe(), use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Samples", len(df))
            with col2:
                safe_count = df['Potability'].sum()
                st.metric("Safe Water Samples", safe_count)
            with col3:
                st.metric("Safe Water %", f"{(safe_count/len(df)*100):.1f}%")
            
            st.markdown("#### Missing Values (After Imputation)")
            missing = df.isnull().sum()
            if missing.sum() == 0:
                st.success("✅ No missing values in the dataset")
            else:
                st.dataframe(missing[missing > 0], use_container_width=True)
        
        with tab2:
            st.subheader("📉 Parameter Distributions")
            
            col1, col2 = st.columns([2, 1])
            with col1:
                feature = st.selectbox("Select Parameter", feature_names)
            with col2:
                show_by_potability = st.checkbox("Split by Potability", value=True)
            
            if show_by_potability:
                fig = px.histogram(df, x=feature, color='Potability',
                                 title=f'{feature} Distribution by Potability',
                                 labels={'Potability': 'Potable'},
                                 barmode='overlay',
                                 marginal='box')
            else:
                fig = px.histogram(df, x=feature,
                                 title=f'{feature} Distribution',
                                 marginal='box')
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown(f"#### {feature} Statistics")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean", f"{df[feature].mean():.2f}")
            with col2:
                st.metric("Median", f"{df[feature].median():.2f}")
            with col3:
                st.metric("Std Dev", f"{df[feature].std():.2f}")
            with col4:
                st.metric("Range", f"{df[feature].max() - df[feature].min():.2f}")
        
        with tab3:
            st.subheader("🔗 Correlation Analysis")
            
            corr_matrix = df.corr()
            
            fig = px.imshow(corr_matrix, 
                           text_auto=True,
                           aspect='auto',
                           color_continuous_scale='RdBu_r',
                           title='Feature Correlation Heatmap',
                           zmin=-1, zmax=1)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("#### Correlations with Potability")
            potability_corr = corr_matrix['Potability'].drop('Potability').sort_values(ascending=False)
            
            corr_df = pd.DataFrame({
                'Feature': potability_corr.index,
                'Correlation': potability_corr.values
            })
            
            fig = px.bar(corr_df, x='Correlation', y='Feature',
                        orientation='h',
                        title='Feature Correlation with Potability',
                        color='Correlation',
                        color_continuous_scale='RdBu_r',
                        color_continuous_midpoint=0)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab4:
            st.subheader("⚖️ Class Balance Analysis")
            
            potability_counts = df['Potability'].value_counts()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.pie(values=potability_counts.values, 
                           names=['Not Potable', 'Potable'],
                           title='Class Distribution',
                           color_discrete_sequence=['#FF6B6B', '#4ECDC4'])
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.bar(x=['Not Potable (0)', 'Potable (1)'], 
                           y=potability_counts.values,
                           title='Sample Counts by Class',
                           labels={'x': 'Class', 'y': 'Count'},
                           color=potability_counts.values,
                           color_continuous_scale='Viridis')
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("#### Class Balance Metrics")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Not Potable (0)", potability_counts[0])
            with col2:
                st.metric("Potable (1)", potability_counts[1])
            with col3:
                balance_ratio = min(potability_counts) / max(potability_counts)
                st.metric("Balance Ratio", f"{balance_ratio:.2f}")
            
            if balance_ratio < 0.5:
                st.warning("⚠️ Dataset is imbalanced. Consider using stratified sampling or class weighting.")
            else:
                st.success("✅ Dataset is reasonably balanced.")
    else:
        st.warning("Dataset not available. Please ensure 'water_potability.csv' is in the same directory.")

st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>💧 Water Potability Analyzer | Built with Streamlit & Machine Learning</p>
        <p style='font-size: 0.9em;'>Model: Random Forest Classifier | Features: 9 Water Quality Parameters</p>
    </div>
""", unsafe_allow_html=True)