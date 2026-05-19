import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px
import urllib.request
import os

# Page configuration
st.set_page_config(
    page_title="COVID-19 X-Ray Classifier",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        height: 3em;
        border-radius: 10px;
        font-size: 18px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 10px 0;
    }
    h1 {
        color: #1f77b4;
        text-align: center;
    }
    .info-box {
        background-color: #e7f3ff;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Class names
CLASS_NAMES = ['Covid', 'Normal', 'Viral Pneumonia']

# Color mapping for classes
CLASS_COLORS = {
    'Covid': '#ff4444',
    'Normal': '#44ff44',
    'Viral Pneumonia': '#ffaa44'
}

# @st.cache_resource
# def load_model():
    # """Load the trained model"""
    # try:
    #     model = tf.keras.models.load_model('best_covid_model.h5')
    #     return model
    # except Exception as e:
    #     st.error(f"Error loading model: {e}")
    #     st.info("Please ensure 'best_covid_model.h5' is in the same directory as this app.")
    #     return None


@st.cache_resource
def load_model():
    """Load the trained model, downloading it from GitHub Releases if missing"""
    model_path = 'best_covid_model.h5'
    
    # 1. URL pointing directly to your GitHub Release asset
    release_url = "    https://github.com/Amisha6572/covid_classification/releases/download/V1.0.0/best_covid_model.h5"
   
    # 2. If the file isn't in the cloud server container yet, download it
    if not os.path.exists(model_path):
        try:
            with st.spinner("Downloading model weights from GitHub Release... This might take a moment."):
                urllib.request.urlretrieve(release_url, model_path)
                st.success("Model download successful!")
        except Exception as download_error:
            st.error(f"Failed to download model from release: {download_error}")
            return None

    # 3. Now load it exactly like you did before
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def model_has_rescaling(model):
    """Check if the model has a built-in Rescaling layer (handles normalization internally)."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Rescaling):
            return True
        # Also check nested Sequential layers (e.g. data_augmentation sub-model)
        if isinstance(layer, tf.keras.Sequential):
            for sub_layer in layer.layers:
                if isinstance(sub_layer, tf.keras.layers.Rescaling):
                    return True
    return False


def preprocess_image(image, model, target_size=(128, 128)):
    """Preprocess the image for prediction.

    If the model has a built-in Rescaling layer, feed raw pixels (0-255).
    Otherwise normalise to 0-1 here.
    """
    # Resize
    img = image.resize(target_size)

    # Convert to array
    img_array = np.array(img, dtype=np.float32)

    # Ensure RGB (3 channels)
    if len(img_array.shape) == 2:          # Grayscale → RGB
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[-1] == 4:         # RGBA → RGB
        img_array = img_array[:, :, :3]

    # Normalise only when the model does NOT have Rescaling built-in
    if not model_has_rescaling(model):
        img_array = img_array / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

def predict(model, image):
    """Make prediction on the image"""
    # Preprocess (normalization handled automatically based on model architecture)
    processed_img = preprocess_image(image, model)

    # Predict
    predictions = model.predict(processed_img, verbose=0)
    
    # Get predicted class and confidence
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx]
    predicted_class = CLASS_NAMES[predicted_class_idx]
    
    # Get all probabilities
    probabilities = {CLASS_NAMES[i]: float(predictions[0][i]) for i in range(len(CLASS_NAMES))}
    
    return predicted_class, confidence, probabilities

def create_probability_chart(probabilities):
    """Create an interactive bar chart for probabilities"""
    classes = list(probabilities.keys())
    probs = list(probabilities.values())
    colors = [CLASS_COLORS[cls] for cls in classes]
    
    fig = go.Figure(data=[
        go.Bar(
            x=classes,
            y=probs,
            marker_color=colors,
            text=[f'{p*100:.2f}%' for p in probs],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Prediction Probabilities",
        xaxis_title="Class",
        yaxis_title="Probability",
        yaxis=dict(range=[0, 1]),
        height=400,
        template="plotly_white"
    )
    
    return fig

def create_gauge_chart(confidence, predicted_class):
    """Create a gauge chart for confidence"""
    color = CLASS_COLORS[predicted_class]
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=confidence * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Confidence Level", 'font': {'size': 24}},
        number={'suffix': "%", 'font': {'size': 40}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': '#ffcccc'},
                {'range': [50, 75], 'color': '#ffffcc'},
                {'range': [75, 100], 'color': '#ccffcc'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(height=300)
    
    return fig

# Main app
def main():
    # Header
    st.markdown("<h1>🏥 COVID-19 X-Ray Image Classifier</h1>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <h3>📋 About This Application</h3>
        <p>This AI-powered application analyzes chest X-ray images to classify them into three categories:</p>
        <ul>
            <li><strong>COVID-19</strong>: X-rays showing COVID-19 pneumonia patterns</li>
            <li><strong>Normal</strong>: Healthy chest X-rays</li>
            <li><strong>Viral Pneumonia</strong>: X-rays showing viral pneumonia (non-COVID)</li>
        </ul>
        <p><em>⚠️ Disclaimer: This is a demonstration tool and should not be used for actual medical diagnosis. 
        Always consult healthcare professionals for medical advice.</em></p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/coronavirus.png", width=100)
        st.title("Settings")
        
        st.markdown("---")
        
        st.markdown("### 📊 Model Information")
        st.info("""
        **Model Architecture:** CNN
        - Input Size: 128x128
        - Classes: 3
        - Framework: TensorFlow/Keras
        """)
        
        st.markdown("---")
        
        st.markdown("### 📁 Sample Images")
        st.markdown("""
        You can test the model with:
        - Your own X-ray images
        - Sample images from the test dataset
        """)
        
        st.markdown("---")
        
        show_details = st.checkbox("Show Technical Details", value=False)
    
    # Load model
    model = load_model()
    
    if model is None:
        st.error("❌ Model could not be loaded. Please check if 'best_covid_model.h5' exists.")
        st.stop()
    
    st.success("✅ Model loaded successfully!")
    
    # File uploader
    st.markdown("### 📤 Upload X-Ray Image")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Choose an X-ray image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a chest X-ray image in JPG, JPEG, or PNG format"
        )
    
    with col2:
        # Sample image selector
        use_sample = st.checkbox("Or use a sample image")
        if use_sample:
            sample_class = st.selectbox("Select sample class:", CLASS_NAMES)
            sample_images = {
                'Covid': 'Covid19-dataset/test/Covid/0100.jpeg',
                'Normal': 'Covid19-dataset/test/Normal/0105.jpeg',
                'Viral Pneumonia': 'Covid19-dataset/test/Viral Pneumonia/0101.jpeg'
            }
            sample_path = sample_images[sample_class]
    
    # Process image
    if uploaded_file is not None or (use_sample and sample_path):
        st.markdown("---")
        
        # Load image
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.markdown("### 🖼️ Uploaded Image")
        else:
            try:
                image = Image.open(sample_path).convert('RGB')
                st.markdown(f"### 🖼️ Sample Image: {sample_class}")
            except:
                st.error(f"Could not load sample image from {sample_path}")
                st.stop()
        
        # Display image and predictions side by side
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(image, caption="Input X-Ray Image", use_container_width=True)
            
            if st.button("🔍 Analyze Image", key="predict_btn"):
                st.session_state.analyze = True
        
        with col2:
            if 'analyze' in st.session_state and st.session_state.analyze:
                with st.spinner("🔄 Analyzing image..."):
                    # Make prediction
                    predicted_class, confidence, probabilities = predict(model, image)
                    
                    # Display results
                    st.markdown("### 📊 Prediction Results")
                    
                    # Result box with color
                    result_color = CLASS_COLORS[predicted_class]
                    st.markdown(f"""
                    <div style="background-color: {result_color}; padding: 20px; border-radius: 10px; text-align: center;">
                        <h2 style="color: white; margin: 0;">Predicted: {predicted_class}</h2>
                        <h3 style="color: white; margin: 10px 0 0 0;">Confidence: {confidence*100:.2f}%</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Confidence interpretation
                    if confidence > 0.9:
                        st.success("🎯 Very High Confidence")
                    elif confidence > 0.75:
                        st.info("✅ High Confidence")
                    elif confidence > 0.5:
                        st.warning("⚠️ Moderate Confidence")
                    else:
                        st.error("❌ Low Confidence - Results may be unreliable")
        
        # Show detailed analysis
        if 'analyze' in st.session_state and st.session_state.analyze:
            st.markdown("---")
            st.markdown("### 📈 Detailed Analysis")
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                # Probability bar chart
                fig_bar = create_probability_chart(probabilities)
                st.plotly_chart(fig_bar, use_container_width=True)
            
            with col2:
                # Confidence gauge
                fig_gauge = create_gauge_chart(confidence, predicted_class)
                st.plotly_chart(fig_gauge, use_container_width=True)
            
            # Probability table
            st.markdown("### 📋 Probability Breakdown")
            prob_df = {
                "Class": list(probabilities.keys()),
                "Probability": [f"{p*100:.2f}%" for p in probabilities.values()],
                "Raw Score": [f"{p:.4f}" for p in probabilities.values()]
            }
            st.table(prob_df)
            
            # Technical details
            if show_details:
                st.markdown("---")
                st.markdown("### 🔧 Technical Details")
                
                with st.expander("Model Architecture"):
                    st.code("""
Model: Sequential CNN
- Data Augmentation Layer
- Rescaling Layer (1./255)
- Conv2D(32, 3x3) + ReLU + MaxPooling
- Conv2D(64, 3x3) + ReLU + MaxPooling
- Conv2D(128, 3x3) + ReLU + MaxPooling
- Flatten
- Dropout(0.5)
- Dense(128) + ReLU
- Dense(64) + ReLU
- Dense(32) + ReLU
- Dense(3) + Softmax
                    """)
                
                with st.expander("Preprocessing Steps"):
                    st.markdown("""
                    1. Resize image to 128x128 pixels
                    2. Convert to RGB (3 channels)
                    3. Add batch dimension
                    4. Normalization handled by model's Rescaling layer
                    """)
                
                with st.expander("Raw Prediction Output"):
                    st.json(probabilities)
    
    else:
        # Instructions when no image is uploaded
        st.markdown("---")
        st.info("👆 Please upload an X-ray image or select a sample image to begin analysis.")
        
        # Show example images
        st.markdown("### 📸 Example X-Ray Images")
        
        example_cols = st.columns(3)
        example_images = [
            ("Covid19-dataset/test/Covid/0100.jpeg", "COVID-19"),
            ("Covid19-dataset/test/Normal/0105.jpeg", "Normal"),
            ("Covid19-dataset/test/Viral Pneumonia/0101.jpeg", "Viral Pneumonia")
        ]
        
        for col, (img_path, label) in zip(example_cols, example_images):
            with col:
                try:
                    img = Image.open(img_path)
                    st.image(img, caption=label, use_container_width=True)
                except:
                    st.warning(f"Sample image not found: {img_path}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 20px;">
        <p>🏥 COVID-19 X-Ray Classifier | Built with Streamlit & TensorFlow</p>
        <p><em>For educational and demonstration purposes only</em></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
