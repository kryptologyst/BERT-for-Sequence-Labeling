"""
Streamlit web interface for BERT Sequence Labeling.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import List, Dict, Any
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from bert_sequence_labeling import BERTSequenceLabeler
from config.config import Config


def initialize_session_state():
    """Initialize Streamlit session state."""
    if 'labeler' not in st.session_state:
        st.session_state.labeler = None
    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False
    if 'predictions_history' not in st.session_state:
        st.session_state.predictions_history = []


def load_model():
    """Load the BERT model."""
    if not st.session_state.model_loaded:
        with st.spinner("Loading BERT model..."):
            try:
                st.session_state.labeler = BERTSequenceLabeler()
                st.session_state.labeler.load_model()
                st.session_state.model_loaded = True
                st.success("Model loaded successfully!")
            except Exception as e:
                st.error(f"Error loading model: {e}")
                return False
    return True


def display_entity_visualization(text: str, entities: List[Dict[str, Any]]):
    """Display entities with color-coded visualization."""
    if not entities:
        st.write("No entities found.")
        return
    
    # Create color mapping for entity types
    color_map = {
        'PER': '#FF6B6B',  # Red for Person
        'ORG': '#4ECDC4',  # Teal for Organization
        'LOC': '#45B7D1',  # Blue for Location
        'MISC': '#96CEB4', # Green for Miscellaneous
    }
    
    # Create HTML visualization
    html_text = text
    for entity in entities:
        entity_text = entity['word']
        entity_type = entity['entity_group']
        color = color_map.get(entity_type, '#D3D3D3')
        
        html_text = html_text.replace(
            entity_text,
            f'<span style="background-color: {color}; padding: 2px 4px; border-radius: 3px; color: white; font-weight: bold;">{entity_text} ({entity_type})</span>'
        )
    
    st.markdown(html_text, unsafe_allow_html=True)


def create_entity_stats_chart(entities: List[Dict[str, Any]]):
    """Create a chart showing entity type distribution."""
    if not entities:
        return None
    
    entity_types = [entity['entity_group'] for entity in entities]
    entity_counts = pd.Series(entity_types).value_counts()
    
    fig = px.pie(
        values=entity_counts.values,
        names=entity_counts.index,
        title="Entity Type Distribution",
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    
    return fig


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="BERT Sequence Labeling",
        page_icon="🤖",
        layout="wide"
    )
    
    initialize_session_state()
    
    # Title and description
    st.title("🤖 BERT Sequence Labeling")
    st.markdown("""
    This application uses BERT for Named Entity Recognition (NER) and other sequence labeling tasks.
    Enter text below to identify entities like persons, organizations, locations, and more.
    """)
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Model selection
        model_options = {
            "BERT Large (CoNLL-03)": "dbmdz/bert-large-cased-finetuned-conll03-english",
            "BERT Base (CoNLL-03)": "dbmdz/bert-base-cased-finetuned-conll03-english",
        }
        
        selected_model = st.selectbox(
            "Select Model",
            options=list(model_options.keys()),
            index=0
        )
        
        model_name = model_options[selected_model]
        
        # Load model button
        if st.button("Load Model", type="primary"):
            with st.spinner("Loading model..."):
                try:
                    st.session_state.labeler = BERTSequenceLabeler(model_name=model_name)
                    st.session_state.labeler.load_model()
                    st.session_state.model_loaded = True
                    st.success("Model loaded successfully!")
                except Exception as e:
                    st.error(f"Error loading model: {e}")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Text Input")
        
        # Text input
        input_text = st.text_area(
            "Enter text to analyze:",
            value="Apple Inc. is located in Cupertino, California. Tim Cook is the CEO.",
            height=150,
            help="Enter any text you want to analyze for named entities."
        )
        
        # Predict button
        if st.button("Analyze Text", type="primary"):
            if not st.session_state.model_loaded:
                st.error("Please load a model first using the sidebar.")
            else:
                with st.spinner("Analyzing text..."):
                    try:
                        # Get predictions
                        predictions = st.session_state.labeler.predict(input_text)
                        
                        if predictions and predictions[0]['entities']:
                            entities = predictions[0]['entities']
                            
                            # Store in history
                            st.session_state.predictions_history.append({
                                'text': input_text,
                                'entities': entities,
                                'timestamp': pd.Timestamp.now()
                            })
                            
                            st.success(f"Found {len(entities)} entities!")
                            
                            # Display results
                            st.header("Results")
                            
                            # Entity visualization
                            st.subheader("Entity Visualization")
                            display_entity_visualization(input_text, entities)
                            
                            # Entity details table
                            st.subheader("Entity Details")
                            entity_df = pd.DataFrame(entities)
                            st.dataframe(entity_df, use_container_width=True)
                            
                            # Statistics chart
                            st.subheader("Entity Statistics")
                            chart = create_entity_stats_chart(entities)
                            if chart:
                                st.plotly_chart(chart, use_container_width=True)
                        
                        else:
                            st.info("No entities found in the text.")
                    
                    except Exception as e:
                        st.error(f"Error during prediction: {e}")
    
    with col2:
        st.header("Model Information")
        
        if st.session_state.model_loaded:
            st.success("✅ Model Loaded")
            st.info(f"**Model:** {model_name}")
            
            # Show available labels
            if st.session_state.labeler and st.session_state.labeler.id2label:
                st.subheader("Available Labels")
                labels = list(st.session_state.labeler.id2label.values())
                for label in labels:
                    st.write(f"• {label}")
        else:
            st.warning("⚠️ No Model Loaded")
            st.info("Use the sidebar to load a model.")
        
        # Prediction history
        if st.session_state.predictions_history:
            st.header("Recent Predictions")
            
            for i, pred in enumerate(reversed(st.session_state.predictions_history[-5:])):
                with st.expander(f"Prediction {len(st.session_state.predictions_history) - i}"):
                    st.write(f"**Text:** {pred['text'][:100]}...")
                    st.write(f"**Entities:** {len(pred['entities'])}")
                    st.write(f"**Time:** {pred['timestamp'].strftime('%H:%M:%S')}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        Built with ❤️ using BERT, Transformers, and Streamlit
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
