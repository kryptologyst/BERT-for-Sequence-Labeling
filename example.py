#!/usr/bin/env python3
"""
Example script demonstrating BERT Sequence Labeling usage.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from bert_sequence_labeling import BERTSequenceLabeler


def main():
    """Demonstrate BERT sequence labeling capabilities."""
    print("🤖 BERT Sequence Labeling Demo")
    print("=" * 40)
    
    # Initialize the labeler
    print("📥 Initializing BERT Sequence Labeler...")
    labeler = BERTSequenceLabeler()
    
    # Load the model
    print("🔄 Loading pre-trained model...")
    labeler.load_model()
    
    # Sample texts for demonstration
    sample_texts = [
        "Apple Inc. is located in Cupertino, California.",
        "Tim Cook is the CEO of Apple Inc.",
        "The conference will be held in New York City next month.",
        "Microsoft Corporation was founded by Bill Gates and Paul Allen.",
        "Sarah Johnson is a professor at Stanford University."
    ]
    
    print("\n🔍 Analyzing sample texts...")
    print("=" * 40)
    
    for i, text in enumerate(sample_texts, 1):
        print(f"\n📝 Text {i}: {text}")
        
        # Get token-level predictions
        token_predictions = labeler.predict_tokens(text)
        
        print("🏷️  Token-level predictions:")
        for token, label in token_predictions:
            if label != 'O':  # Only show non-O labels
                print(f"   {token}: {label}")
        
        # Get entity-level predictions
        entity_predictions = labeler.predict(text)
        entities = entity_predictions[0]['entities']
        
        if entities:
            print("🎯 Detected entities:")
            for entity in entities:
                print(f"   • {entity['word']} ({entity['entity_group']}) - Confidence: {entity['score']:.3f}")
        else:
            print("   No entities detected.")
        
        print("-" * 40)
    
    print("\n✅ Demo completed successfully!")
    print("\n💡 Try the web interface: streamlit run web_app/app.py")
    print("💡 Or use CLI: python cli.py interactive")


if __name__ == "__main__":
    main()
