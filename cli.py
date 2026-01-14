"""
Command-line interface for BERT Sequence Labeling.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from bert_sequence_labeling import BERTSequenceLabeler
from config.config import Config


def train_command(args):
    """Train a BERT model for sequence labeling."""
    print("🚀 Starting BERT Sequence Labeling Training")
    
    # Load configuration
    config = Config(args.config) if args.config else Config()
    
    # Initialize labeler
    labeler = BERTSequenceLabeler(
        model_name=config.model.model_name,
        device=config.model.device
    )
    
    # Load model
    print("📥 Loading model...")
    labeler.load_model()
    
    # Prepare dataset
    print("📊 Preparing dataset...")
    train_dataset, eval_dataset, test_dataset = labeler.prepare_dataset(
        dataset_name=config.data.dataset_name,
        max_samples=config.data.max_samples
    )
    
    # Train model
    print("🏋️ Training model...")
    trainer = labeler.train(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_dir=config.training.output_dir,
        num_train_epochs=config.training.num_train_epochs,
        learning_rate=config.training.learning_rate,
        batch_size=config.training.batch_size,
        weight_decay=config.training.weight_decay
    )
    
    # Evaluate model
    print("📈 Evaluating model...")
    results = labeler.evaluate(test_dataset)
    
    # Save results
    results_path = Path(config.training.output_dir) / "evaluation_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✅ Training completed! Results saved to {results_path}")
    print(f"📊 Final Results: {results}")


def predict_command(args):
    """Make predictions on input text."""
    print("🔮 Making predictions with BERT Sequence Labeling")
    
    # Load configuration
    config = Config(args.config) if args.config else Config()
    
    # Initialize labeler
    labeler = BERTSequenceLabeler(
        model_name=config.model.model_name,
        device=config.model.device
    )
    
    # Load model
    print("📥 Loading model...")
    labeler.load_model()
    
    # Get input text
    if args.text:
        input_text = args.text
    elif args.file:
        with open(args.file, 'r') as f:
            input_text = f.read()
    else:
        input_text = input("Enter text to analyze: ")
    
    # Make predictions
    print("🔍 Analyzing text...")
    predictions = labeler.predict(input_text)
    
    # Display results
    print("\n📋 Results:")
    print("=" * 50)
    
    for pred in predictions:
        print(f"Text: {pred['text']}")
        print(f"Entities found: {len(pred['entities'])}")
        
        if pred['entities']:
            print("\nEntities:")
            for entity in pred['entities']:
                print(f"  • {entity['word']} ({entity['entity_group']}) - Confidence: {entity['score']:.3f}")
        else:
            print("No entities found.")
        
        print("-" * 30)
    
    # Save results if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(predictions, f, indent=2)
        print(f"💾 Results saved to {args.output}")


def interactive_command(args):
    """Interactive prediction mode."""
    print("🎯 Interactive BERT Sequence Labeling")
    print("Type 'quit' to exit\n")
    
    # Load configuration
    config = Config(args.config) if args.config else Config()
    
    # Initialize labeler
    labeler = BERTSequenceLabeler(
        model_name=config.model.model_name,
        device=config.model.device
    )
    
    # Load model
    print("📥 Loading model...")
    labeler.load_model()
    
    while True:
        try:
            text = input("Enter text to analyze: ").strip()
            
            if text.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not text:
                continue
            
            # Make predictions
            predictions = labeler.predict(text)
            
            # Display results
            print("\n📋 Results:")
            for pred in predictions:
                if pred['entities']:
                    for entity in pred['entities']:
                        print(f"  • {entity['word']} ({entity['entity_group']}) - {entity['score']:.3f}")
                else:
                    print("  No entities found.")
            
            print()
        
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="BERT Sequence Labeling CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train a model
  python cli.py train --config config/default_config.yaml
  
  # Predict on text
  python cli.py predict --text "Apple Inc. is in California"
  
  # Predict from file
  python cli.py predict --file input.txt --output results.json
  
  # Interactive mode
  python cli.py interactive
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a BERT model')
    train_parser.add_argument('--config', '-c', help='Configuration file path')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Make predictions')
    predict_parser.add_argument('--text', '-t', help='Input text')
    predict_parser.add_argument('--file', '-f', help='Input file')
    predict_parser.add_argument('--output', '-o', help='Output file')
    predict_parser.add_argument('--config', '-c', help='Configuration file path')
    
    # Interactive command
    interactive_parser = subparsers.add_parser('interactive', help='Interactive mode')
    interactive_parser.add_argument('--config', '-c', help='Configuration file path')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        if args.command == 'train':
            train_command(args)
        elif args.command == 'predict':
            predict_command(args)
        elif args.command == 'interactive':
            interactive_command(args)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
