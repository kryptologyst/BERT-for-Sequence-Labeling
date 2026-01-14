# BERT for Sequence Labeling

A production-ready implementation of BERT for sequence labeling tasks, particularly Named Entity Recognition (NER). This project provides a comprehensive framework with web interface, CLI, and programmatic API.

## Features

- **Modern Architecture**: Built with latest Hugging Face Transformers and PyTorch
- **Multiple Interfaces**: Web UI (Streamlit), CLI, and Python API
- **Flexible Configuration**: YAML-based configuration system
- **Comprehensive Testing**: Unit tests and validation
- **Production Ready**: Logging, error handling, and type hints
- **Visualization**: Interactive entity visualization and statistics
- **Synthetic Data**: Built-in synthetic dataset for testing

## Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

## 🛠️ Installation

1. **Clone the repository:**
```bash
git clone https://github.com/kryptologyst/BERT-for-Sequence-Labeling.git
cd BERT-for-Sequence-Labeling
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Verify installation:**
```bash
python -m pytest tests/ -v
```

## Quick Start

### Web Interface (Recommended)

Launch the Streamlit web application:

```bash
streamlit run web_app/app.py
```

Open your browser to `http://localhost:8501` and start analyzing text!

### Command Line Interface

**Interactive mode:**
```bash
python cli.py interactive
```

**Predict on text:**
```bash
python cli.py predict --text "Apple Inc. is located in Cupertino, California"
```

**Train a model:**
```bash
python cli.py train --config config/default_config.yaml
```

### Python API

```python
from src.bert_sequence_labeling import BERTSequenceLabeler

# Initialize labeler
labeler = BERTSequenceLabeler()
labeler.load_model()

# Make predictions
predictions = labeler.predict("Apple Inc. is in California")
print(predictions)
```

## 📁 Project Structure

```
0528_BERT_for_Sequence_Labeling/
├── src/                          # Source code
│   └── bert_sequence_labeling.py # Main BERT implementation
├── config/                       # Configuration files
│   ├── config.py                # Configuration management
│   └── default_config.yaml      # Default settings
├── web_app/                     # Streamlit web interface
│   └── app.py                   # Web application
├── tests/                       # Test files
│   └── test_bert_labeling.py    # Unit tests
├── data/                        # Data directory
├── models/                      # Trained models
├── cli.py                       # Command-line interface
├── requirements.txt             # Dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Configuration

The system uses YAML configuration files. See `config/default_config.yaml` for all available options:

```yaml
model:
  model_name: "dbmdz/bert-large-cased-finetuned-conll03-english"
  device: null  # null for auto-detection
  max_length: 512

training:
  output_dir: "./models/bert_ner"
  num_train_epochs: 3
  learning_rate: 2e-5
  batch_size: 8
  weight_decay: 0.01

data:
  dataset_name: "conll2003"
  max_samples: null  # null for full dataset
  test_size: 0.2
  random_seed: 42
```

## 🔧 Usage Examples

### Training a Model

```python
from src.bert_sequence_labeling import BERTSequenceLabeler
from config.config import Config

# Load configuration
config = Config("config/default_config.yaml")

# Initialize labeler
labeler = BERTSequenceLabeler(
    model_name=config.model.model_name,
    device=config.model.device
)

# Load model and prepare data
labeler.load_model()
train_dataset, eval_dataset, test_dataset = labeler.prepare_dataset()

# Train
trainer = labeler.train(
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    **config.training.__dict__
)

# Evaluate
results = labeler.evaluate(test_dataset)
print(f"Results: {results}")
```

### Making Predictions

```python
# Token-level predictions
tokens_labels = labeler.predict_tokens("Apple Inc. is in California")
for token, label in tokens_labels:
    print(f"{token}: {label}")

# Entity-level predictions
predictions = labeler.predict("Apple Inc. is in California")
for entity in predictions[0]['entities']:
    print(f"{entity['word']} ({entity['entity_group']}) - {entity['score']:.3f}")
```

### Custom Dataset

```python
# Create custom dataset
custom_data = {
    'tokens': [['John', 'works', 'at', 'Google']],
    'ner_tags': [[1, 0, 0, 3]]  # PER, O, O, ORG
}

from datasets import Dataset
dataset = Dataset.from_dict(custom_data)
tokenized_dataset = dataset.map(labeler.tokenize_and_align_labels, batched=True)
```

## Testing

Run the test suite:

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html

# Run specific test
python -m pytest tests/test_bert_labeling.py::TestBERTSequenceLabeler::test_predict -v
```

## Available Models

The system supports various pre-trained BERT models:

- `dbmdz/bert-large-cased-finetuned-conll03-english` (default)
- `dbmdz/bert-base-cased-finetuned-conll03-english`
- Custom models from Hugging Face Hub

## Entity Types

The default model recognizes these entity types:

- **PER**: Person
- **ORG**: Organization  
- **LOC**: Location
- **MISC**: Miscellaneous

## Advanced Features

### Custom Training

```python
# Fine-tune on custom data
trainer = labeler.train(
    train_dataset=custom_train_data,
    eval_dataset=custom_eval_data,
    num_train_epochs=5,
    learning_rate=1e-5,
    batch_size=16
)
```

### Model Evaluation

```python
# Comprehensive evaluation
results = labeler.evaluate(test_dataset)
print(f"Precision: {results['precision']:.3f}")
print(f"Recall: {results['recall']:.3f}")
print(f"F1 Score: {results['f1']:.3f}")
```

### Batch Processing

```python
# Process multiple texts
texts = [
    "Apple Inc. is in California",
    "John Smith works at Google",
    "The conference is in New York"
]

predictions = labeler.predict(texts)
for i, pred in enumerate(predictions):
    print(f"Text {i+1}: {len(pred['entities'])} entities found")
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size in configuration
2. **Model Loading Errors**: Check internet connection and model availability
3. **Import Errors**: Ensure all dependencies are installed

### Debug Mode

Enable debug logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Hugging Face for the Transformers library
- The BERT paper authors
- CoNLL-2003 dataset creators
- Streamlit team for the web framework

## References

- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [CoNLL-2003 NER Dataset](https://www.clips.uantwerpen.be/conll2003/ner/)
# BERT-for-Sequence-Labeling
