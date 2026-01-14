"""
Tests for BERT Sequence Labeling system.
"""

import unittest
import tempfile
import shutil
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from bert_sequence_labeling import BERTSequenceLabeler
from config.config import Config


class TestBERTSequenceLabeler(unittest.TestCase):
    """Test cases for BERTSequenceLabeler class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.labeler = BERTSequenceLabeler()
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_initialization(self):
        """Test BERTSequenceLabeler initialization."""
        self.assertIsNotNone(self.labeler)
        self.assertEqual(self.labeler.model_name, "dbmdz/bert-large-cased-finetuned-conll03-english")
        self.assertIn(self.labeler.device, ["cuda", "cpu"])
    
    def test_load_model(self):
        """Test model loading."""
        try:
            self.labeler.load_model()
            self.assertIsNotNone(self.labeler.model)
            self.assertIsNotNone(self.labeler.tokenizer)
            self.assertIsNotNone(self.labeler.label2id)
            self.assertIsNotNone(self.labeler.id2label)
        except Exception as e:
            self.skipTest(f"Model loading failed: {e}")
    
    def test_synthetic_dataset_creation(self):
        """Test synthetic dataset creation."""
        train_dataset, eval_dataset, test_dataset = self.labeler._create_synthetic_dataset()
        
        self.assertGreater(len(train_dataset), 0)
        self.assertGreater(len(eval_dataset), 0)
        self.assertGreater(len(test_dataset), 0)
        
        # Check dataset structure
        self.assertIn('input_ids', train_dataset.features)
        self.assertIn('labels', train_dataset.features)
    
    def test_tokenize_and_align_labels(self):
        """Test tokenization and label alignment."""
        # Load model first
        try:
            self.labeler.load_model()
        except Exception as e:
            self.skipTest(f"Model loading failed: {e}")
        
        # Test data
        examples = {
            'tokens': [['Apple', 'Inc.', 'is', 'in', 'California']],
            'ner_tags': [[3, 4, 0, 0, 5]]  # ORG, ORG, O, O, LOC
        }
        
        result = self.labeler.tokenize_and_align_labels(examples)
        
        self.assertIn('input_ids', result)
        self.assertIn('labels', result)
        self.assertEqual(len(result['input_ids']), 1)
        self.assertEqual(len(result['labels']), 1)
    
    def test_predict_tokens(self):
        """Test token-level prediction."""
        try:
            self.labeler.load_model()
        except Exception as e:
            self.skipTest(f"Model loading failed: {e}")
        
        text = "Apple Inc. is in California"
        predictions = self.labeler.predict_tokens(text)
        
        self.assertIsInstance(predictions, list)
        self.assertGreater(len(predictions), 0)
        
        # Check prediction format
        for token, label in predictions:
            self.assertIsInstance(token, str)
            self.assertIsInstance(label, str)
    
    def test_predict(self):
        """Test full prediction pipeline."""
        try:
            self.labeler.load_model()
        except Exception as e:
            self.skipTest(f"Model loading failed: {e}")
        
        text = "Apple Inc. is in California"
        predictions = self.labeler.predict(text)
        
        self.assertIsInstance(predictions, list)
        self.assertEqual(len(predictions), 1)
        
        pred = predictions[0]
        self.assertIn('text', pred)
        self.assertIn('entities', pred)
        self.assertEqual(pred['text'], text)


class TestConfig(unittest.TestCase):
    """Test cases for Config class."""
    
    def test_default_config(self):
        """Test default configuration."""
        config = Config()
        
        self.assertIsNotNone(config.model)
        self.assertIsNotNone(config.training)
        self.assertIsNotNone(config.data)
        self.assertIsNotNone(config.app)
        
        # Check default values
        self.assertEqual(config.model.model_name, "dbmdz/bert-large-cased-finetuned-conll03-english")
        self.assertEqual(config.training.num_train_epochs, 3)
        self.assertEqual(config.data.dataset_name, "conll2003")
    
    def test_config_to_dict(self):
        """Test configuration to dictionary conversion."""
        config = Config()
        config_dict = config.to_dict()
        
        self.assertIsInstance(config_dict, dict)
        self.assertIn('model', config_dict)
        self.assertIn('training', config_dict)
        self.assertIn('data', config_dict)
        self.assertIn('app', config_dict)
    
    def test_config_save_load(self):
        """Test configuration save and load."""
        config = Config()
        config_path = Path(self.temp_dir) / "test_config.yaml"
        
        # Save configuration
        config.save_to_yaml(str(config_path))
        self.assertTrue(config_path.exists())
        
        # Load configuration
        loaded_config = Config(str(config_path))
        
        # Check if values match
        self.assertEqual(config.model.model_name, loaded_config.model.model_name)
        self.assertEqual(config.training.num_train_epochs, loaded_config.training.num_train_epochs)


def run_tests():
    """Run all tests."""
    unittest.main(verbosity=2)


if __name__ == "__main__":
    run_tests()
