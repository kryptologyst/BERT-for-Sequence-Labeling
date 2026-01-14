"""
BERT for Sequence Labeling - Modern Implementation

This module provides a comprehensive implementation of BERT-based sequence labeling
for Named Entity Recognition (NER) and other token classification tasks.
"""

import logging
import warnings
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import torch
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    Trainer,
    TrainingArguments,
    DataCollatorForTokenClassification,
    pipeline
)
from datasets import Dataset, load_dataset
from sklearn.metrics import classification_report, confusion_matrix
import evaluate

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BERTSequenceLabeler:
    """
    A modern BERT-based sequence labeling system for token classification tasks.
    
    This class provides functionality for fine-tuning BERT models on sequence labeling
    tasks like Named Entity Recognition (NER), Part-of-Speech tagging, etc.
    """
    
    def __init__(
        self,
        model_name: str = "dbmdz/bert-large-cased-finetuned-conll03-english",
        device: Optional[str] = None
    ):
        """
        Initialize the BERT sequence labeler.
        
        Args:
            model_name: Hugging Face model identifier
            device: Device to run the model on ('cuda', 'cpu', or None for auto)
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self.label2id = None
        self.id2label = None
        self.data_collator = None
        
        logger.info(f"Initializing BERT Sequence Labeler with model: {model_name}")
        logger.info(f"Using device: {self.device}")
    
    def load_model(self) -> None:
        """Load the pre-trained model and tokenizer."""
        try:
            logger.info("Loading model and tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForTokenClassification.from_pretrained(
                self.model_name,
                device_map=self.device
            )
            
            # Extract label mappings
            self.label2id = self.model.config.label2id
            self.id2label = self.model.config.id2label
            
            # Initialize data collator
            self.data_collator = DataCollatorForTokenClassification(
                tokenizer=self.tokenizer,
                padding=True
            )
            
            logger.info(f"Model loaded successfully. Labels: {list(self.id2label.values())}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def tokenize_and_align_labels(
        self, 
        examples: Dict[str, List]
    ) -> Dict[str, List]:
        """
        Tokenize inputs and align labels with tokenized tokens.
        
        Args:
            examples: Dictionary containing 'tokens' and 'ner_tags' lists
            
        Returns:
            Tokenized inputs with aligned labels
        """
        tokenized_inputs = self.tokenizer(
            examples['tokens'],
            truncation=True,
            padding=False,
            is_split_into_words=True,
            return_tensors=None
        )
        
        labels = []
        for i, label in enumerate(examples['ner_tags']):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(label[word_idx])
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            
            labels.append(label_ids)
        
        tokenized_inputs["labels"] = labels
        return tokenized_inputs
    
    def prepare_dataset(
        self, 
        dataset_name: str = "conll2003",
        max_samples: Optional[int] = None
    ) -> Tuple[Dataset, Dataset, Dataset]:
        """
        Load and prepare dataset for training.
        
        Args:
            dataset_name: Name of the dataset to load
            max_samples: Maximum number of samples to use (for testing)
            
        Returns:
            Tuple of (train_dataset, eval_dataset, test_dataset)
        """
        try:
            logger.info(f"Loading dataset: {dataset_name}")
            dataset = load_dataset(dataset_name)
            
            # Limit samples if specified (useful for testing)
            if max_samples:
                for split in dataset.keys():
                    dataset[split] = dataset[split].select(range(min(max_samples, len(dataset[split]))))
            
            # Tokenize datasets
            tokenized_datasets = dataset.map(
                self.tokenize_and_align_labels,
                batched=True,
                remove_columns=dataset["train"].column_names
            )
            
            logger.info(f"Dataset prepared. Train: {len(tokenized_datasets['train'])} samples")
            return tokenized_datasets['train'], tokenized_datasets['validation'], tokenized_datasets['test']
            
        except Exception as e:
            logger.error(f"Error preparing dataset: {e}")
            # Create synthetic dataset for testing
            return self._create_synthetic_dataset()
    
    def _create_synthetic_dataset(self) -> Tuple[Dataset, Dataset, Dataset]:
        """Create a small synthetic dataset for testing purposes."""
        logger.info("Creating synthetic dataset for testing...")
        
        # Sample data for NER
        synthetic_data = {
            'tokens': [
                ['Apple', 'Inc.', 'is', 'located', 'in', 'Cupertino', ',', 'California', '.'],
                ['John', 'Smith', 'works', 'at', 'Google', 'in', 'Mountain', 'View', '.'],
                ['The', 'conference', 'will', 'be', 'held', 'in', 'New', 'York', 'City', '.'],
                ['Microsoft', 'Corporation', 'was', 'founded', 'by', 'Bill', 'Gates', '.'],
                ['Sarah', 'Johnson', 'is', 'a', 'professor', 'at', 'Stanford', 'University', '.']
            ],
            'ner_tags': [
                [3, 4, 0, 0, 0, 5, 0, 5, 0],  # ORG, ORG, O, O, O, LOC, O, LOC, O
                [1, 1, 0, 0, 3, 0, 5, 5, 0],  # PER, PER, O, O, ORG, O, LOC, LOC, O
                [0, 0, 0, 0, 0, 0, 5, 5, 5, 0],  # O, O, O, O, O, O, LOC, LOC, LOC, O
                [3, 4, 0, 0, 0, 1, 1, 0],  # ORG, ORG, O, O, O, PER, PER, O
                [1, 1, 0, 0, 0, 0, 3, 4, 0]  # PER, PER, O, O, O, O, ORG, ORG, O
            ]
        }
        
        # Create datasets
        train_data = Dataset.from_dict({
            'tokens': synthetic_data['tokens'][:3],
            'ner_tags': synthetic_data['ner_tags'][:3]
        })
        
        eval_data = Dataset.from_dict({
            'tokens': synthetic_data['tokens'][3:4],
            'ner_tags': synthetic_data['ner_tags'][3:4]
        })
        
        test_data = Dataset.from_dict({
            'tokens': synthetic_data['tokens'][4:],
            'ner_tags': synthetic_data['ner_tags'][4:]
        })
        
        # Tokenize
        train_tokenized = train_data.map(self.tokenize_and_align_labels, batched=True)
        eval_tokenized = eval_data.map(self.tokenize_and_align_labels, batched=True)
        test_tokenized = test_data.map(self.tokenize_and_align_labels, batched=True)
        
        return train_tokenized, eval_tokenized, test_tokenized
    
    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Dataset,
        output_dir: str = "./models/bert_ner",
        num_train_epochs: int = 3,
        learning_rate: float = 2e-5,
        batch_size: int = 8,
        **kwargs
    ) -> Trainer:
        """
        Train the BERT model for sequence labeling.
        
        Args:
            train_dataset: Training dataset
            eval_dataset: Evaluation dataset
            output_dir: Directory to save the trained model
            num_train_epochs: Number of training epochs
            learning_rate: Learning rate
            batch_size: Batch size
            **kwargs: Additional training arguments
            
        Returns:
            Trained Trainer object
        """
        if self.model is None:
            self.load_model()
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            learning_rate=learning_rate,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=num_train_epochs,
            weight_decay=0.01,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            logging_steps=10,
            **kwargs
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=self.data_collator,
            tokenizer=self.tokenizer,
        )
        
        logger.info("Starting training...")
        trainer.train()
        
        # Save the model
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)
        
        logger.info(f"Training completed. Model saved to {output_dir}")
        return trainer
    
    def evaluate(self, test_dataset: Dataset) -> Dict[str, float]:
        """
        Evaluate the model on test dataset.
        
        Args:
            test_dataset: Test dataset
            
        Returns:
            Evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Load evaluation metric
        metric = evaluate.load("seqeval")
        
        def compute_metrics(eval_pred):
            predictions, labels = eval_pred
            predictions = np.argmax(predictions, axis=2)
            
            # Remove ignored index (special tokens)
            true_predictions = [
                [self.id2label[p] for (p, l) in zip(prediction, label) if l != -100]
                for prediction, label in zip(predictions, labels)
            ]
            true_labels = [
                [self.id2label[l] for (p, l) in zip(prediction, label) if l != -100]
                for prediction, label in zip(predictions, labels)
            ]
            
            results = metric.compute(predictions=true_predictions, references=true_labels)
            return {
                "precision": results["overall_precision"],
                "recall": results["overall_recall"],
                "f1": results["overall_f1"],
                "accuracy": results["overall_accuracy"],
            }
        
        # Create trainer for evaluation
        trainer = Trainer(
            model=self.model,
            data_collator=self.data_collator,
            tokenizer=self.tokenizer,
        )
        
        logger.info("Evaluating model...")
        results = trainer.evaluate(test_dataset)
        
        logger.info(f"Evaluation Results: {results}")
        return results
    
    def predict(self, text: Union[str, List[str]]) -> List[Dict[str, Union[str, float]]]:
        """
        Predict labels for input text.
        
        Args:
            text: Input text (string or list of strings)
            
        Returns:
            List of predictions with tokens and labels
        """
        if self.model is None:
            self.load_model()
        
        # Create NER pipeline
        ner_pipeline = pipeline(
            "ner",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="simple",
            device=0 if self.device == "cuda" else -1
        )
        
        if isinstance(text, str):
            text = [text]
        
        results = []
        for t in text:
            predictions = ner_pipeline(t)
            results.append({
                'text': t,
                'entities': predictions
            })
        
        return results
    
    def predict_tokens(self, text: str) -> List[Tuple[str, str]]:
        """
        Predict labels for each token in the input text.
        
        Args:
            text: Input text
            
        Returns:
            List of (token, label) tuples
        """
        if self.model is None:
            self.load_model()
        
        # Tokenize input
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True)
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = outputs.logits.argmax(dim=-1)
        
        # Convert to tokens and labels
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        predicted_labels = [self.id2label[p.item()] for p in predictions[0]]
        
        # Filter out special tokens
        result = []
        for token, label in zip(tokens, predicted_labels):
            if token not in ['[CLS]', '[SEP]', '[PAD]']:
                result.append((token, label))
        
        return result


def main():
    """Main function to demonstrate the BERT sequence labeling system."""
    # Initialize the labeler
    labeler = BERTSequenceLabeler()
    
    # Load model
    labeler.load_model()
    
    # Prepare dataset (using synthetic data for demo)
    train_dataset, eval_dataset, test_dataset = labeler.prepare_dataset(max_samples=10)
    
    # Train the model
    trainer = labeler.train(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        num_train_epochs=1,  # Reduced for demo
        batch_size=2
    )
    
    # Evaluate
    results = labeler.evaluate(test_dataset)
    print(f"Evaluation Results: {results}")
    
    # Make predictions
    sample_text = "Apple Inc. is located in Cupertino, California."
    predictions = labeler.predict_tokens(sample_text)
    
    print(f"\nPredictions for: '{sample_text}'")
    for token, label in predictions:
        print(f"{token}: {label}")


if __name__ == "__main__":
    main()
