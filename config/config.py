"""
Configuration management for BERT Sequence Labeling project.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Model configuration parameters."""
    model_name: str = "dbmdz/bert-large-cased-finetuned-conll03-english"
    device: Optional[str] = None
    max_length: int = 512


@dataclass
class TrainingConfig:
    """Training configuration parameters."""
    output_dir: str = "./models/bert_ner"
    num_train_epochs: int = 3
    learning_rate: float = 2e-5
    batch_size: int = 8
    weight_decay: float = 0.01
    warmup_steps: int = 500
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500


@dataclass
class DataConfig:
    """Data configuration parameters."""
    dataset_name: str = "conll2003"
    max_samples: Optional[int] = None
    test_size: float = 0.2
    random_seed: int = 42


@dataclass
class AppConfig:
    """Application configuration parameters."""
    host: str = "0.0.0.0"
    port: int = 8501
    debug: bool = False
    title: str = "BERT Sequence Labeling"


class Config:
    """Main configuration class."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to YAML configuration file
        """
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.data = DataConfig()
        self.app = AppConfig()
        
        if config_path and Path(config_path).exists():
            self.load_from_yaml(config_path)
    
    def load_from_yaml(self, config_path: str) -> None:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Update configurations
        if 'model' in config_dict:
            for key, value in config_dict['model'].items():
                if hasattr(self.model, key):
                    setattr(self.model, key, value)
        
        if 'training' in config_dict:
            for key, value in config_dict['training'].items():
                if hasattr(self.training, key):
                    setattr(self.training, key, value)
        
        if 'data' in config_dict:
            for key, value in config_dict['data'].items():
                if hasattr(self.data, key):
                    setattr(self.data, key, value)
        
        if 'app' in config_dict:
            for key, value in config_dict['app'].items():
                if hasattr(self.app, key):
                    setattr(self.app, key, value)
    
    def save_to_yaml(self, config_path: str) -> None:
        """Save configuration to YAML file."""
        config_dict = {
            'model': {
                'model_name': self.model.model_name,
                'device': self.model.device,
                'max_length': self.model.max_length
            },
            'training': {
                'output_dir': self.training.output_dir,
                'num_train_epochs': self.training.num_train_epochs,
                'learning_rate': self.training.learning_rate,
                'batch_size': self.training.batch_size,
                'weight_decay': self.training.weight_decay,
                'warmup_steps': self.training.warmup_steps,
                'logging_steps': self.training.logging_steps,
                'save_steps': self.training.save_steps,
                'eval_steps': self.training.eval_steps
            },
            'data': {
                'dataset_name': self.data.dataset_name,
                'max_samples': self.data.max_samples,
                'test_size': self.data.test_size,
                'random_seed': self.data.random_seed
            },
            'app': {
                'host': self.app.host,
                'port': self.app.port,
                'debug': self.app.debug,
                'title': self.app.title
            }
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'data': self.data.__dict__,
            'app': self.app.__dict__
        }
