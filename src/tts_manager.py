import sqlite3
import datetime
import os
from src.models.base_model import TTSModel

class TTSManager:
    """
    Orchestrates the whole process: Preprocessing, Fine-tuning,
    Synthesis, and Evaluation.
    """
    def __init__(self, db_path: str = 'logs/experiments.db'):
        self.db_path = db_path
        self._init_db()
        self.model = None

    def _init_db(self):
        """
        Initializes the SQLite database with Experiment and Sample tables.
        """
        if not os.path.exists(os.path.dirname(self.db_path)):
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        # Create TTSExperiments table
        c.execute('''CREATE TABLE IF NOT EXISTS TTSExperiments
                    (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                     model_name TEXT, 
                     hyperparameters TEXT, 
                     train_loss REAL, 
                     val_loss REAL, 
                     objective_metrics TEXT, 
                     timestamp DATETIME)''')
        
        # Create GeneratedSamples table
        c.execute('''CREATE TABLE IF NOT EXISTS GeneratedSamples
                    (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                     experiment_id INTEGER, 
                     text_input TEXT, 
                     audio_url TEXT, 
                     timestamp DATETIME,
                     FOREIGN KEY(experiment_id) REFERENCES TTSExperiments(id))''')
        
        conn.commit()
        conn.close()

    def set_model(self, model: TTSModel):
        """
        Strategy Pattern: Inject a specific model architecture.
        """
        self.model = model

    def train_model(self, dataset, config):
        if self.model is None:
            raise ValueError("Model not set. Use set_model() first.")
        
        # Train and get results
        # In a real scenario, this would loop and return metrics
        results = self.model.train(dataset, config)
        
        # Log to DB
        self._log_experiment(results)
        return results

    def _log_experiment(self, results):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''INSERT INTO TTSExperiments 
                    (model_name, hyperparameters, train_loss, val_loss, objective_metrics, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?)''',
                    (results.get('model_name'),
                     str(results.get('hyperparameters')),
                     results.get('train_loss'),
                     results.get('val_loss'),
                     str(results.get('objective_metrics')),
                     datetime.datetime.now()))
        conn.commit()
        conn.close()

    def generate_and_log_sample(self, text, experiment_id, output_path):
        """
        Synthesizes audio and logs it.
        """
        if self.model is None:
            raise ValueError("Model not set.")
        
        self.model.synthesize(text, output_path)
        
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''INSERT INTO GeneratedSamples 
                    (experiment_id, text_input, audio_url, timestamp)
                    VALUES (?, ?, ?, ?)''',
                    (experiment_id, text, output_path, datetime.datetime.now()))
        conn.commit()
        conn.close()
