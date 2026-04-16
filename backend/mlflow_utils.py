# backend/mlflow_utils.py
import mlflow
import mlflow.tensorflow
import mlflow.sklearn
from datetime import datetime
import os

class MLflowManager:
    def __init__(self, experiment_name="StockPredict_Pro"):
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)
    
    def start_run(self, run_name=None, tags=None):
        """Start a new MLflow run"""
        if run_name is None:
            run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        mlflow.start_run(run_name=run_name, tags=tags)
        return mlflow.active_run()
    
    def log_model_params(self, params):
        """Log model parameters"""
        try:
            mlflow.log_params(params)
        except Exception as e:
            print(f"⚠️ Error logging params: {e}")
    
    def log_model_metrics(self, metrics):
        """Log model metrics - ensure all values are numeric"""
        try:
            # Filter out None values and ensure all metrics are numeric
            valid_metrics = {}
            for key, value in metrics.items():
                if value is not None:
                    try:
                        # Convert to float to ensure it's numeric
                        valid_metrics[key] = float(value)
                    except (ValueError, TypeError):
                        print(f"⚠️ Skipping non-numeric metric: {key}={value}")
                        continue
            
            if valid_metrics:
                mlflow.log_metrics(valid_metrics)
        except Exception as e:
            print(f"⚠️ Error logging metrics: {e}")
    
    def log_tensorflow_model(self, model, model_name):
        """Log TensorFlow model"""
        try:
            mlflow.tensorflow.log_model(model, model_name)
        except Exception as e:
            print(f"⚠️ Error logging TensorFlow model: {e}")
    
    def log_sklearn_model(self, model, model_name):
        """Log Scikit-learn model"""
        try:
            mlflow.sklearn.log_model(model, model_name)
        except Exception as e:
            print(f"⚠️ Error logging Scikit-learn model: {e}")
    
    def log_artifacts(self, artifact_path, artifact_dir=None):
        """Log artifacts"""
        try:
            mlflow.log_artifacts(artifact_path, artifact_dir)
        except Exception as e:
            print(f"⚠️ Error logging artifacts: {e}")
    
    def end_run(self):
        """End current run"""
        try:
            mlflow.end_run()
        except Exception as e:
            print(f"⚠️ Error ending run: {e}")

def register_best_model(model_name, metric="test_mae", lower_is_better=True):
    """Register best model based on metric"""
    from mlflow.tracking import MlflowClient
    
    client = MlflowClient()
    experiment = mlflow.get_experiment_by_name("StockPredict_Pro")
    
    if not experiment:
        print("No experiment found")
        return
    
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric} {'ASC' if lower_is_better else 'DESC'}"]
    )
    
    if runs:
        best_run = runs[0]
        best_run_id = best_run.info.run_id
        
        # Register model
        model_uri = f"runs:/{best_run_id}/model"
        mlflow.register_model(model_uri, model_name)
        
        print(f"✅ Registered best model: {model_name}")
        return best_run_id
    
    return None