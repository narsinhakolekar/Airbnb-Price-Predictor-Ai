from src.Airbnb.components.Data_ingestion import DataIngestion
from src.Airbnb.components.Data_transformation import DataTransformation
from src.Airbnb.components.Model_trainer import ModelTrainer


if __name__ == "__main__":
    # Data Ingestion
    ingestion = DataIngestion()
    train_data_path, test_data_path = ingestion.initiate_data_ingestion()

    # Data Transformation
    data_transformation = DataTransformation()
    train_arr, test_arr = data_transformation.initialize_data_transformation(
        train_data_path,
        test_data_path
    )

    # Model Training
    model_trainer = ModelTrainer()
    model_trainer.initate_model_training(train_arr, test_arr)