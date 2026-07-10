import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

from src.Airbnb.logger import logging
from src.Airbnb.exception import customexception


class DataIngestionConfig:
    raw_data_path = os.path.join("Artifacts", "raw_data.csv")
    train_data_path = os.path.join("Artifacts", "train_data.csv")
    test_data_path = os.path.join("Artifacts", "test_data.csv")


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Data ingestion started")
        try:
            data_path = os.path.join("Notebook_Experiments", "Data", "Airbnb_Data.csv")
            data = pd.read_csv(data_path)
            logging.info("Read the dataset successfully")

            os.makedirs("Artifacts", exist_ok=True)

            data.to_csv(self.ingestion_config.raw_data_path, index=False)
            logging.info("Raw data saved")

            train_data, test_data = train_test_split(
                data,
                test_size=0.2,
                random_state=42
            )

            train_data.to_csv(self.ingestion_config.train_data_path, index=False)
            test_data.to_csv(self.ingestion_config.test_data_path, index=False)

            logging.info("Train and test data saved")
            logging.info("Data ingestion completed")

            # IMPORTANT: return train first, test second
            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            logging.info("Exception occurred while ingesting the data")
            raise customexception(e, sys)