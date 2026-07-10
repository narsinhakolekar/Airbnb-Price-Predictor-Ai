import os
import sys
import numpy as np
from dataclasses import dataclass

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from catboost import CatBoostRegressor

from src.Airbnb.logger import logging
from src.Airbnb.utils.utils import save_object, evaluate_model
from src.Airbnb.exception import customexception


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("Artifacts", "Model.pkl")


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initate_model_training(self, train_array, test_array):
        try:
            logging.info("Splitting train and test arrays")

            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            models = {
                "LinearRegression": LinearRegression(),
                "Lasso": Lasso(),
                "Ridge": Ridge(),
                "ElasticNet": ElasticNet(),
                "RandomForestRegressor": RandomForestRegressor(random_state=42),
                "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
                "CatBoostRegressor": CatBoostRegressor(verbose=0)
            }

            model_report = evaluate_model(X_train, y_train, X_test, y_test, models)
            print(model_report)
            print("\n" + "=" * 90 + "\n")

            best_model_score = max(model_report.values())
            best_model_name = list(model_report.keys())[list(model_report.values()).index(best_model_score)]
            best_model = models[best_model_name]

            print(f"Best Model Found: {best_model_name} | R2 Score: {best_model_score}")
            print("\n" + "=" * 90 + "\n")

            logging.info(f"Best Model Found: {best_model_name} | R2 Score: {best_model_score}")

            # IMPORTANT: fit best model before saving
            best_model.fit(X_train, y_train)

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            logging.info("Model pickle file saved")

        except Exception as e:
            logging.info("Exception occurred at model training")
            raise customexception(e, sys)