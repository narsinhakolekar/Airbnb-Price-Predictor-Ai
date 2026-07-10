import os
import sys
import pandas as pd

from src.Airbnb.logger import logging
from src.Airbnb.utils.utils import load_object
from src.Airbnb.exception import customexception



class PredictPipeline:


    def __init__(self):
        pass



    def predict(self,features):

        try:

            preprocessor_path=os.path.join(
                "Artifacts",
                "Preprocessor.pkl"
            )


            model_path=os.path.join(
                "Artifacts",
                "Model.pkl"
            )


            preprocessor=load_object(
                preprocessor_path
            )


            model=load_object(
                model_path
            )


            logging.info(
                "Model and preprocessor loaded"
            )


            data_scaled=preprocessor.transform(
                features
            )


            prediction=model.predict(
                data_scaled
            )


            return prediction


        except Exception as e:

            raise customexception(e,sys)




class CustomData:


    def __init__(
        self,
        property_type,
        room_type,
        amenities,
        accommodates,
        bathrooms,
        bed_type,
        cancellation_policy,
        cleaning_fee,
        city,
        host_has_profile_pic,
        host_identity_verified,
        host_response_rate,
        instant_bookable,
        latitude,
        longitude,
        number_of_reviews,
        review_scores_rating,
        bedrooms,
        beds
    ):


        self.property_type=property_type
        self.room_type=room_type

        self.amenities=amenities
        self.accommodates=accommodates
        self.bathrooms=bathrooms

        self.bed_type=bed_type
        self.cancellation_policy=cancellation_policy

        self.cleaning_fee=cleaning_fee

        self.city=city

        self.host_has_profile_pic=host_has_profile_pic
        self.host_identity_verified=host_identity_verified

        self.host_response_rate=host_response_rate

        self.instant_bookable=instant_bookable

        self.latitude=latitude
        self.longitude=longitude

        self.number_of_reviews=number_of_reviews

        self.review_scores_rating=review_scores_rating

        self.bedrooms=bedrooms
        self.beds=beds




    def get_data_as_dataframe(self):

        try:


            custom_data={

            "property_type":[self.property_type],

            "room_type":[self.room_type],

            "amenities":[self.amenities],

            "accommodates":[self.accommodates],

            "bathrooms":[self.bathrooms],


            "bed_type":[self.bed_type],


            "cancellation_policy":[
                self.cancellation_policy
            ],


            "cleaning_fee":[
                str(self.cleaning_fee)
            ],


            "city":[self.city],


            "host_has_profile_pic":[
                self.host_has_profile_pic
            ],


            "host_identity_verified":[
                self.host_identity_verified
            ],


            "host_response_rate":[
                self.host_response_rate
            ],


            "instant_bookable":[
                self.instant_bookable
            ],


            "latitude":[self.latitude],

            "longitude":[self.longitude],


            "number_of_reviews":[
                self.number_of_reviews
            ],


            "review_scores_rating":[
                self.review_scores_rating
            ],


            "bedrooms":[self.bedrooms],

            "beds":[self.beds]

            }



            df=pd.DataFrame(custom_data)


            return df



        except Exception as e:

            raise customexception(e,sys)