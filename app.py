# from flask import Flask, render_template
from flask import Flask, render_template, request

from src.Airbnb.pipelines.Prediction_Pipeline import (
    CustomData,
    PredictPipeline
)


app = Flask(__name__)


@app.route("/")
def index():
    return render_template("home.html")


# @app.route("/predict", methods=["GET"])
# def predict():

#     return render_template("predict.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "POST":

        try:

            data = CustomData(

    property_type=request.form.get("property_type"),

    room_type=request.form.get("room_type"),

    amenities=request.form.get("amenities"),

    accommodates=request.form.get("accommodates"),

    bathrooms=request.form.get("bathrooms"),

    bed_type=request.form.get("bed_type"),

    cancellation_policy=request.form.get("cancellation_policy"),

    cleaning_fee=request.form.get("cleaning_fee"),

    city=request.form.get("city"),

    host_has_profile_pic=request.form.get("host_has_profile_pic"),

    host_identity_verified=request.form.get("host_identity_verified"),

    host_response_rate=request.form.get("host_response_rate"),

    instant_bookable=request.form.get("instant_bookable"),

    latitude=request.form.get("latitude"),

    longitude=request.form.get("longitude"),

    number_of_reviews=request.form.get("number_of_reviews"),

    review_scores_rating=request.form.get("review_scores_rating"),

    bedrooms=request.form.get("bedrooms"),

    beds=request.form.get("beds")
)

            input_df = data.get_data_as_dataframe()

            print("\n========== INPUT DATA ==========")
            print(input_df)
            print("===============================\n")


            pipeline = PredictPipeline()

            prediction = pipeline.predict(input_df)


            result = round(float(prediction[0]), 2)


            return render_template(
                "predict.html",
                result=result
            )


        except Exception as e:

            print("ERROR:", e)

            return render_template(
                "error.html",
                error_message=str(e)
            )


    return render_template("predict.html")





@app.route("/details")
def details():
    return render_template("details.html")


@app.route("/eda")
def eda():
    return render_template("eda.html")

if __name__ == "__main__":
    app.run(debug=True, port=8080)