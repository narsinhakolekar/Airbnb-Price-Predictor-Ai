import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


# ==========================
# PATHS
# ==========================

DATA_PATH = "Artifacts/raw_data.csv"

SAVE_PATH = "static/images"

os.makedirs(SAVE_PATH, exist_ok=True)


# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv(DATA_PATH)

print("Dataset Loaded")
print(df.shape)


# ==========================
# BASIC CLEANING
# ==========================

# convert price if available
if "log_price" in df.columns:
    df["price"] = df["log_price"].apply(
        lambda x: round(2.71828 ** x, 2)
    )


# ==========================
# 1. PRICE DISTRIBUTION
# ==========================

plt.figure(figsize=(8,5))

sns.histplot(
    df["log_price"],
    bins=50,
    kde=True
)

plt.title(
    "Airbnb Price Distribution"
)

plt.xlabel(
    "Log Price"
)

plt.savefig(
    f"{SAVE_PATH}/price_distribution.png",
    bbox_inches="tight"
)

plt.close()



# ==========================
# 2. PRICE BOX PLOT
# ==========================

plt.figure(figsize=(8,5))

sns.boxplot(
    x=df["log_price"]
)

plt.title(
    "Price Outlier Analysis"
)

plt.savefig(
    f"{SAVE_PATH}/price_boxplot.png",
    bbox_inches="tight"
)

plt.close()



# ==========================
# 3. CITY DISTRIBUTION
# ==========================

plt.figure(figsize=(8,5))


sns.countplot(
    data=df,
    x="city",
    order=df["city"].value_counts().index
)


plt.xticks(rotation=45)

plt.title(
    "Listings By City"
)


plt.savefig(
    f"{SAVE_PATH}/city_distribution.png",
    bbox_inches="tight"
)


plt.close()



# ==========================
# 4. CITY VS PRICE
# ==========================


city_price = (
    df.groupby("city")["log_price"]
    .mean()
    .sort_values()
)


plt.figure(figsize=(8,5))


city_price.plot(
    kind="bar"
)


plt.title(
    "Average Price By City"
)

plt.ylabel(
    "Average Log Price"
)


plt.xticks(rotation=45)


plt.savefig(
    f"{SAVE_PATH}/city_price.png",
    bbox_inches="tight"
)


plt.close()



# ==========================
# 5. ROOM TYPE ANALYSIS
# ==========================


plt.figure(figsize=(8,5))


sns.countplot(
    data=df,
    x="room_type"
)


plt.title(
    "Room Type Distribution"
)


plt.savefig(
    f"{SAVE_PATH}/room_type.png",
    bbox_inches="tight"
)


plt.close()



# ==========================
# 6. ROOM TYPE VS PRICE
# ==========================


room_price = (
    df.groupby("room_type")["log_price"]
    .mean()
)


plt.figure(figsize=(8,5))


room_price.plot(
    kind="bar"
)


plt.title(
    "Room Type vs Price"
)


plt.ylabel(
    "Average Log Price"
)


plt.savefig(
    f"{SAVE_PATH}/room_price.png",
    bbox_inches="tight"
)


plt.close()



# ==========================
# 7. PROPERTY TYPE
# ==========================


plt.figure(figsize=(10,5))


df["property_type"].value_counts()[:10].plot(
    kind="bar"
)


plt.title(
    "Top Property Types"
)


plt.xticks(rotation=45)


plt.savefig(
    f"{SAVE_PATH}/property_type.png",
    bbox_inches="tight"
)


plt.close()



# ==========================
# 8. BEDROOM IMPACT
# ==========================


bed_price = (
    df.groupby("bedrooms")["log_price"]
    .mean()
)


plt.figure(figsize=(8,5))


bed_price.plot(
    marker="o"
)


plt.title(
    "Bedrooms vs Price"
)


plt.xlabel(
    "Bedrooms"
)


plt.ylabel(
    "Average Price"
)


plt.savefig(
    f"{SAVE_PATH}/bedroom_price.png",
    bbox_inches="tight"
)


plt.close()



# ==========================
# 9. AMENITIES IMPACT
# ==========================


amenity_price = (
    df.groupby("amenities")["log_price"]
    .mean()
)


plt.figure(figsize=(8,5))


amenity_price.head(30).plot(
    marker="o"
)


plt.title(
    "Amenities Impact on Price"
)


plt.savefig(
    f"{SAVE_PATH}/amenities_price.png",
    bbox_inches="tight"
)


plt.close()



# ==========================
# 10. HOST VERIFICATION
# ==========================


plt.figure(figsize=(8,5))


sns.boxplot(
    data=df,
    x="host_identity_verified",
    y="log_price"
)


plt.title(
    "Verified Host vs Price"
)


plt.savefig(
    f"{SAVE_PATH}/verified_host.png",
    bbox_inches="tight"
)


plt.close()



# ==========================
# 11. REVIEW SCORE
# ==========================


plt.figure(figsize=(8,5))


sns.scatterplot(
    data=df,
    x="review_scores_rating",
    y="log_price",
    alpha=0.3
)


plt.title(
    "Rating vs Price"
)


plt.savefig(
    f"{SAVE_PATH}/rating_price.png",
    bbox_inches="tight"
)


plt.close()



# ==========================
# 12. CORRELATION HEATMAP
# ==========================


numeric = df.select_dtypes(
    include=["int64","float64"]
)


plt.figure(
    figsize=(12,8)
)


sns.heatmap(
    numeric.corr(),
    cmap="coolwarm",
    center=0
)


plt.title(
    "Feature Correlation"
)


plt.savefig(
    f"{SAVE_PATH}/correlation.png",
    bbox_inches="tight"
)


plt.close()



print("\nEDA Generation Completed Successfully")