from sklearn.preprocessing import OneHotEncoder

# Example list of tuples (X, y)
data = [("feature_a", "cat"), ("feature_b", "dog"), ("feature_c", "cat")]

# Extract just the y values into a flat list
y_raw = [item[1] for item in data]

# 1. Reshape list to a 2D array (required by Scikit-learn)
y_reshaped = [[label] for label in y_raw]

# 2. Initialize and apply the encoder
encoder = OneHotEncoder(sparse_output=False)
y_encoded = encoder.fit_transform(y_reshaped)

print(y_encoded)