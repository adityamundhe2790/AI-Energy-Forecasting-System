import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# Load dataset
data = pd.read_csv('data/energy.csv', parse_dates=['Datetime'], index_col='Datetime')

# Resample to hourly
data = data.resample('h').mean()

# Fill missing values
data = data.ffill()

# Feature engineering
data['hour'] = data.index.hour
data['day'] = data.index.dayofweek

# Define features and target
X = data[['hour', 'day']]
y = data['Energy']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=500)
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("MAE:", mae)
print("R2:", r2)

# Save model
joblib.dump(model, 'models/model.pkl')

# Plot results
plt.figure(figsize=(10,5))
plt.plot(y_test.values[:100], label='Actual')
plt.plot(predictions[:100], label='Predicted')
plt.legend()

# Save graph
plt.savefig('images/output.png')
plt.show()