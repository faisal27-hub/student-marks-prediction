import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# dataset load
data = pd.read_csv("student_marks_dataset.csv")

X = data[['study_hours','attendance','previous_marks','assignments']]
y = data['marks']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("MAE Error:", mean_absolute_error(y_test, pred))

# apna input
new = [[7, 88, 78, 9]]
print("Predicted Marks:", model.predict(new))