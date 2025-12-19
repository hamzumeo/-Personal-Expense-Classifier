import joblib

# Load trained model
model = joblib.load("expense_model.pkl")

while True:
    text = input("Enter expense title (or type exit to quit): ")
    if text.lower() == "exit":
        break
    category = model.predict([text])[0]
    print("Predicted Category:", category)
