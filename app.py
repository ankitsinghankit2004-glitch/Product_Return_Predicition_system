
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv('product_return_data.csv')

X = df[['Product_Price', 'Delivery_Days', 'Customer_Rating', 'Purchase_Count']]
y = df['Return_Status']

model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

st.title("🛍️ Product Return Prediction System")

st.write("Enter product and customer details below:")

product_price = st.number_input("Product Price", min_value=0)

delivery_days = st.number_input("Delivery Days", min_value=1)

customer_rating = st.slider("Customer Rating", 1, 5)

purchase_count = st.number_input("Purchase Count", min_value=1)

if st.button("Predict Return Status"):

    input_data = pd.DataFrame({
        'Product_Price': [product_price],
        'Delivery_Days': [delivery_days],
        'Customer_Rating': [customer_rating],
        'Purchase_Count': [purchase_count]
    })

    prediction = model.predict(input_data)

    if prediction[0] == 0:
        st.success("✅ Product Will Not Be Returned")
    else:
        st.warning("🔄 Product Will Be Returned")
