import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules

# ----------------------------
# PAGE CONFIG
# ----------------------------

st.set_page_config(
    page_title="Market Basket Analysis",
    layout="wide"
)

# ----------------------------
# SIDEBAR
# ----------------------------

st.sidebar.title("Market Basket Analysis")

st.sidebar.info(
    "AI-Powered System for discovering "
    "product relationships using Apriori Algorithm."
)

# ----------------------------
# TITLE
# ----------------------------

st.title("AI-Powered Market Basket Analysis System")

st.write(
    "This system analyzes retail transaction data "
    "using machine learning techniques."
)

# ----------------------------
# LOAD DATA
# ----------------------------

data = pd.read_excel("dataset/Online Retail.xlsx")

# ----------------------------
# DATA CLEANING
# ----------------------------

data = data.dropna()
data = data.drop_duplicates()
data = data[~data['InvoiceNo'].astype(str).str.startswith('C')]
data = data[data['Quantity'] > 0]

# ----------------------------
# DATASET INFO
# ----------------------------

st.subheader("Dataset Information")

col1, col2 = st.columns(2)

with col1:
    st.metric("Rows", data.shape[0])

with col2:
    st.metric("Columns", data.shape[1])

# ----------------------------
# FILTER UK
# ----------------------------

data_uk = data[data['Country'] == 'United Kingdom']

# ----------------------------
# CREATE BASKET
# ----------------------------

basket = (
    data_uk.groupby(['InvoiceNo', 'Description'])['Quantity']
    .sum()
    .unstack()
    .fillna(0)
)

basket = basket.map(lambda x: 1 if x > 0 else 0)

# ----------------------------
# APRIORI
# ----------------------------

frequent_items = apriori(
    basket,
    min_support=0.02,
    use_colnames=True
)

rules = association_rules(
    frequent_items,
    metric="confidence",
    min_threshold=0.3
)

rules = rules[
    ['antecedents', 'consequents',
     'support', 'confidence', 'lift']
]

# Convert frozenset
rules['antecedents'] = rules['antecedents'].apply(
    lambda x: ', '.join(list(x))
)

rules['consequents'] = rules['consequents'].apply(
    lambda x: ', '.join(list(x))
)

# ----------------------------
# SEARCH PRODUCT
# ----------------------------

st.subheader("Search Product Rules")

search = st.text_input("Enter Product Name")

if search:
    filtered_rules = rules[
        rules['antecedents'].str.contains(search, case=False)
    ]

    st.dataframe(filtered_rules)

# ----------------------------
# ASSOCIATION RULES
# ----------------------------

st.subheader("Association Rules")

st.dataframe(rules.head(20))

# ----------------------------
# TOP RULES
# ----------------------------

st.subheader("Top Rules by Lift")

top_rules = rules.sort_values(
    by='lift',
    ascending=False
).head(10)

st.dataframe(top_rules)

# ----------------------------
# BAR CHART
# ----------------------------

st.subheader("Top 10 Most Purchased Products")

top_products = (
    data['Description']
    .value_counts()
    .head(10)
)

fig, ax = plt.subplots(figsize=(10,5))

top_products.plot(kind='bar', ax=ax)

plt.xlabel("Products")
plt.ylabel("Count")
plt.xticks(rotation=45)

st.pyplot(fig)

# ----------------------------
# DOWNLOAD CSV
# ----------------------------

csv = rules.to_csv(index=False)

st.download_button(
    label="Download Association Rules CSV",
    data=csv,
    file_name='association_rules.csv',
    mime='text/csv'
)

# ----------------------------
# SUCCESS MESSAGE
# ----------------------------

st.success("Market Basket Analysis Completed Successfully")