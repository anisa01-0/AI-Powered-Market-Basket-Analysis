import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

# Load dataset
data = pd.read_excel("dataset/Online Retail.xlsx")

# ----------------------------
# DATA CLEANING
# ----------------------------

# Remove missing values
data = data.dropna()

# Remove duplicates
data = data.drop_duplicates()

# Remove cancelled invoices
data = data[~data['InvoiceNo'].astype(str).str.startswith('C')]

# Remove negative quantities
data = data[data['Quantity'] > 0]

print("Cleaned Shape:", data.shape)

# ----------------------------
# FILTER COUNTRY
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

# Convert quantities to 0 and 1
basket = basket.map(lambda x: 1 if x > 0 else 0)

print("\nBasket Shape:", basket.shape)

# ----------------------------
# APRIORI ALGORITHM
# ----------------------------

frequent_items = apriori(
    basket,
    min_support=0.02,
    use_colnames=True
)

print("\nApriori Frequent Itemsets:")
print(frequent_items.head())

# Association Rules for Apriori
rules = association_rules(
    frequent_items,
    metric="confidence",
    min_threshold=0.3
)

rules = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]

print("\nApriori Association Rules:")
print(rules.head(10))

# ----------------------------
# FP-GROWTH ALGORITHM
# ----------------------------

fp_items = fpgrowth(
    basket,
    min_support=0.02,
    use_colnames=True
)

print("\nFP-Growth Frequent Itemsets:")
print(fp_items.head())

# Association Rules for FP-Growth
fp_rules = association_rules(
    fp_items,
    metric="confidence",
    min_threshold=0.3
)

fp_rules = fp_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]

print("\nFP-Growth Association Rules:")
print(fp_rules.head(10))