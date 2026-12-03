
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv('customer_data.csv')
features = ['Age','AnnualIncome','RecencyDays','PurchaseFrequency','AverageOrderValue']
X = StandardScaler().fit_transform(df[features])

model = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Segment'] = model.fit_predict(X)

print('Silhouette Score:', silhouette_score(X, df['Segment']))
print(df.groupby('Segment')[features].mean().round(2))

df['Segment'].value_counts().sort_index().plot(kind='bar')
plt.title('Customer Segment Distribution')
plt.xlabel('Segment')
plt.ylabel('Customers')
plt.show()

df.to_csv('segmented_customers.csv', index=False)
