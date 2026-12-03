
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.title('Customer Segmentation Dashboard')
df = pd.read_csv('customer_data.csv')
features = ['Age','AnnualIncome','RecencyDays','PurchaseFrequency','AverageOrderValue']
k = st.sidebar.slider('Number of segments', 2, 8, 4)
X = StandardScaler().fit_transform(df[features])
df['Segment'] = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)

st.metric('Total Customers', len(df))
st.metric('Customer Segments', k)
st.plotly_chart(px.histogram(df, x='Segment', color='Segment'))
st.plotly_chart(px.scatter(df, x='AnnualIncome', y='AverageOrderValue', color='Segment'))
st.subheader('Customer Segment Profile')
st.dataframe(df.groupby('Segment')[features].mean().round(2))
st.download_button('Download Results', df.to_csv(index=False), 'segmented_customers.csv')
