# ==========================================
# VIDEO GAME SALES ANALYSIS (FULL CODE)
# ==========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

print('Libraries imported successfully.')

# ==========================================
# LOAD DATA
# ==========================================
df = pd.read_csv("C:/Users/Rishab/Downloads/vgsales.csv")
print('Dataset loaded successfully!')
print('Shape:', df.shape)

print('Column names:', df.columns.tolist())

# ==========================================
# DATA EXPLORATION
# ==========================================
df.head()
df.tail()
df.sample(15)
df.info()
df.describe()
df.nunique()

# ==========================================
# DATA CLEANING
# ==========================================
print("Duplicate rows:", df.duplicated().sum())

print("Missing values:\n", df.isnull().sum())

df.dropna(subset=['Year', 'Publisher'], inplace=True)
df['Year'] = df['Year'].astype(int)

# ==========================================
# 📊 GRAPH 1: YEARLY SALES TREND
# ==========================================
yearly_sales = df.groupby('Year')['Global_Sales'].sum()

plt.figure(figsize=(12,6))
yearly_sales.plot(marker='o', color='coral')
plt.title('Global Video Game Sales Trend')
plt.xlabel('Year')
plt.ylabel('Sales')
plt.grid()
plt.show()

# ==========================================
# 📊 GRAPH 2: TOP 10 GAMES
# ==========================================
top_10_games = df.nlargest(10, 'Global_Sales')

plt.figure(figsize=(10,6))
sns.barplot(x='Global_Sales', y='Name', data=top_10_games)
plt.title('Top 10 Games')
plt.show()

# ==========================================
# 📊 GRAPH 3: PLATFORM PIE CHART
# ==========================================
platform_sales = df.groupby('Platform').Global_Sales.sum().sort_values(ascending=False)

plt.figure(figsize=(8,6))
plt.pie(platform_sales.head(), labels=platform_sales.head().index, autopct='%1.1f%%')
plt.title('Top Platforms')
plt.show()

# ==========================================
# 📊 GRAPH 4: GENRE SALES
# ==========================================
genre_sales = df.groupby('Genre')['Global_Sales'].sum().sort_values(ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x=genre_sales.index, y=genre_sales.values)
plt.xticks(rotation=45)
plt.title('Genre Popularity')
plt.show()

# ==========================================
# 📊 GRAPH 5: GENRE COUNT
# ==========================================
plt.figure(figsize=(10,6))
sns.countplot(data=df, x='Genre', order=df['Genre'].value_counts().index)
plt.xticks(rotation=45)
plt.title('Game Count by Genre')
plt.show()

# ==========================================
# 📊 GRAPH 6: TOP PUBLISHERS
# ==========================================
top_publishers = df['Publisher'].value_counts().head(6)

plt.figure(figsize=(10,5))
sns.barplot(x=top_publishers.values, y=top_publishers.index)
plt.title('Top Publishers')
plt.show()

# ==========================================
# 📊 GRAPH 7: HEATMAP (GENRE VS TIME)
# ==========================================
df['time_periods'] = pd.cut(df.Year, bins=4)
df_time_sales = df.groupby(['time_periods','Genre']).Global_Sales.sum().unstack()

plt.figure(figsize=(12,8))
sns.heatmap(df_time_sales, cmap='coolwarm', annot=True)
plt.title('Genre vs Time Heatmap')
plt.show()

# ==========================================
# 📊 GRAPH 8: CORRELATION HEATMAP
# ==========================================
corr = df[['NA_Sales','EU_Sales','JP_Sales','Other_Sales','Global_Sales']].corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True)
plt.title('Correlation Heatmap')
plt.show()

# ==========================================
# 📊 GRAPH 9: BOXPLOT
# ==========================================
plt.figure(figsize=(10,6))
sns.boxplot(x='Platform', y='Global_Sales', data=df)
plt.xticks(rotation=90)
plt.title('Platform Sales Distribution')
plt.show()

# ==========================================
# 🤖 MACHINE LEARNING - CLASSIFICATION
# ==========================================
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

df['Hit'] = (df['Global_Sales'] > 1).astype(int)

X = df[['NA_Sales','EU_Sales','JP_Sales','Other_Sales']]
y = df['Hit']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = KNeighborsClassifier()
model.fit(X_train,y_train)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test,pred))
print(classification_report(y_test,pred))

# ==========================================
# 🤖 REGRESSION MODELS
# ==========================================
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

X = df[['NA_Sales','EU_Sales','JP_Sales','Other_Sales']]
y = df['Global_Sales']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train,y_train)
pred_lr = lr.predict(X_test)

# KNN Regression
knn = KNeighborsRegressor()
knn.fit(X_train,y_train)
pred_knn = knn.predict(X_test)

print("LR RMSE:", mean_squared_error(y_test,pred_lr,squared=False))
print("LR R2:", r2_score(y_test,pred_lr))

print("KNN RMSE:", mean_squared_error(y_test,pred_knn,squared=False))
print("KNN R2:", r2_score(y_test,pred_knn))

# ==========================================
# 📊 MODEL COMPARISON GRAPH
# ==========================================
models = ['Linear Regression','KNN']
rmse = [
    mean_squared_error(y_test,pred_lr,squared=False),
    mean_squared_error(y_test,pred_knn,squared=False)
]

plt.figure(figsize=(6,4))
sns.barplot(x=models,y=rmse)
plt.title("Model RMSE Comparison")
plt.show()