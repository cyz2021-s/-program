import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r"C:\Users\Asus\Desktop\pandas_data\ecommerce_user_behavior_dataset.csv",encoding="GBK")

df.dropna(axis=0,how='any',inplace=True)

numeric_cols = ['Age', 'Income', 'Last_Login_Days_Ago', 'Purchase_Frequency',
               'Average_Order_Value', 'Total_Spending', 'Time_Spent_on_Site_Minutes',
               'Pages_Viewed']
df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')

print(df[numeric_cols].describe())

categorical_cols = ['Gender', 'Location', 'Interests', 'Product_Category_Preference', 'Newsletter_Subscription']
print("\n分类变量统计：")
for col in categorical_cols:
    print(f"\n{col}分布：")
    print(df[col].value_counts(normalize=True))

print("\n用户年龄分布：")
plt.figure(figsize=(10, 6))
sns.histplot(df['Age'], bins=10, kde=True, color='skyblue')
plt.title('User Age Distribution')
plt.xlabel('Age')
plt.ylabel('Number of Users')
plt.show()

print("\n用户性别分布：")
plt.figure(figsize=(6, 6))
df['Gender'].value_counts().plot(kind='pie', autopct='%1.1f%%', colors=['lightcoral', 'lightblue'])
plt.title('User Gender Distribution')
plt.ylabel('')
plt.show()

print("\n地理位置分布：")
plt.figure(figsize=(8, 5))
df['Location'].value_counts().plot(kind='bar', color='lightgreen')
plt.title('User Location Distribution')
plt.xlabel('Location')
plt.ylabel('Number of Users')
plt.xticks(rotation=0)
plt.show()

print("\n收入分布：")
plt.figure(figsize=(10, 6))
sns.histplot(df['Income'], bins=12, kde=True, color='gold')
plt.title('User Income Distribution')
plt.xlabel('Income')
plt.ylabel('Number of Users')
plt.show()

print("\n产品类别偏好：")
plt.figure(figsize=(12, 6))
df['Product_Category_Preference'].value_counts().head(10).plot(kind='barh', color='pink')
plt.title('Product Category Preference')
plt.xlabel('Number of Users')
plt.ylabel('Product Category')
plt.show()

print("\n收入与总消费金额关系：")
plt.figure(figsize=(10, 6))
sns.scatterplot(x='Income', y='Total_Spending', hue='Gender', data=df, alpha=0.6)
plt.title('Relationship between income and total consumption amount')
plt.xlabel('Income')
plt.ylabel('Total Consumption Amount')
plt.show()

print("\n各年龄段平均订单价值：")
df['Age_Group'] = pd.cut(df['Age'], bins=[18, 25, 35, 45, 55, 65],
                        labels=['18-24', '25-34', '35-44', '45-54', '55-64'])

plt.figure(figsize=(10, 6))
sns.boxplot(x='Age_Group', y='Average_Order_Value', data=df, palette='pastel')
plt.title('Average Order Value By Age Group')
plt.xlabel('Age Group')
plt.ylabel('Average Order Value')
plt.show()

print("\n不同地区用户兴趣热力图：")
cross_tab = pd.crosstab(df['Location'], df['Interests'], normalize='index')
plt.figure(figsize=(12, 6))
sns.heatmap(cross_tab, cmap='YlOrRd', annot=True, fmt='.2f')
plt.title('Heat map of user interest distribution in different regions')
plt.xlabel('Interest')
plt.ylabel('Location')
plt.show()



