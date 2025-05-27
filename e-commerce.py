import pandas as pd
import numpy as np
import chardet
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,mean_squared_error,davies_bouldin_score

'''确定编码方式
with open("data.csv","rb") as f:
    result = chardet.detect(f.read())
    encoding = result['encoding']
    print(f"detected enconding:{encoding}")
'''

''' 将文件改为utf_8编码
with open("data.csv",'r',encoding="ISO-8859-1") as file:
    content = file.read()

with open("new_data.csv",'w',encoding="utf_8") as file:
    file.write(content)
'''

# 读取文件 查看基本信息
df = pd.read_csv("new_data.csv")
# print(df.head())
# print(df.info())
# print(df.describe())
# print(df.describe(include=object).T)

# 处理缺失值
# print(df.isnull().sum())
# null_percentage = (df.isnull().sum()/df.shape[0])*100
# null_percentage = null_percentage.reset_index()
# null_percentage.columns = ['Column Name','Percentage']
# plt.figure(figsize = (6,5))
# sns.barplot(data=null_percentage,x='Column Name',y='Percentage')
# plt.xlabel('Columns Name',fontsize =12)
# plt.ylabel('Percentage of Null Values',fontsize = 12)
# plt.title('Percentage of Null Values in Each Columns')
# plt.xticks(rotation = 90,fontsize = 10)
# plt.show()

df.dropna(subset = ['CustomerID'],inplace = True)
# print(f'Null Values in the Dataset:{(df.isnull().sum()/df.shape[0])*100}')

# 处理重复值
# print(f"Duplicates Values in the Dataset:{df.duplicated().sum()}")
# print(f"Percentage of Duplicates:{np.round((df.duplicated().sum()/df.shape[0])*100,2)}")

df[df.duplicated(keep = False)].sort_values(by = 'InvoiceNo')
df.drop_duplicates(inplace = True)
# print(f"Duplicated Values in the Dataset:{df.duplicated().sum()}")

# 处理取消订单
# canceled_orders= df[df['InvoiceNo'].str.startswith('C')]
# print(f"Total Canceled Orders:{canceled_orders.shape[0]}")
# print(f"Percentage of Calceled Orders:{np.round((canceled_orders.shape[0]/df.shape[0])*100,2)}")
df = df[~df['InvoiceNo'].str.startswith('C')]
# print(f"Shape of Dataset After Cleaning calceled orders:{df.shape[0]}")
df[df['InvoiceNo'].str.contains('[a-zA-Z]',regex=True)]

# 异常编码处理
# anomaly_stock_codes = df[df['StockCode'].str.contains('^[a-zA-Z]',regex = True)]['StockCode']
# print(f"Number of Anomaly Stock Codes:{anomaly_stock_codes.nunique()}")
# for stock_code in anomaly_stock_codes.unique():
    # desc = df[df['StockCode'] == stock_code]
    # print(f"{stock_code} ---> {desc['Description'].iloc[0]}")
# print(f"Total Number of Order with Anomaly Stock Codes:{anomaly_stock_codes.shape[0]}")

df = df[~df['StockCode'].str.contains('^[a-zA-Z]',regex=True)]

# description = df["Description"].value_counts()[:10].reset_index()
# description.columns = ['Description','Count']
# plt.figure(figsize=(8,4))
# sns.barplot(data=description,x='Count',y='Description')
# plt.xlabel('Count',fontsize = 12)
# plt.ylabel('Description',fontsize=12)
# plt.title('Value Counts of Top 10 Description')
# plt.tight_layout()
# plt.show()

# 检查小写字母
anomaly_desc = df[df['Description'].str.contains('[a-z]',regex=True)]['Description']
for desc in anomaly_desc.unique():
    print(desc)

df =df[~((df['Description'] == 'Next Day Carriage') | (df['Description'] == 'High Resolution Image'))]

# 检查退单
# print(df[['Quantity','UnitPrice']].describe())
df = df[df['UnitPrice']>0]

# Recency
df['Date'] = pd.to_datetime(df['InvoiceDate'])
reference_date = max(df['Date']) + pd.DateOffset(days=1)
recency = (reference_date - df.groupby('CustomerID')['Date'].max()).dt.days
recency.name = 'Recency'
# print(recency.head(2))

#Frequency
frequency = df.groupby('CustomerID')['Date'].count()
frequency.name = 'Frequency'
# print(frequency.head(2))

# Monetary
df['TotalPrice'] = df['UnitPrice']*df['Quantity']
monetary = df.groupby('CustomerID')['TotalPrice'].sum()
monetary.name = 'Monetary'

# RFM
recency_df = recency.reset_index()
recency_df.columns = ['CustomerID','Recency']

frequency_df = frequency.reset_index()
frequency_df.columns = ['CustomerID','Frequency']

monetary_df = monetary.reset_index()
monetary_df.columns = ['CustomerID','Monetary']

rfm = recency_df.merge(frequency_df,on='CustomerID').merge(monetary_df,on='CustomerID')
rfm = rfm.set_index('CustomerID')
# print(rfm.describe())

# 异常值处理
def plot_boxplot(data):
    fig,axes = plt.subplots(nrows=1,ncols=3,figsize = (10,4))
    for idx,feature in enumerate(data.columns):
        sns.boxplot(data = data,x = feature, ax = axes[idx],paletter = 'Blues')
        axes[idx].set_xlabel(f'{feature}',fontsize = 10)
        axes[idx].set_ylabel(f'Box Plot of {feature}')
    plt.tight_layout()
    plt.show()
def plot_distribution(data):
    fig,axes = plt.subplots(nrows=1,ncols = 3,figsize=(10,4))
    for idx,feature in enumerate(data.columns):
        sns.histplot(data = data, x=feature, ax = axes[idx],palette='Blues',kde = True000)
        axes[idx].set_xlabel(f'{feature}',fontsize =10)
    plt.tight_layout()
    plt.show()
rfm['Recency'] = np.log1p(rfm['Recency'])
rfm['Frequency'] = np.log1p(rfm['Frequency'])
rfm['Monetary'] = np.log1p(rfm['Monetary'])
# sns.heatmap(rfm.corr(),annot=True)
# plt.show()

def IQR_outlier(data,col):
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)
    IQR = Q3-Q1
    low_bound = Q1 - 1.5*IQR
    upper_bound = Q3 + 1.5*IQR
    outliers = data[(data[col]<low_bound)|(data[col]>upper_bound)]
    return low_bound,upper_bound

lower_bound,upper_bound = IQR_outlier(rfm,'Frequency')
rfm = rfm[(rfm['Frequency']>lower_bound)& rfm['Frequency']<upper_bound]

lower_bound,upper_bound = IQR_outlier(rfm,'Monetary')
rfm = rfm[(rfm['Monetary']>lower_bound)& rfm['Monetary']<upper_bound]

# RFM评分
rfm['recency_score'] = pd.qcut(rfm['Recency'],5,labels = [5,4,3,2,1])
rfm['frequency_score'] = pd.qcut(rfm['Frequency'].rank(method= 'first'),5,labels=[1,2,3,4,5])
rfm['monetary_score'] = pd.qcut(rfm['Monetary'],5,labels = [5,4,3,2,1])
rfm['rfm_score'] = (rfm['recency_score'].astype(str) + rfm['frequency_score'].astype(str))

seg_map = {
    r'[1-2][1-2]':'hibernating',
    r'[1-2][3-4]':'at_risk',
    r'[1-2]5': 'cant_loose',
    r'3[1-2]': 'about_to_sleep',
    r'33': 'need_attention',
    r'[3-4][4-5]': 'loyal_customers',
    r'41':'promising',
    r'51':'new_customers',
    r'[4-5][2-3]':'potential_loyalists',
    r'5[4-5]':'champtions'
}
rfm['segment'] = rfm['rfm_score'].replace(seg_map,regex = True)
rfm.reset_index(inplace = True)

segments_count = rfm.groupby('segment').agg({'CustomerID':'count'})
segments_count.reset_index(inplace=True)
segments_count.columns = ['segment','count']
# print(segments_count.head(15))

segments_counts = rfm['segment'].value_counts()
# plt.figure(figsize=(8,8))
# plt.pie(segments_counts,labels=segments_count.index,autopct='%1.1f%%',startangle=140,colors=plt.cm.Paired.colors)
# plt.show()

# 聚类分析
std_scaler = StandardScaler()
df_scaled = std_scaler.fit_transform(rfm.iloc[:,2:5])
df_scaled = pd.DataFrame(df_scaled,columns = ['Recency','Frequency','Monetary'])
df_scaled['CustomerID'] = rfm['CustomerID']

inertia = []
score = []
for i in range(2,15):
    kmeans = KMeans(n_clusters=i)
    kmeans.fit(df_scaled)
    inertia.append(kmeans.inertia_)
    score.append(silhouette_score(df_scaled,kmeans.labels_))

plt.figure(figsize=(6,4))
plt.plot(range(2,15),inertia,marker = 'o')
plt.xlabel('Number of Cluster')
plt.ylabel('Inertia')
plt.title('Elbow')
plt.show()

plt.figure(figsize=(6,4))
plt.plot(range(2,15),score,marker = 'o')
plt.xlabel('Number of Cluster')
plt.ylabel('Score')
plt.title('silhouette_score')
plt.show()

kmeans = KMeans(n_clusters=4,random_state=1)
kmeans.fit(df_scaled)
score = silhouette_score(df_scaled,kmeans.labels_)
print(score)

rfm1 = pd.DataFrame()
rfm1 = rfm.loc[:,['Recency','Frequency','Monetary']]
rfm1['Cluster'] = kmeans.labels_

cluster_label = {0: 'At Risk',
                 1: 'Champions',
                 2: 'Loyal Customers',
                 3: 'New Customers'}

rfm1['Cluster Labels'] = rfm1['Cluster'].map(cluster_label)

segments_counts = rfm1['Cluster Labels'].value_counts()
plt.figure(figsize=(8,8))
plt.pie(segments_counts,labels = segments_counts.index,autopct='%1.1f%%',startangle=140,colors = plt.cm.Paired.colors)
plt.show()