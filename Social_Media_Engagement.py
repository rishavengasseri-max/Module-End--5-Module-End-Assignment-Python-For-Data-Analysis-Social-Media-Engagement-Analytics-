# Run this in a terminal to install pandas:
# python -m pip install pandas:
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Libraries imported successfully!")

# Read the dataset
df = pd.read_csv('social_media_engagement_5000.csv')


# 1.DATA IMPORT & SETUP

print(df.dtypes)
df['posted_at'] = pd.to_datetime(df['posted_at'], format='%d-%m-%Y')

print(df['posted_at'].dtype)

numbers = np.array([10, 20, 30, 40, 50])

print("Array:", numbers)
print("Sum:", np.sum(numbers))
print("Mean:", np.mean(numbers))
print("Maximum:", np.max(numbers))
print("Minimum:", np.min(numbers))

# 2.Data Cleaning

print(df.isnull().sum())
df['age'] = df['age'].fillna(df['age'].median())

df['likes'] = df['likes'].fillna(df['likes'].median())

df['comments'] = df['comments'].fillna(df['comments'].median())

df['shares'] = df['shares'].fillna(df['shares'].median())

df['gender'] = df['gender'].fillna(df['gender'].mode()[0])

df['sentiment'] = df['sentiment'].fillna(df['sentiment'].mode()[0])

print(df.isnull().sum())

print("Duplicates:", df.duplicated().sum())

df = df.drop_duplicates()

print("After removing duplicates:", df.duplicated().sum())

df['age'] = df['age'].astype(int)

df['likes'] = df['likes'].astype(int)

df['comments'] = df['comments'].astype(int)

df['shares'] = df['shares'].astype(int)

print(df.dtypes)

df['gender'] = df['gender'].str.strip().str.title()

print(df['gender'].unique())

print("Negative likes:", (df['likes'] < 0).sum())

print("Negative comments:", (df['comments'] < 0).sum())

print("Negative shares:", (df['shares'] < 0).sum())

df['hashtag_count'] = df['hashtags'].apply(
    lambda x: len(x.split())
)

print(df[['hashtags', 'hashtag_count']].head())

df['sentiment'] = df['sentiment'].str.strip().str.lower()

print(df['sentiment'].unique())

#3.DATA EXPLORATION USING PANDAS

print("First 5 rows:")
print(df.head())

print("Last 5 rows:")
print(df.tail())

print("Dataset shape:")
print(df.shape)

print("Columns:")
print(df.columns)

df.info()

print(df.dtypes)

print(df.describe())

print(df['gender'].value_counts())

print("Post Types:")
print(df['post_type'].unique())

print("Sentiments:")
print(df['sentiment'].unique())

print(df['country'].nunique())

correlation = df.select_dtypes(include='number').corr()

print(correlation)

print(df.groupby('post_type')['likes'].mean())
print(df.groupby('country')['impression_count'].mean())

#4.DATA WRANGLING

df['engagement_score'] = (
    df['likes'] + df['comments'] + df['shares']
)

print(df[['likes', 'comments', 'shares', 'engagement_score']].head())

df['log_likes'] = np.log1p(df['likes'])

print(df[['likes', 'log_likes']].head())

print(df.groupby('post_type')['engagement_score'].mean())
print(df.groupby('country')['engagement_score'].mean())
print(df.groupby('sentiment')['engagement_score'].mean())

#5.STATISTICAL ANALYSIS

columns = [
    'likes',
    'comments',
    'shares',
    'watch_time_sec',
    'engagement_rate',
    'follower_count'
]

for col in columns:

    print("\nColumn:", col)

    print("Mean:", df[col].mean())

    print("Median:", df[col].median())

    print("Mode:", df[col].mode()[0])

for col in columns:
    print("\nColumn:", col)
    print("Mean:", df[col].mean())
    print("Median:", df[col].median())
    print("Mode:", df[col].mode()[0])
    print("Standard Deviation:", df[col].std())
    print("Variance:", df[col].var())
    print("25%:", df[col].quantile(0.25))
    print("50%:", df[col].quantile(0.50))
    print("75%:", df[col].quantile(0.75))

print("Skewness:")
print(df[columns].skew())

print("\nKurtosis:")
print(df[columns].kurt())

#6.DATA VISUALIZATION

plt.scatter(df['impression_count'], df['likes'])

plt.xlabel('Impressions')
plt.ylabel('Likes')

plt.title('Likes vs Impressions')

plt.show()
plt.savefig("Figure_1.png")
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 5))

sns.barplot(data=df, x="post_type", y="likes")

plt.title("Likes by Post Type")
plt.xlabel("Post Type")
plt.ylabel("Likes")

plt.show()

daily = df.groupby('posted_at')['likes'].mean()

plt.plot(daily.index, daily.values)

plt.xlabel('Date')
plt.ylabel('Average Likes')

plt.title('Daily Engagement Trend')

plt.xticks(rotation=45)

plt.show()

category = df['post_category'].value_counts()

plt.bar(category.index, category.values)

plt.xlabel('Category')
plt.ylabel('Number of Posts')

plt.title('Posts by Category')

plt.xticks(rotation=45)

plt.show()

category = df['post_category'].value_counts()

plt.bar(category.index, category.values)

plt.xlabel('Category')
plt.ylabel('Number of Posts')

plt.title('Posts by Category')

plt.xticks(rotation=45)

plt.show()

gender = df['gender'].value_counts()

plt.pie(
    gender.values,
    labels=gender.index,
    autopct='%1.1f%%'
)

plt.title('Gender Distribution')

plt.show()

plt.hist(df['age'], bins=10)

plt.xlabel('Age')
plt.ylabel('Frequency')

plt.title('Age Distribution')

plt.show()

plt.boxplot(df['engagement_rate'])

plt.ylabel('Engagement Rate')

plt.title('Engagement Rate Distribution')

plt.show()

sns.countplot(data=df, x='post_type')

plt.title('Post Type Distribution')

plt.show()

sns.barplot(data=df, x='post_category', y='likes', errorbar=None)

plt.title('Average Likes by Category')

plt.xticks(rotation=45)

plt.show()

#7.FINAL INSIGHTS

print(df.groupby('post_type')['engagement_score'].mean().sort_values(ascending=False))
print(df.groupby('country')['engagement_rate'].mean().sort_values(ascending=False))
print(df.groupby('device_type')['watch_time_sec'].mean())
print(df.groupby('sentiment')['engagement_rate'].mean())