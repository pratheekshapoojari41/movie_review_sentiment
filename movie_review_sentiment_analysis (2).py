#!/usr/bin/env python
# coding: utf-8

# ---
# ## step1- understand the problem
# |Question |answer|
# |---|---|
# |Target(what we predict)| the positive/negative|
# |Task| **classification** -sentiment (two-class) |
# |Features (clues)| the words in the review,sentiment |
# |Mesures | **F1 scores,accuracy** |
# |user| movie watcher,movie review platforms|

# ---
# ## step2-import libraries and load the data

# In[49]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
sns.set_style("whitegrid")


# In[50]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\IMDB Dataset.csv\\IMDB Dataset.csv")
print(df.shape)
df.head()


# ## step3- Explore the data

# In[51]:


df.info()
print("\n missing values:\n",df.isnull().sum())
print("\n duplicate rows\n",df.duplicated().sum())
df.describe()


# In[52]:


df["review_length"]=df["review"].apply(len)


# In[53]:


sns.histplot(df["review_length"],bins=40,kde=True)
plt.title("reviews distribution")
plt.show()


# In[54]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="sentiment",y="review_length")
plt.title("review")
plt.xlabel("sentiment(negative,postive)")
plt.ylabel("reviews")
plt.show()


# In[55]:


print(df["sentiment"].value_counts())
df["sentiment"].value_counts().plot(kind="bar",title="review in sentiment")
plt.show()


# In[56]:


import re
df=df.drop_duplicates(subset="review")
def clean_text(text):
    text=str(text).lower()
    text=re.sub(r"http\S+"," ",text)
    text=re.sub(r"<.*?>"," ",text)
    text=re.sub(r"[^a-zA-Z]"," ",text)
    text=re.sub(r"\s+"," ",text).strip()
    return text
df["clean_text"]=df["review"].apply(clean_text)
df[["review","clean_text","sentiment"]].head()


# In[57]:


from nltk.tokenize import word_tokenize
import nltk

nltk.download('punkt')

df['tokens'] = df['review'].apply(word_tokenize)

df[['review', 'tokens']].head()


# In[58]:


from nltk.corpus import stopwords

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

df['cleaned_tokens'] = df['tokens'].apply(
    lambda words: [word for word in words if word not in stop_words]
)

df['cleaned_tokens'].head()


# In[ ]:




