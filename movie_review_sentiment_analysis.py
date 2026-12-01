#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
sns.set_style("whitegrid")


# In[ ]:





# In[2]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\IMDB Dataset.csv.zip")


# In[3]:


df


# In[4]:


df.head()


# In[5]:


df.shape


# In[6]:


df.info()


# In[7]:


df.describe()


# In[8]:


df.isnull().sum()


# In[9]:


sns.histplot(df["sentiment"])


# In[10]:


sns.countplot(x=df["sentiment"])


# In[14]:


df["reviw_length"]=df["review"].apply(len)


# In[15]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="sentiment",y="reviw_length")
plt.title("review")
plt.xlabel("sentiment(negative,postive)")
plt.ylabel("reviews")
plt.show()


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




