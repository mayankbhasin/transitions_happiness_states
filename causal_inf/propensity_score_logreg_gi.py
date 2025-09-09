import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from collections import Counter
from nltk import word_tokenize
import json
import os
import csv

# Step 1: Generate a sample dataset
#np.random.seed(42)
#n = 1000
pathusertransitions='~/mld/modelling_happiness/essentialcodes/transitions/half/feature_values_codes/user_happ_levels_halftransition.csv'
data = pd.read_csv(pathusertransitions)
#data['happ_level_half1']=pd.to_numeric(data['happ_level_half1'])
#data['happ_level_half2']=pd.to_numeric(data['happ_level_half2'])
gi_data = data[(data['happ_level_half1'] == '[0]') & (data['happ_level_half2'] == '[2]')]['name'].tolist()
gg_data = data[(data['happ_level_half1'] == '[0]') & (data['happ_level_half2']== '[0]')]['name'].tolist()
print(data['happ_level_half1'].dtypes)

print (len(gi_data))
print("ggdata", len(gg_data))

target_directory = os.path.join(os.getcwd() +'/../../filterered_tweets_for_46392_users_step_by_step/gpi/final_twts_with_timestamp_filter_more_than_20')
#print(target_directory)
with open("gi_token.json", "r") as file:
    gi_token = json.load(file)
# Create an empty DataFrame with colums for all confounders
X = pd.DataFrame(columns=range(len(gi_token))) 
y = pd.DataFrame(columns=['treatment'])

for file in gi_data:
    #print(file)
    usrdump=""
    try:
      with open(target_directory + '/' + file +'.json', 'r') as f:
        user_twts = json.load(f)
      f.close()
      #print(user_twts)
      dall=user_twts['happy'] + user_twts['frust']
      for d in dall:
          usrdump = usrdump + d['modified_tweet']
    except:
        pass
    stop_words = set(stopwords.words('english'))
    usrtoken = nltk.word_tokenize(usrdump)
    usrf= []

    for w in usrtoken:
      if w not in stop_words:
        usrf.append(w)

    usrcounter=Counter(usrf)
    x=[]
    #x.append(file)
    for item in gi_token.keys():
       xin=0
       if usrcounter.get(item):
           if len(usrf)>0:
             xin= usrcounter.get(item)/len(usrf)
       x.append(xin)
    X.loc[len(X)] = x
    y.loc[len(y)] = [1]
for file in gg_data: #[:len(gi_data)]:
    #print(file)
    usrdump=""
    try:
      with open(target_directory + '/' + file +'.json', 'r') as f:
        user_twts = json.load(f)
      f.close()
      #print(user_twts)
      dall=user_twts['happy'] + user_twts['frust']
      for d in dall:
          usrdump = usrdump + d['modified_tweet']
    except:
        pass
    stop_words = set(stopwords.words('english'))
    usrtoken = nltk.word_tokenize(usrdump)
    usrf= []

    for w in usrtoken:
      if w not in stop_words:
        usrf.append(w)

    usrcounter=Counter(usrf)
    x=[]
    #x.append(file)
    for item in gi_token.keys():
       xin=0
       if usrcounter.get(item):
           xin= usrcounter.get(item)
       if len(usrf) !=0:
        x.append(xin/len(usrf))
       else:
        x.append(0)

    #print(x)
    X.loc[len(X)] = x
    y.loc[len(y)] = [0]

# df['mode_rating'] for ATE -name, happ_level
X["name"]=gi_data + gg_data
X['treatment']=y

mode_rating = pd.read_csv("../user_happ_levels_regressor.csv")
# Merge X with m to copy scores for existing names
X = X.merge(mode_rating[['name', 'happ_level']], on='name', how='left')

# Step 2: Compute Unadjusted ATE (Raw Difference in Means)
unadjusted_ATE = X[X['treatment'] == 1]['happ_level'].mean() - X[X['treatment'] == 0]['happ_level'].mean()


# Step 2: Define predictors and outcome
'''
# Shuffle the rows of DataFrame X randomly
X = X.sample(frac=1).reset_index(drop=True)
# Split X into two parts: 70% and 30%
X_70 = X.sample(frac=0.7, random_state=42)
X_30 = X.drop(X_70.index)
X_70_features = X_70.drop(columns=['treatment'])
X_70_labels = X_70['treatment']
X_30_features = X_30.drop(columns=['treatment'])
X_30_labels = X_30['treatment']'''
X_features=X.drop(columns=['treatment','name','happ_level'])
# Step 3: Fit a logistic regression model
model = LogisticRegression()
model.fit(X_features, y)
#data = pd.DataFrame(columns=['propensity_score'])
X['propensity_score'] = model.predict_proba(X_features)[:, 1]
#X['propensity_score'] = model.predict_proba(X_features)[:, 1]

# Step 4: Evaluate the model
accuracy = accuracy_score(y, model.predict(X_features))
auc = roc_auc_score(y, X['propensity_score'])

print(f"Model Accuracy: {accuracy:.2f}")
print(f"ROC-AUC Score: {auc:.2f}")

# Step 5: Save the propensity scores to a CSV file
X[['propensity_score']].to_csv('propensity_scores_gi.csv', index=False)
print("Propensity scores saved to 'propensity_scores.csv'")


feature_importance = np.abs(model.coef_[0])

# Rank features by importance
important_features = np.argsort(feature_importance)[::-1]  # Indices of features sorted by importance

# Display the most important features
print("Top contributing features:")
print(important_features[:200])
confounders=list(gi_token.keys())
causal_words=[]
for i in range(len(important_features)):
  causal_words.append(confounders[important_features[i]])
print(causal_words[:500])

average_score = X['propensity_score'].mean()
print(average_score)
print(X['propensity_score'])
'''# Step 6: Visualize the propensity scores
plt.figure(figsize=(8, 6))
sns.histplot(data=X_30, x='propensity_score', hue='treatment', element='step', stat='density', common_norm=False, palette='Set2')
plt.title('Distribution of Propensity Scores by Treatment Group')
plt.xlabel('Propensity Score')
plt.ylabel('Density')
plt.show()'''
with open('gi_causal_words_impact.csv', 'w', newline='') as file:
    writer = csv.writer(file)
    for item in causal_words:
        writer.writerow([item])


# Step 6: Compute Adjusted ATE using Inverse Probability Weighting (IPW)
weights_treated = X['treatment'] / X['propensity_score']
weights_control = (1 - X['treatment']) / (1 - X['propensity_score'])

adjusted_ATE = np.mean(weights_treated * X['happ_level'] - weights_control * X['happ_level'])
print(f"Unadjusted ATE (Raw Difference in Means): ${unadjusted_ATE:.2f}")
print(f"Adjusted ATE (IPW with Propensity Scores): ${adjusted_ATE:.2f}")
