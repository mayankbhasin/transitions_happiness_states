import nltk
from nltk import word_tokenize
from nltk.util import ngrams
from collections import Counter
import pandas as pd
import json
import os
from nltk.corpus import stopwords
from math import ceil

#Read from happiness levels from csv and make G,P,I tweet dumps
csvFile = pd.read_csv('../user_happ_levels.csv')
g=csvFile
p=pd.read_csv('../user_happ_levels.csv')
i=pd.read_csv('../user_happ_levels.csv')
g.query('happ_level== 0',
                           inplace=True)
#print(g)
gnames=g['name'].tolist()
#print(gnames)

p.query('happ_level== 1',
                           inplace=True)
#print (p)
#x=input()
pnames=p['name'].tolist()
i.query('happ_level== 2',
                           inplace=True)
#print(i)
#x=input()
inames=i['name'].tolist()
#print(inames)
path ='../../filterered_tweets_for_46392_users_step_by_step/gpi/final_twts_with_timestamp_all/'
count=0
gdump=""
for name in gnames:
  try:
        data = json.loads(open(os.path.join(path,name + '.json')).read())
        dall=data["happy"]+data["frust"]
        #print(dall)
        for d in dall:
          gdump = gdump + d['modified_tweet']
  except Exception as error:
    # handle the exception
    #print("An exception occurred:", error)
    count+=1
    pass

print(len(gnames),count)
pdump=""
count=0
for name in pnames:
  try:
        data = json.loads(open(os.path.join(path,name + '.json')).read())
        dall=data["happy"]+data["frust"]
        #print(dall)
        for d in dall:
          pdump = pdump + d['modified_tweet']
  except Exception as error:
    # handle the exception
    #print("An exception occurred:", error)
    count+=1
    pass
print(len(pnames),count)

idump=""
count=0
for name in inames:
  try:
        data = json.loads(open(os.path.join(path,name + '.json')).read())
        dall=data["happy"]+data["frust"]
        #print(dall)
        for d in dall:
          idump = idump + d['modified_tweet']
  except Exception as error:
    # handle the exception
    #print("An exception occurred:", error)
    count+=1
    pass
print(len(inames),count)
stop_words = set(stopwords.words('english'))

#Make counters, calc log likelihood
gtoken = nltk.word_tokenize(gdump)
gbigrams = ngrams(gtoken,2)
gf= []
 
for w in gtoken:
    if w not in stop_words:
        gf.append(w)

gcounter=Counter(gf)
ptoken = nltk.word_tokenize(pdump)
pbigrams = ngrams(ptoken,2)
pf= []

for w in ptoken:
    if w not in stop_words:
        pf.append(w)

pcounter=Counter(pf)
itoken = nltk.word_tokenize(idump)
ibigrams = ngrams(itoken,2)
ifil= []

for w in itoken:
    if w not in stop_words:
        ifil.append(w)

icounter=Counter(ifil)
#print (gcounter)

# Make intersetion of highest 0.3 in P and lowest 40 percent in G
total_entries = sum(pcounter.values())
top_30 = ceil(0.1 * len(pcounter))
ptop = pcounter.most_common(top_30)
ptopc= Counter(dict(ptop))
print(len(pcounter),len(ptopc))
with open('ptop.json', 'w') as f:
    json.dump(ptopc, f)
gtot = sum(gcounter.values())
top_40=ceil(0.4* len(gcounter))
# Sort entries by count and get the lowest 40%
gbot_fil = Counter({k: v for k, v in gcounter.items() if v > 1})
gbot= gbot_fil.most_common()[:-top_40-1:-1]
gbotc= Counter(dict(gbot))
print(len(gcounter),len(gbotc))
with open('gbot.json', 'w') as f:
    json.dump(gbotc, f)

gp_token = {k:v for k,v in ptopc.items() if k in gbot_fil}

print ("gp_token", len(gp_token))
with open('gp_token.json', 'w') as f:
    json.dump(gp_token, f)

# Make intersetion of highest 0.3 in I and lowest 40 percent in G
total_entries = sum(icounter.values())
top_30 = ceil(0.3 * len(icounter))
itop = icounter.most_common(top_30)
itopc= Counter(dict(itop))
print(len(icounter),len(itopc))
with open('itop.json', 'w') as f:
    json.dump(itopc, f)
'''gtot = sum(gcounter.values())
top_40=ceil(0.4* len(gcounter))
# Sort entries by count and get the lowest 40%
gbot_fil = Counter({k: v for k, v in gcounter.items() if v > 1})
gbot= gbot_fil.most_common()[:-top_40-1:-1]
gbotc= Counter(dict(gbot))
print(len(gcounter),len(gbotc))
#with open('gbot.json', 'w') as f:
 #   json.dump(gbotc, f)
'''
gi_token = {k:v for k,v in itopc.items() if k in gbot_fil}

print ("gi_token", len(gi_token))
with open('gi_token.json', 'w') as f:
    json.dump(gi_token, f)

#P to I transition
ptot = sum(pcounter.values())
top_40=ceil(0.4* len(pcounter))
# Sort entries by count and get the lowest 40%
pbot_fil = Counter({k: v for k, v in pcounter.items() if v > 1})
pbot= pbot_fil.most_common()[:-top_40-1:-1]
pbotc= Counter(dict(pbot))
print(len(pcounter),len(pbotc))
with open('pbot.json', 'w') as f:
    json.dump(pbotc, f)

pi_token = {k:v for k,v in itopc.items() if k in pbot_fil}

print ("pi_token", len(pi_token))
with open('pi_token.json', 'w') as f:
    json.dump(pi_token, f)

'''
text = "I need to write a program in NLTK that breaks a corpus (a large collection of \
txt files) into unigrams, bigrams, trigrams, fourgrams and fivegrams.\ 
I need to write a program in NLTK that breaks a corpus"
token = nltk.word_tokenize(text)
bigrams = ngrams(token,2)
trigrams = ngrams(token,3)
fourgrams = ngrams(token,4)
fivegrams = ngrams(token,5)

Counter(bigrams)'''
