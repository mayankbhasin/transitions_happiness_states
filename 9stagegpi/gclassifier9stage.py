from __future__ import division
import sys
import os
import re, json, codecs, glob, string
from collections import Counter
import pickle
import pandas as pd
from nltk.corpus import stopwords 
from nltk.tokenize import word_tokenize
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import numpy as np
import torch
from sklearn.metrics import precision_score, confusion_matrix
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import chi2
from sentence_transformers import SentenceTransformer
from datasets import Dataset, DatasetDict
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer
from transformers import AutoTokenizer
from sklearn.metrics import classification_report

stop_words = set(stopwords.words('english')) 

_end = '_end_'
features=[]

	
def maketrie(words):
    root = dict()
    for word in words:
        current_dict = root
        for letter in word:
            current_dict = current_dict.setdefault(letter, {})
        current_dict[_end] = _end
    return root

def search(trie,word):
    current_dict = trie
    for letter in word:
        if '*' in current_dict.keys():
            return True
        elif letter in current_dict.keys():
            current_dict = current_dict[letter]
            continue
        else:
            return False
    if _end in current_dict or '*' in current_dict.keys():
        return True
    else:
        return False


def read_features():
        global features
        for i in range(1,65):
                words=[]
                with open('liwc_features/'+str(i)+'.txt') as fliwc:
                        for line in fliwc:
                                words.append(line.strip().split('\n')[0].lower())
                features.append(maketrie(words))
		

read_features()
print ('trie built successfully ')


#f = open('../../../json_files/user_info.json','r')
#info = json.load(f)
#f.close()

exclude = string.punctuation.replace("'", "") + '0123456789'
translate_table = dict((ord(char), None) for char in exclude)
'''path=os.path.join(os.getcwd(),'../../../tweets_after_tdlstm/filtered_tweets_mixed_emotions_as_frust/')
users=os.listdir(path)
 
total=0

#users = info.keys()
users.sort()
i = int(sys.argv[1])
part = 1 + int(len(users)/10)
#print i*part

threshold_num_of_tweets = int(sys.argv[2])	# filtering out the users with total H and F tweets less than this threshold

for username in users[(i-1)*part : i*part]:
        user=''
        try: 
	  f = codecs.open('../../../tweets_after_tdlstm/filtered_tweets_mixed_emotions_as_frust/'+username, 'r', 'utf-8')
          user = json.load(f)
	  f.close()
        except:
          print username+","+str([0]*64)
          continue
'''
#ANEW
f=open('ANEW_lexicon.csv')
lines = f.readlines()
f.close()
for line in lines:
    line=line.strip()
    print (line.split(','))    
    break

lines=lines[1:]
vaddict={}
for line in lines:
    line=line.strip()
    t=line.split(',')
    wdict={t[0]:[float(t[2]),float(t[4]),float(t[6])]}
    vaddict.update(wdict) # Comment till here for running NRC
vadset=set(vaddict.keys())
lcount=0
count=0
finaldict1={}
finaldict2={}


# Define the path to your Excel file
file_path = '9stageGPI_Labelling.xlsx'

# Read specific columns by their index positions
df = pd.read_excel(file_path, sheet_name='GG')
#print(df)
glist = df.iloc[:,1].tolist()
df = pd.read_excel(file_path, sheet_name='GP')
plist = df.iloc[:,1].tolist()
df = pd.read_excel(file_path, sheet_name='GI')
ilist = df.iloc[:,1].tolist()
m=min(len(glist),len(plist), len(ilist))
tlist=glist[:m] + plist[:m] + ilist[:m]
y=[0]*m + [1]*m + [2]*m
x=[]
print(tlist)

print(torch.cuda.is_available())  # should be True
print(torch.cuda.device_count())  # should be ≥ 1
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

# Create per-user embeddings
stX = []
cnt=0
for tweet in tlist:
	#tweet = user['happy'] + user['frust']
	#if len(tweets) < threshold_num_of_tweets:
	#	continue
	tokens = str(tweet).split(' ')
	print(tokens)
	token_dict = dict(Counter(tokens))
	print(token_dict)
	#print len(token_dict.keys())

	
	keys = list(token_dict.keys())
	print(keys)
	remove = []
	for key in keys:
               try:
                  new_key = key.translate(translate_table)
               except:
                  pass
               if new_key != key:
                       remove.append(key)			
               if new_key in keys:
			#try:
                       token_dict[new_key] = token_dict[new_key]+token_dict[key]
				
			#except:
			#	print key, new_key	
               else:
			#print key, new_key
                       keys.append(new_key)
                       token_dict[new_key] = token_dict[key]
	#print '\n\n\nRemove list',len(remove),remove
	
	for key in remove:
		del token_dict[key]

	try:
		del token_dict[u'']
	except:
		pass
	try:
		del token_dict[u"'"]
	except:
		pass
	#print '\n\n\n'
	#print token_dict.keys()
	#print len(token_dict.keys())
	#print u'tiredfrustrated' in token_dict.keys()
	#sys.exit(0)
	fea=[]
	
	
	keys = token_dict.keys()
	total_words = sum(token_dict.values())

	for j in range(1,65):
		score = 0
		for word in keys:
			if search(features[j-1], word):
				score = score + token_dict[word] 
		fea.append((float(score))/(total_words))
	#print (str(fea))
	tokens = tweet.split()
	exclude = set(string.punctuation)
	new_tokens = []
	for token in tokens:
		if len(set(token) - exclude) == 0: continue
		new_tokens.append(token)
	twcount = len(new_tokens)
	new_tokens_dict = dict(Counter(new_tokens))
	new_tokens_set= set(new_tokens_dict.keys())
	final_tokens= list(new_tokens_set-stop_words)
	final_token_count = len(final_tokens)
	intset=list(new_tokens_set.intersection(vadset))
	vscore=0
	ascore=0
	dscore=0
	tot=0
	#print len(intset)
	if(len(intset)!=0):
        	for k in intset:
        		tot=tot+new_tokens_dict[k]
        		vscore=vscore+vaddict[k][0]*new_tokens_dict[k]
        		ascore=ascore+vaddict[k][1]*new_tokens_dict[k]
        		dscore=dscore+vaddict[k][2]*new_tokens_dict[k]
	if tot!=0:
		vs=[vscore/tot,ascore/tot,dscore/tot]
		#print('VAD->',vscore/tot,ascore/tot,dscore/tot)
	else:
		vs=[0,0,0]
	tweet_embeddings = sbert_model.encode(tweet, convert_to_tensor=True)
	#print(tweet_embeddings)
	senembfv= tweet_embeddings.cpu().numpy().tolist()
	fval=fea +vs + senembfv
	x.append(fval)
	#print(fval)
        #userdict1={filename:[vscore/tot,ascore/tot,dscore/tot]}
        #userdict2={filename:[vscore/final_token_count,ascore/final_token_count,dscore/final_token_count]}

#XGBoost
x_arr=np.array(x)
y_arr=np.array(y)
X_training, X_testing, y_training, y_testing = train_test_split(x_arr,y_arr,random_state = 6, test_size = 0.3)
clf = XGBClassifier()
clf.fit(X_training, y_training)

#print kernel
print("The accuracy of SVM Classifier is : ",clf.score(X_testing, y_testing)*100)

y_predicted = clf.predict(X_testing)
confusion = confusion_matrix(y_testing,y_predicted)
print (confusion)


# Chi-Square test-based ranking can only be obtained from non-negative data
minimum = float('inf')
for vec in X_training : 
    test_min = min(vec)
    if  test_min < minimum : 
        minimum = test_min
#Now minimum is the minimum value in the whole of training set
#Incrementing every value by abs(minimum)
minimum = abs(minimum)
for i in range(len(X_training)) : 
    for j in range(len(X_training[0])) : 
        X_training[i][j] += minimum
#Now all values are positive => Chi2 Test can be conducted :)


chi = SelectKBest(chi2, k=10)
X_new = chi.fit_transform(X_training,y_training)
#print X_new

print(chi.get_support())
#df = pd.DataFrame(np.asarray(feature_names)[chi.get_support()], columns = ['Top 10  Features'],index=range(1,11))
 	
with open('xg.p', 'w+b') as handle:	
	pickle.dump(x, handle, protocol=pickle.HIGHEST_PROTOCOL)		
with open('yg.p', 'w+b') as handle:	
	pickle.dump(y, handle, protocol=pickle.HIGHEST_PROTOCOL)
'''
fout=open('../features/LIWC_scores/liwcscores.txt',"w")
for fea in li:
	s=""
	for score in fea:
		s=s+str(score)+" "
	fout.write(s+"\n")
fout.close()
'''

	#print search(make_trie('foo', 'bar', 'baz*', 'barz*'), 'barzin')
