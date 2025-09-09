import json
import os
import torch
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer
from datasets import Dataset, DatasetDict
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer
from transformers import AutoTokenizer
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, confusion_matrix

torch.cuda.empty_cache()
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

print(torch.cuda.is_available())  # should be True
print(torch.cuda.device_count())  # should be ≥ 1

# Step 1: Load and process user tweet data

with open('usernames.p', 'rb') as handle:
    usernames=pickle.load(handle)
with open('y.p', 'rb') as handle:
    y=pickle.load(handle)

print(usernames)
print(y)
#with open('user_tweets.json') as f:
#    raw_data = json.load(f)

# Load sentence-transformer model
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

# Create per-user embeddings
X = []
y1= []
target_directory = os.path.join(os.getcwd() +'/../filterered_tweets_for_46392_users_step_by_step/gpi/final_twts_with_timestamp_filter_more_than_20')
cnt=0
for user in usernames:
    tweets=[]
    try:
      with open(target_directory + '/' + user +'.json', 'r') as f:
        user_twts = json.load(f)
      f.close()
      #print(user_twts)
      dall=user_twts['happy'] + user_twts['frust']
      for d in dall:
          tweets.append(d['modified_tweet'])
    except:
     pass
    if not tweets:
        continue
    tweet_embeddings = sbert_model.encode(tweets, convert_to_tensor=True)
    user_embedding = tweet_embeddings.mean(dim=0).cpu().numpy()
    X.append(user_embedding)
    y1.append(y[cnt]-1)
    cnt=cnt+1

X = np.stack(X)
y = np.array(y1)

print(X)
print(y)
# Step 2: Convert to Hugging Face Dataset
dataset = Dataset.from_dict({
    'embedding': X.tolist(),
    'label': y.tolist()
})

# Step 3: Split into train/test
ds = dataset.train_test_split(test_size=0.2, seed=42)

# Step 4: Create a tokenizer to match dummy text input (required by Transformers API)
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# Wrap embeddings as fake text for model input (Hugging Face expects text input)
# But we'll bypass tokenizer and inject embedding manually later

# Step 5: Define a PyTorch model using AutoModelForSequenceClassification-style head
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig

class Config(PretrainedConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = 384
        self.num_labels = 3

class SBERTClassifier(PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, config.num_labels)
        )

    def forward(self, input_ids=None, attention_mask=None, labels=None, inputs_embeds=None):
        print('hkhkhkhkhkhkhkhkhk')
        print(labels)
        logits = self.classifier(inputs_embeds)
        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)
        return {"loss": loss, "logits": logits}

model = SBERTClassifier(Config())

# Step 6: Preprocess for Trainer
def to_torch(example):
    return {
        "inputs_embeds": torch.tensor(example['embedding'], dtype=torch.float),
        "labels": torch.tensor(example['label'], dtype=torch.long)
    }

train_ds = ds['train'].map(to_torch)
test_ds = ds['test'].map(to_torch)

train_ds.set_format(type='torch')
test_ds.set_format(type='torch')

# Step 7: Trainer setup
training_args = TrainingArguments(
    output_dir='./results',
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=10,
    logging_dir='./logs',
    evaluation_strategy='epoch',
    save_strategy='no'
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds
)

# Step 8: Train the classifier
trainer.train()

# Step 9: Evaluate
preds = trainer.predict(test_ds)
y_true = preds.label_ids
y_pred = np.argmax(preds.predictions, axis=1)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["State 0", "State 1", "State 2"]))

X_training, X_testing, y_training, y_testing = train_test_split(X,y,random_state = 6, test_size = 0.3)
clf = XGBClassifier()
clf.fit(X_training, y_training)

#print kernel
print("The accuracy of XgBoost Classifier is : ",clf.score(X_testing, y_testing)*100)

y_predicted = clf.predict(X_testing)
confusion = confusion_matrix(y_testing,y_predicted)
print (confusion)

